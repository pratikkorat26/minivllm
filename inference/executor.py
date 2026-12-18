"""Synchronous, single-device paged-model execution primitives.

This module deliberately contains no queueing or asyncio code.  A scheduler is
the sole caller and therefore the sole owner of model and KV-cache mutation.
"""

import time
from collections.abc import Callable
from functools import partial

import torch

from lfm3.attention import prefer_cudnn_attention
from lfm3.decode_graph import DecodeGraph
from lfm3.tokenizer import apply_chat_template

from . import output, speculative
from .config import EngineConfig, SamplingConfig
from .kv.model_cache import ModelCache
from .sampling.batch import sample_batch
from .types import GenerateResult, RequestState


def _next_power_of_two(value: int) -> int:
    """Round a positive tensor dimension up to a stable graph-size bucket."""
    value = max(1, int(value))
    return 1 << (value - 1).bit_length()


class PagedModelExecutor:
    def __init__(self, runtime: object, config: EngineConfig) -> None:
        self.runtime = runtime
        self.config = config
        # Install the backend preference before the first forward so compiled
        # graph capture records cuDNN attention kernels.
        self.cudnn_attention = prefer_cudnn_attention(
            getattr(config, "enable_cudnn_attention", False)
        )
        self.use_cuda_graph_buckets = bool(getattr(runtime, "compile_model", False))
        self.graph_batch_capacity = (
            _next_power_of_two(min(config.decode_batch_size, config.max_batch_tokens))
            if self.use_cuda_graph_buckets
            else 0
        )

        self.cache = ModelCache(runtime, config, self.graph_batch_capacity)
        self.capacity = self.cache.capacity
        self.decode_graph = None
        if (
            config.enable_decode_graph
            and runtime.device.type == "cuda"
            and not self.use_cuda_graph_buckets
            and getattr(runtime, "quantization", "none") == "none"
            and runtime.dtype == torch.bfloat16
        ):
            self.decode_graph = DecodeGraph(runtime.model, self.capacity.block_size)
        self._token_copy_buffer = None
        self._token_copy_event = None
        self.last_decode_step_count = 1
        self._chunk_size = min(
            config.max_batch_tokens,
            config.prefill_chunk_size or config.max_batch_tokens,
        )

    def build_request(
        self,
        request_id: str,
        prompt: str,
        sampling: SamplingConfig | None,
        max_new_tokens: int | None,
        created_at_s: float,
    ) -> RequestState:
        if self.config.use_instruct_model:
            prompt = apply_chat_template(prompt)
        token_ids = self.runtime.tokenizer.encode(prompt)
        if not token_ids:
            raise ValueError("prompt must encode to at least one token")
        if max_new_tokens is not None and max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative")
        return RequestState.from_prompt(
            request_id=request_id,
            prompt_token_ids=token_ids,
            sampling=sampling or self.config.sampling,
            max_new_tokens=self.config.max_new_tokens
            if max_new_tokens is None
            else max_new_tokens,
            eos_token_id=self.runtime.tokenizer.eos_token_id,
            created_at_s=created_at_s,
        )

    def context_limit(self) -> int:
        return int(self.runtime.model.context_length)

    def can_admit(self, request: RequestState) -> bool:
        return self.cache.can_admit(request, self.context_limit())

    def initialize(self, request: RequestState) -> None:
        """Admission either acquires all resources or returns every one."""
        if request.status == "active":
            raise RuntimeError("request is already active")
        try:
            cached = self.cache.reserve(request, self.context_limit())
            request.start(cached, self.runtime.device)
            request.next_chunk(self._chunk_size)
        except Exception as exc:
            self.finish(request, "error", str(exc))
            raise

    def finish(
        self, request: RequestState, reason: str, error_message: str | None = None
    ) -> None:
        self.cache.release(request)
        request.retire(reason, error_message, time.perf_counter())

    def result(self, request: RequestState) -> GenerateResult:
        return output.result(self.runtime.tokenizer, request)

    def token_text(
        self,
        request: RequestState,
        *,
        token_count: int | None = None,
        finished: bool | None = None,
    ) -> str:
        return output.token_text(
            self.runtime.tokenizer,
            self.config.enable_incremental_detokenization,
            request,
            token_count=token_count,
            finished=finished,
        )

    def _commit(
        self, request: RequestState, ids: list[int], next_input: torch.Tensor
    ) -> int:
        """Publish exactly one verified row, stopping at the first EOS."""
        eos = request.eos_token_id
        stopped = eos is not None and eos in ids
        if stopped:
            ids = ids[: ids.index(eos) + 1]
        now = time.perf_counter()
        if request.first_token_at_s is None:
            request.first_token_at_s = now
        request.last_token_at_s = now
        request.generated_ids.extend(ids)
        if stopped:
            self.finish(request, "eos")
        elif request.remaining_tokens <= 0:
            self.finish(request, "max_new_tokens")
        elif request.live_kv_tokens + 1 >= self.context_limit():
            self.finish(request, "context_limit")
        else:
            request.current_input = next_input
            # History-dependent sampling is always single-step.
            if request.penalty_mask is not None:
                request.penalty_mask[ids[0]] = True
        return len(ids)

    def prefill(self, request: RequestState, token_budget: int | None = None) -> bool:
        """Run one prefill chunk; return true once its first token is sampled."""
        return bool(self.prefill_batch([request], token_budget))

    def prefill_batch(
        self, requests: list[RequestState], token_budget: int | None = None
    ) -> list[RequestState]:
        """Run equal-length chunks with one sampling cohort and completion phase.

        The scheduler forms compatible batches. No padding is needed, so every
        row writes only real tokens into its KV pages and convolution state.
        """
        if not requests:
            return []
        chunk_budget = None if token_budget is None else token_budget // len(requests)
        if chunk_budget is not None and chunk_budget <= 0:
            raise ValueError("prefill budget must cover at least one token per row")
        for request in requests:
            if request.current_input is not None and chunk_budget is not None:
                request.current_input = request.current_input[:, :chunk_budget]
        started = time.perf_counter()
        eligible = self._eligible(requests)
        if not eligible:
            return []
        chunk_len = int(eligible[0].current_input.shape[1])
        finishes_prompt = eligible[0].prompt_cursor + chunk_len >= len(
            eligible[0].prompt_token_ids
        )
        logits = self._forward(
            eligible,
            compute_logits=finishes_prompt,
            use_compiled=self.use_cuda_graph_buckets,
        )
        elapsed = time.perf_counter() - started
        for request in eligible:
            request.prefill_time_s += elapsed
            request.prefill_steps += 1
            request.prompt_cursor += chunk_len
            if self.capacity.prefix_cache_enabled:
                self.cache.save_prefix(request, final=finishes_prompt)
        if not finishes_prompt:
            for request in eligible:
                request.next_chunk(self._chunk_size)
            return []
        tokens = self._sample(logits, eligible)
        token_ids = self._copy_token_ids(tokens)
        for request, token, token_id in zip(eligible, tokens.split(1), token_ids):
            request.prompt_tensor = None
            self._commit(request, [token_id], token)
        return eligible

    def decode(
        self,
        requests: list[RequestState],
        *,
        on_device_work_queued: Callable[[], None] | None = None,
        max_steps: int | None = None,
    ) -> list[RequestState]:
        self.last_decode_step_count = 1
        eligible = self._eligible(requests)
        if not eligible:
            return []
        budget = self._step_budget(eligible, max_steps)
        if (
            self.config.enable_speculative_decoding
            and len(eligible) == 1
            and budget > 1
        ):
            request = eligible[0]
            draft = speculative.propose(
                request, min(budget - 1, self.config.speculative_num_tokens)
            )
            if draft:
                started = time.perf_counter()
                ids, token = speculative.verify(
                    request,
                    draft,
                    self.cache,
                    partial(
                        self._forward,
                        use_compiled=self.use_cuda_graph_buckets,
                        pad_decode_batch=True,
                    ),
                    lambda tokens: self._copy_token_ids(tokens, on_device_work_queued),
                )
                request.decode_time_s += time.perf_counter() - started
                self.last_decode_step_count = self._commit(request, ids, token)
                request.decode_steps += self.last_decode_step_count
                return eligible

        steps = min(budget, self.config.decode_steps_per_round)
        self.last_decode_step_count = steps
        started = time.perf_counter()
        outputs, inputs = [], None
        for _ in range(steps):
            logits = self._forward(
                eligible,
                use_compiled=self.use_cuda_graph_buckets,
                pad_decode_batch=True,
                input_batch=inputs,
            )
            inputs = self._sample(logits, eligible)
            outputs.append(inputs)
        # Keep exact greedy chunks on device until a single host transfer.
        tokens = inputs if steps == 1 else torch.cat(outputs, dim=1)
        ids = self._copy_token_ids(tokens, on_device_work_queued)
        elapsed = time.perf_counter() - started
        for row, (request, final_input) in enumerate(zip(eligible, inputs.split(1))):
            request.decode_time_s += elapsed
            request.decode_steps += self._commit(
                request, ids[row * steps : (row + 1) * steps], final_input
            )
        return eligible

    def _step_budget(self, requests: list[RequestState], max_steps: int | None) -> int:
        """All decode strategies share the same fairness and context limits."""
        if max_steps == 1 or (
            self.config.decode_steps_per_round == 1
            and not self.config.enable_speculative_decoding
        ):
            return 1
        budget = self.config.max_batch_tokens // len(requests)
        if max_steps is not None:
            budget = min(budget, max_steps)
        limit = self.context_limit()
        for request in requests:
            if (
                request.sampling.temperature != 0
                or request.sampling.repetition_penalty != 1
            ):
                return 1
            budget = min(
                budget, request.remaining_tokens, limit - request.live_kv_tokens - 1
            )
        return max(1, budget)

    _sample = staticmethod(sample_batch)

    def _copy_token_ids(self, tokens, on_device_work_queued=None):
        """Queue one pinned D2H copy, then let independent host work proceed.

        The worker owns this buffer until the event completes. No consumer may
        read it, or release model state, before this method returns.
        """
        if tokens.is_cuda and self.config.enable_pinned_token_copy:
            count = tokens.numel()
            if (
                self._token_copy_buffer is None
                or self._token_copy_buffer.numel() < count
            ):
                self._token_copy_buffer = torch.empty(
                    _next_power_of_two(count), dtype=tokens.dtype, pin_memory=True
                )
                self._token_copy_event = torch.cuda.Event()
            host = self._token_copy_buffer[:count]
            host.copy_(tokens.flatten(), non_blocking=True)
            self._token_copy_event.record(torch.cuda.current_stream(tokens.device))
            try:
                if on_device_work_queued is not None:
                    on_device_work_queued()
            finally:
                self._token_copy_event.synchronize()
            return host.tolist()
        if on_device_work_queued is not None:
            on_device_work_queued()
        return tokens.flatten().tolist()

    def _eligible(self, requests: list[RequestState]) -> list[RequestState]:
        eligible = []
        limit = self.context_limit()
        for request in requests:
            if request.current_input is None:
                self.finish(request, "error", "request tensors are not initialized")
            elif len(request.prompt_token_ids) + len(request.generated_ids) >= limit:
                self.finish(request, "context_limit")
            else:
                # Admission reserves the entire run. No allocation or eviction
                # is needed on the decode path.
                eligible.append(request)
        return eligible

    def _forward(
        self,
        eligible: list[RequestState],
        *,
        compute_logits: bool = True,
        logits_last_only: bool = True,
        use_compiled: bool = False,
        pad_decode_batch: bool = False,
        input_batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_batch is not None:
            inputs = input_batch
        elif len(eligible) == 1:
            inputs = eligible[0].current_input
        else:
            inputs = torch.cat([request.current_input for request in eligible], dim=0)
        active_batch_size = len(eligible)
        padded_batch_size = active_batch_size
        if pad_decode_batch and self.use_cuda_graph_buckets:
            padded_batch_size = min(
                self.graph_batch_capacity, _next_power_of_two(active_batch_size)
            )
            if padded_batch_size > active_batch_size:
                padding = inputs.new_zeros(
                    padded_batch_size - active_batch_size, inputs.shape[1]
                )
                inputs = torch.cat((inputs, padding), dim=0)

        max_seq_len = max(r.live_kv_tokens for r in eligible) + inputs.shape[1]
        width = max(len(request.block_table) for request in eligible)
        if use_compiled:
            # Keep attention's dense gather and block-table shapes stable across
            # decode positions. Masking still uses each request's true KV length.
            max_seq_len = _next_power_of_two(max_seq_len)
            blocks_for_attention = (
                max_seq_len + self.capacity.block_size - 1
            ) // self.capacity.block_size
            width = _next_power_of_two(max(width, blocks_for_attention))
        cache_inputs = self.cache.model_inputs(
            eligible,
            padded_batch_size,
            width,
            reuse=pad_decode_batch and self.config.enable_decode_metadata_cache,
        )
        if use_compiled:
            # RoPE buffers outlive a forward. Grow them eagerly so they never
            # retain graph-pool outputs overwritten at the next step boundary.
            for name in ("rope_sliding", "rope_full"):
                rope = getattr(self.runtime.model, name, None)
                if rope is not None:
                    rope.ensure_capacity(
                        max_seq_len,
                        device=self.runtime.device,
                        restore_cache_dtype=True,
                    )
            torch.compiler.cudagraph_mark_step_begin()
        with torch.inference_mode():
            if (
                self.decode_graph is not None
                and pad_decode_batch
                and inputs.shape == (1, 1)
                and compute_logits
                and logits_last_only
            ):
                logits = self.decode_graph(inputs, cache_inputs, max_seq_len)
            else:
                logits = self.runtime.model(
                    inputs,
                    compute_logits=compute_logits,
                    logits_last_only=logits_last_only,
                    max_seq_len=max_seq_len,
                    **cache_inputs,
                )
        if padded_batch_size > active_batch_size:
            logits = logits[:active_batch_size]
        seq_step = int(inputs.shape[1])
        for request in eligible:
            request.live_kv_tokens += seq_step
        return logits
