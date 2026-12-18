"""Own physical model state, logical reservations and per-forward tensor metadata."""

from dataclasses import dataclass

import torch

from ..config import EngineConfig
from ..types import RequestState
from .block_manager import KVBlockManager


@dataclass
class DecodeMetadata:
    """One bounded cache entry, owned exclusively by the execution worker."""

    signature: tuple
    previous_lengths: tuple
    inputs: dict

    @property
    def lengths(self) -> torch.Tensor:
        return self.inputs["kv_lens"]


class ModelCache:
    def __init__(self, runtime, config: EngineConfig, graph_batch_capacity: int):
        self.device = runtime.device
        self._conv_history_rewind = getattr(
            runtime.model, "supports_conv_history_rewind", False
        )
        self.max_slots = config.max_concurrent_requests
        supports_prefix_cache = bool(
            getattr(runtime.model, "supports_prefix_cache", True)
        )
        if config.enable_prefix_cache and not supports_prefix_cache:
            raise ValueError(
                "prefix caching is not supported by this model because conv "
                "layers keep recurrent state outside the paged KV cache"
            )

        self.capacity = KVBlockManager(
            max_kv_cache_tokens=config.max_kv_cache_tokens,
            block_size=config.kv_block_size,
            num_blocks=config.num_kv_blocks,
            enable_prefix_cache=config.enable_prefix_cache,
            max_prefix_cache_entries=config.max_prefix_cache_entries,
        )
        kv_kwargs = {}
        if getattr(runtime.model, "supports_bounded_sliding_kv", False):
            kv_kwargs["max_slots"] = (
                config.max_concurrent_requests + graph_batch_capacity
            )
        self.paged_kv_caches = runtime.model.init_paged_kv_caches(
            num_blocks=self.capacity.num_blocks + graph_batch_capacity,
            block_size=self.capacity.block_size,
            device=runtime.device,
            **kv_kwargs,
        )

        self.conv_state_caches = None
        self._free_conv_slots: list[int] = []
        if hasattr(runtime.model, "init_conv_state_caches"):
            self.conv_state_caches = runtime.model.init_conv_state_caches(
                max_slots=config.max_concurrent_requests + graph_batch_capacity,
                device=runtime.device,
                dtype=getattr(runtime, "dtype", None),
            )
            self._free_conv_slots = list(range(config.max_concurrent_requests))

        # Every layer indexed by the request slot must resume together.
        self._slot_buffers = list(self.conv_state_caches or ())
        for cache in self.paged_kv_caches:
            if cache is not None and getattr(cache, "sliding_window", None) is not None:
                self._slot_buffers.extend((cache.k_blocks, cache.v_blocks))
        self._save_snapshots = (
            self.capacity.prefix_cache_enabled
            and config.max_prefix_cache_entries > 0
            and bool(self._slot_buffers)
        )

        if getattr(runtime, "compile_model", False):
            self._mark_cache_addresses_static()

        self.prefix_cache_hits = 0
        self.prefix_cache_misses = 0
        self.metadata: DecodeMetadata | None = None

    def _mark_cache_addresses_static(self) -> None:
        """Keep mutable cache buffers at stable addresses for CUDA graph replay."""
        mark_static_address = getattr(torch._dynamo, "mark_static_address", None)
        if mark_static_address is None:
            raise RuntimeError(
                "compiled serving requires torch._dynamo.mark_static_address"
            )

        for cache in self.paged_kv_caches:
            if cache is not None:
                mark_static_address(cache.k_blocks)
                mark_static_address(cache.v_blocks)
        if self.conv_state_caches is not None:
            for state in self.conv_state_caches:
                mark_static_address(state)

    def _reservation(self, request: RequestState, limit: int) -> int:
        # The final sampled token is returned without being fed back to the model.
        return min(
            limit - 1,
            len(request.prompt_token_ids) + max(0, request.max_new_tokens - 1),
        )

    def can_admit(self, request: RequestState, limit: int) -> bool:
        return self.capacity.can_allocate_for(
            request, self._reservation(request, limit)
        )

    def reserve(self, request: RequestState, limit: int) -> int:
        entry = self.capacity.attach_prefix(request)
        cached = len(request.block_table) * self.capacity.block_size if entry else 0
        if not self.capacity.ensure_capacity(
            request, self._reservation(request, limit)
        ):
            raise RuntimeError("KV reservation failed")
        if self.conv_state_caches is not None:
            if not self._free_conv_slots:
                raise RuntimeError("conv state slot pool exhausted")
            request.slot = self._free_conv_slots.pop()
            if entry is None:
                for state in self.conv_state_caches:
                    state[request.slot].zero_()
            else:
                if entry.snapshot is None or cached != len(entry.token_ids):
                    raise RuntimeError("missing or misaligned prefix snapshot")
                for buffer, saved in zip(
                    self._slot_buffers, entry.snapshot, strict=True
                ):
                    buffer[request.slot].copy_(saved)
        if self.capacity.prefix_cache_enabled:
            if cached:
                self.prefix_cache_hits += 1
            else:
                self.prefix_cache_misses += 1
        return cached

    def save_prefix(self, request: RequestState, *, final: bool) -> None:
        """Store hybrid state at intermediate chunks, leaving a private suffix."""
        if not self.capacity.prefix_cache_enabled:
            return
        if not self._slot_buffers:
            if final:
                self.capacity.cache_prefix(
                    "default", request.prompt_token_ids, request.block_table
                )
            return
        end = request.prompt_cursor
        if final or not self._save_snapshots or end % self.capacity.block_size:
            return
        if request.slot is None or end != request.live_kv_tokens:
            raise RuntimeError(
                "prefix snapshot requires a live slot at the prompt cursor"
            )
        self.capacity.cache_prefix(
            "default",
            request.prompt_token_ids[:end],
            request.block_table,
            make_snapshot=lambda: tuple(
                buffer[request.slot].clone() for buffer in self._slot_buffers
            ),
        )

    def release(self, request: RequestState) -> None:
        if request.block_table:
            self.metadata = None
            self.capacity.release(request)
        if request.slot is not None:
            self._free_conv_slots.append(request.slot)
            request.slot = None

    def checkpoint(self, request: RequestState, count: int):
        """Return a function that keeps the verified input prefix on rejection.

        Full-attention writes beyond the cursor are invisible. A short draft
        leaves all its gated inputs in the convolution FIFO, so the accepted
        state can be reconstructed without a second model pass.
        """
        cursor, slot = request.live_kv_tokens, request.slot
        histories, rings = [], []
        can_trim = self._conv_history_rewind
        if slot is not None:
            for state in self.conv_state_caches:
                history = state[slot]
                can_trim = can_trim and count <= history.shape[-1]
                histories.append((history, history.clone()))
            positions = {}
            for cache in self.paged_kv_caches:
                if cache is None or cache.sliding_window is None:
                    continue
                window = cache.sliding_window
                can_trim = can_trim and count <= window
                if window not in positions:
                    positions[window] = (
                        cursor + torch.arange(min(count, window), device=self.device)
                    ) % window
                index = positions[window]
                for blocks in (cache.k_blocks, cache.v_blocks):
                    ring = blocks[slot]
                    rings.append((ring, index, ring[:, index]))

        def rewind(keep: int) -> bool:
            # Unknown recurrent layouts and drafts longer than a history
            # require full restoration followed by replay of the kept inputs.
            if not can_trim:
                keep = 0
            for history, before in histories:
                if keep:
                    # Concatenation also avoids overlapping source/destination.
                    new = history[..., -count:][..., :keep]
                    history.copy_(torch.cat((before[..., keep:], new), dim=-1))
                else:
                    history.copy_(before)
            for ring, index, before in rings:
                ring[:, index[keep:]] = before[:, keep:]
            request.live_kv_tokens = cursor + keep
            return can_trim

        return rewind

    def model_inputs(
        self, requests: list[RequestState], padded_size: int, width: int, *, reuse: bool
    ) -> dict:
        """Build model kwargs. Only consecutive, identical decode cohorts can advance."""
        # The reservation fixes the block table and slot until release(), which
        # invalidates this entry before either resource can be recycled.
        lengths = tuple(r.live_kv_tokens for r in requests)
        signature = (tuple(map(id, requests)), padded_size, width) if reuse else None
        cached = self.metadata if reuse else None
        if (
            cached is not None
            and cached.signature == signature
            and lengths == tuple(n + 1 for n in cached.previous_lengths)
        ):
            # The prior forward consumes the lengths on the same worker stream.
            cached.lengths[: len(requests)].add_(1)
            cached.previous_lengths = lengths
            return cached.inputs

        padding = padded_size - len(requests)
        rows = [r.block_table + [-1] * (width - len(r.block_table)) for r in requests]
        # Padded lanes must never overwrite a live page or recurrent state.
        rows.extend(
            [self.capacity.num_blocks + lane] + [-1] * (width - 1)
            for lane in range(padding)
        )
        inputs = {
            "paged_kv_caches": self.paged_kv_caches,
            "block_tables": torch.tensor(rows, dtype=torch.long, device=self.device),
            "kv_lens": torch.tensor(
                lengths + (0,) * padding, dtype=torch.long, device=self.device
            ),
        }
        if self.conv_state_caches is not None:
            slots = [r.slot for r in requests]
            if None in slots:
                raise RuntimeError("missing conv state slot for active request")
            slots.extend(range(self.max_slots, self.max_slots + padding))
            inputs.update(
                conv_state_caches=self.conv_state_caches,
                conv_slots=torch.tensor(slots, dtype=torch.long, device=self.device),
            )
        if reuse:
            self.metadata = DecodeMetadata(signature, lengths, inputs)
        return inputs
