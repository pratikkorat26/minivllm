"""Execution invariants independent of the checkpoint or GPU."""

import asyncio

import pytest
import torch
from test_round_robin import FakeRuntime, config

from inference import GenerateRequest, LLMEngine
from inference.executor import PagedModelExecutor
from inference.speculative import NGramIndex
from lfm3.paged_kv import PagedKVCache


class CountingModel:
    """Predict x+1 and write each input to a three-token ring and running sum."""

    supports_bounded_sliding_kv = True
    context_length = 64

    def __init__(self):
        self.calls = []

    def init_paged_kv_caches(self, *, max_slots, device, **kwargs):
        self.ring = PagedKVCache.empty_sliding(
            max_slots=max_slots,
            num_kv_groups=1,
            window_size=3,
            head_dim=1,
            dtype=torch.float32,
            device=device,
        )
        return [self.ring]

    def init_conv_state_caches(self, *, max_slots, **kwargs):
        self.sums = torch.zeros(max_slots)
        return [self.sums]

    def __call__(self, inputs, *, kv_lens, conv_slots, **kwargs):
        self.calls.append(inputs.tolist())
        for row, slot in enumerate(conv_slots):
            for offset, token in enumerate(inputs[row]):
                pos = (kv_lens[row] + offset) % 3
                self.ring.k_blocks[slot, 0, pos, 0] = token
                self.ring.v_blocks[slot, 0, pos, 0] = -token
                self.sums[slot] += token
        return torch.nn.functional.one_hot(inputs + 1, 64).float()


def make_executor(**options):
    runtime = FakeRuntime()
    runtime.model = CountingModel()
    return PagedModelExecutor(
        runtime,
        config(
            max_concurrent_requests=1,
            **({"enable_speculative_decoding": True} | options),
        ),
    )


def test_rejection_restores_overwritten_ring_and_replays_only_verified_prefix():
    executor = make_executor()
    model = executor.runtime.model
    request = executor.build_request("a", "1 2 3 9 8 7 1", None, 12, 0)
    executor.initialize(request)
    executor.prefill(request)
    executor.decode([request])
    # Draft starts with 3 then diverges. The speculative input wraps the ring twice.
    assert model.calls[1:] == [[[2, 3, 9, 8, 7, 1]], [[2, 3]]]
    assert request.generated_ids == [2, 3, 4]
    assert request.current_input.tolist() == [[4]]
    assert request.live_kv_tokens == 9
    assert model.sums.tolist() == [sum(request.prompt_token_ids) + 5]
    assert model.ring.k_blocks.flatten().tolist() == [1, 2, 3]
    assert model.ring.v_blocks.flatten().tolist() == [-1, -2, -3]
    executor.finish(request, "cancelled")
    assert request.draft_index is None
    assert request.current_input is None
    assert request.slot is None
    assert executor.capacity.allocated_blocks == 0


def test_draft_catches_up_after_ordinary_steps_without_a_match():
    index = NGramIndex([1, 2, 3, 4, 9])
    assert index.propose([8], 2) == []
    assert index.propose([8, 1, 2], 2) == [3, 4]
    assert index.propose([8, 1, 2, 6, 1, 2], 1) == [6]


@pytest.mark.parametrize("speculative", [True, False])
@pytest.mark.parametrize("budget,cap,expected", [(2, None, 2), (8, 2, 2), (8, None, 3)])
def test_every_decode_strategy_respects_context_and_scheduler_bounds(
    speculative, budget, cap, expected
):
    executor = make_executor(
        max_batch_tokens=budget,
        enable_speculative_decoding=speculative,
        decode_steps_per_round=1 if speculative else 8,
    )
    executor.runtime.model.context_length = 11
    request = executor.build_request("a", "1 2 3 4 5 6 1", None, 12, 0)
    executor.initialize(request)
    while not executor.prefill(request):
        pass
    executor.decode([request], max_steps=cap)
    assert executor.last_decode_step_count == expected
    if expected == 2:
        executor.decode([request])
    assert request.generated_ids == [2, 3, 4, 5]
    assert request.stop_reason == "context_limit"
    assert executor.capacity.allocated_blocks == 0


def test_partial_admission_failure_and_readmission(monkeypatch):
    executor = make_executor()
    request = executor.build_request("a", "1", None, 2, 0)
    start = request.start

    def fail(*args):
        start(*args)
        raise RuntimeError("prompt upload failed")

    with monkeypatch.context() as patch:
        patch.setattr(request, "start", fail)
        with pytest.raises(RuntimeError, match="prompt upload failed"):
            executor.initialize(request)
    assert request.slot is request.prompt_tensor is None
    assert executor.capacity.allocated_blocks == 0
    executor.initialize(request)
    executor.prefill(request)
    executor.decode([request])
    assert request.generated_ids == [2, 3]
    executor.initialize(request)
    assert request.generated_ids == []
    assert (
        request.finished_at_s
        is request.first_token_at_s
        is request.last_token_at_s
        is None
    )
    assert executor.runtime.model.sums.tolist() == [0]
    executor.finish(request, "cancelled")


@pytest.mark.parametrize("overlap", [True, False])
def test_tokenizer_error_isolated_from_next_request(overlap):
    async def run():
        runtime = FakeRuntime()
        decode = runtime.tokenizer.decode

        def flaky(ids):
            if 21 in ids:
                raise ValueError("invalid output")
            return decode(ids)

        runtime.tokenizer.decode = flaky
        engine = LLMEngine(runtime, config(max_new_tokens=4))
        engine.scheduler._overlap_stream_emission = overlap
        try:
            events = [
                event async for event in engine.stream(GenerateRequest("bad", "1"))
            ]
            assert events[-1].stop_reason == "error"
            assert events[-1].error_message == "invalid output"
            result = await engine.generate(GenerateRequest("good", "2"))
            assert result.token_ids == [12, 22, 32, 42]
            assert engine.stats().kv_blocks_used == 0
        finally:
            await engine.shutdown()

    asyncio.run(asyncio.wait_for(run(), 5))


def test_hybrid_prefix_restores_private_state_and_survives_eviction():
    runtime = FakeRuntime()
    runtime.model = model = CountingModel()
    executor = PagedModelExecutor(
        runtime,
        config(
            enable_prefix_cache=True,
            prefill_chunk_size=4,
            kv_block_size=2,
            max_concurrent_requests=2,
            max_prefix_cache_entries=2,
        ),
    )

    def start(name, prompt):
        req = executor.build_request(name, prompt, None, 3, 0)
        executor.initialize(req)
        return req

    source = start("original", "1 2 3 4 5 6 7 8 9")
    while not executor.prefill(source):
        pass
    executor.decode([source])
    executor.finish(source, "cancelled")

    # An exact match on the second snapshot must use the previous boundary.
    a = start("short", "1 2 3 4 5 6 7 8")
    b = start("branch", "1 2 3 4 5 6 7 8 22")
    assert a.prompt_cursor == a.live_kv_tokens == 4
    assert b.prompt_cursor == b.live_kv_tokens == 8
    assert a.block_table[:2] == b.block_table[:2]
    assert set(a.block_table[2:]).isdisjoint(b.block_table)
    assert model.sums[a.slot] == 10 and model.sums[b.slot] == 36
    assert model.ring.k_blocks[a.slot].flatten().tolist() == [4, 2, 3]
    assert model.ring.v_blocks[b.slot].flatten().tolist() == [-7, -8, -6]
    executor.capacity.clear_prefix_cache()
    assert executor.prefill_batch([a]) == [a]
    assert model.sums[a.slot] == 36 and model.sums[b.slot] == 36
    assert model.ring.k_blocks[b.slot].flatten().tolist() == [7, 8, 6]
    assert executor.prefill(b)
    assert model.sums[b.slot] == 58
    assert model.ring.k_blocks[a.slot].flatten().tolist() == [7, 8, 6]
    for req in (a, b):
        executor.finish(req, "cancelled")
    assert executor.capacity.allocated_blocks == 0


@pytest.mark.parametrize("entries,expected", [(0, 0), (1, 6)])
def test_hybrid_prefix_only_publishes_aligned_boundaries(entries, expected):
    executor = make_executor(
        enable_prefix_cache=True,
        max_prefix_cache_entries=entries,
        kv_block_size=2,
        prefill_chunk_size=3,
    )
    original = executor.build_request("a", "1 2 3 4 5 6 7", None, 1, 0)
    executor.initialize(original)
    assert not executor.prefill(original)
    assert executor.capacity.prefix_cache_size == 0
    assert not executor.prefill(original)
    assert executor.capacity.prefix_cache_size == entries
    assert executor.prefill(original)
    branch = executor.build_request("b", "1 2 3 4 5 6 9", None, 1, 0)
    executor.initialize(branch)
    assert branch.prompt_cursor == expected
    while not executor.prefill(branch):
        pass
    assert executor.runtime.model.sums.item() == 30
    executor.capacity.clear_prefix_cache()
    assert executor.capacity.allocated_blocks == 0


@pytest.mark.parametrize("count,keep", [(2, 1), (4, 2), (6, 1), (6, 5), (7, 3)])
def test_rewind_convolution_history_and_wrapped_ring(count, keep):
    executor = make_executor()
    cache = executor.cache
    cache._conv_history_rewind = True
    request = executor.build_request("a", "1 2 3 4 5 6", None, 16, 0)
    executor.initialize(request)
    request.live_kv_tokens = 6
    history = torch.arange(12).reshape(1, 2, 6)
    cache.conv_state_caches = [history]
    ring = PagedKVCache.empty_sliding(
        max_slots=1,
        num_kv_groups=1,
        window_size=8,
        head_dim=1,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    cache.paged_kv_caches = [ring]
    ring.k_blocks.flatten().copy_(torch.arange(8))
    ring.v_blocks.copy_(-ring.k_blocks)
    original = history.clone()
    rewind = cache.checkpoint(request, count)
    appended = torch.arange(100, 100 + count)
    sequence = torch.cat((original, appended.expand(1, 2, count)), dim=-1)
    history.copy_(sequence[..., -6:])
    positions = (6 + torch.arange(count)) % 8
    ring.k_blocks.flatten()[positions] = appended.float()
    ring.v_blocks.flatten()[positions] = -appended.float()
    assert rewind(keep) == (count <= 6)
    retained = keep if count <= 6 else 0
    assert request.live_kv_tokens == 6 + retained
    torch.testing.assert_close(history, sequence[..., retained : retained + 6])
    expected = torch.arange(8).float()
    expected[positions[:retained]] = appended[:retained].float()
    torch.testing.assert_close(ring.k_blocks.flatten(), expected)
    torch.testing.assert_close(ring.v_blocks.flatten(), -expected)


def test_selective_drafting_requires_more_evidence_for_prompt_copies():
    index = NGramIndex([1, 2, 3, 4, 5])
    assert index.propose([1, 2], 3, selective=True) == []
    assert index.propose([1, 2, 3], 2, selective=True) == []
    assert index.propose([1, 2, 3, 4], 2, selective=True) == [5, 1]
    assert index.propose([1, 2, 3, 4, 1, 2], 1, selective=True) == [3]


def test_short_draft_rejection_keeps_valid_history_without_second_forward():
    class HistoryModel(CountingModel):
        supports_conv_history_rewind = True

        def init_conv_state_caches(self, *, max_slots, **kwargs):
            self.history = torch.zeros(max_slots, 1, 6)
            return [self.history]

        def __call__(self, inputs, *, conv_slots, kv_lens, **kwargs):
            self.calls.append(inputs.tolist())
            for row, slot in enumerate(conv_slots):
                tokens = inputs[row].float()
                self.history[slot, 0] = torch.cat((self.history[slot, 0], tokens))[-6:]
                for offset, token in enumerate(tokens):
                    pos = (kv_lens[row] + offset) % 3
                    self.ring.k_blocks[slot, 0, pos, 0] = token
                    self.ring.v_blocks[slot, 0, pos, 0] = -token
            return torch.nn.functional.one_hot(inputs + 1, 64).float()

    runtime = FakeRuntime()
    runtime.model = model = HistoryModel()
    executor = PagedModelExecutor(
        runtime, config(enable_speculative_decoding=True, speculative_num_tokens=2)
    )
    request = executor.build_request("a", "1 2 3 9 8 7 1", None, 12, 0)
    executor.initialize(request)
    executor.prefill(request)
    executor.decode([request])
    assert model.calls[1:] == [[[2, 3, 9]]]
    assert request.generated_ids == [2, 3, 4]
    assert request.live_kv_tokens == 9
    assert model.history[request.slot, 0].tolist() == [9, 8, 7, 1, 2, 3]
    assert model.ring.k_blocks[request.slot].flatten().tolist() == [1, 2, 3]
    assert model.ring.v_blocks[request.slot].flatten().tolist() == [-1, -2, -3]
