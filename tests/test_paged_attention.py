import pytest
import torch

from lfm3.attention import GroupedQueryAttention
from lfm3.paged_kv import PagedKVCache
from lfm3.rope import RotaryEmbedding, apply_rope_single


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("query_len", [1, 3, 9])
def test_window_gather_matches_full_history_for_ragged_chunks(device, query_len):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(21)
    window, context = 4, 32  # Context includes padding for compiled shapes.
    attention = GroupedQueryAttention(16, 4, 2, 4, sliding_window=window).to(device)
    cache = PagedKVCache.empty(
        num_blocks=24,
        num_kv_groups=2,
        block_size=4,
        head_dim=4,
        device=torch.device(device),
        dtype=torch.float32,
    )
    cache.k_blocks.normal_()
    cache.v_blocks.normal_()
    tables = torch.randperm(24, device=device).reshape(3, 8)
    lengths = torch.tensor([0, 5, 17], device=device)
    q = torch.randn(3, 4, query_len, 4, device=device)

    actual = attention._dense_attention(q, tables, lengths, cache, context)
    keys, values = attention._gather_batch_kv(
        block_tables=tables,
        max_seq_len=context,
        paged_kv_cache=cache,
    )
    scores = q @ keys.repeat_interleave(2, dim=1).transpose(-1, -2)
    scores *= attention.scale
    q_positions = (
        lengths[:, None, None] + torch.arange(query_len, device=device)[None, :, None]
    )
    k_positions = torch.arange(context, device=device)[None, None, :]
    blocked = (k_positions > q_positions) | (k_positions <= q_positions - window)
    scores.masked_fill_(blocked[:, None], float("-inf"))
    expected = scores.softmax(-1) @ values.repeat_interleave(2, dim=1)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("groups", [1, 2])
def test_physical_page_layout(groups):
    attention = GroupedQueryAttention(16, 4, groups, 4)
    cache = PagedKVCache.empty(
        num_blocks=5,
        num_kv_groups=groups,
        block_size=2,
        head_dim=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    keys = torch.arange(2 * groups * 3 * 4).reshape(2, groups, 3, 4).float()
    tables = torch.tensor([[3, 1], [4, 0]])
    lengths = torch.zeros(2, dtype=torch.long)
    attention._append_to_paged_cache(
        k_new=keys,
        v_new=-keys,
        block_tables=tables,
        kv_lens=lengths,
        paged_kv_cache=cache,
    )
    for row in range(2):
        for token in range(3):
            block = tables[row, token // 2]
            torch.testing.assert_close(
                cache.k_blocks[block, :, token % 2], keys[row, :, token]
            )
            torch.testing.assert_close(
                cache.v_blocks[block, :, token % 2], -keys[row, :, token]
            )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("window", [None, 3])
@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("fused", [False, True])
def test_ragged_decode_matches_independent_dense_attention(
    device, window, groups, fused
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(12)
    device = torch.device(device)
    attention = (
        GroupedQueryAttention(
            16,
            4,
            groups,
            4,
            rope=RotaryEmbedding(4, max_position_embeddings=32),
            sliding_window=window,
        )
        .to(device)
        .eval()
    )
    cache = PagedKVCache.empty(
        num_blocks=10,
        num_kv_groups=groups,
        block_size=2,
        head_dim=4,
        device=device,
        dtype=torch.float32,
    )
    attention.use_fused_paged_attention = fused
    tables = torch.tensor([[3, 1, 2, 0, 4], [9, 6, 8, 5, 7]], device=device)
    histories = [torch.randn(1, length, 16, device=device) for length in (4, 7)]
    with torch.inference_mode():
        for row, history in enumerate(histories):
            attention(
                history,
                block_tables=tables[row : row + 1],
                kv_lens=torch.zeros(1, device=device, dtype=torch.long),
                paged_kv_cache=cache,
            )
        inputs = torch.randn(2, 1, 16, device=device)
        actual = attention(
            inputs,
            block_tables=tables,
            kv_lens=torch.tensor([4, 7], device=device),
            paged_kv_cache=cache,
            max_seq_len=8,
        )
        expected = []
        for row, history in enumerate(histories):
            x = torch.cat([history, inputs[row : row + 1]], dim=1)
            qw, kw, vw = attention.qkv_proj.weight.split(attention.qkv_sizes, dim=0)
            q = attention.q_norm(
                torch.nn.functional.linear(x[:, -1:], qw)
                .view(1, 1, 4, 4)
                .transpose(1, 2)
            )
            k = attention.k_norm(
                torch.nn.functional.linear(x, kw).view(1, -1, groups, 4).transpose(1, 2)
            )
            v = torch.nn.functional.linear(x, vw).view(1, -1, groups, 4).transpose(1, 2)
            cos, sin = attention.rope.get_cos_sin(
                x.shape[1], device=device, dtype=torch.float32
            )
            q = apply_rope_single(q.float(), cos[-1:], sin[-1:]).to(x.dtype)
            k = apply_rope_single(k.float(), cos, sin).to(x.dtype)
            k = k.repeat_interleave(4 // groups, dim=1)
            v = v.repeat_interleave(4 // groups, dim=1)
            scores = (q @ k.transpose(-1, -2)) * attention.scale
            if window:
                scores[..., :-window] = float("-inf")
            out = torch.softmax(scores, dim=-1) @ v
            gate = torch.sigmoid(attention.gate_proj(x[:, -1:])).unsqueeze(-1)
            out = (out.transpose(1, 2) * gate).reshape(1, 1, 16)
            expected.append(attention.o_proj(out))
        torch.testing.assert_close(actual, torch.cat(expected), atol=2e-6, rtol=2e-5)


def test_bounded_sliding_ring_cache_matches_unbounded_attention():
    torch.manual_seed(33)
    window = 4
    attention = GroupedQueryAttention(
        16, 4, 2, 4, rope=RotaryEmbedding(4, max_position_embeddings=32), sliding_window=window
    ).eval()
    ring_cache = PagedKVCache.empty_sliding(
        max_slots=4, num_kv_groups=2, window_size=window, head_dim=4,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    paged_cache = PagedKVCache.empty(
        num_blocks=16, num_kv_groups=2, block_size=2, head_dim=4,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    slots = torch.tensor([3, 1])
    tables = torch.tensor([[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]])
    prefill = torch.randn(2, 6, 16)  # q_len=6 > window=4 exercises ring wraparound on prefill.
    with torch.inference_mode():
        ring_out = attention(
            prefill, block_tables=tables, kv_lens=torch.zeros(2, dtype=torch.long),
            paged_kv_cache=ring_cache, slots=slots, max_seq_len=6,
        )
        paged_out = attention(
            prefill, block_tables=tables, kv_lens=torch.zeros(2, dtype=torch.long),
            paged_kv_cache=paged_cache, max_seq_len=6,
        )
        torch.testing.assert_close(ring_out, paged_out, atol=2e-6, rtol=2e-5)
        for step in range(4):
            decode_in = torch.randn(2, 1, 16)
            kv_lens = torch.full((2,), 6 + step, dtype=torch.long)
            ring_step = attention(
                decode_in, block_tables=tables, kv_lens=kv_lens,
                paged_kv_cache=ring_cache, slots=slots, max_seq_len=7 + step,
            )
            paged_step = attention(
                decode_in, block_tables=tables, kv_lens=kv_lens,
                paged_kv_cache=paged_cache, max_seq_len=7 + step,
            )
            torch.testing.assert_close(ring_step, paged_step, atol=2e-6, rtol=2e-5)


def test_model_init_paged_kv_caches_bounds_sliding_layers():
    from lfm3.model import LFM3_CONFIG_1_7B, Lfm3Model

    model = Lfm3Model(
        dict(
            LFM3_CONFIG_1_7B,
            vocab_size=64, context_length=32, emb_dim=32, hidden_dim=64,
            n_heads=4, n_kv_groups=2, head_dim=8, n_layers=3,
            layer_types=["conv", "sliding_attention", "full_attention"],
            conv_kernel_size=3, sliding_window=4, dtype=torch.float32,
        )
    )
    caches = model.init_paged_kv_caches(num_blocks=8, block_size=2, max_slots=3)
    assert caches[0] is None
    assert caches[1].sliding_window == 4
    assert caches[1].k_blocks.shape == (3, 2, 4, 8)
    assert caches[2].sliding_window is None
    assert caches[2].k_blocks.shape == (8, 2, 2, 8)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dense_split_prefill_matches_masked_attention(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(41)
    attention = GroupedQueryAttention(16, 4, 2, 4, sliding_window=None).to(device).eval()
    cache = PagedKVCache.empty(
        num_blocks=8, num_kv_groups=2, block_size=16, head_dim=4,
        device=torch.device(device), dtype=torch.float32,
    )
    cache.k_blocks.normal_()
    cache.v_blocks.normal_()
    tables = torch.arange(8, device=device).unsqueeze(0)
    kv_lens = torch.tensor([32], device=device)
    q = torch.randn(1, 4, 64, 4, device=device)
    actual = attention._dense_attention(q, tables, kv_lens, cache, max_seq_len=96)

    keys, values = attention._gather_batch_kv(
        block_tables=tables, max_seq_len=96, paged_kv_cache=cache
    )
    q_pos = kv_lens[:, None, None] + torch.arange(64, device=device)[None, :, None]
    k_pos = torch.arange(96, device=device)[None, None, :]
    scores = (q @ keys.repeat_interleave(2, dim=1).transpose(-1, -2)) * attention.scale
    scores.masked_fill_((k_pos > q_pos)[:, None], float("-inf"))
    expected = scores.softmax(-1) @ values.repeat_interleave(2, dim=1)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_shared_ring_plan_matches_ragged_history_across_layers(device):
    from lfm3.attention_batch import AttentionBatch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(59)
    window = 8
    slots = torch.tensor([2, 0], device=device)
    caches = [
        PagedKVCache.empty_sliding(
            max_slots=3, num_kv_groups=1, window_size=window, head_dim=4,
            device=torch.device(device), dtype=torch.float32,
        )
        for _ in range(2)
    ]
    histories = [torch.randn(2, 2, 32, 4, device=device) for _ in caches]
    lengths = torch.tensor([0, 2], device=device)
    for cache, (keys, values) in zip(caches, histories):
        cache.k_blocks.normal_()
        cache.v_blocks.normal_()
        cache.k_blocks[0, 0, :2] = keys[1, :2]
        cache.v_blocks[0, 0, :2] = values[1, :2]

    # Padded short decode, partial prefix, wraparound, then a chunk larger than W.
    for length, bound in [(1, 4), (4, 7), (1, 8), (10, 18), (1, 32)]:
        positions = lengths[:, None] + torch.arange(length, device=device)
        batch = AttentionBatch(lengths, length, torch.empty(0, device=device), slots, bound)
        for cache, (keys, values) in zip(caches, histories):
            q = torch.randn(2, 2, length, 4, device=device)
            rows = torch.arange(2, device=device)[:, None]
            actual = batch.sliding_attention(
                q, keys[rows, positions][:, None], values[rows, positions][:, None],
                cache, 0.5,
            )
            distance = positions[:, :, None] - torch.arange(32, device=device)
            visible = (distance >= 0) & (distance < window)
            scores = (q @ keys[:, None].transpose(-1, -2)) * 0.5
            probs = scores.masked_fill(~visible[:, None], -torch.inf).softmax(-1)
            expected = probs @ values[:, None]
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        lengths += length
