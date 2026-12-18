"""Compare the CUDA fast paths to their unfused equivalents."""

import pytest
import torch
import torch.nn.functional as F

from lfm3 import kernels
from lfm3.attention import GroupedQueryAttention
from lfm3.attention_batch import masked_attention
from lfm3.paged_kv import PagedKVCache
from lfm3.rope import rotate_half

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("width", [65, 256])
def test_grouped_decode_ragged_mask(width):
    torch.manual_seed(13)
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn(4, 16, 1, 128, **opts)
    # Full pages are gathered in token-major order, rings in head-major order.
    k, v = torch.randn(2, 4, width, 4, 128, **opts).transpose(2, 3)
    if width == 256:
        k, v = k.contiguous(), v.contiguous()
    mask = torch.zeros(4, 1, 1, width, **opts)
    lengths = torch.tensor([1, 21, width - 1, width], device="cuda")
    mask.masked_fill_(
        torch.arange(width, device="cuda") >= lengths[:, None, None, None], -torch.inf
    )
    expected = F.scaled_dot_product_attention(q, k, v, mask, enable_gqa=True, scale=0.1)
    torch.testing.assert_close(masked_attention(q, k, v, mask, 0.1), expected)


@pytest.mark.skipif(not kernels.HAS_GATHER, reason="Triton gather required")
@pytest.mark.parametrize("length", [1, 37])
def test_packed_token_rows(length):
    torch.manual_seed(12)
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    packed = torch.randn(3, length, 24 * 128, **opts)
    qw, kw = torch.randn(2, 128, **opts)
    cos, sin = torch.randn(2, 3, 1, length, 128, device="cuda")
    actual = kernels.triton_qk_norm_rope(packed, qw, kw, cos, sin, 16, 4, 1e-5)
    q, k, v = packed.view(3, length, 24, 128).transpose(1, 2).split([16, 4, 4], 1)
    for result, x, weight in zip(actual[:2], (q, k), (qw, kw)):
        y = kernels.triton_rms_norm(x.contiguous(), weight, 1e-5).float()
        expected = (y * cos + rotate_half(y) * sin).to(x.dtype)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual[2], v, rtol=0, atol=0)


@pytest.mark.skipif(kernels.triton is None, reason="Triton required")
@pytest.mark.parametrize("pre_norm", [False, True])
def test_residual_rounding(pre_norm):
    torch.manual_seed(8)
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    x, residual = torch.randn(2, 3, 17, 2048, **opts)
    post, pre = torch.randn(2, 2048, **opts)
    total, out = kernels.triton_residual_norm(
        x, residual, post, pre if pre_norm else None, 1e-5
    )
    expected = residual + kernels.triton_rms_norm(x, post, 1e-5)
    torch.testing.assert_close(total, expected, rtol=0, atol=0)
    if pre_norm:
        torch.testing.assert_close(
            out, kernels.triton_rms_norm(expected, pre, 1e-5), rtol=0, atol=0
        )
    else:
        assert out is None


def test_chunked_flash_prefill_compact_kv():
    torch.manual_seed(17)
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    attention = GroupedQueryAttention(32, 16, 4, 128)
    cache = PagedKVCache.empty(
        num_blocks=12, num_kv_groups=4, block_size=16, head_dim=128, **opts
    )
    cache.k_blocks.normal_()
    cache.v_blocks.normal_()
    tables = torch.randperm(12, device="cuda")[None]
    lens = torch.tensor([127], device="cuda")
    q = torch.randn(1, 16, 65, 128, **opts)
    k, v = attention._gather_batch_kv(
        block_tables=tables, max_seq_len=192, paged_kv_cache=cache
    )
    actual = attention._dense_attention(
        q, tables, lens, cache, 192, k_new=k[:, :, 127:], v_new=v[:, :, 127:]
    )
    mask = torch.ones(65, 192, device="cuda", dtype=torch.bool).tril(127)
    expected = F.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), mask, enable_gqa=True
    )
    torch.testing.assert_close(actual.float(), expected, atol=0.005, rtol=0.02)
