import pytest
import torch
from torch import nn

from config.settings import parse_settings
from lfm3.packed_bf16 import PackedLinear, pack_rows
from runtime import Lfm3Runtime


def test_all_bf16_patterns_roundtrip():
    # Shuffle to exercise all four code positions with both signs.
    order = torch.randperm(65536, generator=torch.Generator().manual_seed(42))
    original = order.to(torch.int16).reshape(32, 2048)
    words, counts, patches = pack_rows(original.view(torch.bfloat16))
    a, b, c = (words.int() & 65535).chunk(3, dim=1)
    d = (a >> 12) | ((b >> 12) << 4) | ((c >> 12) << 8)
    codes = torch.cat([a & 4095, b & 4095, c & 4095, d], dim=1)
    bits = (((codes & 2047) + (110 << 7)) | ((codes & 2048) << 4)).short()
    rows = torch.arange(len(words)).repeat_interleave(counts.long())
    bits[rows, patches & 65535] = (patches >> 16).short()
    assert torch.equal(bits, original)


def test_packed_opt_in():
    assert not parse_settings([], {}).runtime.packed_bf16
    assert parse_settings(["--packed-bf16"], {}).runtime.packed_bf16
    assert parse_settings([], {"LFM3_API_PACKED_BF16": "1"}).runtime.packed_bf16
    with pytest.raises(ValueError, match="CUDA"):
        Lfm3Runtime(device=torch.device("cpu"), packed_bf16=True)
    with pytest.raises(ValueError, match="width"):
        PackedLinear(nn.Linear(516, 2, bias=False, dtype=torch.bfloat16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("width", [2048, 7680])
@torch.no_grad()
def test_packed_cuda(width):
    pytest.importorskip("triton")
    layer = nn.Linear(width, 37, bias=False, device="cuda", dtype=torch.bfloat16)
    layer.weight[0].fill_(0.125)
    layer.weight[1, :300] = -2.0
    layer.weight[2, -1] = 2**-20
    packed = PackedLinear(layer)
    assert packed.weight is layer.weight
    assert list(packed.state_dict()) == ["weight"]
    x = layer.weight.new_zeros(1, 1, width * 2)[..., ::2]
    for col in (0, 299, width // 4, width // 2, 3 * width // 4, width - 1):
        x.zero_()
        x[..., col] = 1
        assert torch.equal(packed(x).flatten(), layer.weight[:, col])
    x.normal_()
    torch.testing.assert_close(packed(x), layer(x), atol=0.002, rtol=0.01)
    batch = x.expand(2, -1, -1)
    assert torch.equal(packed(batch), layer(batch))
    layer.weight.fill_(0.125)
    uniform = PackedLinear(layer)
    assert uniform.patches.numel() == 0
    assert torch.equal(uniform(torch.ones_like(x)), layer(torch.ones_like(x)))
