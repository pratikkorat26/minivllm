"""Lossless BF16 weight storage for single-row CUDA projections.

A code holds the sign, four biased exponent bits and the seven mantissa bits.
Zero codes denote exceptions, retained as original BF16 bits plus a column
index. Four equal row segments are interleaved into three 16-bit segments.
The decoder reconstructs FP32 operands in registers without a dense temporary.
"""

import torch
from torch import nn
from torch.nn import functional as F

from lfm3.kernels import tl, triton

# Biased exponents 110 through 125 cover most LFM3 projection weights.
BASE = 110 << 7


def pack_rows(weight):
    """Pack a contiguous BF16 matrix, returning words and CSR exceptions."""
    _, width = weight.shape
    if weight.dtype != torch.bfloat16 or width % 4 or width > 65536:
        raise ValueError(
            "expected BF16 rows of at most 65536 columns divisible by four"
        )
    bits = weight.view(torch.int16)
    magnitude = (bits & 0x7FFF) - BASE
    rare = (magnitude <= 0) | (magnitude >= 2048)
    code = (magnitude | ((bits >> 4) & 2048)).masked_fill_(rare, 0)
    a, b, c, d = code.chunk(4, dim=1)
    words = torch.cat(
        (a | (d << 12), b | ((d >> 4) << 12), c | ((d >> 8) << 12)), dim=1
    )
    counts = rare.sum(dim=1, dtype=torch.int32)
    row, col = rare.nonzero(as_tuple=True)
    exceptions = (bits[row, col].int() << 16) | col.int()
    return words, counts, exceptions


if triton is not None:

    @triton.jit
    def _expand(code, BIAS: tl.constexpr):
        bits = (((code & 2047) + BIAS) << 16) | ((code & 2048) << 20)
        return tl.where((code & 4095) == 0, 0.0, bits.to(tl.float32, bitcast=True))

    @triton.jit
    def _packed_gemv(
        X,
        W,
        Offsets,
        Exceptions,
        Out,
        K: tl.constexpr,
        BIAS: tl.constexpr,
        TILE: tl.constexpr,
    ):
        row = tl.program_id(0)
        i = tl.arange(0, TILE)
        a = tl.full((TILE,), 0.0, tl.float32)
        b = tl.full((TILE,), 0.0, tl.float32)
        c = tl.full((TILE,), 0.0, tl.float32)
        d = tl.full((TILE,), 0.0, tl.float32)
        stride: tl.constexpr = K // 4
        for j in range(0, stride, TILE):
            p = W + row * (stride * 3) + j + i
            w0 = tl.load(p, eviction_policy="evict_first").to(tl.uint32)
            w1 = tl.load(p + stride, eviction_policy="evict_first").to(tl.uint32)
            w2 = tl.load(p + 2 * stride, eviction_policy="evict_first").to(tl.uint32)
            # Mask each high nibble because signed word loads can sign-extend.
            w3 = ((w0 >> 12) & 15) | ((w1 >> 8) & 240) | ((w2 >> 4) & 3840)
            x = X + j + i
            a += _expand(w0, BIAS) * tl.load(x).to(tl.float32)
            b += _expand(w1, BIAS) * tl.load(x + stride).to(tl.float32)
            c += _expand(w2, BIAS) * tl.load(x + 2 * stride).to(tl.float32)
            d += _expand(w3, BIAS) * tl.load(x + 3 * stride).to(tl.float32)
        total = tl.sum(a + b + c + d, axis=0)
        start = tl.load(Offsets + row)
        end = tl.load(Offsets + row + 1)
        for pos in range(start, end, TILE):
            patch = tl.load(Exceptions + pos + i, pos + i < end, 0)
            value = (patch & -65536).to(tl.float32, bitcast=True)
            total += tl.sum(tl.load(X + (patch & 65535)).to(tl.float32) * value, axis=0)
        tl.store(Out + row, total)


class PackedLinear(nn.Module):
    """Keep the original shared weights for prefill and batched GEMM."""

    def __init__(self, linear):
        super().__init__()
        if (
            linear.bias is not None
            or linear.weight.dtype != torch.bfloat16
            or not 0 < linear.in_features <= 65536
            or linear.in_features % 512
        ):
            raise ValueError(
                "expected bias-free BF16 projection with width divisible by 512 and at most 65536"
            )
        self.bias = None
        self.weight = linear.weight
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.enabled = True
        words = self.weight.new_empty(
            (self.out_features, self.in_features // 4 * 3), dtype=torch.int16
        )
        counts, patches = [], []
        start = 0
        for chunk in self.weight.detach().split(4096):
            block, count, patch = pack_rows(chunk)
            words[start : start + len(chunk)].copy_(block)
            start += len(chunk)
            counts.append(count)
            patches.append(patch)
        offsets = F.pad(torch.cat(counts).cumsum(0, dtype=torch.int32), (1, 0))
        self.register_buffer("words", words, persistent=False)
        self.register_buffer("offsets", offsets, persistent=False)
        self.register_buffer("patches", torch.cat(patches), persistent=False)

    def forward(self, x):
        if (
            self.enabled
            and triton is not None
            and x.ndim
            and x.shape[-1] == self.in_features
            and x.device == self.weight.device
            and x.numel() == self.in_features
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
        ):
            out = x.new_empty(*x.shape[:-1], self.out_features)
            _packed_gemv[(self.out_features,)](
                x.contiguous(),
                self.words,
                self.offsets,
                self.patches,
                out,
                self.in_features,
                BASE,
                128,
                num_warps=2,
            )
            return out
        return F.linear(x, self.weight)


def pack_model(model):
    if triton is None:
        raise RuntimeError("Packed BF16 decode requires Triton")
    for name, layer in list(model.named_modules()):
        if (
            name
            and isinstance(layer, nn.Linear)
            and layer.bias is None
            and layer.in_features in (2048, 7680)
            and layer.out_features >= 2048
        ):
            parent, _, attr = name.rpartition(".")
            setattr(model.get_submodule(parent), attr, PackedLinear(layer))
