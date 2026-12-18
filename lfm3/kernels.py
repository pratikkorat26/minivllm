"""Fused Triton kernels for LFM3-1.7B eager & quantized execution."""

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU fallback
    triton = None
    tl = None

HAS_GATHER = hasattr(tl, "gather")


if triton is not None:

    @triton.jit
    def _normalize(x, weight, N: tl.constexpr, EPS: tl.constexpr):
        xf = x.to(tl.float32)
        variance = tl.sum(xf * xf, axis=0) / N
        unit = (xf * tl.rsqrt(variance + EPS)).to(x.dtype)
        return unit * weight.to(x.dtype)

    @triton.jit
    def _rms_norm_kernel(
        X, W, Out, N: tl.constexpr, EPS: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X + row * N + cols, mask=mask, other=0.0)
        w = tl.load(W + cols, mask=mask, other=0.0)
        tl.store(Out + row * N + cols, _normalize(x, w, N, EPS), mask=mask)

    @triton.jit
    def _residual_norm_kernel(
        X, Residual, PostWeight, PreWeight, Sum, Out,
        N: tl.constexpr, EPS: tl.constexpr,
    ):
        col = tl.arange(0, N)
        pos = tl.program_id(0) * N + col
        x = tl.load(X + pos)
        residual = tl.load(Residual + pos)
        # Round the weighted norm and residual sum separately, just as eager does.
        update = _normalize(x, tl.load(PostWeight + col), N, EPS).to(x.dtype)
        total = (residual + update).to(x.dtype)
        tl.store(Sum + pos, total)
        if PreWeight is not None:
            tl.store(Out + pos, _normalize(total, tl.load(PreWeight + col), N, EPS))

    @triton.jit
    def _qk_norm_rope_kernel(
        QKV, QWeight, KWeight, Cos, Sin, Q, K,
        H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr,
    ):
        # Each token row contains H query heads, G key heads and G values.
        row = tl.program_id(0)
        head = tl.program_id(1)
        col = tl.arange(0, D)
        x = tl.load(QKV + (row * (H + 2 * G) + head) * D + col)
        if head < H:
            weight = tl.load(QWeight + col)
        else:
            weight = tl.load(KWeight + col)
        y = _normalize(x, weight, D, EPS).to(x.dtype).to(tl.float32)
        partner = tl.gather(y, col ^ (D // 2), axis=0)
        rotated = tl.where(col < D // 2, -partner, partner)
        cos = tl.load(Cos + row * D + col).to(tl.float32)
        sin = tl.load(Sin + row * D + col).to(tl.float32)
        out = y * cos + rotated * sin
        if head < H:
            tl.store(Q + (row * H + head) * D + col, out)
        else:
            tl.store(K + (row * G + head - H) * D + col, out)

    @triton.jit
    def _swiglu_kernel(
        GateUp,
        Out,
        H: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_block = tl.program_id(1)
        cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < H
        base = row * (2 * H)
        gate = tl.load(GateUp + base + cols, mask=mask, other=0.0)
        up = tl.load(GateUp + base + H + cols, mask=mask, other=0.0)
        g_f = gate.to(tl.float32)
        silu_g = (g_f * tl.sigmoid(g_f)).to(gate.dtype)
        tl.store(Out + row * H + cols, silu_g * up, mask=mask)

    @triton.jit
    def _short_conv_decode_kernel(
        BCX,
        State,
        Slots,
        W,
        Bias,
        Out,
        H: tl.constexpr,
        KERNEL_SIZE: tl.constexpr,
        STATE_LEN: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        ch_block = tl.program_id(1)
        cols = ch_block * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = cols < H

        slot = tl.load(Slots + row)
        bcx_base = row * (3 * H)
        b = tl.load(BCX + bcx_base + cols, mask=mask, other=0.0)
        c = tl.load(BCX + bcx_base + H + cols, mask=mask, other=0.0)
        x_in = tl.load(BCX + bcx_base + 2 * H + cols, mask=mask, other=0.0)
        gated = (b.to(tl.float32) * x_in.to(tl.float32)).to(b.dtype)

        state_base = (slot * H + cols) * STATE_LEN
        w_base = cols * KERNEL_SIZE
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

        for k in tl.static_range(STATE_LEN):
            s_k = tl.load(State + state_base + k, mask=mask, other=0.0)
            w_k = tl.load(W + w_base + k, mask=mask, other=0.0)
            acc += s_k.to(tl.float32) * w_k.to(tl.float32)
            if k > 0:
                tl.store(State + state_base + (k - 1), s_k, mask=mask)

        tl.store(State + state_base + (STATE_LEN - 1), gated, mask=mask)
        w_last = tl.load(W + w_base + STATE_LEN, mask=mask, other=0.0)
        acc += gated.to(tl.float32) * w_last.to(tl.float32)
        if HAS_BIAS:
            acc += tl.load(Bias + cols, mask=mask, other=0.0).to(tl.float32)

        y = acc.to(b.dtype) * c
        tl.store(Out + row * H + cols, y, mask=mask)


def triton_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_shape = x.shape
    N = orig_shape[-1]
    x_2d = x.reshape(-1, N)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]
    out = torch.empty_like(x_2d)
    BLOCK_N = triton.next_power_of_2(N)
    _rms_norm_kernel[(M,)](x_2d, weight, out, N=N, EPS=eps, BLOCK_N=BLOCK_N)
    return out.reshape(orig_shape)


def can_fuse_eager(x: torch.Tensor) -> bool:
    """Both prefill and decode use contiguous rows for low-precision inference."""
    return (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and triton is not None
        and not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and x.is_contiguous()
    )


def triton_residual_norm(x, residual, post_weight, pre_weight, eps):
    """Compute the residual stream and the normalized FFN input together."""
    total = torch.empty_like(x)
    out = torch.empty_like(x) if pre_weight is not None else None
    width = x.shape[-1]
    _residual_norm_kernel[(x.numel() // width,)](
        x, residual, post_weight, pre_weight, total, out,
        N=width, EPS=eps, enable_fp_fusion=False,
    )
    return total, out


def triton_qk_norm_rope(qkv, q_weight, k_weight, cos, sin, heads, groups, eps):
    """Normalize and rotate packed token rows. The value slice remains a view."""
    batch, length, _ = qkv.shape
    dim = q_weight.numel()
    q = qkv.new_empty(batch, length, heads, dim)
    k = qkv.new_empty(batch, length, groups, dim)
    # Eager RoPE uses two FP32 multiplies followed by an add, without FMA.
    _qk_norm_rope_kernel[(batch * length, heads + groups)](
        qkv, q_weight, k_weight, cos, sin, q, k,
        H=heads, G=groups, D=dim, EPS=eps, enable_fp_fusion=False,
    )
    v = qkv[..., (heads + groups) * dim:].view(batch, length, groups, dim)
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


def triton_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    orig_shape = gate_up.shape
    H = orig_shape[-1] // 2
    x_2d = gate_up.reshape(-1, 2 * H)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]
    out = torch.empty((M, H), device=gate_up.device, dtype=gate_up.dtype)
    BLOCK_N = 1024
    grid = (M, triton.cdiv(H, BLOCK_N))
    _swiglu_kernel[grid](x_2d, out, H=H, BLOCK_N=BLOCK_N)
    return out.reshape(*orig_shape[:-1], H)


def triton_short_conv_decode(
    bcx: torch.Tensor,
    conv_state: torch.Tensor,
    slots: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    B = bcx.shape[0]
    H = bcx.shape[-1] // 3
    kernel_size = weight.shape[-1]
    state_len = kernel_size - 1
    if not bcx.is_contiguous():
        bcx = bcx.contiguous()
    out = torch.empty((B, H), device=bcx.device, dtype=bcx.dtype)
    BLOCK_C = 128
    grid = (B, triton.cdiv(H, BLOCK_C))
    _short_conv_decode_kernel[grid](
        bcx,
        conv_state,
        slots,
        weight,
        bias if bias is not None else bcx,
        out,
        H=H,
        KERNEL_SIZE=kernel_size,
        STATE_LEN=state_len,
        HAS_BIAS=bias is not None,
        BLOCK_C=BLOCK_C,
    )
    return out.unsqueeze(1)
