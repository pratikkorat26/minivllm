import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from lfm3 import kernels
from lfm3.attention_batch import AttentionBatch, masked_attention
from lfm3.kernels import triton as _triton, triton_rms_norm
from lfm3.paged_kv import PagedKVCache
from lfm3.paged_attention import can_use_paged_decode, paged_decode_attention
from lfm3.rope import rotate_half


def prefer_cudnn_attention(enabled: bool = True) -> bool:
    """Give cuDNN's fused SDPA kernel priority over the default backends.

    With an additive attention mask the default dispatcher prefers the
    memory-efficient kernel, even though cuDNN handles that mask several times
    faster on Ampere and newer GPUs.  The fused kernel reduces in a different
    order, so BF16 near-ties in greedy decoding can resolve differently, and
    repeated calls are not bitwise reproducible at some batch/context shapes.
    The option is therefore off by default; see the benchmark notes.  The
    setting is process-wide: choose it before constructing the first executor,
    because a later ``False`` cannot undo an installed priority.  Returns
    ``True`` when the priority was installed.
    """
    if not enabled or not torch.cuda.is_available():
        return False
    try:
        from torch.nn.attention import SDPBackend, _sdpa_kernel
    except ImportError:
        return False
    try:
        _sdpa_kernel(
            [
                SDPBackend.CUDNN_ATTENTION,
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.MATH,
            ],
            set_priority=True,
        )
    except (AttributeError, RuntimeError, TypeError):
        return False
    # The backend choice is baked into Inductor's generated graph.  Compile
    # artifacts written before this preference existed would otherwise be
    # reused under the same graph key, so keep cuDNN-built artifacts in their
    # own cache directory.  This is process-wide, like the backend priority.
    try:
        from torch._inductor.runtime.cache_dir_utils import cache_dir

        base = cache_dir()
        suffix = "minivllm-cudnn-attention"
        if not base.endswith(suffix):
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(base, suffix)
    except (ImportError, OSError, RuntimeError):
        pass
    return True


class RMSNorm(nn.Module):
    """LFM3 RMSNorm (unit-offset weight, computed in float32)."""

    def __init__(self, emb_dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _triton is not None and x.is_cuda and not torch.compiler.is_compiling():
            return triton_rms_norm(x, self.weight, self.eps)
        orig_dtype = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(dim=-1, keepdim=True)
        x_norm = (x_f * torch.rsqrt(var + self.eps)).to(orig_dtype)
        return self.weight * x_norm


class GroupedQueryAttention(nn.Module):
    """Paged GQA for LFM3 attention layers.

    Key differences from Gemma 3 attention: standard RMSNorm weights on Q/K,
    a sigmoid output gate per head, and per-layer-type RoPE (partial on full
    attention, full on sliding attention).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_groups: int,
        head_dim: int,
        rope=None,
        sliding_window: Optional[int] = None,
        norm_eps: float = 1e-5,
        dtype=None,
    ):
        super().__init__()
        if num_heads % num_kv_groups != 0:
            raise ValueError("num_heads must be divisible by num_kv_groups")

        self.num_heads = num_heads
        self.num_kv_groups = num_kv_groups
        self.group_size = num_heads // num_kv_groups
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.sliding_window = sliding_window
        self.rope = rope
        self.use_fused_paged_attention = (
            os.environ.get("LFM3_FUSED_PAGED_ATTENTION", "1") == "1"
        )
        # None selects the context-dependent heuristic; 1 forces single-pass.
        self.paged_attention_num_splits = None

        self.qkv_sizes = (
            num_heads * head_dim,
            num_kv_groups * head_dim,
            num_kv_groups * head_dim,
        )
        self.qkv_proj = nn.Linear(
            d_model, sum(self.qkv_sizes), bias=False, dtype=dtype
        )
        self.o_proj = nn.Linear(head_dim * num_heads, d_model, bias=False, dtype=dtype)
        self.gate_proj = nn.Linear(d_model, num_heads, bias=False, dtype=dtype)

        self.q_norm = RMSNorm(head_dim, eps=norm_eps)
        self.k_norm = RMSNorm(head_dim, eps=norm_eps)

    def _append_to_paged_cache(
        self,
        *,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        block_tables: torch.Tensor,
        kv_lens: torch.Tensor,
        paged_kv_cache: PagedKVCache,
        write_indices: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        # Storage is [physical block, KV head, token in block, head dim].
        batch_size, groups, query_len, dim = k_new.shape
        if write_indices is not None:
            flat_ids, flat_offsets = write_indices
        else:
            positions = kv_lens[:, None] + torch.arange(query_len, device=k_new.device)
            flat_ids = block_tables.gather(1, positions // paged_kv_cache.block_size).reshape(-1)
            flat_offsets = (positions % paged_kv_cache.block_size).reshape(-1)
        paged_kv_cache.k_blocks[flat_ids, :, flat_offsets, :] = (
            k_new.transpose(1, 2).reshape(-1, groups, dim)
        )
        paged_kv_cache.v_blocks[flat_ids, :, flat_offsets, :] = (
            v_new.transpose(1, 2).reshape(-1, groups, dim)
        )

    def _gather_batch_kv(
        self,
        *,
        block_tables: torch.Tensor,
        max_seq_len: int,
        paged_kv_cache: PagedKVCache,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(max_seq_len, device=block_tables.device)
        size = paged_kv_cache.block_size
        ids = block_tables[:, positions // size].clamp_min(0)
        return paged_kv_cache.gather(ids, positions % size)

    def _apply_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        kv_lens: torch.Tensor,
        max_seq_len: int,
        dtype: torch.dtype,
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.rope is None:
            return q, k
        if rope_cos_sin is not None:
            cos, sin = rope_cos_sin
        else:
            self.rope.ensure_capacity(max_seq_len, device=q.device)
            positions = kv_lens[:, None] + torch.arange(q.shape[2], device=q.device)
            cos = self.rope.cos_cached[positions].float().unsqueeze(1)
            sin = self.rope.sin_cached[positions].float().unsqueeze(1)
        q_f = q.float()
        k_f = k.float()
        q_rot = (q_f * cos) + (rotate_half(q_f) * sin)
        k_rot = (k_f * cos) + (rotate_half(k_f) * sin)
        return q_rot.to(dtype), k_rot.to(dtype)

    def forward(
        self,
        x: torch.Tensor,
        *,
        block_tables: torch.Tensor,
        kv_lens: torch.Tensor,
        paged_kv_cache: PagedKVCache,
        max_seq_len: Optional[int] = None,
        slots: Optional[torch.Tensor] = None,
        rope_cos_sin: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        batch: Optional[AttentionBatch] = None,
    ) -> torch.Tensor:
        batch_size, q_len, _ = x.shape

        if max_seq_len is None:
            max_seq_len = int(kv_lens.max().item()) + q_len
        packed = self.qkv_proj(x)
        if (
            kernels.HAS_GATHER
            and self.head_dim == 128
            and self.rope is not None
            and rope_cos_sin is not None
            and kernels.can_fuse_eager(packed)
            and packed.dtype == x.dtype
            and all(t.is_contiguous() and t.shape == (batch_size, 1, q_len, self.head_dim)
                    for t in rope_cos_sin)
        ):
            q, k, v = kernels.triton_qk_norm_rope(
                packed, self.q_norm.weight, self.k_norm.weight, *rope_cos_sin,
                self.num_heads, self.num_kv_groups, self.q_norm.eps,
            )
        else:
            q, k, v = packed.split(self.qkv_sizes, dim=-1)
            q = q.view(batch_size, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(batch_size, q_len, self.num_kv_groups, self.head_dim).transpose(1, 2)
            v = v.view(batch_size, q_len, self.num_kv_groups, self.head_dim).transpose(1, 2)
            q, k = self._apply_rope(
                self.q_norm(q), self.k_norm(k), kv_lens, max_seq_len,
                x.dtype, rope_cos_sin=rope_cos_sin,
            )

        if batch is None:
            batch = AttentionBatch(kv_lens, q_len, block_tables, slots, max_seq_len)
        if paged_kv_cache.sliding_window is not None:
            out = batch.sliding_attention(q, k, v, paged_kv_cache, self.scale)
        else:
            self._append_to_paged_cache(
                k_new=k,
                v_new=v,
                block_tables=block_tables,
                kv_lens=kv_lens,
                paged_kv_cache=paged_kv_cache,
                write_indices=batch.paged_writes(paged_kv_cache.block_size),
            )

            if (
                q_len >= 64
                and max_seq_len == q_len
                and (self.sliding_window is None or q_len <= self.sliding_window)
            ):
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, dropout_p=0.0,
                    is_causal=True, scale=self.scale, enable_gqa=True,
                )
            elif (
                self.use_fused_paged_attention
                and can_use_paged_decode(q)
                and max_seq_len >= 1024
            ):
                out = paged_decode_attention(
                    q,
                    cache=paged_kv_cache,
                    block_tables=block_tables,
                    kv_lens=kv_lens,
                    scale=self.scale,
                    sliding_window=self.sliding_window,
                    max_seq_len=max_seq_len,
                    num_splits=self.paged_attention_num_splits,
                )
            else:
                out = self._dense_attention(
                    q, block_tables, kv_lens, paged_kv_cache, max_seq_len,
                    k_new=k, v_new=v, batch=batch,
                )

        out = out.transpose(1, 2).reshape(
            batch_size, q_len, self.num_heads, self.head_dim
        )
        gate = torch.sigmoid(self.gate_proj(x)).unsqueeze(-1)
        out = (out * gate).reshape(batch_size, q_len, -1)
        return self.o_proj(out)

    def _dense_attention(
        self, q, block_tables, kv_lens, paged_kv_cache, max_seq_len,
        *, k_new: Optional[torch.Tensor] = None, v_new: Optional[torch.Tensor] = None,
        batch: AttentionBatch | None = None,
    ):
        """Portable prefill/decode fallback using dense gathered KV and SDPA."""
        batch_size, _, q_len, _ = q.shape
        if (
            batch_size == 1
            and q_len >= 64
            and self.sliding_window is None
            and k_new is not None
            and v_new is not None
            and q.is_cuda
            and q.dtype in (torch.float16, torch.bfloat16)
            and not torch.compiler.is_compiling()
            and max_seq_len > q_len
        ):
            kv_len = max_seq_len - q_len
            k_pref, v_pref = self._gather_batch_kv(
                block_tables=block_tables,
                max_seq_len=kv_len,
                paged_kv_cache=paged_kv_cache,
            )
            # FlashAttention supports GQA directly for both partitions.
            # Keep the prefix compact even for many thousands of cached tokens.
            o1, lse1 = torch.ops.aten._scaled_dot_product_flash_attention(
                q, k_pref, v_pref, dropout_p=0.0, is_causal=False, scale=self.scale
            )[:2]
            o2, lse2 = torch.ops.aten._scaled_dot_product_flash_attention(
                q, k_new, v_new, dropout_p=0.0, is_causal=True, scale=self.scale
            )[:2]
            m = torch.maximum(lse1, lse2)
            w1 = torch.exp(lse1 - m).unsqueeze(-1)
            w2 = torch.exp(lse2 - m).unsqueeze(-1)
            return ((o1.float() * w1 + o2.float() * w2) / (w1 + w2)).to(q.dtype)

        if batch is None:
            batch = AttentionBatch(kv_lens, q_len, block_tables, None, max_seq_len)
        k_cache, v_cache, attn_mask = batch.dense_inputs(
            paged_kv_cache, self.sliding_window, q.dtype
        )
        return masked_attention(q, k_cache, v_cache, attn_mask, self.scale)
