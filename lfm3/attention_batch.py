"""Cache addressing and masks shared by attention layers for one forward."""

import torch
import torch.nn.functional as F

from lfm3.paged_kv import PagedKVCache


def masked_attention(q, k, v, mask, scale):
    """Share one KV head across its queries in a single SDPA tile at decode."""
    batch, heads, length, dim = q.shape
    groups = k.shape[1]
    if length == 1 and q.is_cuda and batch >= 4 and heads > groups:
        # All heads see the same [B, 1, 1, S] mask. Using the query-length
        # axis for sibling heads avoids expanding K/V or rereading them per head.
        grouped = q.reshape(batch, groups, heads // groups, dim)
        out = F.scaled_dot_product_attention(grouped, k, v, attn_mask=mask, scale=scale)
        return out.reshape_as(q)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, scale=scale, enable_gqa=True
    )


class AttentionBatch:
    def __init__(
        self,
        kv_lens: torch.Tensor,
        q_len: int,
        block_tables: torch.Tensor,
        slots: torch.Tensor | None,
        max_seq_len: int,
    ):
        self.kv_lens = kv_lens
        self.positions = kv_lens[:, None] + torch.arange(q_len, device=kv_lens.device)
        self.tables = block_tables
        self.slots = slots
        self.max_seq_len = max_seq_len
        self._ring_slots = slots
        self._writes = {}
        self._rings = {}
        self._reads = {}

    def paged_writes(self, block_size: int):
        if block_size not in self._writes:
            self._writes[block_size] = (
                self.tables.gather(1, self.positions // block_size).flatten(),
                (self.positions % block_size).flatten(),
            )
        return self._writes[block_size]

    def dense_inputs(self, cache: PagedKVCache, window: int | None, dtype):
        """Materialize layer-specific KV using shared page indices and causal mask."""
        size = cache.block_size
        key = (size, window, dtype)
        if key not in self._reads:
            queries = self.positions[:, :, None]
            width = self.max_seq_len
            if window is not None and width > window:
                # Each row needs only the union of its queries' visible windows.
                width = min(width, window + self.positions.shape[1] - 1)
                start = (self.positions[:, :1] - window + 1).clamp_min(0)
                keys = start + torch.arange(width, device=queries.device)
                read = keys.clamp_max(self.max_seq_len - 1)
                ids = self.tables.gather(1, read // size)
                keys = keys[:, None, :]
            else:
                read = keys = torch.arange(width, device=queries.device)
                ids = self.tables[:, read // size]
            blocked = keys > queries
            if window is not None:
                blocked = blocked | (keys <= queries - window)
            mask = torch.zeros_like(blocked, dtype=dtype).masked_fill_(
                blocked, -torch.inf
            )
            self._reads[key] = ids.clamp_min(0), read % size, mask[:, None]
        ids, offsets, mask = self._reads[key]
        return (*cache.gather(ids, offsets), mask)

    def sliding_attention(self, q, k, v, cache: PagedKVCache, scale: float):
        window = cache.sliding_window
        key = (window, q.dtype)
        if key not in self._rings:
            if self._ring_slots is None:
                self._ring_slots = torch.arange(q.shape[0], device=q.device)
            self._rings[key] = _RingPlan(
                self.positions, self.max_seq_len, window, q.dtype
            )
        return self._rings[key].apply(q, k, v, cache, self._ring_slots, scale)


class _RingPlan:
    """Only addresses and masks are shared. Each layer owns its keys and values."""

    def __init__(self, positions, max_seq_len, window, dtype):
        _, length = positions.shape
        self.write = positions[:, -window:] % window
        self.previous = None
        self.causal = False
        self.mask = None
        if length == 1:
            # Until wraparound, only this prefix of the physical ring can be live.
            # The bound can include graph padding, so still mask each row.
            self.width = min(max_seq_len, window)
            keys = torch.arange(self.width, device=positions.device)
            blocked = keys > positions
            blocked = blocked[:, None, None, :]
        elif max_seq_len == length and 64 <= length <= window:
            self.causal = True
            return
        else:
            prior = min(max_seq_len - length, window - 1)
            keys = positions
            if prior:
                offsets = torch.arange(-prior, 0, device=positions.device)
                prev = positions[:, :1] + offsets
                self.previous = prev.clamp_min(0) % window
                keys = torch.cat((prev, positions), dim=1)
            keys = keys[:, None, :]
            queries = positions[:, :, None]
            # Every query precedes its row's end, so causality also masks padding.
            blocked = (keys > queries) | (keys <= queries - window) | (keys < 0)
            blocked = blocked[:, None, :, :]
        self.mask = torch.zeros_like(blocked, dtype=dtype).masked_fill_(
            blocked, -torch.inf
        )

    def apply(self, q, k, v, cache, slots, scale):
        kb, vb = cache.k_blocks, cache.v_blocks
        if q.shape[2] == 1:
            pos = self.write[:, 0]
            kb[slots, :, pos, :] = k[:, :, 0, :]
            vb[slots, :, pos, :] = v[:, :, 0, :]
            k = kb[slots, :, : self.width, :]
            v = vb[slots, :, : self.width, :]
        else:
            # Read the prefix before writes can overwrite it. For long chunks
            # only the final window survives, with one write per physical slot.
            rows = slots[:, None]
            if self.previous is not None:
                prev_k = kb[rows, :, self.previous, :].transpose(1, 2)
                prev_v = vb[rows, :, self.previous, :].transpose(1, 2)
            n = self.write.shape[1]
            kb[rows, :, self.write, :] = k[:, :, -n:, :].transpose(1, 2)
            vb[rows, :, self.write, :] = v[:, :, -n:, :].transpose(1, 2)
            if self.previous is not None:
                k = torch.cat((prev_k, k), dim=2)
                v = torch.cat((prev_v, v), dim=2)
        if self.causal:
            return F.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=scale, enable_gqa=True
            )
        return masked_attention(q, k, v, self.mask, scale)
