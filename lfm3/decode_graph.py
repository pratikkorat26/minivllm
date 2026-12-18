"""Single-row BF16 model execution with one bounded CUDA graph per executor."""

import torch


def decode_bound(length: int) -> int:
    """Keep short dense attention and long paged attention on their own paths."""
    if length <= 256:
        return 256
    if length <= 512:
        return 512
    if length < 1024:
        return 1023
    return ((length + 511) // 512) * 512


class DecodeGraph:
    """Replay model work only. Sampling and token ownership stay with the caller."""

    def __init__(self, model, block_size):
        self.model = model
        self.block_size = block_size
        self.graph = None
        self.signature = None
        self.stream = None

    def __call__(self, tokens, metadata, length):
        bound = decode_bound(length)
        device = tokens.device
        ropes = (self.model.rope_full, self.model.rope_sliding)
        for rope in ropes:
            # Grow outside capture, and only when ordinary eager decode would.
            rope.ensure_capacity(length, device=device)
            bound = min(bound, rope.max_seq_len_cached)

        buffers = tuple(t for rope in ropes for t in (rope.cos_cached, rope.sin_cached))
        signature = (bound, *(id(t) for t in buffers))
        if signature != self.signature:
            self.graph = None
            self.signature = None
            # Hold the old addresses until their graph is discarded, even if
            # another forward on this model grows the RoPE buffers.
            self.rope_buffers = buffers
            self.tokens = torch.empty_like(tokens)
            self.inputs = metadata.copy()
            self.inputs["block_tables"] = tokens.new_zeros(
                1, (bound + self.block_size - 1) // self.block_size
            )
            for key in ("kv_lens", "conv_slots"):
                self.inputs[key] = torch.empty_like(metadata[key])
            if self.stream is None:
                self.stream = torch.cuda.Stream(device=device)

        # Reservations may be larger than this graph, or end before its padded
        # width. Only the live pages can be addressed by an unmasked position.
        table = self.inputs["block_tables"]
        source = metadata["block_tables"]
        width = min(table.shape[1], source.shape[1])
        table[:, :width].copy_(source[:, :width])
        self.tokens.copy_(tokens)
        for key in ("kv_lens", "conv_slots"):
            self.inputs[key].copy_(metadata[key])

        if self.signature is None:
            # Warm up with a real decode step. Advancing twice would corrupt
            # the convolution state and the sliding-window ring.
            current = torch.cuda.current_stream(device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                out = self.model(self.tokens, max_seq_len=bound, **self.inputs)
            current.wait_stream(self.stream)
            out.record_stream(current)
            self.signature = signature
            return out

        if self.graph is None:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                self.logits = self.model(self.tokens, max_seq_len=bound, **self.inputs)
            self.graph = graph
        self.graph.replay()
        return self.logits
