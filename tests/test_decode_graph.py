"""Single-request CUDA graph execution must advance all hybrid state once."""

import pytest
import torch
from test_round_robin import FakeRuntime

from config.settings import parse_settings
from inference import EngineConfig
from inference.executor import PagedModelExecutor
from lfm3.decode_graph import DecodeGraph, decode_bound
from lfm3.model import LFM3_CONFIG_1_7B, Lfm3Model


def test_graph_opt_in_and_cpu_fallback():
    env = {"LFM3_API_ENABLE_DECODE_GRAPH": "true"}
    assert not EngineConfig().enable_decode_graph
    assert parse_settings([], env).runtime.enable_decode_graph
    assert not parse_settings(
        ["--no-enable-decode-graph"], env
    ).runtime.enable_decode_graph
    executor = PagedModelExecutor(FakeRuntime(), EngineConfig(enable_decode_graph=True))
    assert executor.decode_graph is None


@pytest.mark.parametrize("length", [1, 255, 256, 257, 512, 513, 1023, 1024, 1025, 8193])
def test_decode_bound_preserves_attention_dispatch(length):
    bound = decode_bound(length)
    assert length <= bound < length + 512
    assert (length >= 1024) == (bound >= 1024)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_decode_graph_rebinds_slots_pages_and_rope():
    torch.manual_seed(83)
    model = (
        Lfm3Model(
            dict(
                LFM3_CONFIG_1_7B,
                vocab_size=128,
                context_length=4096,
                emb_dim=64,
                hidden_dim=128,
                n_heads=4,
                n_kv_groups=2,
                head_dim=16,
                n_layers=3,
                sliding_window=16,
                layer_types=["conv", "sliding_attention", "full_attention"],
            )
        )
        .to(device="cuda", dtype=torch.bfloat16)
        .eval()
    )

    def allocate():
        return {
            "conv_state_caches": model.init_conv_state_caches(max_slots=2),
            "paged_kv_caches": model.init_paged_kv_caches(
                num_blocks=320,
                block_size=16,
                max_slots=2,
            ),
        }

    eager, captured = allocate(), allocate()
    runner = DecodeGraph(model, block_size=16)
    # Jump between requests and cross ring, page, graph and RoPE boundaries.
    for step, (pos, slot) in enumerate(
        [
            (14, 0),
            (15, 0),
            (16, 0),
            (0, 1),
            (1, 1),
            (17, 0),
            (256, 1),
            (257, 1),
            (258, 1),
            (2048, 0),
            (2049, 0),
            (2050, 0),
            (18, 0),
            (19, 0),
            (20, 0),
        ]
    ):
        tokens = torch.tensor([[step + 3]], device="cuda")
        live = {
            "kv_lens": torch.tensor([pos], device="cuda"),
            "block_tables": torch.arange(
                160 * slot, 160 * slot + pos // 16 + 1, device="cuda"
            )[None],
            "conv_slots": torch.tensor([slot], device="cuda"),
        }
        expected = model(tokens, **eager, **live, max_seq_len=pos + 1)
        actual = runner(tokens, {**captured, **live}, pos + 1)
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
        assert actual.argmax().item() == expected.argmax().item()
        torch.testing.assert_close(
            captured["conv_state_caches"][0],
            eager["conv_state_caches"][0],
            rtol=0,
            atol=0,
        )
        for a, b in zip(captured["paged_kv_caches"][1:], eager["paged_kv_caches"][1:]):
            torch.testing.assert_close(a.k_blocks, b.k_blocks, atol=0.02, rtol=0.02)
            torch.testing.assert_close(a.v_blocks, b.v_blocks, atol=0.02, rtol=0.02)
    assert runner.graph is not None
