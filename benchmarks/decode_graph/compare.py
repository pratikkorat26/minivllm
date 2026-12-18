"""Compare ordinary per-token BF16 execution with CUDA Graph replay."""

import asyncio
import json
import statistics
import time

import torch

from benchmark_lfm3 import _build_exact_prompt
from benchmarks.single_request.compare import PROMPTS
from inference import EngineConfig, GenerateRequest, LLMEngine, SamplingConfig
from runtime import Lfm3Runtime


async def main():
    runtime = Lfm3Runtime(device=torch.device("cuda"), compile_model=False)
    engines = {
        mode: LLMEngine(
            runtime,
            EngineConfig(
                max_new_tokens=96,
                max_concurrent_requests=1,
                max_kv_cache_tokens=8192,
                sampling=SamplingConfig(temperature=0, repetition_penalty=1),
                enable_decode_graph=mode == "graph",
            ),
        )
        for mode in ("eager", "graph")
    }
    rows = []

    async def measure(name, prompt, repeats, sampling=None, *, reset_rope=False):
        # Both engines share a model. RoPE growth can change buffer dtype
        # during prefill, so use identical starting buffers for a cold pair.
        if reset_rope:
            initial = [
                (rope, rope.cos_cached, rope.sin_cached, rope.max_seq_len_cached)
                for rope in (runtime.model.rope_full, runtime.model.rope_sliding)
            ]
        pairs = []
        for rep in range(repeats):
            pair = {}
            order = ("graph", "eager") if rep % 2 else ("eager", "graph")
            for mode in order:
                if reset_rope:
                    for rope, cos, sin, size in initial:
                        rope.cos_cached, rope.sin_cached = cos, sin
                        rope.max_seq_len_cached = size
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = await engines[mode].generate(
                    GenerateRequest(f"{name}-{rep}", prompt, sampling=sampling)
                )
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                assert result.token_ids and not result.error_message, result
                pair[mode] = result.token_ids
                rows.append(
                    {
                        "prompt": name,
                        "rep": rep,
                        "mode": mode,
                        "tokens": len(result.token_ids),
                        "elapsed_ms": 1000 * elapsed,
                        "decode_ms": 1000 * result.decode_s / result.decode_steps,
                    }
                )
            pairs.append(pair["graph"] == pair["eager"])
        return dict(
            equal=pairs,
            **{
                mode: {
                    key: statistics.median(
                        row[key]
                        for row in rows
                        if row["mode"] == mode and row["prompt"] == name
                    )
                    for key in ("elapsed_ms", "decode_ms")
                }
                for mode in engines
            },
        )

    try:
        # Warm CUDA libraries once. The graph engine is still completely cold.
        await engines["eager"].generate(
            GenerateRequest("warmup", PROMPTS["chat"], max_new_tokens=32)
        )
        summary = {"first_capture": await measure("first_capture", PROMPTS["chat"], 1)}
        for name, prompt in PROMPTS.items():
            summary[name] = await measure(name, prompt, 4)
        summary["sampled"] = await measure(
            "sampled", PROMPTS["chat"], 4, SamplingConfig(seed=42)
        )
        prompt, _ = _build_exact_prompt(runtime.tokenizer, 4096)
        summary["long_capture"] = await measure(
            "long_capture", prompt, 1, reset_rope=True
        )
        summary["long"] = await measure("long", prompt, 4)
    finally:
        for worker in engines.values():
            await worker.shutdown()

    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "summary": summary,
                "samples": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
