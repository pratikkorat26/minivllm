"""Measure serial BF16 generation without prefix reuse. Run as a module."""

import asyncio
import json
import statistics
import sys
import time

import torch

from inference import EngineConfig, GenerateRequest, LLMEngine, SamplingConfig
from runtime import Lfm3Runtime

PROMPTS = {
    "chat": "Explain how a CPU cache works in simple terms. Give an example.",
    "code": "Write a Python function to merge two sorted lists without using sorted(). Include type hints and a short example.",
    "json": 'Generate a JSON array of 10 objects, with id from 1 to 10, each in this format: {"id": 1, "status": "active", "role": "user"}. Output only JSON.',
}


async def main():
    runtime = Lfm3Runtime(device=torch.device("cuda"), use_instruct_model=True)
    engines = {
        mode: LLMEngine(
            runtime,
            EngineConfig(
                max_new_tokens=96,
                max_concurrent_requests=1,
                max_kv_cache_tokens=2048,
                sampling=SamplingConfig(temperature=0, repetition_penalty=1),
                enable_speculative_decoding=mode == "speculative",
            ),
        )
        for mode in ("greedy", "speculative")
    }
    samples = []
    try:
        for worker in engines.values():
            await worker.generate(
                GenerateRequest("warmup", PROMPTS["json"], max_new_tokens=48)
            )
        for rep in range(3):
            for index, (name, prompt) in enumerate(PROMPTS.items()):
                results = {}
                for mode in list(engines)[:: (-1 if (rep + index) % 2 else 1)]:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    result = await engines[mode].generate(
                        GenerateRequest(f"{rep}-{name}", prompt)
                    )
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    assert result.token_ids and not result.error_message, result
                    results[mode] = result.token_ids
                    samples.append(
                        dict(
                            rep=rep,
                            prompt=name,
                            mode=mode,
                            tokens=len(result.token_ids),
                            elapsed_s=elapsed,
                            decode_tps=result.decode_steps / result.decode_s,
                        )
                    )
                samples[-1]["equal"] = results["greedy"] == results["speculative"]
                print(json.dumps(samples[-2:]), file=sys.stderr, flush=True)
    finally:
        for worker in engines.values():
            await worker.shutdown()
    medians = {
        name: {
            mode: {
                key: statistics.median(
                    row[key]
                    for row in samples
                    if row["mode"] == mode and row["prompt"] == name
                )
                for key in ("decode_tps", "elapsed_s")
            }
            for mode in engines
        }
        for name in PROMPTS
    }
    print(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                medians=medians,
                samples=samples,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
