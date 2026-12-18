"""Run from the project root with python -m benchmarks.hybrid_prefix.compare."""

import asyncio
import json
import statistics
import time

import torch

from inference import EngineConfig, GenerateRequest, LLMEngine, SamplingConfig
from runtime import Lfm3Runtime


async def main():
    runtime = Lfm3Runtime(device=torch.device("cuda"), use_instruct_model=False)
    document = "".join(
        f"Station {n} recorded a peak temperature of {n % 37} degrees on Tuesday.\n"
        for n in range(400)
    )
    document = runtime.tokenizer.decode(runtime.tokenizer.encode(document)[:4096])

    def engine(enabled):
        return LLMEngine(
            runtime,
            EngineConfig(
                use_instruct_model=False,
                sampling=SamplingConfig(temperature=0, repetition_penalty=1),
                max_new_tokens=32,
                max_concurrent_requests=2,
                max_kv_cache_tokens=8192,
                max_batch_tokens=256,
                enable_prefix_cache=enabled,
                max_prefix_cache_entries=16,
            ),
        )

    engines = {"off": engine(False), "on": engine(True)}
    samples = []
    try:
        for i, station in enumerate([1, 13, 52, 91, 143, 188, 235]):
            prompt = (
                document + f"\nWhat was the temperature at station {station}? Answer:"
            )
            results = {}
            order = list(engines) if i % 2 == 0 else list(reversed(engines))
            for mode in order:
                worker = engines[mode]
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = await worker.generate(GenerateRequest(str(i), prompt))
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                assert result.token_ids and not result.error_message, result
                results[mode] = result.token_ids
                samples.append(
                    dict(
                        station=station,
                        mode=mode,
                        warmup=i == 0,
                        prompt_tokens=len(runtime.tokenizer.encode(prompt)),
                        generated=len(result.token_ids),
                        prefill_steps=result.prefill_steps,
                        ttft_ms=result.ttft_s * 1000,
                        total_ms=elapsed * 1000,
                        hits=worker.stats().prefix_cache_hits,
                    )
                )
            assert results["off"] == results["on"], results
        assert engines["on"].stats().prefix_cache_hits == 6
    finally:
        for worker in engines.values():
            await worker.shutdown()
    summary = {
        mode: {
            key: statistics.median(
                row[key] for row in samples if row["mode"] == mode and not row["warmup"]
            )
            for key in ("ttft_ms", "total_ms", "prefill_steps")
        }
        for mode in engines
    }
    print(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                medians=summary,
                samples=samples,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
