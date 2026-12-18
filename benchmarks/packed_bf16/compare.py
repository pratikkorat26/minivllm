"""Alternate two independent CUDA graphs sharing a single resident model."""

import asyncio
import json
import sys
import time

import torch

from benchmarks.single_request.compare import PROMPTS
from inference import EngineConfig, GenerateRequest, LLMEngine, SamplingConfig
from lfm3.packed_bf16 import PackedLinear, pack_model
from runtime import Lfm3Runtime


async def main():
    rt = Lfm3Runtime(device=torch.device("cuda"), compile_model=False)
    torch.cuda.synchronize()
    start = time.perf_counter()
    pack_model(rt.model)
    torch.cuda.synchronize()
    layers = [m for m in rt.model.modules() if isinstance(m, PackedLinear)]
    result = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "packing_s": time.perf_counter() - start,
        "dense_bytes": sum(m.weight.nbytes for m in layers),
        "packed_bytes": sum(
            m.words.nbytes + m.offsets.nbytes + m.patches.nbytes for m in layers
        ),
    }
    print(result, file=sys.stderr, flush=True)
    engines = {
        mode: LLMEngine(
            rt,
            EngineConfig(
                max_new_tokens=96,
                max_concurrent_requests=1,
                max_kv_cache_tokens=2048,
                enable_decode_graph=True,
                sampling=SamplingConfig(temperature=0, repetition_penalty=1),
            ),
        )
        for mode in ("dense", "packed")
    }
    rows = []
    try:
        for i in range(-1, 4):
            for name, prompt in PROMPTS.items():
                if i < 0 and name != "chat":
                    continue
                pair = {}
                for mode in list(engines)[:: (-1 if i % 2 else 1)]:
                    for m in layers:
                        m.enabled = mode == "packed"
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    r = await engines[mode].generate(
                        GenerateRequest(f"{i}-{name}", prompt)
                    )
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - t
                    assert r.token_ids and not r.error_message, r
                    pair[mode] = r.token_ids
                    rows.append(
                        {
                            "rep": i,
                            "name": name,
                            "mode": mode,
                            "ms": elapsed * 1e3,
                            "tps": r.decode_steps / r.decode_s,
                            "tokens": len(r.token_ids),
                        }
                    )
                rows[-1]["equal"] = pair["dense"] == pair["packed"]
                print(rows[-2:], file=sys.stderr, flush=True)
    finally:
        for e in engines.values():
            await e.shutdown()
    result["samples"] = rows
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
