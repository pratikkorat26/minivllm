# Shared-document prefix caching

Measured December 17, 2026 with LFM3-1.7B BF16 on an RTX 4070 Laptop.
Six distinct follow-up questions used a common 4,096-token document. The
first question warmed both engines and populated the enabled cache. It is
excluded from the medians. The two engines shared one eager model, kept
independent caches and ran serially in alternating order.

| Median per follow-up | Disabled | Enabled |
| --- | ---: | ---: |
| Time to first token | 752.2 ms | 30.8 ms |
| Total request latency | 1,135.5 ms | 385.3 ms |
| Prefill steps | 17 | 1 |

All six follow-ups hit the cache. The runner checks every greedy token ID
against uncached generation, including the warmup pair. Each question can
generate up to 32 tokens. Total latency includes tokenization through return
with CUDA synchronization. TTFT uses the engine's first-token timestamp.
These results measure repeated-prefix reuse. Unrelated prompts still require
full prefill, and the cache does not accelerate individual output tokens.

Run from the project root with the local checkpoint installed.

```bash
python -m benchmarks.hybrid_prefix.compare
```

[Raw samples](results.json) include the first request. The 16 checkpoints
at 256-token intervals use about 45 MiB for BF16 recurrent and ring state.
The shared full-attention pages occupy part of the existing KV pool. Choose
a cache size appropriate for the number of documents and available memory.
Use separate engine instances for separate trust domains.
