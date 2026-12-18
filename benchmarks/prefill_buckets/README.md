# Mixed-length prefill batch bucketing experiment

This is a rejected experiment, not an engine configuration. The existing
scheduler remains unchanged. It tests whether limiting each already-compatible,
equal-token-length prefill cohort to the largest power-of-two number of real
requests improves compiled-shape reuse. The remainder goes back into the queue;
there are no dummy rows or token-length padding. The benchmark monkeypatches
selection in-process and uses the same S8 greedy configuration on both sides.

The existing decode padding mechanism cannot simply be reused for arbitrary
prefill chunks: it reserves one scratch KV block per padded lane, which may be
insufficient for a multi-token chunk. Token-length padding also requires correct
handling of per-request convolution state and KV writes.

## Result

On an RTX 4070 Laptop 8 GB, BF16, compiled, default attention backend,
256 requests with 64 output tokens and eight prompt variants (19–40 input
tokens), three warmed streaming waves:

| Measurement | Existing scheduler | Power-of-two real cohorts |
|---|---:|---:|
| End-to-end output tokens/s | 4,747 | 4,502 (-5.2%) |
| Median per-wave median TTFT | 0.401 s | 0.446 s |
| Dynamo unique graphs after warmup | 7 | 8 |
| Distinct observed (batch, chunk length) pairs | 11 | 20 |
| Prefill calls across warmup and measurement | 88 | 184 |

The two aggregate greedy token hashes differ: the scheduling and BF16 batch
shapes changed. No quality-parity claim is made for this rejected candidate.
Counters and shape observations include warmup and measured waves; throughput
excludes warmup. Both runs report no compilation or capture during measured
waves. This is one mixed workload and one run per variant, not a universal
conclusion about all bucketing strategies. Clock and temperature were not
locked. Raw results and sampled telemetry are alongside this report.

## Reproduce

Run from the repository root with the performance profile enabled. This
diagnostic harness is derived from `benchmarks/execution_timing/handoff.py` and
varies each prompt by appending `index % 8` copies of ` Explain clearly.`.

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 LFM3_FUSED_PAGED_ATTENTION=0 \
  python benchmarks/prefill_buckets/experiment.py \
  --batch-size 256 --output-tokens 64 --variant full --decode-steps 8 \
  --stream --require-platform-profile performance --repeats 3 \
  --output /tmp/opencode/mixed_prefill_baseline.json
```

Repeat with `PREFILL_BUCKET_EXPERIMENT=1` in the environment and a different
output path to enable cohort splitting. Warmup continues until compiler/capture
counters are quiet for two waves. No changes to server defaults are required.
