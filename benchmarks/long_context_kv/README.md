# Long-context KV gathering experiment

The dense SDPA path gathers paged keys and values before attention. This
experiment profiles the existing path and tests a block-wise gather built from
ordinary PyTorch indexing, permutation and reshape. It is a diagnostic
monkeypatch, **not enabled in the engine**; no handwritten kernels or reduced
precision are used. The model and production defaults are unchanged.

## Profile

On the RTX 4070 Laptop 8 GB, BF16, compiled, default attention backend, one
request with an 8,118-token prompt and S8 greedy decode, a profiler trace of two
decode calls (16 generated tokens) recorded approximately 298 ms of summed GPU
kernel time. Roughly 245 ms was in two dominant GEMV kernel families, 42 ms in
memory-efficient attention and 9 ms in a fused kernel whose name includes
gather, indexing and mask construction. The fused 9 ms is **not an isolated KV
gather measurement**; it includes other operations. Profiler overhead and
overlap mean these numbers are diagnostic, not serving latency. A breakdown is
in `profile_kernel_summary.json`.

## Block-wise gather candidate

The candidate gathers complete physical blocks and reshapes them to dense KV;
sliding-window attention continues to use the original path. A standalone
compiled gather microbenchmark returned bit-identical gathered tensors for the
three tested shapes. Approximate times per K+V gather:

| Batch / context | Existing | Block-wise |
|---|---:|---:|
| 1 / 8,192 | 282 µs | 254 µs |
| 128 / 1,024 | 5,489 µs | 5,111 µs |
| 256 / 128 | 1,267 µs | 1,246 µs |

These isolate an operation and use allocated random caches, not the complete
model. The candidate also changes the output tensor strides, which may affect
attention dispatch and performance.

The end-to-end comparison used the existing 8,118-token prompt, one request,
64 output tokens, S8, three measured waves after warmup, the default attention
backend and the performance power profile:

| Measurement | Existing | Block-wise |
|---|---:|---:|
| End-to-end output tokens/s | 31.21 | 31.04 |
| Median worker decode chunk | 150.06 ms | 150.69 ms |
| Median TTFT across waves | 0.863 s | 0.872 s |

All three greedy output hashes matched across both variants. No full quality
audit was run because the candidate was not adopted. With one run per variant
and unlocked clocks and temperature, the small measured differences may be
noise. The standalone gather improvement did not translate into an end-to-end
gain in this workload; no production change is justified on this evidence.
Results and GPU telemetry are in `kv_old.*` and `kv_new.*`. This does not rule
out improvements for other batch sizes, context lengths or cache layouts.

## Exact 16K prompt boundary

An additional run used exactly 16,384 input tokens including the chat template,
one request, 64 output tokens, S8, default attention and 32,768 reserved KV
tokens. The prompt repeats the original 8K text twice and appends 159 ` test`
tokens; this is a repeated-text performance workload, not a quality benchmark.
With the first generated token fed back into decode, the executor rounds its
maximum sequence length up to a **32,768-token** bucket. Thus this run measures
the cost of crossing the 16K boundary, including substantial padded attention
and gathering—not just processing 16K valid tokens.

| Measurement | Existing | Block-wise |
|---|---:|---:|
| End-to-end output tokens/s | 16.94 | 16.96 |
| Median worker decode chunk | 228.23 ms | 227.83 ms |
| Median TTFT across waves | 1.976 s | 1.977 s |
| Peak CUDA allocated | 4.13 GiB | 4.13 GiB |

Each variant ran three measured waves after five warmup waves; all six greedy
hashes were identical, and neither variant compiled or captured during the
measured waves. One run per variant and unlocked clocks/temperatures mean the
0.1% throughput difference is not evidence of a gain. At B=1/S=32,768, a
separate compiled K+V gather microbenchmark measured 1,463 µs for the existing
gather and 1,251 µs for the candidate, with bit-identical outputs; this isolated
speedup again did not translate to the end-to-end run. Raw waves and GPU
telemetry are in `kv16_old.*` and `kv16_new.*`.

The original ~8K runs above did not cross the 8,192 bucket boundary during
decode. Their end-to-end numbers also include prefill, so they should not be
interpreted as a pure decode-only scaling comparison with this 16K run.

## 32K boundary and intermediate bucket

Using the same default backend, S8 and one request, compare a 32,704-token
prompt (64 generated tokens remain within the 32,768 bucket) with an exact
32,768-token prompt (decode normally rounds up to 65,536). Both reserve 33,024
KV tokens. The prompt repeats the existing synthetic long text four times with
additional ` test` tokens; this is not a quality benchmark.

The candidate monkeypatch keeps all existing bucketing through 32K and rounds
larger maximum sequence lengths up in 4,096-token increments. At this boundary
it uses a 36,864-token attention/gather shape rather than 65,536. Physical KV
reservation and block-table width remain managed by the existing executor.
This is an experiment, **not a production change**.

| Measurement | 32,704 prompt, current | 32,768 prompt, current | 32,768 prompt, intermediate |
|---|---:|---:|---:|
| End-to-end output tokens/s | 9.37 | 8.34 | 9.49 |
| Median S8 worker decode chunk | 235.69 ms | 339.05 ms | 236.72 ms |
| Median TTFT across waves | 4.982 s | 5.002 s | 4.786 s |
| Peak CUDA allocated | 4.23 GiB | 4.29 GiB | 4.22 GiB |
| Unique Dynamo graphs after warmup | 7 | 9 | 9 |

All nine measured waves produced 64 tokens and the same greedy output hash;
no compilation or capture occurred during measurement. Each variant is one
fresh process with three measured waves after five warmup waves. The two
boundary prompts are similar but not identical, and unlocked clocks and
temperatures may affect timings. The candidate's **13.8% end-to-end** and
**30.2% decode-chunk latency** improvements are relative to the exact-32K
current run, not a guarantee across workloads. Other prompt lengths, longer
generation, ragged batches, graph-count growth, KV correctness and output
quality still require validation before adoption. Raw waves and telemetry are
in `kv32_below.*`, `kv32_exact.*` and `kv32_intermediate.*`.

## Reproduction

Run from the repository root with the performance power profile. The wrapper
uses the recorded long prompt, S8, and the existing handoff harness.

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 LFM3_FUSED_PAGED_ATTENTION=0 \
  python benchmarks/long_context_kv/gather_microbenchmark.py

OUT=/tmp/opencode/kv_old.json OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  LFM3_FUSED_PAGED_ATTENTION=0 python \
  benchmarks/long_context_kv/serving_experiment.py
```

Repeat the serving command with `KV_BLOCK_GATHER=1` and a different `OUT` path
to enable the experimental monkeypatch. Neither command changes server defaults.
Add `KV_PROMPT_TOKENS=16384` to either serving command for the exact 16K
experiment; the wrapper raises its KV budget to 32,768 for that case.
Use `KV_PROMPT_TOKENS=32704` or `32768` for the 32K boundary runs; the wrapper
reserves 33,024 KV tokens. Add `KV_INTERMEDIATE_BUCKET=1` for the intermediate
bucket candidate. Its monkeypatch changes only the diagnostic process.
