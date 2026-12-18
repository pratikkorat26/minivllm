# Measurements and methodology

## Current model: LFM3-1.7B

The runtime currently supports `LiquidAI/LFM3-1.7B` only. The original `engine.json`
and `attention.json` files predate the LFM3 migration and are retained in the
**historical Gemma measurements** section below. They are not LFM3 results.

See [packed BF16](packed_bf16/README.md) for single-request weight bandwidth measurements.

See [CUDA Graph execution](decode_graph/README.md) for ordinary one-token decode.

See [single-request decode](single_request/README.md) for greedy and speculative runs without prefix reuse.

See [shared-document prefix caching](hybrid_prefix/README.md) and
[grouped decode and fused prompt processing](grouped_decode/README.md) for the December 17 CUDA measurements.

### Executor refactor (December 12, 2026)

This [paired check](executor_refactor.json) isolates the executor refactor from
the earlier attention changes below. Both engines shared the same loaded
LFM3-1.7B model with separate caches. Each wave ran alone, with CUDA synchronized
before and after generation. Each workload used two warmup pairs and six measured
pairs, alternating which engine went first. Both versions used the same prompt
per row. Seeded sampling used the default sampling parameters and seed 100 plus
the row index. Greedy sampling used temperature 0 and repetition penalty 1.

| Batch | Sampling | Original median output tok/s | Refactored median output tok/s |
|---:|---|---:|---:|
| 1 | Greedy | 53.55 | 53.82 |
| 8 | Greedy | 324.65 | 322.20 |
| 4 | Seeded | 173.78 | 174.95 |

All 2,496 measured IDs, decoded strings and stop reasons matched. Median rates
changed by less than 0.8% in either direction. These measurements support
performance parity on this workload.

### Shared attention metadata (December 12, 2026)

Each forward builds one `AttentionBatch`. Layers reuse masks and page indices
for the same cache layout while retaining their own K and V tensors. Short
decode steps read only the potentially live part of the sliding window.
The scheduler selects peers of the oldest request and stops at the batch limit.

The [timing samples](attention_batch.json) compare commit `c5ff22b` with
these changes on an RTX 4070 Laptop GPU, PyTorch 2.15.0+cu132, eager BF16.
Each cell gives the median over ten runs. Batch 1 measures decode tokens/s.
Batch 8 measures aggregate generated tokens/s including prefill and scheduling.
TTFT is time to first token, averaged across requests within each run.

| Batch | Prompt tokens | Original tok/s | Updated tok/s | Change | TTFT ms, original → updated |
|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 51.30 | 53.52 | +4.3% | 23.0 → 21.3 |
| 1 | 512 | 48.76 | 53.14 | +9.0% | 56.1 → 57.9 |
| 8 | 32 | 308.78 | 335.22 | +8.6% | 103.8 → 93.5 |
| 8 | 512 | 194.98 | 206.18 | +5.7% | 416.7 → 411.2 |

Run both versions in each order, with a fresh process per batch size.

```bash
for batch in 1 8; do
  python benchmark_lfm3.py --batch-size "$batch" --contexts 32,512 \
    --max-new-tokens 32 --warmup-runs 2 --repeats 5 --temperature 0 \
    --output "results-$batch.json"
done
```

The first five samples ran baseline first. The last five ran the candidate
first. Results varied by round, with batch 8 averaging 8% slower in the
second comparison. Treat these as local estimates. The 512-token single
request also took 1.8 ms longer to emit its first token at the median.
Peak allocation stayed within 1 MiB of baseline.

A temporary benchmark copy logged each result's token IDs after timing.
All 5,760 measured IDs matched across versions. Each digest covers the
UTF-8 encoding of Python's default `json.dumps` of the list of token lists
in round, repeat and request order, excluding warmups. The benchmark uses
repetitive text. The separate real-model parity suite covers structured
output, concurrent requests and chunked long prompts.

### Execution overlap (Linux, November 3, 2026)

The [overlap report](overlap_optimization/README.md) contains the latest fully
warmed BF16 engine-streaming results on the RTX 4070 Laptop 8 GB. Loading,
compilation and CUDA graph capture are excluded; every measured wave checks that
the compilation/capture counters remain unchanged. Rates include prefill,
scheduling and the streaming validation harness, rather than HTTP serving.

| Workload | Features disabled | Default S1 overlap | Optional exact greedy S8 |
|---|---:|---:|---:|
| 256 requests, 64-token output cap | 4,813 | 5,016 (+4.2%) | 5,250 (+9.1%) |
| 128 requests, 512-token output cap | 2,791 | 2,990 (+7.1%) | 3,104 (+11.2%) |

Units are aggregate output tokens/s. S8 queues up to eight sequential greedy
steps before a host transfer; it uses no draft model or guessed tokens. It is
opt-in and trades finer text cadence and cancellation checks for throughput.
Compared token/text hashes match. Source hashes, raw waves, power telemetry and
the diagnostic CPU/GPU overlap trace summary are in
[`overlap_optimization/final/`](overlap_optimization/final/); the compact verified
record is [`summary.json`](overlap_optimization/summary.json). These results do
not establish a hardware maximum or universal output identity.

Additional validation records:
- [Prefill shape scheduling](prefill_shape/README.md): deferring small budget
  remainders to reduce fragmented prefill forwards, with throughput and output checks.

- [8K prefill verification](prefill_verification/README.md): 60 requests across
  repeated and varied 8,118-token prompts, with all input tokens processed.
- [Output-quality audit](quality_assessment/README.md): 90 responses across
  native/reference configurations, with model limitations and grading scope.
- [Initial execution timing](execution_timing/README.md): historical traces
  separating actual copies from waits for preceding GPU computation.

### cuDNN attention dispatch (Linux, November 4, 2026)

The [cuDNN report](cudnn_attention/README.md) measures the opt-in
backend-priority change on top of the overlap implementation. It uses the same
harness, warmup rules and validation checks.

| Workload | Default backend | cuDNN attention | Change |
|---|---:|---:|---:|
| 256 requests, 64-token cap, S1 | 5,016 | 5,896 | +17.5% |
| 256 requests, 64-token cap, S8 | 5,250 | 6,206 | +18.2% |
| 128 requests, 512-token cap, S1 | 2,990 | 3,710 | +24.1% |
| 128 requests, 512-token cap, S8 | 3,104 | 3,855 | +24.2% |

cuDNN accepts the engine's additive mask directly and is 2.8–19× faster than
the memory-efficient kernel at the measured decode shapes. It is off by default
because the kernel is not bitwise reproducible at some batch/context shapes:
repeated identical greedy calls can differ by one BF16 ulp, which flips near
ties and changes the rest of that continuation. With it enabled, the 18-task
quality audit keeps 8/14 strict passes in compiled mode and 9/14 in eager mode,
with 16/18 and 17/18 response texts identical. Raw token comparisons, audit
rows, kernel timings and cache-isolation notes are in
[`cudnn_attention/`](cudnn_attention/).

### PyTorch software optimization pass (Linux, November 1, 2026)

Real LFM3-1.7B BF16 weights, RTX 4070 Laptop 8 GB, PyTorch 2.15.0+cu132.
All runs in this section disable the custom paged-attention kernel. The baseline
is commit `83c1329` with the same benchmark workload and JSON reporting added.
Loading and warmup are excluded; five measured waves generate 64 tokens per
request. GPU clocks and power are not locked. These are engine measurements,
not HTTP capacity or a quality evaluation.

The retained changes are bounded sliding-window gathers, one batched upload for
repetition-penalty indices, avoiding a logits copy when no penalty is applied,
a compiled single-token convolution expressed as an FP32 dot product, and opt-in
batching of equal-length prefill chunks. Matching chunks share sampling settings
and completion phase; their prior KV lengths can differ. The shared token budget
and one-chunk-per-request round limit remain enforced. Model execution stays on
one worker. Compilation permits up to 32 specializations within each model call;
the default limit of eight caused eager fallback in a batch-256 experiment.

| Workload | Baseline output tokens/s | After | Notes |
|---|---:|---:|---|
| One request, eager | 53.11 | 52.63 | No demonstrated speedup |
| One request, compiled | 60.00 | 63.55 | Initial paired pass; later instrumented runs vary |
| 128 requests, eager, 256-token budget | 1,627.10 | 2,733.02 | Equal-length prefill batching enabled |
| 128 requests, compiled, 256-token budget | 1,769.33 | 2,835.31 | Equal-length prefill batching enabled |
| 128 requests, compiled, 2,048-token budget | 1,769.33 | 3,982.94 | Includes scheduler tuning and final compile policy |
| 128 requests, eager, repetition penalty 1.1 | 1,535.18 | 1,606.93 | Penalty optimization alone; identical token hashes |
| One 8,118-token prompt, eager | 23.91 | 25.61 | Includes prefill; 256-token chunks |

Short prompts contain 18–19 tokens after the chat template. Initial paired
measurements use a 256-token budget and KV capacity 16,384. The final sweep uses
a 2,048-token budget and KV capacities recorded in each JSON. Larger budgets let
more short prompts share a prefill forward, reducing repeated weight reads.

Prefill batching is explicit because different BF16 GEMM shapes can change
near-tied greedy tokens. Sliding gathers and convolution reductions can also
change reduction order. FP32 mixed-layer ragged-prefill logits are checked against
serial full-sequence logits; real BF16 prefill logits are checked within tolerance.
No universal token-identity claim is made.

#### Separate prefill and decode rates

`--phase-timing` records CUDA events around worker phases without synchronizing
each intermediate prefill chunk. Prefill counts **input tokens processed**;
decode counts **output tokens produced after the first token**. The first output
token is sampled during prefill. Phase times include sampling, transfers, and
GPU launch gaps within that worker call, and exclude scheduler waits and the other
phase. These are worker-phase rates, not isolated kernel rates. CUDA-event
instrumentation adds some overhead; end-to-end output throughput includes both
phases and scheduling. Batched rates are aggregate across all requests.

| Workload | Prefill input tokens/s | Decode output tokens/s | End-to-end output tokens/s | Peak allocated GiB |
|---|---:|---:|---:|---:|
| One short prompt (19 tokens) | 860 | 61 | 60 | 3.58 |
| 128 concurrent short prompts | 8,242 | 4,657 | 3,983 | 3.80 |
| 256 concurrent short prompts | 8,808 | 6,161 | 5,004 | 4.27 |
| 512 concurrent short prompts | 8,848 | 6,071 | 5,038 | 5.28 |
| One long prompt (8,118 tokens) | 9,191 | 51 | 30 | 3.68 |

Batch 512 added less than 1% end-to-end throughput over batch 256 while roughly
doubling per-request generation time. Batch 256 is the recommended throughput
setting from this sweep. Single-conversation decode is about 61 tokens/s for
short context and 51 tokens/s at 8K context. The best observed aggregate decode
rate was 6,161 tokens/s at batch 256. The long-prompt prefill rate was 9,191 input
tokens/s with 2,048-token chunks. These are workload-specific measured rates,
not a proven hardware maximum.


Raw data: `software_baseline_*.json` and `software_optimized_*.json` record the
initial paired passes; `software_phases_*_budget2048.json` record the final
instrumented sweep. `software_dynamic_shapes_*.json` record the rejected
`dynamic=True` compilation experiment. An initial batch-512 run with the original
compile budget failed requests and has no valid throughput result.

Reproduce the 256-request phase measurement:

```bash
LFM3_FUSED_PAGED_ATTENTION=0 python scripts/benchmark_tps.py \
  --concurrency 256 --decode-batch-size 256 --max-batch-tokens 2048 \
  --max-kv-cache-tokens 32768 --max-new-tokens 64 --repeats 5 \
  --compile --batch-prefill --phase-timing --output benchmarks/my_software_run.json
```

For the same short-prompt/output workload through the API:

```bash
python -m adapters.openai.run --compile-model --enable-prefill-batching \
  --decode-batch-size 256 --max-concurrent-requests 256 --max-queue-size 256 \
  --max-batch-tokens 2048 --max-kv-cache-tokens 32768 --default-max-tokens 64
```

KV capacity is shared across requests; longer prompts or larger output limits
reduce the number admitted at once. Prefill batching and compilation remain
opt-in. Larger prefill chunks increase throughput but can delay decode work.

Validation: 177 tests passed in the GPU suite, plus three local-checkpoint tests,
four real-engine regression tests, and eight convolution checks using Inductor.
The specialization-budget scope test also passed. Run real-model suites in
separate processes so their independent cached runtimes fit within 8 GB.

```bash
python -m pytest -q
RUN_LOCAL_MODEL_TESTS=1 python -m pytest -q tests/test_model_local.py
RUN_REAL_ENGINE_TESTS=1 python -m pytest -q tests/test_llmengine_regression_real.py
LFM3_TEST_COMPILE_BACKEND=inductor python -m pytest -q tests/test_conv_decode.py
```

### Model memory and quantization

Measured on the RTX 4070 Laptop 8 GB GPU with the real BF16 checkpoint, greedy
decoding, batch size 1, `torch.cuda.memory_allocated()` after load:

| Mode | Weights/model allocation | Short-prompt result |
|---|---:|---|
| BF16 | 3.22 GiB | `2+2 equals 4.` |
| int4 NF4 | 1.22 GiB | experimental; stop behavior changed |

BF16 generation peaked at 3.32 GiB allocated including KV and live temporaries.
The int4 conversion transiently peaks near the BF16 model size because the
BF16 checkpoint is loaded before replacement. These figures exclude the CUDA
context, allocator reservation and other processes.

Embeddings and the tied output head remain BF16. The int4 path uses
bitsandbytes NF4 with double quantization and is marked experimental for a reason:
on the arithmetic prompt above it emitted `</think>` and repeated the answer
instead of stopping.

### Decode profiling and `torch.compile`

The fixed-batch decode profiler showed matrix multiplies taking most CUDA time,
with many small kernel launches per model step. Compiled execution fused much of
the surrounding pointwise work: across four profiled forwards, host-side
`cudaLaunchKernel` calls fell from 7,448 to 756. The `aten::mm` count stayed at
616, and its CUDA time changed only slightly (72.5 ms eager, 71.7 ms compiled), so
the compiler is reducing launch/elementwise overhead rather than fusing away the
main matrix multiplications. The executor marks its KV and convolution cache
buffers as stable-address inputs, allowing CUDA graph capture/replay despite
in-place cache updates. Decode batches and context lengths are padded into
power-of-two buckets; dynamic prefill shapes may still produce several graphs.
The profiler script can emit a Chrome trace for closer inspection.

The engine-level throughput test used `LLMEngine.generate` (not HTTP/SSE), four
short prompts, 32 output tokens per request, three measured waves, and a full warmup
wave excluded from the steady-state timer:

| Mode | Decode batch | Concurrent requests | Warmup wave | Steady-state aggregate |
|---|---:|---:|---:|---:|
| Eager BF16 | 128 | 128 | 8.1 s | 677 tokens/s |
| `torch.compile` + CUDA graphs BF16 | 128 | 128 | 154.7 s | **1,058 tokens/s** |

The compiled run returned the same sample output on the benchmark and the same
greedy IDs and EOS stop reason on the checked arithmetic prompt. CUDA graph capture
succeeded after marking engine-owned cache tensors as stable addresses. The
128-request warmup still reported nine distinct shapes, so some re-recording
remains; the long compile warmup makes this experimental. HTTP throughput and other
prompt mixes have not been measured. Compilation remains opt-in.

Reproduce or profile locally:

```bash
python scripts/benchmark_tps.py --concurrency 128 --decode-batch-size 128 \
  --max-batch-tokens 256 --max-kv-cache-tokens 16384 --compile
python scripts/profile_decode.py --batch-size 128 --steps 16 \
  --trace /tmp/lfm3-decode.json
```

### Projection packing and optional direct-page decode

Q/K/V weights are packed in Q, K, V order; FFN gate/up weights in w1, w3 order.
Checkpoint loading copies individual tensors into views of the packed weights,
avoiding an extra concatenated checkpoint copy. Quantization runs after loading
and sees ordinary Linear modules. The attention output gate stays separate.

Three sequential runs on the same RTX 4070 Laptop, BF16, compile enabled, batch
and concurrency 128, KV budget 16,384, four short prompts, 32 generated tokens per
request, three measured waves (12,288 generated tokens each):

| Variant | Aggregate tokens/s | Warmup seconds | Peak allocated GiB |
|---|---:|---:|---:|
| Separate projections + SDPA | 1,074.63 | 157.86 | 3.72 |
| Packed projections + SDPA | 1,111.64 | 155.39 | 3.72 |
| Packed projections + paged decode | 1,173.19 | 140.58 | 3.72 |

Packing improved this sample by 3.4%; paged attention added 5.5% (9.2% total).
Clocks/power were not locked, so these are indicative single-run comparisons,
not statistically established speedups. Sample text changed after projection
packing: BF16 GEMM ordering is not guaranteed token-identical. The packed SDPA
and paged runs returned the same displayed sample, not a full quality evaluation.

The direct-page kernel is opt-in via `LFM3_FUSED_PAGED_ATTENTION=1`. It supports
single-token CUDA decode (head dimension <=256, FP16/BF16/FP32) when Triton is
installed. Other shapes and prefill use SDPA. Online softmax reads KV pages in
64-token tiles without dense gathers. Sliding attention reads only its live
window. Long full-attention contexts can also use the split-KV path described
below.

Synthetic one-layer microbenchmark, batch 16, BF16, 16 query heads / 4 KV heads,
head dimension 128, 16-token pages, five warmups / 30 measurements:

| Context | Window | Dense gather + eager SDPA ms | Paged decode ms |
|---|---:|---:|---:|
| 128 | full | 0.268 | 0.023 |
| 512 | full | 0.491 | 0.063 |
| 2048 | full | 1.754 | 0.382 |
| 2048 | 256 | 1.835 | 0.032 |

These isolate attention, exclude cache writes/projections, and compare against
**eager** SDPA, not compiled SDPA. Do not extrapolate their speedups to the model.
Tests cover ragged contexts, permuted pages, unused invalid page entries, sliding
windows, graph replay with changed KV/metadata, and the independent dense result.
Local real-checkpoint serial/batched/streaming/chunked tests also pass with paged
decode enabled. Tiny-model Transformers reference and int4 tests pass.

```bash
python scripts/benchmark_tps.py --concurrency 128 --decode-batch-size 128 \
  --repeats 3 --compile --fused-paged-attention
python scripts/benchmark_paged_attention.py
```

### Split-KV decode for long contexts

The paged decode kernel can partition a request's context across several GPU
blocks. Each partition writes an FP32 unnormalized numerator, denominator and
softmax maximum. A second kernel rescales these partials to a common maximum and
reduces them. Empty partitions contribute zero, including for short requests in a
ragged batch. No dense KV gather or full attention-score tensor is constructed.

This runs automatically inside the existing opt-in paged-attention path:
contexts/windows <=1,024 tokens remain single-pass. Above that, the heuristic
targets 512 tokens per partition for small batches (<128 query heads total),
otherwise 1,024, capped at 16 partitions. The Python kernel wrapper accepts
`num_splits=1` for comparisons or an explicit count up to 32. This is a simple
heuristic, not autotuning; the fastest count varies by workload and GPU.

Measured on the RTX 4070 Laptop with the same BF16 one-layer synthetic setup,
five warmups / 100 timed CUDA graph replays per configuration:

| Batch | Full context | Single pass ms | Auto split count | Split-KV ms |
|---:|---:|---:|---:|---:|
| 1 | 2,048 | 0.064 | 4 | 0.023 |
| 1 | 8,192 | 0.251 | 16 | 0.049 |
| 16 | 2,048 | 0.345 | 2 | 0.296 |
| 16 | 8,192 | 1.536 | 8 | 1.188 |

These compare against the previous direct-page kernel, not dense SDPA. They
exclude projections and cache writes and are **not whole-model throughput**.
Short-window measurements did not justify always splitting, so the default
256-token sliding layers retain the single-pass path. FP32/BF16 numerical tests
cover non-power-of-two partition counts, empty partitions, changed metadata and
KV during graph replay, and fullgraph compilation.

```bash
python scripts/benchmark_paged_attention.py --batch-size 1 \
  --contexts 2048 8192 --splits 1 2 4 8 16 --repeats 100 --cuda-graphs
```

### Split-KV whole-engine measurements

Real LFM3 checkpoint, BF16, packed projections, fused paged attention and
compilation enabled in both modes; concurrency/decode batch 1, 64 output tokens,
256-token prefill budget, two warmup waves, three measured waves. Synthetic chats
contain repeated text truncated to the stated prompt token counts. Each
context/mode ran in a fresh process to avoid compiler guard-cache exhaustion.
The initial attempt with insufficient warmup and multiple modes/contexts in one
process suffered recompilation and is excluded from these results.

| Prompt tokens | Single-pass request tokens/s | Split-KV request tokens/s | Change |
|---:|---:|---:|---:|
| 2,048 | 44.34 | 45.18 | +1.9% |
| 8,192 | 27.89 | 28.73 | +3.0% |

The request timer includes prefill, scheduling and decoding, but not model load
or warmup. Instrumenting the engine's decode worker separately measured:

| Prompt tokens | Single-pass decode tokens/s | Split-KV decode tokens/s | Change |
|---:|---:|---:|---:|
| 2,048 | 54.49 | 55.87 | +2.5% |
| 8,192 | 51.26 | 54.79 | +6.9% |

Decode-worker timing excludes prefill/idle time and counts only tokens generated
by decode, not the first prefill token. These are **not HTTP results**, and clocks
were not locked. Three measured request waves were stable within about 2%, but
there is only one process run per mode: small differences need more repetitions.
At 8,192 tokens the generated-token hashes matched; at 2,048 they differed,
consistent with BF16 near-tie sensitivity to reduction order. This is not a
quality evaluation. Short contexts do not activate split-KV, so their previous
high-concurrency throughput should not be interpreted as improved by this change.

This run also exposed RoPE growth retaining graph-owned buffers beyond a graph
step; the executor now grows these persistent buffers outside compilation.

Raw files: `lfm3_split_kv_engine_2048_single.json`,
`lfm3_split_kv_engine_2048_auto.json`, `lfm3_split_kv_engine_8192_single.json`,
`lfm3_split_kv_engine_8192_auto.json`.

Run the following commands separately (repeat for `--contexts 2048`):

```bash
python scripts/benchmark_split_kv_engine.py --contexts 8192 --mode single_pass
python scripts/benchmark_split_kv_engine.py --contexts 8192 --mode auto_split_kv
```

### Reference validation

`lfm3_reference.json` compares the local checkpoint with the Transformers remote
implementation of LFM3, recomputing the full reference context at every step. The
native path uses paged KV plus per-request conv state.

- Chat prompt: 8/8 greedy tokens match; maximum absolute logit error 0.375.
- Raw prompt: 7/8 greedy tokens match. The differing position is a BF16 near-tie:
  native top-2 gap `0.0`, reference gap `0.125`.
- The tiny FP32 LFM3 reference test matches all logits with about `1.27e-7`
  maximum absolute error, including chunked prefill and conv-state isolation.

The validator records per-step logits and top-2 gaps. It only exits nonzero when
`--strict` is passed.

```bash
python scripts/validate_reference.py --model-dir LFM3-1.7B --dtype bfloat16
```

### Current benchmark commands

```bash
python scripts/benchmark_engine.py --output benchmarks/my_lfm3_engine.json
python scripts/benchmark_tps.py --concurrency 128 --decode-batch-size 128 --compile
python scripts/profile_decode.py --batch-size 128 --steps 16
python scripts/benchmark_attention.py --output benchmarks/my_lfm3_attention.json
```

No full LFM3 closed-loop sweep, long-context power-controlled study or vLLM
comparison has been recorded. The `benchmark_engine.py` result includes
`model`, `quantization`, `dtype`, engine config and raw per-request latencies.

## Historical Gemma measurements

> These results were collected before the LFM3 migration on
> `google/gemma-3-270m`, PyTorch 2.7.1+cu128, BF16, eager execution. They document
> the scheduling/attention changes made to this repository and must not be read as
> LFM3 performance. The corresponding model files are no longer part of the
> supported configuration.

Environment: RTX 4070 Laptop (8,188 MiB reported), SM89, NVIDIA driver 595.79,
Windows 11 WDDM, Python 3.12.10. Base checkpoint revision
`9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1`.

The baseline was recorded after KV/lifecycle fixes, before attention/scheduling
performance changes; prefix caching was off. Improved data comes from the changed
working tree. BF16 norm arithmetic was corrected as part of the work, so exact
baseline token hashes are not a correctness oracle.

`benchmark_engine.py` used 8,192 KV slots (16-token pages), one 16-token warmup,
then three waves at concurrency 1/2/4/8. Decode batch cap 4, token budget 256,
maximum active requests 16, greedy sampling. No prefix caching or compilation.
All recorded requests generated 16 tokens. Peak allocated memory was about
728.5-731.5 MiB.

| Concurrency | Baseline output tok/s | Improved output tok/s | Change |
|---:|---:|---:|---:|
| 1 | 28.47 | 26.01 | -8.6% |
| 2 | 46.59 | 47.53 | +2.0% |
| 4 | 73.29 | 80.91 | +10.4% |
| 8 | 76.93 | 91.47 | +18.9% |

The single-request regression is retained. These are small samples with no locked
GPU clocks or isolated desktop workload. No result supports a claim of parity or
superiority to vLLM.

![Historical Gemma engine measurements](../docs/figures/engine.png)

### Historical attention microbenchmark

`attention_baseline.json` and `attention_vectorized.json` measure one synthetic
Gemma-shaped attention layer: embedding 640, 4 query heads, 1 KV head, head dim
256, BF16, page size 16; batch 1/4, context 128/512, query length 1/32. Ten
warmups and 50 timed iterations per shape. Random weights/KV, no RoPE or QK norm;
not end-to-end model performance.

Batch-4 latency fell from about 1.36-1.47 ms to 0.83-0.98 ms. Batch-1 results were
mixed. No custom kernel was introduced.

![Historical Gemma attention measurements](../docs/figures/attention.png)

### Historical Gemma numerical validation

`reference.json` compares local Gemma weights with Transformers 4.52.4 eager FP32
attention: three prompts, eight positions each. All 24 tested greedy positions
matched; maximum absolute logit error about 2e-5. `reference_bfloat16.json` and
`reference_bfloat16_sdpa.json` retain strict BF16 validation failures: 23/24
positions matched, with maximum absolute errors 0.5 (eager) / 0.375 (SDPA). At the
SDPA mismatch the native top two logits tied; the reference gap was 0.0625.

## Equivalent vLLM workload (not measured here)

Use a compatible Linux/CUDA host with a vLLM build that supports LFM3. Use the
same checkpoint and tokenizer revision on both servers. Run one server at a time
on the same GPU; record versions, clocks, power, model revision and memory
settings.

```bash
vllm serve LiquidAI/LFM3-1.7B --served-model-name LFM3-1.7B --dtype bfloat16 \
  --max-model-len 4096 --max-num-seqs 16 --max-num-batched-tokens 256 \
  --gpu-memory-utilization 0.7 --enforce-eager --no-enable-prefix-caching
python scripts/benchmark_serving.py --url http://127.0.0.1:8000 --label vllm \
  --model LFM3-1.7B --output benchmarks/vllm_http.json
```

Stop vLLM, start this engine with equivalent limits, then run the same client:

```bash
python -m adapters.openai.run --decode-batch-size 16 \
  --max-concurrent-requests 16 --max-batch-tokens 256
python scripts/benchmark_serving.py --url http://127.0.0.1:8000 --label minivllm \
  --model LFM3-1.7B --output benchmarks/minivllm_http.json
```

The client sends identical prompts, sampling, token caps and closed-loop arrival
waves to `/v1/chat/completions`. Confirm prompt token counts/chat templates and
actual output lengths match before attributing differences to the engine. Compare
p50/p95 TTFT, TPOT, output throughput, failures and GPU memory. Longer prompts and
realistic arrivals require additional workloads.

Reference: [vLLM serve options](https://docs.vllm.ai/en/stable/cli/serve/).
