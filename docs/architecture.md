# Architecture

The public `LLMEngine` and `InferenceEngine` interfaces remain `generate`,
`stream`, `abort`, `stats`, and `shutdown`.

| Package | Responsibility | Boundary |
|---|---|---|
| `adapters/openai` | FastAPI, HTTP errors, SSE | No torch or model loading |
| `app` | Prompting, stop strings, usage, metrics | No HTTP dependency |
| `inference` | Scheduler, executor, allocation, sampling | No HTTP/runtime-loader dependency |
| `runtime` | Loading, tokenizer, device policy | No serving dependency |
| `lfm3` | Tensor operations, conv state, physical KV storage | No serving/runtime dependency |
| `config` | Existing CLI/env settings | Converted to engine config |

Tests enforce import boundaries. The admission module remains a compatibility
export; the scheduler directly checks the concurrency cap.

## Execution boundaries

Follow a request from `AsyncScheduler.submit` to `PagedModelExecutor.initialize`,
then through `prefill_batch` and `decode`. All decoding paths converge at
`_commit`. A row may contain multiple verified tokens. Only the prefix through
the first EOS becomes visible to the caller.

| Owner | State and lifetime | Rule for changes |
|---|---|---|
| [RequestState](../inference/types.py) | One admission, including the prompt tensor, RNG, penalty mask and draft index | Release transient tensors on retirement. Preserve generated IDs and timestamps for reporting. |
| [ModelCache](../inference/kv/model_cache.py) | Persistent pages, recurrent slots and one cached batch | Reserve the full request before prefill. Invalidate metadata before recycling pages or slots. |
| [AttentionBatch](../lfm3/attention_batch.py) | One model forward | Share addresses and masks across compatible layers. Each layer reads and writes its own K and V. |
| [Batch sampler](../inference/sampling/batch.py) | One sampling call | Use the uploaded prompt to initialize penalties and preserve each seeded generator's draw order. |
| [Speculative decoder](../inference/speculative.py) | One proposal and verification | Advance history only from committed tokens. Keep only verified inputs in recurrent state and the ring buffers. |
| [Output formatting](../inference/output.py) | A captured prefix or final result | Only the event loop advances the text decoder. Never read beyond the captured count. |

A failed admission returns partially acquired pages and slots. During a model
call, the scheduler records cancellation and stream failures for later cleanup.
The same delivery path handles immediate and deferred text. A tokenizer error
resolves the affected request with an error and leaves other futures runnable.

## Scheduling

```mermaid
flowchart TD
    Submit[Submit and tokenize] --> Bound{Outstanding limit?}
    Bound -->|full| Reject[Queue-full result]
    Bound -->|room| Wait[FIFO waiting queue]
    Wait --> Admit{Concurrency + KV reservation fit?}
    Admit -->|later| Wait
    Admit -->|impossible with no active work| Fail[Capacity result]
    Admit -->|yes| Prefill[Chunked prefill queue]
    Prefill -->|prompt finished| Decode[Ragged decode queue]
    Prefill -->|more prompt| Prefill
    Decode -->|sampled token| Decode
    Decode -->|EOS / limit| Done[Resolve + release references]
    Prefill -->|error / timeout / abort| Done
    Decode -->|error / timeout / abort| Done
```

Each tick expires/cancels all known requests and admits FIFO while capacity permits.
Decode selects the oldest request's sampling cohort, capped by batch size and
`max_batch_tokens`. Sequence lengths may differ. Ordinary decode consumes one token per row.
The default round executes one step; optional settled-cohort greedy chunks
charge `eligible_requests * steps` against that same budget.
Remaining budget serves one chunk from each queued prefill, in round-robin order.
A chunk that does not fit the remaining budget is deferred when multiple
prefill requests remain; a single remaining request may still be truncated.
If decode leaves too little budget for any prefill progress, the next tick
reserves a prefill turn. With `enable_prefill_batching`, the oldest chunk anchors
a batch of equal-length chunks with matching sampling settings and completion phase.
Each request receives at most one chunk per round, and the sum of all chunk
lengths must fit the remaining token budget. Prior KV lengths may differ; no
padding or mixed prefill/decode forward is needed. Models advertise support
through `supports_batched_prefill`.

Admission reserves
`ceil((min(context_limit, prompt_tokens + max_new_tokens) - 1) / block_size)` pages,
accounting for prefix reuse. The final sampled token does not enter KV. Reservation
is physical and guarantees progress, at the cost of unused pages and FIFO
head-of-line blocking. No recomputation/preemption subsystem is required.

## KV ownership and layouts

```text
K and V per layer: [physical blocks, KV heads, block size, head dimension]
logical position p -> block_table[p // block_size], offset p % block_size
batch block tables: [B, max_reserved_blocks], padded with -1
KV lengths: [B], positions written before the current forward
```

Append indexes `[physical_block, :, offset, :]` directly. A head-major view of
block-major storage is invalid with multiple KV heads; regression tests cover it.
The CPU allocator has a free-list and physical page refcounts. Each request owns
one reference per attached page; each inserted cache entry owns another. Duplicate
inserts create no ownership. Eviction releases cache references; active requests
keep their references. A page returns to the free-list only at refcount zero.

Cache entries hold token tuples and whole-page block lists. Lookup chooses the
longest cached entry that is a prefix of the incoming prompt. LRU eviction occurs
on entry-count pressure and physical-page pressure. This bounded linear scan does
not implement arbitrary radix-prefix splitting.

When `enable_prefix_cache=True`, LFM3 publishes a snapshot only at a whole-page
boundary after an intermediate prefill chunk. Each entry owns references to
full-attention pages and independent copies of all 13 convolution histories
and five sliding K/V rings. One BF16 snapshot uses 312 KiB for convolution
and 2.5 MiB for rings. At 64 entries this adds up to 179.5 MiB of live tensor
payload plus metadata and transient copies. Eviction releases the snapshot
and drops its page references. Requests already using those pages keep their
own references and independent slot state.

Admission chooses the longest matching snapshot strictly shorter than the
prompt. The engine copies that snapshot into a private slot and computes the
suffix to obtain logits. An exact-length snapshot cannot rewind recurrent
state by one page, so lookup falls back to an earlier checkpoint or a miss.
The KV-only path for stateless models can instead truncate an exact hit by one
page. Both paths keep all writable pages private.

The server currently uses a single cache scope. Leave caching disabled across
trust boundaries. A hit can reveal prefix membership through response timing.

## Execution

The scheduler sends synchronous steps to one `ThreadPoolExecutor` worker, awaiting
each before any further allocator/model mutation. HTTP and request submission can
run during execution. Tokenization/admission still run on the event loop. Handoff
adds overhead; its purpose is responsiveness, not single-request speed.

The executor prepares or reuses a batch block-table tensor and length vector, passing a
CPU-known maximum sequence length through all layers. There are no per-layer
sequence-scalar reads in the engine path. RoPE indexes positions for all rows at
once. KV gather produces `[B, G, S, D]` with batch indexing; right-padding reads
page zero and is excluded by the mask. The allocator guarantees live page indices.

LFM3 has 24 transformer blocks: 13 short-convolution blocks, 6 full-attention
blocks and 5 sliding-attention blocks. Attention writes K/V to pages and also
applies Q/K RMSNorm, RoPE and a per-head sigmoid gate. The convolution blocks
consume and update a per-request state tensor of shape
`[emb_dim, kernel_size - 1]`; the executor allocates one slot per concurrent
request and carries it across prefill chunks and decode steps.

SDPA receives Q `[B,H,Q,D]`, K/V `[B,G,S,D]`, `enable_gqa=True`, and additive mask
`[B,1,Q,S]` combining causal, sliding and per-row lengths. Flash attention cannot
consume that mask, so the default priority selects the memory-efficient kernel.
`lfm3.attention.prefer_cudnn_attention` instead gives the fused cuDNN kernel
priority before the first forward when
`EngineConfig.enable_cudnn_attention` is opted into (off by default); the
dispatcher still falls back per shape, and cuDNN reductions can be
non-reproducible at some shapes. Compiled artifacts are kept in a
separate `minivllm-cudnn-attention` cache directory because Inductor's graph key
does not include the backend priority. Dense gather is still used for shorter contexts and prefill, while
`LFM3_FUSED_PAGED_ATTENTION=1` (default) dispatches full-attention decode to the
Triton paged-decode kernel for `max_seq_len >= 1024`. Sliding-window layers
allocate bounded per-slot ring buffers (`[max_slots, num_kv_groups, window_size, head_dim]`)
instead of full-context paged blocks.
In compiled single-token decode, short convolutions use an FP32 dot product
over the recurrent state and new input, allowing pointwise fusion. Eager and
multi-token execution retain the general depthwise convolution.
Inference mode is used, final-position logits are `[B,1,V]`, and
sampled decode IDs transfer to CPU once per batch or bounded greedy chunk. Intermediate prefill chunks
skip vocabulary projection.

CUDA BF16 and CPU FP32 are supported without Hopper-specific instructions. The
optional `fp8` path uses `torch.float8_e4m3fn`
with `torch._scaled_mm` on SM89+ CUDA. The `int4` path uses bitsandbytes NF4 (experimental).

For ordinary uncompiled CUDA BF16 execution, `enable_decode_graph` lets
[DecodeGraph](../lfm3/decode_graph.py) capture the one-row, one-token forward.
Each executor owns at most one graph. The first eligible step warms a side
stream and returns real logits. The second records the operations and replays
them once. Later steps update token, slot, length and page-table inputs on the
worker stream before replay. The model writes the same persistent KV pages
and convolution buffers it uses in eager execution. The sampler consumes
graph-owned logits immediately and produces independent token IDs.

The attention bound stays below 1,024 until the ordinary paged-attention
threshold. True lengths still mask padded positions. A different bound or
replacement RoPE buffers invalidates the graph. This can add latency at
boundaries. Prefill, multi-token verification and batched execution bypass
this path. No token IDs or model predictions are reused.

When enabled, `torch.compile(mode="reduce-overhead")` owns graph capture/replay.
The executor marks persistent KV and convolution buffers as static-address inputs
and buckets decode batch/context sizes. RoPE buffers grow eagerly before compiled
execution so graph-pool outputs cannot become persistent cache storage. RoPE
canonicalizes the current CUDA device alias before comparing cache locations;
`cuda` and `cuda:0` must reuse the same buffers. Compiled preparation restores the
configured RoPE cache dtype once after model conversion, preserving the precision
of the previous compiled rebuild path. Ordinary eager execution retains its prior
buffer precision. The cache then changes only for growth or device migration.
The runtime wraps the compiled forward with a 32-entry specialization budget: prefill/decode
phase and shape variations otherwise exhausted the default eight entries and
triggered eager fallback. The configuration patch is restored after every call,
including failures. Compilation remains experimental; warmup and capture costs
are excluded from steady-state measurements. There is no manually managed CUDA
graph implementation.

Repetition penalties maintain per-request GPU boolean masks (updated one token
per step) instead of rebuilding Python index lists every step, and `top_k`
sampling runs `torch.topk` before nucleus filtering. A completed prefill batch,
like decode, copies sampled IDs to the CPU once before updating per-request state.

### Overlap and stable decode metadata

The worker queues forward, sampling, and a non-blocking copy into a reusable
pinned host buffer. A CUDA event fences the buffer before the worker reads it.
Once device work is queued, a notification lets the event loop emit the previous
step's text while the worker waits. Only the event loop owns stream queues and
decoder state; only the worker advances model, KV, and convolution state.

Pending emission holds an immutable token-prefix length and token ID, with at
most one notification per active stream. The worker may append a newer suffix;
emission reads only the captured prefix. Slow-consumer errors are deferred until
the worker returns, so a callback never reclaims pages used by a live forward.
Final tokens and pending text flush before the terminal event. Pending text also
flushes before a long prefill rather than waiting behind it.

The most recent eager or compiled decode cohort can reuse its device tensors.
The cache matches request identities in order, padded shape, table width and
the expected next lengths. Page mappings and slots stay fixed from reservation
to release. Release invalidates the entry before any page or slot can be reused.
Only active lengths increment on the worker stream. Padding stays at zero.
A future implementation of preemption or page remapping must also invalidate
this entry whenever it moves live pages.

The LFM3 tokenizer optionally supplies a native incremental decoder. Each stream
feeds only newly generated IDs, preserves UTF-8 tails, and tracks emitted
character count. Completion performs one full decode to flush an unfinished
tail. Generic tokenizers and older tokenizers releases retain full-prefix
decoding. This avoids repeated full-history decoding during long outputs.

### Optional prompt lookup

With `enable_speculative_decoding`, one settled greedy request without a
repetition penalty can verify up to five proposed tokens alongside the
current input. The index uses repeated trigrams and bigrams from committed
history. When the suffix is wholly in the answer and its previous occurrence
ends in the prompt, drafting requires four matching tokens to limit weak guesses.

On rejection, the correction becomes the next input. For a verification of
`n` inputs retaining `k`, the last `n` entries of each LFM3 convolution history
hold all gated inputs from verification if `n <= 6`. The worker joins the old
history after dropping its first `k` elements to the first `k` verified inputs.
It restores only rejected ring positions and moves the KV cursor forward by
`k`. Private full-attention writes beyond the cursor remain invisible. Longer
drafts that exceed a history or ring, and models without this history layout,
use full rollback and replay. Multi-position verification can resolve BF16
near-ties differently from ordinary decoding.

[Lifecycle tests](../tests/test_executor_lifecycle.py) force a rejection across
two ring wraps, check readmission after failure and exercise scheduler and
context bounds with both decode strategies.

### Optional exact greedy chunks

`decode_steps_per_round` defaults to one. With greedy sampling and
repetition penalty 1, a larger value chains ordinary autoregressive GPU outputs
before one sampled-ID transfer and host commit. Every next input is the actual
preceding argmax; there is no draft model or token prediction shortcut. Host
history updates commit each row in bulk without intermediate GPU tensor views.

Chunks run only for a settled single cohort. Waiting requests, pending prefill or
another decode cohort retain one-step scheduling. The chunk is capped by the
shared token budget, every request's remaining output reservation, and the model
context limit. Private EOS rows may execute unused positions until the chunk
ends; output and history stop at the first EOS, and pages release after the
device event completes. Other sampling configurations use one step.

Larger chunks trade more throughput for burstier text events and later
cancellation checks. First-to-last token timing averages do not describe that
cadence. See the [overlap measurements](../benchmarks/overlap_optimization/README.md)
for tested settings, power telemetry and reproduction commands.

## Lifecycle and serving

Internal futures are shielded from caller cancellation. Abort/timeout runs between
scheduling rounds; a configured greedy chunk can contain several steps, and
launched kernels finish. Initialization/execution errors resolve requests
and release pages. All known requests, including buried waiting requests, are
checked for expiry each tick.

Streams buffer 64 events, reserving a terminal slot. Slow consumers fail and release
pages instead of stalling other requests. Explicit iterator closing propagates
through adapter/app/engine. Non-streaming HTTP polls for disconnect while awaiting
completion. Shutdown stops admission, marks requests cancelled, joins the scheduler
and worker, then clears cache references.

Incremental or accumulated token decoding handles Unicode tails. Stop-string prefix
suffixes are held until safe to emit. EOS is omitted from text but included in usage.

## Metrics and limits

`EngineStats` includes queued/active counts, scheduled token count, live KV positions,
physical page capacity/use, phase batch sizes and cache counters. Reserved pages
include future growth and cached pages; live positions are different. These are
snapshots, not atomic GPU utilization measurements.

`ttft_s` measures submit-to-first-sampled-token time. `tpot_s` measures elapsed
first-to-last token time divided by subsequent token count, including scheduler
waits. Legacy prefill/decode host timing spans are not exact CUDA kernel timings.
Use client-observed throughput/latency and synchronized microbenchmarks for claims.

The throughput runner's optional `--phase-timing` records CUDA events around worker
phases, without synchronizing each intermediate chunk. Prefill rates count input
tokens; decode rates count generated tokens after the first token, which is sampled
during prefill. Phase time includes sampling, transfers and launch gaps inside that
worker call; queueing and the other phase are excluded. End-to-end generation rates
include both phases and scheduling. See the dated [status](status.md) for the
validated configuration and remaining work.

Limits: one model/device/tenant, synchronous tokenization, Python bookkeeping,
dense gather for short-context/prefill full attention, single-scope prefix caching,
no preemption, and recorded BF16 reference differences. See
[performance and validation](../benchmarks/README.md) and [optimization report](../OPTIMIZATION_REPORT.md).
