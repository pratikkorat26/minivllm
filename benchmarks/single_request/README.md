# Single-request BF16 decode

On December 17, 2026, an RTX 4070 Laptop ran LFM3-1.7B in eager BF16 with
one request at a time, prefix caching disabled, temperature zero and a
repetition penalty of one. Both engines shared a loaded model. The harness
warmed both paths, alternated their order, and repeated each prompt three
times. Every measured response reached 96 tokens.

| Task | Ordinary decode tok/s | Speculative tok/s | Ordinary elapsed | Speculative elapsed |
| --- | ---: | ---: | ---: | ---: |
| Free-form explanation | 60.1 | 59.7 | 1.640 s | 1.647 s |
| Python list merge | 58.6 | 64.0 | 1.682 s | 1.542 s |
| Repeated JSON records | 59.2 | 175.7 | 1.659 s | 0.574 s |

These are [medians for the updated engine](after.json). Decode throughput
counts generated tokens after prefill divided by executor decode time.
Elapsed time includes scheduling and prefill, with CUDA synchronized around
each request. The model stays resident. Startup and HTTP are excluded.

The 2.97× JSON decode ratio compares speculation with ordinary greedy decoding.
[Before this change](before.json), the existing speculative path already
achieved 155.3 tokens/s on JSON, 55.2 on code and 55.5 on chat. The ordinary
baseline also varied between runs. GPU clocks were unlocked, and the final
repeat had slower samples. These three prompts illustrate workload dependence,
not a general speed guarantee.

The updated engine reconstructs accepted short-convolution state and restores
only the rejected sliding-window writes. This avoids another model pass on
partial rejection for the default five-token draft. It also requires stronger
evidence before copying a phrase from the prompt. All nine updated pairs had
equal token IDs. The previous speculative path differed from greedy on the
chat example. Multi-token BF16 verification may still resolve near-ties
differently. For each pair, the second sample records the equality result.

Run from the project root with local weights installed.

```bash
python -m benchmarks.single_request.compare
```
