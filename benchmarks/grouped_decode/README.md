# Grouped decode and fused prompt processing

Measured December 17, 2026 on an RTX 4070 Laptop, balanced power profile,
PyTorch 2.15.0+cu132, LFM3-1.7B BF16, eager greedy generation. Each number is
the mean of three runs after one warmup. Clocks were unlocked.

| Workload | Metric | Before | After |
| --- | --- | ---: | ---: |
| 128 requests × 128 prompt tokens | Generated tokens/s including prefill | 1,555 | 1,708 |
| Same batch | Mean time to first token | 1,368 ms | 1,313 ms |
| Same batch | Peak allocated GPU memory | 4.10 GiB | 4.10 GiB |
| Single request × 128 prompt tokens | Decode tokens/s | 57.9 | 57.6 |
| Single request × 4,096 prompt tokens | Time to first token | 728 ms | 703 ms |
| Same long prompt | Peak allocated GPU memory | 3.69 GiB | 3.67 GiB |

The batch generated 8,192 tokens in each run. Its throughput increased 9.8%.
The single-request long-context baseline included a slow decode repeat
(37.4 vs 52.4 tokens/s), so the data do not establish a long-context decode gain.
See [batch before](batch_before.json), [batch after](batch_after.json),
[single before](single_before.json) and [single after](single_after.json).
The batch baseline used the original working tree. The single-request baseline
used a temporary copy with the new fusions and grouping disabled for prefill
and the original expanded flash attention inputs. Single-token decoding kept
the original operators.

For masked CUDA decode with at least four rows, each KV head now processes
its sibling query heads as a short query sequence. All siblings share the
same mask. An isolated BF16 sweep showed no benefit at batch one or two.
Eager Triton kernels process contiguous prompt rows for Q/K normalization,
rotary embeddings and residual normalization. The final FFN residual addition
shares a kernel with its normalization. Single-request chunked FlashAttention
uses four KV heads directly, avoiding fourfold expansion to 16 heads.

Run from the project root with the local checkpoint available.

```bash
python benchmark_lfm3.py --contexts 128 --batch-size 128 --enable-prefill-batching \
  --max-batch-tokens 2048 --max-new-tokens 64 --warmup-tokens 32 --repeats 3
python benchmark_lfm3.py --contexts 128,4096 --max-new-tokens 32 --repeats 3
```
