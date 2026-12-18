# Per-token execution on the RTX 4070 Laptop

This experiment measures one ordinary BF16 LFM3-1.7B forward per generated
token. Prefix reuse, speculation, quantization, multi-step decode and
`torch.compile` are all disabled. The graph records the forward's CUDA work
and launches it again with the new token and metadata. Sampling stays outside
the graph. No previous predictions are reused.

### December 17, 2026 results

| Request | Eager ms/token | Graph ms/token | Time saved per step | Eager request ms | Graph request ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chat | 17.85 | 16.23 | 9.1% | 1761 | 1610 |
| Python | 17.45 | 16.26 | 6.8% | 1723 | 1603 |
| JSON | 17.73 | 16.25 | 8.3% | 1751 | 1607 |
| Sampled chat | 18.82 | 16.43 | 12.7% | 1885 | 1631 |
| 4K prompt | 17.39 | 16.13 | 7.2% | 2123 | 1983 |
| First short capture | 17.51 | 16.44 | 6.1% | 1729 | 1632 |
| First 4K capture | 18.33 | 16.47 | 10.1% | 2244 | 2017 |

[Raw measurements](results.json) include all 22 pairs. All generated token
IDs matched within each pair. The first five rows report medians, and the
last two rows are single comparisons including graph capture.

In an initial comparison the first 4K pair differed. The first engine
started with BF16 rotary buffers and grew them to FP32 during prefill.
The second inherited the enlarged buffers from the shared model. The
runner now restores the initial buffers for each side of that first pair.
This controls the comparison without changing the model's ordinary buffer
growth behavior. Bitwise identity is not guaranteed for all lengths or
backends because padded attention may change floating-point reductions.

### What dominates

In a [five-step eager profile](eager_profile.txt) with one request, 540
matrix-vector operations took 70.3 ms of device time (95.8%). That is 108
linear projections per token. The graph keeps cuBLAS for those operations.
A local Triton sweep over 128-, 256- and 512-column tiles did not beat
cuBLAS on either large feed-forward projection. In a separate fixed-shape
probe with a 256-position attention bound, the median of four 60-step
means fell from 16.72 ms to 15.94 ms for forward, argmax and synchronization.

### Reproduce

Run from the project root with the local checkpoint and CUDA PyTorch.

```bash
python -m benchmarks.decode_graph.compare
python benchmark_lfm3.py --contexts 128 --max-new-tokens 96 --enable-decode-graph --repeats 4
```

The comparison alternates order within four pairs for each workload.
One engine uses eager execution and one uses CUDA Graphs. Both share resident
weights and have separate KV pools. Each request processes its own prompt
and produces up to 96 tokens. Chat, code and JSON use the prompts from
[the single-request benchmark](../single_request/compare.py). Sampled chat
uses the default sampling settings with seed 42. The other cases are greedy.
The long prompt includes 4,096 text tokens plus chat formatting.

Decode time divides executor decode time by the number of tokens after
prefill. Request time includes prompt processing, scheduling, sampling and
return to the in-process caller. It excludes model loading and HTTP. The
first short and long pairs measure capture separately. GPU clocks are unlocked.
Graph construction can outweigh the benefit on short requests or when
requests repeatedly change context bounds.
