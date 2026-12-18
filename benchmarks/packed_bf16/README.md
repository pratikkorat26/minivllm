# Packed BF16 single-request decode

On an RTX 4070 Laptop GPU running PyTorch 2.15.0+cu132, LFM3-1.7B decoded
29.8% more tokens per second. Median time for a 96-token response fell 22.0%.
Both modes used CUDA Graphs with prefix reuse and speculative decoding disabled.

| Prompt | Dense tokens/s | Packed tokens/s | Dense request ms | Packed request ms |
| --- | ---: | ---: | ---: | ---: |
| Chat | 61.39 | 80.29 | 1613.77 | 1250.62 |
| Code | 61.67 | 79.70 | 1601.55 | 1260.78 |
| JSON | 61.52 | 79.87 | 1613.59 | 1257.72 |
| All requests | 61.52 | 79.86 | 1612.89 | 1257.77 |

Run from the repository root with a CUDA GPU and Triton.

```bash
python -m benchmarks.packed_bf16.compare > packed-run.json
```

The two engines share one resident model and capture separate graphs. After
one chat warmup per mode (rep -1), the benchmark alternates execution order
each round for four rounds. Each request runs alone with greedy sampling and
a fresh prefill. The table shows medians of engine decode rates and synchronized
wall times around generation. All 12 measured pairs produced identical token
IDs. See the [raw samples](results.json), where the second row of each pair
records equality. Device speed, prompt length and graph warmup affect results.

## How it works

For eligible projections the kernel reads 12 bits per typical weight, keeping
the sign, seven mantissa bits and four rebased exponent bits. Outliers use a
separate list with the original BF16 bits and column index. The kernel expands
values in registers and accumulates in FP32. Weight encoding is lossless.
A different reduction order can still change rounding and token choices.

The selected projections occupy 3,456,106,496 bytes in dense form and
2,597,694,548 bytes packed, including offsets and exceptions. That reduces
the weight payload per full pass by 24.8%. These figures describe tensor
sizes. Actual DRAM traffic depends on the GPU and its caches.

Packing took 0.52 seconds once after model loading, outside the measured
requests. The packed copy adds 2.42 GiB of resident memory plus temporary
workspace during conversion. Dense weights remain available for multi-row
prefill and batches. Treat weights as immutable and rebuild the runtime when
switching checkpoints. For a short one-off CLI request, packing and graph
capture can outweigh the decode savings.
