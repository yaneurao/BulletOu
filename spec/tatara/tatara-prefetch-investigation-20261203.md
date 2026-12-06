# Tatara FT gather prefetch investigation

Tatara commit `d4eca5e` batches independent loads up to 12 positions ahead. A temporary CUDA implementation tested the same idea in BulletOu's HalfKA-hm2 FP32 inverse-index FT gradient gather. The existing four partial sums and accumulation order were preserved; 4-, 8- and 12-position variants matched the existing implementation exactly for synthetic feature lists of lengths 0, 1, 3, 4, 11, 12, 13, 23, 24, 25 and 51, including overwrite and repeated accumulation.

On an RTX 4090, a CUDA-event microbenchmark used synthetic inputs: FT width 2304, 16,384 features, batch 8,192, and feature occurrence lengths repeating 0, 1, 4, 12, 24, 48, 96 and 192. After warmup, each reported time is the mean of 10 kernel launches; the order was reversed for the second measurement.

| Variant | First mean | Second mean |
| --- | ---: | ---: |
| Existing | 8.2021 ms | 8.0553 ms |
| 12-position prefetch | 19.2117 ms | 19.2513 ms |
| 8-position prefetch | 18.6249 ms | 18.6579 ms |
| 4-position prefetch | 19.1567 ms | 19.1728 ms |

These are synthetic kernel timings, not end-to-end throughput or evidence about real teacher occurrence distributions. All three candidates were slower under this condition, so the experimental kernels and benchmark code were removed. No training run or match was started, and no conclusion is drawn about the FP16 gather path.
