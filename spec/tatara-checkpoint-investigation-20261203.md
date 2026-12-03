# Tatara latest-checkpoint and BulletOu save costs

Tatara `60d1237` adds an optional periodic raw checkpoint between normal saves. It also stores loader state and retains two latest pairs. This limits lost work, but the raw checkpoint still includes optimizer state. It does not establish that each checkpoint is fast.

The existing BulletOu log for `20261107/minicon4` reported saves of 88.522 s and 92.839 s including a 6.59 GiB state.bin. The referenced epoch 9 checkpoint has 7,073,787,169 bytes in state.bin and 312,857,654 bytes in nn.bin. These are observed sizes and total save times; they do not isolate raw state writing from export, synchronization or storage effects.

To assess one CPU cost, a standalone Rust `-O` microbenchmark replicated `write_f32_values_to_writer`'s 64 Ki-value chunk conversion of 256 MiB of f32 data, with the resulting buffers passed to `black_box` instead of a file. Four runs took 36.377, 37.141, 36.553 and 36.232 ms. An unsafe native-endian slice view was also measured at about 0.001 ms, but it does not touch the contents and is not an I/O comparison. Extrapolating conversion time to 6.59 GiB gives roughly 0.96-0.98 s, subject to cache, CPU, data and measurement differences. This is not an end-to-end checkpoint benchmark.

The existing streaming writer round-trip test passed. No serialization change or new checkpoint scheduling was adopted: the synthetic result does not show a material improvement in actual saving, and skipping nn.bin alone has not been measured. A real comparison must separately time state serialization/write/sync, nn.bin generation/write, and metadata, using an isolated output location, before deciding whether an optional raw checkpoint is worthwhile. The user's training was not started.

## 512 MiB disk-write experiment

On 2026-12-03, 512 MiB was read from the existing epoch 9 state.bin into memory and written three times to separate temporary files at the root of D:. Each file was opened with `DeleteOnClose`, written with an 8 MiB buffer, explicitly flushed with `Flush(true)`, closed, and confirmed absent afterwards. Times for write plus flush were 4.470, 5.749 and 5.671 seconds (approximately 115, 89 and 90 MiB/s). Flush itself accounted for 0.007, 0.016 and less than 0.001 seconds respectively. These measurements include OS and disk caching effects and do not measure checkpoint export or prove that a 6.59 GiB write has the same speed.

To permit actual full-checkpoint measurements, SFNN numbered saves now print `[checkpoint-save]`: `state-and-metadata` includes directory creation, state serialization/write/sync and checkpoint sidecars; `publish-and-nn-export` includes publishing the checkpoint, nn.bin export and marker handling; `summary-and-gptq` includes summary updates and any automatic GPTQ export. The existing total save timing remains unchanged. The timings have not yet been measured on a real training checkpoint with this change.
