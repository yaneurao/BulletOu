# SFNN factorizer

Use `--sfnn-l1-factorizer-alpha` (JSON: `sfnn_l1_factorizer_alpha`) for L1 coefficients, e.g. `"sfnn_l1_factorizer_alpha": "shared=0.5"`. The old `--sfnn-factorizer-alpha` / `sfnn_factorizer_alpha` names remain aliases. Grid search accepts `--grid sfnn_l1_factorizer_alpha shared=0.5 shared=1.0`. Persisted grid settings, CSV columns and checkpoint compatibility signatures retain the internal name `sfnn_factorizer_alpha` to preserve existing run identities and resume behavior. Computation and defaults are unchanged.

<a href="../../ja/advanced/sfnn-factorizer.md"><img alt="Read in Japanese" src="https://img.shields.io/badge/Lang-Japanese-2563EB?style=flat-square"></a>

Use `--sfnn-l1-factorizer none/shared/axis/pair` (JSON: `sfnn_l1_factorizer`) for L1; normal training defaults to `shared`. The old `--sfnn-factorizer` / `sfnn_factorizer` names remain aliases. Grid search accepts `--grid sfnn_l1_factorizer none shared axis pair`. Persisted grid settings and columns use the canonical names; internal checkpoint compatibility signatures remain unchanged. This option is independent of `sfnn_ft_factorizer`.

You do not need this page for a first training run. Read it when you want to compare architectures with many buckets, such as `hand1024`, `k29k29`, or `progress8`.

## Configure FT sharing separately from later-layer sharing

### Convert a trained FT factorizer to OFF

Standalone training/grid search supports `"ft_factorizer": {"epoch1": true, "epoch3": false}` for an automatic fold at epoch 3 (non-BN SFNN HalfKA2 / HalfKA_hm2 only). Resume with the same settings: ON checkpoints fold on restoration; OFF checkpoints load unchanged. No manual conversion is needed. See [per-epoch settings](epoch-settings.md#disable-the-ft-factorizer-at-an-epoch-boundary).

`SFNN_halfka2` and `SFNN_halfkahm2` architectures also share weights in the feature transformer (FT), the first layer that turns input features into neuron activations.
For king position `k` and piece feature `p` (piece type, ownership, square, etc.), each FT neuron's weight is:

```text
effective_FT_weight[k, p] = individual_weight[k, p] + alpha_FT * shared_weight[p]
```

The shared weight receives gradients from the same piece feature across king positions. Individual weights remain trainable, so king-specific differences can still be learned.
Shared weights start at zero and are added to the individual weights when exporting `nn.bin`.

`SFNN_halfkahm2` adds 1,629 shared piece rows after the 73,305 base rows. To resume an older checkpoint without shared rows, set `"sfnn_ft_factorizer": false`.

FT factorization is enabled by default. `--ft-factorizer false` disables allocation, addition, and updates of the shared FT weights.
The canonical name is `sfnn_ft_factorizer` (CLI: `--sfnn-ft-factorizer`). `ft_factorizer` / `--ft-factorizer` remain aliases. L1 uses `sfnn_l1_factorizer`, with `sfnn_factorizer` as its legacy alias. Grid settings and CSV columns use canonical names. Legacy manifests are normalized on read without changing trial IDs, folders or historical values.
This switch also applies to `NNUE_halfkp` architectures. Inputs without an FT factorizer do not gain shared rows.

`--sfnn-factorizer` controls **L1 sharing only**, independently of the FT.
L2 and L3 contain only per-bucket weights and biases: no shared, axis, or pair terms.
Compact L1 (grouped/common-shard) supports explicitly selected `sfnn_l1_factorizer` values `shared`, `axis`, and `pair`. The default remains disabled for compact architectures. Only connected coordinates contribute or receive gradients. Epoch switching, L1 QAT, revive, checkpoint restore, and nn.bin export are supported.

| HalfKA2 with dense L1: options | FT sharing | L1 sharing |
|---|---|---|
| Neither option specified | On | `shared` |
| `--sfnn-factorizer none` | On | None |
| `--ft-factorizer false` | Off | `shared` |
| `--ft-factorizer false --sfnn-factorizer none` | Off | None |

To compare fresh training with all this sharing disabled, add these fields to `bulletou-settings.json`:

```json
"ft_factorizer": false,
"sfnn_factorizer": "none"
```

To enable FT factorization, omit `ft_factorizer` or set it to `true`. Startup prints `FT factorizer = on/off`.
`sfnn_l1_factorizer_alpha` does not scale the shared FT weights.

Loading `state.bin` through `--resume` or `--initial-state` requires the same FT setting as the saved checkpoint.
Changing ON/OFF changes weight and optimizer-state array sizes and produces an explicit error; there is no automatic conversion.
A worker session also cannot change its FT ON/OFF setting between trials.

Training rejects `state.bin` files containing L2/L3 factorizer tensors with an explicit error.
Dropping these tensors without applying their saved alpha/count settings would change the output, so no automatic conversion is performed.
Resume from a checkpoint without L2/L3 factorizers or start a fresh run. Existing files are not modified.

### FT and L1 shared strength

For `SFNN_halfka2` and `SFNN_halfkahm2`, `--ft-factorizer-alpha` controls the shared FT coefficient.
Its default is 1.0 and its range is 0–100. L1 shared uses the independent
`--sfnn-l1-factorizer-alpha shared=...` option.

```powershell
--ft-factorizer-alpha 0.5 `
--sfnn-factorizer shared `
--sfnn-l1-factorizer-alpha shared=0.5
```

Equivalent fields in `bulletou-settings.json`:

```json
{
  "ft_factorizer_alpha": 0.5,
  "sfnn_factorizer": "shared",
  "sfnn_l1_factorizer_alpha": "shared=0.5"
}
```

These are not learning-rate-only multipliers: forward uses
`individual_weight + 0.5 * shared_weight`, and the shared-weight gradient also
gets multiplied by 0.5. With L1 count gating, the individual term is
`c(count) * individual_weight`. Export folding and both GPU/CPU quantized
validation use the same coefficient. FT biases are not shared terms and are not scaled.

`sfnn_l1_factorizer_alpha: "all=0.5"` controls L1 shared/axis/pair, not the FT.
FT alpha 0 keeps the shared array allocated with zero contribution;
`ft_factorizer: false` removes the array entirely. These are different settings.
Non-default FT alpha is supported only for `SFNN_halfka2` / `SFNN_halfkahm2` with FT sharing enabled.
Other architectures, including `NNUE_halfkp`, or `ft_factorizer: false` produce an error.

### Rebasing when alpha changes

Changing alpha without transforming the weights changes the output immediately.
Between worker trials, and when loading a `state.bin` that records its coefficients
through `--initial-state` / `--resume`, FT and L1 shared terms are automatically
rebased. For positive coefficients:

```text
r = old_alpha / new_alpha
new_shared_weight = r * saved_shared_weight
new_alpha * new_shared_weight = old_alpha * saved_shared_weight
```

Changing 1.0 to 0.5 doubles the shared weight, preserving its immediate effective
contribution. Future gradients and updates differ; this does not promise the same
training trajectory. Ranger slow params are multiplied by `r`, momentum by
`1/r`, and velocity by `1/r²`. Ratios are not silently capped;
unrepresentable ratios produce an error.

Zero transitions have separate rules:

- Positive to zero: fold the shared contribution into individual weights and their
  slow params, then clear the shared weights and their optimizer state. Because
  merged momentum/velocity cannot be transferred exactly, clear those two states
  for the affected individual weights.
- Zero to positive: clear dormant shared weights and their optimizer state before
  enabling the term, preventing stale values from reappearing.
- If any L1 residual count gate is zero, its individual term cannot absorb the
  shared contribution. Setting L1 shared alpha to zero fails before changing weights;
  keep its alpha positive.

This describes alpha changes. It does not guarantee preservation of all effects
when count settings or factorizer structure are changed at the same time.

Worker rebase updates existing GPU buffers in place without allocating another
full weight copy in VRAM. Checkpoint loading transforms host weights and optimizer
state in place before upload.

`state.bin` records the FT and L1 shared coefficients in
`nnue/train/shared_coefficients`. If that record is absent, FT alpha is read as 1;
L1 shared cannot be automatically rebased because its saved coefficient is unknown,
so a warning is printed. Use the same L1 shared coefficient as at save time for
such files. The source `state.bin` is not overwritten.

## 1. What the factorizer does

LayerStack switches the later network by position bucket. For example:

```text
SFNN_halfka2_1024_8_64_hand1024_k3k3_progress4
```

This architecture has:

```text
hand1024 * k3k3 * progress4 = 1024 * 9 * 4 = 36,864 stacks
```

If every stack owns independent weights, the model becomes more expressive. The cost is teacher density: each individual stack receives fewer positions. Rare buckets can become noisy, and validation loss or post-quantization loss can become unstable.

The factorizer mitigates this by letting stacks share common components. Roughly, each stack weight is represented as a sum of individual and shared components.

```text
W_effective = W_base + W_shared + W_axis + W_pair
```

`W_effective` is the weight used by forward propagation. Here, `W` means one L1 weight or bias element. L2 and L3 do not use this sum.

## 2. Bucket axes and stack index

BulletOu composes the LayerStack index in this order:

```text
stack = ((hand_bucket * king_bucket_count) + king_bucket) * progress_bucket_count
      + progress_bucket
```

If an architecture does not have an axis, that axis has one bucket.

| Axis | Examples | Meaning |
|---|---|---|
| hand | `hand4`, `hand16`, `hand64`, `hand64z`, `hand256`, `hand1024` | hand-piece state for side-to-move and opponent |
| king | `k3k3`, `k9k9`, `k9k9z`, `k13k13z`, `k21k21`, `k21k21z`, `k29k29` | king-position bucket |
| progress | `progress2`, `progress4`, `progress8`, `progress16`, `progress32` | game-progress bucket |

The factorizer uses these hand / king / progress axes to decide which stacks share components.

## 3. `shared`

`shared` adds one common component to every stack.

```text
W_effective[hand, king, progress]
  = W_base[hand, king, progress]
  + alpha_shared * W_shared
```

This is the coarsest sharing. BulletOu defaults to `--sfnn-factorizer shared`.

For fresh training, L1 shared weights use uniform `[-0.01, +0.01]` initialization and shared biases start at zero, matching tatara.
`--nnue-pytorch-init-scale` does not scale this shared-weight range. Shared FT weights still start at zero.
Resuming preserves saved L1 shared weights instead of reinitializing them.

With FT sharing enabled, L1 `shared` at alpha=1, and no count corrections, the sharing structure matches tatara's LayerStack.
This does not imply equivalent training overall: loss, optimizer, and architecture settings can differ.

### Weights and biases for fresh training

SFNN defaults use the same initialization distributions and ranges as tatara's LayerStack.

| Parameter group | Initial values |
|---|---|
| Individual FT weights | Uniform `[-sqrt(1 / input_features), +sqrt(1 / input_features)]` |
| Shared FT weights | Zero |
| Per-bucket L1 weights, shared L1 weights, L2/L3 weights | Uniform `[-0.01, +0.01]` |
| All biases | Zero |

Per-bucket L1/L2/L3 weights use different random samples for each bucket, not copies of one bucket's weights.
Fixed seeds make fresh runs reproducible with the same settings. The actual random sequences are not claimed to match tatara.

Optional range multipliers all default to `1.0`:

- `--nnue-pytorch-init-scale`: scales the initial ranges of individual FT and per-bucket L1/L2/L3 weights, not shared L1 weights.
- `--sfnn-init-l2-l3-scale`: an additional L2/L3 multiplier. The half-width is `0.01 × nnue-pytorch-init-scale × this value`.
- `--sfnn-init-l2-scale` / `--sfnn-init-l3-scale`: replaces `sfnn-init-l2-l3-scale` for the specified layer.

These settings apply to fresh training only. Resuming from `state.bin` preserves saved weights without reinitializing them.

## 4. `axis`

`axis` adds components for each single bucket axis.

```text
W_effective[hand, king, progress]
  = W_base[hand, king, progress]
  + alpha_shared   * W_shared
  + alpha_hand     * W_hand_axis[hand]
  + alpha_king     * W_king_axis[king]
  + alpha_progress * W_progress_axis[progress]
```

Only axes present in the architecture are used. For example, plain `k3k3` has no hand/progress axis. `hand1024_k3k3_progress4` has all three axes.

### Hand-axis decomposition

A hand bucket is the product of the side-to-move hand bucket and the opponent hand bucket.

| Setting | Per-side bucket count `D` | Total hand buckets |
|---|---:|---:|
| `hand4` | 2 | 4 |
| `hand16` | 4 | 16 |
| `hand64` | 8 | 64 |
| `hand64z` | 8 | 64 |
| `hand256` | 16 | 256 |
| `hand1024` | 32 | 1024 |

The composition is:

```text
hand_bucket = stm_hand_bucket * D + non_stm_hand_bucket
```

`hand=axis` does not store 1024 independent axis components for `hand1024`. It decomposes the hand axis into the two per-side directions:

```text
W_hand_axis[hand_bucket]
  = W_hand_stm_axis[stm_hand_bucket]
  + W_hand_non_stm_axis[non_stm_hand_bucket]
```

For `hand1024`, each side has 32 buckets, so the hand-axis component count is `32 + 32 = 64`. This is much smaller than 1024 direct components and gives rare hand combinations a useful shared signal.

### King axis / progress axis

King and progress axes follow the same idea.

```text
W_king_axis[king_bucket]
W_progress_axis[progress_bucket]
```

For `k3k3`, the king bucket is a product of three side-to-move king zones and three opponent king zones. BulletOu internally decomposes king axis into those two directions. So `k3k3` has `3 + 3 = 6` king-axis components.

For `progress8`, the progress axis has 8 components.

## 5. `pair`

`pair` shares components for pairs of axes in addition to single axes.

```text
W_effective[hand, king, progress]
  = W_base[hand, king, progress]
  + alpha_shared   * W_shared
  + alpha_hand     * W_hand_axis[hand]
  + alpha_king     * W_king_axis[king]
  + alpha_progress * W_progress_axis[progress]
  + alpha_pair     * W_king_hand_pair[hand, king]
  + alpha_pair     * W_king_progress_pair[king, progress]
  + alpha_pair     * W_hand_progress_pair[progress, hand]
```

`--sfnn-factorizer pair` also enables `shared` and all available axis components. It does not mean “pair terms only”.

For `hand1024_k3k3_progress4`, the available pair terms are:

| Pair term | Sharing meaning | Component count |
|---|---|---:|
| `king-hand` | Same hand and king, shared across progress | `1024 * 9 = 9,216` |
| `king-progress` | Same king and progress, shared across hand | `9 * 4 = 36` |
| `hand-progress` | Same hand and progress, shared across king | `1024 * 4 = 4,096` |

For example, `hand-progress` means “use a component for the same hand state and progress bucket, regardless of king bucket.”

## 6. CLI settings

Common settings:

| Setting | Meaning |
|---|---|
| `--sfnn-factorizer shared` | Use one common component for every stack. Default |
| `--sfnn-factorizer none` | Disable factorizer |
| `--sfnn-factorizer axis` | Use every hand / king / progress single axis present in the architecture |
| `--sfnn-factorizer pair` | Use `shared`, available axis terms, and available pair terms |
| `--sfnn-factorizer king=axis,hand=axis` | Specify axes explicitly |
| `--sfnn-factorizer king-hand,hand-progress` | Specify pair terms explicitly |

Example using pair terms for `hand1024_k3k3_progress4`:

```bash
--arch SFNN_halfka2_1024_8_64_hand1024_k3k3_progress4
--sfnn-factorizer pair
```

This enables the supported subset of:

```text
shared
king-axis
hand-axis
progress-axis
king-hand
king-progress
hand-progress
```

## 7. `--sfnn-l1-factorizer-alpha`

`--sfnn-l1-factorizer-alpha` controls how strongly factorizer terms are added during forward propagation.

```text
W_effective = W_base + alpha * W_factorizer
```

`alpha=1.0` is the standard value. `alpha=2.0` adds that component at twice its stored value, and the gradient into that factorizer tensor is also doubled. The accepted range is `0.0` to `10.0`.

Set every term to the same strength:

```bash
--sfnn-factorizer pair
--sfnn-l1-factorizer-alpha all=3.0
```

Set all single-axis terms and all pair terms:

```bash
--sfnn-factorizer pair
--sfnn-l1-factorizer-alpha axis=4.0,pair=4.0
```

Weaken only the hand-axis term:

```bash
--sfnn-factorizer axis
--sfnn-l1-factorizer-alpha hand=0.80
```

`hand=` changes only the hand-axis strength. Pair terms such as `hand-progress` and `king-hand` are controlled by `pair=`.

```bash
--sfnn-factorizer pair
--sfnn-l1-factorizer-alpha hand=0.80,pair=2.0
```

In this example, hand-axis uses 0.8 and pair terms use 2.0.

You can combine `all=` with more specific keys. Later keys win.

```bash
--sfnn-factorizer pair
--sfnn-l1-factorizer-alpha all=3.0,pair=4.0
```

Here, `shared` and `axis` use 3.0, while `pair` uses 4.0.

## 8. Export to `nn.bin`

When BulletOu writes `nn.bin`, it folds factorizer terms into `W_effective`.

```text
W_export = W_base + alpha_shared * W_shared + ...
```

The engine does not need to know about the factorizer. It reads ordinary folded stack weights.

`state.bin` keeps base weights and factorizer tensors separately. When you change factorizer settings for continued training, check the startup log to confirm which tensors are active.

## 9. Choosing settings

| Situation | Good candidates |
|---|---|
| Plain `k3k3` is already stable | `shared` or `axis` |
| Many king buckets such as `k29k29` | `king=axis` |
| Using `hand1024` | `hand=axis`, or `pair` |
| Combining axes such as `hand1024_k3k3_progress4` | `pair` |
| qloss is unstable | Raise `alpha`, or try the saturation penalty |
| Factorizer feels too restrictive | Lower `alpha`, or do a short `none` fine-tune |

For large bucket configurations, `none` lets each stack learn independently, but rare buckets can drift. `axis` and `pair` restrict the model a little, in exchange for sharing evidence between related buckets.

## 10. Saturation penalty

With strong factorizer settings or many buckets, folded i8 weights in `nn.bin` can hit the quantization edge. If post-quantization loss or accuracy is the main problem, you can try:

```bash
--sfnn-saturation-penalty 1e-7
```

This is off by default.

## 11. Count-aware decay for rare buckets

Architectures such as `hand1024_k3k3_progress8` have many stacks, and some buckets may appear only rarely. If a rare bucket is allowed to learn a large independent residual from just a few positions, it can drift away from the shared structure.

BulletOu can pre-count bucket occurrences from the teacher data and use that count to apply a weaker or stronger decay to the base stack residual. Here, “residual” means the per-stack base weight, not the shared factorizer tensor.

First, create a count.bin file:

```powershell
.\target\release\examples\bulletou.exe bucket-count `
  --teacher D:\sojoteam_datasets `
  --arch SFNN_halfka2_1024_8_64_hand1024_k3k3_progress4 `
  --progress-bin C:\path\to\same-progress\progress.bin `
  --positions 500000000 `
  --buffer-mb 1024 `
  --read-buffers 3 `
  --output D:\BulletOu-snapshots\counts\hand1024-k3k3-progress4-count.bin
```

For architectures containing `progressN`, `--progress-bin` or `--nn-bin` is required. The bucket is determined by weights in the external `progress.bin`, with no bias. `--nn-bin` locates the sibling `progress.bin`. In normal workflows, use the `progress.bin` saved next to the checkpoint. If you only have an existing `state.bin`, extract `progress.bin` first:

```powershell
.\target\release\examples\bulletou.exe export-progress-bin `
  --arch SFNN_halfka2_1024_8_64_hand1024_k3k3_progress4 `
  --state-bin C:\path\to\checkpoint\state.bin `
  --output C:\path\to\checkpoint\progress.bin
```

`--nn-bin` is still accepted for convenience, but `progress.bin` makes it easier to manage the progress classifier separately from the evaluation weights. Architectures without `progressN` do not need `--progress-bin` or `--nn-bin`.

When you use count.bin with a `progressN` architecture, keep the progress bucket assignment aligned with the parameters used to create the count file. If the progress parameters keep changing after count.bin is built, the bucket distribution represented by count.bin drifts away from the buckets used during training.

For count-aware fine-tuning, load the classifier used to produce count.bin:

```powershell
--sfnn-bucket-counts D:\...\count.bin `
--sfnn-progress-bin C:\path\to\checkpoint\progress.bin
```

With `--sfnn-progress-bin`, BulletOu loads the classifier at training start. When resuming without it, the classifier from `state.bin` is used. For a fresh run, supply a `progress.bin` trained with the dedicated [`progress-train`](progress-training.md) command; otherwise the untrained initial classifier stays fixed.

Normal training always keeps the classifier fixed and uses the same hard q16 Progress bucket rule exported to `nn.bin`. Evaluation loss never updates the classifier, and validation batches can reuse their GPU cache.

`count.bin` and `progress.bin` are not strictly paired. This is intentional: experiments sometimes need a provisional count file and a provisional progress classifier. For ordinary use, pass the same `progress.bin` that was used to build the count file.

If you omit `--positions`, BulletOu scans every file in the teacher path once. Keep `--positions` when you want to sample only a prefix of a very large teacher set.

For fixed-size `.psv` / `.bin` records, BulletOu uses a dedicated fast path. It keeps several read buffers and reads into one buffer while counting another one. The implementation uses queues, but the buffers are reused like a ring buffer.

| Option | Meaning | Typical value |
|---|---|---|
| `--buffer-mb` | Size of one read buffer | default `1024` |
| `--read-buffers` | Number of read buffers | default `3`, minimum `2` |

Memory use is roughly `--buffer-mb × --read-buffers`. For example, `--buffer-mb 1024 --read-buffers 4` uses about 4GiB for read buffers. Larger is not always faster. If disk throughput is uneven, try `3` or `4`; for small cached inputs, smaller buffers may be faster.

Progress output separates the average speed from the recent interval speed:

```text
[count] ... avg_pos/s=... inst_pos/s=... read_wait=... count=...
```

`avg_pos/s` is the average since start. `inst_pos/s` is the speed of the latest progress interval. If `read_wait` is large, the run is mostly waiting for disk reads. If `count` is large, bucket decode/count is the main cost.

Then pass it during training:

```powershell
--sfnn-factorizer pair `
--sfnn-l1-factorizer-alpha all=1.0 `
--sfnn-bucket-counts D:\BulletOu-snapshots\counts\hand1024-k3k3-progress4-count.bin
```

`count.bin` stores counts for full LayerStack buckets. The same file can also be used for axis and pair factorizer confidence; BulletOu derives those counts by summing the stacks that touch each axis or pair row.

When `--sfnn-bucket-counts <count.bin>` is set and an SFNN factorizer is active, BulletOu enables the residual count gate by default. This is not an extra regularization loss. It directly scales the bucket-specific residual used by forward according to that bucket's count.

### Residual count gate

With a factorizer, the effective weight can be read as:

```text
W_effective =
    gate_stack * W_residual
  + shared_alpha * W_shared
  + axis_alpha   * confidence_axis * W_axis
  + pair_alpha   * confidence_pair * W_pair
```

`gate_stack` is computed per stack:

```text
residual_params_per_bucket = number of bucket-specific residual parameters per bucket
K = residual_params_per_bucket * --sfnn-residual-count-gate-confidence
gate_stack = count_stack / (count_stack + K)
```

When `--sfnn-bucket-counts` is set, the default `--sfnn-residual-count-gate-confidence` is `1.0`. This means: do not strongly trust a bucket-specific residual until that bucket has appeared about as many times as its own residual parameter count.

This gate is used consistently by training forward, gradient flow, GPU quantized validation, and `nn.bin` export. The qvalid path and exported `nn.bin` therefore use the same model formula.

Disable it explicitly when you want to load the count file only for statistics or for other count-confidence options:

```powershell
--sfnn-residual-count-gate-confidence 0
```

| count | Behavior |
|---:|---|
| `0` | Do not use the bucket-specific residual; rely on factorizer terms |
| `K` | Use 50% of the bucket-specific residual |
| `9K` | Use 90% of the bucket-specific residual |
| Very large count | `gate_stack` approaches 1 |

This gate and residual decay apply to L1 with an active factorizer (dense or compact), not to L2 or L3.
`residual_params_per_bucket` counts only L1 weights and biases. For FT=1024 and L1 output=8, it is `1024 × 8 + 8 = 8,200`.

### Count-aware residual decay

Separately from the residual count gate, BulletOu can add a count-aware decay term to the optimizer gradient. This is experimental. Enable it with:

```powershell
--sfnn-bucket-counts D:\...\count.bin `
--sfnn-residual-count-confidence 1.0
```

The per-stack decay coefficient is:

```text
decay_stack = max_decay * min(1, sqrt((confidence_count + 1) / (count_stack + 1)))
```

`max_decay` is the maximum decay. If you enable residual count confidence and omit `--sfnn-residual-count-decay`, BulletOu uses `max_decay = 1e-7`. Override it with `--sfnn-residual-count-decay <value>` only when you need to tune the maximum decay itself.

`confidence_count` is computed from the model shape:

```text
residual_params_per_bucket = number of bucket-specific residual parameters per bucket
confidence_count = residual_params_per_bucket * --sfnn-residual-count-confidence
```

For example, `--sfnn-residual-count-confidence 1.0` means: do not trust a bucket-specific residual much until that bucket has appeared about as many times as its own residual parameter count. This is based on model degrees of freedom, not on a fraction of the total teacher positions.

| count | Behavior |
|---:|---|
| `count <= confidence_count` | Use the maximum `max_decay` |
| `count = 4 * confidence_count` | About `max_decay / 2` |
| Very large count | Almost no extra decay |

This decay does not directly affect factorizer tensors. `shared` / `axis` / `pair` components remain available, while the bucket-specific residual receives a count-dependent regularization gradient.

The residual count gate and residual count decay are separate controls. In most experiments, start with the gate alone and add decay only if you need stronger stabilization.

```text
gate:  scale W_residual in the forward formula
decay: add a regularization term to gradients before optimizer update
```

### Count-aware axis / pair confidence

These options dampen factorizer rows themselves:

```powershell
--sfnn-bucket-counts D:\...\count.bin `
--sfnn-axis-count-confidence 1.0 `
--sfnn-pair-count-confidence 1.0
```

The common axis option is used for king / hand / progress axis rows unless you override one of them:

```powershell
--sfnn-axis-count-confidence 2.0 `
--sfnn-king-axis-count-confidence 4.0 `
--sfnn-hand-axis-count-confidence 0.5 `
--sfnn-progress-axis-count-confidence 0.0
```

The common pair option is used for king-hand / king-progress / hand-progress pair rows unless you override one of them:

```powershell
--sfnn-pair-count-confidence 10.0 `
--sfnn-king-hand-pair-count-confidence 4.0 `
--sfnn-king-progress-pair-count-confidence 8.0 `
--sfnn-hand-progress-pair-count-confidence 20.0
```

For each axis or pair row, BulletOu sums the counts of all LayerStack buckets that use that row. It then multiplies the corresponding factorizer contribution by:

```text
confidence = count_term / (count_term + term_params * option_value)
```

`term_params` counts the L1 weights and biases in one axis or pair row; L2/L3 are excluded. If the option value is `0`, the multiplier is `1` and the row is not damped. If a row has count `0` and the option is enabled, its multiplier is `0`.

For example, if `--sfnn-axis-count-confidence 2.0` and `--sfnn-king-axis-count-confidence 4.0` are both specified, king-axis rows use `4.0`; hand-axis and progress-axis rows use `2.0`. The same rule applies to pair rows.

With both alpha and count confidence, the effective weight is:

```text
W_effective =
    gate_stack * W_residual
  + shared_alpha * W_shared
  + axis_alpha   * confidence_axis * W_axis
  + pair_alpha   * confidence_pair * W_pair
```

This is useful when you want `shared` to remain as the broad prior, while axis or pair rows that have almost no observations are kept weak until the data supports them.

### `count.bin` file format

Normally you create this file with `bulletou.exe bucket-count`; you do not need to write it by hand. If you want to inspect it from another tool, the layout is below. All integer fields are little-endian. `count.bin` does not contain progress parameters; keep the progress classifier in a separate `progress.bin`.

| Order | Type | Meaning |
|---:|---|---|
| 1 | `u8[8]` | Magic bytes: ASCII `BOUCNT1\0` |
| 2 | `u32` | Version. Currently `1` |
| 3 | `u32` | Byte length of the architecture name |
| 4 | `u8[arch_len]` | UTF-8 architecture name, for example `SFNN_halfka2_1024_8_64_hand1024_k3k3_progress4` |
| 5 | `u64` | Number of positions scanned |
| 6 | `u32` | Number of stacks |
| 7 | `u32[stack_count]` | Occurrence count for each LayerStack bucket |

`counts[i]` is the occurrence count for LayerStack bucket index `i`. When you pass the file with `--sfnn-bucket-counts`, BulletOu checks that the architecture name and stack count match the current `--arch`.

Counts are stored as `u32`, so one bucket cannot exceed 4,294,967,295 occurrences. If a bucket would overflow, count a smaller prefix with `--positions`.

### `progress.bin` file format

`progress.bin` stores only the progress-bucket classifier for `progressN` SFNN architectures. BulletOu writes it next to each checkpoint. Use `export-progress-bin` if you need to extract it from an existing `state.bin`:

```powershell
.\target\release\examples\bulletou.exe export-progress-bin `
  --arch SFNN_halfka2_1024_8_64_hand1024_k3k3_progress4 `
  --state-bin D:\...\0029\state.bin `
  --output D:\...\0029\progress.bin
```

The format is `f64 little-endian[81][1548]`, matching tatara / YaneuraOu PR #326: no header or bias, exactly 1,003,104 bytes. It is not embedded in `nn.bin`. See [file format and inference](progress-training.md#file-format-and-inference).

The file is intentionally separate from `count.bin`. BulletOu does not enforce that the two files were produced together, so you can swap progress classifiers during experiments.

## SFNNv20 partial Threat width and factorizer

For SFNNv20 with CYF ThreatFull NEE CYF_EK, the training settings can include:

```json
"sfnn_threat_width": 256,
"sfnn_threat_factorizer": true
```

The Threat width must be positive, even, and no larger than the FT width. Threat features contribute to the first half of the selected width in each FT half; the remaining units receive no Threat contribution. The factorizer shares weights by attacker side, attacker piece class, target side, and target piece class. If only `sfnn_threat_factorizer` is specified, the Threat width equals the FT width. Omitting both options uses the existing training path.

The width and factorizer are part of the checkpoint layout and cannot be changed when resuming that checkpoint. For partial width, `nn.bin` records `,ThreatWidth=T` in its architecture string and stores compact Threat rows. Loading it requires corresponding YaneuraOu support; full-width export retains the existing format.


### Threat square factorization

`threat_square_factorize` defaults to false. Enable pair sharing and use a Threat width divisible by eight. Within each ordered piece pair, rows share weights by source square, destination square and displacement. This adds 55,584 training rows.

The pair multiplier (default 1.0) scales the base LR. The square multiplier (default 0.15) scales the Threat LR after `threat_lr_mult`. The example gives 1.0 and 0.075 times the base LR respectively. Keep the square flag unchanged on resume. The four shared rows are folded into the physical weight before quantization, preserving the arch name and `nn.bin` size.

```json
{
  "sfnn_threat_width": 512,
  "sfnn_threat_factorizer": true,
  "threat_square_factorize": true,
  "threat_lr_mult": 0.5,
  "threat_pair_virtual_lr_mult": 1.0,
  "threat_square_virtual_lr_mult": 0.15
}
```

### Sampling FT weight gradients

For the SFNNv20 packed Threat path, `"ft_grad_keep": 0.5` enables tatara-style stochastic sampling of positions for FT weight gradients. The range is 0.05-1.0; the default 1.0 disables sampling. The value is a target mean probability, with probabilities chosen according to per-position gradient norms. Kept gradients are corrected by the inverse of the actual sampling probability. Piece, Threat and EK weights and their FT factorizers are sampled; FT bias and later layers use all positions.

The draw is determined by `teacher_shuffle_seed` and the optimizer step. Check both speed and training quality for your settings. Both values of `all_optim` are supported. Values below 1.0 require a Threat width or Threat factorizer.

To change the target at an epoch boundary, use `"ft_grad_keep": {"epoch1": 1.0, "epoch3": 0.5}`. The active epoch's value is also applied when resuming a checkpoint.

### Sampling positions by L1 input gradient

For SFNNv20 packed Threat, set `"ft_grad_keep_from_l1": true` (CLI `--ft-grad-keep-from-l1`)
to sample by the L2 norm of each position's L1 input gradient in epochs where `ft_grad_keep` is below 1.
The default is false. This example enables sampling only for epochs 3 through 13.

```json
{
  "ft_grad_keep": {"epoch1": 1.0, "epoch3": 0.5, "epoch14": 1.0},
  "ft_grad_keep_from_l1": true
}
```

The trainer estimates retention probabilities before backpropagating through the FT activation.
The tiled GPU path uses a 16×16 Gram matrix per bucket and computes full L1 input gradients
only for retained positions. Other paths, including small batches, use the gradients directly.
Floating-point rounding may change which positions are retained.
Both FT weights and FT bias use only retained positions, with each contribution divided by the actual
retention probability. L1 and later layers still use all positions. Sampling ignores FT saturation
and changes training results. FP16 FT gradient storage is optional.

### FT weight update interval

`ft_update_interval` (CLI `--ft-update-interval`) defaults to 1 for an update on every step. Values 2, 3 and 6 require SFNNv20 packed Threat, Ranger, `ft_grad_keep < 1` and FT and Threat widths divisible by 8. Both values of `all_optim` are supported.

```json
{
  "ft_grad_keep": {"epoch1": 1.0, "epoch3": 0.5, "epoch14": 1.0},
  "ft_update_interval": {"epoch1": 1, "epoch3": 3, "epoch14": 1}
}
```

This example accumulates up to three steps of gradients for FT weights and their factorizers during epochs 3 through 13. FT bias and later layers update every step. The trainer updates each step during the initial unrectified RAdam phase and completes partial updates at Lookahead, FT clipping, superbatch and training segment boundaries. One Cycle still advances every step.

The second moment uses the square of the summed gradient, so changing the interval changes training. Check FP16 moment clipping warnings and validation metrics.

### FT cache before QAT

When SFNNv20 packed Threat training delays FT QAT with `ft_i8_clamp` enabled, the trainer caches merged, clipped weights for the forward pass. This requires at least 4,096 positions per batch, an FT width divisible by 128 and a Threat width divisible by 8. The trainer falls back to direct accumulation if GPU memory is tight.

The cache defaults to FP32. When FP16 FT gradients are enabled, for example with `all_optim`, you can also enable FP16 caching in PowerShell before starting training.

```powershell
$env:BULLETOU_FT_FORWARD_FP16 = "1"
```

Look for `FT forward cache=FP16` at startup. Master weights, biases and accumulation remain FP32. Rounding can change training results. FT QAT switches to the int8 path. Checkpoints do not store the environment variable, so set it again when resuming in another shell. To disable it, run `Remove-Item Env:BULLETOU_FT_FORWARD_FP16`.
