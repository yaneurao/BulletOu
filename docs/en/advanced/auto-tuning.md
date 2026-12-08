# Automatic tuning

<a href="../../ja/advanced/auto-tuning.md"><img alt="Read in Japanese" src="https://img.shields.io/badge/Lang-Japanese-2563EB?style=flat-square"></a>

This page explains how to tune SFNN factorizer alpha values and count-confidence values with `tuning_parameters.py`.

Population search means that the runner trains several short candidate runs and uses the results to choose the next hyperparameters. Each generation creates `population` candidates with slightly different hyperparameters and ranks them by the configured metric. At the end of the generation, the runner performs one commit run with the selected hyperparameters and uses that checkpoint as the next generation's starting point. It does not estimate a gradient and then apply a separate small update.

## JSON files

The runner uses two JSON files.

| File | Purpose |
| --- | --- |
| `tuning-settings.json` | population search generations, population, trial length, tunable parameters, and current values |
| `bulletou-settings.json` | Normal `bulletou.exe` training options |

`tuning-settings.json` points to `bulletou-settings.json`. You normally pass only `--settings-file` to the runner.

```powershell
python .\scripts\tuning_parameters.py --settings-file .\tuning-settings.json
```

To continue the same runner, add `--resume`.

```powershell
python .\scripts\tuning_parameters.py --settings-file .\tuning-settings.json --resume
```

## `tuning-settings.json` example

```json
{
  "version": 1,
  "tuning": {
    "enabled": true,
    "generations": 100,
    "population": 100,
    "trial_sbs": 4,
    "metric": "quantized_value_loss",
    "lower_is_better": true,
    "use_worker": true,
    "seed": 1,
    "sampler": "tpe",
    "tpe_startup_trials": 16,
    "tpe_good_fraction": 0.25,
    "tpe_bandwidth": 0.05,
    "max_parameter_change_ratio": 2.0,
    "commit_source": "best",
    "save_rate": 1,
    "validation_rate": 1,
    "quantized_validation_rate": 1
  },
  "run": {
    "exe": "C:/shogi/YaneuraOuWorks/BulletOu/target/release/examples/bulletou.exe",
    "bulletou_settings_file": "./bulletou-settings.json",
    "base_checkpoint": "C:/shogi/YaneuraOuWorks/BulletOu/checkpoints/.../0256",
    "output_folder": "D:/BulletOu-snapshots/20260820",
    "temp_folder": "C:/BulletOu-tuning-temp",
    "tag_prefix": "pair2-qloss"
  },
  "parameters": {
    "shared": 1.0,
    "king_axis": { "current": 1.0, "tune": true, "min": 0.1, "max": 10.0 },
    "hand_axis": { "current": 1.0, "tune": true, "min": 0.1, "max": 10.0 },
    "progress_axis": { "current": 1.0, "tune": true, "min": 0.1, "max": 10.0 },
    "king_hand_pair": { "current": 1.0, "tune": true, "min": 0.1, "max": 10.0 },
    "king_progress_pair": { "current": 1.0, "tune": true, "min": 0.1, "max": 10.0 },
    "hand_progress_pair": { "current": 1.0, "tune": true, "min": 0.1, "max": 10.0 },
    "residual_count": { "current": 1.0, "tune": true, "min": 0.1, "max": 10.0 },
    "king_axis_count": { "current": 1.0, "tune": true, "min": 0.1, "max": 10.0 },
    "hand_axis_count": { "current": 1.0, "tune": true, "min": 0.1, "max": 10.0 },
    "progress_axis_count": { "current": 1.0, "tune": true, "min": 0.1, "max": 10.0 },
    "king_hand_pair_count": { "current": 1.0, "tune": true, "min": 0.1, "max": 10.0 },
    "king_progress_pair_count": { "current": 1.0, "tune": true, "min": 0.1, "max": 10.0 },
    "hand_progress_pair_count": { "current": 1.0, "tune": true, "min": 0.1, "max": 10.0 },
    "lr": { "current": 0.000030, "tune": true, "min": 0.000001, "max": 0.001, "log": true },
    "lr_min": { "current": 0.000010, "tune": true, "min": 0.000001, "max": 0.001, "log": true }
  }
}
```

## `bulletou-settings.json` example

`bulletou-settings.json` contains the training options you would normally pass to `bulletou.exe`. JSON keys are CLI option names without `--`, written with underscores instead of hyphens. For example, `--lr-min` becomes `lr_min`.

```json
{
  "backend": "cuda-cpp",
  "teacher": "D:/sojoteam_datasets",
  "test_teacher": "C:/shogi/teacher/test/test20231010_fg2021_dls5_ryfc20_ev8250k825.hcpe",
  "test_positions": "all",
  "arch": "SFNN_halfka2_1024_8_64_hand1024_k3k3_progress4",
  "sfnn_factorizer": "pair",
  "sfnn_bucket_counts": "D:/sojo_counts/SFNN_halfka2_1024_8_64_hand1024_k3k3_progress4-count-all.bin",
  "positions_per_superbatch": 40000000,
  "lr_schedule": "step",
  "optimizer": "ranger",
  "ft_weight_decay": 0.02,
  "virtual_ft_weight_decay": 0.02,
  "dense_weight_decay": 0.0,
  "factorized_weight_decay": 0.00004,
  "batches_per_update": 1,
  "wrm_in_offset": 0,
  "wrm_target_offset": 0,
  "sfnn_dirty_bucket_update": true,
  "teacher_memory_cache_sbs": 4,
  "sfnn_saturation_penalty": 1e-7
}
```

During population search, the runner owns these candidate-specific values, so do not put them in `bulletou-settings.json`.

| Runner-controlled setting | Why |
| --- | --- |
| `initial_state`, `initial_dataloader_pos` | Each candidate starts from a runner-selected checkpoint |
| `output`, `output_folder`, `tag` | Each candidate needs a separate output directory |
| `superbatches`, `max_epochs` | The runner sets the candidate trial length |
| `save_rate`, `validation_rate`, `quantized_validation_rate` | The runner sets candidate evaluation cadence |
| `sfnn_l1_factorizer_alpha` | Built from `parameters` for each candidate |
| `sfnn_*_count_confidence` | Built from `parameters` for each candidate |
| `lr`, `lr_min` | Optional. If these are written in `tuning-settings.json` `parameters`, the runner passes them as `--lr` / `--lr-min`. Accepted values during search are stored in `runner-state.json` |

Normal and worker training always keep the progress classifier fixed. For a fresh progress-based run, set `sfnn_progress_bin` in `bulletou-settings.json` to a trained classifier. When resuming without it, the classifier from `state.bin` is used. Only the dedicated [`progress-train`](progress-training.md) command trains the classifier; normal training can reuse validation and qvalid caches.

`teacher_memory_cache_sbs` keeps teacher records in the worker process RAM. The value means how many superbatches to keep in RAM. For example, `4` loads four superbatches of `.psv` / `.bin` teacher records and reuses them for candidate evaluation inside the same worker process.

This cache exists only inside the worker process. It disappears when the worker exits. It is not a feature that stages teacher data to SSD or `temp_folder`.

Notes:

- Only `.psv` / `.bin` teachers are supported. `.hcpe` / `.hcpe3` / `.pack` are not supported.
- If `trial_sbs` is 4, set `teacher_memory_cache_sbs` to at least 4 to use the cache. If the cache is too small, BulletOu prints a warning and falls back to normal streaming for that trial.
- A generation with `population: 0` is a single longer commit-only training run, not candidate evaluation, so the runner disables teacher memory cache automatically.
- If one superbatch is `610 * 65536` positions, four superbatches are about 160M records, or roughly 6 GiB of RAM.
- This is a worker-mode feature. If the runner starts a fresh `bulletou.exe` process for every candidate, the process exits after every candidate and the RAM cache cannot persist.

## `tuning` fields

| Field | Meaning |
| --- | --- |
| `enabled` | `true` runs population search. `false` runs one normal `bulletou.exe` job using `parameters.current` values |
| `generations` | Number of generations. One candidate is accepted per generation |
| `population` | Number of candidates tested in one generation. The example tests 100 candidates |
| `trial_sbs` | Training length per candidate. The example uses 1 trial = 4 sb |
| `metric` | Metric used to rank candidates |
| `lower_is_better` | `true` if smaller metric values are better. Ignored for `borda_count` because lower rank sum is always better |
| `use_worker` | Use a long-lived `bulletou worker` process. The default is `true` when omitted |
| `seed` | Random seed for candidate generation |
| `sampler` | `"tpe"` or `"random"`. Usually use `"tpe"` |
| `tpe_startup_trials` | Minimum completed-trial count from the same generation used for TPE density estimation. Generation 1 samples broadly until this count is reached, then uses completed trials from the same generation. Later checkpoint-based generations sample around current values until enough observations exist |
| `tpe_good_fraction` | Fraction of trials treated as good trials by TPE |
| `tpe_bandwidth` | Lower bound for the TPE distribution width. Larger values spread candidates more broadly |
| `max_parameter_change_ratio` | In generation 2 and later, limits candidate values to a ratio around the currently accepted value. `2.0` means from `current/2` to `current*2` |
| `commit_source` | Parameter source for the generation-end commit run. `"best"` uses the best measured trial; `"recommended"` uses the inferred top-trial value |
| `save_rate` | Copy a public checkpoint to `accepted-checkpoints/` every N accepted generations |
| `validation_rate` | f32 validation cadence. With population search enabled, it applies to each candidate; with `enabled: false`, it applies to the ordinary training run. `0` measures only at the end of each trial. `-1` disables it |
| `quantized_validation_rate` | Quantized validation cadence. With population search enabled, it applies to each candidate; with `enabled: false`, it applies to the ordinary training run. `0` measures only at the end of each trial. `-1` disables it |

You cannot disable a validation that the selected `metric` needs. For example, `metric: "borda_count"` uses all f32/quantized accuracy/loss values, so both validation rates must be enabled. Use `0` when you want trial-end-only validation.

`trial_sbs` is the training length for one candidate. With `trial_sbs: 4`, every candidate trains for 4 sb, and the runner ranks candidates after the full `population` has finished.

`max_parameter_change_ratio` is a guardrail against moving hyperparameters too far after a checkpoint has already adapted to previous values. Generation 1 from scratch still explores the full `min` to `max` range. Later generations are clipped around the currently accepted value. If the current value is `0`, the runner keeps it at `0`; `0` means the component is disabled. Unless you intentionally want to disable a factorizer alpha or count-confidence term, prefer `min: 0.1`.

Supported metrics:

| Value | Meaning | Suggested `lower_is_better` |
| --- | --- | --- |
| `quantized_value_loss` | Validation loss after quantization | `true` |
| `quantized_value_accuracy` | Validation accuracy after quantization | `false` |
| `test_value_loss` | Validation loss with f32 weights | `true` |
| `test_value_accuracy` | Validation accuracy with f32 weights | `false` |
| `borda_count` | Rank candidates by all four metrics, then choose the smallest rank sum | `true` |

For engine-strength-oriented tuning, `quantized_value_loss` is usually the first metric to try.
If qloss and qacc disagree too often, `borda_count` is a safer compromise:

1. rank candidates by higher `test_value_accuracy`;
2. rank candidates by lower `test_value_loss`;
3. rank candidates by higher `quantized_value_accuracy`;
4. rank candidates by lower `quantized_value_loss`;
5. add the four ranks and keep the candidate with the smallest sum.

Tied values receive the average rank of the tied range. For example, if two candidates tie for 2nd and 3rd place, both receive rank 2.5 for that metric.

When `borda_count` is used with worker mode, the runner stores candidate state caches on disk under `temp_folder`. After all candidates are ranked, the survivor is restored from its disk cache into the worker. This avoids holding `population` copies of the large optimizer state in host RAM and does not require retraining the survivor. The tradeoff is temporary `state.bin` write/read I/O per candidate.

If a candidate is worse than an already evaluated candidate in all four metrics, it cannot become the best Borda candidate. In that case, the worker skips cache writing immediately after the trial. If a new candidate is better than a previously cached candidate in all four metrics, the runner drops the older cache immediately.

## `run` fields

| Field | Meaning |
| --- | --- |
| `exe` | Path to `bulletou.exe` |
| `bulletou_settings_file` | JSON file containing normal training options |
| `base_checkpoint` | Initial checkpoint directory. It must contain `state.bin` and `dataloader_pos.txt` |
| `output_folder` | Parent directory for the runner root |
| `temp_folder` | Temporary candidate checkpoint directory. A fast SSD is recommended |
| `tag_prefix` | Name used in the runner root |

The runner root is `output_folder/tuning-<tag_prefix>`.

`run.base_checkpoint` is only the initial starting point. After each generation, the accepted checkpoint is recorded in `runner-state.json` as `current_checkpoint`. With `--resume`, the runner resumes from `current_checkpoint`, not from `run.base_checkpoint`. The runner does not rewrite `run.base_checkpoint` in `tuning-settings.json`.

## Common `parameters` fields

When `shared` is fixed, the main tuning set has 13 parameters: three axis alpha values, three pair alpha values, three axis count-confidence values, three pair count-confidence values, and one residual count-confidence value. If you want the runner to own learning-rate values too, you can optionally add `lr` / `lr_min`.

Each parameter is written like this:

```json
"king_axis": { "current": 1.0, "tune": true, "min": 0.1, "max": 10.0 }
```

| Field | Meaning |
| --- | --- |
| `current` | Initial value. With `enabled: false`, the runner uses this value directly. When resuming a search, accepted values are loaded from `runner-state.json` |
| `tune` | If `true`, population search may change it. If `false`, it is fixed |
| `min` | Lower bound |
| `max` | Upper bound |
| `log` | If `true`, sample in log space. Use this for values such as learning rates |

Candidate values are sampled within `min` to `max`. Parameters with `log: true` are sampled in log space. In generation 2 and later, if `max_parameter_change_ratio` is set, candidates are also clipped near the currently accepted value.

The runner does not rewrite `tuning-settings.json` itself. Accepted values are stored in `runner-state.json`, and human-readable recommendations are written to `recommended-parameters.json`. You do not need to paste long values such as `king_axis=...` by hand when resuming.

`lr` and `lr_min` can also be written in `parameters` when you want the runner to own the current learning-rate values:

```json
"lr": { "current": 0.000030, "tune": true, "min": 0.000001, "max": 0.001, "log": true },
"lr_min": { "current": 0.000010, "tune": true, "min": 0.000001, "max": 0.001, "log": true }
```

If you put them in `parameters`, the runner appends `--lr` and `--lr-min` to every `bulletou.exe` run, so those values override any learning rates in `bulletou-settings.json`. If they are omitted from `parameters`, `bulletou-settings.json` owns the learning rates.

When tuning both learning-rate values, the runner samples `lr_min` with the sampled `lr` as its upper bound, so generated trials satisfy `lr_min <= lr`.

## Alpha parameters

Alpha values are multipliers for factorizer terms.

| Key | Meaning |
| --- | --- |
| `shared` | Strength of the term shared by all buckets |
| `king_axis` | Strength of the king-bucket axis term |
| `hand_axis` | Strength of the hand-bucket axis term |
| `progress_axis` | Strength of the progress-bucket axis term |
| `king_hand_pair` | Strength of the king-hand pair term |
| `king_progress_pair` | Strength of the king-progress pair term |
| `hand_progress_pair` | Strength of the hand-progress pair term |

Changing `shared` moves the global base term, so keeping `shared = 1.0` fixed is often easier to interpret.

In `bulletou.exe`, `--sfnn-l1-factorizer-alpha pair=...` is a shortcut that sets all three pair alpha values to the same value. In population search settings, tune `king_hand_pair`, `king_progress_pair`, and `hand_progress_pair` separately.

## Count-confidence parameters

Count confidence uses a `count.bin` file created by `bucket-count`. It weakens terms that do not have enough observed positions.

| Key | BulletOu option | Meaning |
| --- | --- | --- |
| `residual_count` | `--sfnn-residual-count-gate-confidence` | Count gate confidence for bucket-specific residuals |
| `king_axis_count` | `--sfnn-king-axis-count-confidence` | King-axis override |
| `hand_axis_count` | `--sfnn-hand-axis-count-confidence` | Hand-axis override |
| `progress_axis_count` | `--sfnn-progress-axis-count-confidence` | Progress-axis override |
| `king_hand_pair_count` | `--sfnn-king-hand-pair-count-confidence` | King-hand pair override |
| `king_progress_pair_count` | `--sfnn-king-progress-pair-count-confidence` | King-progress pair override |
| `hand_progress_pair_count` | `--sfnn-hand-progress-pair-count-confidence` | Hand-progress pair override |

`0.0` disables that confidence. Larger values require more observations before the corresponding term is trusted strongly.

Plain `bulletou.exe` still has shared options for all axis terms or all pair terms. population search `parameters` intentionally use only the explicit fields listed above, so it is always clear which component is being tuned.

## Use current values without population search

If you want to use the tuned `parameters.current` values without running population search, set `tuning.enabled` to `false`.

```json
"tuning": {
  "enabled": false
}
```

Then launch the runner once:

```powershell
python .\scripts\tuning_parameters.py --settings-file .\tuning-settings.json
```

With this path, you do not manually copy the 13 `parameters.current` values into `bulletou-settings.json`. The runner reads `parameters.current`, converts them to `--sfnn-l1-factorizer-alpha` and count-confidence options, and passes them to `bulletou.exe`.

In this mode, the runner fills `superbatches` from `trial_sbs` and `max_epochs` from `generations`. It uses `validation_rate` and `quantized_validation_rate` from the `tuning` section of `tuning-settings.json`. If `lr` / `lr_min` are written in `parameters`, the runner passes those current values; otherwise it uses the learning rates from `bulletou-settings.json`. `save_rate` controls how often public checkpoints are copied under `accepted-checkpoints/`.

With `enabled: false`, the runner does not create population search candidates, worker caches, or snapshots. It launches `bulletou.exe` once and only converts `parameters.current` into CLI arguments. stdout is written to `output_folder/tuning-<tag_prefix>/logs/bulletou-settings-run.stdout.log`.

The ordinary training output is written under `output_folder/tuning-<tag_prefix>/bulletou-run/`. The runner imports that `summary-learn.csv` into `output_folder/tuning-<tag_prefix>/summary-learn.csv` and `accepted-summary-learn.csv`. Saved checkpoints are copied to `accepted-checkpoints/sbXXXXXXXX/`, and the latest checkpoint is copied to `current/`.

After that, you can set `enabled` back to `true` and run with `--resume`. population search resumes from the updated `current/`. The runner also writes the ordinary-training progress into `runner-state.json`, so `accepted_sbs`, `generation`, and public checkpoint numbering do not roll back.

## `bulletou.exe --settings-file`

`bulletou.exe` can also read a settings JSON directly.

```powershell
.\target\release\examples\bulletou.exe --settings-file .\bulletou-settings.json
```

Explicit CLI arguments override values from the settings file.

```powershell
.\target\release\examples\bulletou.exe `
  --settings-file .\bulletou-settings.json `
  --lr 0.000050
```

## Output layout

The runner root is `output_folder/tuning-<tag_prefix>`.

| Path | Purpose |
| --- | --- |
| `current/` | Latest accepted checkpoint. `--resume` continues from here |
| `accepted-checkpoints/sbXXXXXXXX/` | Public checkpoints saved every `save_rate` accepted generations |
| `summary-learn.csv` | Results for all candidates |
| `accepted-summary-learn.csv` | Results for accepted survivors only |
| `parameters-history.jsonl` | Accepted parameter history |
| `runner-state.json` | Resume state |
| `logs/` | Per-candidate stdout logs |
| `temp/` | Temporary candidate checkpoints, unless `temp_folder` is set |

population search writes metric columns in `summary-learn.csv` and `accepted-summary-learn.csv` in the same order as normal BulletOu summaries: `test_value_accuracy`, `test_value_loss`, `quantized_value_accuracy`, `quantized_value_loss`.

At startup, the runner renames `summary-learn.log` / `accepted-summary-learn.log` to their `.csv` counterparts without changing the contents. If both extensions exist for either summary, it reports an error without overwriting either history.

The runner copies the current `tuning-settings.json` and `bulletou-settings.json` into `current/` and `accepted-checkpoints/sbXXXXXXXX/`. This makes it possible to inspect the exact settings used for a checkpoint later.

If you want to stop the runner manually, the safe point is immediately after `[SAFE TO STOP]` appears. `[GEN RANK]` only means candidate evaluation and ranking for the generation finished; it does not mean a public checkpoint has been fully saved.

During population search, the runner uses one long-lived `bulletou worker` process by default. This avoids rebuilding the CUDA context, validation cache, qvalid cache, and worker warmup for every candidate.

If `use_worker` is `false`, candidates are run as short `bulletou.exe` child jobs. In that mode, `[epoch] start epoch 1/1` belongs to the child job, not to the whole population search run. The runner prefixes streamed child output with labels such as `[G0002 S0032 C001]`, meaning generation 2, 32sb trial, candidate 1.

When normal training uses `bulletou.exe --settings-file`, each BulletOu checkpoint gets a copy of `bulletou-settings.json`.
