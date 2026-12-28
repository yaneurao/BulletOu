# 5. Stop and resume

## Switching teachers between SFNNv20 epochs

Use an epoch schedule to switch the training teacher at the start of epoch 9:

```json
"teacher": {
  "epoch1": "D:/old-teacher",
  "epoch9": "E:/new-teacher"
}
```

Each switch starts reading the new teacher from the beginning, including when returning to an earlier teacher. Consecutive epochs with the same teacher and checkpoint resumes within that teacher retain the saved position. Keep the teacher setting for the checkpoint's epoch unchanged; changing the checkpoint teacher's files prevents resume.

This schedule is supported for SFNNv20 training; `test_teacher` is unchanged. Continue in the same output directory with `--resume` after adding a future teacher switch.

## Parallel reads across drives (SFNNv20)

Use `"teacher": ["D:/part1", "C:/part2"]` or mix arrays and single paths in an epoch schedule.

```json
{
  "teacher": {
    "epoch1": ["D:/sojo/part1", "C:/sojo/part2"],
    "epoch13": ["E:/ponkotsu/part1", "C:/ponkotsu/part2"]
  }
}
```

Each entry names a directory or file. Multiple entries require fixed-size 40-byte `.bin` / `.psv` records. Each entry has a separate prefetch thread. The reader takes up to 20 MiB in filename order from the entry with the smallest fraction consumed, breaking ties by array order. Each pass covers every input record once before repeating. Counts are taken before filters. No mixing probabilities are needed. Copies of the same data at distinct paths count separately.

SFNNv20 checkpoints store the teacher file list and read position together. The limit is 16 MiB. The trainer checks this before training for each epoch with a scheduled save. If this information exceeds 64 KiB, use a build supporting the larger limit when resuming.

Strings and one-element arrays use the original loader. Comma-separated strings remain sequential. Each array item represents one literal path. Use an array for file names containing commas. Resume reconstructs each position from the combined consumed count. Preserve the order, grouping and files used at the checkpoint epoch. Moving the current teacher files to a different drive and changing the setting to an array will prevent exact resume.

<a href="../../ja/tutorial/5-resume.md"><img alt="日本語で読む" src="https://img.shields.io/badge/Lang-日本語-DC2626?style=flat-square"></a>

If training stops, rerun the same command with the same settings. BulletOu continues from the latest checkpoint.

## 5.1 Basic rule

Use the same `tag` or the same `output`, and rerun with the same `bulletou-settings.json`. If you used `output_folder` to put checkpoints on another drive, keep that value in the settings file too.

```powershell
.\target\release\examples\bulletou.exe --settings-file .\bulletou-settings.json
```

When BulletOu finds `checkpoints/.../000N/state.bin`, it loads it automatically.

To put checkpoints on the D: drive, specify only the parent folder with `output_folder`. `tag` still works.

```json
{
  "arch": "SFNN_halfka2_1024_7_64_k3k3",
  "teacher": "D:/sojoteam_datasets",
  "output_folder": "D:/checkpoints",
  "tag": "sfnn-test"
}
```

This writes to:

```text
D:\checkpoints\SFNN_HALFKA2-SFNN_halfka2_1024_7_64_k3k3-sfnn-test
```

```text
checkpoints/.../
  0001/
  0002/
  0003/   ← latest saved checkpoint
  0004/   ← resumed run writes from here
```

## 5.2 Cleaning old checkpoints

Checkpoints can become large. You may delete old save points as long as the latest checkpoint you want to resume from still has these files:

```text
checkpoints/.../
  resume-config.txt
  0074/
    state.bin
    learn.log
    dataloader_pos.txt
    epoch_superbatches.txt
```

| File / folder | Needed for resume? | Meaning |
| --- | --- | --- |
| `0074/state.bin` | yes | Weights and optimizer state |
| `0074/dataloader_pos.txt` | yes | Where the teacher loader should continue |
| `0074/learn.log` | yes | Metadata used to treat the checkpoint as fully saved |
| `resume-config.txt` | yes | Training-control signature used by auto-resume |
| `0074/epoch_superbatches.txt` | Keep | Saved epoch length for correct completion checks after changing SB counts. For older checkpoints, keep their local `bulletou-settings.json` instead |
| `0074/nn.bin` | no | Quantized network for the engine. Resume does not use it |
| `summary-learn.csv` | no | Cumulative validation log. Useful to keep, but not required for resume |
| old `0001/` ... `0073/` | no | Safe to delete if you only need to resume from `0074` |

For example, if you only need to resume from `0074` and no longer need old `nn.bin` files, you can delete `0001` through `0073`.

```powershell
$exp = "C:\shogi\YaneuraOuWorks\BulletOu\checkpoints\experiment-folder-name"

Get-ChildItem $exp -Directory |
  Where-Object { $_.Name -match '^\d{4}$' -and [int]$_.Name -lt 74 } |
  Remove-Item -Recurse -Force -WhatIf
```

Run it with `-WhatIf` first to confirm what will be removed. If it looks right, remove `-WhatIf`.

```powershell
Get-ChildItem $exp -Directory |
  Where-Object { $_.Name -match '^\d{4}$' -and [int]$_.Name -lt 74 } |
  Remove-Item -Recurse -Force
```

If training is currently running, do not delete the checkpoint directory that BulletOu is writing. When unsure, keep the latest two checkpoints.

## 5.3 Changing settings

If you change settings such as `lr`, `batch_size`, or `superbatches`, automatic resume stops.

If you intentionally want to continue from the same checkpoint with changed settings, pass `--resume`.

```powershell
.\target\release\examples\bulletou.exe `
  --settings-file .\bulletou-settings.json `
  --resume
```

For a new experiment, use a new `tag`.

---

Next: [6. Inspect the result](6-result.md)

Detailed notes: [Advanced guide](../advanced/)

Previous: [4. Enable validation](4-validation.md)
