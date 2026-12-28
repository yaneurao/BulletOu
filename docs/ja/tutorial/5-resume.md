# 5. 中断・再開

## SFNNv20の教師をepoch間で切り替える

`teacher` を次のように指定すると、epoch 9の開始時に新しい教師へ切り替わります。

```json
"teacher": {
  "epoch1": "D:/old-teacher",
  "epoch9": "E:/new-teacher"
}
```

切り替え時は新しい教師を先頭から読みます。教師が変わらないepoch間、および同じ教師でcheckpointから再開するときは、保存された読み込み位置を引き継ぎます。以前使用した教師に戻す場合も先頭から読みます。checkpointを保存したepochの教師の設定は変更せずに残してください。checkpointの教師の内容やファイル構成を変えた場合は再開できません。

このスケジュールはSFNNv20の学習で使用できます。`test_teacher` は切り替わりません。途中の教師変更を設定に追加しても、同じ出力フォルダと `--resume` で学習を継続できます。

## 複数ドライブの教師を並列に読む（SFNNv20）

`"teacher": ["D:/part1", "C:/part2"]` のように指定します。epochごとに配列と単一パスを切り替えることもできます。

```json
{
  "teacher": {
    "epoch1": ["D:/sojo/part1", "C:/sojo/part2"],
    "epoch13": ["E:/ponkotsu/part1", "C:/ponkotsu/part2"]
  }
}
```

各要素はフォルダまたはファイルです。複数指定時は40バイト固定長の `.bin` / `.psv` に対応し、各要素を専用スレッドで先読みします。ファイル名順に最大20 MiBずつ、各要素の消費済み局面数の割合が最も小さいところから取り出します。同率なら配列順です。全体を1周してから次の周回に進みます。除外前の局面数が基準で、混合確率の設定は不要です。異なるパスに同じ内容を複製すると重複して学習します。

SFNNv20では、チェックポイントに教師ファイルの一覧と読み取り位置を保存します。この情報の上限は16 MiBです。保存予定のepochごとに、学習開始前に収まるか確認します。64 KiBを超える場合は、再開時にもこの拡張に対応した実行ファイルを使用してください。

文字列と1要素の配列は従来の読み込み経路です。カンマ区切りの文字列も従来通り順次読み込みます。配列の各要素は1つのパスとして扱うので、ファイル名にカンマを含む場合も配列で指定してください。再開時は保存された全体の消費位置から各要素の位置を復元します。保存したepochの配列順、グループ分け、ファイル構成は維持してください。既存checkpointの教師を移動して配列に変更すると同じ位置からの再開はできません。

<a href="../../en/tutorial/5-resume.md"><img alt="Read in English" src="https://img.shields.io/badge/Lang-English-DC2626?style=flat-square"></a>

学習を途中で止めても、同じ設定で再実行すれば最新 checkpoint から続きます。

## 5.1 基本

同じ `tag` または同じ `output` で、同じ `bulletou-settings.json` を使ってもう一度実行します。`output_folder` で保存先ドライブを変えている場合は、その値も同じままにします。

```powershell
.\target\release\examples\bulletou.exe --settings-file .\bulletou-settings.json
```

`checkpoints/.../000N/state.bin` が見つかると、BulletOu が自動で読み込みます。

checkpointをDドライブに置きたい場合は、`output_folder` で親フォルダだけを指定できます。`tag` はそのまま使えます。

```json
{
  "arch": "SFNN_halfka2_1024_7_64_k3k3",
  "teacher": "D:/sojoteam_datasets",
  "output_folder": "D:/checkpoints",
  "tag": "sfnn-test"
}
```

この場合、保存先は次のようになります。

```text
D:\checkpoints\SFNN_HALFKA2-SFNN_halfka2_1024_7_64_k3k3-sfnn-test
```

```text
checkpoints/.../
  0001/
  0002/
  0003/   ← ここまで保存済み
  0004/   ← 再開後はここから保存
```

## 5.2 checkpointを掃除するとき

checkpointは大きくなりやすいので、古い保存点を削除してもかまいません。resumeに必要なのは、親フォルダ直下の `resume-config.txt` と、残したい最新checkpointフォルダの中の再開用ファイルです。

```text
checkpoints/.../
  resume-config.txt
  0074/
    state.bin
    learn.log
    dataloader_pos.txt
    epoch_superbatches.txt
```

| ファイル / フォルダ | resumeに必要か | 説明 |
| --- | --- | --- |
| `0074/state.bin` | 必要 | 重みとoptimizer state。これがないとそのcheckpointから再開できません |
| `0074/dataloader_pos.txt` | 必要 | 教師データをどこまで読んだかの位置 |
| `0074/learn.log` | 必要 | そのcheckpointが正常に保存完了したことを判定するためのメタ情報 |
| `resume-config.txt` | 必要 | 同じ学習条件かどうかを確認するための設定記録 |
| `0074/epoch_superbatches.txt` | 保持推奨 | 保存時のepoch長。sb数変更後の完了判定に使用。旧checkpointでは同フォルダの`bulletou-settings.json`を保持してください |
| `0074/nn.bin` | 不要 | やねうら王で使うための量子化済み評価関数。resumeには使いません |
| `summary-learn.csv` | 不要 | これまでの検証結果を見るための通算ログ。resume自体には使いません |
| 古い `0001/`〜`0073/` | 不要 | `0074` から再開するなら削除できます |

たとえば `0074` から再開できればよく、古い `nn.bin` も不要なら、`0001`〜`0073` のフォルダは丸ごと削除できます。

```powershell
$exp = "C:\shogi\YaneuraOuWorks\BulletOu\checkpoints\実験フォルダ名"

Get-ChildItem $exp -Directory |
  Where-Object { $_.Name -match '^\d{4}$' -and [int]$_.Name -lt 74 } |
  Remove-Item -Recurse -Force -WhatIf
```

まず `-WhatIf` 付きで削除対象を確認してください。問題なければ、最後の `-WhatIf` を外します。

```powershell
Get-ChildItem $exp -Directory |
  Where-Object { $_.Name -match '^\d{4}$' -and [int]$_.Name -lt 74 } |
  Remove-Item -Recurse -Force
```

学習中に掃除するときは、いま書き込み中のcheckpointフォルダは削除しないでください。不安なら最新2個を残すと安全です。

## 5.3 設定を変えるとき

`lr`、`batch_size`、`superbatches` などを変えると、自動再開は止まります。

意図して同じ checkpoint から続けたい場合だけ、`--resume` を付けてください。

```powershell
.\target\release\examples\bulletou.exe `
  --settings-file .\bulletou-settings.json `
  --resume
```

新しい実験として始めたい場合は、`tag` を変えるのが安全です。

---

次へ: [6. 結果を確認する](6-result.md)

詳しい使い方: [応用編](../advanced/)

前へ: [4. 検証を有効にする](4-validation.md)
