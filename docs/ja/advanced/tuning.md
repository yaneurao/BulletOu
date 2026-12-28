# 学習設定を調整する

<a href="../../en/advanced/tuning.md"><img alt="Read in English" src="https://img.shields.io/badge/Lang-English-DC2626?style=flat-square"></a>

[チュートリアル 3: 学習を走らせる](../tutorial/3-train.md) のコマンドが動いたあとに読むページです。

WRM教師勝率を0/1から内側へ圧縮する `--wrm-target-epsilon`（既定値0、JSON: `wrm_target_epsilon`）の計算式は `t' = ε + (1 - 2ε)t` です。[grid searchの説明](grid-search.md#wrm教師勝率の圧縮を比較する)に範囲・offsetとの違い・複数値の実行例を記載しています。

最初の学習では、まずデフォルト値のままで十分です。速度、保存頻度、検証頻度、学習率、loss、SFNN factorizer などを調整したくなったら、このページを見てください。

チュートリアルでは `bulletou-settings.json` を使います。このページに出てくる CLI flag は、先頭の `--` を外し、ハイフンをアンダースコアにすると、そのまま JSON に書けます。

```json
{
  "positions_per_superbatch": 40000000,
  "validation_rate": 1,
  "lr_min": 0.00001
}
```

本文中では比較しやすいように短い CLI 断片を書くことがあります。実験として残すなら、同じ値を `bulletou-settings.json` に書いて、次のように実行してください。

```powershell
.\target\release\examples\bulletou.exe --settings-file .\bulletou-settings.json
```

## 1. ログに出てくる単位

| 名前 | 意味 |
| --- | --- |
| batch | GPUで1回処理する局面数。デフォルトは `--batch-size 65536` |
| superbatch / sb | 進捗表示、検証、保存の単位。大きさは `--positions-per-superbatch` で決まる |
| epoch | `--superbatches` 個の sb をまとめた単位 |
| checkpoint | 再開用の `state.bin` と、エンジン用の `nn.bin` |
| validation / 検証 | `--test-teacher` の局面で accuracy と loss を測ること |

例:

```text
--batch-size 65536
--positions-per-superbatch 40000000
--superbatches 36
```

この場合、1 sb は `65536 x 610 = 39,976,960` 局面です。1 epoch は36 sbなので、約14.4億局面です。

## 2. よく調整するオプション

| 目的 | オプション | 例 |
| --- | --- | --- |
| 1 epoch を何 sb にするか決める | `--superbatches` | `--superbatches 36` |
| 1 sb の局面数を決める | `--positions-per-superbatch` | `--positions-per-superbatch 40000000` |
| 何 epoch 学習するか決める | `--max-epochs` | `--max-epochs 3` |
| checkpoint 保存を減らす | `--save-rate` | `--save-rate 9999` なら epoch 末保存だけにしやすい |
| checkpointを別ドライブに置く | `--output-folder` | `--output-folder D:\checkpoints` |
| accuracy/loss を毎 sb 測る | `--validation-rate` | `--validation-rate 1` |
| StepLR の減衰率を指定する | `--lr-step-gamma` | `--lr-step-gamma 0.992` |
| loss の指数を変える | `--loss-pow-exp` | `--loss-pow-exp 2.5` |
| SFNN の factorizer を変える | `--sfnn-factorizer` | `--sfnn-factorizer none` |
| SFNN の factorizer の効き具合を変える | `--sfnn-l1-factorizer-alpha` | `--sfnn-l1-factorizer-alpha king=0.90` |
| SFNN の量子化飽和を抑える | `--sfnn-saturation-penalty` | `--sfnn-saturation-penalty 1e-7` |

主なオプション一覧:

| フラグ | 何を変えるか | デフォルト |
| --- | --- | --- |
| `--backend` | 学習 backend。通常は `cuda-cpp` | `cuda-cpp` |
| `--output-folder` | checkpointの親フォルダ。自動ディレクトリ名と `--tag` はそのまま使う | `checkpoints` |
| `--output` | checkpoint保存先を完全指定する。`--tag` は使わない | 省略 |
| `--batch-size` | 1回のmini-batchで処理する局面数 | 65536 |
| `--batches-per-update` | N mini-batchぶんの勾配を足してから1回だけoptimizer更新する | 1 |
| `--positions-per-superbatch` | 1 sb の目標局面数。実際には `batch-size` の倍数に丸められる | 100000000 |
| `--teacher-shuffle-buffer-sbs` | 何 sb 分の教師局面をRAM上でshuffleするか | 1 |
| `--teacher-shuffle-buffer-batches` | shuffle bufferをbatch数で指定する。通常は `--teacher-shuffle-buffer-sbs` を使う | 省略 |
| `--teacher-shuffle-seed` | 学習中shuffleのseed | 0 |
| `--threads` | 局面変換に使うCPU worker数 | auto |
| `--loader-threads` | 教師ファイル読み込み/decode側のCPU worker数 | auto |
| `--cuda-cpp-diagnostics-rate` | 診断ログを何 sb ごとに書くか | 1 |
| `--superbatches` | 1 epoch の sb 数 | 省略 |
| `--max-epochs` | 最大 epoch 数 | 省略 |
| `--save-rate` | 何 sb ごとにcheckpoint保存するか | 20 |
| `--validation-rate` | 何 sb ごとに検証するか。保存頻度とは独立 | `--save-rate` と同じ |
| `--test-positions` | 検証に使う局面数。省略すると検証ファイルの全局面を使う | 全件 |
| `--test-batch-size` | 検証時のGPU batch size。VRAM不足のときだけ下げる | 65536 |
| `--save-epoch-end` / `--save-epoch-end false` | epoch末に保存するか | on |
| `--lr` | 学習率の開始値 | 0.000875 |
| `--lr-min` | 学習率の下限 | 0.00001 |
| `--lr-schedule` | 学習率schedule。まずは `step` でよい | `step` |
| `--lr-step-gamma` | `step` で学習率に掛ける係数 | auto / 0.992 |
| `--lr-step-positions` | 何局面ごとに学習率を下げるか。省略時は1 sbごと | 省略 |
| `--lambda` | 教師評価値と勝敗項を混ぜる比率 | 1.0 |
| `--loss-pow-exp` | `|prediction - target|^p` の `p` | 2.0 |
| `--wrm-nnue2score` | WRM lossで `network_output` をscoreへ戻す係数 | 600 |
| `--wrm-in-offset` / `--wrm-in-scaling` | WRM lossのprediction側カーブ | 270 / 340 |
| `--wrm-target-offset` / `--wrm-target-scaling` | WRM lossのteacher側カーブ | 270 / 380 |
| `--loss-sigmoid-mse` | WRMではなく単純なsigmoid lossを使う | off |
| `--scale` | `--loss-sigmoid-mse` の target scale | 600 |
| `--fv-scale` | `nn.bin` の量子化検証・補正で想定する `FV_SCALE` | 24 |
| `--quantized-validation-rate` | 学習中に量子化後のaccuracy/lossを何sbごとに見るか。デフォルトはGPU近似 | 保存時のみ |
| `--quantized-validation-exact` | 量子化後検証をCPU整数forwardで正確に測る。遅いので必要なときだけ使う | off |
| `--sfnn-factorizer` | SFNNのbucket間で共通成分を共有する方法 | `shared` |
| `--sfnn-l1-factorizer-alpha` | factorizer成分をどれだけ効かせるか | 1.0 |
| `--sfnn-saturation-penalty` | fold後のL1/L2/L3重みがi8の端に張り付くのを抑える追加ペナルティ | 0.0 |
| `--sfnn-saturation-threshold` | 飽和ペナルティをかけ始めるi8量子化値 | 127.0 |
| `--optimizer` | optimizer | `ranger` |
| `--ft-weight-decay` | FT weight decay | 0.02 |
| `--virtual-ft-weight-decay` | FT factorizer weight decay | 0.02 |
| `--dense-weight-decay` | 後段のweight decay | 0.0 |
| `--factorized-weight-decay` | 後段factorizerのweight decay | 0.00004 |
| `--optimizer-weight-clip` | 重み制限の上書き。`0` は全層で無効、正数 `N` は全更新対象を `[-N, +N]` に制限 | SFNNはtataraと同じ層別制限。それ以外は無効 |
| `--optimizer-epsilon` / `--optimizer-beta1` / `--optimizer-beta2` | optimizerの詳細パラメータ | 省略 |

### 学習中の重み制限

SFNNでは、指定を省略するとtataraのLayerStack学習と同じ範囲制限を行います。optimizerで更新した直後に、範囲外の値を端点に戻します。範囲内の値は丸めません。

| 対象 | 範囲 |
|---|---|
| L1のbucket個別重み・bias、L1 shared・axis/pairの係数適用後の個別の寄与 | `[-127/64, +127/64]` = `[-1.984375, +1.984375]` |
| L2の重み・bias、L3の重み | 同上 |
| FTの重み・bias（FT factorizerを含む）、L3の出力bias | 制限なし |

L1のshared・axis/pairには、それぞれの係数とconfidenceを掛けた**個別の寄与**に同じ制限を適用します。例えば係数0.5の成分なら、内部の重みの範囲は±3.96875です。係数0の成分は制限しません。これにより、係数変更時に同じ寄与を維持するための再スケールが、次の更新で不意にクリップされるのを防ぎます。**factorizerを足し合わせた後の値を制限するわけではありません。** そのため、個々の成分が範囲内でも、合算後の重みが量子化範囲を超える可能性は残ります。

無効にするには `--optimizer-weight-clip 0` を指定します。`bulletou-settings.json` なら次の項目です。

```json
"optimizer_weight_clip": 0
```

この項目を削除すると、SFNNのデフォルトの層別制限に戻ります。正数 `N` を明示した場合は、層別制限ではなく、FTと出力biasも含めた全更新対象を `[-N, +N]` に制限します。L1 factorizerは上記のとおり係数を掛けた個別の寄与を制限します。Lookahead更新後にも制限します。値は有限の非負数を指定してください。SFNN以外は、省略時に制限なしです。

デフォルトの層別制限ではtataraと同じく、RAdam後に制限し、RangerのLookaheadでは保存されたslow weightsと補間するだけです。momentum・velocity・slow weightsを強制的にリセットしません。制限なしで学習したstateから再開すると、範囲外のslow weightsの影響が一時的に残る場合があります。固定した層やdirty-bucket更新で更新しないbucketは変更しません。

これは**勾配そのものの制限ではなく、更新後の重みを切り詰める処理**です。lossの式、活性化関数のCReLU、`nn.bin`への量子化時の丸め・整数範囲への飽和処理、`--sfnn-saturation-penalty` は変わりません。範囲制限だけでaccとqaccが一致するわけではありません。

通常学習・worker経由の学習ともに適用され、起動ログに `optimizer weight clip = tatara: ...`、`off`、または指定範囲が出ます。再開時は今回の設定を使います。同じ保存先から再開する場合は `--resume` を付けます。新しい実行ファイルを起動するまでは、実行中の学習の動作は変わりません。

## 3. 学習率schedule

`--lr-schedule step` では、一定間隔で次のように学習率を下げます。

```text
lr = lr * gamma
```

`--lr-step-positions` を省略すると、1 sb ごとに学習率が下がります。`--superbatches` を指定し、`--lr-step-gamma` を省略すると、各 epoch の sb 数、開始学習率、`--lr-min` に合わせて減衰率を自動計算します。通常は最後の sb の開始時に `--lr-min` に到達します。次の epoch ではその epoch の開始学習率に戻ります。

減衰間隔を局面数で指定した場合、最後の重み更新に使える減衰回数を数えます。複数バッチの勾配をまとめる場合、更新に使う学習率はグループの先頭バッチで決まります。最後の更新までに一度も減衰できないときは開始学習率を維持します。

`bulletou-settings.json` で明示的に `gamma=0.992` を指定する例:

```json
{
  "teacher": "teachers",
  "test_teacher": "test.hcpe",
  "arch": "SFNN_halfka2_1024_7_64_k3k3",
  "lr": 0.000875,
  "lr_min": 0.00001,
  "lr_schedule": "step",
  "lr_step_gamma": 0.992,
  "tag": "step-gamma-0992"
}
```

## 4. 勾配accumulation

VRAMの都合で `--batch-size` を小さくする必要があるが、optimizerには大きなbatch相当の勾配を渡したい場合は `--batches-per-update N` を使います。

例:

```bash
--batch-size 16384
--batches-per-update 4
```

この指定では、16,384局面のmini-batchを4回流し、その4回分の勾配を足してから、Rangerの更新を1回だけ行います。optimizerから見ると、仮想batch sizeは次のようになります。

```text
16384 x 4 = 65536 局面
```

これはCUDAのforward/backward自体を65,536局面で1回だけ実行するのと完全に同じ速度にはなりません。ただし、optimizer updateの回数を減らし、勾配のノイズを小さくできます。

`--positions-per-superbatch` は `--batch-size` の倍数に丸められます。たとえば、

```text
--positions-per-superbatch 40000000
--batch-size 65536
```

`--batches-per-update 1` なら、実際には `610 * 65,536 = 39,976,960` 局面を1 sbとして扱います。

`--batches-per-update` が2以上の場合は、さらにmini-batch数を `--batches-per-update` の倍数へ丸めます。たとえば `--batches-per-update 4` なら、610 batchではなく608 batchを1 sbとして扱います。

```text
608 * 65,536 = 39,845,888 局面
608 / 4 = 152 optimizer updates
```

つまり、ユーザーは `--positions-per-superbatch 40000000` のような丸い値を指定すればよく、`39,845,888` のような端数を手で計算して指定する必要はありません。

## 5. loss

デフォルトは WRM loss です。明示しなくても使われます。

```text
score_net  = network_output * wrm_nnue2score
prediction = wrm(score_net;     wrm_in_offset,     wrm_in_scaling)
target     = wrm(teacher_score; wrm_target_offset, wrm_target_scaling)
loss       = |prediction - target|^loss_pow_exp
```

デフォルト値:

```bash
--wrm-nnue2score 600
--wrm-in-offset 270
--wrm-in-scaling 340
--wrm-target-offset 270
--wrm-target-scaling 380
--loss-pow-exp 2.0
```

offsetなしWRMと比較したい場合:

```bash
--wrm-in-offset 0
--wrm-target-offset 0
```

単純なsigmoid lossを使う場合:

```bash
--loss-sigmoid-mse
--scale 600
--fv-scale 24
```

lossの式と `FV_SCALE` の関係は [loss の scale と `FV_SCALE`](scale-and-fv-scale.md) を参照してください。

## 6. SFNN factorizer

SFNNでは、`k3k3` や `hand1024` のようにbucketを増やせます。bucketが多いほど表現力は上がりますが、bucketあたりの教師局面は減ります。

factorizerは、bucket間で共通成分を共有する仕組みです。教師密度が足りないときの過学習を抑えたり、学習を安定させたりする目的で使います。

hand axis や `king-hand` / `hand-progress` のような2軸factorizerの詳しい式は [SFNN factorizer](sfnn-factorizer.md) を参照してください。このページでは、学習コマンドでよく使う指定だけをまとめます。

学習中の有効な重みは、概念的には次の形になります。

```text
W_effective = W_base + W_shared + W_axis + W_pair
```

`W_base` は各bucketが個別に持つ重みです。`W_shared` は全bucketで共有する成分、`W_axis` は king bucket、hand bucket、progress bucket のような単独軸で共有する成分です。`W_pair` は `king-hand`、`king-progress`、`hand-progress` のような2軸の組み合わせで共有する成分です。

| 指定 | 意味 |
| --- | --- |
| `--sfnn-factorizer shared` | bucket全体で共通成分を持つ。デフォルト |
| `--sfnn-factorizer none` | factorizerを使わない |
| `--sfnn-factorizer axis` | archに存在する軸をまとめて有効化する |
| `--sfnn-factorizer pair` | `axis` に加えて、使える2軸factorizerをまとめて有効化する |
| `--sfnn-factorizer king=axis,hand=axis,progress=axis` | 軸ごとに明示する |
| `--sfnn-factorizer king-hand,king-progress,hand-progress` | 2軸factorizerを個別に指定する |
| `--sfnn-factorizer king=axis,hand=shared` | kingは軸方向、handは共通成分だけにする |

例:

```json
{
  "teacher": "teachers",
  "test_teacher": "test.hcpe",
  "arch": "SFNN_halfka2_1024_7_64_k29k29",
  "sfnn_factorizer": "king=axis",
  "tag": "k29-axis"
}
```

実行は次の形です。

```bash
./target/release/examples/bulletou --settings-file ./bulletou-settings.json
```

factorizerの効き具合を変えたい場合は `--sfnn-l1-factorizer-alpha` を使います。

```text
W_effective = W_base
            + alpha_shared * W_shared
            + alpha_king   * W_king_axis
            + alpha_hand   * W_hand_axis
            + alpha_progress * W_progress_axis
            + alpha_pair   * W_pair
```

たとえば、king bucket の axis factorizer だけを90%の強さで使う場合:

```bash
--sfnn-factorizer king=axis
--sfnn-l1-factorizer-alpha king=0.90
```

king と hand を別々に弱める場合:

```bash
--sfnn-factorizer king=axis,hand=axis
--sfnn-l1-factorizer-alpha king=0.90,hand=0.80
```

axis成分全体と2軸成分全体を強める場合:

```bash
--sfnn-factorizer pair
--sfnn-l1-factorizer-alpha axis=4.0,pair=4.0
```

progress axis だけを強める場合:

```bash
--sfnn-factorizer progress=axis
--sfnn-l1-factorizer-alpha progress=4.0
```

全factorizer成分を同じ強さにする場合:

```bash
--sfnn-factorizer axis
--sfnn-l1-factorizer-alpha 0.90
```

同じ意味を、明示的に `all=` で書くこともできます。実験メモとして残すなら、こちらのほうが意図が読み取りやすいです。

```bash
--sfnn-factorizer pair
--sfnn-l1-factorizer-alpha all=3.0
```

`all=` のあとに個別指定を書くと、その成分だけ上書きされます。

```bash
--sfnn-factorizer pair
--sfnn-l1-factorizer-alpha all=3.0,pair=4.0
```

この例では `shared` と `axis` は3.0、`pair` は4.0になります。

`hand1024` と `progress8` のように複数のbucket軸を組み合わせる場合は、2軸factorizerも試せます。

```bash
--arch SFNN_halfka2_1024_7_64_k3k3_hand1024_progress8
--sfnn-factorizer pair
```

この指定は、利用できる範囲で `shared`、`king-axis`、`hand-axis`、`progress-axis`、`king-hand`、`king-progress`、`hand-progress` を有効化します。archに存在しない軸は自動的に無視されます。

`alpha=1.0` が通常の状態です。`alpha=0.0` にすると、そのfactorizer成分はforwardに足されず、その成分への勾配も0になります。これは「保存済みのfactorizer tensorをbase weightへ畳み込む」操作ではありません。factorizerを完全に外した状態で追加学習したい場合は `--sfnn-factorizer none` を使います。

`alpha` は `1.0` より大きくすることもできます。指定可能範囲は `0.0` から `10.0` です。たとえば `king=2.0` は king-axis 成分を forward で2倍して足し、同時に king-axis tensor への勾配も2倍します。大きすぎる値は学習を不安定にする可能性があるため、実験用途として扱ってください。

`nn.bin` を書き出すときは、上の `W_effective` の形に畳み込まれます。そのため `--sfnn-l1-factorizer-alpha king=0.90` で保存した `nn.bin` には、king axis成分が90%で反映されます。

### 6.1 量子化飽和を抑える

SFNNのL1/L2/L3重みは、`nn.bin` に保存するときにi8へ量子化されます。factorizerを強くしたりbucket数を増やしたりすると、fold後の有効重みがi8の上限付近に張り付き、量子化後のlossやaccuracyが悪くなることがあります。

その場合は、実験用に飽和ペナルティを足せます。

```bash
--sfnn-saturation-penalty 1e-7
```

このペナルティはデフォルトでは無効です。指定したときだけ、更新直前の勾配に次の追加項を足します。

```text
q = W_effective * QB
penalty_loss_per_weight = lambda * max(0, |q| - threshold)^2
```

`QB` はL1/L2/L3重みの量子化倍率で、通常は64です。`threshold=127` なら、i8の端に到達する重みだけを抑えます。少し手前から抑えたい場合は、たとえば次のようにします。

```bash
--sfnn-saturation-penalty 1e-7
--sfnn-saturation-threshold 120
```

このペナルティは報告される `test_value_loss` の定義を変えません。lossの表示は通常どおり比較できます。

### 6.2 rare bucket を count で抑える

bucket 数が多い arch では、出現回数の少ない stack の個別成分だけが暴れることがあります。その場合は、教師データから stack ごとの出現回数を数えた `count.bin` を作り、count に応じて bucket 固有 residual を弱められます。

```powershell
.\target\release\examples\bulletou.exe bucket-count `
  --teacher D:\sojoteam_datasets `
  --arch SFNN_halfka2_1024_8_64_hand1024_k3k3_progress4 `
  --progress-bin C:\path\to\same-progress\progress.bin `
  --positions 500000000 `
  --output D:\BulletOu-snapshots\counts\count.bin
```

`progressN` を含む arch では `--progress-bin` または `--nn-bin` が必要です。`--nn-bin` は隣の `progress.bin` を参照します。progress bucket は外部の進行度パラメーターで決まるため、通常は checkpoint と一緒に保存された `progress.bin` を指定します。既存 checkpoint から `progress.bin` を取り出すには `export-progress-bin` を使います。

`--positions` を省略すると、teacher path 内の全ファイルを1回だけ読んで count します。

学習では次のように指定します。

```powershell
--sfnn-factorizer pair `
--sfnn-l1-factorizer-alpha all=1.0 `
--sfnn-bucket-counts D:\BulletOu-snapshots\counts\count.bin `
--sfnn-progress-bin C:\path\to\same-progress\progress.bin
```

通常学習では進行度分類器は常に固定です。再開時に `--sfnn-progress-bin` を省略すると `state.bin` 内の分類器を使います。新規学習には、専用の [`progress-train`](progress-training.md) で作った `progress.bin` を指定してください。省略すると未学習の初期値が固定されたままになります。count-aware な追加学習では、count を作ったときと同じ分類器を使うのが基本です。

`--sfnn-bucket-counts` を指定し、SFNN factorizer が有効な場合、residual count gate はデフォルトで有効です。これは `W_effective = gate * W_residual + factorizer成分` という形で、forward から bucket 固有 residual を弱めます。

`gate` は `count / (count + residual_params_per_bucket * confidence)` です。デフォルトの confidence は `1.0` なので、bucket 固有 residual のパラメーター数と同じぐらい出現するまでは、その bucket 固有成分を強く信用しません。

この gate は training、qvalid、`nn.bin` 書き出しで同じように使われます。無効化する場合は `--sfnn-residual-count-gate-confidence 0` を指定します。

追加の正則化として residual count decay を試したい場合だけ、`--sfnn-residual-count-confidence` や `--sfnn-residual-count-decay` を指定します。

axis 行・pair 行そのものを count に応じて弱めたい場合は、`--sfnn-axis-count-confidence` と `--sfnn-pair-count-confidence` を使います。特定の種類だけ強さを変えたい場合は、`--sfnn-king-axis-count-confidence` や `--sfnn-hand-progress-pair-count-confidence` のような個別指定を使います。詳しい式と考え方は [SFNN factorizer](sfnn-factorizer.md) を参照してください。

### 6.3 qloss を見ながら population search で自動調整する

自動調整 runner は説明量が多いため、専用ページに分けています。

詳しくは [population search による自動調整](auto-tuning.md) を参照してください。

## 7. 保存と検証の頻度

保存と検証は別々に指定できます。

```bash
--save-rate 20 --validation-rate 1
```

これは「checkpointは20 sbごとに保存し、accuracy/lossは毎 sb 測る」という意味です。

epoch末保存はデフォルトで有効です。epoch末だけ保存したい場合は、epoch内で到達しない大きな `--save-rate` を指定します。

```bash
--save-rate 9999
```

## 8. 速度を見るログ

速度を見るときは stdout の `[train]` 行を見ます。

```text
[train]  epoch 1  sb 12/36  this-sb=39,976,960 pos (...)  wall=...s  train=...s  pos/s=...
```

| 表示 | 意味 |
| --- | --- |
| `wall` | その sb の実時間。検証や保存も含む |
| `train` | 学習処理そのものの時間。検証・保存は含まない |
| `pos/s` | `train` から計算した学習速度 |

GPUが空いているのに `pos/s` が低い場合は、教師局面の読み込み、decode、shuffle が詰まっている可能性があります。`cuda-cpp-diagnostics.log` の teacher queue wait を見てください。
# SGD＋momentum

tatara互換の更新は `"optimizer": "tatara-sgd"` で選択します。既定momentumは0.9です。平均勾配を `g`、保存する一次momentを `m` とすると、`m = beta * m + (1-beta) * g`、`w = clip(w * (1-lr*decay) - lr*m/(1-beta))` です。Lookaheadと重み更新の低位補償は使いません。FT optimizer状態をFP16にしたときはEMAを2^28倍して保存します。既存の `"sgd"` は従来の低位補償付き実装として残ります。

`"optimizer": "radam"` はbeta1=0.9のRAdamで、Lookaheadを使いません。このモードのcheckpointからtatara互換SGDで新規学習を開始するときは、`initial_state` に `state.bin` を指定し、`"transfer_radam_momentum": true` を指定します。重みと一次momentを引き継ぎ、二次moment・slow状態・optimizer stepを初期化し、新しい学習・教師入力スケジュールを開始します。momentumは0.9、factorizer構成・係数・count gateは同一でなければなりません。旧Rangerや既存SGDのcheckpointはRAdamとして移行できません。tatara-sgdと異なるoptimizerのcheckpointは、明示的なRAdam移行以外では拒否します。

RAdam・tatara-sgdともSFNN standalone/grid_search向けです。worker、plateau、BN、dirty bucket更新、norm loss、centeringは未対応です。RAdamからのmomentum移行は新規出力先で行います。

SFNNの通常学習では `"optimizer": "sgd"` と `"optimizer_momentum": 0.9` を指定できます。momentumの既定値は0.9、範囲は0以上1未満です。更新式は `m = momentum * m + g`、`w = w * (1 - lr * weight_decay) - lr * m` で、勾配の蓄積時は平均勾配を使います。既存の学習率スケジュールと重みのクリップ設定も適用されます。

RangerとSGDを切り替えてcheckpointから再開する場合、重みと学習位置は保持し、optimizer状態とoptimizerのstepを初期化します。同じSGDのcheckpointから再開する場合はmomentumを復元します。checkpointにはoptimizer種別を保存します。

SGDではFP32の重みに直接加えると消えてしまう小さな更新を端数として保持し、後の更新に加えます。端数はSGDで未使用だったoptimizerのvelocity領域にFP32で保存し、checkpointから復元します。従来のSGD checkpointではこの領域がゼロなので、既存の重みとmomentumをそのまま引き継げます。重みのクリップに到達した場合、範囲外へ押し続ける端数は破棄します。

SGDでfactorizerの係数や構成を変更するときは、座標変換の影響を受ける重みの端数だけをその境界で破棄します。端数をRAdamの二乗モーメントとして変換しないためです。通常、この端数は各重みの1 ULP未満ですが、その分の更新は一度だけ失われます。端数の破棄自体はmomentumを変更せず、無関係な層の端数も保持します。momentumは別途、座標変換に合わせて変換され、共有成分をbaseに畳み込むなど既存実装で保持できない場合にはリセットされます。係数を変えないcheckpoint再開では端数もそのまま復元します。

係数値を変える場合は、学習を停止して設定を変更し、同じ出力先のcheckpointから再開します。係数値自体のepoch別スケジュールには対応していません。checkpointに元の係数が記録されておらず、安全に復元できない場合はエラーで停止します。

`sfnn_l2_bias_lr_mult` はL2のbiasに適用する学習率を、基準学習率に対する倍率で指定します。既定値は1で、0ならbiasを固定します。epochごとの指定にも対応します。この設定は調整用であり、学習の改善を保証するものではありません。

SGDは現時点ではSFNNの通常学習・grid_searchのみ対応です。worker、plateau、BN、dirty bucket更新、norm loss、centeringとは併用できません。`all_optim` も使用できます。SGDのFT momentumはFP16で保存し、更新時はFP32で計算します。FP16の範囲を超えたmomentumはクリップされ、警告に件数が表示されます。
