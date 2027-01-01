# SFNN factorizer

L1の係数は `--sfnn-l1-factorizer-alpha`（JSON: `sfnn_l1_factorizer_alpha`）で指定します。例: `"sfnn_l1_factorizer_alpha": "shared=0.5"`。旧名 `--sfnn-factorizer-alpha` / `sfnn_factorizer_alpha` はaliasです。`--grid sfnn_l1_factorizer_alpha shared=0.5 shared=1.0` も使えます。既存gridの再開・条件IDを維持するため、保存設定・CSV列・checkpoint互換性判定の内部名は `sfnn_factorizer_alpha` のままです。係数の計算・デフォルト値は変更していません。

<a href="../../en/advanced/sfnn-factorizer.md"><img alt="Read in English" src="https://img.shields.io/badge/Lang-English-DC2626?style=flat-square"></a>

L1の指定名は `--sfnn-l1-factorizer none/shared/axis/pair`（JSON: `sfnn_l1_factorizer`）です。通常学習のデフォルトは `shared`。旧名 `--sfnn-factorizer` / `sfnn_factorizer` もaliasとして使えます。grid searchでは `--grid sfnn_l1_factorizer none shared axis pair` と指定できます。gridの保存設定・列名は正式名に統一し、checkpointの内部互換性判定は維持します。FTの `sfnn_ft_factorizer` とは独立した指定です。

まず学習を1回動かしたいだけなら、このページを読む必要はありません。`hand1024`、`k29k29`、`progress8` のように bucket 数が多い architecture を比較したいときに読んでください。

## FTの共有と、後段の共有を分けて設定する

### 学習済みFT factorizerをOFFへ変換する

通常学習・grid searchでは `"ft_factorizer": {"epoch1": true, "epoch3": false}` でepoch 3から自動foldしてOFFにできます（非BN SFNN HalfKA2 / HalfKA_hm2のみ）。同じ設定でresumeでき、ONのcheckpointは復元時にfold、OFFのcheckpointはそのまま読み込みます。手動変換は不要です。詳細は[epoch別設定](epoch-settings.md#ft-factorizerを途中epochからoffにする)。

`SFNN_halfka2` / `SFNN_halfkahm2` 系は、FT（入力特徴を最初のニューロン列へ変換する層）でも重みを共有します。
玉位置を `k`、駒の種類・所属・位置などの特徴を `p` とすると、各FTニューロンに使う重みは次の形です。

```text
FTの実効重み[k, p] = 個別重み[k, p] + α_FT * 共通重み[p]
```

同じ駒特徴の共通重みには、異なる玉位置の局面から勾配が集まります。
個別重みは残るため、玉位置ごとの差も学習できます。共通重みは0で初期化し、`nn.bin` の書き出し時に個別重みへ足し込みます。

`SFNN_halfkahm2` のFT共有行は1,629個で、73,305個の通常行の末尾に追加します。既存の共有行なしcheckpointをそのまま再開する場合は `"sfnn_ft_factorizer": false` を指定してください。

FT factorizerはデフォルトで有効です。`--ft-factorizer false` を指定すると無効になり、共通重みの確保・加算・更新を行いません。
正式名は `sfnn_ft_factorizer`（CLI: `--sfnn-ft-factorizer`）です。`ft_factorizer` / `--ft-factorizer` は互換aliasです。L1の正式名は `sfnn_l1_factorizer`、旧名 `sfnn_factorizer` はaliasです。gridの保存設定・CSV列も正式名に統一します。既存manifestは読み込み時に正規化し、trial番号・フォルダ名・過去の条件値は維持します。
この切り替えは `NNUE_halfkp` 系にも使えます。FT factorizerを持たない入力では、共有項は追加されません。

`--sfnn-factorizer` が設定するのは**L1の共有だけ**です。FTとは独立しています。
L2・L3はbucketごとの個別重み・biasだけを持ち、shared・axis・pairのいずれも適用しません。
compact L1（grouped/common-shard）も、`sfnn_l1_factorizer`に`shared`・`axis`・`pair`を明示指定するとL1共有を使えます。省略時は従来どおり無効です。共有項は接続のある座標だけに加算し、接続のない座標には勾配を流しません。epoch切替・L1 QAT・revive・checkpoint再開・nn.bin出力にも対応します。

| dense L1のHalfKA2での指定 | FTの共有 | L1の共有 |
|---|---|---|
| 指定なし | 有効 | `shared` |
| `--sfnn-factorizer none` | 有効 | なし |
| `--ft-factorizer false` | 無効 | `shared` |
| `--ft-factorizer false --sfnn-factorizer none` | 無効 | なし |

共有をすべて外して新規学習を比較するなら、`bulletou-settings.json` に次の2項目を指定します。

```json
"ft_factorizer": false,
"sfnn_factorizer": "none"
```

FTを有効にするには `ft_factorizer` を省略するか `true` にします。起動時の `FT factorizer = on/off` でも確認できます。
`sfnn_l1_factorizer_alpha` はFTの共通重みには掛かりません。

`--resume` または `--initial-state` で `state.bin` を読み込むときは、保存元と同じFT設定が必要です。
ON/OFFを変えると重みとoptimizer stateの配列サイズが異なるため、明示的なエラーになります。自動変換は行いません。
workerでもセッション内のON/OFF変更はできません。

L2・L3のfactorizerを含む `state.bin` は、学習用に読み込むと明示エラーになります。
保存時のalpha・count補正を無視して共有項を捨てると出力が変わるため、自動変換は行いません。
L2・L3のfactorizerを含まないcheckpointから再開するか、新規学習してください。保存済みのファイルは変更しません。

### FTとL1 sharedの強さ

`SFNN_halfka2` / `SFNN_halfkahm2` では `--ft-factorizer-alpha` でFTの共通重みに掛ける係数を指定します。
デフォルトは1.0、指定範囲は0～100です。L1 sharedは `--sfnn-l1-factorizer-alpha shared=...` で独立に指定します。

```powershell
--ft-factorizer-alpha 0.5 `
--sfnn-factorizer shared `
--sfnn-l1-factorizer-alpha shared=0.5
```

同じ指定を `bulletou-settings.json` に書く場合：

```json
{
  "ft_factorizer_alpha": 0.5,
  "sfnn_factorizer": "shared",
  "sfnn_l1_factorizer_alpha": "shared=0.5"
}
```

どちらも「学習率だけを0.5倍する」という意味ではありません。実際に使う重みを
`個別重み + 0.5 * 共通重み` とし、共通重みへ渡す勾配にも0.5が掛かります。
L1のcount補正を使う場合は、個別項が `c(count) * 個別重み` になります。
`nn.bin` への足し込みとGPU/CPUの量子化後検証にも同じ係数を使います。
FTのbiasは共有項ではないため、この係数は掛かりません。

`sfnn_l1_factorizer_alpha: "all=0.5"` はL1のshared・axis・pairを指定するもので、FTには影響しません。
FTの係数0は、共通重みの配列を残したまま寄与を0にします。
`ft_factorizer: false` はその配列自体を作らない指定で、同じ意味ではありません。
非デフォルトのFT係数はFT共有が有効な `SFNN_halfka2` / `SFNN_halfkahm2` 専用です。
`NNUE_halfkp` などや `ft_factorizer: false` との組み合わせはエラーになります。

### αを変えて追加学習する場合のrebase

重みをそのままにαだけ変えると、その瞬間に出力が変わります。
それを避けるため、workerのtrial間、および係数を記録した `state.bin` を
`--initial-state` / `--resume` で読むときは、FTとL1 sharedを自動的に変換します（rebase）。
正のα同士では次の計算です。

```text
r = 変更前のα / 変更後のα
新しい共通重み = r * 保存されている共通重み

変更後のα * 新しい共通重み = 変更前のα * 保存されている共通重み
```

例えば1.0から0.5へ変えると共通重みは2倍になり、変更直後の実効重みは保たれます。
その後の勾配と更新のされ方は変わるので、変更前と同じ学習軌跡になる保証ではありません。
Rangerのslow paramsは `r` 倍、momentumは `1/r` 倍、velocityは `1/r²` 倍に変換します。
比率を勝手に上限へ丸めることはせず、数値として扱えない比率はエラーにします。

0を含む場合は次の扱いです。

- 正のαから0へ：共通重みの寄与を個別重みに足し込み、共通重みとそのoptimizer stateを0にします。
  個別側のslow paramsにも同じ足し込みを行います。合算後のmomentum/velocityは厳密に引き継げないため、
  影響を受ける個別重みのmomentum/velocityを0にします。
- 0から正のαへ：無効中の値が突然加算されないよう、共通重みとそのoptimizer stateを0にしてから有効化します。
- L1 sharedを0へ変えるとき、count補正で個別項の係数が0のbucketがあると、そこへ共通項を移せません。
  この場合は重みを変更せずにエラーにします。sharedのαは正の値にしてください。

この説明はαの変更についてです。count補正やfactorizer構成まで同時に変えた場合に、
それらの変更の影響もすべて解消する保証ではありません。

workerのrebaseは既存のGPUバッファをその場で更新し、重み一式のVRAMコピーを追加しません。
通常のcheckpoint読み込みでは、アップロード前のCPU上の重み・optimizer stateをその場で変換します。

L1 axis/pair係数の変更時も、保存済みの係数を使って重みとoptimizer stateを変換します。
workerで係数を0にする場合は、旧axis/pair成分をL1本体へ畳み込んでから、その共有成分のoptimizer stateを初期化します。
checkpointにaxis係数がない旧形式では、保存時の実効設定をcheckpoint内の記録から確認できない場合、安全のため読み込みを拒否します。
残差count gateの変更時も出力を保つよう変換しますが、非ゼロからゼロへ変わるbucketは出力を保存できないためエラーになります。

`state.bin` には `nnue/train/shared_coefficients` としてFTとL1 sharedの係数を保存します。
この記録がないファイルは、FT係数を1として読み、L1 sharedは保存時の係数が不明なため自動rebaseせず警告します。
そのファイルから再開する際は、保存時と同じL1 shared係数を指定してください。
元の `state.bin` を上書きすることはありません。

## 1. factorizer は何をするものか

LayerStack は、局面ごとに使う後段 network を切り替える仕組みです。たとえば次の architecture は、手駒、玉位置、進行度を組み合わせます。

```text
SFNN_halfka2_1024_8_64_hand1024_k3k3_progress4
```

この場合、stack 数は次のようになります。

```text
hand1024 * k3k3 * progress4 = 1024 * 9 * 4 = 36,864 stacks
```

各 stack が完全に独立した重みを持つと、表現力は上がります。その一方で、1つの stack に届く教師局面は少なくなります。rare な bucket は学習が薄くなり、検証 loss や量子化後 loss が不安定になりやすいです。

factorizer は、この問題を緩和するために、stack 間で共通成分を持たせる仕組みです。ざっくり言うと、各 stack の重みを「個別成分 + 共通成分」の足し算で表します。

```text
W_effective = W_base + W_shared + W_axis + W_pair
```

`W_effective` が実際にforwardで使われる重みです。この式の `W` は、L1のweightまたはbiasの1要素です。L2・L3にはこの足し算はありません。

## 2. bucket 軸と stack 番号

BulletOu では、LayerStack の stack 番号を次の順序で合成します。

```text
stack = ((hand_bucket * king_bucket_count) + king_bucket) * progress_bucket_count
      + progress_bucket
```

architecture にその軸がない場合、その軸の bucket 数は1として扱われます。

| 軸 | 例 | 意味 |
|---|---|---|
| hand | `hand4`, `hand16`, `hand64`, `hand64z`, `hand256`, `hand1024` | 手番側と非手番側の手駒状態 |
| king | `k3k3`, `k9k9`, `k9k9z`, `k13k13z`, `k21k21`, `k21k21z`, `k29k29` | 玉位置 bucket |
| progress | `progress2`, `progress4`, `progress8`, `progress16`, `progress32` | 進行度 bucket |

factorizer は、この hand / king / progress の軸を使って、どの stack 同士で成分を共有するかを決めます。

## 3. `shared`

`shared` は、全 stack で1つの共通成分を足します。

```text
W_effective[hand, king, progress]
  = W_base[hand, king, progress]
  + alpha_shared * W_shared
```

全 stack に同じ成分が足されるので、最も粗い共有です。BulletOu のデフォルトは `--sfnn-factorizer shared` です。

新規学習時のL1共通重みは、tataraと同じく `[-0.01, +0.01]` の一様乱数、共通biasは0で初期化します。
この共通重みの初期範囲には `--nnue-pytorch-init-scale` は掛けません。FT共通重みの初期値は0のままです。
checkpointから再開するときは保存されたL1共通重みを引き継ぎ、再初期化しません。

FTを有効、L1を `shared`（alpha=1）、count補正なしにすれば、tataraのLayerStackと同じ共有構成です。
ただし、loss・optimizer・architectureなどは別の設定なので、学習全体が等価になるという意味ではありません。

### 新規学習時の重みとbias

SFNNのデフォルト初期化は、tataraのLayerStackと同じ分布・範囲を使います。

| 対象 | 初期値 |
|---|---|
| FTの個別重み | `[-sqrt(1 / 入力特徴数), +sqrt(1 / 入力特徴数)]` の一様乱数 |
| FTの共通重み | 0 |
| L1のbucket個別重み・L1共通重み・L2・L3の重み | `[-0.01, +0.01]` の一様乱数 |
| 全層のbias | 0 |

L1・L2・L3のbucket個別重みは、それぞれ別の乱数を使います。1つのbucketの初期値を全bucketへ複製しません。
乱数seedは固定なので、同じ設定での新規学習は再現可能です。tataraと乱数列そのものが同一という意味ではありません。

初期値の範囲を変更したい場合は、次の倍率を使えます。すべてデフォルトは `1.0` です。

- `--nnue-pytorch-init-scale`：FT個別重みとL1・L2・L3個別重みの初期範囲をこの倍にします。L1共通重みには掛かりません。
- `--sfnn-init-l2-l3-scale`：L2・L3だけに追加で掛ける倍率です。半値幅は `0.01 × nnue-pytorch-init-scale × この値` です。
- `--sfnn-init-l2-scale` / `--sfnn-init-l3-scale`：指定した層では `sfnn-init-l2-l3-scale` の代わりに使います。

これらは新規学習だけに使います。`state.bin` からの再開では保存した重みを使い、初期化し直しません。

## 4. `axis`

`axis` は、bucket の単独軸ごとに成分を足します。

```text
W_effective[hand, king, progress]
  = W_base[hand, king, progress]
  + alpha_shared   * W_shared
  + alpha_hand     * W_hand_axis[hand]
  + alpha_king     * W_king_axis[king]
  + alpha_progress * W_progress_axis[progress]
```

実際には、architecture に存在する軸だけが使われます。たとえば `k3k3` だけなら hand/progress axis はありません。`hand1024_k3k3_progress4` なら hand / king / progress の3軸すべてがあります。

### hand axis の分解

hand bucket は、手番側と非手番側の手駒 bucket を掛け合わせたものです。

| 指定 | 片側 bucket 数 `D` | 合計 hand bucket 数 |
|---|---:|---:|
| `hand4` | 2 | 4 |
| `hand16` | 4 | 16 |
| `hand64` | 8 | 64 |
| `hand64z` | 8 | 64 |
| `hand256` | 16 | 256 |
| `hand1024` | 32 | 1024 |

合成式は次の形です。

```text
hand_bucket = stm_hand_bucket * D + non_stm_hand_bucket
```

`hand=axis` は、この `hand_bucket` をそのまま1024個の独立成分として持つのではなく、手番側と非手番側の2方向へ分解して持ちます。

```text
W_hand_axis[hand_bucket]
  = W_hand_stm_axis[stm_hand_bucket]
  + W_hand_non_stm_axis[non_stm_hand_bucket]
```

たとえば `hand1024` なら、片側32 bucketなので、hand-axis の成分数は `32 + 32 = 64` です。1024個を直接持つよりかなり小さいため、rare な手駒組み合わせでも共有が効きます。

### king axis / progress axis

king axis と progress axis も考え方は同じです。

```text
W_king_axis[king_bucket]
W_progress_axis[progress_bucket]
```

`k3k3` の king bucket は、先手玉側3区分と後手玉側3区分の組み合わせです。BulletOu の factorizer では、king axis も内部的にはその2方向へ分解して使います。`k3k3` なら king-axis の成分数は `3 + 3 = 6` です。

`progress8` なら progress-axis の成分数は8です。

## 5. `pair`

`pair` は、単独軸だけでなく、2軸の組み合わせでも成分を共有します。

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

`--sfnn-factorizer pair` と書くと、`shared` と使える axis 成分も同時に有効になります。つまり、`pair` は「2軸だけを使う」という意味ではありません。

`hand1024_k3k3_progress4` の場合、使える pair 成分は次の3つです。

| pair 成分 | 共有の意味 | 成分数 |
|---|---|---:|
| `king-hand` | 同じ hand と king なら progress をまたいで共有 | `1024 * 9 = 9,216` |
| `king-progress` | 同じ king と progress なら hand をまたいで共有 | `9 * 4 = 36` |
| `hand-progress` | 同じ hand と progress なら king をまたいで共有 | `1024 * 4 = 4,096` |

たとえば `hand-progress` は、「同じ手駒状態かつ同じ進行度なら、玉位置が違っても使える成分」を持つ、という意味です。

## 6. 指定方法

よく使う指定は次の通りです。

| 指定 | 意味 |
|---|---|
| `--sfnn-factorizer shared` | 全 stack 共通成分だけを使う。デフォルト |
| `--sfnn-factorizer none` | factorizer を使わない |
| `--sfnn-factorizer axis` | architecture に存在する hand / king / progress の単独軸を使う |
| `--sfnn-factorizer pair` | `shared`、使える axis、使える pair をまとめて使う |
| `--sfnn-factorizer king=axis,hand=axis` | 軸ごとに指定する |
| `--sfnn-factorizer king-hand,hand-progress` | pair 成分を個別に指定する |

`hand1024_k3k3_progress4` で pair まで使う例:

```bash
--arch SFNN_halfka2_1024_8_64_hand1024_k3k3_progress4
--sfnn-factorizer pair
```

この指定では、architecture に対応する範囲で次の成分が使われます。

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

`--sfnn-l1-factorizer-alpha` は、factorizer 成分を forward でどれだけ足すかを変える係数です。

```text
W_effective = W_base + alpha * W_factorizer
```

`alpha=1.0` が標準です。`alpha=2.0` なら、その成分を2倍して足します。同時に、その factorizer tensor へ流れる勾配も2倍になります。指定範囲は `0.0` から `10.0` です。

全部を同じ強さにする場合:

```bash
--sfnn-factorizer pair
--sfnn-l1-factorizer-alpha all=3.0
```

単独軸と2軸を同じ強さにする場合:

```bash
--sfnn-factorizer pair
--sfnn-l1-factorizer-alpha axis=4.0,pair=4.0
```

hand axis だけを弱める場合:

```bash
--sfnn-factorizer axis
--sfnn-l1-factorizer-alpha hand=0.80
```

`hand=` は hand-axis の強さを変えます。`hand-progress` や `king-hand` のような pair 成分の強さは `pair=` で変えます。

```bash
--sfnn-factorizer pair
--sfnn-l1-factorizer-alpha hand=0.80,pair=2.0
```

この例では、hand-axis は0.8倍、pair 成分は2.0倍です。

`all=` と個別指定を組み合わせることもできます。後ろに書いた指定が優先されます。

```bash
--sfnn-factorizer pair
--sfnn-l1-factorizer-alpha all=3.0,pair=4.0
```

この例では、`shared` と `axis` は3.0、`pair` は4.0です。

## 8. `nn.bin` 書き出し時の扱い

`nn.bin` を保存するときは、factorizer 成分は `W_effective` に畳み込まれます。

```text
W_export = W_base + alpha_shared * W_shared + ...
```

そのため、エンジン側は factorizer を知る必要がありません。エンジンが読むのは、畳み込み済みの通常の stack weight です。

一方、`state.bin` には base weight と factorizer tensor が分かれて保存されます。追加学習で factorizer 設定を変える場合は、開始時のログで factorizer の状態を確認してください。

## 9. 使い分けの目安

| 状況 | 試す候補 |
|---|---|
| `k3k3` だけで安定している | `shared` または `axis` |
| `k29k29` のように king bucket が多い | `king=axis` |
| `hand1024` を使う | `hand=axis`、または `pair` |
| `hand1024_k3k3_progress4` のように複数軸を掛け合わせる | `pair` |
| qloss が暴れる | `alpha` を上げる、または飽和ペナルティを試す |
| factorizer が強すぎて伸びない | `alpha` を下げる、または `none` で短く追加学習する |

大きな bucket 構成では、`none` は各 stack を独立に学習できますが、rare bucket が崩れやすくなります。`axis` や `pair` は自由度を少し制限する代わりに、似た bucket 同士で学習を共有できます。

## 10. 量子化飽和を抑える補助オプション

factorizer を強くしたり bucket 数を増やしたりすると、`nn.bin` へ量子化するときに i8 の上限付近へ張り付く重みが増えることがあります。その場合は、実験用に飽和ペナルティを指定できます。

```bash
--sfnn-saturation-penalty 1e-7
```

これはデフォルトでは無効です。量子化後の loss や accuracy だけが悪い場合の切り分けに使います。

## 11. rare bucket を count で弱く正則化する

`hand1024_k3k3_progress8` のように stack 数が多い構成では、ほとんど出現しない bucket があります。そういう bucket の個別成分を自由に動かしすぎると、少数の局面に引っ張られて崩れることがあります。

BulletOu では、教師データから bucket の出現回数を事前に数えて、その count に応じて base stack residual を弱く減衰できます。ここでいう residual は、factorizer で共有される成分ではなく、各 stack が個別に持っている base weight です。

まず count.bin を作ります。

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

`progressN` を含む architecture では、`--progress-bin` または `--nn-bin` が必要です。progress bucket は外部 `progress.bin` の重みだけで決まります（bias なし）。`--nn-bin` は隣の `progress.bin` を参照する指定です。通常は、checkpoint と一緒に保存された `progress.bin` を指定します。既存 checkpoint から取り出す場合は次のようにします。

```powershell
.\target\release\examples\bulletou.exe export-progress-bin `
  --arch SFNN_halfka2_1024_8_64_hand1024_k3k3_progress4 `
  --state-bin C:\path\to\checkpoint\state.bin `
  --output C:\path\to\checkpoint\progress.bin
```

`--nn-bin` も指定できますが、`progress.bin` のほうが「count に使った progress 分類器」を分離して管理しやすいです。`progressN` を含まない architecture では、progress 分類器は使わないので `--progress-bin` も `--nn-bin` も不要です。

`progressN` 付きの学習で count.bin を使う場合は、count.bin を作ったときの progress 判定と、学習中の progress 判定を揃える必要があります。count.bin 作成後に progress parameter も動かし続けると、count.bin が表している bucket 分布と学習中の bucket 分布がずれていきます。

count-aware な追加学習では、count.bin を作ったときと同じ分類器を次のように読み込みます。

```powershell
--sfnn-bucket-counts D:\...\count.bin `
--sfnn-progress-bin C:\path\to\checkpoint\progress.bin
```

`--sfnn-progress-bin` を指定すると、学習開始時にその進行度分類器を読み込みます。再開時に省略すると `state.bin` 内の分類器を使います。新規学習には、専用の [`progress-train`](progress-training.md) で作った `progress.bin` を指定してください。省略すると未学習の初期値が固定されたままになります。

通常学習では進行度分類器を常に固定し、外部 `progress.bin` を q16 に丸めた重みと同じ判定で一つの bucket を選びます。評価関数の loss は分類器を更新しません。validation 用の局面データも GPU cache を再利用します。

`count.bin` と `progress.bin` は厳密な一致チェックをしません。仮の count と仮の progress 分類器を意図的に組み合わせたい実験があるためです。通常運用では、count を作ったときと同じ `progress.bin` を学習にも指定してください。

`--positions` を省略すると、指定した teacher path に含まれる全ファイルを1回だけ読んで count します。大きな教師データから一部だけサンプリングしたい場合は、上の例のように `--positions` を指定します。

`bucket-count` は `count.bin` と同じ場所に `count.csv` も保存します。`bucket,count` の2列で、出現回数の多い順です。0回の bucket も含まれ、同数なら bucket 番号の小さい順に並びます。既存ファイルを置き換える場合は `--overwrite` が必要です。

### 出現頻度の低い bucket の residual を除いて書き出す

以下は、count が 0 の bucket の L1 residual だけをゼロにし、shared・axis・pair を残して、通常版と GPTQ 版を別フォルダへ書き出す例です。`--residual-max-count` は inclusive なので、10 にすると出現 10 回以下を対象とします。`--epoch` には checkpoint の学習 epoch を指定してください。

```powershell
.\target\release\examples\bulletou.exe export-gptq `
  --arch SFNN_halfkahm2_2304_15_64_k9k9_progress8 `
  --state-bin D:\path\checkpoint\state.bin `
  --settings-file D:\path\checkpoint\bulletou-settings.json `
  --epoch 8 `
  --bucket-counts D:\path\count.bin `
  --residual-max-count 0 `
  --progress-bin D:\path\checkpoint\progress.bin `
  --calibration-teacher D:\path\training.psv `
  --calibration-positions 262144 `
  --normal-output D:\path\export\nn.bin `
  --output D:\path\export\gptq-nn.bin `
  --validate
```

出力先は新しいフォルダを使ってください。`--progress-bin` は checkpoint に保存された `progress.bin` と一致することを確認します。count の生成に使った progress 分類器の情報は `count.bin` に含まれないため、同じものを使ったかは利用者が確認してください。GPTQ は residual 除去後の重みで較正し、`--validate` は settings の `test_teacher` と検証条件で CPU 整数検証した qacc / qloss を表示します。GPTQ 較正には GPU が必要です。FT factorizer が有効な場合は、共有成分をFTの重みに畳み込んでから較正・出力します。BN、count gate、有効な L2/L3 factorizer などには対応しません。

`.psv` / `.bin` は固定長レコードなので、BulletOu は専用の高速経路で読みます。読み込み用 buffer を複数個用意し、片方を count している間に別の buffer へディスク読み込みします。実装上は queue で buffer を回しますが、動作としては ring buffer です。

| オプション | 意味 | 目安 |
|---|---|---|
| `--buffer-mb` | 1個の読み込み buffer の大きさ | デフォルト `1024` |
| `--read-buffers` | 読み込み buffer の個数 | デフォルト `3`、最低 `2` |

必要なメモリはおおよそ `--buffer-mb × --read-buffers` です。例えば `--buffer-mb 1024 --read-buffers 4` なら、読み込み buffer だけで約4GiB使います。大きくしすぎても必ず速くなるわけではありません。ディスク読み込みが波打つ場合は `3` か `4`、OSキャッシュ上の小さな入力では小さめの値が速いこともあります。

進捗表示では、開始からの平均速度と直近区間の速度を分けて出します。

```text
[count] ... avg_pos/s=... inst_pos/s=... read_wait=... count=...
```

`avg_pos/s` は開始からの平均、`inst_pos/s` は直近の進捗区間だけの速度です。`read_wait` が大きい場合は、count/decode 側ではなくディスク読み込み待ちが主なボトルネックです。`count` が大きい場合は、bucket のdecode/count側が主なボトルネックです。

学習時にそのファイルを指定します。

```powershell
--sfnn-factorizer pair `
--sfnn-l1-factorizer-alpha all=1.0 `
--sfnn-bucket-counts D:\BulletOu-snapshots\counts\hand1024-k3k3-progress4-count.bin
```

`count.bin` には完全な LayerStack bucket ごとの出現回数が入ります。axis / pair factorizer に対する confidence も、この同じファイルから計算できます。BulletOu は、各 axis 行・pair 行を使う stack の count を合計して使います。

`--sfnn-bucket-counts <count.bin>` を指定し、SFNN factorizer が有効な場合、BulletOu は residual count gate をデフォルトで有効にします。これは正則化の loss を足す機能ではなく、forward で使う bucket 固有 residual そのものを count に応じて弱める機能です。

### residual count gate

forward で使う重みを簡略化して書くと、factorizer 有効時は次の形です。

```text
W_effective =
    gate_stack * W_residual
  + shared_alpha * W_shared
  + axis_alpha   * confidence_axis * W_axis
  + pair_alpha   * confidence_pair * W_pair
```

`gate_stack` は stack ごとに次の式で決まります。

```text
residual_params_per_bucket = 1 bucket が個別に持つ residual パラメーター数
K = residual_params_per_bucket * --sfnn-residual-count-gate-confidence
gate_stack = count_stack / (count_stack + K)
```

`--sfnn-bucket-counts` を指定した場合、`--sfnn-residual-count-gate-confidence` のデフォルト値は `1.0` です。つまり、「bucket 固有 residual のパラメーター数と同じぐらい出現するまでは、その bucket 固有成分を強く信用しない」という設定です。

この gate は、学習中の forward、勾配、GPU quantized validation、`nn.bin` 書き出しのすべてで同じように使われます。そのため、学習中に見ている qvalid と、書き出した `nn.bin` の式がずれません。

`count.bin` を指定しても residual count gate を使いたくない場合は、次のように 0 を指定します。

```powershell
--sfnn-residual-count-gate-confidence 0
```

| count | 挙動 |
|---:|---|
| `0` | bucket 固有 residual は使わず、factorizer 成分に寄る |
| `K` | bucket 固有 residual を 50% 使う |
| `9K` | bucket 固有 residual を 90% 使う |
| 十分大きい count | `gate_stack` は 1 に近づく |

このgateとresidual decayの対象は、factorizerが有効なL1（dense・compact）です。L2・L3には適用しません。
`residual_params_per_bucket` もL1のweightとbiasだけを数えます。たとえばFT=1024、L1出力=8なら `1024 × 8 + 8 = 8,200` です。

### residual count decay

residual count gate とは別に、optimizer の gradient に追加の decay を入れることもできます。これは実験用です。使う場合は、次のように指定します。

```powershell
--sfnn-bucket-counts D:\...\count.bin `
--sfnn-residual-count-confidence 1.0
```

stack ごとの decay は次の式です。

```text
decay_stack = max_decay * min(1, sqrt((confidence_count + 1) / (count_stack + 1)))
```

`max_decay` は最大減衰量です。`--sfnn-residual-count-confidence` を指定し、`--sfnn-residual-count-decay` を省略した場合、`max_decay` は `1e-7` になります。最大減衰量そのものを調整したいときだけ `--sfnn-residual-count-decay <値>` を指定します。

`confidence_count` は次のように計算されます。

```text
residual_params_per_bucket = 1 bucket が個別に持つ residual パラメーター数
confidence_count = residual_params_per_bucket * --sfnn-residual-count-confidence
```

この decay は factorizer tensor には直接かけません。`shared` / `axis` / `pair` の共有成分は残し、bucket 固有の residual だけを count に応じて正則化します。

residual count gate と residual count decay は別の機能です。通常はまず gate だけを使い、さらに崩れを抑えたい場合だけ decay を試します。

```text
gate:  forward の式で W_residual に掛ける
decay: optimizer 更新前の gradient に正則化項を足す
```

### count に応じて axis / pair factorizer を弱める

axis 行・pair 行そのものを count に応じて弱めるには、次のように指定します。

```powershell
--sfnn-bucket-counts D:\...\count.bin `
--sfnn-axis-count-confidence 1.0 `
--sfnn-pair-count-confidence 1.0
```

axis の共通指定は、king / hand / progress axis 行に使われます。個別に変えたい場合は、次のように上書きします。

```powershell
--sfnn-axis-count-confidence 2.0 `
--sfnn-king-axis-count-confidence 4.0 `
--sfnn-hand-axis-count-confidence 0.5 `
--sfnn-progress-axis-count-confidence 0.0
```

pair の共通指定は、king-hand / king-progress / hand-progress pair 行に使われます。個別に変えたい場合は、次のように上書きします。

```powershell
--sfnn-pair-count-confidence 10.0 `
--sfnn-king-hand-pair-count-confidence 4.0 `
--sfnn-king-progress-pair-count-confidence 8.0 `
--sfnn-hand-progress-pair-count-confidence 20.0
```

BulletOu は、それぞれの axis 行・pair 行を使う LayerStack bucket の出現回数を合計します。そして、factorizer の足し込み量に次の係数を掛けます。

```text
confidence = count_term / (count_term + term_params * option_value)
```

`term_params` は、1つのaxis行またはpair行がL1に持つweightとbiasの数です。L2・L3は数えません。option valueが `0` なら係数は `1` になり、そのfactorizer行は弱まりません。optionを有効にしていてcountが `0` の行は、係数が `0` になります。

例えば `--sfnn-axis-count-confidence 2.0` と `--sfnn-king-axis-count-confidence 4.0` を両方指定した場合、king-axis 行だけ `4.0` を使い、hand-axis 行と progress-axis 行は `2.0` を使います。pair 側も同じ考え方です。

alpha と count confidence を同時に使うと、実効重みは次のように考えられます。

```text
W_effective =
    gate_stack * W_residual
  + shared_alpha * W_shared
  + axis_alpha   * confidence_axis * W_axis
  + pair_alpha   * confidence_pair * W_pair
```

`shared` を広い prior として残しつつ、ほとんど出現していない axis / pair 行だけを弱くしておきたいときに使います。

### `count.bin` のファイル形式

通常は `bulletou.exe bucket-count` で作るので、手で書く必要はありません。外部ツールで読む場合の形式は次の通りです。整数はすべて little-endian です。`count.bin` には progress parameter は入りません。progress 分類器は別ファイルの `progress.bin` として管理します。

| 順序 | 型 | 内容 |
|---:|---|---|
| 1 | `u8[8]` | magic。ASCIIで `BOUCNT1\0` |
| 2 | `u32` | version。現在は `1` |
| 3 | `u32` | architecture名のbyte長 |
| 4 | `u8[arch_len]` | UTF-8のarchitecture名。例: `SFNN_halfka2_1024_8_64_hand1024_k3k3_progress4` |
| 5 | `u64` | countに使った局面数 |
| 6 | `u32` | stack数 |
| 7 | `u32[stack数]` | 各LayerStack bucketの出現回数 |

`counts[i]` は LayerStack bucket index `i` の出現回数です。学習時に `--sfnn-bucket-counts` で指定すると、BulletOu はファイル内のarchitecture名と stack数が現在の `--arch` と一致するか確認します。

出現回数は `u32` なので、1つのbucketに 4,294,967,295 回を超えて入るような集計はできません。その場合は `--positions` を減らして集計範囲を小さくしてください。

### `progress.bin` のファイル形式

`progress.bin` は、`progressN` 付き SFNN の progress bucket を決める分類器だけを保存するファイルです。checkpoint 保存時に自動で書き出されます。既存の `state.bin` から作る場合は `export-progress-bin` を使います。

```powershell
.\target\release\examples\bulletou.exe export-progress-bin `
  --arch SFNN_halfka2_1024_8_64_hand1024_k3k3_progress4 `
  --state-bin D:\...\0029\state.bin `
  --output D:\...\0029\progress.bin
```

形式は tatara / YaneuraOu PR #326 と同じ、`f64 little-endian[81][1548]` です。ヘッダー・bias はなく、1,003,104 bytes 固定です。`nn.bin` にも埋め込みません。重みの順序・推論式・移行時の注意は [進行度分類器のファイル形式](progress-training.md#ファイル形式と推論式) を参照してください。

`progress.bin` は `count.bin` に埋め込まれていません。差し替えて使いたい場合があるため、BulletOu は `count.bin` と `progress.bin` の由来が同じかどうかを強制チェックしません。

## SFNNv20のThreat部分幅とfactorizer

CYF ThreatFull NEE CYF_EKを使うSFNNv20では、学習設定に次を指定できます。

```json
"sfnn_threat_width": 256,
"sfnn_threat_factorizer": true
```

Threat幅は正の偶数で、FT幅以下にします。Threat特徴はFT前半・後半のそれぞれ先頭 `sfnn_threat_width / 2` unitに加算され、残りのunitには加算されません。factorizerは利かせる側・駒種・利き先の側・駒種の組み合わせごとに共有重みを持ちます。`sfnn_threat_factorizer` だけを指定した場合、Threat幅はFT幅と同じです。両方省略した場合は従来の学習経路を使います。

Threat幅とfactorizerの有無はcheckpointの形状に含まれます。異なる設定へ同じcheckpointから再開することはできません。部分幅の `nn.bin` はヘッダーに `,ThreatWidth=T` を追加し、Threatの重みを幅Tで保存します。対応したやねうら王側の読み込み実装が必要です。全幅の場合は従来形式です。


### Threatの位置別factorizer

`threat_square_factorize` の既定値は false です。true にする場合は駒種ペア共有を有効にし、Threat幅を8の倍数にします。各駒種ペア内で攻撃元のマス、攻撃先のマス、相対位置の重みを共有します。学習用に55,584行が加わります。

駒種ペアの倍率（既定値1.0）は基本学習率に、位置別の倍率（既定値0.15）は `threat_lr_mult` 適用後の学習率に掛けます。下の例では基本学習率の1倍と0.075倍です。再開時は位置別factorizerの有無を変更できません。量子化の前に物理行と共有4行を合成するので、arch名と `nn.bin` のサイズは変わりません。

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

### FT重み勾配のサンプリング

SFNNv20のpacked Threat経路では、`"ft_grad_keep": 0.5` のように指定すると、tataraの`--ft-grad-keep`と同様にFT重み勾配の計算対象局面を確率的に間引きます。指定範囲は0.05〜1.0で、既定の1.0では間引きません。値は各局面の固定確率ではなく、勾配の大きさに応じた確率の平均目標です。採用された勾配は実際の採用確率の逆数で補正します。駒・Threat・EKとそのfactorizerのFT重みが対象で、FT biasと後段の勾配は全局面を使います。

乱数は `teacher_shuffle_seed` とoptimizer更新回数から決めます。局面を間引くため、速度と学習結果への影響は実際の設定で確認してください。`all_optim` のtrueとfalseに対応します。Threat部分幅またはThreat factorizerを指定しない経路では、1.0以外は指定できません。

epochごとに変更する場合、例えば `"ft_grad_keep": {"epoch1": 1.0, "epoch3": 0.5}` と指定します。epoch 1と2は全局面、epoch 3以降は平均50%を使います。checkpointから再開した場合も、再開するepochの設定が適用されます。

### L1入力勾配での局面選別

SFNNv20のpacked Threatで `"ft_grad_keep_from_l1": true`（CLIは `--ft-grad-keep-from-l1`）を指定すると、
`ft_grad_keep` が1未満のepochで、L1入力勾配のL2ノルムを使って局面を抽出します。既定値はfalseです。
例えば次の指定なら、epoch 3〜13だけ有効です。

```json
{
  "ft_grad_keep": {"epoch1": 1.0, "epoch3": 0.5, "epoch14": 1.0},
  "ft_grad_keep_from_l1": true
}
```

FTの活性化関数を逆伝播する前に、L1入力勾配の大きさから抽出確率を求めます。
対応するGPU経路では、bucketごとにL1の重みから16×16のGram行列を作り、
採用した局面だけでL1入力勾配の全要素を計算します。小さいバッチなどでは全局面の勾配から直接求めます。
浮動小数点の丸めにより抽出結果が異なる場合があります。
FT重みとFT biasの両方に採用局面を使い、各局面の寄与を採用確率の逆数で補正します。
L1以降は引き続き全局面を使います。FTの飽和状態を抽出確率に反映しないため、
従来の方式と学習結果が変わります。FT勾配のFP16保存は必須ではありません。

### FT重みの更新間隔

`ft_update_interval`（CLIでは `--ft-update-interval`）は既定値1で毎ステップ更新します。2、3、6を使うには、SFNNv20のpacked Threat、Ranger、`ft_grad_keep < 1`、FT幅とThreat幅がともに8の倍数という条件が必要です。`all_optim` はどちらでも使えます。

```json
{
  "ft_grad_keep": {"epoch1": 1.0, "epoch3": 0.5, "epoch14": 1.0},
  "ft_update_interval": {"epoch1": 1, "epoch3": 3, "epoch14": 1}
}
```

この例ではepoch 3〜13でFT重みとfactorizerの勾配を最大3ステップ分まとめます。FT biasと後段は毎ステップ更新します。RAdamの分母を使わない初期は毎回更新し、Lookahead、FT clip、sb末尾、学習区間の末尾では端数も反映します。更新間隔を変えてもOne Cycleのステップ数は変わりません。

二次モーメントに勾配の合計の二乗を使うため、毎回更新した場合と学習結果が変わります。特にFP16でのモーメントの範囲超過と検証指標を確認してください。

### QAT開始前のFTキャッシュ

SFNNv20のpacked Threatで `ft_i8_clamp` を有効にし、FTのQATを遅らせる場合、学習時に共有成分を合成して範囲を制限した重みをキャッシュします。対象はバッチサイズ4,096以上、FT幅が128の倍数、Threat幅が8の倍数の場合です。GPUメモリに余裕がない場合は従来の加算に戻ります。

既定のキャッシュはFP32です。`all_optim` などでFT勾配をFP16にしている場合、学習開始前にPowerShellで次のように指定すると、キャッシュもFP16になります。

```powershell
$env:BULLETOU_FT_FORWARD_FP16 = "1"
```

使用開始時に `FT forward cache=FP16` と表示されます。元の重み、bias、加算はFP32のままです。丸めで学習結果が変わる可能性があります。FTのQAT開始後はint8経路に切り替わります。環境変数はcheckpointに保存されません。再開時にも同じ指定を使ってください。解除するには `Remove-Item Env:BULLETOU_FT_FORWARD_FP16` を実行します。
