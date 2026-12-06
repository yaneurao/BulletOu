# StockfishとSFNN_FT8の構造比較・SFNN2検討（2026-12-07）

## 調査対象

将来のSFNN2設計に向けた比較であり、仕様決定や実験結果ではない。比較対象は学習中の `SFNN_FT8_halfkahm2_1024_16_64_k21k21_progress8` と、shortcutを持つ `..._1024_15_64_...`、およびStockfishのNNUE。FTの次の層をL1と呼ぶ。

- [Stockfish本体 4b89b17c](https://github.com/official-stockfish/Stockfish/tree/4b89b17c5e566a946af4cb00b3ab149313214cc8)
- [Stockfish学習器 nnue-pytorch 4582ecc6](https://github.com/official-stockfish/nnue-pytorch/tree/4582ecc6542b10e603db24b5c930abc2018e6271)
- やねうら王 `b7a0a83b`、BulletOu `457b8a5e`。後段は[やねうら王のSFNN実装](../../../yaneuraou/source/nnue/architectures/sfnn_network.h)、量子化は[FT8仕様](../../../docs/spec/NNUE/sfnn-ft8-cyf-progress8.md)を参照。

## 全体構造

| 項目 | Stockfish | SFNN_FT8 |
|---|---|---|
| FT重み | int8 | int8 |
| FT bias・accumulator | int16 | int16 |
| FT幅 | 1024 | 指定可能。比較する学習は1024 |
| L1出力幅 | 32 | 指定可能。学習中のarchは16 |
| L1活性化 | CReLUと二乗活性化 | 両方 |
| L2幅 | 32 | 比較するarchは64 |
| L2活性化 | CReLUと二乗活性化 | CReLU |
| L1活性化から出力層への接続 | あり | なし |
| L1生出力からのshortcut | 末尾2出力の差 | `15_64` は1出力、`16_64` はなし |
| bucket | 駒数・クイーン・ポーン配置等、最大192 | 玉位置・手駒・進行度等を指定可能 |

Stockfishは[L1・L2両方の活性化を出力層に入力](https://github.com/official-stockfish/Stockfish/blob/4b89b17c5e566a946af4cb00b3ab149313214cc8/src/nnue/nnue_architecture.h)する。L1の32出力すべてをL2への経路に使い、その末尾2出力の差もshortcutとして出力に加える。SFNNの `15_64` はL1の物理16出力中15個を通常経路、1個をshortcutに使う。`16_64` は通常経路16個、shortcutなし。

```text
SFNN:      FT → L1 → [CReLU, 二乗] → L2 → CReLU → 出力
                  └──────────────────────────────→ 出力（15型等）

Stockfish: FT → L1 → [CReLU, 二乗] → L2 → [CReLU, 二乗] → 出力
                  │          └────────────────────────────→ 出力
                  └──────────── 末尾2出力の差 ───────────→ 出力
```

## 量子化

| 対象 | Stockfish | SFNN_FT8 |
|---|---:|---:|
| FT重み・biasの量子化倍率 | 256 | 127 |
| L1重み倍率 | 128 | 64 |
| L1 bias倍率 | 128×128 = 16384 | 127×64 = 8128 |
| L2重み倍率 | 64 | 64 |
| 出力層重み倍率 | 128 | 64 |
| 後段活性化の基準 | 128 | 127 |

Stockfishの[学習器の量子化設定](https://github.com/official-stockfish/nnue-pytorch/blob/4582ecc6542b10e603db24b5c930abc2018e6271/model/quantize.py)と[本体の後段演算](https://github.com/official-stockfish/Stockfish/blob/4b89b17c5e566a946af4cb00b3ab149313214cc8/src/nnue/nnue_architecture.h)を参照。StockfishのL1は7bit、L2は6bitの活性化シフトを使う。SFNNは[共通のWeightScaleBits=6](../../../yaneuraou/source/nnue/nnue_common.h)を使う。

両者とも各視点のFT出力の前半・後半を組にしてclampし積を取る。Stockfishは重み・biasを256倍、累積値を0〜255にclampし、積を512で除算する。SFNN_FT8は重み・biasを127倍で保存し、推論時に累積を2倍した単位で保持、0〜254にclampして積を512で除算する。[StockfishのFT](https://github.com/official-stockfish/Stockfish/blob/4b89b17c5e566a946af4cb00b3ab149313214cc8/src/nnue/nnue_feature_transformer.h)、[SFNN_FT8仕様](../../../docs/spec/NNUE/sfnn-ft8-cyf-progress8.md)。

StockfishのFT倍率256は127より重みの刻みが細かい一方、同じint8では浮動小数点の表現範囲が狭い。L1倍率128も64に対して同様のトレードオフがある。どちらが今回の将棋学習に適するかは未測定。

## 入力特徴とbucket

Stockfishは `K32H3` 駒配置、`FullThreats` の駒同士の利き、`PP_3Wide` のポーンの組を使用する。[入力の選択](https://github.com/official-stockfish/Stockfish/blob/4b89b17c5e566a946af4cb00b3ab149313214cc8/src/nnue/nnue_architecture.h)

SFNNは `HalfKA_hm2` を基礎に、`ThreatFull`、`NEE`、`EK` などを組み合わせられる。今回学習中のarchにはCYF・ThreatFull・EKは含まれない。将棋には持ち駒・成駒・入玉があり、入力特徴の選択は後段構造から独立に設計する。

Stockfishのbucketは駒数帯8、クイーンの状態4、ポーンの左右配置3、officerの数2を組み合わせた最大192で、fallbackも持つ。[選択処理](https://github.com/official-stockfish/Stockfish/blob/4b89b17c5e566a946af4cb00b3ab149313214cc8/src/nnue/network.cpp)。`k21k21_progress8` は両玉位置21×21と進行度8の計3,528 bucket。異なる局面軸による分割であり、Stockfishに近づけるためにbucket数や軸を同じにする必要はない。

Stockfish学習器もFT・L1のfactorizerを持ち、layer stackのgroup factorも設定できる。重みclipやFT QATの詳細は[別の調査記録](stockfish-ft8-quantization-clip-20261207.md)を参照。

## SFNN2への検討候補

| 項目 | 候補・判断が必要な点 |
|---|---|
| FT int8 | 現行FT8と共通の前提 |
| L1重み倍率128 | 丸め精度と範囲のトレードオフを比較 |
| L1 bias・活性化・出力尺度 | L1倍率と接続に合わせて整合させる |
| L2二乗活性化 | 構造変更として学習・推論速度とqacc/qlossを比較 |
| L1活性化から出力層への接続 | 構造変更として比較 |
| L1末尾2出力の差によるshortcut | 現行15型の1出力shortcutと比較 |
| FT倍率256 | L1倍率とは別に、誤差・範囲超過の両方を比較 |
| 入力特徴・bucket | 現行の選択機能を維持する方向で検討 |
| FT QAT・実効clip | archの定義と分け、学習方法として比較 |

SFNN2のネットワーク仕様を採用する場合、やねうら王・BulletOu双方の整数演算、丸め、bias、skip、`nn.bin` の識別と読み書きを揃える。既存のSFNN_FT8の `nn.bin` を同一形式として扱わず、checkpointからの移行方法も別に定める。量子化仕様と接続構造を段階的に比較し、効果と原因を切り分ける。教師信号の混合比は[実験ガイドライン](../guidelines/experiment-guidelines.md)に従う。

## 各候補の詳しい説明

以下は設計上の候補であり、実験での優劣を確認した結果ではない。FTの次の全結合層をL1、その次をL2、最後を出力層と呼ぶ。

### 1. FT重みのint8化

現在の `SFNN_FT8` と同様、FT重みをint16ではなくint8で保持する。FTはネットワークの大部分を占めるため、重みのサイズを減らせ、探索時のキャッシュやメモリ帯域の面で有利になる可能性がある。実際の速度向上は実測が必要。

int8では表現できる値が少ないため、量子化時の丸めと範囲超過が問題になる。SFNN_FT8の倍率127では重みの表現範囲はおおむね−1〜+1。SFNN2でもint8を基本にし、倍率、FT QAT、factorizer合成後のclipを併せて検討する。

### 2. L1重みの倍率128

現在のSFNNはL1重みを64倍してint8にし、Stockfishは128倍する。刻みはそれぞれ1/64、1/128で、128倍は2倍細かい。一方、int8の表現範囲はそれぞれおおむね±2、±1であり、128倍では範囲が狭い。多くの入力を受けるL1では丸め誤差の蓄積を減らせる可能性があるが、範囲超過が多ければclipによる誤差が増える。

現在のcheckpointで、factorizer合成後のL1実効重みが±1を超える割合・超過量を確認する。全重みの集計に加え、bucketの出現頻度で重み付けした集計も有用。倍率128によるqacc・qlossへの効果は未測定。

### 3. L1 bias・活性化・出力尺度

L1では `sum(FT出力 × L1重み) + L1 bias` を計算する。整数化したFT出力と重みの積はそれぞれの倍率の積の単位なので、biasも同じ単位で量子化する必要がある。L1の出力をCReLUや二乗活性化に渡す際のシフト量、shortcutと出力層の値を加算する際の尺度も整合させる。

L1の倍率64→128は単一の設定変更ではない。BulletOuとやねうら王の両方で、重み・biasの量子化、活性化、shortcut、最終出力、丸めとファイル識別を揃える必要がある。

### 4. L2の二乗活性化

現在のSFNNはL1出力からCReLUと二乗活性化を作ってL2へ渡し、L2出力にはCReLUだけを使う。StockfishはL2出力についてもCReLUと二乗活性化の両方を出力層へ渡す。

二乗項により、L2出力と評価値の関係を直線だけより柔軟に表せる。既にL1にも二乗活性化があるため、効果の大きさは学習で確かめる必要がある。活性化演算と出力層の入力・重みが増えるので、学習速度・推論速度・qacc・qlossを測る。L1倍率など他の変更と切り分けて比較する。

### 5. L1活性化から出力層への直接接続

現在のSFNNでは、L1の通常経路の活性化はL2を通ってから出力層に届く。Stockfishはそれに加え、L1のCReLU・二乗活性化を出力層に直接渡す。

出力層はL1の特徴そのものから評価する部分と、L2でさらに変換された特徴から評価する部分を組み合わせられる。出力層の入力と重みは増えるが、FT全体に比べて小さい。速度や精度への効果は実測し、L2二乗活性化と個別にも比較する。

### 6. 2出力の差によるshortcut

現在の `15_64` 型は、L1の通常15出力とは別の1出力を最終出力に加える。StockfishはL1の末尾2出力の差を加え、その2出力もL2への通常経路に使う。現在学習中の `16_64` にはshortcutがない。

2出力の差は正負方向を2つの出力で担えるが、将棋でも優れるかは未確認。通常経路の幅や物理出力数をどう揃えるかを明記し、(1) shortcutなし、(2) SFNNの1出力shortcut、(3) Stockfishの2出力差、を区別して比較する。shortcut自体の効果と2出力差の効果は別である。

### 7. FTの倍率256

これはL1倍率とは独立した選択。SFNN_FT8のFT重み倍率127からStockfishの256にすると、刻みは約半分になり丸め誤差を減らせる可能性がある。一方、int8で表せる重みの範囲はおおむね±1から±0.5になり、範囲超過が増える可能性がある。

factorizer使用時は、各成分ではなく合成後の実効重みについて、±0.5の超過数・超過量と特徴の出現頻度を調べる。FT QAT・clipも含めたqacc/qlossの比較が必要で、256が無条件に優れるとは言えない。

### 8. 入力特徴とbucket

SFNN2を後段ネットワーク・量子化の仕様とし、`HalfKA_hm2`、`ThreatFull`、`EK`、`k21k21`、`progress8` 等は別に選べるようにする案。将棋には持ち駒・成駒・入玉があり、Stockfishのチェス用入力やbucketをそのまま採用する必要はない。

例えば `k21k21_progress8` と教師条件を揃え、後段のみをSFNN2に変更すれば、入力・bucketと後段の効果を分けて比較できる。

### 9. FT QAT

FT重みを学習中のforwardでも量子化し、量子化された値を前提に学習する。STEで元の学習用重みに勾配を流す。factorizerがある場合は、書き出し時と対応するよう実効重みを合成してから量子化する。

今回の学習は `sfnn_qat_ft=false` で、FTは学習時に浮動小数点、qvalid・書き出し時にint8となる。丸め・範囲超過がacc/qacc差の一因である可能性はあるが、寄与は未測定。Stockfishの学習器はFTにもfake quantizationを使う。SFNN2ではFT QATを第一候補とし、同一checkpointからON/OFFのqacc・qlossと速度を比較する。FT QATは推論archの定義とは独立した学習方法である。

### 10. FTの実効重みclip

学習用のFT重み自体を、factorizer合成後の実効重みが量子化範囲に収まるよう投影する。例えば `実効 = 残差 + factorizer` なら、`残差 = clip(実効) − factorizer` とし、factorizerを維持する。Stockfishは駒特徴についてこの考え方を使う。

FT QATのforward用clipと、学習用の元重みを投影する処理は異なる。QATのforward値が範囲内でも元重みは範囲外に残りうる。導入の要否は、checkpointの実効重みの範囲超過、頻出特徴での影響、qacc・qloss、factorizerとoptimizer stateへの影響、clip頻度と速度を測って判断する。Stockfishの駒特徴のclipはデフォルトではepoch末で、更新回数ごとの指定もできる。

### 検討順序

まず実checkpointのFT・L1実効重みの分布を調べ、範囲超過と丸め誤差のトレードオフを踏まえてSFNN2の整数スケールを決める。L2二乗活性化とL1→出力の直接接続は有力な構造の比較候補。shortcutは現在の16型に存在しないため、あり・なし自体の効果と方式の差を区別する。各比較ではqacc・qloss自体を重視し、変更を分けて原因を追えるようにする。
