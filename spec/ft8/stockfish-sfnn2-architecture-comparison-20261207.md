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
