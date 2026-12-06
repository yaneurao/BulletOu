# SFNN2_halfkahm2_1024_16_32_k3k3_progress8 仕様案

状態: **設計・実装中**。既存SFNN_FT8と互換ではない。量子化・出力形式を両実装で一致させる必要がある。検証済み・利用可能を意味しない。

## 対象

- HalfKA_hm2、FT幅1024、L1出力16、L2出力32、出力1。
- k3k3×progress8の72 bucket。局面側のbucket計算とprogress.binは既存SFNNと同じ。
- FT重みint8、FT bias・累積int16、後段重みint8、bias int32。FTやL1のfactorizerは学習時に合成する。
- やねうら王は別途対応する。SFNN_FT8のnn.binとcheckpointをSFNN2として読み込まない。

## 数学的な後段

FT変換後の1024要素を `x`、bucketを `b` とする。全結合のbiasを含め、次の順に計算する。`C` はCReLU、`S` はSFNNにおける二乗活性化を示す。各活性化の整数化方法は後述。

```text
h1 = W1[b] x + bias1[b]                    # 16
a1 = concat(S(h1), C(h1))                  # 32、16出力すべてを使用
h2 = W2[b] a1 + bias2[b]                   # 32
a2 = concat(S(h2), C(h2))                  # 64
y  = W3[b] concat(a1, a2) + bias3[b]       # 1
   + h1[14] - h1[15]                       # 活性化前の値
```

`W1` は16×1024、`W2` は32×32、`W3` は1×96。各重みはbucketごとに独立した実効値。L1の末尾2要素は通常経路でも使用し、shortcutのための追加出力は設けない。逆伝播ではL1にL2経由、出力層への直接接続、shortcutの3つの勾配を合算する。L2のCReLU・二乗の両方からも勾配を合算する。

## 量子化・整数演算の目標

Stockfishの[本体](https://github.com/official-stockfish/Stockfish/blob/4b89b17c5e566a946af4cb00b3ab149313214cc8/src/nnue/nnue_architecture.h)と[学習器](https://github.com/official-stockfish/nnue-pytorch/blob/4582ecc6542b10e603db24b5c930abc2018e6271/model/quantize.py)に合わせ、実効重みの倍率はFT=256、L1=128、L2=64、出力層=128。FT bias=256、L1 bias=16384、L2 bias=8192、出力層bias=16384。FTは0〜255にclampした前後半の積を512で除算。L1とL2のCReLUはそれぞれ7bit・6bit右シフトし0〜127にclamp。二乗活性化はそれぞれ二乗後に21bit・19bit右シフトして上限127にclampする。出力層の入力順は `S(h1), C(h1), S(h2), C(h2)`。

最終raw整数は出力層の整数積和に `h1[14]-h1[15]` を加えたもの。raw尺度は16384を浮動小数点値1とする。FT・後段の重みの丸めと範囲、biasの丸め、累積のオーバーフロー、出力値への変換・除算、nn.binヘッダーとpaddingは、Stockfishの実装・将棋側との照合を完了してから本仕様に確定値を追記する。未確定事項を仮定したファイルを実用出力しない。

## 検証方針

- 独立した参照計算と比較し、forwardとbackwardの全分岐、量子化の境界値、両視点とbucketを検証する。
- FT factorizerの合成・QAT、後段factorizerとclip、all_optimの有無で結果を確認する。非対応条件は明示的に拒否する。
- 実学習条件でloss/qlossとacc/qaccを確認し、checkpoint保存後の継続、resume後の次の保存、nn.bin・progress.binの完全性を確認する。
- 実験は本学習と別の `C:/shogi/tmp` 以下で行い、教師信号の混合比は[実験ガイドライン](../guidelines/experiment-guidelines.md)に従う。
