# StockfishのFT8・QAT・重みclip調査（2026-12-07）

## 対象と結論

Stockfish公式 `nnue-pytorch` のコミット [4582ecc6542b10e603db24b5c930abc2018e6271](https://github.com/official-stockfish/nnue-pytorch/tree/4582ecc6542b10e603db24b5c930abc2018e6271) とStockfish本体、BulletOuおよびやねうら王のソースを読んだ。Stockfishのmasterは更新されうるため、学習器に関する以下の記述はこのコミットを対象とする。新規の学習実験や、進行中の学習への変更は行っていない。

今回の `SFNN_FT8_halfkahm2_1024_16_64_k21k21_progress8` の学習はFT QATが無効で、L1/L2/L3のQATは有効だった。FT8の量子化誤差がaccとqaccの差に影響している可能性があるが、その寄与は未測定。StockfishはFTもfake quantizationし、駒特徴の実効FT重みを定期的にclipする。FT QATと実効FT重みclipは別の処理であり、効果を分けて検証する必要がある。

## 今回の学習設定と観測

確認した再開設定は `D:/BulletOu-snapshots/20261206/ft8-test/trial0001-loss_bce_with_logits=True-04544b37de52/bulletou-resume-settings.json`。`all_optim=true`、FT factorizer有効、L1 pair factorizer有効、`sfnn_qat_ft=false`、`sfnn_qat_l1/l2/l3=true`、`sfnn_l1_effective_weight_clip=true`。

ユーザーが提示したepoch 1 sb 666のログでは、acc=63.78345%、qacc=62.72111%、差=1.06234ポイント、loss=0.68422371、qloss=0.65418047。FT QATが無効であることは差の原因候補だが、この値だけで原因や各層の寄与は確定できない。

`sfnn_qat_ft` はBulletOuで追加された当初からOFFだった。同時に追加されたL2/L3のQATもデフォルトOFFであり、FTだけをtataraに合わせてOFFにしたとまでは履歴から確認できない。その後、tatara方式のdense QATをFT浮動小数点・L1/L2/L3 QATとして[文書化](../../docs/ja/advanced/quantized-nn-bin.md)している。FT8への適否は別途検証が必要。

## FT8とQAT

Stockfish本体ではFTの重みをint8、biasとaccumulatorをint16としている。[型定義](https://github.com/official-stockfish/Stockfish/blob/master/src/nnue/nnue_common.h)、[feature transformer](https://github.com/official-stockfish/Stockfish/blob/master/src/nnue/nnue_feature_transformer.h)。やねうら王の `SFNN_FT8` でも駒特徴の重みはint8であり、この点は共通する。[やねうら王の実装](../../../yaneuraou/source/nnue/cyf_ft8.h)

Stockfishの学習器はデフォルトで重み・活性値のfake quantizationを有効にする。FT factorizerを含む特徴は実効重みを合成してから重みとbiasを量子化し、STEで勾配を流す。[QAT設定](https://github.com/official-stockfish/nnue-pytorch/blob/4582ecc6542b10e603db24b5c930abc2018e6271/model/config.py)、[FT合成とforward](https://github.com/official-stockfish/nnue-pytorch/blob/4582ecc6542b10e603db24b5c930abc2018e6271/model/modules/feature_transformer/composed_feature_transformer.py)、[量子化](https://github.com/official-stockfish/nnue-pytorch/blob/4582ecc6542b10e603db24b5c930abc2018e6271/model/quantize.py)

BulletOuの `sfnn_qat_ft=true` はFT8の場合、factorizer合成後の実効重みをint8範囲で量子化する経路を持つ。ただし、今回の実checkpointでON/OFFの追加学習を比較しておらず、qacc改善・速度影響・勾配の妥当性は未確認。[設定の適用](../../examples/bulletou.rs)、[CUDA実装](../../crates/cuda_cpp/cpp/bulletou_cuda_backend.cu)

## Stockfishの重みclip

学習器のclip対象とスケールは[量子化設定](https://github.com/official-stockfish/nnue-pytorch/blob/4582ecc6542b10e603db24b5c930abc2018e6271/model/quantize.py)、実行タイミングは[WeightClipper](https://github.com/official-stockfish/nnue-pytorch/blob/4582ecc6542b10e603db24b5c930abc2018e6271/trainer/callbacks.py)を参照。ここでL1はFTの次の層を指す。

| 対象 | clipの範囲・内容 | 頻度 |
|---|---|---|
| FT駒特徴 `K32H3` | factorizer合成後の実効重みを±127/256 | デフォルトではepoch末。`input_clipping_interval` で更新回数ごとも指定可 |
| L1重み | sharedおよびgroup factor込みの実効重みを±127/128 | optimizer更新後の毎batch |
| L2重み | group factor込みの実効重みを±127/64 | optimizer更新後の毎batch |
| 出力層重み | group factor込みの実効重みを±127/128 | optimizer更新後の毎batch |
| bias | 上記重みclipの対象外 | — |

駒特徴のclipは `residual = clip(residual + virtual) - virtual` として、virtual weightは保持する。[実装](https://github.com/official-stockfish/nnue-pytorch/blob/4582ecc6542b10e603db24b5c930abc2018e6271/model/modules/features/k32h3.py)。FT特徴の共通クラスのclipは何もしないため、`FullThreats` や `PP3Wide` は駒特徴と同じ個別clip処理を持たない。全FT特徴が一律にclipされるわけではない。

L1のclipもshared・group factorはそのまま、bucket側を調整する。[実装](https://github.com/official-stockfish/nnue-pytorch/blob/4582ecc6542b10e603db24b5c930abc2018e6271/model/model.py)。Stockfishは別途、学習ループで勾配ノルムclipを行う。重みの量子化範囲に収めるclipとは区別する。[学習ループ](https://github.com/official-stockfish/nnue-pytorch/blob/4582ecc6542b10e603db24b5c930abc2018e6271/trainer/engine.py)

BulletOuの `sfnn_l1_effective_weight_clip=true` はL1のfactorizerを含む実効重みを−2〜127/64に収める。fastとLookahead slowの両方を投影し、biasとmomentは変更しない。一方、今回のFT8についてStockfishの駒特徴のように学習用FT実効重みを定期投影する設定は確認できなかった。FT QAT時のforward用量子化・clipを学習用重み自体の定期clipと混同しない。

## L1量子化スケールの違い

| | Stockfish L1 | BulletOu / やねうら王 L1 |
|---|---:|---:|
| 重みの量子化倍率 | 128 | 64 |
| 刻み | 1/128 | 1/64 |
| 実効重みclip範囲 | −127/128〜127/128 | −128/64〜127/64 |

例えば0.25はStockfishでは32、BulletOuでは16としてint8に保存する。128倍は表現可能範囲が狭い代わりに刻みが細かい。StockfishではL1後の活性化が7bitシフト、L2後は6bitシフトで、学習器も各層の倍率に合わせる。[Stockfish本体のネットワーク](https://github.com/official-stockfish/Stockfish/blob/master/src/nnue/nnue_architecture.h)。やねうら王のSFNNは共通の `WeightScaleBits=6` を使い、BulletOuもそれに合わせる。[やねうら王の定数](../../../yaneuraou/source/nnue/nnue_common.h)

StockfishがL1に128を選んだ設計経緯や、64に対する棋力上の優劣は確認できていない。BulletOuだけ倍率を変えると推論側と合わない。変更する場合は、やねうら王とBulletOuの双方で重み・bias・活性化・skip等のスケールとファイル仕様を整合させる必要がある。

## 次に確認したいこと

1. 同じcheckpointのFT factorizer合成後重みについて、int8範囲超過数と超過量を調べる。可能なら教師・検証局面での出現頻度でも重み付けする。
2. 同じcheckpointからFT QATのみON/OFFを変え、qacc・qloss・速度を比較する。accとqaccの差だけでなくqaccそのものを見る。
3. 超過が意味のある量なら、実効FT重みを残差側の調整によってclipする方式を検討し、QATの有無と分けて比較する。QATのforward上のclipとmaster重みへの投影の違い、optimizer stateへの影響も検証する。

教師信号の混合比は [実験ガイドライン](../guidelines/experiment-guidelines.md) に従い、変更しない。
