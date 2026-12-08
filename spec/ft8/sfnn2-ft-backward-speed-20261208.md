# SFNN2 FT逆伝播の高速化（2026-12-08）

Stockfishのnnue-pytorchのFT backwardでは、局面ごとに重みへatomic加算する代わりに、特徴をまとめて勾配を集約している。BulletOuでは既存の特徴→局面の逆引きとgatherをSFNN2に適用し、局面ごとにFP16化した勾配から物理特徴の勾配を求める。factorizerの勾配は対応する物理特徴の勾配の和から求める。

参照: [nnue-pytorch tiled_ft_backward.py](https://github.com/official-stockfish/nnue-pytorch/blob/4582ecc6542b10e603db24b5c930abc2018e6271/model/modules/feature_transformer/tiled_ft_backward.py)。Stockfishのタイル内ソート方式そのものではなく、BulletOuの既存逆引き実装を利用した。

対象はHalfKA_hm2、FT幅1024、factorizerあり、fake quantizationとFP16 FT勾配あり、batch 1024以上。それ以外は既存の経路を使用する。浮動小数点の加算順序は変わる。

実教師データ、`bulletou-settings-20261206-ft8.json`を基にしたRAdam、all_optim=true、40M局面/sb、batch 65536、4 sbの比較。測定用設定はepoch長を4 sbとし、lrの減衰を元の1296 sb設定と一致させた。数字は4 sb目のみ。同一のreleaseバイナリで、環境変数 `BULLETOU_SFNN2_FT_REFERENCE=1` により旧経路に切り替えて比較した。CUDAイベント計測は無効。

| 経路 | train時間 | acc | qacc | loss | qloss |
|---|---:|---:|---:|---:|---:|
| 従来 | 47.6 s | 0.6059013 | 0.6053007 | 0.72403352 | 0.71705674 |
| 逆引き | 34.9 s | 0.6064641 | 0.6063197 | 0.72461054 | 0.71757643 |

別途行ったFT backwardのイベント計測は約27 msから約6.8 msに減少した。4 sb目の学習時間は約27%短縮。旧経路を再実行した場合にも指標に差があり、この比較のみでは長期的な学習品質の同等性は確定しない。FT勾配については同一入力・重みで旧経路と比較し、factorizer、飽和、FP16範囲超過の件数を確認した。

単純にwarp内で複数局面のFT勾配をまとめる試作は、FT backwardが約138 msと悪化したため採用しなかった。

追加試作: 局面番号の読み込みを隣接FT unitで共有するため、FP16集約を2→4 unit、FP32集約を1→2 unitに広げた。HalfKAの4幅とCYF追加特徴を含むFP16／FP32勾配テストは通過したが、同一バイナリの4 sb目ではFT1024・all_optim=trueが従来17.6秒／試作17.6秒、FT2304・falseが従来33.4秒／試作33.5秒であり、試作を取り消した。実教師データ、RAdam、lambda=1、batch 65536、39,976,960局面/sb、各1回。
