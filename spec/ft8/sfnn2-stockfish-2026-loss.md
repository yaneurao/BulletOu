# SFNN2 Stockfish 2026 loss（実装途中）

参照元は [official-stockfish/nnue-pytorch commit 4582ecc6542b10e603db24b5c930abc2018e6271](https://github.com/official-stockfish/nnue-pytorch/tree/4582ecc6542b10e603db24b5c930abc2018e6271)。`stockfish-2026` の仕様をこのcommitに固定する。

NN出力をscoreに変換し、NN出力側・教師評価値側それぞれで `0.5 * (1 + sigmoid((score-offset)/scaling) - sigmoid((-score-offset)/scaling))` を使う。評価値のみを教師とし、lambdaは1、jitterは無効。非対称補正と局面重みを含め、`sum(weight * asym * abs(prediction-target)^pow_exp) / sum(weight)` を計算する。教師評価値が詰み閾値以上の場合、Stockfishのtablebase score remapを行ってから勝率変換する。

Stockfishのパラメーター名と既定値は `in_offset=285.2706341467852`、`in_scaling=295.6539508488627`、`out_offset=289.1258344152218`、`out_scaling=379.98724077106635`、`pow_exp=2.4340402395048404`、`qp_asymmetry=0.22866886710086187`、`w1=0`、`w2=0.5`、`tb_remap_base=4000`、`tb_remap_scale=4000`、`tb_remap_decay=0.85`。

現時点ではCPU参照計算と数値微分テストのみ。**`loss: stockfish-2026` はまだ指定できない。** SFNN2の設定・教師値生成・GPU loss/勾配・検証およびcheckpoint互換性への接続、Stockfishとの照合、学習テストが残る。
