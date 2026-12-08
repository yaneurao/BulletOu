# SFNN2 Stockfish 2026 loss（実装途中）

参照元は [official-stockfish/nnue-pytorch commit 4582ecc6542b10e603db24b5c930abc2018e6271](https://github.com/official-stockfish/nnue-pytorch/tree/4582ecc6542b10e603db24b5c930abc2018e6271)。`stockfish-2026` の仕様をこのcommitに固定する。

NN出力をscoreに変換し、NN出力側・教師評価値側それぞれで `0.5 * (1 + sigmoid((score-offset)/scaling) - sigmoid((-score-offset)/scaling))` を使う。評価値のみを教師とし、lambdaは1、jitterは無効。非対称補正と局面重みを含め、`sum(weight * asym * abs(prediction-target)^pow_exp) / sum(weight)` を計算する。教師評価値が詰み閾値以上の場合、Stockfishのtablebase score remapを行ってから勝率変換する。

Stockfishのパラメーター名と既定値は `in_offset=285.2706341467852`、`in_scaling=295.6539508488627`、`out_offset=289.1258344152218`、`out_scaling=379.98724077106635`、`pow_exp=2.4340402395048404`、`qp_asymmetry=0.22866886710086187`、`w1=0`、`w2=0.5`、`tb_remap_base=4000`、`tb_remap_scale=4000`、`tb_remap_decay=0.85`。

現時点ではCPU参照計算、詰み評価値の教師勝率変換、およびGPU loss/勾配の基礎を追加した。固定commitのPyTorch実装とCPU・GPUの値と勾配を照合済み。GPU側は現状、非対称係数を既定値に固定し、局面重みは一律（w1=0）の経路に限る。

**`loss: stockfish-2026` はまだ指定できない。** SFNN2の設定・教師値生成・GPU loss/勾配・検証およびcheckpoint互換性への接続、デフォルト以外のパラメーター対応、学習テストが残る。

初期化はFT実特徴を特徴ブロックごとの `±1/sqrt(そのブロックの特徴数)`、FT biasを全実特徴数に対する同じ範囲の一様乱数とする。FT仮想特徴とL1共有factorizerはゼロ。後段は入力数に応じた `±1/sqrt(fan_in)` の一様乱数で、bucket間の初期値を共有し、最終biasはゼロ。乱数系列はPyTorchと異なる。特徴数は将棋とチェスで異なり、数値上の乱数範囲はそれぞれの特徴数で決まる。
