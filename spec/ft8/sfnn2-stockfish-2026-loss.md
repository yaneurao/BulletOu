# SFNN2 Stockfish 2026 loss（実装途中）

参照元は [official-stockfish/nnue-pytorch commit 4582ecc6542b10e603db24b5c930abc2018e6271](https://github.com/official-stockfish/nnue-pytorch/tree/4582ecc6542b10e603db24b5c930abc2018e6271)。`stockfish-2026` の仕様をこのcommitに固定する。

NN出力をscoreに変換し、NN出力側・教師評価値側それぞれで `0.5 * (1 + sigmoid((score-offset)/scaling) - sigmoid((-score-offset)/scaling))` を使う。評価値のみを教師とし、lambdaは1、jitterは無効。非対称補正と局面重みを含め、`sum(weight * asym * abs(prediction-target)^pow_exp) / sum(weight)` を計算する。教師評価値が詰み閾値以上の場合、Stockfishのtablebase score remapを行ってから勝率変換する。

Stockfishのパラメーター名と既定値は `in_offset=285.2706341467852`、`in_scaling=295.6539508488627`、`out_offset=289.1258344152218`、`out_scaling=379.98724077106635`、`pow_exp=2.4340402395048404`、`qp_asymmetry=0.22866886710086187`、`w1=0`、`w2=0.5`、`tb_remap_base=4000`、`tb_remap_scale=4000`、`tb_remap_decay=0.85`。

現時点ではCPU参照計算、詰み評価値の教師勝率変換、およびGPU loss/勾配の基礎を追加した。固定commitのPyTorch実装とCPU・GPUの値と勾配を照合済み。GPU側は現状、非対称係数を既定値に固定し、局面重みは一律（w1=0）の経路に限る。

SFNN2の学習・検証経路に既定値のlossを接続した。設定は `"loss": "stockfish-2026"`、`"lambda": 1.0`。`loss_bce_with_logits` と `wrm_*` は指定しない。`score_drop_abs` の既定値は0（除外しない）。正の値を指定すると、SFNNv20の学習時はバッチ作成前に絶対値が閾値以上の教師局面を除外し、後続の局面を補充する。検証も同じ閾値で絞り込む。checkpointにはloss名を保存し、異なるlossでの再開を拒否する。

デフォルト以外のlossパラメーターの指定は未対応。既定値のまま実教師データで学習し、検証、checkpoint保存と再開を確認した（1 batch×2 epochの短時間テスト）。通常CLIからもall_optim=falseで65,536局面×2 sb、trueで1 sbを実行し、loss/qlossの算出を確認した。学習品質を判断する長さではない。

初期化はFT実特徴を特徴ブロックごとの `±1/sqrt(そのブロックの特徴数)`、FT biasを全実特徴数に対する同じ範囲の一様乱数とする。FT仮想特徴とL1共有factorizerはゼロ。後段は入力数に応じた `±1/sqrt(fan_in)` の一様乱数で、bucket間の初期値を共有し、最終biasはゼロ。乱数系列はPyTorchと異なる。特徴数は将棋とチェスで異なり、数値上の乱数範囲はそれぞれの特徴数で決まる。

## SFNNv20のWRM

`"loss": "wrm"` は勝率空間の誤差の絶対値を `loss_pow_exp` 乗する。既定値は2で、ネットワーク出力を y、教師評価値を v とすると、主損失は `(sigmoid(2y) - sigmoid(v/600))²`。学習・通常検証・量子化検証で同じ変換を使う。異なるlossや検証対象の間でlossの数値を直接比較しない。

| パラメーター | wrmの既定値 |
|---|---:|
| wrm_nnue2score | 1200 |
| wrm_in_offset | 0 |
| wrm_in_scaling | 600 |
| wrm_target_offset | 0 |
| wrm_target_scaling | 600 |
| loss_pow_exp | 2.0 |

`score_drop_abs` はlossと独立して設定する。例えば4144なら−4143から4143までが対象。学習時に `skip_in_check` も有効なら王手局面も除外する。再開時には除外した局面を含む元ファイル上の位置を使う。grid_searchでは `--grid loss wrm` を指定する。
