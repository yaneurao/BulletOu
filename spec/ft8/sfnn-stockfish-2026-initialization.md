# 旧SFNNのStockfish式初期化

旧SFNNを新規に学習するとき、設定に `"sfnn_init": "stockfish-2026"` を指定する。省略すると従来の初期化。checkpoint読み込み時には保存済み重みを使う。

参照元は [nnue-pytorch commit 4582ecc](https://github.com/official-stockfish/nnue-pytorch/tree/4582ecc6542b10e603db24b5c930abc2018e6271)。乱数系列は異なる。次の分布と共有方法を旧SFNNの形状に適用する。

- FT実特徴重みは特徴ブロックごとに `[-1/sqrt(N), 1/sqrt(N)]` の一様乱数。FT biasは全実特徴数による同じ式。FT仮想特徴はゼロ。
- L1、L2、出力の重みは各unitの入力数に対する `[-1/sqrt(fan_in), 1/sqrt(fan_in)]` の一様乱数。L1/L2 biasも同じ範囲の一様乱数、出力biasはゼロ。
- 各bucketは同じ初期重みとbiasを持つ。L1の共有・軸factorizerはゼロ。
- grouped L1やcommon+shard L1では、unitが実際に接続されている入力数をfan-inとする。

将棋とチェスでは入力特徴数や層構造が違うため、同じ式でも乱数幅の数値は一致しない。Stockfishに対応しない将棋固有特徴にも、その特徴ブロック自身の入力数を使う。

Glorotや別の初期化倍率との併用は拒否する。名前付き方式は `sfnn_init_bias`、`sfnn_init_ft_shared_zero`、`sfnn_init_l1_shared_zero` の値より上記の仕様を優先する。SFNN2はこの方式が既定であり、同じ `sfnn_init` を明示することもできる。
