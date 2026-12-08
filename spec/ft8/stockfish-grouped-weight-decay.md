# SFNN グループ別 weight decay

設定項目は Stockfish nnue-pytorch と同名で、既定値は以下のとおり。

| 設定 | 既定値 | 対象 |
|---|---:|---|
| `ft_weight_decay` | 0.02 | FTの通常の入力特徴（ThreatFull・CYF_EKを含む） |
| `virtual_ft_weight_decay` | 0.02 | FT factorizerの共有特徴 |
| `dense_weight_decay` | 0.0 | L1以降のbucket固有重み |
| `factorized_weight_decay` | 0.00004 | L1以降のfactorizer共有重み・軸重み |

これらの4項目はbiasに適用しない。旧SFNNの`sfnn_factorizer_residual_decay`は別の既存設定である。`optimizer_weight_decay`は廃止し、指定が残る場合はエラーにする。4項目はepoch別設定にも対応する。SFNN2のAdamWでは各グループに対して `weight *= 1 - lr * decay` の縮小が行われ、FTのlr倍率も適用される。グループ別weight decayは、SGD・RAdam・Rangerでも `weight *= 1 - lr * decay` となるようoptimizerの内部係数を補正する。

旧SFNNのcentering実験を使う場合は、4項目すべてを0にする。既存学習から再開する場合、4項目の値が新しい更新に適用される。

RangerのLookaheadが働く更新では、この縮小の後にslow weightsとの補間が入るため、最終的な重みの変化量が縮小量だけで決まるわけではない。
