# FTの特徴グループ別学習率

`ft_bucket_lr_mult`（既定0.25）は玉bucket付き入力特徴のFT重み、`threat_lr_mult`（既定0.5）はThreatFullのFT重みに、それぞれ基準学習率に対する倍率を適用する。FT factorizerの共有重み、CYF_EKおよびFT biasは基準学習率を用いる。L1/L2の学習率は基準学習率である。

例: 基準学習率0.0008なら、玉bucket付き重みは0.0002、ThreatFullは0.0004、共有重みとbiasは0.0008。ThreatFullを含まないarchではその倍率は使われない。通常のHalfKA_hm2の固有特徴は73,305行。CYF ThreatFullではその後にThreatFull 216,720行、CYF_EK 1,296行、factorizer共有1,629行が続く。

更新時にoptimizerの学習率自体へ倍率を適用する。Adam/RAdamでは勾配を倍率で単純に縮小すると同じ結果にならないため、同じFT配列をグループごとに更新し、optimizerのmomentは個別の要素を維持する。FP32およびFP16 momentに対応する。

従来の`sfnn_ft_lr_mult`、`sfnn_l1_lr_mult`、`sfnn_l2_lr_mult`は設定から削除する。旧設定は明示的にエラーとなる。変更後の設定は以前のFT全体の一律0.5倍と同一ではなく、共有重みとbiasが基準lrになる。

SGD + momentumでは、グループ別momentumのepoch境界・凍結中の再基底が未実装のため、倍率0とepoch途中の倍率変更は受け付けない。SGDのoptimizer stateを引き継いで再開する際も、保存時と同じ倍率を維持すること。
