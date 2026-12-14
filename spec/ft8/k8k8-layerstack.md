# k8k8 LayerStack

やねうら王の `k8k8` と同じ区分を使う。各玉の自陣が9段側になるよう後手玉を180度反転し、1九・9九を0、5九を1、5八を2、残りの9段を3、残りの8段を4、7段を5、4〜6段を6、1〜3段と玉なしを7とする。

`king_bucket = 8 * 手番側 + 非手番側`。手駒や進行度を組み合わせる場合は `(hand * 64 + king_bucket) * progress_count + progress` とする。`k8k8_progress8` は512 bucket。旧SFNNでも `k8k8` / `king8_by_king8` を他のLayerStack軸と組み合わせられる。

SFNNv20学習では `SFNNv20_halfkahm2_{1024,1536,2048,2304}_16_32_k8k8_progress8` を受け付ける。L1 pair factorizerは、手番側8・非手番側8・玉ペアと進行度512・進行度8の計536軸を使う。

`SFNNv20_halfkahm2_1024_16_32_k8k8_progress8_hand4` は2048 bucket。`pair` factorizerは玉軸16、手駒軸4、玉×手駒256、玉×進行度512、手駒×進行度32、進行度8の計828軸を使う。nn.binのbucket順はarch名のtoken順にかかわらず `(hand4 * 64 + k8k8) * 8 + progress8` である。

2026-12-14: 2048 bucketのpair合成・勾配・clipをGPU参照テストで確認。小型FTでFP32/FP16 optimizer状態のcheckpoint保存・再開を照合した。実教師・FT1024では32局面でepoch 1のQAT無効warmupを保存し、epoch 2のQAT有効に再開して再保存した。各checkpointのstate.binは約2.02 GB、nn.binは111,324,225 bytes。

RTX 4090、batch 65,536、39,976,960局面/sb、AdamW、QAT有効、同じ教師・検証65,536局面、4sbの速度試験では、4sb目の学習時間はall_optim=falseが27.6秒（qacc 0.5933165）、trueが28.1秒（qacc 0.5942274）。trueでは4sb目にFP16 optimizer momentの範囲超過107,644件があった。4sb用の短縮スケジュールであり本来のwarmupスケジュールとは異なる。各1回であり速度差の有意性や長期品質は未検証。

2048 bucketのpair共有勾配を4本の独立した累積に分割した。FT1024幅のGPU単体計測では、温まった状態の5回平均で変更前0.950 ms、変更後0.870 ms。各1回の計測で、学習全体の改善幅は未測定。加算順序が変わるため浮動小数点の丸めは変わりうる。
