# k8k8 LayerStack

やねうら王の `k8k8` と同じ区分を使う。各玉の自陣が9段側になるよう後手玉を180度反転し、1九・9九を0、5九を1、5八を2、残りの9段を3、残りの8段を4、7段を5、4〜6段を6、1〜3段と玉なしを7とする。

`king_bucket = 8 * 手番側 + 非手番側`。手駒や進行度を組み合わせる場合は `(hand * 64 + king_bucket) * progress_count + progress` とする。`k8k8_progress8` は512 bucket。旧SFNNでも `k8k8` / `king8_by_king8` を他のLayerStack軸と組み合わせられる。

SFNNv20学習では `SFNNv20_halfkahm2_{1024,1536,2048,2304}_16_32_k8k8_progress8` を受け付ける。L1 pair factorizerは、手番側8・非手番側8・玉ペアと進行度512・進行度8の計536軸を使う。
