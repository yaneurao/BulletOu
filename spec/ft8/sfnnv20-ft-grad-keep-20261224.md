# SFNNv20 FT勾配サンプリングの検証（2026-12-24）

tataraの`ft-grad-keep`に倣い、局面ごとのFT勾配ノルムに応じた確率で重み勾配を抽出し、採用確率の逆数で補正する。FT biasと後段は全局面を使う。既定値は1.0。

RTX 4090、`SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1536_16_64_k4k4`、Threat幅512、Threat factorizerあり、AdamW、batch 65536、1sb 39,976,960局面。教師は`D:/sojoteam_datasets`、検証は65,536局面、seed 1。各条件はゼロから4sb、速度は4sb目のみを記載する。falseではQAT無効、trueではQAT有効。同じall_optim内で比較する。

| all_optim | ft_grad_keep | 4sb wall | 4sb train | acc | qacc | FP16 moment超過数（4sb） |
|---|---:|---:|---:|---:|---:|---:|
| false | 1.0 | 35.5秒 | 34.0秒 | 0.6206563 | 0.6199149 | 対象外 |
| false | 0.5 | 34.3秒 | 32.5秒 | 0.6207691 | 0.6208175 | 対象外 |
| true | 1.0 | 34.7秒 | 28.4秒 | 0.6191574 | 0.6205757 | 97,105 |
| true | 0.5 | 34.6秒 | 28.3秒 | 0.6212365 | 0.6204145 | 83,550 |

この測定での高速化はfalseのtrainで約4.4%、trueでは約0.4%にとどまった。初期の4sb・1回ずつの比較であり、長期の棋力や学習品質を判断するものではない。FP16 momentの超過は間引きなしでも発生しており、この比較だけでサンプリングとの因果関係は判断できない。

CUDA単体テストでは、ノルムに応じた採用確率、確率補正、FT bias、駒・Threat・EK・factorizerの勾配、およびoptimizer状態復元後の抽選を確認した。別の統合テストでは、FT1024・Threat幅32、`ft_grad_keep=0.5`でcheckpointと`nn.bin`を保存して再開し、連続実行時のlossと比較した。
