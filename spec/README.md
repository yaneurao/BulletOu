# 調査・実験記録

このディレクトリには、実装調査、速度計測、学習実験の記録を保存する。各資料は作成時点のコード・設定に基づくため、過去の「未修正」「推奨」等を現在の状態とみなさず、本文の日付と後続の修正を確認する。仕様書本体は [docs/spec](../docs/spec/) にある。

## 実験ルール

- [学習実験のガイドライン](guidelines/experiment-guidelines.md) — 教師信号の混合比に関する指示。

## FT8・CYFと量子化

- [SFNNv20 Full Threat と SymDedup](ft8/sfnnv20-threat-symdedup.md) — 学習用arch、視点ごとの重複除去、エンジン側の差分更新。
- [Stockfish SFNNv20の実際の学習レシピ（2026-12-09）](ft8/stockfish-sfnnv20-training-recipe-20261209.md) — AdamW、学習率、warmup、epochと参照PR。
- [SFNNv20 Threat部分幅とfactorizerの設計](ft8/sfnnv20-partial-threat-design.md) — 入力行・共有重み・列対応と実装状況。
- [SFNN グループ別weight decay](ft8/stockfish-grouped-weight-decay.md)
- [FTの特徴グループ別学習率](ft8/stockfish-ft-learning-rates.md)

- [SFNN2 HalfKA_hm2 1024-16-32 仕様](ft8/sfnn2-halfkahm2-1024-16-32.md) — 構造、整数演算、nn.bin形式、照合例と検証方針。実装中。
- [SFNN2 FT定期clip比較（2026-12-08）](ft8/sfnn2-ft-clip-comparison-20261208.md) — 実教師32 sbのqacc・qlossと範囲超過の比較。
- [SFNNv20 QAT????FT cache????2026-12-14?](ft8/sfnnv20-float-ft-cache-speed-20261214.md)
- [SFNNv20 Threat512 k4k4 speed (2026-12-22)](ft8/sfnnv20-threat512-k4-speed-20261222.md)
- [SFNNv20 Threat512 k4k4 高速化実験（2026-12-24）](ft8/sfnnv20-threat512-k4-tuning-20261224.md)
- [SFNNv20 FT勾配サンプリングの比較（2026-12-24）](ft8/sfnnv20-ft-grad-keep-20261224.md)
- [SFNN2 FT backward speed (2026-12-08)](ft8/sfnn2-ft-backward-speed-20261208.md)
- [SFNN2 L1 backward speed (2026-12-08)](ft8/sfnn2-l1-backward-speed-20261208.md)
- [SFNN2 FT bias speed (2026-12-08)](ft8/sfnn2-ft-bias-speed-20261208.md)
- [SFNN2 L1 input-gradient speed (2026-12-08)](ft8/sfnn2-input-gradient-speed-20261208.md)
- [SFNN2 wide FT support and speed (2026-12-08)](ft8/sfnn2-wide-ft-speed-20261208.md)
- [SFNN2 paired FT forward speed (2026-12-08)](ft8/sfnn2-paired-ft-forward-speed-20261208.md)
- [SFNN2 four-unit FT forward speed (2026-12-08)](ft8/sfnn2-four-ft-forward-speed-20261208.md)
- [SFNN2 fused FT forward and transpose (2026-12-09)](ft8/sfnn2-fused-ft-transpose-speed-20261209.md)
- [SFNN2 Stockfish 2026 loss（実装途中）](ft8/sfnn2-stockfish-2026-loss.md)
- [旧SFNNのStockfish式初期化](ft8/sfnn-stockfish-2026-initialization.md)
- [k5k5 LayerStack](ft8/k5k5-layerstack.md)
- [k8k8 LayerStack](ft8/k8k8-layerstack.md)
- [SFNN2 loss reduction speed (2026-12-08)](ft8/sfnn2-loss-reduction-speed-20261208.md)
- [SFNN2 L1 split speed (2026-12-08)](ft8/sfnn2-l1-split-speed-20261208.md)
- [SFNN2 L1 four-way split speed (2026-12-08)](ft8/sfnn2-l1-four-way-speed-20261208.md)
- [SFNN2 L1 eight-way split speed (2026-12-08)](ft8/sfnn2-l1-eight-way-speed-20261208.md)
- [SFNN2 L1 input reuse speed (2026-12-08)](ft8/sfnn2-l1-input-reuse-speed-20261208.md)
- [SFNN2 CYF ThreatFull NEE CYF_EK 仕様](ft8/sfnn2-cyf-threatfull-nee-cyf-ek.md) — 入力行、nn.bin形式、参照学習の検証とやねうら王向け引き継ぎ。
- [StockfishとSFNN_FT8の構造比較・SFNN2検討](ft8/stockfish-sfnn2-architecture-comparison-20261207.md) — 入力、後段の接続、整数スケール、bucketの違いと導入候補。
- [StockfishのFT8・QAT・重みclip調査](ft8/stockfish-ft8-quantization-clip-20261207.md) — StockfishとBulletOuの量子化、QAT、実効重みclipの比較。
- [FT8の学習率倍率と飽和率](ft8/ft8-lr-saturation-20261206.md) — 精度を揃えたFT/L1/L2の倍率比較。
- [CYF・FT8の学習](ft8/cyf-ft8-training.md) — 対応アーキテクチャと学習経路。
- [CYF RAdamの学習・速度調査](ft8/cyf-radam-training-investigation.md) — RAdamでの学習と速度の確認。
- [FT1024 k21k21 Progress8の速度計測](ft8/cyf-1024-k21k21-40m-benchmark.md) — 40M局面相当のsuperbatchのベンチマーク。

## SGD・Momentum

- [SGD + Momentum学習実験](sgd/sgd-momentum-experiments-20261119.md) — 実験条件と精度の記録。
- [SGD学習の高速化・切り替え](sgd/sgd-speed-sb324-20261119.md) — 高速化とall_optim切り替えの調査。
- [SGD/QATおよびsnapshotのコード調査](sgd/sgd-code-audit-20261120.md) — コードとsnapshotの調査。
- [SGD学習中のacc/qacc乖離](sgd/sgd-qacc-acc-investigation-20261120.md) — 浮動小数点と量子化精度の差。
- [SGDの16 sb条件比較](sgd/sgd-16sb-search-20261121.md) — 16 sbのqacc・学習条件比較。
- [SGD/QATの追加調査](sgd/sgd-deep-audit-20261121.md) — 重み更新、勾配、量子化検証の調査。
- [qacc停滞とQAT経路の調査](sgd/sgd-qacc-audit-20261121.md) — 修正前の調査記録。
- [qacc停滞の追加調査とL1 QAT修正](sgd/sgd-qacc-experiments-20261121.md) — 後続の実験と修正。
- [実行中学習の静的調査](sgd/sgd-static-audit-20261121.md) — 静的調査と後続の修正・検証記録。
- [L1実効clipのSGD補償比較](sgd/sgd-l1-clip-experiment-20261122.md) — ゼロ開始の16 sb比較。
- [minicon4 SGD再開時のlrスケジュール](sgd/sgd-resume-schedule-20261127.md) — 再開後の学習率と比較条件。

## tatara調査

- [tatara v0.10.0以降の学習高速化](tatara/tatara-training-speed-20261228.md) — 追加オプションの条件、FT更新間隔、移植時の注意点。

- [checkpointと保存コスト](tatara/tatara-checkpoint-investigation-20261203.md) — tataraのcheckpointとBulletOuの保存時間。
- [FT gather prefetch](tatara/tatara-prefetch-investigation-20261203.md) — tataraのprefetchと速度調査。
