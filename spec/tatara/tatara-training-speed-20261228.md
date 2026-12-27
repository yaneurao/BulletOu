# tatara v0.10.0以降の学習高速化（2026-12-28）

[上流の比較範囲](https://github.com/SH11235/tatara/compare/v0.10.0...1804a84c3309e09e8d90b9c546a03d3d9a9d8765)は32コミット。v0.10.1以降は29コミット。
全件の件名と変更ファイルを確認し、条件付きのFT高速化を中心にソースを調査した。
下記の速度は[tataraの公開資料](https://github.com/SH11235/tatara/blob/1804a84/docs/training-speed.ja.md)の値。
BulletOuとの同条件比較には使えない。

## 条件をそろえて読む

RTX 3080 Ti、DenseConcat、16 bucket、FT1536、batch 65536、Threatなし。
全条件とも all-optim と dense QAT を有効にした累積比較。

| 追加条件 | 万局面/秒 |
|---|---:|
| 基準 | 262 |
| FT勾配保持率0.5と計算式を変えない高速化 | 370 |
| FT重みを3ステップごとに更新 | 478 |
| int8 clipとそれを前提とする高速化 | 543 |
| L1でFT勾配を使う局面を選ぶ | 594 |
| FT勾配をint8で集計、interleaved-tile使用 | 608 |

RTX 5090での別の比較では、保持率の指定、更新間隔3、int8 clipを前提として、
L1での選択はThreat幅512・全幅とも約6%改善。int8勾配集計の効果は全幅で約7%、
幅512で差が見られなかった。GPUや構成で差があるため、RTX 4090での実測が必要。

## 更新間隔の実装上の注意

- [#548](https://github.com/SH11235/tatara/pull/548)、[#564](https://github.com/SH11235/tatara/pull/564)。
  [ft_interval.rs](https://github.com/SH11235/tatara/blob/1804a84/bins/nnue_train/src/trainer_layerstack/ft_interval.rs) で
  `--ft-update-interval` は1、2、3、6。Ranger、FTのfactorizer、FT勾配間引き、FTの重みと出力のFP16、
  packed配置とfused foldを要求する。部分幅は8の倍数。freeze、PSQT、precision-steps、ft-pair-rowsと併用不可。
- 窓内はFTの重みとfactorizerを固定し、実特徴の勾配を加算する。FT biasと後段は毎ステップ更新する。
  窓が閉じるのは更新番号が間隔の倍数、RAdamの分母がまだ使えない初期、またはsb末尾。
  Lookaheadをまたがない。途中の更新を飛ばすだけでは同じ結果にならない。
- [CUDA側](https://github.com/SH11235/tatara/blob/1804a84/crates/cuda-native-runtime/kernels/native_kernels.cu)で
  kステップ分の勾配和をGとすると、一次モーメントは β1^k m + (1−β1^k)G/k、
  二次モーメントは β2^k v + (1−β2)G²。各勾配の二乗和を使う毎ステップ更新とは異なる。
  重みの更新量には別に一次モーメントの累積相当の係数を使う。
  グループごとに補正後lrの平均とdecay係数の積を取り、norm lossの列係数も積算する。
- BulletOuの現設定ではepoch 3〜13が候補。FT幅2304、Threat幅512、
  `ft_grad_keep=0.5`、`all_optim=true`、Ranger。両学習器でFP16の対象は異なる。
  tatara側の途中のFT重みclampは不可。BulletOuの `sfnn2_ft_clip_interval=610` は
  3の倍数ではなく、1sbの6104バッチも3で割り切れない。移植時はclip前とsb末尾にも
  端数を反映し、保存・再開時に未反映の勾配を残さないこと。BulletOuの間隔0はepoch末尾の扱いに注意。
  この機能は学習結果を変えるので自動で有効にしない。

## そのほかの変更の分類

| PR | 内容 |
|---|---|
| #542〜544 | 文書、全幅Threat対応、検証局面のメモリ使用量 |
| #545〜547 | GPU計算の融合、入力の変換、Threatの重複除去と説明 |
| #549〜552、#554 | テスト、待ち時間の記録、CI |
| #553、#555〜557 | 局面復号、王手マスク、読み出しと選別の並列化、特徴列挙 |
| #558〜560 | FT集計、高頻度行の行列積統合、Lookaheadの書き込み削減、L2容量による選択 |
| #561〜563 | 非同期保存、検証間隔、GPU待機時のCPU使用量削減 |
| #565 | FT活性値の1バイト保存 |
| #566 | L1の重みのグラム行列と出力勾配で抽選。L1出力64以下、FT出力FP16、保持率1未満。FT biasも抽選して補正する |
| #567 | 未出現行のモーメント減衰を遅延。単独の速度差は不明瞭 |
| #571 | 採用局面ごとに両視点の絶対値の最大でFT勾配をint8に量子化。FP32で加算。丸め誤差が増える |
| #572〜575 | FT初期bias、Threatなしへの拡張、互換性のある6経路の自動選択、文書更新 |
| #576 | int8展開、全幅時の連続読み出し、勾配集計等。[BulletOuの実測](../ft8/sfnnv20-threat-symdedup.md) |

`--gpu-fast-paths`（#574）だけでは更新間隔変更、L1抽選、int8勾配集計は有効にならない。
上流のperfブランチ4件（a3c211c、51caa80、d01791a、657f190）も確認した。
比較用の実装・モデル・容量見積もりであり、上記の学習速度には含めていない。


## BulletOuでの更新間隔の実測（90d2dd3d）

RTX 4090、SFNNv20_halfkahm2_ThreatFullSD_2304_16_64_k4k4、Threat幅512、駒とThreatのfactorizer有効、L1 pair。
Ranger、WRM、One Cycle、norm loss 0.0001、FT clip周期610、FT int8 clamp有効。
初期状態からQAT有効、ft_grad_keep=0.5。教師split_053.bin、1sbは610×65,536局面。
同一release版で各条件1回。wall・train（秒）、速度、検証指標は4sb目のみ。右端は4sbのFTモーメントのFP16クリップ件数の合計。

| all_optim | 間隔 | wall | train | 局面/秒 | acc | loss | qacc | qloss | クリップ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| true | 1 | 13.5 | 13.4 | 2,972,923 | 0.5878767 | 0.11192164 | 0.5904717 | 0.11188576 | 4267 |
| true | 2 | 11.4 | 11.4 | 3,502,630 | 0.5879603 | 0.11196417 | 0.5897233 | 0.11215271 | 5771 |
| true | 3 | 10.4 | 10.4 | 3,849,721 | 0.5854237 | 0.11215311 | 0.5887444 | 0.11212375 | 9764 |
| true | 6 | 10.1 | 10.0 | 3,990,040 | 0.5799825 | 0.11266945 | 0.5820159 | 0.11281766 | 309341 |
| false | 1 | 15.5 | 15.5 | 2,587,374 | 0.5881655 | 0.11191306 | 0.5903651 | 0.11197407 | 0 |
| false | 2 | 13.0 | 13.0 | 3,074,148 | 0.5881667 | 0.11204357 | 0.5896785 | 0.11219467 | 0 |
| false | 3 | 12.2 | 12.2 | 3,279,647 | 0.5846729 | 0.11217231 | 0.5884865 | 0.11206578 | 0 |
| false | 6 | 11.4 | 11.4 | 3,515,176 | 0.5813763 | 0.11236368 | 0.5837926 | 0.11258271 | 0 |

間隔2は両モードで約18〜19%高速化し、qacc差は約−0.07ポイント。間隔6は初期のqacc低下とFP16クリップが目立つ。
本番のepoch 3から切り替えた場合の精度と長期収束は未確認。既定値は1のまま。
[設定例](../../docs/ja/advanced/sfnn-factorizer.md#ft重みの更新間隔)を参照。

別途1sbを11バッチ、clip周期を8としてepoch 1を間隔3で2sb学習し、保存後に別プロセスで再開。
epoch 2は間隔1、ft_grad_keep=1.0に切り替えて2sb学習し、両epochのnn.bin出力を確認した。

## RTX 4090でのtataraとの比較（2026-12-28）

BulletOu 90d2dd3d と [tatara 82007f7](https://github.com/SH11235/tatara/commit/82007f7a72508a180ed777deeb9970dc7bd76fd1)。
後者は #582 と #583 を含む。WindowsのCUDA 13.1でリンクするため、一時コピーだけでcuda.libをstatic指定した。
同じGPUで個別に実行。上表と同じ教師ファイルとバッチ構成で各条件の4sb目のみを使い、BulletOuのwallとtataraのsb時間を比較。
tataraは5sbを指定し、4sbのログ出力後に試験プロセスを終了。全行で4sb目のloader_waitは0.01秒。

- 共通条件はFT2304、ThreatFullSD幅512、16-64、16 bucket、Ranger、One Cycle、WRM、王手除外、score_drop_abs 4144、FTとdenseのQAT有効、ft_grad_keep 0.5。
- tataraはhalfka-hm-merged、dense-concat、full-symdedup、threat-square-factorize、gpu-fast-paths。玉は自陣最深部から1〜9と数え、指定値以上で区切るため、ownking:2/3/7+oppking:2/3/7がk4k4と同じ分割。bucket番号の順は異なる。
- FT倍率はBulletOu 256、tatara 255。FP16を使う対象、初期化、後段の計算も異なる。学習結果や棋力の比較には使わない。1条件1回なので小差の再現性は未確認。
- tataraはFTの重みをsb末尾にclamp（interval 0）。BulletOuは610ステップ周期でこの試験では同じ境界。両方とも下表のall_optim=trueでは順伝播時のft_i8_clampも有効。

| 更新間隔 | BulletOu wall（秒） | tatara sb（秒） | tatara 局面/秒 |
|---|---:|---:|---:|
| 1 | 13.5 | 13.8 | 2,906,977 |
| 2 | 11.4 | 11.4 | 3,501,088 |
| 3 | 10.4 | 10.6 | 3,767,444 |
| 6 | 10.1 | 9.6 | 4,151,043 |

### tataraの追加オプション（上から累積）

| 追加設定 | 更新間隔 | sb（秒） | 局面/秒 |
|---|---:|---:|---:|
| --gpu-fast-paths まで | 3 | 10.6 | 3,767,444 |
| --ft-u8-activation | 3 | 10.2 | 3,926,235 |
| --ft-grad-keep-from-l1 | 3 | 9.8 | 4,061,789 |
| TATARA_PARTIAL_GATHER=interleaved-tile | 3 | 9.1 | 4,391,144 |
| --ft-grad-gather-i8 | 3 | 9.0 | 4,436,179 |
| 上記すべてで更新間隔を6に変更 | 6 | 8.0 | 4,983,363 |

このGPUでの自動選択はRow。int8集計には両視点をまとめる設定が必要。
まず両視点の読み出しを共通化する候補を検証する。加算順序による丸め差も確認する。
L1からの選別やint8集計は学習が変わるため個別に評価する。

### all_optim=false

tataraはFTのFP16を無効にするとft_i8_clampが使えず、更新間隔も1に限られる。
両者とも順伝播のft_i8_clampを外し、更新間隔1で測るとBulletOuが32.6秒（1,225,179局面/秒）、tataraが28.1秒（1,425,069局面/秒）。
BulletOuではこの場合もft_i8_clampを有効にでき、上表の15.5秒になる。clampの有無で計算が変わる点に注意。
