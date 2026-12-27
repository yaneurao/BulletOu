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
