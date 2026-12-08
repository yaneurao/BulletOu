# SFNN2 FT forwardと転置の統合（2026-12-09）

FTのfake quantizationを伴うforwardと、後段の入力用転置を1つのCUDAカーネルにまとめた。FTのbackward用キャッシュは従来どおり局面ごとの順序で保存する。転置済み出力は共有メモリを使って書き出す。対象は転置を使うSFNN2経路で、従来経路は `BULLETOU_SFNN2_FT_FUSED_TRANSPOSE_REFERENCE=1` で選択できる。

## 速度

同一バイナリで従来経路と統合経路を切り替え、実教師データ、RAdam、lambda=1、batch 65536、39,976,960局面/sbで測定。表は4 sb目のtrain時間で、各1回の計測。

| FT幅 | all_optim | 従来 | 統合 |
|---:|:---:|---:|---:|
| 1024 | true | 17.5秒 | 16.7秒 |
| 1536 | false | 24.4秒 | 23.4秒 |
| 2048 | true | 26.3秒 | 25.5秒 |
| 2304 | false | 33.3秒 | 32.7秒 |

各ケースのacc/qaccは4 sb目まで上昇した。実行間で教師局面の順序等に差があるため、この短時間の計測から学習品質の優劣は判断できない。CYFの長時間速度は未計測。

## 正しさの確認

各FT幅、端数batch、factorizerの有無、無効な入力や非有限値、CYF追加特徴について、出力とbackward用キャッシュを従来経路と比較した。また、FP32/FP16 optimizerについて2更新後の重みとoptimizer状態を従来経路と比較した。

releaseビルドとSFNN2関連テスト53件が成功。FT1024・1536・2048・2304のそれぞれで、all_optimのtrue/false両方について、通常設定の統合経路による実教師データ1 batchの学習も正常終了した。
