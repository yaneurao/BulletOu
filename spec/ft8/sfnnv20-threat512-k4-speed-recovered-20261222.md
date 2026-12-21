# SFNNv20 Threat512・k4k4 学習速度の復元記録（2026-12-22）

[元のメモ](sfnnv20-threat512-k4-speed-20261222.md)の日本語の一部が `?` に置き換わっていたため、実験ログから条件と測定値を記録し直した。失われた文章は推測で補っていない。

archは `SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1536_16_64_k4k4`、Threat幅512、Threat factorizer有効、L1 pair factorizer、AdamW。GPUはGeForce RTX 4090、教師は `D:/sojoteam_datasets`。batch 65,536、1 sbは610 batchで39,976,960局面。表は各実験の **4 sb目**。検証局面は1024件であり、棋力を比較する実験ではない。作業時点でのログは `C:/shogi/tmp/k4-h64-*.log`。

## QAT有効時

| 経路・変更 | all_optim | train秒 | wall秒 | 局面/秒 |
|---|---|---:|---:|---:|
| 初期 | false | 143.5 | 162.7 | 278,553 |
| 初期 | true | 141.5 | 160.4 | 282,586 |
| active幅を詰める | false | 98.9 | 102.4 | 404,143 |
| active幅を詰める | true | 97.8 | 101.2 | 408,762 |
| index検査のAVX2化 | false | 79.2 | 82.4 | 504,668 |
| index検査のAVX2化 | true | 78.9 | 82.0 | 506,976 |
| index作業領域の再利用 | false | 75.7 | 78.8 | 528,125 |
| index作業領域の再利用 | true | 75.7 | 78.8 | 528,115 |
| compact入力stride対応 | false | 60.6 | 63.8 | 659,596 |
| compact入力stride対応 | true | 59.8 | 63.0 | 668,374 |
| 駒勾配のinverse gather | false | 51.8 | 54.1 | 771,757 |
| 駒勾配のinverse gather | true | 49.3 | 51.5 | 811,370 |
| 駒QAT重みキャッシュ | false | 47.3 | 50.5 | 844,386 |
| 駒QAT重みキャッシュ | true | 44.7 | 47.9 | 893,557 |
| 駒＋Threat QAT重みキャッシュ | false | 46.1 | 49.3 | 867,280 |
| 駒＋Threat QAT重みキャッシュ | true | 43.5 | 46.7 | 918,386 |

最後の`all_optim=true`では、4 sb目にFP16 optimizer momentの範囲超過が102,697件あった。

## warmup時

QAT無効、`all_optim=false`の4 sb目。条件が異なるため上のQAT有効時と直接比較しない。

| 実験ログ | train秒 | wall秒 | 局面/秒 |
|---|---:|---:|---:|
| warmup-validation | 101.0 | 114.4 | 395,866 |
| warmup-compact-validation | 102.6 | 111.8 | 389,596 |
| warmup-piece-gather | 53.9 | 61.1 | 741,810 |

## 後続調査

2026-12-22の合成入力（FT1536、Threat512、batch 65536、駒40・Threat40、入力stride 256、`all_optim=false`）では、index検証7.29 ms、compact化と転送9.38 msだった。合成入力の測定であり、実学習のボトルネックと断定できない。学習runnerは検証を1回実行し、その結果をforwardに渡しているため、検証の二重実行は確認されなかった。

教師準備側は、実際にはバッチごとの最大特徴数まで入力を詰めている。駒40・Threat40の合成入力をstride 80にした場合、変更前のindex検証は3.04 ms、転送は4.11 msだった。stride 256の測定を実学習の転送コストとみなしてはいけない。

AVX2の対応判定を局面ごとではなくバッチごとにする実験を実施。合成入力でのindex検証は変更前3.04 ms、変更後2.70 msだったが、QAT有効・`all_optim=false`の実学習の4 sb目はどちらもtrain 46.1秒だった。各1回の測定であり、小さな差の有無は判断できないため、この変更は採用しなかった。`all_optim=true`での実測は行っていない。

## QATキャッシュ生成の追加試作

FT1536、Threat512、batch 65536、駒40・Threat40の合成入力で、キャッシュ作成と両視点のforwardを測定した。既存コードは29.57 ms。特徴行単位でキャッシュを生成する試作は30.45 ms、indexとThreat factorizer位置の計算を32 bit化する試作は30.67 msだった。Threat幅512をコンパイル時に固定する試作は繰り返し測定で29.56、29.53、29.47 msだった。いずれも既存経路より明確に速くならず、採用していない。計算結果のGPUテストは通過したが、実学習4 sbでの比較は行っていない。

Threatの共有重み位置を事前計算したGPU上の表から読む試作も、同じ合成入力の繰り返し測定で29.98、30.04、29.54 msだった。GPUテストは通ったが、既存経路より明確に速くならなかったため採用していない。

Nsight Computeの合成入力プロファイルでは、Threatキャッシュ生成カーネルの所要時間は約0.78 ms、DRAM throughputは装置のピーク比84.38%。駒キャッシュ生成は約0.70 ms、DRAM throughputは95.21%だった。これらは各カーネル1回のプロファイル値であり、実学習4 sbの時間ではない。キャッシュ生成のさらなる改善には演算削減だけでなくメモリ転送量の削減が必要と考えられる。

同じ合成入力、FT1536、Threat512、`all_optim=false`の後方計算カーネルは約12.73 ms、DRAM throughputは88.90%だった。駒特徴はinverse gatherを使う一方、Threat特徴はatomic加算している。Threatもinverse gatherする案は今後の調査候補だが、Threat幅の列配置、FP16 gradient時の丸め・範囲超過数、factorizer勾配、両視点と保存・再開の整合性の確認が必要。実装・速度比較は未実施。

追加の合成測定で、駒40・Threat 0のbatch全体のbackwardは17.49 ms、駒0・Threat40では30.71 msだった。各1回、両視点・activation backward・shared gradient集約を含み、入力の構成が違うため単純な差分をThreat処理時間とはみなせない。教師局面による実学習の4 sb測定ではない。

## Threat勾配のinverse gather試作

Threat行も駒行と同じinverse indexを用いて集約する試作を実施。FT1536、Threat512、batch 65536、駒40・Threat40の合成入力ではbackwardが37.14 msから26.47 msになった。実データを用いた4 sb目の学習時間は次のとおりで、どちらの`all_optim`でも遅くなった。

| all_optim | 従来 | Threat gather試作 |
|---|---:|---:|
| false | 46.1秒 | 48.1秒 |
| true | 43.5秒 | 45.3秒 |

出現したThreat行のみ集めて処理する改良も試した。合成入力のbackwardは29.03 ms、実データの`all_optim=false`の4 sb目は63.4秒で、改善しなかった。`true`は測定していない。遅くなった支配的な原因は未特定であり、どちらの試作も採用しなかった。

試作の勾配テストでは、FT1024/1536/2048/2304、batch 1024のFP32/FP16について、重複特徴、NaN、FP16範囲超過数、factorizer勾配をscatter経路と照合した。FT1536、batch 65536でも照合し、加算順序の差を考慮した許容値で通過した。FP32の最大絶対差は約0.000017、FP16は約0.00000035だった。この合成検証は学習結果や棋力の同等性を保証するものではない。
