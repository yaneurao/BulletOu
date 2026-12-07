# SFNN2_halfkahm2_1024_16_32_k3k3_progress8 実装仕様

状態: **実装中・未検証**。この文書の整数演算とファイル形式を両実装の共通仕様とする。既存SFNN_FT8とは互換ではない。実装済み・利用可能を意味しない。

BulletOu側には[独立したnn.bin読書き](../../crates/bulletou_lib/src/sfnn2_file.rs)、[整数参照計算](../../crates/bulletou_lib/src/sfnn2_reference.rs)、[参照ランナー](../../crates/cuda_cpp/src/sfnn2_runner.rs)がある。参照ランナー単体の小規模RAdam学習・QAT・ディスク保存・復元テストは成功したが、既存CLI・本番checkpoint・自動書き出しへの接続と、やねうら王との相互検証は未完了。FT factorizer付き参照ランナーの更新・clip・書き出しを小規模に確認したが、本番の学習経路やcheckpointへの接続は未完了。

独立した `sfnn2-reference` サブコマンドで実教師の少数バッチを試せる。これはFT/L1 factorizer・QAT・RAdam・lambda=1.0の固定条件で、progress.binを明示する参照実行である。`--checkpoint-out` で参照checkpoint、さらに `--nn-bin-out` でnn.binを新規保存できる。途中保存ではFTをclipせずcheckpointを先に保存し、nn.bin書き出し時に限りFTのコピーをclipし、学習中の重みは変更しない。出力済みファイルは上書きしない。`--resume-from` はこのコマンド専用のcheckpointを、同じ教師一覧・progress.bin・batchサイズ・lr・seedで再開する。入力照合には教師ファイルの正規化パス・サイズ・更新時刻とprogress.bin内容のハッシュを用いる。教師ファイル内容全体の同一性を保証するものではない。入力識別情報のない古い参照checkpointは再開を拒否する。参照checkpointのepoch・superbatchは固定の仮値で、通常の学習継続には使用できない。all_optimには未対応。通常の設定ファイルとgrid searchは後述の限定条件で利用できる。指定archは本仕様の構成と、別仕様の [CYF_ThreatFull_NEE_CYF_EK構成](sfnn2-cyf-threatfull-nee-cyf-ek.md) を受け付ける。実教師の異なる2バッチで起動と更新を確認したが、バッチごとのlossを直接比較して学習の良否は判定できない。

`--test-teacher` と `--test-positions` で、検証教師の固定先頭局面を使った検証ができる。既定は実行終了時のみで、`--validation-every N` を指定すると累積N stepごとと実行終了時に検証する。`--checkpoint-every N --checkpoint-dir DIR` は累積N stepごとに `DIR/stepNNNNNNNNNNNN.state` を新規保存する。同時に検証する場合はcheckpointを先に保存する。最終stepに `--checkpoint-out` も指定された場合は、同じstepの定期checkpointの代わりにそのパスへ保存する。既存ファイルや一時ファイルとの衝突は学習前に拒否する。実教師でstep 2保存後にstep 3へ再開する試験を行った。

acc/qaccは引き分けを除く勝敗と予測符号の一致率で、qaccは既定FV_SCALE=16の整数評価値への変換後に符号を判定する。loss/qlossは全局面に対するBCEで、教師値は `sigmoid(score/400)`、モデル値はそれぞれ浮動小数点・量子化raw出力を使う。WRMなど別の条件で計算された従来のlossとの直接比較はできない。端数バッチを含む実検証データ17局面で経路を確認したが、少数局面の結果は学習の良否を示さない。

2026-12-07追記: 実教師データを既存のHalfKA_hm2バッチ作成器で読み、実際のprogress.binでk3k3×progress8のbucketを生成して、参照ランナーへ渡す独立試験を実施した。16局面の同一バッチをRAdamで16回繰り返したlossは0.713171→0.7099596。これは単一バッチを使った経路確認であり、16 sbの学習・汎化・実用速度の確認ではない。試験は[参照テスト](../../examples/tests/sfnn2_teacher_reference.rs)で環境変数の教師・progress指定が必要。本番学習フォルダの書き換えはしていない。

同じ16局面についてQATを有効にした参照ランナーでも16回更新し、lossは0.7510132→0.7506888。FTとL1のfactorizerを有効にした試験では、異なる初期値で0.8216203→0.82052714。各試験で更新後の重みを一時的なファイルに書き出して読み戻し、16局面すべてについて整数参照出力とGPU出力の一致を確認した。これは同一局面の反復試験であり、学習の収束や精度を保証するものではない。

教師の再開位置について、シャッフル無効・同一教師の実データ16局面を読み、位置情報を参照checkpointに保存して復元した後、次の16局面の特徴・bucket・教師値が連続読み込みと一致することを確認した。さらにFT1024・72 bucket・FT/L1 factorizer付き参照モデルとoptimizer状態全体（checkpoint約1.25GB）を保存・復元し、同じ次バッチで更新した後の量子化出力が連続実行と一致した。これは参照ランナー単体の検証であり、本番学習のresumeを確認したものではない。位置情報だけでは教師の同一性やシャッフルバッファを保証できず、本番接続前に対応が必要。

新規モデル用の[参照初期化](../../crates/bulletou_lib/src/sfnn2_init.rs)はStockfish学習器の分布とbucket間の初期値共有に寄せている。FT実特徴は一様乱数±1/√73305、FT仮想行は0、FT biasは同じ範囲の乱数。L1/L2/出力の重みは入力数をfan-inとした一様乱数で、最初のbucketの値を全bucketへ複製する。L1共通factorizerと出力biasは0。乱数系列はPyTorchと異なる。実教師16局面の反復16回更新ではloss 0.6882073→0.6876436となり、その後の参照checkpoint復元と整数出力の一致も確認した。十分な学習・検証を意味する結果ではない。

### Stockfishに寄せた学習中のclip

[nnue-pytorch 4582ecc6](https://github.com/official-stockfish/nnue-pytorch/tree/4582ecc6542b10e603db24b5c930abc2018e6271)の[clip設定](https://github.com/official-stockfish/nnue-pytorch/blob/4582ecc6542b10e603db24b5c930abc2018e6271/model/quantize.py)、[実行タイミング](https://github.com/official-stockfish/nnue-pytorch/blob/4582ecc6542b10e603db24b5c930abc2018e6271/trainer/callbacks.py)、[FT factorizerの処理](https://github.com/official-stockfish/nnue-pytorch/blob/4582ecc6542b10e603db24b5c930abc2018e6271/model/modules/features/k32h3.py)を参照する。SFNN2参照ランナーではQATの有無によらず後段重みを各更新後にL1=±127/128、L2=±127/64、出力層=±127/128へclipし、biasはこのclipの対象にしない。L1 factorizer有効時は共通重みを含む実効重みをclipし、共通重みは変更しない。FTは呼び出し元が `clip_ft` を明示実行し、実効重み `physical + alpha * virtual` を±127/256へclipしてphysicalへ戻す。virtual行とoptimizer状態は変更しない。Stockfishの既定はFTをepoch終了時にclipし、設定で一定step間隔に変更可能だが、SFNN2ではこのスケジュールの本番経路への接続は未実装。FT・L1 factorizerの参照checkpointへの保存・復元は小規模試験済みで、FTの構成・係数が一致しなければ復元を拒否する。本番学習・resumeへの接続は未実装。参照QATは整数推論を模擬するものであり、範囲外重みのfake quantizationなどStockfish学習器と完全に同じではない。

## 対象

- HalfKA_hm2、FT幅1024、L1出力16、L2出力32、出力1。
- k3k3×progress8の72 bucket。局面側のbucket計算とprogress.binは既存SFNNと同じ。
- FT重みint8、FT bias・累積int16、後段重みint8、bias int32。FTやL1のfactorizerは学習時に合成する。
- やねうら王は別途対応する。SFNN_FT8のnn.binとcheckpointをSFNN2として読み込まない。

## 数学的な後段

FT変換後の1024要素を `x`、bucketを `b` とする。全結合のbiasを含め、次の順に計算する。`C` はCReLU、`S` はSFNNにおける二乗活性化を示す。各活性化の整数化方法は後述。

```text
h1 = W1[b] x + bias1[b]                    # 16
a1 = concat(S(h1), C(h1))                  # 32、16出力すべてを使用
h2 = W2[b] a1 + bias2[b]                   # 32
a2 = concat(S(h2), C(h2))                  # 64
y  = W3[b] concat(a1, a2) + bias3[b]       # 1
   + h1[14] - h1[15]                       # 活性化前の値
```

`W1` は16×1024、`W2` は32×32、`W3` は1×96。各重みはbucketごとに独立した実効値。L1の末尾2要素は通常経路でも使用し、shortcutのための追加出力は設けない。逆伝播ではL1にL2経由、出力層への直接接続、shortcutの3つの勾配を合算する。L2のCReLU・二乗の両方からも勾配を合算する。

## 量子化・整数演算の目標

Stockfishの[本体](https://github.com/official-stockfish/Stockfish/blob/4b89b17c5e566a946af4cb00b3ab149313214cc8/src/nnue/nnue_architecture.h)と[学習器](https://github.com/official-stockfish/nnue-pytorch/blob/4582ecc6542b10e603db24b5c930abc2018e6271/model/quantize.py)に合わせ、実効重みの倍率はFT=256、L1=128、L2=64、出力層=128。FT bias=256、L1 bias=16384、L2 bias=8192、出力層bias=16384。FTは0〜255にclampした前後半の積を512で除算。L1とL2のCReLUはそれぞれ7bit・6bit右シフトし0〜127にclamp。二乗活性化はそれぞれ二乗後に21bit・19bit右シフトして上限127にclampする。出力層の入力順は `S(h1), C(h1), S(h2), C(h2)`。

最終raw整数は出力層の整数積和に `h1[14]-h1[15]` を加えたもの。raw尺度は16384を浮動小数点値1とする。以下に整数演算とファイル形式を定める。

## やねうら王での読み込み確認（2026-12-07）

やねうら王 76753689 を指定arch・AVX2でビルドし、BulletOuの sfnn2-reference でRAdam・batch 1024を128ミニバッチ学習したnn.bin（76,341,113 bytes）とprogress.binを読み込ませた。isready は readyok を返し、初期局面と 7g7f 3c3d 後の局面を評価できた。

同一のnn.binとprogress.binについて、検証教師の先頭4,096局面から31局面おきに128局面を選び、BulletOuの整数参照計算とやねうら王のevalコマンドの手番側・internal unitsを比較した。evalが値を返した115局面はすべて一致し、王手中でevalが値を返さない13局面は対象外。128局面には15種類のbucketが含まれていた。通常CLIで学習し、epoch 2へ再開して保存したnn.binについても、同じ128局面で115/115一致した。全bucket・全局面での一致を保証するものではない。

固定検証1024局面ではstep 32のacc 48.2422%、qacc 50.1953%、loss 0.69462788、qloss 0.69388159から、step 128のacc 57.3242%、qacc 57.6172%、loss 0.71593656、qloss 0.71572676となった。精度は上がったがlossは悪化しており、通常規模の収束は未検証。128はミニバッチ数であり、superbatch数ではない。

教師読み込みはbuffer_mb、threads、loader_threads、batch_queue_sizeを反映する。checkpoint再開時の順序を保証できるまで教師shuffleは拒否する。圧縮教師のqueue深度2以上も再開位置の検証が済むまで拒否する。通常の設定ファイル・grid searchは限定条件で対応した。all_optimと高速な更新経路は未対応。スケジュールのbatch位置検索は二分探索とし、epoch設定の再解析をepoch切替時に限定する。学習全体の速度改善幅は未計測。

通常CLIのSFNN2学習は、cuda-cpp、RAdam、BCE、lambda=1、QAT有効、FT factorizer有効、L1 shared factorizer、batches_per_update=1、教師shuffle無効に限定する。設定ファイル内の未対応キーはfalseやnullでも拒否する。初期状態の移行、SGD、all_optim、BN、revive、GPTQ、圧縮教師の先読み、workerは未対応。再開には`--resume`を明示し、既存の出力先へ新規学習を上書きしない。通常CLIとgrid searchのrelease版で、実教師を使った短い保存・次epochへの再開を確認した。

通常CLIの最小設定例（パスは使用環境に合わせて変更する）:

```json
{
  "backend": "cuda-cpp",
  "arch": "SFNN2_halfkahm2_1024_16_32_k3k3_progress8",
  "teacher": "D:/teacher",
  "test_teacher": "D:/test.hcpe",
  "sfnn_progress_bin": "D:/progress.bin",
  "output": "D:/snapshots/sfnn2-test",
  "optimizer": "radam",
  "loss_bce_with_logits": true,
  "wrm_in_offset": 0,
  "lambda": 1.0,
  "teacher_shuffle_buffer_sbs": 0,
  "batch_size": 65536,
  "positions_per_superbatch": 40000000,
  "superbatches": 1296,
  "max_epochs": 2,
  "save_rate": 324,
  "validation_rate": 1,
  "quantized_validation_rate": 1,
  "lr": 0.0008,
  "lr_min": 0.00005
}
```

`bulletou.exe --settings-file 設定ファイル`で開始し、再開時は`--resume`を追加する。未対応キーは学習前にエラーになるため、従来SFNN用設定をそのまま流用せず、必要な対応を確認する。QATとSFNN2固有のclipは常に有効で、従来SFNNのQAT個別指定は受け付けない。

RTX 4090で通常CLIから実教師を使った4sb試験（batch 65,536、39,976,960局面/sb、RAdam、固定lr 0.0008、FT lr倍率0.5、lambda=1、教師shuffleなし、検証1,024局面）の結果。BCE教師targetのoffsetは既定の270、scaleは380、予測側は600/340。これはoffset=0の設定との比較ではない。各行はそのsb時点の検証値。

| sb | train秒 | acc | qacc | loss | qloss |
|---:|---:|---:|---:|---:|---:|
| 1 | 91.7 | 0.589844 | 0.593750 | 0.71006768 | 0.70588713 |
| 2 | 91.8 | 0.611328 | 0.608398 | 0.72337528 | 0.71613196 |
| 3 | 91.9 | 0.605469 | 0.619141 | 0.71909076 | 0.70780344 |
| 4 | 91.9 | 0.615234 | 0.628906 | 0.73956680 | 0.72413267 |

acc/qaccは上昇したが、4sb目のloss/qlossは1sb目より高い。検証1,024局面の短い試験であり、収束や通常規模の学習成功は未確認。学習速度とlossの動きは引き続き調査する。

同じ学習条件で教師targetのoffsetを0にし、検証を先頭65,536局面に増やした試験:

| sb | train秒 | acc | qacc | loss | qloss |
|---:|---:|---:|---:|---:|---:|
| 1 | 91.5 | 0.583249 | 0.583902 | 0.73031169 | 0.72671368 |
| 2 | 91.6 | 0.586824 | 0.586871 | 0.74044620 | 0.72857634 |
| 3 | 91.6 | 0.596244 | 0.597006 | 0.75370227 | 0.73181105 |
| 4 | 91.6 | 0.604545 | 0.603737 | 0.75080776 | 0.72924571 |

4sb目のlossとqlossは1sb目より高く、原因は未特定。QATを無効にした小型モデルでは、BCE更新のFT・L1・L2・出力層とL1共有factorizerについて、RAdamの初回更新と数値微分が一致した。QATのFT・denseの既存境界／勾配テストも通るが、これらは実規模学習のloss上昇を説明するものではない。

`--verbose`時の`loss-diagnostics`は検証局面上の教師確率の平均エントロピー、float/量子化BCEからそのエントロピーを引いた平均超過loss、予測logitの平均絶対値、量子化予測確率と教師確率の平均絶対差を表示する。超過lossは教師確率分布に対する平均KL divergenceに相当する。これらは原因を調べる指標であり、勾配の正しさや棋力を単独で保証するものではない。

同じoffset=0、検証65,536局面の条件を診断付きで再実行した結果（教師エントロピーは全sbで0.26894392）:

| sb | qacc | qloss | 超過qloss | 量子化logit絶対値の平均 | 量子化予測確率と教師確率の平均絶対差 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.583840 | 0.72550313 | 0.45655921 | 1.025563 | 0.331790 |
| 2 | 0.587182 | 0.72919400 | 0.46025008 | 1.089875 | 0.327855 |
| 3 | 0.596089 | 0.73191958 | 0.46297567 | 1.190822 | 0.321354 |
| 4 | 0.605354 | 0.72775028 | 0.45880636 | 1.258959 | 0.316361 |

平均絶対差は減った一方で超過qlossは1sb目より高い。平均値だけではどの局面が悪化に寄与したか、また勾配や量子化に問題がないかは判定できない。追加の`loss-diagnostics-sign`は、教師確率が0.5でない局面について、教師と量子化予測の符号が一致／不一致の件数と各平均qlossを表示し、寄与を調べるために設けた。

同条件の別実行で、教師確率と量子化予測の符号別に測った結果。検証65,536局面中、教師確率が0.5でないものは65,481局面。不一致寄与は不一致件数×その平均loss÷65,536である。

| sb | 不一致件数 | 不一致群の平均qloss | 一致群の平均qloss | 不一致群の全体qlossへの寄与 | qloss全体 |
|---:|---:|---:|---:|---:|---:|
| 1 | 26,365 | 1.151009 | 0.439645 | 0.463049 | 0.72616381 |
| 2 | 25,760 | 1.180095 | 0.434391 | 0.463856 | 0.72785411 |
| 3 | 25,037 | 1.228971 | 0.423168 | 0.469509 | 0.73141789 |
| 4 | 24,626 | 1.246892 | 0.416244 | 0.468536 | 0.72878574 |

符号不一致の件数は減ったが、その群の平均lossは増え、件数を考慮した全体への寄与も増えた。これは悪化の寄与先を示すが、量子化や勾配など、その原因を特定する結果ではない。

共有L1勾配のatomic加算を完全warp単位で集約する変更を、上記と同じ条件・RTX 4090で比較した。部分warpや不正bucketが混ざるwarpは従来の加算を使用する。各行はそのsbの値で、速度は平均ではなく各sbのtrain時間。

| sb | 変更前 train秒 | 変更後 train秒 | 変更前 qacc | 変更後 qacc | 変更前 qloss | 変更後 qloss |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 91.2 | 73.8 | 0.583063 | 0.583980 | 0.72616381 | 0.72623033 |
| 2 | 91.3 | 73.8 | 0.586964 | 0.586545 | 0.72785411 | 0.72854242 |
| 3 | 91.3 | 73.8 | 0.597535 | 0.595856 | 0.73141789 | 0.73278973 |
| 4 | 91.4 | 73.8 | 0.605012 | 0.603457 | 0.72878574 | 0.72791187 |

4sb目の時間は約19.3%短縮、局面処理速度は約1.24倍。加算順序が変わるため学習値は完全一致しない。この短い比較は品質同等性を保証せず、loss上昇も解消していない。QATあり／なし、31〜129局面、部分warpや不正bucketを含む共有勾配照合と、32局面batchでの実教師checkpoint保存・再開を確認した。

さらに、同じwarp内で同じbucketを使う局面のL1 residual勾配を集約する変更を、同じ教師・設定で比較した。bucketが異なる局面は別々に集約し、対応しないGPUでは従来の加算を使う。検証65,536局面、1sbは39,976,960局面。

| sb | 集約前 train秒 | 集約後 train秒 | 集約前 qacc | 集約後 qacc | 集約前 qloss | 集約後 qloss |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 73.8 | 67.4 | 0.583980 | 0.583762 | 0.72623033 | 0.72595505 |
| 2 | 73.8 | 67.4 | 0.586545 | 0.585798 | 0.72854242 | 0.72927309 |
| 3 | 73.8 | 67.5 | 0.595856 | 0.597737 | 0.73278973 | 0.73093765 |
| 4 | 73.8 | 67.5 | 0.603457 | 0.602960 | 0.72791187 | 0.72914231 |

4sb目のtrain時間は約8.5%短縮、処理速度は約1.09倍。atomic加算の順序が変わるため学習結果は完全一致しない。この短期間の比較では長期的な品質の同等性は判断できず、qloss上昇の原因も未解明である。QATあり・なし、複数bucket、部分warp、不正bucketを含むケースで、bucketごとの勾配を1局面ずつ処理した結果と照合した。

さらにL2・出力層のbucket別勾配も同様に集約し、同じ設定で4sb学習した。4sb目のtrain時間は67.5秒から66.8秒、qaccは0.602960から0.603519、qlossは0.72914231から0.72719034だった。速度差は約1%と小さく、この各1回の測定だけでは安定した改善幅とは断定できない。加算順序の変更により学習結果は一致せず、長期的な品質の同等性は未検証。QATあり・なしでL1/L2/出力層の各bucketの勾配を1局面ずつ処理した結果と照合した。この試験の4sb後のnn.binとprogress.binは同じcheckpointに保存し、やねうら王で読み込み、初期局面のevalおよび深さ2の探索が動くことを確認した。

後段のforward中間値をbatch内で保持し、backwardで再計算せずに使用する変更を、同じ実教師・設定で4sb学習して比較した。4sb目のtrain時間は66.8秒から57.2秒（約14.4%短縮）、qaccは0.603519から0.605245、qlossは0.72719034から0.72497232だった。加算順序などの影響で学習値は完全には一致せず、この短期間の比較は長期的な品質同等性を保証しない。batch 65,536時の中間値バッファは約36.25 MiB。QATあり・なし、部分warpと不正bucketを含むケースで、出力・入力勾配・各層の勾配を従来経路と照合した。整数forwardが範囲外になった場合、前batchのキャッシュを使わないことも確認した。

FTのQAT forwardでもclip後の値を1出力あたり2バイトで保持し、backwardのFT重み再読込を省いた。同条件の4sb目のtrain時間は57.2秒から54.2秒（約5.2%短縮）、qaccは0.605245から0.603955、qlossは0.72497232から0.72887834だった。1回ずつの短期比較で、学習の長期的な品質差は判断できない。batch 65,536・FT1024ではGPUメモリをさらに128 MiB使用する。factorizerあり・なし、CYF追加特徴、飽和境界、不正な特徴番号を含むQATケースで、出力とFT重み・biasの勾配を従来経路と照合した。実教師のcheckpoint保存・再開テストも通過した。非QATでは従来の再計算を使う。

後段の中間値キャッシュを、隣接スレッドが連続したアドレスを読み書きする配置に変更して比較した。RTX 4090、RAdam、lambda=1、batch 65,536、39,976,960局面/sb、検証65,536局面の各1回の試験で、4sb目のtrain時間は54.2秒から54.3秒、qaccは0.603955から0.604297、qlossは0.72887834から0.72671556だった。出力・勾配のCUDAテスト27件は通過したが、速度改善が確認できなかったため配置変更は採用していない。加算順序の影響があり、短期のqacc・qloss差から長期品質を判断できない。

同条件に近い10 batchのNsight Systems短時間プロファイルでは、GPUカーネル時間の約52%が後段、約43%がFT、約3%がRAdam更新だった。初期化や検証を含む短時間の内訳であり、4sb目の学習時間の内訳と同一ではない。

L1のQATでは、residualと共有factorizerを合成して量子化した重みを更新ごとに一度int8で作り、forwardと入力勾配の計算で再利用する。同条件の4sb目のtrain時間は54.2秒から51.8秒（約4.4%短縮）、qaccは0.603955から0.603970、qlossは0.72887834から0.72975897だった。各1回の短期比較であり、長期の学習品質は未検証。FT1024・k3k3・Progress8で追加GPUメモリは約10.1 MiB。QAT時の丸め・clip境界とfactorizerあり・なしの合成を確認し、従来経路の出力・各層勾配と照合した。実教師でのcheckpoint保存・再開テストも通過した。

bucketごとの勾配集約を逐次加算から木構造の加算に変更して試した。RTX 4090、RAdam、lambda=1、batch 65,536、39,976,960局面/sb、検証65,536局面の各1回の試験で、4sb目のtrain時間は51.8秒から51.5秒、qaccは0.603970から0.604001、qlossは0.72975897から0.72947528だった。差が小さく安定した改善と判断できないため、複雑になる集約実装は採用していない。QATあり・なし、全局面が同一bucket、交互と不規則なbucket配置、部分warp、不正bucketを含む勾配照合のテストは拡充した。

FT backwardで0の勾配に対するatomic加算を省略して試した。RTX 4090、RAdam、lambda=1、batch 65,536、39,976,960局面/sb、検証65,536局面の各1回の試験で、4sb目のtrain時間は51.8秒から51.3秒、qaccは0.603970から0.604126、qlossは0.72975897から0.72686596だった。QAT・factorizer・飽和境界を含むCUDAテスト28件は通過したが、速度差が小さく安定した改善と判断できないため、試作は採用していない。加算順序が変わる短期の検証値から長期品質は判断できない。

L1のunitごとに、warp全体の勾配が0なら重み勾配の計算を省略する方法をQAT経路で試した。RTX 4090、RAdam、lambda=1、batch 65,536、39,976,960局面/sb、検証65,536局面の各1回の試験で、4sb目のtrain時間は51.8秒から51.6秒、qaccは0.603970から0.605773、qlossは0.72975897から0.72682924だった。CUDAテスト28件と0勾配の直接照合は通過したが、速度差が小さく安定した改善と判断できないため試作は採用していない。0勾配ケースのテストは残した。短期の検証値から長期品質は判断できない。

内部のスケジュール試験経路では、BCE指定時に教師確率のWRM offset・scale・epsilonと予測側のnnue2score / in_scalingを学習・検証に反映し、BCEの誤差重みも学習に適用する。BCEを指定しない内部参照試験は従来のscore / 400、出力倍率1のBCEであり、通常の非BCE学習への対応を意味しない。各epochの最後の更新後、checkpoint保存と検証に先立って実効FT重みをclipする。RAdamのbeta1、beta2、epsilon、weight decayは指定値を使用する。FT・L1・L2・L2 bias・出力層のlr倍率を適用し、L1倍率は共有factorizerにも適用する。L2 biasの実際の倍率はL2倍率とbias追加倍率の積となる。各groupの更新量と倍率の比例をCUDAの小型モデルで確認し、異なる倍率を設定した実教師試験でもcheckpoint再開後のlossと検証値が一致した。L1は共有factorizer（係数1）に限り、none・axis・pair、係数変更、count gate、factorizerのepoch切替は試験開始前に拒否する。all_optimなど未対応の設定が将来のepochに指定された場合もエラーにする。

通常設定のarch解析では、SFNN2を従来SFNNと別の種類として認識する。既存スケジューラーについて、epochごとのsuperbatch数・save-rate・lr、保存位置に基づく再開位置、およびepoch 0のウォームアップをSFNN2のarch指定で単体テストした。通常CLIとgrid searchからSFNN2の学習ループと番号付きcheckpointを使用できる。workerはまだ対応していない。

番号付きcheckpointの保存・読み込み用処理を追加した。stateと教師位置を先に保存し、nn.binの出力だけが失敗した場合もstateから再開できる。読み込み時はepoch・superbatch・教師位置・局面数・progress.binを照合する。現時点ではbatchごとに1回更新する条件のみを受け付け、通常CLIからも利用する。

参照checkpointの入力識別情報には開始lrが含まれる。途中のlrを識別情報の固定lrとして保存しない。通常CLIでは明示的なresumeを使い、入力識別情報とcheckpointを照合する。

限定された内部試験経路では、既存スケジューラーに従ってRAdam更新し、番号付きcheckpointからepochをまたいで再開できる。実教師・batch 16・1 batch/superbatchの試験で、再開後のlossと検証17局面のacc・qacc・loss・qlossが連続実行と一致した。checkpointを先に保存し、その後で検証とCSV更新を行う。検証と保存の間隔は別々に指定でき、保存しない検証回もsummaryに記録する。各superbatchの最終batchで現在のbase lr、累計局面数、wall時間、batch学習処理時間、その時間に基づく局面処理速度を表示する。保存後に進んだ分を再開するときは元のsummaryをバックアップして未保存分の行を取り除く。実教師の試験では、2 sbで保存後の3 sb目を再開して、lossと4指標の一致を確認した。score_drop_abs以上の局面は教師batchでは損失の重みを0にし、検証集計から除外する。再開時にも保存済みの条件と照合する。現状はbatchごとに1回更新する内部試験に限り、勾配蓄積とall_optimには未対応。

参照経路でbatch 65,536、RAdam、lr 0.001、QAT、lambda 1.0の64ミニバッチ（4,194,304局面）を実行した。先頭batchで採取した重みのうち、16 batch後にはL1のbucket重みと共通重みは変化していなかったが、64 batch後にはそれぞれ16,096/16,384、16,224/16,384が変化した。FT・L2・出力層の採取した重みにも変化を確認した。これは採取範囲での比較であり、全体の更新率ではない。また、batchごとの教師局面は異なり、この試験では固定検証指標を測っていないため、収束を示すものではない。

同条件の16 batch試験では、1 batch目と16 batch目それぞれの先頭64局面について、量子化されたFT出力65,536要素を採取したところ、いずれも非ゼロは0個だった。これらの出力に対応するL1重みの勾配はゼロになる。全局面のFT出力やL1重みの勾配がゼロだったとは限らない。

## 入力特徴・bucket

- FTの行番号は既存 `HalfKA_hm2(Friend)` と同一。駒配置・持ち駒を表す73,305行で、既存の不足駒の扱い、視点ごとの回転、左右ミラー、玉位置、行順を再利用する。ThreatFull、EK、NNUEのPSQTは含まない。
- 先手番なら手番側玉の0始まりの段 `own = rank(先手玉)`、相手玉は `enemy = 8 - rank(後手玉)`。後手番なら `own = 8 - rank(後手玉)`、`enemy = rank(先手玉)`。`king = (own / 3) * 3 + enemy / 3`、整数除算。これは既存 `king3_by_king3_bucket` と同じで、k3k3zではない。
- `bucket = king * 8 + progress`。`progress` は既存Progress8の0〜7、ファイルは既存 `progress.bin` と同じ。Q16化・閾値・境界判定も既存の実装を共用する。bucketは0〜71。
- 各視点のFT accumulatorから生成する512要素を、手番側512要素、非手番側512要素の順に並べ、L1の1024入力とする。

## 整数forwardの厳密な定義

FT bias、重みはすでに量子化された整数とする。視点ごと、各unitについて `A = bias + sum(active row weights)` を計算する。accumulatorは符号付き16bitの2の補数で加減算をwrapする。incremental更新と全再計算は同一の結果を返すこと。既存SFNN_FT8のように累積を2倍してはならない。

各視点の `i=0..511` について、`X[i] = (clamp(A[i],0,255) * clamp(A[i+512],0,255)) >> 9`。結果は0〜127。後段のaccumulatorを `z1[0..16]`、`z2[0..32]` とすると、dotは `i8 × u8` と `i32 bias` の和。すべてbucketごとのパラメータを使う。

```text
z1[i] = b1[i] + sum_j W1[i,j] * X[j]                     # 16個
s1[i] = min(127, (int64(z1[i]) * z1[i]) >> 21)           # 16個
c1[i] = clamp(z1[i] >> 7, 0, 127)                         # 16個
v1     = concat(s1, c1)                                   # 32個
z2[i] = b2[i] + sum_j W2[i,j] * v1[j]                    # 32個
s2[i] = min(127, (int64(z2[i]) * z2[i]) >> 19)           # 32個
c2[i] = clamp(z2[i] >> 6, 0, 127)                         # 32個
v2     = concat(s2, c2)                                   # 64個
raw    = b3 + dot(W3, concat(v1, v2)) + z1[14] - z1[15]
```

符号付き右シフトは算術右シフト。二乗はCReLU適用前の符号付き値を使うため、負値でも二乗項が非ゼロになりうる。dotとshortcutの計算はi64で検査でき、i32範囲に収まることを必要とする。範囲外を黙って飽和させない。SIMD実装はこの数式と全入力で一致すること。

`raw / 16384` が学習モデル出力。エンジン評価値の基準は `trunc(raw * 600 / 16384)`（0方向に切り捨て）。既存の可変 `FV_SCALE` を残す場合、既定 `FV_SCALE=16` でこの値と一致させ、`score = trunc(raw * 600 * 16 / (16384 * FV_SCALE))` とする。積と分母はi64で計算し、最後に既存の `VALUE_MAX_EVAL` 範囲へclipする。評価値を途中で整数化してからFV_SCALE除算すると丸めが変わるため、分数全体を1回だけ除算する。

## 量子化と学習用重み

factorizer合成後の実効重みに倍率を掛け、最も近い整数へ丸める。ちょうど半分は偶数側に丸める（Stockfish/PyTorch `round`）。i8重みは対称範囲−127〜127、i16 biasは−32767〜32767、i32 biasは−2147483647〜2147483647。NaN・無限大と範囲外は書き出しエラーとし、黙ってclipしたnn.binを保存しない。学習中の重みclip・QATは別の設定であり、この書き出し検査と区別する。

| 層 | 重み型 | 重み倍率 | bias型 | bias倍率 |
|---|---|---:|---|---:|
| FT | i8 | 256 | i16 | 256 |
| L1 | i8 | 128 | i32 | 16384 |
| L2 | i8 | 64 | i32 | 8192 |
| 出力 | i8 | 128 | i32 | 16384 |

## nn.bin v1形式

SFNN2専用形式とし、SFNN_FT8と別のversion・network hashを使う。すべてlittle-endian、連続配置、LEB128圧縮・SIMD並べ替え・暗黙paddingなし。ファイル上の重みは論理的な出力行優先。エンジン内部用の並べ替えは読み込み後に実行し、逆変換して保存する。

| 順 | 内容 | 型・個数 |
|---|---|---|
| 1 | version | u32 `0x32534659`（LEバイト列 `59 46 53 32`） |
| 2 | 全体識別値 | u32 `0x32534E4E` |
| 3 | arch文字列長 | u32 41 |
| 4 | arch名 | ASCII大文字 `SFNN2_HALFKAHM2_1024_16_32_K3K3_PROGRESS8`、NULなし |
| 5 | FT hash | u32 `0x5F134AB8` |
| 6 | FT bias | i16 × 1024 |
| 7 | FT重み | i8 × 73305 × 1024、特徴行→unit順 |
| 8 | 後段 | 下記bucketレコード×72、bucket番号0〜71順 |

各bucketレコードは `u32 0x32534E4E`、L1 bias `i32[16]`、L1重み `i8[16][1024]`、L2 bias `i32[32]`、L2重み `i8[32][32]`、出力bias `i32[1]`、出力重み `i8[96]` の順。出力重みの入力順は `s1[0..15], c1[0..15], s2[0..31], c2[0..31]`。shortcutに専用の重みやbiasはない。bucketレコードは17,704バイト、ファイル全体は **76,341,113バイト**。追加情報や末尾のバイトを許容しない。

`progress.bin` は既存形式（81×1548個のLE f64、1,003,104バイト）でnn.binと同じ評価関数ディレクトリに置く。state.binは学習器専用であり、SFNN_FT8のstate.binとして読み込まない。

## 整数照合用fixture

全FT重みを0、FT bias全要素を256とする。両視点とも各FT対は `255*255 >> 9 = 127` なのでL1入力1024個はすべて127。全bucketの後段重み・biasを0とし、L1 biasの `b1[14]=16384`、`b1[15]=8192`、出力bias `b3=5` とする。出力重みの `W3[14]=1`、`W3[15]=2`、`W3[30]=3`、`W3[31]=4` のみ非ゼロとする。

どのbucketでも `z1[14]=16384`、`z1[15]=8192`、`s1[14]=127`、`s1[15]=32`、`c1[14]=127`、`c1[15]=64`、L2出力は全0。したがって `raw = 127 + 2*32 + 3*127 + 4*64 + 5 + 16384 - 8192 = 9025`。既定FV_SCALE=16でのscoreは `trunc(9025*600/16384)=330`。FT特徴や手番に依存しないため、同じprogress.binを読み込める全合法局面で一致する。加えて負値、clamp境界、i16 wrap、bucket切替、左右反転、incremental対全再計算を個別に検証する。

## 検証方針

- 独立した参照計算と比較し、forwardとbackwardの全分岐、量子化の境界値、両視点とbucketを検証する。
- FT factorizerの合成・QAT、後段factorizerとclip、all_optimの有無で結果を確認する。非対応条件は明示的に拒否する。
- 実学習条件でloss/qlossとacc/qaccを確認し、checkpoint保存後の継続、resume後の次の保存、nn.bin・progress.binの完全性を確認する。
- 実験は本学習と別の `C:/shogi/tmp` 以下で行い、教師信号の混合比は[実験ガイドライン](../guidelines/experiment-guidelines.md)に従う。
