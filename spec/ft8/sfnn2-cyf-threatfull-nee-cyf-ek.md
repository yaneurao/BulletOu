# SFNN2 HalfKA_hm2 CYF ThreatFull NEE CYF_EK 1024-16-32 Progress8

対象archは `SFNN2_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1024_16_32_Progress8`。`CYF_EK` はCYF由来の入玉特徴を明示する。裸の `..._NEE_EK_...` はSFNN2参照コマンドでは受け付けず、新しい綴りを案内する。既存SFNNのarch名は変更しない。

本資料はBulletOu実装の仕様とやねうら王側との照合結果である。2026-12-07、やねうら王 `76753689` に指定archの生成・読み込みが対応していることを確認し、下記の固定局面照合を実施した。

## 入力特徴とbucket

| 行範囲（両端含む） | 数 | 内容 |
|---|---:|---|
| 0–73,304 | 73,305 | HalfKA_hm2駒配置 |
| 73,305–290,024 | 216,720 | CYF ThreatFull。NEEで敵→敵を除外 |
| 290,025–291,320 | 1,296 | CYF_EK |

各視点のCYF_EKは自玉・敵玉の2行を持つ。indexは `290025 + (owner_is_opponent * 8 + min(points / 4, 7)) * 81 + normalized_king_square`。点数、正規化、欠損駒、ThreatFullの列挙とNEEの意味は[既存のCYF仕様](../../../docs/spec/NNUE/sfnn-ft8-cyf-progress8.md)と[BulletOu特徴生成](../../crates/bulletou_lib/src/game/inputs/shogi_halfkahm2_cyf.rs)を参照する。bucketは玉位置で分けずProgress8のみの8個。進行度計算は既存progress.bin・Q16の規則に従う。

FT factorizerは追加の1,629行を学習時に持ち、**駒配置の73,305行にのみ** `virtual[row % 1629]` を足す。ThreatFullとCYF_EKには足さない。L1の共通factorizerは8 bucketすべてに足す。これらの仮想行・共通行は書き出し前に実行時の重みに畳み込む。

## nn.bin

すべてlittle-endian、padding・LEB128なし、重みは出力行優先。基礎の演算と量子化は[SFNN2 HalfKA仕様](sfnn2-halfkahm2-1024-16-32.md)と同一。ファイル先頭のversion・network hash・FT hash・bucket hashも同仕様と同じだが、arch文字列と入力・bucket数で区別する。

| 順序 | 内容 |
|---|---|
| 1 | u32 `0x32534659`, u32 `0x32534e4e`, u32 `62` |
| 2 | ASCII大文字 `SFNN2_HALFKAHM2_CYF_THREATFULL_NEE_CYF_EK_1024_16_32_PROGRESS8`、NULなし |
| 3 | u32 FT hash `0x5f134ab8` |
| 4 | FT bias i16 `[1024]`、FT weight i8 `[291321][1024]` |
| 5 | bucket 0〜7。それぞれu32 `0x32534e4e`、L1 bias i32 `[16]`、L1 weight i8 `[16][1024]`、L2 bias i32 `[32]`、L2 weight i8 `[32][32]`、出力bias i32 `[1]`、出力weight i8 `[96]` |

全長は **298,456,462 bytes**。駒・Threat・CYF_EKに別の型識別値や境界paddingを挿入しない。整数スケールはFT=256、L1=128、L2=64、出力=128で、round-to-nearest ties-to-even、符号対称の範囲外は書き出しエラー。L1/L2の二乗・CReLU、L1→出力の直接経路、L1末尾2要素の差によるshortcut、スコア換算も基礎仕様に従う。archの1文字でも不一致なら読み込みを拒否する。

実装は[書き出し・読み込み](../../crates/bulletou_lib/src/sfnn2_file.rs)と[参照学習コマンド](../../examples/sfnn2_reference_train.rs)。FTやbias、bucket境界の型・行順はこのコードを正とし、独立実装でfixture照合すること。

## 実施済みの参照試験と限界

実教師 `D:/sojoteam_datasets`、progress.bin `D:/BulletOu-snapshots/settings/20280908-progress.bin`、RAdam lr=0.001、lambda=1、FT/L1 factorizer・QAT有効。64局面×256ミニバッチ（計16,384局面、**256 superbatchではない**）を参照ランナーで処理した。先頭バッチの有効行を採取した重みについて、FT駒 8,186/8,192、FT共通 8,192/8,192、Threat 8,000/8,192、CYF_EK 8,118/8,192、L1 bucket 15,280/16,384、L1共通 15,936/16,384、L2 bucket 1,024/1,024、出力bucket 88/96が変化した。これは全重みの更新率ではない。

固定検証1,024局面ではstep 128でacc 56.3477%、qacc 56.4453%、loss 0.71589575、qloss 0.71505977、step 256でacc 55.0781%、qacc 54.8828%、loss 0.72634270、qloss 0.72568039。後半の検証値は悪化しており、この短い試験から学習の成功・推奨設定とは結論できない。教師の勝敗混合比は変更していない。

同じ参照実行をbatch 1,024・128ミニバッチ（計131,072局面）で実施し、同一の固定検証1,024局面を32 stepごとに測定した。

| step | acc | qacc | loss | qloss |
|---:|---:|---:|---:|---:|
| 32 | 45.0195% | 43.6523% | 0.69412140 | 0.69376821 |
| 64 | 50.0977% | 49.9023% | 0.73946361 | 0.73910085 |
| 96 | 60.3516% | 59.9609% | 0.70922993 | 0.70914589 |
| 128 | 59.5703% | 59.9609% | 0.70552785 | 0.70507139 |

この条件ではqaccはstep 32から128で上がったが、qlossは0.69376821から0.70507139へ悪化した。先頭バッチに出現した行などの採取分はFT駒 8,192/8,192、FT共通 8,192/8,192、Threat 8,188/8,192、CYF_EK 8,184/8,192、L1 bucket 15,744/16,384、L1共通 16,039/16,384、L2 bucket 1,024/1,024、出力bucket 90/96が変化。いずれも全体の更新率ではない。この参照試験だけで通常規模の学習の収束は保証できない。

実教師2ミニバッチの参照実行でcheckpoint・nn.bin保存、ファイル内の駒・Threat・CYF_EK行の検査、保持検証16局面で整数モデルとGPU参照出力の一致、checkpoint再開後の次バッチのlossと連続実行の一致を確認した。参照checkpointは約4.8GB。通常学習経路のall_optim=trueで実教師2ミニバッチと検証17局面のacc・qacc・loss・qloss出力を確認した。これは短期の動作確認であり、同条件の長期学習は未確認である。

やねうら王 `76753689` のAVX2版は、上記と同様に2ミニバッチ学習したnn.binとprogress.binを読み込み、`eval`が動作した。検証教師から128局面を選んでBulletOu整数参照値と比較すると、王手中の13局面を除く115局面で一致した。ただしこの学習済みnn.binの評価値は全115局面で同一だった。さらに駒・Threat・CYF_EKの全FT行と後段重みを固定乱数で生成した合成nn.binでも照合し、7種類のbucketを含む115局面すべてで一致した。合成重みの評価値は112種類あり、局面やbucketによる変化も照合対象に含まれた。全bucket・全局面・長期学習済みモデルの一致を保証するものではない。試験ファイルは `C:/shogi/tmp/sfnn2-cyf-engine` と `C:/shogi/tmp/sfnn2-cyf-synthetic` に保存した。
