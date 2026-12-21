# SFNNv20 Threat部分幅とThreat factorizer

## 1536-16-64 k4k4

`SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1536_16_64_k4k4` は進行度ファイルを使わず、玉の正規化段を1〜3、4〜7、8、9の4区分に分け、手番側 × 相手側の16 bucketを使用する。`sfnn_threat_width` は例えば512を指定し、`sfnn_threat_factorizer` を選択できる。このarchの現行実装は packed Threat と `sfnn_l1_factorizer: "pair"` を必要とする。後段L2には64 unit、出力の入力には32 + 128 = 160値を使う。checkpointのdenseフレームは64 unitを示す `BOSF2S07` を用い、既存32 unitの形式と区別する。

部分幅 `nn.bin` の読み込みにはやねうら王側のThreatWidth対応が必要。出力したファイルのBulletOu CPU整数評価とGPU整数評価は実教師4局面で一致することを確認した。やねうら王との評価値一致は対応後に別途検証する。

## 対象と設定

`SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1024_16_32_Progress8` と同じCYF ThreatFull NEE CYF_EK系のSFNNv20を対象とする。設定例:

```json
"sfnn_threat_width": 256,
"sfnn_threat_factorizer": true
```

Threat幅は正の偶数かつFT幅以下。factorizerのみを指定した場合はThreat幅をFT幅と同じにする。いずれも指定しない場合は従来の学習経路を使う。Threat幅とfactorizerの有無はcheckpointの形状の一部で、異なる設定への再開は拒否する。途中のepochからの切り替えは対応しない。

## 特徴と重み

ThreatFullは216,720行。factorizerの共有行は `(利かせる側, 利かせる駒種, 利き先の側, 利き先の駒種)` の324通りで、各Threat行に所属ペアの共有重みを加える。NEE使用時は各視点で相手→相手の特徴を出力しないが、行番号やペア番号は変えない。

FT幅を `L`、Threat幅を `T` とすると、Threatの重みは `216720 × T`、共有重みは `324 × T`。合成した実効重みをFT前半の先頭 `T/2` unitと後半の先頭 `T/2` unitに加える。他のunitにThreatの寄与はない。`T=L` では全unitに対応する。勾配は対応する物理行と共有行に加算する。

圧縮配列の順序は駒配置、Threat、CYF_EK、駒配置の共有行、Threatの共有行。駒配置の物理行には `ft_bucket_lr_mult`、Threatの物理行には `threat_lr_mult` を適用し、共有行とbiasは基本FT学習率を使う。物理行には `ft_weight_decay`、共有行には `virtual_ft_weight_decay` を適用する。実効重みのclipは共有重みを維持したまま物理行を調整する。

## 保存と検証

`BOPACK01` checkpointは圧縮FT、dense層、optimizer、epoch・superbatch・更新回数、教師位置を一つのファイルに保存する。既存のcheckpointとは形式が異なる。保存先を上書きせず、読み込み前に形状とファイル長を、読み込み時に各領域のチェックサムを検査する。

書き出す `nn.bin` は共有重みを合成し、Threat幅 T がFT幅 L より小さい場合、arch文字列末尾に `,ThreatWidth=T` を追加する。ヘッダーとFT biasの後、駒位置の重みを全幅、Threat 216,720行を各T個のi8、CYF_EK 1,296行を各L個のi8で保存し、その後に従来どおりdense層を置く。Threat行の前半T/2個はFTの先頭、後半T/2個はFTのL/2からに対応する。量子化のscaleは256、範囲は[-127,127]。全幅の場合はトークンを付けず既存形式で出力する。部分幅形式にはやねうら王側の対応が必要で、従来のやねうら王では読めない。書き出し時のみ重みをclipし、学習中の重みは変更しない。

CPUで行番号・勾配・量子化書き出しを検証。GPUで従来の全幅FTとのforward・backward・optimizer更新・整数評価を比較し、QAT、FP16勾配とoptimizer状態、pair L1とAdamW、保存・復元を小規模に確認した。実教師を使ったFT1024の短いスケジュールでは、保存・検証・再開と中断なしの結果を比較した。`grid_search.py`から同一フォルダでの再開も確認した。

以前の全幅形式で出力した `nn.bin` をその時点のやねうら王に読み込ませ、実教師から選んだ128局面のうち王手中を除く115局面で、BulletOuの整数計算と評価値が一致した。7種類のprogress bucketを含む。13局面は王手中のため比較対象外。長時間学習や全局面での一致を保証するものではない。

未使用部分の走査を打ち切る最適化を入れているが、現行CUDA経路の逆伝播はatomic加算を使う正しさ優先の実装。学習速度はバッチサイズ・特徴の出現数・Threat幅に依存するため、実運用のバッチサイズで測定する。
