# SFNNv20: Threat部分幅とThreat factorizer

## 対象と状態

実装途中。`sfnn2_threat` にThreatFullの行→駒ペア、部分幅の列対応、共有重みの合成・勾配・clip、圧縮配列のアドレス計算のCPU基準実装がある。CUDA側にも、指定した連続行の合成・展開、勾配集約、実効重みclipの基準カーネルを追加し、物理・共有行が同一の圧縮配列内にある場合も対応した。実GPUで小規模な数値検証を実施済み。現時点では本番の学習器、checkpoint、書き出し、やねうら王の推論には接続されていない。

## 入力と重み

ThreatFullは216,720行、駒ペアは `(利かせる側, 利かせる駒種, 利き先の側, 利き先の駒種)` の324通り。各行は所属ペアの共有重みを持つ。NEE使用時は、各視点で相手→相手の特徴を出力しないが、行番号やペア番号は変えない。

FT幅を `L`、Threat幅を `T` とすると、どちらも正の偶数で `T <= L`。Threatの重みは `216720 × T`、共有重みは `324 × T`。物理行の重みと所属ペアの共有重みを足した結果を、FTの前半の先頭 `T/2` 列と後半の先頭 `T/2` 列に加える。他の列にはThreatの寄与を加えない。`T=L` では全列に対応する。

勾配は同じ列対応を逆にたどり、物理行および共有行に加算する。同じペアに属する複数行の勾配は共有行に合計する。量子化・clipは物理重みと共有重みを合成した実効値に対して行う。

CPU基準実装には、駒・Threat・EKを含むFT累積・活性化とその逆伝播がある。各種類の物理行と共有行について有限差分で勾配を検証している。CUDA側にもFT累積・活性化と逆伝播の基準カーネルがあり、fake quantizationを選べる。検証用の整数FTでは、合成した重みのint8 clip、biasのint16量子化、累積のint16ラップを再現する。従来の全幅FTとGPU上で照合し、範囲外重みと累積ラップも確認した。逆伝播はatomic加算による正しさ優先の実装で、FP16勾配の数値処理にも対応するが、高速化は未実施。

`PackedFtRunner` は、圧縮FTの両視点の累積・活性化・逆伝播を連結する独立した基準部品。最新のforwardで使った入力を保持し、異なる入力によるbackwardを防ぐ。RAdam/AdamWのグループ別更新、全FT実効重みのclip、更新状態を含むメモリ内snapshotを持つ。FT optimizer momentのFP32/FP16切り替えと、FP32形式のsnapshotを使った復元に対応する。GPU上で小規模なforward・backward・更新・復元と、従来の全幅FTとの出力・勾配の比較を確認した。ファイル形式のcheckpoint・本番runnerとは未接続であり、FP16勾配や本番のall_optim経路への対応は未完了。

メモリ内snapshotにはoptimizerの種類と更新回数も保持し、途中でRAdamとAdamWが入れ替わる再開や、更新回数が連続しない更新を拒否する。

独立した試験用FT snapshot形式 `BOPTFT01` も追加した。圧縮形状、optimizer種別・更新回数、FT重みとoptimizer状態を保存し、読込時に長さ・値・チェックサムを検証する。出力先が既存の場合は上書きしない。この形式は教師位置やdense層を含まず、本番学習のcheckpointではない。

試験用の統合checkpoint `BOPACK01` は、圧縮FTとdense層の全重み・optimizer状態、教師位置、epoch・superbatch・更新回数を一つのファイルに保存する。dense側のFT領域はゼロの仮領域とし、実際のFTは圧縮形式にのみ持つ。保存時は一時ファイルを完成させてから公開し、既存ファイルは上書きしない。読込時は二つの形状と更新回数、ファイル長、各領域のチェックサムを検査する。共有L1・pair L1での保存復元と、GPU上でのFP16 momentの保存前後の次の更新の一致を確認した。本番学習のcheckpointにはまだ接続していない。

`Runner::new_with_packed_threat` により、実験用runnerでは圧縮FTをdense層のforward・backward・RAdam/AdamW更新につなげられる。QAT、FP16勾配・momentの切替、圧縮FTとdense層のメモリ内保存・復元、整数FTの飽和率集計を小規模GPUテストで確認した。本番の設定解析・学習ループ、統合checkpointのファイル保存・復元は未接続。この経路は正確さを優先した実装であり、大規模学習での速度は未検証。

圧縮配列の基準順序は、駒配置、Threat、EK、駒配置の共有行、Threatの共有行とする。駒配置・EK・駒配置共有行は幅 `L`、Threat・Threat共有行は幅 `T`。重みとoptimizer stateの各配列はこの順序を用いる。checkpoint互換性と本番CUDA経路への接続は未実装。

`write_packed_network_from_float` は共有重みを合成し、Threatの未使用列を0にした全幅i8行とdense層を既存形式に逐次出力する互換書き出し部品。既存の読込処理での読み戻しと、圧縮状態のfake quantizationと書き出し後の整数FT計算の一致をCPUテストで確認済み。実際のやねうら王での一致確認と本番の保存処理への接続はまだない。途中で量子化エラーになり得るため、一時ファイルへの書き出しが必要。

`InitialModel::new_with_partial_threat` は、この圧縮配列を直接初期化する。駒・Threat・EKはそれぞれの入力行数のfan-inによる乱数幅を使い、共有行は0で初期化する。本番学習器からの呼び出しは未接続。

optimizerへの接続時は、この5領域の境界を `PackedLayout::optimizer_ranges` で得る。駒配置の実特徴行には `ft_bucket_lr_mult`、Threatの実特徴行には `threat_lr_mult` を使い、共有行には基本FT学習率を使う。実特徴行と共有行のweight decayも既存の `ft_weight_decay`・`virtual_ft_weight_decay` に分ける。これは領域の定義であり、optimizer本体はまだ未接続。

## 残作業

- CUDAのforward、backward、factorizerのfold、clip、更新とall_optimの各経路に対応する。
- 幅とfactorizerの有無を設定・checkpointへ記録し、再開時に検証する。
- `nn.bin`、量子化検証、やねうら王の読込と差分更新について、双方で一致する形式を決めて実装する。既存の全幅形式にゼロ埋めしても値は表現できるが、推論時に部分幅の高速化は得られない。
- 実行中の学習が停止した後に、CUDAと実際のエンジンで前向き計算・勾配・保存再開・評価値・速度を検証する。
