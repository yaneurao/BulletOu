# CYF・FT8の学習

やねうら王の入出力仕様は `YaneuraOuWork/docs/spec/NNUE/sfnn-ft8-cyf-progress8.md` を参照する。CUDA C++ backendで、FT8、ThreatFull、NEE、EKを組み合わせて指定できる。NEEはThreatFullとの併用が必要。

- `SFNN_FT8_halfkahm2_2304_15_64_k21k21_Progress8`: FT8のみ。
- `SFNN_halfkahm2_CYF_EK_2304_15_64_k21k21_Progress8`: 駒配置FTはi16、EKはi8。
- `SFNN_FT8_halfkahm2_CYF_EK_2304_15_64_k21k21_Progress8`: FT8とEK。
- `SFNN_FT8_halfkahm2_CYF_ThreatFull_NEE_EK_1024_15_64_Progress8`: 全機能。

FT幅は64の倍数。`all_optim` はFT幅1024、1536、2304かつバッチサイズ1024以上で利用できる。FT factorizerは駒配置の行にのみ適用する。

```json
{
  "arch": "SFNN_FT8_halfkahm2_CYF_EK_1024_15_64_Progress8",
  "backend": "cuda-cpp",
  "teacher": "C:/path/to/train.psv",
  "test_teacher": "C:/path/to/valid.psv",
  "sfnn_progress_bin": "C:/path/to/progress.bin",
  "all_optim": true
}
```

上記は構成の例であり、学習率やバッチサイズなどは別途設定する。FT8で初期状態からFT QATを使う場合、既定のFT初期値はi8量子化後に全て0になるため、`sfnn_init_ft_glorot` などを検討する。FT8で `all_optim` とFT QATを併用する場合、L1/L2/L3のQATも有効にする。

- FT8の学習中の量子化検証は、デフォルトでGPU整数演算を使用する。`quantized_validation_exact` の指定は不要。ログには `mode=gpu-exact` と表示される。参照比較のため環境変数 `BULLETOU_FT8_CPU_EXACT=1` を指定すると従来のCPU整数演算に切り替わる。
- FT16駒配置＋i8追加特徴量の量子化検証は `quantized_validation_exact: true` が必要で、CPU整数演算を使用する。量子化検証を無効にするには `quantized_validation_rate: -1` を指定する。
- FT16駒配置＋i8特徴量の構成ではFT QATは未対応。L1/L2/L3のQATは使用できる。BNとGPTQは未対応。
- Progressを使う構成では、保存する `nn.bin` に加え `progress.bin` が必要。特徴量の数とFT幅に比例してメモリとcheckpoint容量が増える。

## FT8整数検証の確認

FT1024・k21k21・Progress8、FT factorizerとL1 pair factorizer有効の実験用モデルで、検証データ全921,060局面を実行。RTX 4090、releaseビルドで、qvalid処理時間はCPU整数演算11.497秒・11.484秒、GPU整数演算1.618秒・1.579秒だった。FT学習率倍率0.5でもCPU 11.596秒、GPU 1.802秒を確認した。初回の検証データ読込・特徴量キャッシュ構築は別途必要。各比較で表示されたqaccとqlossは一致した。実局面1,024件では、各局面の量子化後の生出力もCPUとGPUで一致した。

比較に使った設定とログは `C:/shogi/tmp/ft8-gpu-validation/`。教師データの一部を使った1バッチの動作確認であり、実用規模の学習の収束を確認したものではない。
