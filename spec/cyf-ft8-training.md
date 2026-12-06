# CYF FT8 の学習

対応アーキテクチャ: `SFNN_FT8_halfkahm2_CYF_ThreatFull_NEE_EK_1024_15_64_Progress8`。やねうら王との入出力仕様は `YaneuraOuWork/docs/spec/NNUE/sfnn-ft8-cyf-progress8.md` を参照する。

CUDA C++ backend を使用する。教師・検証データと progress.bin のパスは実際の環境に合わせて指定する。たとえば次のように設定できる。

```json
{
  "arch": "SFNN_FT8_halfkahm2_CYF_ThreatFull_NEE_EK_1024_15_64_Progress8",
  "backend": "cuda-cpp",
  "teacher": "C:/path/to/train.psv",
  "test_teacher": "C:/path/to/valid.psv",
  "sfnn_progress_bin": "C:/path/to/progress.bin",
  "quantized_validation_exact": true,
  "sfnn_init_ft_glorot": true
}
```

上記はアーキテクチャ固有の設定例であり、バッチサイズや学習率などは用途に応じて別途設定する。FT重みは29万1321行×1024列なのでメモリとcheckpoint容量に注意する。初期状態からFT QATを使う場合、既定のFT初期値はi8量子化後に全て0になるため、`sfnn_init_ft_glorot` の使用など初期値の選択が必要になる。

- 通常のFT factorizerは利用でき、駒配置行にのみ適用される。
- `test_teacher` を指定して量子化検証する場合、`quantized_validation_exact` が必要。GPU量子化検証は未対応。量子化検証を使わない場合は `quantized_validation_rate: -1` で無効にできる。
- BN、GPTQ、`all_optim` はこの構成では未対応。
- 保存する `nn.bin` はFT重みi8、FT bias i16。progress.binは別ファイルとして保存される。

1局面を使う試験で、FT factorizer・全層QATを有効にした学習、checkpoint保存・再開、CPU整数量子化検証、出力したnn.binの読み直しを確認済み。実用規模の学習速度や収束は未検証。

## FT8???CYF??

`SFNN_halfkahm2_CYF_ThreatFull_NEE_EK_1024_15_64_Progress8` ???????????FT???i16?Threat/EK?i8?????????????profile 23????`all_optim`?FT factorizer?L1/L2/L3?QAT?CPU??????????????FT QAT?BN?GPTQ?GPU??????????
