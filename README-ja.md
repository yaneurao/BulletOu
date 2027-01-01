<p align="center">
  <img src="docs/images/bulletou-logo-mascot-s0.png" alt="BulletOu UltraFast Shogi AI ML" width="480px">
</p>

<div align="center">

  <h1>BulletOu</h1>

  将棋AIの評価関数パラメーターを学習するための、Rust 製ドメイン特化型 ML ライブラリ。やねうら王 ([YaneuraOu](https://github.com/yaneurao/YaneuraOu)) で用いる評価関数パラメーターの学習に使用することを想定している。

<a href="README.md"><img alt="Read in English" src="https://img.shields.io/badge/README-English-DC2626?style=flat-square"></a>

</div>


対応する評価関数:

- KPPT
- KPP_KKPT
- NNUE_HALFKP
- NNUE_KP
- NNUE_KA2
- NNUE_HALFKPE9
- NNUE_HALFKPVM
- SFNN_HALFKA1HM
- SFNN_HALFKA2HM
- SFNN_HALFKA2
- SFNN_KA2
- `SFNNv20_halfkahm2` (`ThreatFull`, `ThreatFullSD`, `CYF`)

### arch で指定できる LayerStack

| 分類 | 指定名 |
|---|---|
| 持ち駒 | `hand4`, `hand16`, `hand64`, `hand64z`, `hand256`, `hand1024` |
| 玉位置 | `k3k3`, `k4k4`, `k5k5`, `k8k8`, `k9k9`, `k9k9z`, `k13k13z`, `k21k21`, `k21k21z`, `k29k29` |
| 進行度 | `progress2`, `progress3`, `progress4`, `progress8`, `progress16`, `progress32` |

`SFNN` では各分類から最大1つを選び、`arch` の末尾に `_` 区切りで付けます。省略した分類は1通りとし、各分類の分割数の積が stack 数になります。

`SFNNv20` では入力特徴と層のサイズによって指定できる分類が異なります。詳しくは [LayerStack の指定方法](docs/ja/advanced/layerstack.md) を参照してください。

### 使い方

- [チュートリアル](docs/ja/tutorial/) : インストール、ビルド、最初の学習までを順を追って解説する。
- [ドキュメント](docs/ja/) : 教師データのフォーマット、出力フォーマットなどの仕様レベルの詳細。


### ビルド

```bash
# NVIDIA GPU (CUDA 12.x; Windows-native CUDA C++ backend)
cargo build --release --features cuda-cpp-backend --example bulletou
```

CPU のみでの学習はサポートされていない。現在の BulletOu 学習 backend は `cuda-cpp`。


### 系譜・上流

- **オリジナル**: [jw1912/bullet](https://github.com/jw1912/bullet) — 汎用 NNUE トレーナー (チェス向け)
- **上流**: [SH11235/bullet-shogi](https://github.com/SH11235/bullet-shogi) — 将棋向け fork。`.pack` loader (やねうら王 `gensfen` のゲーム単位可変長ファイルを内部で `PackedSfenValue` 列に展開)、HalfKA / HalfKP / Threat / HandThreat 特徴量、KP 絶対進行度 bucket 付き Layer Stack を実装
- **本リポジトリ**: [yaneurao/BulletOu](https://github.com/yaneurao/BulletOu) — やねうらお によるやねうら王向け改造版


### ライセンス

MIT (上流から継承)。元のコピーライト表記は `LICENSE` に保持されている。



### アプリバナー

アプリバナーです。ご自由にお使いください。

<p align="center">
  <img src="docs/images/BulletOu-banner-600x200.jpg" alt="BulletOu UltraFast Shogi AI ML" width="600px">
</p>

<div align="center">
