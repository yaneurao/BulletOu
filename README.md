<p align="center">
  <img src="docs/images/bulletou-logo-mascot-s0.png" alt="BulletOu UltraFast Shogi AI ML" width="480px">
</p>

<div align="center">

  <h1>BulletOu</h1>

  A Rust-based domain-specific ML library for training shogi AI evaluation function parameters. Designed for training evaluation function parameters used by [YaneuraOu](https://github.com/yaneurao/YaneuraOu).

<a href="README-ja.md"><img alt="日本語で読む" src="https://img.shields.io/badge/README-日本語-DC2626?style=flat-square"></a>

</div>


Target evaluation functions:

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

### LayerStack options for arch

| Axis | Names |
|---|---|
| Pieces in hand | `hand4`, `hand16`, `hand64`, `hand64z`, `hand256`, `hand1024` |
| King positions | `k3k3`, `k4k4`, `k5k5`, `k8k8`, `k9k9`, `k9k9z`, `k13k13z`, `k21k21`, `k21k21z`, `k29k29` |
| Game progress | `progress2`, `progress3`, `progress4`, `progress8`, `progress16`, `progress32` |

For `SFNN`, choose at most one name per axis and append the names to `arch`, separated by `_`. Multiply the bucket counts to get the number of stacks. An omitted axis counts as one.

For `SFNNv20`, the available axes depend on the input features and layer sizes. See [LayerStack options](docs/en/advanced/layerstack.md).

### Usage

- [Tutorial](docs/en/tutorial/): walks through installation, building, and running a first training session step by step.
- [Documentation](docs/en/): specification-level details such as training-data formats and output formats.


### Building

```bash
# NVIDIA GPU (CUDA 12.x; Windows-native CUDA C++ backend)
cargo build --release --features cuda-cpp-backend --example bulletou
```

CPU-only training is not supported. The maintained BulletOu trainer backend is `cuda-cpp`.


### Lineage / Upstream

- **Original**: [jw1912/bullet](https://github.com/jw1912/bullet) — general-purpose NNUE trainer (chess-focused)
- **Upstream**: [SH11235/bullet-shogi](https://github.com/SH11235/bullet-shogi) — shogi fork. `.pack` loader (decodes YaneuraOu `gensfen`'s per-game variable-length file into a `PackedSfenValue` stream internally), HalfKA / HalfKP / Threat / HandThreat features, Layer Stack with KP-Absolute progress buckets
- **This repository**: [yaneurao/BulletOu](https://github.com/yaneurao/BulletOu) — yaneurao's adaptation for YaneuraOu


### License

MIT (inherited from upstream). Original copyright notices are preserved in `LICENSE`.


### App Banner

Here is the app banner. Feel free to use it.

<p align="center">
  <img src="docs/images/BulletOu-banner-600x200.jpg" alt="BulletOu UltraFast Shogi AI ML" width="600px">
</p>

<div align="center">
