# Stockfish SFNNv20の学習レシピ調査（2026-12-09）

Stockfishの採用ネットについて、学習器のデフォルトではなく、公開された実際のレシピを記録する。Stockfishのネットは `.nnue` 形式である。

## 参照元

- [Stockfish PR #7296: SFNNv20とnn-18cd32e11a9c.nnue](https://github.com/official-stockfish/Stockfish/pull/7296)
- [nettest PR #584: SFNNv20のレシピ変更](https://github.com/vondele/nettest/pull/584)
- [レシピ全文（固定commit）](https://github.com/vondele/nettest/blob/3859442994265497984b87e4db2120e6c53f2bab/threats.yaml)
- [Stockfish PR #7043: AdamWで学習したネットの採用](https://github.com/official-stockfish/Stockfish/pull/7043)
- [nettest PR #448: AdamW学習レシピ](https://github.com/vondele/nettest/pull/448)

## SFNNv20のレシピに記載された条件

| 項目 | 設定 |
| --- | --- |
| optimizer | AdamW |
| batch size | 131,072局面（共通設定） |
| epoch size | 1,073,741,824局面、8192 batch |
| 基本lr | 0.0004 |
| FT玉bucket重みのlr倍率 | 0.25 |
| Threat特徴のlr倍率 | 0.5 |
| L1 factorizerのweight decay | 0.00004 |
| lrスケジュール | OneCycle、5,108,000更新を指定 |
| lr warmup | OneCycleの5%、255,400更新 |
| fake quantization warmup | 255,400更新 |
| 事前学習 | `max_epochs: 560`、`resume: none`、`repetitions: 3` |
| fine-tuning | `max_epochs: 600`、`resume: previous_checkpoint`、`batch_size: 65536`を指定 |

lr warmupとfake quantization warmupは、どちらも255,400更新に設定されている。共通batch sizeで換算すると、33,475,788,800局面、約31.18 epochに相当する。事前学習を560 epochまで完了した場合は601,295,421,440局面。

`max_epochs: 600` はcheckpointからの継続時の終了指定である。fine-tuningのbatch sizeの指定が共通設定の `batch-size` と表記が異なることもあり、レシピだけから全学習の正確な処理局面数を断定しない。各段階が実際に最後まで実行されたか、採用ネットがどのcheckpointから生成されたかも別途確認が必要。

FTのweight decayはこのレシピ内で明示されていないため、指定された学習器commitのデフォルトを確認するまで値を断定しない。

## 関連する採用例

PR #7043によると、従来使用していたRanger21系と比較して、AdamWは学習が約5%速く、Lookahead用状態が不要なためメモリとcheckpointを節約できた。対応するnettest PR #448では、lr `0.0009` → `0.0004`、factorized weight decay `0.001` → `0.00004` という変更も行っている。これらの変更を同時に行っており、optimizer単独の効果とは限らない。

2024年の[epoch 899の事例](https://github.com/official-stockfish/Stockfish/pull/5254)は別の条件で、既存ネットからの追加学習である。対応する[Ranger21設定](https://github.com/linrock/nnue-pytorch/blob/3072-r21-skip-more-wdl-see-ge0-20p-more-loss-high-q-torch-compile-more/model.py)は `use_warmup=False`、`weight_decay=0.0`。この古い事例とSFNNv20のレシピを混同しない。

## BulletOuとの比較で確認したいこと

- 現在のBulletOuのepoch内でlrを下げて次epochで戻す方式と、Stockfishの長期OneCycleの違い。
- SFNN2での初期QAT warmupの影響。上記レシピで採用されたことは確認できるが、warmup単独の効果はこの資料からは分からない。
- グループ別weight decayは、値だけでなく各更新のlrと累積更新回数も含めて比較する。

2026-12-09の口頭説明では学習器のデフォルトをもとにlr warmupがないと説明したが、実際のSFNNv20レシピにはlrとfake quantizationの両方のwarmupがある。実レシピの確認が必要だった。

## 将来のarch命名方針

やねうら王とBulletOuでは、入力特徴・unit数・LayerStackの分割をarch名の別の部分で指定する。その前提で、現行の `SFNN2` に代えて、FT変換から出力までの演算方式がStockfishのどの世代に対応するかを示す `SFNNv20` という名前を将来使用する方針とする。例:

```text
SFNNv20_halfkahm2_1024_16_32_k3k3_progress8
```

ここで `SFNNv20` はFT・後段の型、変換、活性化、接続などの演算方式を表す。入力特徴、unit数、LayerStackの分割までStockfishと同一であることを意味しない。現行SFNN2はこの意味でStockfish SFNNv20と同じ基本構造に相当するが、出力値の変換やファイル形式は別であり、全整数値・全SIMD経路でのビット一致を保証するものではない。

将来Stockfishの後段演算方式が変われば、必要に応じて `SFNNv21` 等を追加する。Stockfishのバージョンが上がっても、変更がやねうら王側で別指定する入力特徴やLayerStackに限られる場合は、新しい演算方式の名前を必ずしも追加せず、対応関係を仕様に記録する。

2026-12-14: BulletOuとやねうら王のarch指定に `SFNNv20_` を追加し、BulletOuから書き出す名前を `SFNNv20_` に変更。旧 `SFNN2_` の指定と旧prefixのファイルは互換のため引き続き受け付ける。既存のgrid searchを再開する際は、試行の識別や設定照合が変わりうるため、元の設定名のまま再開すること。演算やパラメーターの構造は変更しない。
