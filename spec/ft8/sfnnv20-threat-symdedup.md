# SFNNv20 Full Threat と SymDedup

## 学習用arch

`ThreatFull` と `ThreatFullSD` では、FT幅を 1024、1536、2048、2304 から選び、
後段に `16_64_k4k4` または `16_32_Progress8` を指定できる。
例として `SFNNv20_halfkahm2_ThreatFullSD_2304_16_64_k4k4` に
`"sfnn_threat_width": 512` を指定すると、FT の各半分1152列の先頭256列に
Threat が加算される。従来の NEE + CYF_EK の k4k4 は FT1536 のみ対応する。

| arch | 各視点で使う利き |
|---|---|
| `SFNNv20_halfkahm2_ThreatFull_1536_16_64_k4k4` | 全方向 |
| `SFNNv20_halfkahm2_ThreatFullSD_1536_16_64_k4k4` | 相互に利く場合は片方向のみ |
| `SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1536_16_64_k4k4` | 相手駒から相手駒への利きを除外 |

`ThreatFullSD` の SD は SymDedup（相互の利きの重複除去）の略。
`ThreatFull` と `ThreatFullSD` はどちらも入玉特徴を使わず、HalfKA_hm2 の73,305行と
Threat の216,720行の計290,025行を使う。従来の NEE + CYF_EK にはさらに1,296行がある。

同じ3種類を `{1024,1536,2048,2304}_16_32_Progress8` にも指定できる。
NEE と SymDedup の併記は受け付けない。k4k4 では従来どおり
`sfnn_l1_factorizer: "pair"` と packed Threat を使う。例えば
`"sfnn_threat_width": 512, "sfnn_threat_factorizer": true` を使用できる。
幅と重複除去は独立した設定である。archを変えるときは別の出力先に新規学習する。

## QAT時のFT整数加算

`"ft_i8_clamp": true` で、SFNNv20 の packed Threat 経路では QAT 中に駒・Threat の
共有項を足した重みを256倍して −127〜127 に丸め、整数加算する。既定値は false。
部分幅は従来どおり FT の両半分の先頭に適用する。bias は int16 相当で扱い、
累積値もエンジンと同じく int16 に折り返す。QAT 無効の期間は浮動小数点計算を使う。

順伝播用のコピーだけを量子化する。学習中の実効重みを定期的に制限する
`sfnn2_ft_clip_interval` は独立して作用する。書き出し形式と qvalid は変わらない。
FT 幅と Threat 幅がともに8の倍数なら int8 のキャッシュを両視点で共有する。
その他の幅では整数推論と同じスカラー実装を使う。

## 特徴生成と差分更新

1. Full と同じく玉を両端から除き、遮蔽を考慮して駒から占有升への利きを列挙する。
2. SymDedup では、利き先の駒が元の升に利くかを、利き先の駒の色と動きで判定する。
   順方向が成立しているので、逆方向も同じ直線区間に遮蔽物がない。空盤上の利きテーブルで判定できる。
3. 逆方向が成立しなければ必ず残す。成立すれば下記の順序で比較し、大きい側を起点とする方向だけを残す。

```text
keep = !reverse_attack ||
       (class_from, normalized_from) > (class_to, normalized_to)
```

比較は辞書順。駒種の順序は 歩0、香1、桂2、銀3、金相当4、角5、飛6、馬7、龍8。
金相当には成歩・成香・成桂・成銀を含む。駒の色は大小比較に入れない。
升番号は0始まりで `9 * file + rank`。後手視点では180度回転し、続いて視点側の玉の正規化前の筋が
回転後に6〜9筋なら左右を反転する。両端に同じ変換を適用する。

同クラスでは残す向きが先後の視点で異なり得る。例として両玉をそれぞれ升8と72に置き、
先手金を16と25に置くと、先手視点では生の25→16、後手視点では生の16→25を残す。
差分の追加・削除にもこの判定を視点ごとに適用する。削除には移動前の駒と正規化を使う。
自玉の移動でミラーが変わる場合は該当視点のThreatを再構築する。

## nn.bin

Full と同じ216,720行のThreat辞書、行番号、FTの量子化、部分幅レイアウトを維持する。
除外した行を詰めない。factorizerの畳み込み後に未使用行が非ゼロでも、推論時には除外規則を適用する。
ヘッダーのarchは上表をASCII大文字にし、部分幅では末尾に `,ThreatWidth=512` などを付ける。
エンジンはarchを区別し、非対応のモデルを別の列挙規則で読み込まないこと。

## QAT開始前のFT読み出し

FTの実効重みをclipしてFP32で保持する期間は、先頭の駒特徴から玉位置の区分を求め、
同じ区分の局面をGPU上で続けて処理する。各視点で独立に並べ、加算結果は元の局面番号に書く。
特徴の加算順と逆伝播の入力順は維持する。先頭が駒特徴以外なら別の区分にまとめる。
FT幅が256の倍数の場合に使用し、環境変数 `BULLETOU_FT_GROUP_REFERENCE` を設定すると
比較用に元の読み出し方に戻る。FP16キャッシュとQAT中のint8経路は対象外。

2026-12-28、RTX 4090、ThreatFullSD、Threat幅512、16_64_k4k4、Ranger、
`all_optim=true`、間引きなし、教師 split_053.bin で比較。
1sbは160バッチ × 65,536局面。各条件の4sb目の学習速度（局面/秒）を示す。

| FT幅 | 従来 | 玉位置別 |
|---:|---:|---:|
| 1024 | 2,996,901 | 3,141,415 |
| 1536 | 2,405,338 | 2,637,293 |
| 2048 | 1,943,876 | 2,242,267 |
| 2304 | 1,814,479 | 2,066,811 |

## 高頻度のThreat特徴の勾配集計

1視点の1バッチで出現回数が2,048以上のThreat行は、従来の4系統の部分和を
別々のwarpで並列に計算する。末尾の1～3件は第1の部分和に加える。
逆引きの局面順が同じなら加算順も維持される。適用条件はバッチサイズ2,048以上、
Threat幅が64の倍数。環境変数 `BULLETOU_FT_GATHER_REFERENCE` で無効化できる。

2026-12-28、RTX 4090、ThreatFullSD、FT2304、Threat幅512、16_64_k4k4、
Ranger、QATあり、`all_optim=true`、split_053.bin で計測した。
1sbは610バッチ × 65,536局面。各条件の4sb目を1回ずつ比較した。

| ft_grad_keep | 変更前の局面/秒 | 変更後の局面/秒 | 変更後のtrain |
|---:|---:|---:|---:|
| 1.0 | 2,672,075 | 2,707,539 | 14.8秒 |
| 0.5 | 2,868,035 | 2,911,497 | 13.7秒 |

## FP32勾配の集計

間引きなしでFP32勾配を64列ごとに配置する経路では、大きなバッチの駒特徴を1列ずつ集計する。
高頻度行を分けて集計するThreatでは、2列をまとめて局面番号の読み出しを減らす。
1ブロックで8行を担当する。FT幅とLayerStackの組み合わせによる分岐はない。

2026-12-28、RTX 4090、ThreatFullSD、FT2304、Threat幅512、16_64_k4k4、
Ranger、QATあり、`all_optim=false`、`ft_grad_keep=1.0`、split_053.bin で比較した。
1sbは610バッチ × 65,536局面。各1回の4sb目で、変更前は19.6秒（2,040,520局面/秒）、
変更後は19.4秒（2,060,685局面/秒）。両方ともwallとtrainは表示上同じだった。

## Threat factorizerの勾配集計

Threat領域の先頭からの相対添字だけを32bitで計算し、16行ずつループを展開する。
FP32の加算順とactive_rowsによる選別は維持する。Threat幅2～2304の10条件で集計結果のビット一致を確認した。

RTX 4090、FT2304、Threat幅512の単体計測では、実局面由来の行マスクと合成勾配を使い、
Threat側の集計は0.226 msから0.187 ms、駒特徴側を含めると0.731 msから0.697 msになった。
ThreatFullSD、k4k4、Ranger、WRM、QAT有効、all_optim=true、ft_grad_keep=0.5で
4sb目（39,976,960局面）のwallとtrainはともに13.8秒から13.7秒になった。
各1回の計測なので、学習全体での速度差は参考値とする。

## FTの順伝播・逆伝播・Ranger更新の単体計測

CUDAの無視テスト `packed_ft_phase_timing` は、環境変数 `BULLETOU_PACKED_PROFILE_KEEP` を
指定すると、int8 QAT・FTのint8 clip・norm loss・Rangerを使った計測に切り替わる。
値は `1` で間引きなし、`0.5` で勾配の保持率を半分にする。
PowerShellの実行例を示す。

```powershell
$env:BULLETOU_PACKED_PROFILE_FT = "2304"
$env:BULLETOU_PACKED_PROFILE_THREAT = "512"
$env:BULLETOU_PACKED_PROFILE_HALF = "true"
$env:BULLETOU_PACKED_PROFILE_KEEP = "0.5"
cargo test --release -p bulletou-cuda-cpp --lib packed_ft_phase_timing -- --ignored --nocapture
```

- `HALF` はFT勾配とモーメントの精度を選ぶ。`false` はFP32。
- 既定は合成した特徴番号。実局面から採取した特徴番号を使う場合は
  `BULLETOU_PACKED_PROFILE_INDICES` にファイルパスを、
  `BULLETOU_PACKED_PROFILE_INPUT_ACTIVE` に1局面の要素数を指定する。
  ファイルは1視点分のlittle-endian i32を局面ごとに並べ、各局面の末尾を-1で埋める。
  局面数は `BULLETOU_PACKED_PROFILE_BATCH`（既定65536）と一致させる。
- 両視点に同じ特徴番号を使い、重みの初期値と上流勾配は合成する。
  間引きでGPU内の特徴番号が書き換わるため、毎回転送し直す。
  転送を除き、各処理の後でGPUを同期して第7～12更新を個別に出力する。
  Lookaheadが入る更新は通常の更新と区別して比較する。
  後段の層や教師読み込みを含む1sbの時間は実学習で別途計測する。

## 特徴数の確認

2026-12-25、sojoteam の split_000.bin から65,536局面単位で第1・100・300・600バッチを取り出した。
両視点合計でFullは14,415,904件、SymDedupは13,160,412件。除いた1,255,492件の全てで
同じ視点に逆方向が残ることを、駒の動きから独立に構成した対応表で照合した。
この約8.71%は発火数の削減率で、探索速度や学習速度は別途測定が必要である。
