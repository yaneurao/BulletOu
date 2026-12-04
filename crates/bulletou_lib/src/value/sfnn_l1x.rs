//! SFNN の fc_0 (L1) に、FT の出力とは別に足す 0/1 の入力 (L1 extra inputs。以下 l1x)。
//!
//! アーキテクチャ名の最後に付ける次の 6 つがあり、いくつでも組み合わせられる
//! (ただし `_l1pawnfile` と `_l1pawnrank` は一緒に使えない。`_l1pawnrank` が `_l1pawnfile` の内容を含むため)。
//! - `_l1decl`      : 入玉宣言 (27 点法) の点数と枚数。手番側 16 + 相手側 16 = 32 個
//! - `_l1kingpos`   : 玉の段と筋。手番側 12 + 相手側 12 = 24 個
//! - `_l1hand`      : 持ち駒の枚数。手番側 38 + 相手側 38 = 76 個
//! - `_l1progressN` : 進行度。N - 1 個 (N は 2, 3, 4, 8, 16, 32)
//! - `_l1pawnfile`  : 筋ごとの歩の有無。手番側 9 + 相手側 9 = 18 個
//! - `_l1pawnrank`  : 筋ごとの歩の有無と段。手番側 72 + 相手側 72 = 144 個
//!
//! 入力はこの順に並べる (最大 32 + 24 + 76 + 31 + 144 = 307 個)。どれも温度計の形で、各グループは手番側が下位。
//! やねうら王の `network.cpp` の `l1x_bits_for_nnue()` と同じ定義にすること。
//!
//! `_l1decl` (手番側を bit 0..15、相手側を bit 16..31。それぞれ c = その側の色)
//! - bit  0..11 : `d <= {20,15,12,10,8,6,4,3,2,1,0,-2}`
//! - bit 12..15 : `e <= {6,3,1,0}`
//! - `d = 必要点 (先手 28 / 後手 27) - 持ち点` (持ち駒と、敵陣三段目以内の玉を除く自駒。大駒 5 点・小駒 1 点)
//! - `e = 10 - 敵陣三段目以内の玉を除く自駒の数`
//!
//! `_l1kingpos` (手番側を bit 0..11、相手側を bit 12..23)
//! - bit 0..7  : `r >= {1,2,3,4,5,6,7,8}`
//! - bit 8..11 : `f >= {1,2,3,4}`
//! - `r` = その側の玉が自陣の一番奥の段から何段前に出ているか (0..8)
//! - `f` = その側の玉の 5 筋からの距離 (0..4)
//! - 玉がいないときは、その側の bit はすべて 0
//!
//! `_l1hand` (手番側を bit 0..37、相手側を bit 38..75。c の持ち駒の枚数 n について)
//! - bit  0..17 : 歩 `n >= {1..18}`
//! - bit 18..21 : 香 `n >= {1..4}`
//! - bit 22..25 : 桂 `n >= {1..4}`
//! - bit 26..29 : 銀 `n >= {1..4}`
//! - bit 30..33 : 金 `n >= {1..4}`
//! - bit 34..35 : 角 `n >= {1,2}`
//! - bit 36..37 : 飛 `n >= {1,2}`
//!
//! `_l1progressN` (N - 1 bit。進行度 v (0..255) の区間 `b = min(v * N / 256, N - 1)` について)
//! - bit k (0..N-2) : `b >= k + 1`
//! - 進行度は LayerStack の progressN と同じ progress.bin の値 (`shogi_sfnn_progress_0_to_255`)
//!
//! `_l1pawnfile` (手番側を bit 0..8、相手側を bit 9..17)
//! - bit f (0..8) : 筋 f にその側の歩 (成っていない歩) がある
//!
//! `_l1pawnrank` (手番側を bit 0..71、相手側を bit 72..143。筋 f (0..8) ごとに 8 bit)
//! - bit `f * 8 + k` (k = 0..7) : 筋 f にその側の歩があり、`a >= k`
//! - `a` = その歩が、その側の自陣の一番奥の段から何段前に出ているか (0..7。先手なら九段目が 0、二段目が 7)
//! - k = 0 の bit は「歩がある」なので、`_l1pawnfile` と同じ内容を含む
//!
//! 筋 f は手番側から見た筋 (手番側の歩も相手側の歩も同じ向きで数える)。
//! 手番が先手なら `f = 筋 - 1` (1 筋が 0)、後手なら `f = 9 - 筋` (9 筋が 0。盤を 180 度回した向き)。
//! 同じ筋にその側の歩が 2 枚ある (二歩の) 局面では、進んでいるほうの歩を使う。
//!
//! spec (u32): bit 0 = `_l1decl`、bit 1 = `_l1kingpos`、bit 2 = `_l1hand`、bit 3 = `_l1progressN`、
//! bit 4 = `_l1pawnfile`、bit 5 = `_l1pawnrank`、bit 8..15 = `_l1progressN` の N。やねうら王の `kL1xSpec` と同じ。

use std::sync::atomic::{AtomicU32, Ordering};

use crate::{
    game::outputs::{ShogiSfnnProgressQ16Params, shogi_sfnn_progress_0_to_255_from_board_with_params},
    shogi::{
        ShogiBoard,
        types::{Color, PieceType, Square},
    },
};

/// `_l1decl` (spec の bit 0)。
pub const SFNN_L1X_DECL: u32 = 1 << 0;
/// `_l1kingpos` (spec の bit 1)。
pub const SFNN_L1X_KINGPOS: u32 = 1 << 1;
/// `_l1hand` (spec の bit 2)。
pub const SFNN_L1X_HAND: u32 = 1 << 2;
/// `_l1progressN` (spec の bit 3。N は bit 8..15)。
pub const SFNN_L1X_PROGRESS: u32 = 1 << 3;
/// `_l1pawnfile` (spec の bit 4)。
pub const SFNN_L1X_PAWNFILE: u32 = 1 << 4;
/// `_l1pawnrank` (spec の bit 5)。
pub const SFNN_L1X_PAWNRANK: u32 = 1 << 5;
/// グループの bit すべて。
pub const SFNN_L1X_GROUP_BITS: u32 =
    SFNN_L1X_DECL | SFNN_L1X_KINGPOS | SFNN_L1X_HAND | SFNN_L1X_PROGRESS | SFNN_L1X_PAWNFILE | SFNN_L1X_PAWNRANK;
/// `_l1progressN` に使える N。
pub const SFNN_L1X_PROGRESS_BUCKETS: [usize; 6] = [2, 3, 4, 8, 16, 32];
/// 入力の数の上限 (bit は 1 局面あたり i32 16 個)。
pub const SFNN_L1X_MAX_DIMS: usize = 512;
/// GPU に渡す bit は 1 局面あたり i32 16 個 (bit i は word i / 32 の bit i % 32)。
pub const SFNN_L1X_WORDS_PER_SAMPLE: usize = SFNN_L1X_MAX_DIMS / 32;

/// spec に `_l1progressN` を足す。
pub const fn sfnn_l1x_with_progress(spec: u32, buckets: usize) -> u32 {
    (spec & !(0xFF00 | SFNN_L1X_PROGRESS)) | SFNN_L1X_PROGRESS | ((buckets as u32 & 0xFF) << 8)
}

/// `_l1progressN` の N (なければ 0)。
pub const fn sfnn_l1x_progress_buckets(spec: u32) -> usize {
    if spec & SFNN_L1X_PROGRESS != 0 { ((spec >> 8) & 0xFF) as usize } else { 0 }
}

/// 1 つの入力のグループ。nn.bin には、有効なグループごとに `magic, 入力数, int8[入力数][l1_out]` を置く。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SfnnL1xBlock {
    /// spec のグループの bit。
    pub bit: u32,
    /// アーキテクチャ名の接尾辞 (`_l1decl`、`_l1progress8` など)。
    pub suffix: String,
    /// nn.bin のアーキテクチャ文字列に足す名前 (`;L1Decl=32`、`;L1Progress=8` など)。
    pub arch_key: &'static str,
    /// アーキテクチャ文字列に書く値 (入力の数。`_l1progressN` は N)。
    pub arch_value: usize,
    /// 入力の数。
    pub dims: usize,
    /// nn.bin のブロックの先頭。
    pub magic: u32,
    /// 各 LayerStack の network hash をこの値で xor する。
    pub hash_xor: u32,
}

/// 有効なグループを並びの順に返す。
pub fn sfnn_l1x_blocks(spec: u32) -> Vec<SfnnL1xBlock> {
    let mut v = Vec::new();
    let fixed = |bit: u32, suffix: &str, arch_key: &'static str, dims: usize, magic: u32, hash_xor: u32| SfnnL1xBlock {
        bit,
        suffix: suffix.to_string(),
        arch_key,
        arch_value: dims,
        dims,
        magic,
        hash_xor,
    };
    if spec & SFNN_L1X_DECL != 0 {
        v.push(fixed(SFNN_L1X_DECL, "_l1decl", "L1Decl", 32, 0x4344_314C, 0x1DEC_1A12)); // "L1DC"
    }
    if spec & SFNN_L1X_KINGPOS != 0 {
        v.push(fixed(SFNN_L1X_KINGPOS, "_l1kingpos", "L1KingPos", 24, 0x504B_314C, 0x2B9F_0C47)); // "L1KP"
    }
    if spec & SFNN_L1X_HAND != 0 {
        v.push(fixed(SFNN_L1X_HAND, "_l1hand", "L1Hand", 76, 0x4448_314C, 0x4A3D_5E61)); // "L1HD"
    }
    let n = sfnn_l1x_progress_buckets(spec);
    if n > 0 {
        v.push(SfnnL1xBlock {
            bit: SFNN_L1X_PROGRESS,
            suffix: format!("_l1progress{n}"),
            arch_key: "L1Progress",
            arch_value: n,
            dims: n.saturating_sub(1),
            magic: 0x4750_314C, // "L1PG"
            hash_xor: 0x6B1F_2C00 ^ n as u32,
        });
    }
    if spec & SFNN_L1X_PAWNFILE != 0 {
        v.push(fixed(SFNN_L1X_PAWNFILE, "_l1pawnfile", "L1PawnFile", 18, 0x4650_314C, 0x3C5A_7E19)); // "L1PF"
    }
    if spec & SFNN_L1X_PAWNRANK != 0 {
        v.push(fixed(SFNN_L1X_PAWNRANK, "_l1pawnrank", "L1PawnRank", 144, 0x5250_314C, 0x5D2B_91E3)); // "L1PR"
    }
    v
}

/// spec が正しいか (知らない bit がない、N が使える値)。
pub fn sfnn_l1x_validate(spec: u32) -> Result<(), String> {
    if spec & !(SFNN_L1X_GROUP_BITS | 0xFF00) != 0 {
        return Err(format!("unknown SFNN l1x spec {spec:#x}"));
    }
    let n = ((spec >> 8) & 0xFF) as usize;
    if spec & SFNN_L1X_PROGRESS != 0 {
        if !SFNN_L1X_PROGRESS_BUCKETS.contains(&n) {
            return Err(format!("SFNN l1progressN must be N = 2, 3, 4, 8, 16 or 32, got {n}"));
        }
    } else if n != 0 {
        return Err(format!("SFNN l1x spec {spec:#x} has N without l1progress"));
    }
    if spec & SFNN_L1X_PAWNFILE != 0 && spec & SFNN_L1X_PAWNRANK != 0 {
        return Err(
            "SFNN l1pawnfile and l1pawnrank cannot be used together (l1pawnrank includes l1pawnfile)".to_string()
        );
    }
    Ok(())
}

/// spec の入力の数。
pub fn sfnn_l1x_dims(spec: u32) -> usize {
    sfnn_l1x_blocks(spec).iter().map(|g| g.dims).sum()
}

/// spec のなかで、グループ `bit` の入力が何番目から始まるか (`bit` が spec になければ None)。
pub fn sfnn_l1x_group_offset(spec: u32, bit: u32) -> Option<usize> {
    let blocks = sfnn_l1x_blocks(spec);
    let mut offset = 0;
    for g in &blocks {
        if g.bit == bit {
            return Some(offset);
        }
        offset += g.dims;
    }
    None
}

/// 各 LayerStack の network hash に xor する値。
pub fn sfnn_l1x_hash_xor(spec: u32) -> u32 {
    sfnn_l1x_blocks(spec).iter().fold(0, |h, g| h ^ g.hash_xor)
}

/// アーキテクチャ名の接尾辞 (`_l1decl_l1kingpos_l1hand_l1progress8` など。spec が 0 なら空)。
pub fn sfnn_l1x_suffix(spec: u32) -> String {
    sfnn_l1x_blocks(spec).iter().map(|g| g.suffix.as_str()).collect()
}

/// アーキテクチャ名の最後が l1x の接尾辞なら、(接尾辞を除いた長さ, その接尾辞の spec) を返す。
/// 大文字と小文字は区別しない。`_l1progressN` の N は検査しない (`sfnn_l1x_validate` で調べる)。
pub fn sfnn_l1x_split_suffix(name: &str) -> Option<(usize, u32)> {
    let lower = name.to_ascii_lowercase();
    for (suffix, bit) in [
        ("_l1decl", SFNN_L1X_DECL),
        ("_l1kingpos", SFNN_L1X_KINGPOS),
        ("_l1hand", SFNN_L1X_HAND),
        ("_l1pawnfile", SFNN_L1X_PAWNFILE),
        ("_l1pawnrank", SFNN_L1X_PAWNRANK),
    ] {
        if lower.len() > suffix.len() && lower.ends_with(suffix) {
            return Some((name.len() - suffix.len(), bit));
        }
    }
    let digits = lower.bytes().rev().take_while(u8::is_ascii_digit).count();
    let stem = &lower[..lower.len() - digits];
    if digits > 0 && digits <= 3 && stem.len() > "_l1progress".len() && stem.ends_with("_l1progress") {
        let n: usize = lower[lower.len() - digits..].parse().ok()?;
        return Some((stem.len() - "_l1progress".len(), sfnn_l1x_with_progress(0, n)));
    }
    None
}

const D_THRESHOLDS: [i32; 12] = [20, 15, 12, 10, 8, 6, 4, 3, 2, 1, 0, -2];
const E_THRESHOLDS: [i32; 4] = [6, 3, 1, 0];

static SPEC: AtomicU32 = AtomicU32::new(0);

/// 学習中の l1x の spec (l1x のアーキテクチャのときだけ 0 以外にする)。
/// 教師バッチの作成 (`FastBatchHost::l1x_bits`) と nn.bin の出力で使う。
pub fn set_sfnn_l1x_spec(spec: u32) {
    SPEC.store(spec, Ordering::Relaxed);
}

pub fn sfnn_l1x_spec() -> u32 {
    SPEC.load(Ordering::Relaxed)
}

fn in_enemy_field(sq: usize, color: Color) -> bool {
    let rank = sq % 9; // 0 = 一段目
    match color {
        Color::Black => rank <= 2,
        Color::White => rank >= 6,
    }
}

/// `n` を `max` 個の温度計にする (`n >= max` なら `max` 個すべて)。
fn thermometer(n: i32, max: u32) -> u64 {
    let n = n.clamp(0, max as i32) as u32;
    if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }
}
/// `_l1decl` の片方の側の 16 bit。
pub fn sfnn_l1x_decl_side_bits(board: &ShogiBoard, color: Color) -> u64 {
    let mut camp = 0i32;
    let mut big = 0i32;
    for sq in 0..81 {
        let piece = board.piece_on(Square::from_index(sq));
        if piece.is_none() || piece.color != color || piece.piece_type == PieceType::King {
            continue;
        }
        if !in_enemy_field(sq, color) {
            continue;
        }
        camp += 1;
        if matches!(piece.piece_type, PieceType::Bishop | PieceType::Rook | PieceType::Horse | PieceType::Dragon) {
            big += 1;
        }
    }
    let hand = board.hand(color);
    let hand_points = i32::from(hand.pawn())
        + i32::from(hand.lance())
        + i32::from(hand.knight())
        + i32::from(hand.silver())
        + i32::from(hand.gold())
        + (i32::from(hand.bishop()) + i32::from(hand.rook())) * 5;
    let points = camp + big * 4 + hand_points;
    let need = if color == Color::Black { 28 } else { 27 };
    let d = need - points;
    let e = 10 - camp;
    let mut bits = 0u64;
    for (k, &t) in D_THRESHOLDS.iter().enumerate() {
        if d <= t {
            bits |= 1 << k;
        }
    }
    for (k, &t) in E_THRESHOLDS.iter().enumerate() {
        if e <= t {
            bits |= 1 << (12 + k);
        }
    }
    bits
}

/// `_l1kingpos` の片方の側の 12 bit。玉がない局面 (詰将棋の片玉など) では 0。
pub fn sfnn_l1x_kingpos_side_bits(board: &ShogiBoard, color: Color) -> u64 {
    let king_sq = (0..81).find(|&sq| {
        let piece = board.piece_on(Square::from_index(sq));
        !piece.is_none() && piece.color == color && piece.piece_type == PieceType::King
    });
    let Some(sq) = king_sq else { return 0 };
    let rank = (sq % 9) as i32; // 0 = 一段目
    let file = (sq / 9) as i32; // 0 = 1筋
    let r = if color == Color::Black { 8 - rank } else { rank };
    let f = (file - 4).abs();
    let mut bits = 0u64;
    for k in 0..8 {
        if r >= k + 1 {
            bits |= 1 << k;
        }
    }
    for k in 0..4 {
        if f >= k + 1 {
            bits |= 1 << (8 + k);
        }
    }
    bits
}

/// `_l1hand` の片方の側の 38 bit。
pub fn sfnn_l1x_hand_side_bits(board: &ShogiBoard, color: Color) -> u64 {
    let hand = board.hand(color);
    thermometer(i32::from(hand.pawn()), 18)
        | thermometer(i32::from(hand.lance()), 4) << 18
        | thermometer(i32::from(hand.knight()), 4) << 22
        | thermometer(i32::from(hand.silver()), 4) << 26
        | thermometer(i32::from(hand.gold()), 4) << 30
        | thermometer(i32::from(hand.bishop()), 2) << 34
        | thermometer(i32::from(hand.rook()), 2) << 36
}

/// `_l1progressN` の N - 1 bit (進行度 0..255 から)。
pub fn sfnn_l1x_progress_bits_from_value(progress: u8, buckets: usize) -> u64 {
    if buckets <= 1 {
        return 0;
    }
    let b = (usize::from(progress) * buckets / 256).min(buckets - 1);
    thermometer(b as i32, (buckets - 1) as u32)
}

/// `color` の歩 (成っていない歩) の、手番側 `stm` から見た筋 f (0..8) ごとの `a + 1` (歩がなければ 0)。
/// `a` = 自陣の一番奥の段から何段前に出ているか。二歩なら進んでいるほう。
fn pawn_advance(board: &ShogiBoard, color: Color, stm: Color) -> [i32; 9] {
    let mut adv1 = [0i32; 9];
    for sq in 0..81 {
        let piece = board.piece_on(Square::from_index(sq));
        if piece.is_none() || piece.color != color || piece.piece_type != PieceType::Pawn {
            continue;
        }
        let rank = (sq % 9) as i32; // 0 = 一段目
        let file = sq / 9; // 0 = 1筋
        let a = if color == Color::Black { 8 - rank } else { rank };
        let f = if stm == Color::Black { file } else { 8 - file };
        adv1[f] = adv1[f].max(a + 1);
    }
    adv1
}

/// `_l1pawnfile` の片方の側の 9 bit (`stm` は手番側。筋の向きを決める)。
pub fn sfnn_l1x_pawnfile_side_bits(board: &ShogiBoard, color: Color, stm: Color) -> u64 {
    pawn_advance(board, color, stm).iter().enumerate().fold(0, |bits, (f, &a)| if a > 0 { bits | 1 << f } else { bits })
}

/// `_l1pawnrank` の片方の側の、筋 f (0..8) ごとの 8 bit (`stm` は手番側。筋の向きを決める)。
pub fn sfnn_l1x_pawnrank_side_bits(board: &ShogiBoard, color: Color, stm: Color) -> [u64; 9] {
    pawn_advance(board, color, stm).map(|a| thermometer(a, 8))
}

struct BitWriter {
    words: [u64; SFNN_L1X_MAX_DIMS / 64],
    pos: usize,
}

impl BitWriter {
    fn put(&mut self, bits: u64, n: usize) {
        debug_assert!(n <= 64 && self.pos + n <= SFNN_L1X_MAX_DIMS);
        let (w, s) = (self.pos / 64, self.pos % 64);
        self.words[w] |= bits << s;
        if s + n > 64 {
            self.words[w + 1] |= bits >> (64 - s);
        }
        self.pos += n;
    }
}

/// 局面の bit (spec のグループを並びの順に)。bit i は `[i / 64]` の bit `i % 64`。
///
/// `_l1progressN` があるときは `progress_params` が必要 (ないと panic する)。
pub fn sfnn_l1x_bits(
    board: &ShogiBoard,
    spec: u32,
    progress_params: Option<&ShogiSfnnProgressQ16Params>,
) -> [u64; SFNN_L1X_MAX_DIMS / 64] {
    let stm = board.side_to_move;
    let nstm = stm.opponent();
    let mut w = BitWriter { words: [0; SFNN_L1X_MAX_DIMS / 64], pos: 0 };
    if spec & SFNN_L1X_DECL != 0 {
        w.put(sfnn_l1x_decl_side_bits(board, stm), 16);
        w.put(sfnn_l1x_decl_side_bits(board, nstm), 16);
    }
    if spec & SFNN_L1X_KINGPOS != 0 {
        w.put(sfnn_l1x_kingpos_side_bits(board, stm), 12);
        w.put(sfnn_l1x_kingpos_side_bits(board, nstm), 12);
    }
    if spec & SFNN_L1X_HAND != 0 {
        w.put(sfnn_l1x_hand_side_bits(board, stm), 38);
        w.put(sfnn_l1x_hand_side_bits(board, nstm), 38);
    }
    let n = sfnn_l1x_progress_buckets(spec);
    if n > 0 {
        let params = progress_params.expect("SFNN l1progressN requires progress params (--sfnn-progress-bin)");
        let progress = shogi_sfnn_progress_0_to_255_from_board_with_params(board, params);
        w.put(sfnn_l1x_progress_bits_from_value(progress, n), n - 1);
    }
    if spec & SFNN_L1X_PAWNFILE != 0 {
        w.put(sfnn_l1x_pawnfile_side_bits(board, stm, stm), 9);
        w.put(sfnn_l1x_pawnfile_side_bits(board, nstm, stm), 9);
    }
    if spec & SFNN_L1X_PAWNRANK != 0 {
        for color in [stm, nstm] {
            for bits in sfnn_l1x_pawnrank_side_bits(board, color, stm) {
                w.put(bits, 8);
            }
        }
    }
    w.words
}

/// GPU に渡す形 (i32 16 個。word k は bit 32k..32k+31)。
pub fn sfnn_l1x_bits_words(
    board: &ShogiBoard,
    spec: u32,
    progress_params: Option<&ShogiSfnnProgressQ16Params>,
) -> [i32; SFNN_L1X_WORDS_PER_SAMPLE] {
    let bits = sfnn_l1x_bits(board, spec, progress_params);
    std::array::from_fn(|k| (bits[k / 2] >> (32 * (k % 2))) as u32 as i32)
}

/// `[u64; 8]` の bit を 16 進 128 桁 (上位から) にする。参照ファイルの形式。
pub fn sfnn_l1x_bits_hex(bits: &[u64; SFNN_L1X_MAX_DIMS / 64]) -> String {
    bits.iter().rev().map(|w| format!("{w:016x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shogi::types::{Hand, Piece};

    const ALL2: u32 = SFNN_L1X_DECL | SFNN_L1X_KINGPOS;

    fn lo(spec: u32, b: &ShogiBoard) -> u64 {
        sfnn_l1x_bits(b, spec, None)[0]
    }

    fn empty_board(stm: Color) -> ShogiBoard {
        let mut b = ShogiBoard::default();
        b.side_to_move = stm;
        b.board[Square::new(4, 8).index()] = Piece::new(Color::Black, PieceType::King);
        b.board[Square::new(4, 0).index()] = Piece::new(Color::White, PieceType::King);
        b
    }

    #[test]
    fn group_layout() {
        assert_eq!(sfnn_l1x_dims(SFNN_L1X_DECL), 32);
        assert_eq!(sfnn_l1x_dims(SFNN_L1X_KINGPOS), 24);
        assert_eq!(sfnn_l1x_dims(SFNN_L1X_HAND), 76);
        assert_eq!(sfnn_l1x_dims(sfnn_l1x_with_progress(0, 8)), 7);
        let all = sfnn_l1x_with_progress(SFNN_L1X_DECL | SFNN_L1X_KINGPOS | SFNN_L1X_HAND, 32);
        assert_eq!(sfnn_l1x_dims(all), 32 + 24 + 76 + 31);
        assert!(sfnn_l1x_dims(all) <= SFNN_L1X_MAX_DIMS);
        assert_eq!(sfnn_l1x_dims(0), 0);
        assert_eq!(sfnn_l1x_group_offset(ALL2, SFNN_L1X_KINGPOS), Some(32));
        assert_eq!(sfnn_l1x_group_offset(all, SFNN_L1X_HAND), Some(56));
        assert_eq!(sfnn_l1x_group_offset(all, SFNN_L1X_PROGRESS), Some(132));
        assert_eq!(sfnn_l1x_group_offset(SFNN_L1X_DECL, SFNN_L1X_KINGPOS), None);
        assert_eq!(sfnn_l1x_suffix(all), "_l1decl_l1kingpos_l1hand_l1progress32");
        assert_eq!(sfnn_l1x_hash_xor(ALL2), 0x1DEC_1A12 ^ 0x2B9F_0C47);
        assert_ne!(sfnn_l1x_hash_xor(sfnn_l1x_with_progress(0, 8)), sfnn_l1x_hash_xor(sfnn_l1x_with_progress(0, 16)));
        assert_eq!(sfnn_l1x_progress_buckets(all), 32);
        assert!(sfnn_l1x_validate(all).is_ok());
        assert!(sfnn_l1x_validate(sfnn_l1x_with_progress(0, 5)).is_err());
        assert!(sfnn_l1x_validate(0x40).is_err());
        assert!(sfnn_l1x_validate(SFNN_L1X_PAWNFILE | SFNN_L1X_PAWNRANK).is_err());
        assert!(sfnn_l1x_validate(SFNN_L1X_PAWNFILE).is_ok());
        assert_eq!(sfnn_l1x_dims(SFNN_L1X_PAWNFILE), 18);
        assert_eq!(sfnn_l1x_dims(SFNN_L1X_PAWNRANK), 144);
        let all_pr = all | SFNN_L1X_PAWNRANK;
        assert!(sfnn_l1x_validate(all_pr).is_ok());
        assert_eq!(sfnn_l1x_dims(all_pr), 32 + 24 + 76 + 31 + 144);
        assert!(sfnn_l1x_dims(all_pr) <= SFNN_L1X_MAX_DIMS);
        assert_eq!(sfnn_l1x_group_offset(all_pr, SFNN_L1X_PAWNRANK), Some(163));
        assert_eq!(sfnn_l1x_suffix(all_pr), "_l1decl_l1kingpos_l1hand_l1progress32_l1pawnrank");
        assert_eq!(sfnn_l1x_suffix(SFNN_L1X_HAND | SFNN_L1X_PAWNFILE), "_l1hand_l1pawnfile");
        assert_eq!(sfnn_l1x_hash_xor(SFNN_L1X_PAWNFILE), 0x3C5A_7E19);
        assert_eq!(sfnn_l1x_hash_xor(SFNN_L1X_PAWNRANK), 0x5D2B_91E3);
        assert_eq!(sfnn_l1x_split_suffix("SFNN_x_l1pawnfile"), Some((6, SFNN_L1X_PAWNFILE)));
        assert_eq!(sfnn_l1x_split_suffix("SFNN_x_L1PAWNRANK"), Some((6, SFNN_L1X_PAWNRANK)));
        assert_eq!(sfnn_l1x_split_suffix("SFNN_x_l1hand"), Some((6, SFNN_L1X_HAND)));
        assert_eq!(sfnn_l1x_split_suffix("SFNN_x_L1PROGRESS16"), Some((6, sfnn_l1x_with_progress(0, 16))));
        assert_eq!(sfnn_l1x_split_suffix("SFNN_x_progress16"), None);
        assert_eq!(sfnn_l1x_split_suffix("_l1progress"), None);
    }

    #[test]
    fn no_bits_without_points() {
        // 双方の玉が自陣の一番奥の 5 筋にいて、持ち点も持ち駒もない
        assert_eq!(sfnn_l1x_bits(&empty_board(Color::Black), SFNN_L1X_GROUP_BITS & !SFNN_L1X_PROGRESS, None), [0; 8]);
    }

    #[test]
    fn thresholds_and_colors() {
        // 先手: 持ち駒 飛車2 (10点) + 歩 8 (8点) = 18点 → d = 10 → d <= {20,15,12,10} の bit 0..3
        let mut b = empty_board(Color::Black);
        let mut h = Hand::default();
        h.set_rook(2);
        h.set_pawn(8);
        b.black_hand = h;
        let side = sfnn_l1x_decl_side_bits(&b, Color::Black);
        assert_eq!(side & 0xFFF, 0b0000_0000_1111);
        assert_eq!(side >> 12, 0, "camp = 0 → e = 10 → e bit なし");
        // 同じ持ち駒でも後手は必要点が 27 なので d = 9 (bit は同じ)
        b.white_hand = h;
        assert_eq!(sfnn_l1x_decl_side_bits(&b, Color::White) & 0xFFF, 0b0000_0000_1111);
        // 先手に歩を 8 枚足すと d = 2 → bit 0..8
        h.set_pawn(16);
        b.black_hand = h;
        assert_eq!(sfnn_l1x_decl_side_bits(&b, Color::Black) & 0xFFF, 0b0001_1111_1111);
        // 手番が後手なら後手の bit が下位
        b.side_to_move = Color::White;
        assert_eq!(lo(SFNN_L1X_DECL, &b) & 0xFFFF, sfnn_l1x_decl_side_bits(&b, Color::White));
        assert_eq!(lo(SFNN_L1X_DECL, &b) >> 16, sfnn_l1x_decl_side_bits(&b, Color::Black));
        // kingpos だけなら decl の bit は入らない (双方の玉は 5 筋の一番奥)
        assert_eq!(lo(SFNN_L1X_KINGPOS, &b), 0);
    }

    #[test]
    fn camp_counts_exclude_king_and_count_big_pieces() {
        let mut b = empty_board(Color::Black);
        // 先手の玉を敵陣に入れ、敵陣に龍 1 枚と金 9 枚
        b.board[Square::new(4, 8).index()] = Piece::NONE;
        b.board[Square::new(4, 1).index()] = Piece::new(Color::Black, PieceType::King);
        b.board[Square::new(0, 0).index()] = Piece::new(Color::Black, PieceType::Dragon);
        for f in 0..9 {
            if f == 4 {
                continue;
            }
            b.board[Square::new(f, 2).index()] = Piece::new(Color::Black, PieceType::Gold);
        }
        b.board[Square::new(8, 1).index()] = Piece::new(Color::Black, PieceType::Gold);
        // camp = 10 (龍 + 金 9) → e = 0 → bit 12..15 全部
        // points = 10 + 4 = 14 → d = 14 → d <= {20,15} の bit 0..1
        let decl = sfnn_l1x_decl_side_bits(&b, Color::Black);
        assert_eq!(decl, 0b1111 << 12 | 0b11);
        // 玉は 5 筋の二段目 → r = 7 (bit 0..6)、f = 0
        let kingpos = sfnn_l1x_kingpos_side_bits(&b, Color::Black);
        assert_eq!(kingpos, 0b0111_1111);
        // 後手の側は 0
        assert_eq!(lo(SFNN_L1X_DECL, &b) >> 16, 0);
        assert_eq!(lo(SFNN_L1X_KINGPOS, &b) >> 12, 0);
        // 両方: decl (32 bit) のあとに kingpos
        assert_eq!(lo(ALL2, &b), decl | (kingpos << 32));
    }

    #[test]
    fn king_rank_and_file_bits() {
        let mut b = empty_board(Color::Black);
        // 後手の玉を 1 筋九段 (後手から見て敵陣の一番奥、盤の端) へ
        b.board[Square::new(4, 0).index()] = Piece::NONE;
        b.board[Square::new(0, 8).index()] = Piece::new(Color::White, PieceType::King);
        let white = sfnn_l1x_kingpos_side_bits(&b, Color::White);
        assert_eq!(white & 0xFF, 0xFF, "r = 8");
        assert_eq!(white >> 8, 0xF, "f = 4");
        // 先手の玉を 7 筋の六段目へ: r = 3, f = 2
        b.board[Square::new(4, 8).index()] = Piece::NONE;
        b.board[Square::new(6, 5).index()] = Piece::new(Color::Black, PieceType::King);
        let black = sfnn_l1x_kingpos_side_bits(&b, Color::Black);
        assert_eq!(black & 0xFF, 0b0111);
        assert_eq!(black >> 8, 0b0011);
        // 手番側 (先手) が下位 12 bit
        assert_eq!(lo(SFNN_L1X_KINGPOS, &b), black | (white << 12));
        // 両方のときは 32 bit 上にずれる (decl はこの局面では 0)
        assert_eq!(lo(ALL2, &b), (black | (white << 12)) << 32);
        let words = sfnn_l1x_bits_words(&b, ALL2, None);
        assert_eq!(u64::from(words[0] as u32) | (u64::from(words[1] as u32) << 32), lo(ALL2, &b));
        assert!(words[2..].iter().all(|&w| w == 0));
        // 玉がいなければ 0
        b.board[Square::new(6, 5).index()] = Piece::NONE;
        assert_eq!(sfnn_l1x_kingpos_side_bits(&b, Color::Black), 0);
    }

    #[test]
    fn hand_bits() {
        let mut b = empty_board(Color::White);
        let mut h = Hand::default();
        h.set_pawn(18);
        h.set_lance(1);
        h.set_knight(4);
        h.set_silver(2);
        h.set_gold(3);
        h.set_bishop(1);
        h.set_rook(2);
        b.black_hand = h;
        let black = sfnn_l1x_hand_side_bits(&b, Color::Black);
        assert_eq!(black & 0x3FFFF, 0x3FFFF, "歩 18 枚");
        assert_eq!((black >> 18) & 0xF, 0b0001, "香 1");
        assert_eq!((black >> 22) & 0xF, 0b1111, "桂 4");
        assert_eq!((black >> 26) & 0xF, 0b0011, "銀 2");
        assert_eq!((black >> 30) & 0xF, 0b0111, "金 3");
        assert_eq!((black >> 34) & 0x3, 0b01, "角 1");
        assert_eq!((black >> 36) & 0x3, 0b11, "飛 2");
        assert_eq!(black >> 38, 0);
        let mut h2 = Hand::default();
        h2.set_pawn(3);
        b.white_hand = h2;
        let white = sfnn_l1x_hand_side_bits(&b, Color::White);
        assert_eq!(white, 0b111);
        // 手番は後手: 後手の 38 bit が下位、先手は bit 38..75 (u64 の境目をまたぐ)
        let bits = sfnn_l1x_bits(&b, SFNN_L1X_HAND, None);
        assert_eq!(bits[0], white | (black << 38));
        assert_eq!(bits[1], black >> 26);
        assert_eq!(bits[2], 0);
        // decl + kingpos のあと (bit 56..131)
        let bits = sfnn_l1x_bits(&b, ALL2 | SFNN_L1X_HAND, None);
        let decl_kp = lo(ALL2, &b);
        assert_eq!(bits[0], decl_kp | (white << 56));
        assert_eq!(bits[1], (white >> 8) | (black << 30));
        assert_eq!(bits[2], black >> 34);
    }

    #[test]
    fn progress_bits() {
        assert_eq!(sfnn_l1x_progress_bits_from_value(0, 8), 0);
        assert_eq!(sfnn_l1x_progress_bits_from_value(31, 8), 0);
        assert_eq!(sfnn_l1x_progress_bits_from_value(32, 8), 0b1);
        assert_eq!(sfnn_l1x_progress_bits_from_value(255, 8), 0x7F);
        assert_eq!(sfnn_l1x_progress_bits_from_value(85, 3), 0b00);
        assert_eq!(sfnn_l1x_progress_bits_from_value(86, 3), 0b01);
        assert_eq!(sfnn_l1x_progress_bits_from_value(171, 3), 0b11);
        assert_eq!(sfnn_l1x_progress_bits_from_value(255, 32), 0x7FFF_FFFF);
        // 進行度のパラメーターがすべて 0 なら、進行度は 128 (区間 4/8)
        let params = ShogiSfnnProgressQ16Params::zero();
        let b = empty_board(Color::Black);
        let spec = sfnn_l1x_with_progress(SFNN_L1X_DECL, 8);
        assert_eq!(sfnn_l1x_bits(&b, spec, Some(&params))[0], 0b1111 << 32);
    }

    #[test]
    fn pawn_bits() {
        let mut b = empty_board(Color::Black);
        // 先手の歩: 7 筋の七段目 (a = 2) と、2 筋の二段目 (a = 7)。7 筋に二歩で九段目 (a = 0) も置く (進んでいるほうを使う)
        b.board[Square::new(6, 6).index()] = Piece::new(Color::Black, PieceType::Pawn);
        b.board[Square::new(6, 8).index()] = Piece::new(Color::Black, PieceType::Pawn);
        b.board[Square::new(1, 1).index()] = Piece::new(Color::Black, PieceType::Pawn);
        // 先手のと金 (数えない)
        b.board[Square::new(0, 0).index()] = Piece::new(Color::Black, PieceType::ProPawn);
        // 後手の歩: 3 筋の三段目 (a = 2) と、9 筋の八段目 (a = 7)
        b.board[Square::new(2, 2).index()] = Piece::new(Color::White, PieceType::Pawn);
        b.board[Square::new(8, 7).index()] = Piece::new(Color::White, PieceType::Pawn);

        // 手番が先手: f = 筋 - 1
        assert_eq!(sfnn_l1x_pawnfile_side_bits(&b, Color::Black, Color::Black), 1 << 6 | 1 << 1);
        assert_eq!(sfnn_l1x_pawnfile_side_bits(&b, Color::White, Color::Black), 1 << 2 | 1 << 8);
        let black = sfnn_l1x_pawnrank_side_bits(&b, Color::Black, Color::Black);
        assert_eq!(black, [0, 0xFF, 0, 0, 0, 0, 0b111, 0, 0]);
        let white = sfnn_l1x_pawnrank_side_bits(&b, Color::White, Color::Black);
        assert_eq!(white, [0, 0, 0b111, 0, 0, 0, 0, 0, 0xFF]);
        assert_eq!(sfnn_l1x_bits(&b, SFNN_L1X_PAWNFILE, None)[0], (1 << 6 | 1 << 1) | (1 << 2 | 1 << 8) << 9);
        let bits = sfnn_l1x_bits(&b, SFNN_L1X_PAWNRANK, None);
        // 手番側: bit 8..15 (2 筋) と bit 48..50 (7 筋)。相手側: 72 + 16..18 (3 筋) と 72 + 64..71 (9 筋)
        assert_eq!(bits[0], 0xFF << 8 | 0b111 << 48);
        assert_eq!(bits[1], 0b111 << (88 - 64));
        assert_eq!(bits[2], 0xFF << (136 - 128));
        assert!(bits[3..].iter().all(|&w| w == 0));

        // 手番が後手: 盤を 180 度回して f = 9 - 筋。手番側 (後手) が下位
        b.side_to_move = Color::White;
        assert_eq!(sfnn_l1x_pawnfile_side_bits(&b, Color::White, Color::White), 1 << 6 | 1 << 0);
        assert_eq!(sfnn_l1x_pawnfile_side_bits(&b, Color::Black, Color::White), 1 << 2 | 1 << 7);
        assert_eq!(sfnn_l1x_bits(&b, SFNN_L1X_PAWNFILE, None)[0], (1 << 6 | 1 << 0) | (1 << 2 | 1 << 7) << 9);
        assert_eq!(sfnn_l1x_pawnrank_side_bits(&b, Color::White, Color::White), [0xFF, 0, 0, 0, 0, 0, 0b111, 0, 0]);

        // 全部のあと (bit 163 から)
        let params = ShogiSfnnProgressQ16Params::zero();
        let all = sfnn_l1x_with_progress(SFNN_L1X_DECL | SFNN_L1X_KINGPOS | SFNN_L1X_HAND, 32) | SFNN_L1X_PAWNRANK;
        let with_all = sfnn_l1x_bits(&b, all, Some(&params));
        let only = sfnn_l1x_bits(&b, SFNN_L1X_PAWNRANK, None);
        for i in 0..144 {
            let got = with_all[(163 + i) / 64] >> ((163 + i) % 64) & 1;
            assert_eq!(got, only[i / 64] >> (i % 64) & 1, "bit {i}");
        }
        assert!(with_all[5..].iter().all(|&w| w == 0));
        let words = sfnn_l1x_bits_words(&b, all, Some(&params));
        for k in 0..SFNN_L1X_WORDS_PER_SAMPLE {
            assert_eq!(words[k] as u32 as u64, (with_all[k / 2] >> (32 * (k % 2))) & 0xFFFF_FFFF);
        }
    }

    /// やねうら王と同じ bit になるかを、SFEN と期待値の一覧で確かめる (手動で実行)。
    /// `BULLETOU_L1X_SFEN_FILE=positions.txt [BULLETOU_L1X_PROGRESS_BIN=progress.bin] cargo test -p bulletou_lib --lib sfnn_l1x -- --ignored`
    /// 1 行 = `SFEN<TAB>spec (16 進)<TAB>bits (16 進 128 桁。上位から)`。
    /// `_l1progressN` を含む spec の行があるときは、`BULLETOU_L1X_PROGRESS_BIN` に progress.bin を指定する。
    #[test]
    #[ignore]
    fn matches_reference_file() {
        let path = std::env::var("BULLETOU_L1X_SFEN_FILE").expect("BULLETOU_L1X_SFEN_FILE");
        let progress = std::env::var("BULLETOU_L1X_PROGRESS_BIN").ok().map(|p| {
            ShogiSfnnProgressQ16Params::from_bin_bytes(&std::fs::read(&p).unwrap()).unwrap()
        });
        let text = std::fs::read_to_string(path).unwrap();
        let mut n = 0;
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let mut cols = line.split('\t');
            let (sfen, spec, expected) = (cols.next().unwrap(), cols.next().unwrap(), cols.next().unwrap());
            let spec = u32::from_str_radix(spec.trim(), 16).unwrap();
            sfnn_l1x_validate(spec).unwrap();
            let board = board_from_sfen(sfen);
            let bits = sfnn_l1x_bits(&board, spec, progress.as_ref());
            assert_eq!(sfnn_l1x_bits_hex(&bits), expected.trim(), "{sfen} spec={spec:#x}");
            n += 1;
        }
        assert!(n > 0);
        eprintln!("checked {n} positions");
    }

    fn board_from_sfen(sfen: &str) -> ShogiBoard {
        let mut it = sfen.split_whitespace();
        let (rows, stm, hands) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
        let mut b = ShogiBoard::default();
        b.side_to_move = if stm == "b" { Color::Black } else { Color::White };
        let kind = |c: char, promoted: bool| {
            let base = match c.to_ascii_uppercase() {
                'P' => PieceType::Pawn, 'L' => PieceType::Lance, 'N' => PieceType::Knight, 'S' => PieceType::Silver,
                'B' => PieceType::Bishop, 'R' => PieceType::Rook, 'G' => PieceType::Gold, 'K' => PieceType::King,
                _ => panic!("bad piece {c}"),
            };
            if !promoted { return base; }
            match base {
                PieceType::Pawn => PieceType::ProPawn, PieceType::Lance => PieceType::ProLance,
                PieceType::Knight => PieceType::ProKnight, PieceType::Silver => PieceType::ProSilver,
                PieceType::Bishop => PieceType::Horse, PieceType::Rook => PieceType::Dragon,
                _ => panic!("bad promotion {c}"),
            }
        };
        for (rank, row) in rows.split('/').enumerate() {
            let mut file = 9i32;
            let mut promoted = false;
            for c in row.chars() {
                if let Some(d) = c.to_digit(10) { file -= d as i32; continue; }
                if c == '+' { promoted = true; continue; }
                file -= 1;
                let color = if c.is_ascii_uppercase() { Color::Black } else { Color::White };
                let sq = Square::new(file as u8, rank as u8);
                b.board[sq.index()] = Piece::new(color, kind(c, promoted));
                // 進行度の計算は玉の位置を使う (PackedSfenValue::decode と同じく設定する)
                if kind(c, promoted) == PieceType::King {
                    match color {
                        Color::Black => b.black_king_sq = sq,
                        Color::White => b.white_king_sq = sq,
                    }
                }
                promoted = false;
            }
        }
        if hands != "-" {
            let mut count = 0u8;
            for c in hands.chars() {
                if let Some(d) = c.to_digit(10) { count = count * 10 + d as u8; continue; }
                let n = count.max(1);
                count = 0;
                let h = if c.is_ascii_uppercase() { &mut b.black_hand } else { &mut b.white_hand };
                match c.to_ascii_uppercase() {
                    'P' => h.set_pawn(n), 'L' => h.set_lance(n), 'N' => h.set_knight(n), 'S' => h.set_silver(n),
                    'G' => h.set_gold(n), 'B' => h.set_bishop(n), 'R' => h.set_rook(n),
                    _ => panic!("bad hand {c}"),
                }
            }
        }
        b
    }
}
