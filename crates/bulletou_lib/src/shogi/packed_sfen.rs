//! PackedSfen / PackedSfenValue デコーダ
//!
//! YaneuraOu の教師データ形式を読み込むためのモジュール。
//! PackedSfenValue (40バイト) から局面を復元し、特徴量計算に使用する。
//!
//! YaneuraOu-latest 互換（駒箱対応）。

use super::types::{Color, Hand, Piece, PieceType, Square};

// =============================================================================
// Huffman 符号テーブル
// =============================================================================

/// Huffman 符号テーブル（YaneuraOu sfen_packer.cpp 準拠）
///
/// インデックス: 0=NO_PIECE, 1=PAWN, 2=LANCE, 3=KNIGHT, 4=SILVER, 5=BISHOP, 6=ROOK, 7=GOLD
const HUFFMAN_TABLE: [(u32, u8); 8] = [
    (0x00, 1), // NO_PIECE: 0
    (0x01, 2), // PAWN:     01
    (0x03, 4), // LANCE:    0011
    (0x0b, 4), // KNIGHT:   1011
    (0x07, 4), // SILVER:   0111
    (0x1f, 6), // BISHOP:   011111
    (0x3f, 6), // ROOK:     111111
    (0x0f, 5), // GOLD:     01111
];

/// 駒種インデックス（Huffman テーブル用）
const HUFFMAN_PAWN: usize = 1;
const HUFFMAN_LANCE: usize = 2;
const HUFFMAN_KNIGHT: usize = 3;
const HUFFMAN_SILVER: usize = 4;
const HUFFMAN_BISHOP: usize = 5;
const HUFFMAN_ROOK: usize = 6;
const HUFFMAN_GOLD: usize = 7;

// =============================================================================
// ビットストリーム
// =============================================================================

/// LSB-first ビットストリーム
pub struct BitStream<'a> {
    data: &'a [u8],
    bit_cursor: usize,
    /// ビット単位の上限（これ以上は読み出し不可）
    bit_limit: usize,
}

impl<'a> BitStream<'a> {
    /// 新しいビットストリームを作成
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, bit_cursor: 0, bit_limit: data.len() * 8 }
    }

    /// 現在のカーソル位置（ビット単位）
    #[inline]
    pub fn cursor(&self) -> usize {
        self.bit_cursor
    }

    /// 読み出し可能かどうか
    #[inline]
    pub fn can_read(&self) -> bool {
        self.bit_cursor < self.bit_limit
    }

    /// 1ビット読み出し（境界チェック付き）
    ///
    /// 境界を超えた場合は false を返す（安全なデフォルト）
    #[inline]
    pub fn read_bit(&mut self) -> bool {
        if self.bit_cursor >= self.bit_limit {
            return false;
        }
        let byte_pos = self.bit_cursor / 8;
        let bit_pos = self.bit_cursor % 8;
        let bit = (self.data[byte_pos] >> bit_pos) & 1;
        self.bit_cursor += 1;
        bit != 0
    }

    /// nビット読み出し（最大32ビット）
    #[inline]
    pub fn read_bits(&mut self, n: u8) -> u32 {
        let mut result = 0u32;
        for i in 0..n {
            if self.read_bit() {
                result |= 1 << i;
            }
        }
        result
    }
}

// =============================================================================
// PackedSfen (32バイト)
// =============================================================================

/// Huffman符号化された局面データ (32バイト)
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PackedSfen {
    pub data: [u8; 32],
}

impl PackedSfen {
    /// バイト配列への参照を取得
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.data
    }

    /// バイト配列への可変参照を取得
    pub fn as_bytes_mut(&mut self) -> &mut [u8; 32] {
        &mut self.data
    }
}

// =============================================================================
// PackedSfenValue (40バイト)
// =============================================================================

/// YaneuraOu の教師データ形式 (40バイト)
///
/// これが `SparseInputType::RequiredDataType` として使用される。
///
/// メモリレイアウト:
/// - bytes 0-31:  PackedSfen (32 bytes)
/// - bytes 32-33: score (i16, little-endian)
/// - bytes 34-35: move16 (u16, little-endian)
/// - bytes 36-37: game_ply (u16, little-endian)
/// - byte 38:     game_result (i8)
/// - byte 39:     padding (u8)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PackedSfenValue {
    data: [u8; 40],
}

impl Default for PackedSfenValue {
    fn default() -> Self {
        Self { data: [0u8; 40] }
    }
}

// Safety: PackedSfenValue is a plain byte array
unsafe impl Send for PackedSfenValue {}
unsafe impl Sync for PackedSfenValue {}

impl PackedSfenValue {
    /// PackedSfen 部分への参照を取得
    pub fn sfen(&self) -> &PackedSfen {
        // Safety: PackedSfen は [u8; 32] と同じレイアウト
        unsafe { &*(self.data.as_ptr() as *const PackedSfen) }
    }

    /// 評価値を取得（手番側視点）
    pub fn score(&self) -> i16 {
        i16::from_le_bytes([self.data[32], self.data[33]])
    }

    /// 指し手を取得
    pub fn move16(&self) -> u16 {
        u16::from_le_bytes([self.data[34], self.data[35]])
    }

    /// 手数を取得
    pub fn game_ply(&self) -> u16 {
        u16::from_le_bytes([self.data[36], self.data[37]])
    }

    /// 勝敗結果を取得
    /// 1=手番側の勝ち, 0=引き分け, -1=手番側の負け
    pub fn game_result(&self) -> i8 {
        self.data[38] as i8
    }

    /// バイトスライスへの参照を取得
    pub fn as_bytes(&self) -> &[u8; 40] {
        &self.data
    }

    /// バイトスライスへの可変参照を取得
    pub fn as_bytes_mut(&mut self) -> &mut [u8; 40] {
        &mut self.data
    }

    /// 局面をデコードして ShogiBoard を返す
    pub fn decode(&self) -> ShogiBoard {
        ShogiBoard::from_packed_sfen(self)
    }
}

// =============================================================================
// ShogiBoard - デコード済み局面
// =============================================================================

/// デコード済みの将棋局面
///
/// PackedSfenValue からデコードした結果を保持。
/// `map_features` で使用する。
#[derive(Clone)]
pub struct ShogiBoard {
    /// 盤面 (81マス)
    pub board: [Piece; 81],
    /// 先手の持ち駒
    pub black_hand: Hand,
    /// 後手の持ち駒
    pub white_hand: Hand,
    /// 手番
    pub side_to_move: Color,
    /// 先手玉の位置
    pub black_king_sq: Square,
    /// 後手玉の位置
    pub white_king_sq: Square,
    /// 評価値
    pub score: i16,
    /// 勝敗結果
    pub result: i8,
    /// 手数
    pub ply: u16,
}

impl Default for ShogiBoard {
    fn default() -> Self {
        Self {
            board: [Piece::NONE; 81],
            black_hand: Hand::EMPTY,
            white_hand: Hand::EMPTY,
            side_to_move: Color::Black,
            black_king_sq: Square::NONE,
            white_king_sq: Square::NONE,
            score: 0,
            result: 0,
            ply: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct CheckRay {
    near: u16,
    far: u16,
    squares: [u8; 8],
    len: u8,
}

// Directions are relative to the side to move. The first occupied square
// blocks the ray even when its piece cannot attack the king.
static CHECK_RAYS: [[CheckRay; 10]; 162] = {
    use PieceType::*;
    let gold = (1 << Gold as u8) | (1 << ProPawn as u8) | (1 << ProLance as u8)
        | (1 << ProKnight as u8) | (1 << ProSilver as u8);
    let mut table = [[CheckRay { near: 0, far: 0, squares: [0; 8], len: 0 }; 10]; 162];
    let mut k = 0;
    while k < 162 {
        let forward = if k < 81 { -1 } else { 1 };
        let dirs = [(-1,2), (1,2), (-1,1), (0,1), (1,1), (-1,0), (1,0), (-1,-1), (0,-1), (1,-1)];
        let mut d = 0;
        while d < dirs.len() {
            let (dx, dy) = dirs[d];
            let ray = &mut table[k][d];
            if dy == 2 {
                ray.near = 1 << Knight as u8;
            } else {
                let diagonal = dx != 0 && dy != 0;
                ray.far = if diagonal { (1 << Bishop as u8) | (1 << Horse as u8) }
                    else { (1 << Rook as u8) | (1 << Dragon as u8) };
                if dx == 0 && dy == 1 { ray.far |= 1 << Lance as u8; }
                ray.near = ray.far | (1 << King as u8) | (1 << Horse as u8) | (1 << Dragon as u8);
                if dx == 0 && dy == 1 { ray.near |= 1 << Pawn as u8; }
                if diagonal || dy == 1 { ray.near |= 1 << Silver as u8; }
                if !diagonal || dy == 1 { ray.near |= gold; }
            }
            let mut x = (k % 81 / 9) as i32 + dx;
            let mut y = (k % 9) as i32 + dy * forward;
            while x >= 0 && x < 9 && y >= 0 && y < 9 {
                ray.squares[ray.len as usize] = (x * 9 + y) as u8;
                ray.len += 1;
                if dy == 2 { break; }
                x += dx;
                y += dy * forward;
            }
            if ray.len == 0 { ray.near = 0; }
            d += 1;
        }
        k += 1;
    }
    table
};

impl ShogiBoard {
    /// PackedSfenValue からデコード
    pub fn from_packed_sfen(psv: &PackedSfenValue) -> Self {
        let mut board =
            ShogiBoard { score: psv.score(), result: psv.game_result(), ply: psv.game_ply(), ..Default::default() };

        // Keep the word-sized lookups in decode_board_run and next_symbol
        // available near the last byte without reading the next record.
        // Zero bits match read_bit beyond EOF, including a truncated piece.
        // Only the original 256 bits may start a hand symbol (zero encodes
        // a pawn). The temporary stream is local and its cursor never escapes.
        let mut padded = [0; 48];
        padded[..32].copy_from_slice(&psv.sfen().data);
        let mut stream = BitStream::new(&padded);

        // Bits 0, 1..=7 and 8..=14 encode side, black king and white king.
        let header = u16::from_le_bytes([padded[0], padded[1]]);
        board.side_to_move = if header & 1 != 0 { Color::White } else { Color::Black };
        let black_king_idx = ((header >> 1) & 127) as u8;
        let white_king_idx = ((header >> 8) & 127) as u8;
        stream.bit_cursor = 15;

        board.black_king_sq = Square(black_king_idx);
        board.white_king_sq = Square(white_king_idx);

        // Decode one contiguous run, then open the slots omitted by PSV.
        // Equal king indices consume one slot, and off-board kings consume none.
        let lo = black_king_idx.min(white_king_idx).min(81) as usize;
        let hi = black_king_idx.max(white_king_idx).min(81) as usize;
        let gaps = usize::from(lo < 81) + usize::from(hi < 81 && hi != lo);
        decode_board_run(&mut stream, &mut board.board[gaps..]);
        if gaps != 0 {
            board.board.copy_within(gaps..gaps + lo, 0);
            if gaps == 2 {
                board.board.copy_within(lo + 2..hi + 1, lo + 1);
            }
        }
        if black_king_idx < 81 {
            board.board[black_king_idx as usize] = Piece::new(Color::Black, PieceType::King);
        }
        if white_king_idx < 81 {
            board.board[white_king_idx as usize] = Piece::new(Color::White, PieceType::King);
        }

        // 4. 持ち駒・駒箱 (Huffman符号、256bitまで)
        while stream.cursor() < 256 {
            let (piece, is_piecebox) = decode_hand_piece(&mut stream);

            // 駒箱の駒は無視（駒落ち対応）
            if is_piecebox {
                continue;
            }

            // 持ち駒に追加
            let pt = piece.piece_type;
            match piece.color {
                Color::Black => board.black_hand.add(pt, 1),
                Color::White => board.white_hand.add(pt, 1),
            }
        }

        board
    }

    /// 指定マスの駒を取得
    #[inline]
    pub fn piece_on(&self, sq: Square) -> Piece {
        self.board[sq.index()]
    }

    /// 指定色の玉位置を取得
    #[inline]
    pub fn king_square(&self, color: Color) -> Square {
        match color {
            Color::Black => self.black_king_sq,
            Color::White => self.white_king_sq,
        }
    }

    /// Whether the side to move is in check. Scan outwards from its king,
    /// stopping at the first occupied square on each ray.
    pub fn in_check(&self) -> bool {
        let king = self.king_square(self.side_to_move);
        if !king.is_valid() { return false; }
        let rays = &CHECK_RAYS[self.side_to_move as usize * 81 + king.index()];
        // Test both knight origins and all adjacent squares without
        // branching on each occupant. Only empty neighbours can expose
        // a distant slider. Off-board origins have a zero near mask.
        let mut open = 0u32;
        let mut check = false;
        for (i, ray) in rays.iter().enumerate() {
            let p = self.board[ray.squares[0] as usize];
            check |= (p.color != self.side_to_move) & (ray.near & (1 << p.piece_type as u8) != 0);
            open |= u32::from(p.is_none() & (ray.len > 1)) << i;
        }
        if check { return true; }
        while open != 0 {
            let ray = &rays[open.trailing_zeros() as usize];
            open &= open - 1;
            for &sq in &ray.squares[1..ray.len as usize] {
                let p = self.board[sq as usize];
                if p.is_some() {
                    if p.color != self.side_to_move && ray.far & (1 << p.piece_type as u8) != 0 { return true; }
                    break;
                }
            }
        }
        false
    }


    /// 指定色の持ち駒を取得
    #[inline]
    pub fn hand(&self, color: Color) -> &Hand {
        match color {
            Color::Black => &self.black_hand,
            Color::White => &self.white_hand,
        }
    }

    /// 盤上の指定色・駒種の駒を列挙
    pub fn pieces(&self, color: Color, pt: PieceType) -> impl Iterator<Item = Square> + '_ {
        self.board
            .iter()
            .enumerate()
            .filter(move |(_, p)| p.color == color && p.piece_type == pt)
            .map(|(i, _)| Square(i as u8))
    }
}

// =============================================================================
// Huffman デコード
// =============================================================================

/// Huffman 符号インデックスから PieceType に変換
fn huffman_index_to_piece_type(idx: usize) -> PieceType {
    match idx {
        HUFFMAN_PAWN => PieceType::Pawn,
        HUFFMAN_LANCE => PieceType::Lance,
        HUFFMAN_KNIGHT => PieceType::Knight,
        HUFFMAN_SILVER => PieceType::Silver,
        HUFFMAN_BISHOP => PieceType::Bishop,
        HUFFMAN_ROOK => PieceType::Rook,
        HUFFMAN_GOLD => PieceType::Gold,
        _ => PieceType::None,
    }
}

// Both board and hand symbols fit in eight bits, including color and promotion.
// Generate the lookup table from the bit decoder to keep one source of truth.
type Symbols = [(Piece, bool, u8); 256];

fn symbol_table(decode: fn(&mut BitStream) -> (Piece, bool)) -> Symbols {
    std::array::from_fn(|byte| {
        let data = [byte as u8];
        let mut stream = BitStream::new(&data);
        let (piece, boxed) = decode(&mut stream);
        (piece, boxed, stream.cursor() as u8)
    })
}

#[inline]
fn next_symbol(stream: &mut BitStream, table: &Symbols) -> Option<(Piece, bool)> {
    let i = stream.bit_cursor / 8;
    let bytes = stream.data.get(i..i + 2)?;
    let window = u16::from_le_bytes([bytes[0], bytes[1]]);
    let index = (window >> (stream.bit_cursor % 8)) as u8;
    let (piece, boxed, bits) = table[index as usize];
    stream.bit_cursor += bits as usize;
    Some((piece, boxed))
}

/// 盤上の駒をデコード
///
/// YaneuraOu sfen_packer.cpp の read_board_piece_from_stream() に準拠。
/// 形式: Huffman符号 + 成りbit(金以外) + 先後bit
#[inline]
pub(crate) fn decode_board_piece(stream: &mut BitStream) -> Piece {
    static BOARD: std::sync::LazyLock<Symbols> =
        std::sync::LazyLock::new(|| symbol_table(|s| (decode_board_piece_bits(s), false)));
    match next_symbol(stream, &BOARD) {
        Some((piece, _)) => piece,
        None => decode_board_piece_bits(stream),
    }
}

// A 12-bit prefix covers up to four complete squares. The table writes
// four slots but advances only by complete symbols. Subsequent iterations
// overwrite any unused slots before returning. King slots are inserted after decoding.
#[inline]
fn decode_board_run(stream: &mut BitStream, out: &mut [Piece]) {
    const N: usize = 4;
    static RUNS: std::sync::LazyLock<[([Piece; N], u8, u8); 4096]> = std::sync::LazyLock::new(|| {
        std::array::from_fn(|prefix| {
            let bytes = (prefix as u32).to_le_bytes();
            let mut s = BitStream::new(&bytes);
            let mut pieces = [Piece::NONE; N];
            let mut bits = 0;
            let mut count = 0;
            for slot in &mut pieces {
                let piece = decode_board_piece_bits(&mut s);
                if s.cursor() > 12 { break; }
                *slot = piece;
                bits = s.cursor() as u8;
                count += 1;
            }
            (pieces, bits, count)
        })
    });
    let table = &*RUNS;
    let mut pos = 0;
    // A word contains at least 57 usable bits at any bit alignment.
    // Four successive 12-bit lookups can share the same unaligned load.
    while pos + 4 * N <= out.len() {
        let i = stream.bit_cursor / 8;
        let Some(bytes) = stream.data.get(i..i + 8) else { break };
        let mut window = u64::from_le_bytes(bytes.try_into().unwrap()) >> (stream.bit_cursor % 8);
        for _ in 0..4 {
            let (pieces, bits, count) = table[(window & 4095) as usize];
            out[pos..pos+N].copy_from_slice(&pieces);
            pos += count as usize;
            stream.bit_cursor += bits as usize;
            window >>= bits;
        }
    }
    while pos + N <= out.len() {
        let i = stream.bit_cursor / 8;
        // Use one unaligned word load. Decode the tail one symbol at a
        // time when the word would cross the end of this record.
        let Some(bytes) = stream.data.get(i..i + 4) else { break };
        let window = u32::from_le_bytes(bytes.try_into().unwrap());
        let (pieces, bits, count) = table[((window >> (stream.bit_cursor % 8)) & 4095) as usize];
        out[pos..pos+N].copy_from_slice(&pieces);
        pos += count as usize;
        stream.bit_cursor += bits as usize;
    }
    for piece in &mut out[pos..] {
        *piece = decode_board_piece(stream);
    }
}

fn decode_board_piece_bits(stream: &mut BitStream) -> Piece {
    // Huffman 符号をデコードして駒種を取得
    let mut code = 0u32;
    let mut bits = 0u8;

    loop {
        code |= (stream.read_bit() as u32) << bits;
        bits += 1;

        // テーブルから一致するエントリを探す
        for (idx, &(pattern, len)) in HUFFMAN_TABLE.iter().enumerate() {
            if bits == len && code == pattern {
                if idx == 0 {
                    // NO_PIECE
                    return Piece::NONE;
                }

                let base_pt = huffman_index_to_piece_type(idx);

                // 成りフラグ（金以外）
                let promoted = if idx != HUFFMAN_GOLD { stream.read_bit() } else { false };

                // 先後フラグ
                let color = if stream.read_bit() { Color::White } else { Color::Black };

                let pt = if promoted { base_pt.promote() } else { base_pt };
                return Piece::new(color, pt);
            }
        }

        // 最大6ビット
        if bits > 6 {
            return Piece::NONE;
        }
    }
}

/// 手駒をデコード
///
/// YaneuraOu sfen_packer.cpp の read_hand_piece_from_stream() に準拠。
/// 形式: Huffman符号(bit0を除く) + 成りbit(金以外、駒箱判定用) + 先後bit
///
/// 戻り値: (駒, 駒箱フラグ)
/// - 駒箱フラグが true の場合、その駒は持ち駒ではなく駒箱の駒
#[inline]
pub(crate) fn decode_hand_piece(stream: &mut BitStream) -> (Piece, bool) {
    static HAND: std::sync::LazyLock<Symbols> = std::sync::LazyLock::new(|| symbol_table(decode_hand_piece_bits));
    next_symbol(stream, &HAND).unwrap_or_else(|| decode_hand_piece_bits(stream))
}

fn decode_hand_piece_bits(stream: &mut BitStream) -> (Piece, bool) {
    // 手駒の Huffman 符号は盤上より1ビット少ない（bit0 を省略）
    let mut code = 0u32;
    let mut bits = 0u8;

    loop {
        code |= (stream.read_bit() as u32) << bits;
        bits += 1;

        for (idx, &(pattern, len)) in HUFFMAN_TABLE.iter().enumerate() {
            // 手駒: pattern >> 1, len - 1
            if idx == 0 {
                continue; // NO_PIECE は手駒にない
            }

            let hand_pattern = pattern >> 1;
            let hand_len = len - 1;

            if bits == hand_len && code == hand_pattern {
                let base_pt = huffman_index_to_piece_type(idx);

                // 成りフラグ（金以外）
                // これが true なら駒箱の駒
                let is_piecebox = if idx != HUFFMAN_GOLD { stream.read_bit() } else { false };

                // 先後フラグ
                let color = if stream.read_bit() { Color::White } else { Color::Black };

                let piece = Piece::new(color, base_pt);
                return (piece, is_piecebox);
            }
        }

        if bits > 5 {
            // エラー: 不正な符号
            return (Piece::NONE, false);
        }
    }
}

// =============================================================================
// DirectSequentialDataLoader 対応
// =============================================================================

/// PackedSfenValue は固定長で transmute 可能
///
/// # Safety
/// - `#[repr(C)]` でメモリレイアウトが固定
/// - 40バイト固定長
/// - 任意のビットパターンでもパニックしない
unsafe impl crate::value::loader::CanBeDirectlySequentiallyLoaded for PackedSfenValue {}

/// LoadableDataType 実装
impl crate::value::loader::LoadableDataType for PackedSfenValue {
    fn score(&self) -> i16 {
        PackedSfenValue::score(self)
    }

    fn result(&self) -> crate::value::loader::GameResult {
        match self.game_result() {
            r if r > 0 => crate::value::loader::GameResult::Win,
            r if r < 0 => crate::value::loader::GameResult::Loss,
            _ => crate::value::loader::GameResult::Draw,
        }
    }
}

// =============================================================================
// テスト
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_psv_decode_matches_symbol_stream_for_all_king_slots() {
        let mut state = 0x5329_a4f1u32;
        for black in 0..128u8 {
            for white in 0..128u8 {
                let mut psv = PackedSfenValue::default();
                for b in &mut psv.data[..32] {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    *b = (state >> 24) as u8;
                }
                psv.data[0] = (black << 1) | (psv.data[0] & 1);
                psv.data[1] = white | (psv.data[1] & 128);
                let board = psv.decode();
                let mut bits = BitStream::new(&psv.sfen().data);
                assert_eq!(board.side_to_move, if bits.read_bit() { Color::White } else { Color::Black });
                assert_eq!(board.black_king_sq, Square(bits.read_bits(7) as u8));
                assert_eq!(board.white_king_sq, Square(bits.read_bits(7) as u8));
                for sq in 0..81u8 {
                    let expected = if sq == white {
                        Piece::new(Color::White, PieceType::King)
                    } else if sq == black {
                        Piece::new(Color::Black, PieceType::King)
                    } else {
                        decode_board_piece_bits(&mut bits)
                    };
                    assert_eq!(board.board[sq as usize], expected, "kings {black}/{white}, sq {sq}");
                }
                let mut hands = [Hand::EMPTY; 2];
                while bits.cursor() < 256 {
                    let (piece, boxed) = decode_hand_piece_bits(&mut bits);
                    if !boxed { hands[piece.color as usize].add(piece.piece_type, 1); }
                }
                assert_eq!(board.black_hand.counts, hands[0].counts);
                assert_eq!(board.white_hand.counts, hands[1].counts);
            }
        }
    }

    #[test]
    fn board_runs_preserve_cursor_for_every_prefix_and_alignment() {
        for prefix in 0u32..4096 {
            for shift in 0..8 {
                // Bits after the prefix can complete a piece in the next lookup.
                let data = ((prefix | 0x1555_5000) << shift).to_le_bytes();
                let mut fast = BitStream::new(&data);
                fast.bit_cursor = shift;
                let mut slow = BitStream::new(&data);
                slow.bit_cursor = shift;
                let mut out = [Piece::NONE; 4];
                decode_board_run(&mut fast, &mut out);
                for piece in out {
                    assert_eq!(piece, decode_board_piece_bits(&mut slow));
                }
                assert_eq!(fast.cursor(), slow.cursor());
            }
        }
    }

    #[test]
    fn board_runs_match_single_symbol_decoder() {
        for word in 0..=u16::MAX {
            let data = (u32::from(word) * 65537).to_le_bytes();
            let mut fast = BitStream::new(&data);
            let mut slow = BitStream::new(&data);
            fast.bit_cursor = usize::from(word % 8);
            slow.bit_cursor = fast.cursor();
            let mut out = [Piece::NONE; 12];
            for run in out.chunks_mut(usize::from(word % 11) + 1) {
                decode_board_run(&mut fast, run);
                for &piece in run.iter() {
                    assert_eq!(piece, decode_board_piece_bits(&mut slow));
                }
                assert_eq!(fast.cursor(), slow.cursor());
            }
        }
    }

    #[test]
    fn symbol_tables_match_bit_decoder_at_every_alignment() {
        for word in 0..=u16::MAX {
            let data = word.to_le_bytes();
            for offset in 0..=16 {
                let mut fast = BitStream::new(&data);
                let mut slow = BitStream::new(&data);
                fast.bit_cursor = offset;
                slow.bit_cursor = offset;
                assert_eq!(decode_board_piece(&mut fast), decode_board_piece_bits(&mut slow));
                assert_eq!(fast.cursor(), slow.cursor());
                fast.bit_cursor = offset;
                slow.bit_cursor = offset;
                assert_eq!(decode_hand_piece(&mut fast), decode_hand_piece_bits(&mut slow));
                assert_eq!(fast.cursor(), slow.cursor());
            }
        }
    }

    // Original coordinate scan, independent of the precomputed rays.
    fn scan_check(board: &ShogiBoard) -> bool {
        use PieceType::*;
        let king = board.king_square(board.side_to_move);
        if !king.is_valid() { return false; }
        let enemy = board.side_to_move.opponent();
        let forward = if board.side_to_move == Color::Black { -1i8 } else { 1 };
        let (file, rank) = (king.file() as i8, king.rank() as i8);
        let at = |x: i8, y: i8| board.board[x as usize * 9 + y as usize];
        for dx in [-1, 1] {
            let (x, y) = (file + dx, rank + 2 * forward);
            if (0..9).contains(&x) && (0..9).contains(&y) && at(x,y) == Piece::new(enemy, Knight) {
                return true;
            }
        }
        for (dx, dy) in [(-1,-1), (0,-1), (1,-1), (-1,0), (1,0), (-1,1), (0,1), (1,1)] {
            let diagonal = dx != 0 && dy != 0;
            let mut x = file + dx;
            let mut y = rank + dy;
            let mut adjacent = true;
            while (0..9).contains(&x) && (0..9).contains(&y) {
                let p = at(x, y);
                if p.is_some() {
                    if p.color == enemy && match p.piece_type {
                        Rook => !diagonal,
                        Bishop => diagonal,
                        Dragon => !diagonal || adjacent,
                        Horse => diagonal || adjacent,
                        Lance => dx == 0 && dy == forward,
                        King => adjacent,
                        Pawn => adjacent && dx == 0 && dy == forward,
                        Silver => adjacent && (diagonal || dy == forward),
                        Gold | ProPawn | ProLance | ProKnight | ProSilver =>
                            adjacent && (!diagonal || dy == forward),
                        _ => false,
                    } { return true; }
                    break;
                }
                adjacent = false;
                x += dx;
                y += dy;
            }
        }
        false
    }

    #[test]
    fn check_rays_match_scan_for_every_origin_and_piece() {
        for side in [Color::Black, Color::White] {
            for k in 0..81 {
                let mut b = ShogiBoard { side_to_move: side, black_king_sq: Square(k),
                    white_king_sq: Square(k), ..Default::default() };
                for sq in 0..81 {
                    for pt in 1..=PieceType::Dragon as u8 {
                        for color in [Color::Black, Color::White] {
                            b.board[sq] = Piece::new(color, PieceType::from_u8(pt));
                            assert_eq!(b.in_check(), scan_check(&b), "{side:?} {k} {sq} {pt} {color:?}");
                        }
                    }
                    b.board[sq] = Piece::NONE;
                }
            }
        }
    }

    #[test]
    fn in_check_directions_promotions_and_blockers() {
        use PieceType::*;
        for side in [Color::Black, Color::White] {
            let mut b = ShogiBoard { side_to_move: side, black_king_sq: Square::new(4,4),
                white_king_sq: Square::new(4,4), ..Default::default() };
            let rank = |r: u8| if side == Color::Black { r } else { 8 - r };
            for (pt, x, y, expected) in [
                (Pawn,4,3,true), (Pawn,4,5,false), (Lance,4,0,true), (Lance,4,8,false),
                (Knight,3,2,true), (Knight,5,2,true), (Knight,3,6,false),
                (Silver,3,5,true), (Silver,3,4,false), (Gold,5,5,false), (Gold,5,4,true),
                (ProPawn,5,3,true), (ProLance,4,1,false), (ProKnight,5,2,false), (ProSilver,5,5,false),
                (Bishop,8,8,true), (Rook,0,4,true), (Dragon,3,3,true), (Dragon,2,2,false),
                (Horse,4,3,true), (Horse,4,2,false), (King,4,5,true)
            ] {
                let sq = Square::new(x, rank(y)).index();
                b.board[sq] = Piece::new(side.opponent(), pt);
                assert_eq!(b.in_check(), expected, "{side:?} {pt:?} {x} {y}");
                b.board[sq] = Piece::new(side, pt);
                assert!(!b.in_check());
                b.board[sq] = Piece::NONE;
            }
            b.board[Square::new(8,8).index()] = Piece::new(side.opponent(), Horse);
            b.board[Square::new(6,6).index()] = Piece::new(side, Pawn);
            assert!(!b.in_check());
        }
    }

    #[test]
    fn test_packed_sfen_value_size() {
        assert_eq!(std::mem::size_of::<PackedSfenValue>(), 40);
    }

    #[test]
    fn test_packed_sfen_size() {
        assert_eq!(std::mem::size_of::<PackedSfen>(), 32);
    }

    #[test]
    fn test_bitstream_read_bits() {
        let data = [0b10101010, 0b11001100];
        let mut stream = BitStream::new(&data);

        // 0b10101010 の bit0-3 = 0,1,0,1 → result に bit 順に格納 → 0b1010 = 10
        assert_eq!(stream.read_bits(4), 0b1010);

        // 0b10101010 の bit4-7 = 0,1,0,1 → 0b1010 = 10
        assert_eq!(stream.read_bits(4), 0b1010);

        // 0b11001100 の bit0-3 = 0,0,1,1 → 0b1100 = 12
        assert_eq!(stream.read_bits(4), 0b1100);

        // 0b11001100 の bit4-7 = 0,0,1,1 → 0b1100 = 12
        assert_eq!(stream.read_bits(4), 0b1100);
    }

    #[test]
    fn test_bitstream_cursor() {
        let data = [0u8; 32];
        let mut stream = BitStream::new(&data);

        assert_eq!(stream.cursor(), 0);
        stream.read_bit();
        assert_eq!(stream.cursor(), 1);
        stream.read_bits(7);
        assert_eq!(stream.cursor(), 8);
        stream.read_bits(7);
        assert_eq!(stream.cursor(), 15);
    }

    #[test]
    fn test_packed_sfen_value_accessors() {
        let mut psv = PackedSfenValue::default();
        // score = 0x1234 at bytes 32-33
        psv.data[32] = 0x34;
        psv.data[33] = 0x12;
        // game_ply = 0x0056 at bytes 36-37
        psv.data[36] = 0x56;
        psv.data[37] = 0x00;
        // game_result = -1 at byte 38
        psv.data[38] = 0xFF; // -1 as i8

        assert_eq!(psv.score(), 0x1234);
        assert_eq!(psv.game_ply(), 0x0056);
        assert_eq!(psv.game_result(), -1);
    }

    #[test]
    fn test_huffman_decode_empty() {
        // 空マス: 0
        let data = [0b00000000u8; 32];
        let mut stream = BitStream::new(&data);

        let piece = decode_board_piece(&mut stream);
        assert_eq!(piece, Piece::NONE);
        assert_eq!(stream.cursor(), 1);
    }

    #[test]
    fn test_huffman_decode_pawn() {
        // 先手歩: 01 (PAWN) + 0 (不成) + 0 (先手) = 0001
        // LSB first: bit0=1, bit1=0, bit2=0, bit3=0 → 0b0001
        let data = [0b00000001u8, 0u8, 0u8, 0u8];
        let mut stream = BitStream::new(&data);

        let piece = decode_board_piece(&mut stream);
        assert_eq!(piece.piece_type, PieceType::Pawn);
        assert_eq!(piece.color, Color::Black);
    }

    #[test]
    fn test_huffman_decode_promoted_pawn() {
        // 後手と金: 01 (PAWN) + 1 (成り) + 1 (後手) = 1101
        // LSB first: bit0=1, bit1=0, bit2=1, bit3=1 → 0b1101
        let data = [0b00001101u8, 0u8, 0u8, 0u8];
        let mut stream = BitStream::new(&data);

        let piece = decode_board_piece(&mut stream);
        assert_eq!(piece.piece_type, PieceType::ProPawn);
        assert_eq!(piece.color, Color::White);
    }

    #[test]
    fn test_huffman_decode_gold() {
        // 先手金: 01111 (GOLD) + 0 (先手) = 001111
        // LSB first: 1,1,1,1,0,0 → 0b001111
        let data = [0b00001111u8, 0u8, 0u8, 0u8];
        let mut stream = BitStream::new(&data);

        let piece = decode_board_piece(&mut stream);
        assert_eq!(piece.piece_type, PieceType::Gold);
        assert_eq!(piece.color, Color::Black);
    }

    #[test]
    fn test_bitstream_oob_protection() {
        // 2バイト = 16ビットのデータ
        let data = [0xFF, 0xFF];
        let mut stream = BitStream::new(&data);

        // 16ビット読み出し可能
        for _ in 0..16 {
            assert!(stream.can_read());
            stream.read_bit();
        }

        // 17ビット目以降は読み出し不可（false を返す）
        assert!(!stream.can_read());
        assert!(!stream.read_bit()); // OOB だが panic しない
        assert!(!stream.read_bit());
    }

    #[test]
    fn test_decode_hand_piece_pawn() {
        // 手駒の歩: 盤上歩の Huffman 符号 "01" から bit0 を除いた "0" + 成りbit(0) + 先後bit(0)
        // = 00 (2ビット)
        // LSB first: bit0=0, bit1=0 → 0b00
        let data = [0b00000000u8; 32];
        let mut stream = BitStream::new(&data);

        let (piece, is_piecebox) = decode_hand_piece(&mut stream);
        assert_eq!(piece.piece_type, PieceType::Pawn);
        assert_eq!(piece.color, Color::Black);
        assert!(!is_piecebox);
    }

    #[test]
    fn test_decode_hand_piece_gold() {
        // 手駒の金: 盤上金の Huffman 符号 "01111" から bit0 を除いた "0111" + 先後bit(0)
        // 0111 (code) = bit0=1, bit1=1, bit2=1, bit3=0
        // 先後bit = bit4 = 0 (Black)
        // バイト: 0b000_0_0111 = 0b00000111 = 7
        let data = [0b00000111u8; 32];
        let mut stream = BitStream::new(&data);

        let (piece, is_piecebox) = decode_hand_piece(&mut stream);
        assert_eq!(piece.piece_type, PieceType::Gold);
        assert_eq!(piece.color, Color::Black);
        assert!(!is_piecebox);
    }

    #[test]
    fn test_decode_hand_piece_piecebox_pawn() {
        // 駒箱の歩: "0" (歩の手駒符号) + 成りbit(1=駒箱) + 先後bit(0)
        // 0 (code) = bit0 = 0
        // 成りbit = bit1 = 1 (駒箱)
        // 先後bit = bit2 = 0 (Black)
        // バイト: 0b00000_0_1_0 = 0b00000010 = 2
        let data = [0b00000010u8; 32];
        let mut stream = BitStream::new(&data);

        let (piece, is_piecebox) = decode_hand_piece(&mut stream);
        assert_eq!(piece.piece_type, PieceType::Pawn);
        assert_eq!(piece.color, Color::Black);
        assert!(is_piecebox); // 駒箱フラグが立っている
    }

    #[test]
    fn test_decode_hand_piece_piecebox_rook() {
        // 駒箱の飛: 盤上飛の Huffman "111111" から bit0 除去 → "11111" + 成りbit(1=駒箱) + 先後bit(0)
        // 11111 (code) = bit0-4 = 1,1,1,1,1
        // 成りbit = bit5 = 1 (駒箱)
        // 先後bit = bit6 = 0 (Black)
        // バイト: 0b0_0_1_11111 = 0b00111111 = 63
        let data = [0b00111111u8; 32];
        let mut stream = BitStream::new(&data);

        let (piece, is_piecebox) = decode_hand_piece(&mut stream);
        assert_eq!(piece.piece_type, PieceType::Rook);
        assert_eq!(piece.color, Color::Black);
        assert!(is_piecebox);
    }

    #[test]
    fn test_hand_decode_cursor_256_boundary() {
        // 256ビット境界のテスト
        // 手駒ループは cursor < 256 でループするので、
        // 256ビットちょうどで終了することを確認

        let data = [0u8; 32];
        // 全て空マス符号 "0" で埋める（1ビット×256=256ビット）
        // これにより cursor が 256 に到達して終了

        let mut stream = BitStream::new(&data);

        // 256ビット読み出し
        for _ in 0..256 {
            stream.read_bit();
        }
        assert_eq!(stream.cursor(), 256);
        assert!(!stream.can_read()); // これ以上読めない

        // OOB アクセスしても panic しない
        assert!(!stream.read_bit());
    }
}
