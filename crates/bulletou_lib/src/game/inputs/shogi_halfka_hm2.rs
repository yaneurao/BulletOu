//! ShogiHalfKaHm2 - 将棋用 HalfKA_hm2 特徴量 (strict v2)
//!
//! やねうら王 `Features::HalfKA_hm2` (`features/half_ka_hm2.{h,cpp}`) と byte-for-byte
//! 一致する HalfKA + half-mirror 特徴量。**後手玉を自玉の plane に collapse** することで
//! v1 (`ShogiHalfKaHm1`) より入力次元を ~4.7% 削減する。SFNNwoPSQT-1536 で実際に使われる
//! のはこの v2 系。
//!
//! - キングバケット: **45** (= 5 筋 × 9 段、玉が 6 筋以降のとき file-mirror)
//! - 駒入力数: **1629** (= `e_king`、両玉を同じ 81 マス plane に投影)
//! - 入力次元: **73,305** (= 45 × 1629)
//! - 最大アクティブ特徴: 40 (全駒)
//! - feature hash: `0x7f234cb8` (= `0x7f234cb9 ^ 1` for `Side::kFriend`)
//!
//! v1 (`ShogiHalfKaHm1`) との違いは index 計算式のみ:
//! - v1: `index = fe_end2 × sq_k + p` (両玉を別 plane に保持、dim=76,950)
//! - **v2**: `index = e_king × sq_k + (p >= e_king ? p - SQ_NB : p)` (後手玉を自玉 plane に collapse、dim=73,305)

use super::SparseInputType;
use crate::shogi::{
    BonaPiece, PackedSfenValue, ShogiBoard,
    bona_piece::{E_KING, F_KING, FE_HAND_END, PIECE_BASE},
    types::{BOARD_PIECE_TYPES, Color, HAND_PIECE_TYPES, Square},
};

// =============================================================================
// 定数
// =============================================================================

/// nnue-pytorch / YaneuraOu 互換の特徴量 hash (HalfKA_hm2, Friend)。
/// C++ 側: `0x7f234cb9u ^ Side::kFriend(=1)` = `0x7f234cb8`.
pub const FEATURE_HASH_HALFKA_HM2: u32 = 0x7f234cb8;

/// キングバケット数 (5 筋 × 9 段)。玉が file >= 5 なら file-mirror で 0..=4 に畳む。
pub const NUM_KING_BUCKETS: usize = 5 * 9;

/// 駒入力数 (= `e_king` = 1629)。両玉を **同じ 81 マス plane** に投影するため
/// v1 より SQ_NB (= 81) 小さい。
pub const PIECE_INPUTS: usize = E_KING as usize;

/// HalfKA_hm2 の総入力次元 = 45 × 1629 = **73,305**.
pub const HALFKA_HM2_DIMENSIONS: usize = NUM_KING_BUCKETS * PIECE_INPUTS;

/// 最大アクティブ特徴数 (= `PIECE_NUMBER_NB` = 40 駒全部、両玉含む)。
pub const MAX_ACTIVE_FEATURES: usize = 40;

// =============================================================================
// ShogiHalfKaHm2 特徴量型
// =============================================================================

/// ShogiHalfKaHm2 特徴量 (strict v2)。
///
/// やねうら王 `HalfKA_hm2<Side::kFriend>` と完全互換。後手玉 BonaPiece を
/// 自玉 plane に collapse する点が v1 (`ShogiHalfKaHm1`) との違い。
/// やねうら王 `YANEURAOU_ENGINE_NNUE_SFNNwoP1536` ビルドで使われる正規の入力特徴量。
#[derive(Clone, Copy, Debug, Default)]
pub struct ShogiHalfKaHm2;

impl SparseInputType for ShogiHalfKaHm2 {
    type RequiredDataType = PackedSfenValue;

    fn num_inputs(&self) -> usize {
        HALFKA_HM2_DIMENSIONS
    }

    fn max_active(&self) -> usize {
        MAX_ACTIVE_FEATURES
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &Self::RequiredDataType, f: F) {
        let board = ShogiBoard::from_packed_sfen(pos);
        map_halfka_hm2_features(&board, f);
    }

    fn shorthand(&self) -> String {
        "shogi-73305x45-hm2".to_string()
    }

    fn description(&self) -> String {
        "Shogi HalfKA_hm2: 45 king buckets (file-mirror), 1629 piece inputs (enemy king collapsed onto friend plane)"
            .to_string()
    }
}

// =============================================================================
// インデックス計算
// =============================================================================

/// 81 マス (file*9+rank) の file 反転。
#[inline]
fn mirror_file_idx(sq_idx: usize) -> usize {
    let file = sq_idx / 9;
    let rank = sq_idx % 9;
    (8 - file) * 9 + rank
}

/// HalfKA_hm2 のインデックス計算。
///
/// `king_sq_idx`: 視点反転済みの玉位置 (0..=80)。
/// `bp`: 視点反転済みの BonaPiece 値 (0..=1709、両王の plane を含む入力)。
///
/// 2 段階の畳み込み:
/// 1. **File-mirror**: 玉 file >= 5 なら玉位置と盤上駒/王 BonaPiece の sq を mirror
/// 2. **King-plane collapse**: 敵王 BonaPiece (>= e_king) を SQ_NB だけ前にずらして
///    友軍王 plane (= f_king..e_king) に投影
#[inline]
fn halfka_hm2_index(king_sq_idx: usize, bp: usize) -> usize {
    // 1. File-mirror (v1 と同じロジック)
    let (eff_king, mut eff_bp) = if king_sq_idx / 9 >= 5 {
        let mirrored_king = mirror_file_idx(king_sq_idx);
        let mirrored_bp = if bp >= FE_HAND_END {
            let offset = bp - FE_HAND_END;
            let piece_idx = offset / 81;
            let sq = offset % 81;
            FE_HAND_END + piece_idx * 81 + mirror_file_idx(sq)
        } else {
            bp
        };
        (mirrored_king, mirrored_bp)
    } else {
        (king_sq_idx, bp)
    };

    // 2. King-plane collapse: 敵王 (>= e_king) を自玉 plane に投影
    if eff_bp >= E_KING as usize {
        eff_bp -= 81;
    }

    // eff_king は file ∈ {0..=4}, rank ∈ {0..=8} なので file*9+rank ∈ {0..=44}。
    // eff_bp は collapse 後 0..=1628 (= e_king-1) の範囲。
    // HALFKA_HM2_DIMENSIONS = 45 × 1629 に収まる。
    eff_king * PIECE_INPUTS + eff_bp
}

// =============================================================================
// 特徴量列挙
// =============================================================================

/// HalfKA_hm2 特徴量を (stm, nstm) ペアで列挙する。
pub(crate) fn fill_halfka_hm2_feature_indices_from_board(
    board: &ShogiBoard, stm: &mut [i32], nstm: &mut [i32],
) -> (usize, usize) {
    fill_halfka_hm2_grouped(board, &group_board_squares(board), stm, nstm)
}

pub(super) fn fill_halfka_hm2_grouped(
    board: &ShogiBoard, groups: &[u128; 30], stm: &mut [i32], nstm: &mut [i32],
) -> (usize, usize) {
    let mut count = 0usize;
    map_grouped_features(board, groups, |a, b| {
        if count < stm.len() { stm[count] = a as i32; }
        if count < nstm.len() { nstm[count] = b as i32; }
        count += 1;
    });
    (count, count)
}

#[inline]
pub(super) fn group_board_squares(board: &ShogiBoard) -> [u128; 30] {
    // Split at square 64 so the hot loop only shifts and updates one word.
    // Include empty squares and kings for CYF, in the original board order.
    let mut groups = [[0u64; 2]; 30];
    for (lane, chunk) in board.board.chunks(64).enumerate() {
        for (bit, piece) in chunk.iter().enumerate() {
            let group = 2 * piece.piece_type as usize + piece.color as usize;
            groups[group][lane] |= 1u64 << bit;
        }
    }
    groups.map(|[lo, hi]| u128::from(lo) | (u128::from(hi) << 64))
}

fn map_halfka_hm2_features<F: FnMut(usize, usize)>(board: &ShogiBoard, f: F) {
    map_grouped_features(board, &group_board_squares(board), f);
}

// Index by perspective and king-file reflection, once per position.
pub(super) static NORMALIZED: [[Square; 81]; 4] = {
    let mut table = [[Square(0); 81]; 4];
    let mut i = 0;
    while i < 81 {
        let sq = Square(i as u8);
        table[0][i] = sq;
        table[1][i] = sq.mirror_file();
        table[2][i] = sq.inverse();
        table[3][i] = sq.inverse().mirror_file();
        i += 1;
    }
    table
};

fn map_grouped_features<F: FnMut(usize, usize)>(board: &ShogiBoard, squares_by_piece: &[u128; 30], mut f: F) {
    let stm = board.side_to_move;
    let nstm = stm.opponent();

    let stm_king_sq = board.king_square(stm);
    let nstm_king_sq = board.king_square(nstm);
    if !stm_king_sq.is_valid() || !nstm_king_sq.is_valid() {
        return;
    }

    let stm_ksq = if stm == Color::Black { stm_king_sq.index() } else { stm_king_sq.inverse().index() };
    let nstm_ksq = if nstm == Color::Black { nstm_king_sq.index() } else { nstm_king_sq.inverse().index() };

    let stm_sq = &NORMALIZED[2 * stm as usize + usize::from(stm_ksq >= 45)];
    let nstm_sq = &NORMALIZED[2 * nstm as usize + usize::from(nstm_ksq >= 45)];
    let stm_base = stm_sq[stm_king_sq.index()].index() * PIECE_INPUTS;
    let nstm_base = nstm_sq[nstm_king_sq.index()].index() * PIECE_INPUTS;

    // The plane is constant within a piece/color group. Only the square
    // changes. Keep enumeration order identical for FP32 accumulation.
    for &pt in &BOARD_PIECE_TYPES {
        let plane = PIECE_BASE[pt as usize];
        for color in [Color::Black, Color::White] {
            let mut squares = squares_by_piece[(pt as usize) * 2 + color as usize];
            let a = stm_base + plane[usize::from(color == stm)] as usize;
            let b = nstm_base + plane[usize::from(color == nstm)] as usize;
            while squares != 0 {
                let sq = squares.trailing_zeros() as usize;
                squares &= squares - 1;
                f(a + stm_sq[sq].index(), b + nstm_sq[sq].index());
            }
        }
    }

    // Both kings use the friendly king plane, own king first for each view.
    let a = stm_base + F_KING as usize;
    let b = nstm_base + F_KING as usize;
    f(a + stm_sq[stm_king_sq.index()].index(), b + nstm_sq[nstm_king_sq.index()].index());
    f(a + stm_sq[nstm_king_sq.index()].index(), b + nstm_sq[stm_king_sq.index()].index());

    // Hand::counts follows HAND_PIECE_TYPES. Each row holds the friendly
    // and enemy indices for the first copy of that piece.
    static HAND_BASE: std::sync::LazyLock<[[usize; 2]; 7]> = std::sync::LazyLock::new(|| {
        HAND_PIECE_TYPES.map(|pt| [Color::Black, Color::White].map(|view| {
            BonaPiece::from_hand_piece(view, Color::Black, pt, 1).value() as usize
        }))
    });
    let bases = &*HAND_BASE;
    for owner in [Color::Black, Color::White] {
        let enemy = usize::from(owner != stm);
        for (&count, base) in board.hand(owner).counts.iter().zip(bases) {
            if count == 0 {
                continue;
            }
            // Hand pieces have consecutive BonaPiece indices. File reflection
            // affects only the king base, which is already normalized above.
            let a = base[enemy];
            let b = base[1 - enemy];
            let count = usize::from(count);
            if a.max(b) + count <= FE_HAND_END {
                for i in 0..count {
                    f(stm_base + a + i, nstm_base + b + i);
                }
            } else {
                // Preserve the generic mapping for out-of-range hand counts.
                for i in 0..count {
                    f(halfka_hm2_index(stm_ksq, a + i), halfka_hm2_index(nstm_ksq, b + i));
                }
            }
        }
    }
}

// =============================================================================
// テスト
// =============================================================================

#[cfg(test)]
mod tests {
    use crate::shogi::{PieceType, Square, types::Piece};

    use super::*;

    #[test]
    fn grouped_squares_match_original_board_iteration() {
        let mut state = 0x92a1_73b5u32;
        for _ in 0..2048 {
            let mut board = ShogiBoard::default();
            for piece in &mut board.board {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let pt = PieceType::from_u8(((state >> 16) % 15) as u8);
                let color = if state & 0x8000_0000 == 0 { Color::Black } else { Color::White };
                *piece = Piece::new(color, pt);
            }
            let groups = group_board_squares(&board);
            for &pt in &BOARD_PIECE_TYPES {
                for color in [Color::Black, Color::White] {
                    let mut bits = groups[(pt as usize) * 2 + color as usize];
                    let mut actual = Vec::new();
                    while bits != 0 {
                        actual.push(Square::from_index(bits.trailing_zeros() as usize));
                        bits &= bits - 1;
                    }
                    assert_eq!(actual, board.pieces(color, pt).collect::<Vec<_>>());
                }
            }
        }
    }

    #[test]
    fn grouped_indices_match_bona_piece_for_both_views() {
        let mut board = ShogiBoard::default();
        for (i, piece) in board.board.iter_mut().enumerate() {
            let color = if i % 2 == 0 { Color::Black } else { Color::White };
            *piece = Piece::new(color, BOARD_PIECE_TYPES[i % BOARD_PIECE_TYPES.len()]);
        }
        for king in 0..81 {
            board.black_hand.counts = [king % 19, 1, 2, 3, 4, 1, 2];
            board.white_hand.counts = [18 - king % 19, 4, 3, 2, 1, 2, king % 4];
            board.black_king_sq = Square(king);
            board.white_king_sq = Square(((king as usize * 19 + 7) % 81) as u8);
            for stm in [Color::Black, Color::White] {
                board.side_to_move = stm;
                let mut actual = Vec::new();
                map_halfka_hm2_features(&board, |a, b| actual.push([a, b]));
                for (v, view) in [stm, stm.opponent()].into_iter().enumerate() {
                    let orient = |sq: Square| if view == Color::Black { sq } else { sq.inverse() };
                    let k = orient(board.king_square(view)).index();
                    let mut expected = Vec::new();
                    for pt in BOARD_PIECE_TYPES {
                        for owner in [Color::Black, Color::White] {
                            for sq in board.pieces(owner, pt) {
                                let bp = BonaPiece::from_piece_square(Piece::new(owner, pt), sq, view);
                                expected.push(halfka_hm2_index(k, bp.value() as usize));
                            }
                        }
                    }
                    expected.push(halfka_hm2_index(k, F_KING as usize + k));
                    let enemy = orient(board.king_square(view.opponent())).index();
                    expected.push(halfka_hm2_index(k, E_KING as usize + enemy));
                    for owner in [Color::Black, Color::White] {
                        for pt in HAND_PIECE_TYPES {
                            for copy in 1..=board.hand(owner).count(pt) {
                                let bp = BonaPiece::from_hand_piece(view, owner, pt, copy);
                                expected.push(halfka_hm2_index(k, bp.value() as usize));
                            }
                        }
                    }
                    assert_eq!(actual.iter().map(|pair| pair[v]).collect::<Vec<_>>(), expected);
                }
            }
        }
    }

    #[test]
    fn test_dimensions() {
        assert_eq!(ShogiHalfKaHm2.num_inputs(), 73_305);
        assert_eq!(ShogiHalfKaHm2.max_active(), 40);
        assert_eq!(PIECE_INPUTS, 1629);
        assert_eq!(NUM_KING_BUCKETS, 45);
    }

    #[test]
    fn test_feature_hash_matches_yaneuraou() {
        // YaneuraOu features/half_ka_hm2.h: kHashValue = 0x7f234cb9u ^ Friend(=1)
        assert_eq!(FEATURE_HASH_HALFKA_HM2, 0x7f234cb8_u32);
    }

    #[test]
    fn test_index_no_mirror_below_file_5() {
        for file in 0u8..=4 {
            let king = (file as usize) * 9 + 0;
            let idx = halfka_hm2_index(king, 100);
            assert_eq!(idx, king * PIECE_INPUTS + 100);
            assert!(idx < HALFKA_HM2_DIMENSIONS);
        }
    }

    #[test]
    fn test_index_collapses_enemy_king_to_friend_plane() {
        // king at file 0 (no mirror). 敵王 BonaPiece が 自玉 plane (= F_KING..E_KING) に
        // collapse される ことを確認。
        let king = 0;
        let enemy_king_sq = 40;
        let bp_enemy = (E_KING as usize) + enemy_king_sq;
        let idx = halfka_hm2_index(king, bp_enemy);

        // 期待: 自玉と同じ場所に collapse される
        let expected_collapsed_bp = (F_KING as usize) + enemy_king_sq;
        assert_eq!(idx, king * PIECE_INPUTS + expected_collapsed_bp);
        assert!(idx < HALFKA_HM2_DIMENSIONS);

        // 同じ index になることを確認 (v2 の本質):
        let bp_friend = (F_KING as usize) + enemy_king_sq;
        let idx_friend = halfka_hm2_index(king, bp_friend);
        assert_eq!(idx, idx_friend, "敵王と自玉が同じ sq にあれば同じ index");
    }

    #[test]
    fn test_index_mirror_at_or_above_file_5() {
        let king = 5 * 9 + 2;
        let bp_hand = 10usize;
        let idx = halfka_hm2_index(king, bp_hand);
        assert_eq!(idx, (3 * 9 + 2) * PIECE_INPUTS + bp_hand);

        let king = 8 * 9 + 5;
        let idx = halfka_hm2_index(king, bp_hand);
        assert_eq!(idx, (0 * 9 + 5) * PIECE_INPUTS + bp_hand);
    }

    #[test]
    fn test_index_mirror_and_collapse_combined() {
        // king at file 6 mirrors to file 2. Enemy king BonaPiece sq mirrored AND collapsed.
        let king = 6 * 9 + 4;
        let enemy_king_sq = 7 * 9 + 3; // file 7, rank 3
        let bp = (E_KING as usize) + enemy_king_sq;
        let idx = halfka_hm2_index(king, bp);

        // 1. file-mirror: king → file 2, enemy_king_sq → file 1
        // 2. collapse: E_KING + mirrored_sq → F_KING + mirrored_sq
        let expected_king = mirror_file_idx(king);
        let expected_bp = (F_KING as usize) + mirror_file_idx(enemy_king_sq);
        assert_eq!(idx, expected_king * PIECE_INPUTS + expected_bp);
        assert!(idx < HALFKA_HM2_DIMENSIONS);
    }

    #[test]
    fn test_map_features_initial_position_count() {
        let mut board = ShogiBoard {
            side_to_move: Color::Black,
            black_king_sq: Square::new(4, 8),
            white_king_sq: Square::new(4, 0),
            ..Default::default()
        };
        board.board[board.black_king_sq.index()] = Piece::new(Color::Black, PieceType::King);
        board.board[board.white_king_sq.index()] = Piece::new(Color::White, PieceType::King);

        for file in 0..9 {
            board.board[Square::new(file, 6).index()] = Piece::new(Color::Black, PieceType::Pawn);
            board.board[Square::new(file, 2).index()] = Piece::new(Color::White, PieceType::Pawn);
        }

        let mut count = 0;
        map_halfka_hm2_features(&board, |_, _| count += 1);

        // 歩 18 + 王 2 = 20
        assert_eq!(count, 20);
    }

    #[test]
    fn test_map_features_indices_in_range() {
        for king_file in 0u8..9 {
            let mut board = ShogiBoard {
                side_to_move: Color::Black,
                black_king_sq: Square::new(king_file, 8),
                white_king_sq: Square::new(8 - king_file, 0),
                ..Default::default()
            };
            board.board[board.black_king_sq.index()] = Piece::new(Color::Black, PieceType::King);
            board.board[board.white_king_sq.index()] = Piece::new(Color::White, PieceType::King);

            for file in 0..9 {
                board.board[Square::new(file, 6).index()] = Piece::new(Color::Black, PieceType::Pawn);
                board.board[Square::new(file, 2).index()] = Piece::new(Color::White, PieceType::Pawn);
            }

            let max_valid = HALFKA_HM2_DIMENSIONS - 1;
            map_halfka_hm2_features(&board, |stm, nstm| {
                assert!(stm <= max_valid, "STM index {} OOB (king_file={}, max {})", stm, king_file, max_valid);
                assert!(nstm <= max_valid, "NSTM index {} OOB (king_file={}, max {})", nstm, king_file, max_valid);
            });
        }
    }

    #[test]
    fn test_mirror_symmetry() {
        let mut left = ShogiBoard {
            side_to_move: Color::Black,
            black_king_sq: Square::new(2, 8),
            white_king_sq: Square::new(2, 0),
            ..Default::default()
        };
        left.board[left.black_king_sq.index()] = Piece::new(Color::Black, PieceType::King);
        left.board[left.white_king_sq.index()] = Piece::new(Color::White, PieceType::King);
        left.board[Square::new(1, 6).index()] = Piece::new(Color::Black, PieceType::Pawn);

        let mut right = ShogiBoard {
            side_to_move: Color::Black,
            black_king_sq: Square::new(6, 8),
            white_king_sq: Square::new(6, 0),
            ..Default::default()
        };
        right.board[right.black_king_sq.index()] = Piece::new(Color::Black, PieceType::King);
        right.board[right.white_king_sq.index()] = Piece::new(Color::White, PieceType::King);
        right.board[Square::new(7, 6).index()] = Piece::new(Color::Black, PieceType::Pawn);

        let mut left_set: Vec<(usize, usize)> = Vec::new();
        map_halfka_hm2_features(&left, |s, n| left_set.push((s, n)));
        let mut right_set: Vec<(usize, usize)> = Vec::new();
        map_halfka_hm2_features(&right, |s, n| right_set.push((s, n)));

        left_set.sort();
        right_set.sort();
        assert_eq!(left_set, right_set);
    }

    #[test]
    fn test_v2_dimensions_smaller_than_v1() {
        // Sanity: v2 は v1 (= 5*9*1710 = 76,950) より dim が小さい。
        use super::super::shogi_halfka_hm1::HALFKA_HM1_DIMENSIONS;
        assert!(HALFKA_HM2_DIMENSIONS < HALFKA_HM1_DIMENSIONS);
        assert_eq!(HALFKA_HM1_DIMENSIONS - HALFKA_HM2_DIMENSIONS, 45 * 81);
    }
}
