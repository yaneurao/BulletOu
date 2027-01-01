//! HalfKA_hm2 + CYF ThreatFull NEE + entering-king input enumeration.
//! Shared input mapping for CYF FT8 and mixed FT networks.
use super::SparseInputType;
use super::shogi_halfka::is_hm_mirror;
use super::shogi_halfka_hm2::{fill_halfka_hm2_grouped, group_board_squares, HALFKA_HM2_DIMENSIONS, NORMALIZED};
use super::shogi_halfka_hm_threat::{attack_pattern_id, for_each_attack, normalize_sq, Occupied, ThreatClass, NUM_ATTACK_PATTERNS, ATTACK_ORDER_TABLE, FROM_OFFSET_TABLE};
use crate::shogi::{PackedSfenValue, ShogiBoard, types::{Color, PieceType, Square}};

/// Training-only row IDs, independently interned per ordered piece pair.
pub fn threat_square_partners() -> &'static [[i32; 3]] {
    use super::shogi_halfka_hm_threat::attacks_empty_board;
    use ThreatClass::*;
    static TABLE: std::sync::LazyLock<Vec<[i32; 3]>> = std::sync::LazyLock::new(|| {
        let mut table = vec![[-1; 3]; THREAT_INPUTS];
        let mut next = [0, 24948, 49896];
        let mut base = 0;
        for color in [Color::Black, Color::White] {
            for class in [Pawn, Lance, Knight, Silver, GoldLike, Bishop, Rook, Horse, Dragon] {
                let pattern = attack_pattern_id(class, color);
                for _ in 0..18 {
                    let mut ids = [[-1; 289]; 3];
                    for a in 0..81u8 {
                        let (targets, count) = attacks_empty_board(class, color, Square(a));
                        for &b in &targets[..count] {
                            let row = base + FROM_OFFSET_TABLE.get(pattern, Square(a))
                                + ATTACK_ORDER_TABLE.get(pattern, Square(a), Square(b)) as usize;
                            let dx = 8 + b / 9 - a / 9;
                            let dy = 8 + b % 9 - a % 9;
                            let keys = [a as usize, b as usize, dx as usize * 17 + dy as usize];
                            for k in 0..3 {
                                let id = &mut ids[k][keys[k]];
                                if *id < 0 { *id = next[k]; next[k] += 1; }
                                table[row][k] = *id;
                            }
                        }
                    }
                    base += THREAT_WIDTHS[class as usize];
                }
            }
        }
        assert_eq!(next, [24948, 49896, 55584]);
        assert!(table.iter().flatten().all(|&id| id >= 0));
        table
    });
    &TABLE
}

#[test]
fn threat_square_map_covers_all_pairs() {
    let map = threat_square_partners();
    assert_eq!(map.len(), THREAT_INPUTS);
    // Pawn moves share a displacement only within the same pair.
    assert_eq!(map[0][2], map[71][2]);
    assert_ne!(map[0][2], map[72][2]);
    assert_ne!(map[0][0], map[1][0]);
}

const THREAT_WIDTHS: [usize; 9] = crate::sfnn2_threat::ATTACK_COUNTS;
const THREAT_PREFIX: [usize; 9] = {
    let mut offsets = [0; 9];
    let mut i = 1;
    while i < 9 {
        offsets[i] = offsets[i - 1] + THREAT_WIDTHS[i - 1] * 18;
        i += 1;
    }
    offsets
};

pub const CYF_THREAT_INPUTS: usize = crate::sfnn2_threat::THREAT_ROWS;
const THREAT_INPUTS: usize = CYF_THREAT_INPUTS;
const EK_START: usize = HALFKA_HM2_DIMENSIONS + THREAT_INPUTS;
pub const CYF_INPUTS: usize = EK_START + 16 * 81;
/// Conservative bound for 40 pieces, at most 39 targets each, and two EK rows.
pub const CYF_MAX_ACTIVE: usize = 40 + 40 * 39 + 2;

#[derive(Clone, Copy, Debug, Default)]
pub struct ShogiHalfKaHm2Cyf;
impl SparseInputType for ShogiHalfKaHm2Cyf {
    type RequiredDataType = PackedSfenValue;
    fn num_inputs(&self) -> usize { CYF_INPUTS }
    fn max_active(&self) -> usize { CYF_MAX_ACTIVE }
    fn map_features<F: FnMut(usize, usize)>(&self, _: &PackedSfenValue, _: F) {
        panic!("CYF NEE needs asymmetric feature enumeration; use map_features_split")
    }
    fn map_features_split<F: FnMut(Option<usize>, Option<usize>)>(&self, pos: &PackedSfenValue, mut f: F) {
        let mut stm = [0; CYF_MAX_ACTIVE];
        let mut nstm = [0; CYF_MAX_ACTIVE];
        let (a, b) = fill_halfkahm2_cyf_indices(&pos.decode(), &mut stm, &mut nstm);
        assert!(a <= CYF_MAX_ACTIVE && b <= CYF_MAX_ACTIVE, "CYF active feature count exceeded its bound");
        for i in 0..a.max(b) { f((i < a).then(|| stm[i] as usize), (i < b).then(|| nstm[i] as usize)); }
    }
    fn shorthand(&self) -> String { "halfkahm2-cyf-threatfull-nee-ek".into() }
    fn description(&self) -> String { "HalfKA_hm2 + CYF ThreatFull NEE + entering-king".into() }
}

/// Independent CYF feature switches; NEE requires ThreatFull.
#[derive(Clone, Copy, Debug)]
pub struct ShogiHalfKaHm2CyfOptions { pub threat: bool, pub nee: bool, pub ek: bool, symdedup: bool }
impl ShogiHalfKaHm2CyfOptions {
    pub fn new(threat: bool, nee: bool, ek: bool) -> Self {
        assert!(!nee || threat, "CYF NEE requires ThreatFull");
        Self { threat, nee, ek, symdedup: false }
    }
    pub fn full_threat(symdedup: bool) -> Self {
        Self { threat: true, nee: false, ek: false, symdedup }
    }
    pub fn input_size(self) -> usize {
        HALFKA_HM2_DIMENSIONS + if self.threat { THREAT_INPUTS } else { 0 } + if self.ek { 1296 } else { 0 }
    }
    pub fn active_bound(self) -> usize { 40 + if self.threat { 40 * 39 } else { 0 } + if self.ek { 2 } else { 0 } }
    pub fn fill(self, board: &ShogiBoard, stm: &mut [i32], nstm: &mut [i32]) -> (usize, usize) {
        if self.symdedup {
            fill_cyf::<true>(board, stm, nstm, true, false, self.ek)
        } else {
            fill_halfkahm2_cyf_options(board, stm, nstm, self.threat, self.nee, self.ek)
        }
    }
}
impl SparseInputType for ShogiHalfKaHm2CyfOptions {
    type RequiredDataType = PackedSfenValue;
    fn num_inputs(&self) -> usize { self.input_size() }
    fn max_active(&self) -> usize { self.active_bound() }
    fn map_features<F: FnMut(usize, usize)>(&self, _: &PackedSfenValue, _: F) {
        panic!("CYF features need asymmetric enumeration; use map_features_split")
    }
    fn map_features_split<F: FnMut(Option<usize>, Option<usize>)>(&self, pos: &PackedSfenValue, mut f: F) {
        let mut stm = [0; CYF_MAX_ACTIVE]; let mut nstm = [0; CYF_MAX_ACTIVE];
        let (a, b) = self.fill(&pos.decode(), &mut stm, &mut nstm);
        assert!(a <= CYF_MAX_ACTIVE && b <= CYF_MAX_ACTIVE);
        for i in 0..a.max(b) { f((i < a).then(|| stm[i] as usize), (i < b).then(|| nstm[i] as usize)); }
    }
    fn shorthand(&self) -> String { format!("halfkahm2-cyf-{}{}{}", if self.threat {"threat"} else {""}, if self.nee {"-nee"} else if self.symdedup {"-symdedup"} else {""}, if self.ek {"-ek"} else {""}) }
    fn description(&self) -> String { self.shorthand() }
}

#[cfg(test)]
fn entering_king_points(board: &ShogiBoard, color: Color) -> usize {
    grouped_points(board, color, &group_board_squares(board))
}

fn grouped_points(board: &ShogiBoard, color: Color, groups: &[u128; 30]) -> usize {
    let hand = board.hand(color);
    let mut points: usize = hand.counts[..5].iter().map(|&n| n as usize).sum();
    points += 5 * (usize::from(hand.counts[5]) + usize::from(hand.counts[6]));
    const FIRST_THREE: u128 = ((1u128 << 81) - 1) / 511 * 7;
    let camp = if color == Color::Black { FIRST_THREE } else { FIRST_THREE << 6 };
    let group = |pt: PieceType| groups[pt as usize * 2 + color as usize];
    let majors = group(PieceType::Bishop) | group(PieceType::Rook) | group(PieceType::Horse) | group(PieceType::Dragon);
    let mut pieces = 0;
    for &pt in &crate::shogi::types::BOARD_PIECE_TYPES { pieces |= group(pt); }
    points + (pieces & camp).count_ones() as usize + 4 * (majors & camp).count_ones() as usize
}

/// Returns required lengths even when an output buffer is too small.
pub fn fill_halfkahm2_cyf_indices(board: &ShogiBoard, stm: &mut [i32], nstm: &mut [i32]) -> (usize, usize) {
    fill_halfkahm2_cyf_options(board, stm, nstm, true, true, true)
}

pub fn fill_halfkahm2_cyf_options(board: &ShogiBoard, stm: &mut [i32], nstm: &mut [i32], threat: bool, nee: bool, ek: bool) -> (usize, usize) {
    fill_cyf::<false>(board, stm, nstm, threat, nee, ek)
}

// All four orientations share the same physical attack. Store the index
// within the attacker's class and the oriented tie-break for SymDedup.
const REVERSED: u16 = 1 << 15;
#[derive(Clone, Copy, Default)]
struct ThreatEdge {
    offset: [u16; 4],
    reverse: u16,
    to: u8,
    next: u8,
}

struct ThreatAttacks {
    mask: u128,
    by_square: [u8; 81],
    edges: Vec<ThreatEdge>,
}

impl Default for ThreatAttacks {
    fn default() -> Self {
        Self { mask: 0, by_square: [0; 81], edges: Vec::new() }
    }
}

impl ThreatAttacks {
    #[inline]
    fn occupied_edges(&self, occupied: u128) -> impl Iterator<Item = &ThreatEdge> {
        // Convert board order to attack order, visiting only occupied squares.
        let mut targets = self.mask & occupied;
        let mut bits = 0u32;
        while targets != 0 {
            bits |= 1 << self.by_square[targets.trailing_zeros() as usize];
            targets &= targets - 1;
        }
        std::iter::from_fn(move || {
            if bits == 0 { return None; }
            let edge = &self.edges[bits.trailing_zeros() as usize];
            // A blocker hides the rest of its ray even if it emits no feature.
            bits &= u32::MAX << edge.next;
            Some(edge)
        })
    }
}

static THREAT_EDGES: std::sync::LazyLock<Vec<ThreatAttacks>> = std::sync::LazyLock::new(|| {
    let mut table = Vec::new();
    table.resize_with(NUM_ATTACK_PATTERNS * 81, ThreatAttacks::default);
    let orders = &*ATTACK_ORDER_TABLE;
    let offsets = &*FROM_OFFSET_TABLE;
    for pt in 1..=PieceType::Dragon as u8 {
        let pt = PieceType::from_u8(pt);
        let Some(class) = ThreatClass::from_piece_type(pt) else { continue };
        for color in [Color::Black, Color::White] {
            let pattern = attack_pattern_id(class, color);
            for from in 0..81u8 {
                let row = &mut table[pattern * 81 + from as usize];
                if !row.edges.is_empty() { continue; }
                let mut targets = Vec::new();
                for_each_attack(pt, color, Square(from), &Occupied::from_bits(0), |sq| targets.push(sq));
                // The final edge can shift by the entire row length.
                assert!(targets.len() < u32::BITS as usize);
                for (i, &Square(to)) in targets.iter().enumerate() {
                    // With one blocker the remaining squares on that ray disappear.
                    // Other rays follow in the original enumeration order.
                    let mut count = 0;
                    for_each_attack(pt, color, Square(from),
                        &Occupied::from_bits(1 << to), |_| count += 1);
                    let next = (i + 1 + targets.len() - count) as u8;
                    row.by_square[to as usize] = i as u8;
                    row.mask |= 1 << to;
                    let mut edge = ThreatEdge { to, next, ..Default::default() };
                    for (v, norm) in NORMALIZED.iter().enumerate() {
                        let a = norm[from as usize];
                        let b = norm[to as usize];
                        let p = attack_pattern_id(class, if v < 2 { color } else { color.opponent() });
                        let order = orders.get(p, a, b);
                        assert_ne!(order, u8::MAX);
                        let offset = offsets.get(p, a) + order as usize;
                        assert!(offset < REVERSED as usize);
                        edge.offset[v] = offset as u16 | if a.index() < b.index() { REVERSED } else { 0 };
                    }
                    // The forward ray is unobstructed, so the reverse attack
                    // needs only the target's empty-board movement pattern.
                    for p in 0..NUM_ATTACK_PATTERNS {
                        if orders.get(p, Square(to), Square(from)) != u8::MAX { edge.reverse |= 1 << p; }
                    }
                    row.edges.push(edge);
                }
            }
        }
    }
    table
});

// Precompute the contribution of each attacker/target pair, independent of squares.
// Index by the two physical pieces, then select the perspective.
#[derive(Clone, Copy, Default)]
struct ThreatPair {
    base: [u32; 2],
    reverse: u16,
    same_class: bool,
}

const PIECES: usize = 2 * (PieceType::Dragon as usize + 1);
static THREAT_PATTERNS: std::sync::LazyLock<[Option<usize>; PIECES]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|i| {
        let class = ThreatClass::from_piece_type(PieceType::from_u8((i / 2) as u8))?;
        let color = if i % 2 == 0 { Color::Black } else { Color::White };
        Some(attack_pattern_id(class, color))
    })
});

static THREAT_PAIRS: std::sync::LazyLock<[[ThreatPair; PIECES]; PIECES]> = std::sync::LazyLock::new(|| {
    let mut pairs = [[ThreatPair::default(); PIECES]; PIECES];
    for (a, row) in pairs.iter_mut().enumerate() {
        let Some(ac) = ThreatClass::from_piece_type(PieceType::from_u8((a / 2) as u8)) else { continue };
        let class = ac as usize;
        for (d, pair) in row.iter_mut().enumerate() {
            let Some(dc) = ThreatClass::from_piece_type(PieceType::from_u8((d / 2) as u8)) else { continue };
            let color = if d % 2 == 0 { Color::Black } else { Color::White };
            if class <= dc as usize { pair.reverse = 1 << attack_pattern_id(dc, color); }
            pair.same_class = class == dc as usize;
            for v in 0..2 {
                pair.base[v] = (HALFKA_HM2_DIMENSIONS + ((a % 2) ^ v) * (THREAT_INPUTS / 2)
                    + THREAT_PREFIX[class] + THREAT_WIDTHS[class] * (((d % 2) ^ v) * 9 + dc as usize)) as u32;
            }
        }
    }
    pairs
});

// Filter attackers only. The full occupancy still blocks sliding pieces.
#[inline]
fn threat_attackers(groups: &[u128; 30], occupied: u128) -> u128 {
    let group = |pt: PieceType, color: Color| groups[pt as usize * 2 + color as usize];
    let targets = occupied & !(group(PieceType::King, Color::Black) | group(PieceType::King, Color::White));

    // Shift potential targets back to their pawn and knight origins.
    // Squares are file * 9 + rank, so clear ranks that would wrap files.
    const FIRST: u128 = ((1u128 << 81) - 1) / 511;
    const LAST: u128 = FIRST << 8;
    const FIRST_TWO: u128 = FIRST | (FIRST << 1);
    const LAST_TWO: u128 = LAST | (LAST >> 1);
    let adjacent_files = (targets << 9) | (targets >> 9);
    let idle = (group(PieceType::Pawn, Color::Black) & (!(targets << 1) | FIRST))
        | (group(PieceType::Pawn, Color::White) & (!(targets >> 1) | LAST))
        | (group(PieceType::Knight, Color::Black) & (!(adjacent_files << 2) | FIRST_TWO))
        | (group(PieceType::Knight, Color::White) & (!(adjacent_files >> 2) | LAST_TWO));
    targets & !idle
}

fn fill_cyf<const SYMDEDUP: bool>(board: &ShogiBoard, stm: &mut [i32], nstm: &mut [i32],
    threat: bool, nee: bool, ek: bool) -> (usize, usize) {
    assert!(!nee || threat, "CYF NEE requires ThreatFull");
    let views = [board.side_to_move, board.side_to_move.opponent()];
    if views.iter().any(|&view| !board.king_square(view).is_valid()) { return (0, 0); }
    let groups = group_board_squares(board);
    let (mut a, mut b) = fill_halfka_hm2_grouped(board, &groups, stm, nstm);
    let occupied = !(groups[0] | groups[1]) & ((1u128 << 81) - 1);
    let mut emit = |v: usize, index: usize| {
        let (out, count) = if v == 0 { (&mut *stm, &mut a) } else { (&mut *nstm, &mut b) };
        if *count < out.len() { out[*count] = index as i32; }
        *count += 1;
    };
    // YaneuraOu emits one zero-BonaPiece feature for every absent piece.
    let present = occupied.count_ones() as usize
        + board.black_hand.counts.iter().map(|&n| n as usize).sum::<usize>()
        + board.white_hand.counts.iter().map(|&n| n as usize).sum::<usize>();
    for _ in present..40 {
        for (v, &view) in views.iter().enumerate() {
            let king = board.king_square(view);
            emit(v, normalize_sq(king, view, is_hm_mirror(king, view)).index() * 1629);
        }
    }
    if threat {
        let occ = Occupied::from_bits(threat_attackers(&groups, occupied));
        let mirrors = views.map(|view| is_hm_mirror(board.king_square(view), view));
        let orientation = [0, 1].map(|v| 2 * views[v] as usize + usize::from(mirrors[v]));
        let table = &*THREAT_EDGES;
        let patterns = &*THREAT_PATTERNS;
        let pairs = &*THREAT_PAIRS;
        for raw in occ.squares() {
            let from = Square(raw);
            let attacker = board.piece_on(from);
            let index = 2 * attacker.piece_type as usize + attacker.color as usize;
            let Some(pattern) = patterns[index] else { continue };
            let row = &table[pattern * 81 + from.index()];
            let pair_row = &pairs[index];
            for edge in row.occupied_edges(occupied) {
                let target = board.piece_on(Square(edge.to));
                let pair = &pair_row[2 * target.piece_type as usize + target.color as usize];
                if pair.base[0] == 0 { continue; } // Kings never participate in Threat.
                let mutual = SYMDEDUP && edge.reverse & pair.reverse != 0;
                if mutual && !pair.same_class { continue; }
                for (v, &view) in views.iter().enumerate() {
                    if nee && attacker.color != view && target.color != view { continue; }
                    let oriented = edge.offset[orientation[v]];
                    if mutual && oriented & REVERSED != 0 { continue; }
                    emit(v, pair.base[view as usize] as usize + usize::from(oriented & !REVERSED));
                }
            }
        }
    }
    if ek {
        let points = views.map(|view| grouped_points(board, view, &groups));
        for (v, &view) in views.iter().enumerate() {
            let mirror = is_hm_mirror(board.king_square(view), view);
            for (owner_index, owner) in [view, view.opponent()].into_iter().enumerate() {
                let bucket = (points[(v + owner_index) % 2] / 4).min(7);
                let square = normalize_sq(board.king_square(owner), view, mirror).index();
                let ek_start = HALFKA_HM2_DIMENSIONS + if threat { THREAT_INPUTS } else { 0 };
                emit(v, ek_start + (usize::from(owner != view) * 8 + bucket) * 81 + square);
            }
        }
    }
    (a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shogi::types::Piece;

    #[test]
    fn threat_pair_table_matches_both_perspectives() {
        for (a, row) in THREAT_PAIRS.iter().enumerate() {
            for (d, pair) in row.iter().enumerate() {
                let class = |i: usize| ThreatClass::from_piece_type(PieceType::from_u8((i / 2) as u8));
                let color = |i: usize| if i % 2 == 0 { Color::Black } else { Color::White };
                let (Some(ac), Some(dc)) = (class(a), class(d)) else {
                    assert_eq!(pair.base, [0, 0]);
                    continue;
                };
                let reverse = if ac as usize <= dc as usize { 1 << attack_pattern_id(dc, color(d)) } else { 0 };
                assert_eq!(pair.reverse, reverse);
                assert_eq!(pair.same_class, ac as usize == dc as usize);
                for view in [Color::Black, Color::White] {
                    let target = 9 * usize::from(color(d) != view) + dc as usize;
                    let expected = HALFKA_HM2_DIMENSIONS + usize::from(color(a) != view) * (THREAT_INPUTS / 2)
                        + THREAT_PREFIX[ac as usize] + THREAT_WIDTHS[ac as usize] * target;
                    assert_eq!(pair.base[view as usize] as usize, expected);
                }
            }
        }
    }

    #[test]
    fn pawn_and_knight_attackers_match_board_geometry() {
        for pt in [PieceType::Pawn, PieceType::Knight] {
            for color in [Color::Black, Color::White] {
                for from in (0..81).map(Square) {
                    let src = 1u128 << from.index();
                    let mut attacks = 0u128;
                    for_each_attack(pt, color, from, &Occupied::from_bits(0), |sq| attacks |= 1u128 << sq.index());
                    let mut groups = [0; 30];
                    groups[pt as usize * 2 + color as usize] = src;
                    for to in 0..81 {
                        let dst = 1u128 << to;
                        if src == dst { continue; }
                        let candidates = threat_attackers(&groups, src | dst);
                        assert_eq!(candidates & src != 0, attacks & dst != 0);
                        groups[PieceType::King as usize * 2] = dst;
                        assert_eq!(threat_attackers(&groups, src | dst), 0);
                        groups[PieceType::King as usize * 2] = 0;
                    }
                }
            }
        }
    }

    #[test]
    fn threat_table_preserves_ray_order_and_orientation() {
        use super::super::shogi_halfka_hm_threat::for_each_occupied_attack;
        for pt in 1..=PieceType::Dragon as u8 {
            let pt = PieceType::from_u8(pt);
            let Some(class) = ThreatClass::from_piece_type(pt) else { continue };
            for color in [Color::Black, Color::White] {
                for from in (0..81).map(Square) {
                    let row = &THREAT_EDGES[attack_pattern_id(class, color) * 81 + from.index()];
                    for mask in [0, u128::MAX, 0x0123_4567_89ab_cdef_1234, 0xaaaa_aaaa_aaaa_aaaa_aaaa]
                        .into_iter()
                        .chain(row.edges.iter().flat_map(|edge| {
                            let bit = 1u128 << edge.to;
                            [bit, row.mask & !bit]
                        }))
                    {
                        let mut expected = Vec::new();
                        for_each_occupied_attack(pt, color, from, &Occupied::from_bits(mask), |to| expected.push(to));
                        let actual: Vec<_> = row.occupied_edges(mask).map(|edge| Square(edge.to)).collect();
                        assert_eq!(expected, actual);
                        assert_eq!(mask & row.mask == 0, expected.is_empty());
                    }
                    for (i, edge) in row.edges.iter().enumerate() {
                        assert!(i < edge.next as usize && edge.next as usize <= row.edges.len());
                        for view in [Color::Black, Color::White] {
                            for mirror in [false, true] {
                                let a = normalize_sq(from, view, mirror);
                                let b = normalize_sq(Square(edge.to), view, mirror);
                                let p = attack_pattern_id(class, if view == Color::Black { color } else { color.opponent() });
                                let value = edge.offset[2 * view as usize + mirror as usize];
                                assert_eq!(value & REVERSED != 0, a.index() < b.index());
                                assert_eq!(usize::from(value & !REVERSED),
                                    FROM_OFFSET_TABLE.get(p, a) + ATTACK_ORDER_TABLE.get(p, a, b) as usize);
                            }
                        }
                    }
                }
            }
        }
    }

    fn threat_rows(board: &ShogiBoard, symdedup: bool) -> [Vec<usize>; 2] {
        let mut stm = [0; CYF_MAX_ACTIVE];
        let mut nstm = [0; CYF_MAX_ACTIVE];
        let (a, b) = ShogiHalfKaHm2CyfOptions::full_threat(symdedup).fill(board, &mut stm, &mut nstm);
        [&stm[..a], &nstm[..b]].map(|indices| {
            let mut rows = indices.iter().map(|&i| i as usize)
                .filter(|i| (HALFKA_HM2_DIMENSIONS..EK_START).contains(i)).collect::<Vec<_>>();
            rows.sort_unstable();
            rows
        })
    }

    #[test]
    fn symdedup_same_class_orients_each_view_before_comparison() {
        let make = |mirror: bool| {
            let sq = |n| if mirror { Square(n).mirror_file() } else { Square(n) };
            let mut b = ShogiBoard::default();
            b.black_king_sq = sq(8);
            b.white_king_sq = sq(72);
            for (n, c, pt) in [(8, Color::Black, PieceType::King), (72, Color::White, PieceType::King),
                (16, Color::Black, PieceType::Gold), (25, Color::Black, PieceType::Gold)] {
                b.board[sq(n).index()] = Piece::new(c, pt);
            }
            b
        };
        let mut board = make(false);
        let full = threat_rows(&board, false);
        let kept = threat_rows(&board, true);
        for v in 0..2 {
            assert_eq!(full[v].len(), 2);
            // Offsets increase with oriented source square.
            assert_eq!(kept[v], [full[v][1]]);
        }
        assert_eq!(kept, threat_rows(&make(true), true));
        board.side_to_move = Color::White;
        assert_eq!(threat_rows(&board, true), [kept[1].clone(), kept[0].clone()]);
    }

    #[test]
    fn symdedup_respects_direction_color_and_slider_obstruction() {
        let mut b = ShogiBoard::default();
        b.black_king_sq = Square(8);
        b.white_king_sq = Square(72);
        b.board[8] = Piece::new(Color::Black, PieceType::King);
        b.board[72] = Piece::new(Color::White, PieceType::King);
        b.board[23] = Piece::new(Color::Black, PieceType::Pawn);
        b.board[22] = Piece::new(Color::Black, PieceType::Silver);
        let one_way = threat_rows(&b, false);
        assert_eq!(one_way.each_ref().map(Vec::len), [1, 1]);
        assert_eq!(threat_rows(&b, true), one_way);
        b.board[22] = Piece::new(Color::White, PieceType::Silver);
        let full = threat_rows(&b, false);
        let kept = threat_rows(&b, true);
        for v in 0..2 {
            assert_eq!(full[v].len(), 2);
            assert_eq!(kept[v].len(), 1);
            assert!(full[v].contains(&kept[v][0]));
            // The silver, not the pawn, is the retained attacker in both views.
            assert_eq!((kept[v][0] - HALFKA_HM2_DIMENSIONS) / 108360, 1-v);
        }
        b.board[22] = Piece::NONE;
        b.board[23] = Piece::new(Color::Black, PieceType::Rook);
        b.board[19] = Piece::new(Color::White, PieceType::Dragon);
        assert_eq!(threat_rows(&b, false).each_ref().map(Vec::len), [2, 2]);
        assert_eq!(threat_rows(&b, true).each_ref().map(Vec::len), [1, 1]);
        b.board[21] = Piece::new(Color::Black, PieceType::Pawn);
        assert_eq!(threat_rows(&b, true), threat_rows(&b, false));
        assert_eq!(threat_rows(&b, true).each_ref().map(Vec::len), [2, 2]);
    }

    #[test]
    fn specification_golden_rows_and_nee() {
        let mut board = ShogiBoard::default();
        board.black_king_sq = Square(35); board.white_king_sq = Square(36);
        for (sq, color, kind) in [(35, Color::Black, PieceType::King), (36, Color::White, PieceType::King),
            (23, Color::Black, PieceType::Pawn), (22, Color::White, PieceType::Silver), (21, Color::White, PieceType::Pawn)] {
            board.board[sq] = Piece::new(color, kind);
        }
        let mut stm = [0; CYF_MAX_ACTIVE]; let mut nstm = [0; CYF_MAX_ACTIVE];
        let (a, b) = fill_halfkahm2_cyf_indices(&board, &mut stm, &mut nstm);
        assert!(stm[..a].contains(&((HALFKA_HM2_DIMENSIONS + 884) as i32)));
        assert!(!stm[..a].contains(&((HALFKA_HM2_DIMENSIONS + 108360 + 12 * 72 + 19) as i32)));
        assert!(stm[..a].contains(&((EK_START + 35) as i32)));
        assert_eq!(stm[..a].iter().filter(|&&i| i == 35 * 1629).count(), 35);
        assert_ne!(a, b); assert_eq!(CYF_INPUTS, 291321);
        let score = |indices: &[i32]| {
            let sum: i32 = indices.iter().map(|&index| {
                if index == (HALFKA_HM2_DIMENSIONS + 884) as i32 { 48 }
                else if index == (EK_START + 35) as i32 { 16 }
                else if index == (HALFKA_HM2_DIMENSIONS + 108360 + 12 * 72 + 19) as i32 { 63 }
                else { 0 }
            }).sum();
            let clipped = (2 * sum).clamp(0, 254); clipped * clipped / 512
        };
        assert_eq!(score(&stm[..a]), 32);
        board.board[23] = Piece::NONE;
        let (removed, _) = fill_halfkahm2_cyf_indices(&board, &mut stm, &mut nstm);
        assert_eq!(score(&stm[..removed]), 2);
    }
    #[test]
    fn threat_factorizer_pairs_match_enumerated_edges_and_nee() {
        use crate::sfnn2_threat::{PackedLayout, THREAT_ROWS, threat_pair};

        let mut board = ShogiBoard::default();
        board.black_king_sq = Square(35);
        board.white_king_sq = Square(36);
        for (sq, color, kind) in [
            (35, Color::Black, PieceType::King),
            (36, Color::White, PieceType::King),
            (23, Color::Black, PieceType::Pawn),
            (22, Color::White, PieceType::Silver),
            (21, Color::White, PieceType::Pawn),
        ] {
            board.board[sq] = Piece::new(color, kind);
        }
        let layout = PackedLayout::new(4, 2, HALFKA_HM2_DIMENSIONS, 0, 0, true).unwrap();
        let own_edge = 884;
        let enemy_edge = 108360 + 12 * 72 + 19;
        assert_eq!(threat_pair(own_edge), Some(12));
        assert_eq!(threat_pair(enemy_edge), Some(174));

        let mut weights = vec![0.0; layout.elements];
        let (own, own_shared) = layout.threat_weight_offsets(own_edge, 0).unwrap();
        let (enemy, enemy_shared) = layout.threat_weight_offsets(enemy_edge, 0).unwrap();
        weights[own] = 1.0;
        weights[own_shared.unwrap()] = 2.0;
        weights[enemy] = 4.0;
        weights[enemy_shared.unwrap()] = 8.0;

        for (nee, expected) in [(false, 15.0), (true, 3.0)] {
            let mut stm = [-1; CYF_MAX_ACTIVE];
            let mut nstm = [-1; CYF_MAX_ACTIVE];
            let (count, _) = fill_halfkahm2_cyf_options(&board, &mut stm, &mut nstm, true, nee, false);
            let mut output = [0.0; 4];
            layout.accumulate_features(&weights, &[0.0; 4], &stm[..count], &mut output).unwrap();
            assert_eq!(output, [expected, 0.0, 0.0, 0.0]);
            let mut gradients = vec![0.0; layout.elements];
            let mut bias_gradient = [0.0; 4];
            layout.accumulate_feature_gradients(&mut gradients, &mut bias_gradient, &stm[..count], &[1.0, 0.0, 0.0, 0.0]).unwrap();
            assert_eq!(gradients[own], 1.0);
            assert_eq!(gradients[own_shared.unwrap()], 1.0);
            assert_eq!(gradients[enemy], if nee { 0.0 } else { 1.0 });
            assert_eq!(gradients[enemy_shared.unwrap()], if nee { 0.0 } else { 1.0 });
            assert_eq!(bias_gradient, [1.0, 0.0, 0.0, 0.0]);
            assert!(stm[..count].iter().filter(|&&i| i >= HALFKA_HM2_DIMENSIONS as i32)
                .all(|&i| (i as usize) < HALFKA_HM2_DIMENSIONS + THREAT_ROWS));
        }
    }
    #[test]
    fn independent_switches_select_rows_and_bounds() {
        let mut board = ShogiBoard::default(); board.black_king_sq = Square(35); board.white_king_sq = Square(36);
        for (sq, color, kind) in [(35,Color::Black,PieceType::King),(36,Color::White,PieceType::King),
            (23,Color::Black,PieceType::Pawn),(22,Color::White,PieceType::Silver),(21,Color::White,PieceType::Pawn)] {
            board.board[sq] = Piece::new(color, kind);
        }
        for (threat, nee, ek) in [(false,false,false),(false,false,true),(true,false,false),
            (true,false,true),(true,true,false),(true,true,true)] {
            let options = ShogiHalfKaHm2CyfOptions::new(threat, nee, ek);
            let mut stm = vec![-1; options.active_bound()]; let mut nstm = stm.clone();
            let (a,b) = options.fill(&board, &mut stm, &mut nstm);
            assert!(a <= stm.len() && b <= nstm.len());
            assert!(stm[..a].iter().chain(&nstm[..b]).all(|&x| x >= 0 && (x as usize) < options.input_size()));
            let enemy_edge = (HALFKA_HM2_DIMENSIONS + 108360 + 12 * 72 + 19) as i32;
            assert_eq!(stm[..a].contains(&enemy_edge), threat && !nee);
            if ek {
                let ek_start = HALFKA_HM2_DIMENSIONS + if threat { THREAT_INPUTS } else { 0 };
                assert!(stm[..a].contains(&((ek_start + 35) as i32)));
            }
            if !threat && !ek { assert_eq!((a,b), (40,40)); }
        }
    }
    #[test]
    fn entering_king_camp_scan_matches_full_board_scan() {
        let mut board = ShogiBoard::default();
        let mut state = 0x243f_6a88u32;
        for _ in 0..512 {
            for piece in &mut board.board {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let kind = PieceType::from_u8(((state >> 16) % 15) as u8);
                let color = if state & 0x8000_0000 == 0 { Color::Black } else { Color::White };
                *piece = Piece::new(color, kind);
            }
            for color in [Color::Black, Color::White] {
                let hand = board.hand(color);
                let mut expected: usize = hand.counts[..5].iter().map(|&n| n as usize).sum();
                expected += 5 * (usize::from(hand.counts[5]) + usize::from(hand.counts[6]));
                for (sq, piece) in board.board.iter().enumerate() {
                    let in_camp = if color == Color::Black { sq % 9 < 3 } else { sq % 9 >= 6 };
                    if in_camp && !piece.is_none() && piece.color == color && piece.piece_type != PieceType::King {
                        expected += if matches!(piece.piece_type, PieceType::Bishop | PieceType::Rook | PieceType::Horse | PieceType::Dragon) { 5 } else { 1 };
                    }
                }
                assert_eq!(entering_king_points(&board, color), expected);
            }
        }
    }
    #[test]
    fn ek_indices_use_each_owners_points_in_both_perspectives() {
        let mut board = ShogiBoard::default();
        board.black_king_sq = Square(35); board.white_king_sq = Square(36);
        board.board[35] = Piece::new(Color::Black, PieceType::King);
        board.board[36] = Piece::new(Color::White, PieceType::King);
        board.board[0] = Piece::new(Color::Black, PieceType::Rook);
        board.board[8] = Piece::new(Color::White, PieceType::Pawn);
        board.black_hand.counts[0] = 5;
        board.white_hand.counts[5] = 1;
        for side in [Color::Black, Color::White] {
            board.side_to_move = side;
            let mut stm = [0; 42]; let mut nstm = [0; 42];
            let (a,b) = fill_halfkahm2_cyf_options(&board, &mut stm, &mut nstm, false, false, true);
            for (view, rows, n) in [(side, &stm[..], a), (side.opponent(), &nstm[..], b)] {
                let mirror = is_hm_mirror(board.king_square(view), view);
                for owner in [view, view.opponent()] {
                    let bucket = (entering_king_points(&board, owner) / 4).min(7);
                    let square = normalize_sq(board.king_square(owner), view, mirror).index();
                    let expected = HALFKA_HM2_DIMENSIONS + (usize::from(owner != view) * 8 + bucket) * 81 + square;
                    assert!(rows[..n].contains(&(expected as i32)));
                }
            }
        }
    }
    #[test]
    fn entering_king_and_mirrors() {
        let mut b = ShogiBoard::default(); b.black_hand.counts = [1,2,0,0,0,1,1];
        b.board[0] = Piece::new(Color::Black, PieceType::Horse);
        b.board[1] = Piece::new(Color::Black, PieceType::ProPawn);
        b.board[3] = Piece::new(Color::Black, PieceType::Dragon);
        b.board[8] = Piece::new(Color::White, PieceType::Dragon);
        assert_eq!(entering_king_points(&b, Color::Black), 19); assert_eq!(entering_king_points(&b, Color::White), 5);
        let mut board = ShogiBoard::default(); board.black_king_sq = Square(35); board.white_king_sq = Square(27);
        for (sq, color, kind) in [(35,Color::Black,PieceType::King),(27,Color::White,PieceType::King),
            (23,Color::Black,PieceType::Pawn),(22,Color::White,PieceType::Silver)] { board.board[sq]=Piece::new(color,kind); }
        let mut mirror = board.clone();
        for i in 0..81 { mirror.board[Square(i as u8).mirror_file().index()] = board.board[i]; }
        mirror.black_king_sq = board.black_king_sq.mirror_file(); mirror.white_king_sq = board.white_king_sq.mirror_file();
        let mut a=[0;CYF_MAX_ACTIVE]; let mut b=[0;CYF_MAX_ACTIVE]; let mut ma=[0;CYF_MAX_ACTIVE]; let mut mb=[0;CYF_MAX_ACTIVE];
        let (na,nb)=fill_halfkahm2_cyf_indices(&board,&mut a,&mut b);
        let (nma,nmb)=fill_halfkahm2_cyf_indices(&mirror,&mut ma,&mut mb);
        a[..na].sort_unstable(); b[..nb].sort_unstable(); ma[..nma].sort_unstable(); mb[..nmb].sort_unstable();
        assert_eq!(&a[..na],&ma[..nma]); assert_eq!(&b[..nb],&mb[..nmb]);
        assert_eq!(fill_halfkahm2_cyf_indices(&board,&mut [],&mut []),(na,nb));
    }
}
