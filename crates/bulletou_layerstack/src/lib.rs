mod train_arch;
pub use train_arch::{TrainArch, Sfnn2Arch};
mod factorizer;
pub use factorizer::{SfnnFactorizerSpec, SfnnFactorizerAlphaSpec};
mod bucket_stats;
mod bucket_counting;
pub use bucket_stats::{bucket_stats_percentile, bucket_stats_mean, bucket_stats_stddev, bucket_count_percentile, bucket_count_mean, bucket_count_stddev};
pub use bucket_counting::add_sfnn_bucket_counts_from_positions;
mod bucket_counts;
pub use bucket_counts::SfnnBucketCounts;

use bulletou_lib::value::yaneuraou_kppt::KppFormat;
use clap::ValueEnum;
use bulletou_lib::game::outputs::{ShogiSfnnHandBucketKind, ShogiSfnnKingBucketKind, ShogiSfnnLayerStackBucketKind, ShogiSfnnProgressBucketKind};

const SFNN_LAYERSTACK_EXPECTED: &str = "[hand4|hand16|hand64|hand64z|hand256|hand1024] [k3k3|k4k4|k5k5|k8k8|k9k9|k9k9z|k13k13z|k21k21|k21k21z|k29k29] [progress2|progress3|progress4|progress8|progress16|progress32]";

/// LayerStack bucketing scheme for the SFNN family. Selects which
/// per-position bucket index is used to choose the active MLP stack
/// from the LayerStacks array, and implicitly determines the **stack
/// count** (the network model uses one bucket per stack).
///
/// Supported choices mirror YaneuraOu's `stack_index_for_nnue`, so the trained
/// `nn.bin` is engine-loadable and evaluation matches between training and
/// inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LayerStackMode {
    /// Single stack, no position-dependent LayerStack bucketing.
    Single,
    /// 3 x 3 = 9 stacks, indexed by `(friend_king_rank/3, enemy_king_rank/3)`.
    /// Matches YaneuraOu `stack_index_for_nnue` byte-for-byte.
    #[default]
    Kingrank3by3,
    /// 9 x 9 = 81 stacks, indexed by exact friend/enemy king ranks.
    Kingrank9by9,
    /// 21 x 21 = 441 stacks, indexed by coarse/opponent-field king squares.
    Kingrank21by21,
    /// 29 x 29 = 841 stacks, indexed by coarse/opponent-field king squares.
    Kingrank29by29,
    /// 8 x 8 = 64 stacks, indexed by side-to-move / non-side 3-bit hand-presence bucket.
    Hand64,
    /// 64 hand buckets x 9 king-rank buckets = 576 stacks.
    Hand64Kingrank3by3,
    /// 64 hand buckets x 81 king-rank buckets = 5184 stacks.
    Hand64Kingrank9by9,
    /// 64 hand buckets x 441 king buckets = 28224 stacks.
    Hand64Kingrank21by21,
    /// 64 hand buckets x 841 king buckets = 53824 stacks.
    Hand64Kingrank29by29,
    /// 16 x 16 = 256 stacks, indexed by side-to-move / non-side hand-presence bucket.
    Hand256,
    /// 256 hand buckets x 9 king-rank buckets = 2304 stacks.
    Hand256Kingrank3by3,
    /// 256 hand buckets x 81 king-rank buckets = 20736 stacks.
    Hand256Kingrank9by9,
    /// 256 hand buckets x 441 king buckets = 112896 stacks.
    Hand256Kingrank21by21,
    /// 256 hand buckets x 841 king buckets = 215296 stacks.
    Hand256Kingrank29by29,
    /// 32 x 32 = 1024 stacks, indexed by side-to-move / non-side hand-presence bucket.
    Hand1024,
    /// 1024 hand buckets x 9 king-rank buckets = 9216 stacks.
    Hand1024Kingrank3by3,
    /// 1024 hand buckets x 81 king-rank buckets = 82944 stacks.
    Hand1024Kingrank9by9,
    /// 1024 hand buckets x 441 king buckets = 451584 stacks.
    Hand1024Kingrank21by21,
    /// 1024 hand buckets x 841 king buckets = 861184 stacks.
    Hand1024Kingrank29by29,
    /// Axis-composed LayerStack bucket. Used for progress buckets and for
    /// token-order canonicalisation compatible with YaneuraOu.
    Custom { hand: ShogiSfnnHandBucketKind, king: ShogiSfnnKingBucketKind, progress: ShogiSfnnProgressBucketKind },
}

impl LayerStackMode {
    /// Human-facing display name.
    pub fn cli_name(self) -> std::borrow::Cow<'static, str> {
        match self {
            LayerStackMode::Single => "none(single-stack)".into(),
            LayerStackMode::Kingrank3by3 => "k3k3(king3-by-king3)".into(),
            LayerStackMode::Kingrank9by9 => "k9k9(king9-by-king9)".into(),
            LayerStackMode::Kingrank21by21 => "k21k21(king21-by-king21)".into(),
            LayerStackMode::Kingrank29by29 => "k29k29(king29-by-king29)".into(),
            LayerStackMode::Hand64 => "hand64".into(),
            LayerStackMode::Hand64Kingrank3by3 => "hand64_k3k3".into(),
            LayerStackMode::Hand64Kingrank9by9 => "hand64_k9k9".into(),
            LayerStackMode::Hand64Kingrank21by21 => "hand64_k21k21".into(),
            LayerStackMode::Hand64Kingrank29by29 => "hand64_k29k29".into(),
            LayerStackMode::Hand256 => "hand256".into(),
            LayerStackMode::Hand256Kingrank3by3 => "hand256_k3k3".into(),
            LayerStackMode::Hand256Kingrank9by9 => "hand256_k9k9".into(),
            LayerStackMode::Hand256Kingrank21by21 => "hand256_k21k21".into(),
            LayerStackMode::Hand256Kingrank29by29 => "hand256_k29k29".into(),
            LayerStackMode::Hand1024 => "hand1024".into(),
            LayerStackMode::Hand1024Kingrank3by3 => "hand1024_k3k3".into(),
            LayerStackMode::Hand1024Kingrank9by9 => "hand1024_k9k9".into(),
            LayerStackMode::Hand1024Kingrank21by21 => "hand1024_k21k21".into(),
            LayerStackMode::Hand1024Kingrank29by29 => "hand1024_k29k29".into(),
            LayerStackMode::Custom { .. } => self.arch_suffix().into_owned().into(),
        }
    }

    /// Short YaneuraOu architecture suffix.
    pub fn arch_suffix(self) -> std::borrow::Cow<'static, str> {
        match self {
            LayerStackMode::Single => "".into(),
            LayerStackMode::Kingrank3by3 => "k3k3".into(),
            LayerStackMode::Kingrank9by9 => "k9k9".into(),
            LayerStackMode::Kingrank21by21 => "k21k21".into(),
            LayerStackMode::Kingrank29by29 => "k29k29".into(),
            LayerStackMode::Hand64 => "hand64".into(),
            LayerStackMode::Hand64Kingrank3by3 => "hand64_k3k3".into(),
            LayerStackMode::Hand64Kingrank9by9 => "hand64_k9k9".into(),
            LayerStackMode::Hand64Kingrank21by21 => "hand64_k21k21".into(),
            LayerStackMode::Hand64Kingrank29by29 => "hand64_k29k29".into(),
            LayerStackMode::Hand256 => "hand256".into(),
            LayerStackMode::Hand256Kingrank3by3 => "hand256_k3k3".into(),
            LayerStackMode::Hand256Kingrank9by9 => "hand256_k9k9".into(),
            LayerStackMode::Hand256Kingrank21by21 => "hand256_k21k21".into(),
            LayerStackMode::Hand256Kingrank29by29 => "hand256_k29k29".into(),
            LayerStackMode::Hand1024 => "hand1024".into(),
            LayerStackMode::Hand1024Kingrank3by3 => "hand1024_k3k3".into(),
            LayerStackMode::Hand1024Kingrank9by9 => "hand1024_k9k9".into(),
            LayerStackMode::Hand1024Kingrank21by21 => "hand1024_k21k21".into(),
            LayerStackMode::Hand1024Kingrank29by29 => "hand1024_k29k29".into(),
            LayerStackMode::Custom { hand, king, progress } => {
                let mut parts = Vec::new();
                match hand {
                    ShogiSfnnHandBucketKind::None => {}
                    ShogiSfnnHandBucketKind::Hand4 => parts.push("hand4"),
                    ShogiSfnnHandBucketKind::Hand16 => parts.push("hand16"),
                    ShogiSfnnHandBucketKind::Hand64 => parts.push("hand64"),
                    ShogiSfnnHandBucketKind::Hand64z => parts.push("hand64z"),
                    ShogiSfnnHandBucketKind::Hand256 => parts.push("hand256"),
                    ShogiSfnnHandBucketKind::Hand1024 => parts.push("hand1024"),
                }
                match king {
                    ShogiSfnnKingBucketKind::None => {}
                    ShogiSfnnKingBucketKind::KingRank9 => parts.push("k3k3"),
                    ShogiSfnnKingBucketKind::KingRank16 => parts.push("k4k4"),
                    ShogiSfnnKingBucketKind::KingRank25 => parts.push("k5k5"),
                    ShogiSfnnKingBucketKind::King8ByKing8 => parts.push("k8k8"),
                    ShogiSfnnKingBucketKind::KingRank81 => parts.push("k9k9"),
                    ShogiSfnnKingBucketKind::King9ZoneByKing9Zone => parts.push("k9k9z"),
                    ShogiSfnnKingBucketKind::King13ZoneByKing13Zone => parts.push("k13k13z"),
                    ShogiSfnnKingBucketKind::King21ByKing21 => parts.push("k21k21"),
                    ShogiSfnnKingBucketKind::King21ZoneByKing21Zone => parts.push("k21k21z"),
                    ShogiSfnnKingBucketKind::King29ByKing29 => parts.push("k29k29"),
                }
                match progress {
                    ShogiSfnnProgressBucketKind::None => {}
                    ShogiSfnnProgressBucketKind::Progress2 => parts.push("progress2"),
                    ShogiSfnnProgressBucketKind::Progress3 => parts.push("progress3"),
                    ShogiSfnnProgressBucketKind::Progress4 => parts.push("progress4"),
                    ShogiSfnnProgressBucketKind::Progress8 => parts.push("progress8"),
                    ShogiSfnnProgressBucketKind::Progress16 => parts.push("progress16"),
                    ShogiSfnnProgressBucketKind::Progress32 => parts.push("progress32"),
                }
                parts.join("_").into()
            }
        }
    }

    /// Number of LayerStacks this bucketing scheme produces.
    pub fn num_stacks(self) -> usize {
        self.bucket_kind().num_stacks()
    }

    pub fn progress_bucket_count(self) -> usize {
        match self {
            LayerStackMode::Custom { progress, .. } => progress.bucket_count(),
            _ => 1,
        }
    }

    pub fn factorizer_king_axis_dim(self) -> usize {
        match self {
            LayerStackMode::Single | LayerStackMode::Hand64 | LayerStackMode::Hand256 | LayerStackMode::Hand1024 => 0,
            LayerStackMode::Kingrank3by3
            | LayerStackMode::Hand64Kingrank3by3
            | LayerStackMode::Hand256Kingrank3by3
            | LayerStackMode::Hand1024Kingrank3by3 => 3,
            LayerStackMode::Kingrank9by9
            | LayerStackMode::Hand64Kingrank9by9
            | LayerStackMode::Hand256Kingrank9by9
            | LayerStackMode::Hand1024Kingrank9by9 => 9,
            LayerStackMode::Kingrank21by21
            | LayerStackMode::Hand64Kingrank21by21
            | LayerStackMode::Hand256Kingrank21by21
            | LayerStackMode::Hand1024Kingrank21by21 => 21,
            LayerStackMode::Kingrank29by29
            | LayerStackMode::Hand64Kingrank29by29
            | LayerStackMode::Hand256Kingrank29by29
            | LayerStackMode::Hand1024Kingrank29by29 => 29,
            LayerStackMode::Custom { king, .. } => king.axis_dim(),
        }
    }

    pub fn factorizer_hand_axis_dim(self) -> usize {
        match self {
            LayerStackMode::Single
            | LayerStackMode::Kingrank3by3
            | LayerStackMode::Kingrank9by9
            | LayerStackMode::Kingrank21by21
            | LayerStackMode::Kingrank29by29 => 0,
            LayerStackMode::Hand64
            | LayerStackMode::Hand64Kingrank3by3
            | LayerStackMode::Hand64Kingrank9by9
            | LayerStackMode::Hand64Kingrank21by21
            | LayerStackMode::Hand64Kingrank29by29 => 8,
            LayerStackMode::Hand256
            | LayerStackMode::Hand256Kingrank3by3
            | LayerStackMode::Hand256Kingrank9by9
            | LayerStackMode::Hand256Kingrank21by21
            | LayerStackMode::Hand256Kingrank29by29 => 16,
            LayerStackMode::Hand1024
            | LayerStackMode::Hand1024Kingrank3by3
            | LayerStackMode::Hand1024Kingrank9by9
            | LayerStackMode::Hand1024Kingrank21by21
            | LayerStackMode::Hand1024Kingrank29by29 => 32,
            LayerStackMode::Custom { hand, .. } => match hand {
                ShogiSfnnHandBucketKind::None => 0,
                ShogiSfnnHandBucketKind::Hand4 => 2,
                ShogiSfnnHandBucketKind::Hand16 => 4,
                ShogiSfnnHandBucketKind::Hand64 => 8,
                ShogiSfnnHandBucketKind::Hand64z => 8,
                ShogiSfnnHandBucketKind::Hand256 => 16,
                ShogiSfnnHandBucketKind::Hand1024 => 32,
            },
        }
    }

    pub fn bucket_kind(self) -> ShogiSfnnLayerStackBucketKind {
        match self {
            LayerStackMode::Single => ShogiSfnnLayerStackBucketKind::Single,
            LayerStackMode::Kingrank3by3 => ShogiSfnnLayerStackBucketKind::KingRank9,
            LayerStackMode::Kingrank9by9 => ShogiSfnnLayerStackBucketKind::KingRank81,
            LayerStackMode::Kingrank21by21 => ShogiSfnnLayerStackBucketKind::King21ByKing21,
            LayerStackMode::Kingrank29by29 => ShogiSfnnLayerStackBucketKind::King29ByKing29,
            LayerStackMode::Hand64 => ShogiSfnnLayerStackBucketKind::Hand64,
            LayerStackMode::Hand64Kingrank3by3 => ShogiSfnnLayerStackBucketKind::Hand64KingRank9,
            LayerStackMode::Hand64Kingrank9by9 => ShogiSfnnLayerStackBucketKind::Hand64KingRank81,
            LayerStackMode::Hand64Kingrank21by21 => ShogiSfnnLayerStackBucketKind::Hand64King21ByKing21,
            LayerStackMode::Hand64Kingrank29by29 => ShogiSfnnLayerStackBucketKind::Hand64King29ByKing29,
            LayerStackMode::Hand256 => ShogiSfnnLayerStackBucketKind::Hand256,
            LayerStackMode::Hand256Kingrank3by3 => ShogiSfnnLayerStackBucketKind::Hand256KingRank9,
            LayerStackMode::Hand256Kingrank9by9 => ShogiSfnnLayerStackBucketKind::Hand256KingRank81,
            LayerStackMode::Hand256Kingrank21by21 => ShogiSfnnLayerStackBucketKind::Hand256King21ByKing21,
            LayerStackMode::Hand256Kingrank29by29 => ShogiSfnnLayerStackBucketKind::Hand256King29ByKing29,
            LayerStackMode::Hand1024 => ShogiSfnnLayerStackBucketKind::Hand1024,
            LayerStackMode::Hand1024Kingrank3by3 => ShogiSfnnLayerStackBucketKind::Hand1024KingRank9,
            LayerStackMode::Hand1024Kingrank9by9 => ShogiSfnnLayerStackBucketKind::Hand1024KingRank81,
            LayerStackMode::Hand1024Kingrank21by21 => ShogiSfnnLayerStackBucketKind::Hand1024King21ByKing21,
            LayerStackMode::Hand1024Kingrank29by29 => ShogiSfnnLayerStackBucketKind::Hand1024King29ByKing29,
            LayerStackMode::Custom { hand, king, progress } => ShogiSfnnLayerStackBucketKind::new(hand, king, progress),
        }
    }
}

fn layerstack_from_axes(
    hand: ShogiSfnnHandBucketKind,
    king: ShogiSfnnKingBucketKind,
    progress: ShogiSfnnProgressBucketKind,
) -> LayerStackMode {
    if progress != ShogiSfnnProgressBucketKind::None {
        return LayerStackMode::Custom { hand, king, progress };
    }
    match (hand, king) {
        (ShogiSfnnHandBucketKind::None, ShogiSfnnKingBucketKind::None) => LayerStackMode::Single,
        (ShogiSfnnHandBucketKind::None, ShogiSfnnKingBucketKind::KingRank9) => LayerStackMode::Kingrank3by3,
        (ShogiSfnnHandBucketKind::None, ShogiSfnnKingBucketKind::KingRank81) => LayerStackMode::Kingrank9by9,
        (ShogiSfnnHandBucketKind::None, ShogiSfnnKingBucketKind::King21ByKing21) => LayerStackMode::Kingrank21by21,
        (ShogiSfnnHandBucketKind::None, ShogiSfnnKingBucketKind::King29ByKing29) => LayerStackMode::Kingrank29by29,
        (ShogiSfnnHandBucketKind::Hand64, ShogiSfnnKingBucketKind::None) => LayerStackMode::Hand64,
        (ShogiSfnnHandBucketKind::Hand64, ShogiSfnnKingBucketKind::KingRank9) => LayerStackMode::Hand64Kingrank3by3,
        (ShogiSfnnHandBucketKind::Hand64, ShogiSfnnKingBucketKind::KingRank81) => LayerStackMode::Hand64Kingrank9by9,
        (ShogiSfnnHandBucketKind::Hand64, ShogiSfnnKingBucketKind::King21ByKing21) => {
            LayerStackMode::Hand64Kingrank21by21
        }
        (ShogiSfnnHandBucketKind::Hand64, ShogiSfnnKingBucketKind::King29ByKing29) => {
            LayerStackMode::Hand64Kingrank29by29
        }
        (ShogiSfnnHandBucketKind::Hand256, ShogiSfnnKingBucketKind::None) => LayerStackMode::Hand256,
        (ShogiSfnnHandBucketKind::Hand256, ShogiSfnnKingBucketKind::KingRank9) => LayerStackMode::Hand256Kingrank3by3,
        (ShogiSfnnHandBucketKind::Hand256, ShogiSfnnKingBucketKind::KingRank81) => LayerStackMode::Hand256Kingrank9by9,
        (ShogiSfnnHandBucketKind::Hand256, ShogiSfnnKingBucketKind::King21ByKing21) => {
            LayerStackMode::Hand256Kingrank21by21
        }
        (ShogiSfnnHandBucketKind::Hand256, ShogiSfnnKingBucketKind::King29ByKing29) => {
            LayerStackMode::Hand256Kingrank29by29
        }
        (ShogiSfnnHandBucketKind::Hand1024, ShogiSfnnKingBucketKind::None) => LayerStackMode::Hand1024,
        (ShogiSfnnHandBucketKind::Hand1024, ShogiSfnnKingBucketKind::KingRank9) => LayerStackMode::Hand1024Kingrank3by3,
        (ShogiSfnnHandBucketKind::Hand1024, ShogiSfnnKingBucketKind::KingRank81) => {
            LayerStackMode::Hand1024Kingrank9by9
        }
        (ShogiSfnnHandBucketKind::Hand1024, ShogiSfnnKingBucketKind::King21ByKing21) => {
            LayerStackMode::Hand1024Kingrank21by21
        }
        (ShogiSfnnHandBucketKind::Hand1024, ShogiSfnnKingBucketKind::King29ByKing29) => {
            LayerStackMode::Hand1024Kingrank29by29
        }
        (hand, king) => LayerStackMode::Custom { hand, king, progress },
    }
}

pub fn parse_sfnn_layerstack_spec(raw: &str, arch: &str) -> Result<LayerStackMode, String> {
    if raw.trim().is_empty() {
        return Ok(LayerStackMode::Single);
    }

    let normalized = raw
        .to_ascii_lowercase()
        .replace("king3_by_king3", "k3k3")
        .replace("king4_by_king4", "k4k4")
        .replace("king5_by_king5", "k5k5")
        .replace("king8_by_king8", "k8k8")
        .replace("king9_by_king9", "k9k9")
        .replace("king9z_by_king9z", "k9k9z")
        .replace("king9zone_by_king9zone", "k9k9z")
        .replace("king21z_by_king21z", "k21k21z")
        .replace("king21zone_by_king21zone", "k21k21z")
        .replace("king13z_by_king13z", "k13k13z")
        .replace("king13zone_by_king13zone", "k13k13z")
        .replace("king21_by_king21", "k21k21")
        .replace("king29_by_king29", "k29k29");

    let mut hand = ShogiSfnnHandBucketKind::None;
    let mut king = ShogiSfnnKingBucketKind::None;
    let mut progress = ShogiSfnnProgressBucketKind::None;

    for token in normalized.split('_').filter(|token| !token.is_empty()) {
        match token {
            "hand4" | "hand16" | "hand64" | "hand64z" | "hand256" | "hand1024" => {
                if hand != ShogiSfnnHandBucketKind::None {
                    return Err(format!("invalid arch `{arch}`: duplicate SFNN hand bucket token in `{raw}`"));
                }
                hand = match token {
                    "hand4" => ShogiSfnnHandBucketKind::Hand4,
                    "hand16" => ShogiSfnnHandBucketKind::Hand16,
                    "hand64" => ShogiSfnnHandBucketKind::Hand64,
                    "hand64z" => ShogiSfnnHandBucketKind::Hand64z,
                    "hand256" => ShogiSfnnHandBucketKind::Hand256,
                    "hand1024" => ShogiSfnnHandBucketKind::Hand1024,
                    _ => unreachable!(),
                };
            }
            "k3k3" | "k4k4" | "k5k5" | "k8k8" | "k9k9" | "k9k9z" | "k13k13z" | "k21k21" | "k21k21z" | "k29k29" => {
                if king != ShogiSfnnKingBucketKind::None {
                    return Err(format!("invalid arch `{arch}`: duplicate SFNN king bucket token in `{raw}`"));
                }
                king = match token {
                    "k3k3" => ShogiSfnnKingBucketKind::KingRank9,
                    "k4k4" => ShogiSfnnKingBucketKind::KingRank16,
                    "k5k5" => ShogiSfnnKingBucketKind::KingRank25,
                    "k8k8" => ShogiSfnnKingBucketKind::King8ByKing8,
                    "k9k9" => ShogiSfnnKingBucketKind::KingRank81,
                    "k9k9z" => ShogiSfnnKingBucketKind::King9ZoneByKing9Zone,
                    "k13k13z" => ShogiSfnnKingBucketKind::King13ZoneByKing13Zone,
                    "k21k21" => ShogiSfnnKingBucketKind::King21ByKing21,
                    "k21k21z" => ShogiSfnnKingBucketKind::King21ZoneByKing21Zone,
                    "k29k29" => ShogiSfnnKingBucketKind::King29ByKing29,
                    _ => unreachable!(),
                };
            }
            "progress2" | "progress3" | "progress4" | "progress8" | "progress16" | "progress32" => {
                if progress != ShogiSfnnProgressBucketKind::None {
                    return Err(format!("invalid arch `{arch}`: duplicate SFNN progress bucket token in `{raw}`"));
                }
                progress = match token {
                    "progress2" => ShogiSfnnProgressBucketKind::Progress2,
                    "progress3" => ShogiSfnnProgressBucketKind::Progress3,
                    "progress4" => ShogiSfnnProgressBucketKind::Progress4,
                    "progress8" => ShogiSfnnProgressBucketKind::Progress8,
                    "progress16" => ShogiSfnnProgressBucketKind::Progress16,
                    "progress32" => ShogiSfnnProgressBucketKind::Progress32,
                    _ => unreachable!(),
                };
            }
            "ls9" => {
                return Err(format!(
                    "invalid arch `{arch}`: ls9 is no longer supported; use one of {SFNN_LAYERSTACK_EXPECTED}"
                ));
            }
            other => {
                return Err(format!(
                    "invalid arch `{arch}`: unsupported SFNN layer stack token `{other}` in `{raw}`; expected {SFNN_LAYERSTACK_EXPECTED}"
                ));
            }
        }
    }

    Ok(layerstack_from_axes(hand, king, progress))
}


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FullThreatArch {
    pub width: usize,
    pub king: Option<&'static str>,
    pub hand: Option<&'static str>,
    pub symdedup: bool,
}

impl FullThreatArch {
    pub fn parse(name: &str) -> Option<Self> {
        let tail = name.strip_prefix("SFNNV20_HALFKAHM2_THREATFULL")?;
        let symdedup = tail.starts_with("SD_");
        let shape = tail.strip_prefix("SD_").or_else(|| tail.strip_prefix('_'))?;
        let (width, head) = shape.split_once('_')?;
        let width = match width {
            "1024" => 1024,
            "1536" => 1536,
            "2048" => 2048,
            "2304" => 2304,
            _ => return None,
        };
        let (head, hand) = match head.rsplit_once('_') {
            Some((body, suffix)) if suffix.starts_with("HAND") => {
                let token = ["hand4","hand16","hand64","hand64z","hand256","hand1024"]
                    .into_iter().find(|h| h.eq_ignore_ascii_case(suffix))?;
                (body, Some(token))
            }
            _ => (head,None),
        };
        let king = match head {
            "16_32_PROGRESS8" => None,
            _ => {
                let token = head.strip_prefix("16_64_")?;
                Some(Self::KING_STACKS.into_iter().find(|k| k.eq_ignore_ascii_case(token))?)
            }
        };
        if let Some(hand) = hand {
            let spec = parse_sfnn_layerstack_spec(&format!("{hand}_{}",king?),name).ok()?;
            if spec.num_stacks() > 4096 { return None; }
        }
        Some(Self { width, king, hand, symdedup })
    }

    pub const KING_STACKS: [&'static str; 10] = [
        "k3k3", "k4k4", "k5k5", "k8k8", "k9k9", "k9k9z", "k13k13z", "k21k21", "k21k21z", "k29k29",
    ];

    pub fn cli_name(self) -> String {
        let profile = if self.symdedup { "SD" } else { "" };
        let head = self.king.map_or_else(|| "32_Progress8".to_string(), |king| format!("64_{king}"));
        let suffix = self.hand.map_or_else(String::new, |hand| format!("_{hand}"));
        format!("SFNNv20_halfkahm2_ThreatFull{profile}_{}_16_{head}{suffix}", self.width)
    }
}


#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[clap(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum EvalType {
    /// KPPT family: train KK, KKP, and KPP sequentially and assemble the
    /// three-file KPPT eval (`KK_synthesized.bin` / `KKP_synthesized.bin` /
    /// `KPP_synthesized.bin`) per save. The engine requires all three
    /// files together; single-component sub-trainings are not exposed as
    /// CLI options (they exist as internal helpers driven by `KPPT`).
    Kppt,
    /// KPP_KKPT family (factorised KPPT): same as `KPPT` but KPP is written
    /// in the KPP_KKPT layout (no turn channel; half the KPP file size).
    KppKkpt,
    /// NNUE HalfKP. Original YaneuraOu halfkp_256x2-32-32 (Nasu-san PR #75,
    /// 2018): dual-perspective HalfKP feature transformer + 4-layer
    /// ClippedReLU network. Writes a YaneuraOu / Stockfish nnue-pytorch
    /// compatible `nn.bin` per save. Architecture is selected via `--arch`
    /// (default `NNUE_halfkp_256x2_32_32`).
    NnueHalfkp,
    /// NNUE K-P. YaneuraOu kp_256x2-32-32  - same 4-layer ClippedReLU network
    /// as halfkp_256x2-32-32, but the input is `FeatureSet<K, P>` (K = 162
    /// king features, P = 1548 piece features per perspective; 1710 total)
    /// instead of HalfKP's (king x piece) cross product. Architecture is
    /// selected via `--arch` (default `NNUE_kp_256x2_32_32`).
    NnueKp,
    /// NNUE K-A2. YaneuraOu `FeatureSet<K, A2>`  - same 4-layer ClippedReLU
    /// network as kp_256x2-32-32, but the piece feature is A2 (1629 dims,
    /// kings collapsed onto friend plane via v2 encoding) so both kings
    /// participate in the piece feature in addition to K (162 dims). Input
    /// total = 1791 dims per perspective. Same architecture knob (`--arch`)
    /// as NNUE_KP / NNUE_HALFKP. Matches YaneuraOu's
    /// `YANEURAOU_ENGINE_NNUE_ka2_*` build (single LayerStack, no SFNN
    /// post-FT structure).
    NnueKa2,
    /// NNUE HalfKPE9. YaneuraOu halfkpe9_*  - HalfKP x9 effect-count buckets
    /// (`per-square own/opponent attacker count, 0/1/2 clipped, 3x3=9
    /// combinations`). Input dim is 1,128,492 per perspective (= HalfKP x 9). Same 4-layer ClippedReLU network as halfkp / kp. Requires
    /// piece-effect computation, which BulletOu's threat module already
    /// provides.
    NnueHalfkpe9,
    /// NNUE HalfKP_vm. YaneuraOu halfkpvm_*  - HalfKP with file-mirror
    /// folding: king positions on files 6-9 are mirrored to files 1-4,
    /// halving the input dimension to 69,660 per perspective (= 45 king
    /// buckets x 1548 piece inputs). Same 4-layer ClippedReLU network as
    /// the rest of the NNUE family.
    NnueHalfkpvm,
    /// SFNN-1536 with `HalfKA_hm1` input (= strict v1, both kings on
    /// separate planes, 76,950 dim). LayerStacks family  - uses a 9-stack
    /// MLP (FT -> fc_0(L1+1 PSQT-shortcut) -> CReLU + SqrCReLU concat -> fc_1 -> fc_2 -> +PSQT bypass). Bucketing is selected by the `--arch`
    /// LayerStack suffix.
    /// `--arch SFNN_halfkahm1_1536_15_32_k3k3` matches the corresponding
    /// YaneuraOu SFNN dynamic build.
    SfnnHalfka1hm,
    /// SFNN-1536 with `HalfKA_hm2` input (= strict v2, enemy king
    /// collapsed onto friend plane, 73,305 dim). This is the variant
    /// `YANEURAOU_ENGINE_SFNN1536` alias uses. Identical network topology
    /// to `SFNN_HALFKA1HM`, only the input feature differs.
    SfnnHalfka2hm,
    /// SFNN with `HalfKA2` input (= non-mirrored 81 king buckets, enemy king
    /// collapsed onto the friend-king plane). Matches YaneuraOu dynamic
    /// `SFNN_halfka2_*_k3k3` architecture names.
    SfnnHalfka2,
    /// SFNN-1536 with `K + A2` input (= YaneuraOu `FeatureSet<K, A2>`,
    /// 1791 dim). K (162 king features) + A2 (1629 piece features,
    /// kings collapsed onto friend plane). No file-mirror, so input
    /// dimension is much smaller than HalfKA_hm2 but representation
    /// is also weaker (no king-anchor cross product). Matches
    /// YaneuraOu's `YANEURAOU_ENGINE_SFNN_ka2_*` build.
    /// Identical network topology and LayerStacks bucketing as the
    /// other SFNN variants.
    SfnnKa2,
}


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NnueArch {
    pub family: NnueArchFamily,
    pub feature: NnueArchFeature,
    pub cyf_ft8: bool,
    pub cyf_mixed: bool,
    pub cyf_flags: u8,
    pub cyf_marker: bool,
    pub l1: usize,
    pub l2: usize,
    pub l3: usize,
    pub layerstack: Option<LayerStackMode>,
    pub sfnn_l1_group_count: Option<usize>,
    pub sfnn_l1_common_size: Option<usize>,
    pub sfnn_l1_shard_size: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NnueArchFamily {
    Nnue,
    Sfnn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NnueArchFeature {
    Halfkp,
    Kp,
    Ka2,
    Halfkpe9,
    Halfkpvm,
    Halfka2,
    Halfkahm1,
    Halfkahm2,
}

impl NnueArch {
    pub fn new(
        family: NnueArchFamily,
        feature: NnueArchFeature,
        l1: usize,
        l2: usize,
        l3: usize,
        layerstack: Option<LayerStackMode>,
    ) -> Self {
        Self {
            family,
            feature,
            cyf_ft8: false,
            cyf_mixed: false,
            cyf_flags: 0,
            cyf_marker: false,
            l1,
            l2,
            l3,
            layerstack,
            sfnn_l1_group_count: None,
            sfnn_l1_common_size: None,
            sfnn_l1_shard_size: None,
        }
    }

    /// `(l1, l2, l3)` triple.
    pub fn dims(self) -> (usize, usize, usize) {
        (self.l1, self.l2, self.l3)
    }

    pub fn with_sfnn_l1_common_shard(mut self, common_size: usize, shard_size: usize, group_count: usize) -> Self {
        self.sfnn_l1_common_size = Some(common_size);
        self.sfnn_l1_shard_size = Some(shard_size);
        self.sfnn_l1_group_count = Some(group_count);
        self
    }

    pub fn sfnn_l1_group_count(self) -> usize {
        self.sfnn_l1_group_count.unwrap_or(1)
    }

    pub fn sfnn_l1_common_size(self) -> usize {
        self.sfnn_l1_common_size.unwrap_or(0)
    }

    pub fn sfnn_l1_shard_size(self) -> usize {
        self.sfnn_l1_shard_size.unwrap_or(0)
    }

    pub fn has_common_shard_sfnn_l1(self) -> bool {
        self.sfnn_l1_common_size().saturating_add(self.sfnn_l1_shard_size()) > 0
    }

    pub fn has_compact_sfnn_l1(self) -> bool {
        self.has_common_shard_sfnn_l1()
    }

    pub fn sfnn_l1_skip(self) -> bool {
        self.family == NnueArchFamily::Sfnn && self.l2 % 8 == 7
    }

    pub fn sfnn_l1_out(self) -> usize {
        self.l2 + usize::from(self.sfnn_l1_skip())
    }

    /// The arch's canonical CLI value.
    pub fn cli_name(self) -> String {
        if self.cyf_ft8 || self.cyf_mixed {
            let mut regular = self;
            regular.cyf_ft8 = false; regular.cyf_mixed = false;
            let base = regular.cli_name();
            let suffix = base.strip_prefix("SFNN_halfkahm2_").expect("CYF requires halfkahm2 SFNN");
            let mut prefix = if self.cyf_ft8 { "SFNN_FT8_halfkahm2".to_string() } else { "SFNN_halfkahm2".to_string() };
            if self.cyf_marker { prefix.push_str("_CYF"); }
            if self.cyf_flags & 1 != 0 { prefix.push_str("_ThreatFull"); }
            if self.cyf_flags & 2 != 0 { prefix.push_str("_NEE"); }
            if self.cyf_flags & 4 != 0 { prefix.push_str("_EK"); }
            // Preserve the two established canonical names.
            if self.cyf_marker && self.cyf_flags == 7 && self.dims() == (1024,15,64)
                && self.layerstack == parse_sfnn_layerstack_spec("progress8", "CYF").ok() {
                return format!("{prefix}_1024_15_64_Progress8");
            }
            return format!("{prefix}_{suffix}");
        }
        match self.family {
            NnueArchFamily::Nnue => {
                format!("NNUE_{}_{}x2_{}_{}", self.feature.arch_suffix(), self.l1, self.l2, self.l3)
            }
            NnueArchFamily::Sfnn => {
                let layerstack = self.layerstack.unwrap_or(LayerStackMode::Kingrank3by3);
                if self.has_common_shard_sfnn_l1() {
                    let base = format!(
                        "SFNN_{}_{}_{}_{}_c{}_s{}x{}",
                        self.feature.arch_suffix(),
                        self.l1,
                        self.l2,
                        self.l3,
                        self.sfnn_l1_common_size(),
                        self.sfnn_l1_shard_size(),
                        self.sfnn_l1_group_count()
                    );
                    if layerstack == LayerStackMode::Single {
                        base
                    } else {
                        format!("{base}_{}", layerstack.arch_suffix())
                    }
                } else {
                    let base = format!("SFNN_{}_{}_{}_{}", self.feature.arch_suffix(), self.l1, self.l2, self.l3);
                    if layerstack == LayerStackMode::Single {
                        base
                    } else {
                        format!("{base}_{}", layerstack.arch_suffix())
                    }
                }
            }
        }
    }

    pub fn expected_eval_type(self) -> EvalType {
        match (self.family, self.feature) {
            (NnueArchFamily::Nnue, NnueArchFeature::Halfkp) => EvalType::NnueHalfkp,
            (NnueArchFamily::Nnue, NnueArchFeature::Kp) => EvalType::NnueKp,
            (NnueArchFamily::Nnue, NnueArchFeature::Ka2) => EvalType::NnueKa2,
            (NnueArchFamily::Nnue, NnueArchFeature::Halfkpe9) => EvalType::NnueHalfkpe9,
            (NnueArchFamily::Nnue, NnueArchFeature::Halfkpvm) => EvalType::NnueHalfkpvm,
            (NnueArchFamily::Sfnn, NnueArchFeature::Halfkahm1) => EvalType::SfnnHalfka1hm,
            (NnueArchFamily::Sfnn, NnueArchFeature::Halfkahm2) => EvalType::SfnnHalfka2hm,
            (NnueArchFamily::Sfnn, NnueArchFeature::Halfka2) => EvalType::SfnnHalfka2,
            (NnueArchFamily::Sfnn, NnueArchFeature::Ka2) => EvalType::SfnnKa2,
            (NnueArchFamily::Nnue, NnueArchFeature::Halfka2)
            | (NnueArchFamily::Nnue, NnueArchFeature::Halfkahm1)
            | (NnueArchFamily::Nnue, NnueArchFeature::Halfkahm2)
            | (NnueArchFamily::Sfnn, NnueArchFeature::Halfkp)
            | (NnueArchFamily::Sfnn, NnueArchFeature::Kp)
            | (NnueArchFamily::Sfnn, NnueArchFeature::Halfkpe9)
            | (NnueArchFamily::Sfnn, NnueArchFeature::Halfkpvm) => {
                unreachable!("unsupported parsed architecture combination: {self:?}")
            }
        }
    }

    pub fn validate_dims(self, original: &str) -> Result<Self, String> {
        if self.l1 == 0 || self.l2 == 0 || self.l3 == 0 {
            return Err(format!("invalid arch `{original}`: L1/L2/L3 must all be > 0"));
        }
        if self.l1 % 32 != 0 {
            return Err(format!(
                "invalid arch `{original}`: L1 (= {}) must be a multiple of 32 (FT SIMD-padding requirement)",
                self.l1
            ));
        }
        if self.has_common_shard_sfnn_l1() {
            let group_count = self.sfnn_l1_group_count();
            let common_size = self.sfnn_l1_common_size();
            let shard_size = self.sfnn_l1_shard_size();
            if self.family != NnueArchFamily::Sfnn {
                return Err(format!("invalid arch `{original}`: common+shard L1 is only valid for SFNN"));
            }
            if group_count <= 1 || shard_size == 0 {
                return Err(format!(
                    "invalid arch `{original}`: common+shard SFNN L1 requires cN and sMxG with N>=0, M>0, and G>1"
                ));
            }
            let l1_out = self.sfnn_l1_out();
            if common_size + shard_size * group_count != self.l1 {
                return Err(format!(
                    "invalid arch `{original}`: common+shard SFNN L1 requires common + shard * group == FT"
                ));
            }
            if l1_out % group_count != 0 {
                return Err(format!(
                    "invalid arch `{original}`: common+shard SFNN L1 requires the fc0 output count to be divisible by group count"
                ));
            }
            if common_size % 64 != 0 || shard_size % 64 != 0 {
                return Err(format!(
                    "invalid arch `{original}`: common+shard SFNN L1 requires common and shard dimensions to be multiples of 64"
                ));
            }
        }
        Ok(self)
    }
}

impl NnueArchFeature {
    pub fn parse(raw: &str, family: NnueArchFamily, original: &str) -> Result<Self, String> {
        let normalized = raw.to_ascii_lowercase();
        let feature = match normalized.as_str() {
            "halfkp" => NnueArchFeature::Halfkp,
            "kp" => NnueArchFeature::Kp,
            "ka2" => NnueArchFeature::Ka2,
            "halfkpe9" => NnueArchFeature::Halfkpe9,
            "halfkpvm" => NnueArchFeature::Halfkpvm,
            "halfka2" => NnueArchFeature::Halfka2,
            "halfkahm1" => NnueArchFeature::Halfkahm1,
            "halfkahm2" => NnueArchFeature::Halfkahm2,
            _ => return Err(format!("invalid arch `{original}`: unsupported feature `{raw}`")),
        };

        let supported = matches!(
            (family, feature),
            (NnueArchFamily::Nnue, NnueArchFeature::Halfkp)
                | (NnueArchFamily::Nnue, NnueArchFeature::Kp)
                | (NnueArchFamily::Nnue, NnueArchFeature::Ka2)
                | (NnueArchFamily::Nnue, NnueArchFeature::Halfkpe9)
                | (NnueArchFamily::Nnue, NnueArchFeature::Halfkpvm)
                | (NnueArchFamily::Sfnn, NnueArchFeature::Halfkahm1)
                | (NnueArchFamily::Sfnn, NnueArchFeature::Halfkahm2)
                | (NnueArchFamily::Sfnn, NnueArchFeature::Halfka2)
                | (NnueArchFamily::Sfnn, NnueArchFeature::Ka2)
        );
        if !supported {
            let family_name = match family {
                NnueArchFamily::Nnue => "NNUE",
                NnueArchFamily::Sfnn => "SFNN",
            };
            return Err(format!("invalid arch `{original}`: feature `{raw}` is not supported for {family_name}"));
        }

        Ok(feature)
    }

    pub fn arch_suffix(self) -> &'static str {
        match self {
            NnueArchFeature::Halfkp => "halfkp",
            NnueArchFeature::Kp => "kp",
            NnueArchFeature::Ka2 => "ka2",
            NnueArchFeature::Halfkpe9 => "halfkpe9",
            NnueArchFeature::Halfkpvm => "halfkpvm",
            NnueArchFeature::Halfka2 => "halfka2",
            NnueArchFeature::Halfkahm1 => "halfkahm1",
            NnueArchFeature::Halfkahm2 => "halfkahm2",
        }
    }
}

impl std::fmt::Display for NnueArch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.cli_name())
    }
}



const SFNN_ARCH_EXPECTED: &str = "SFNN_<feature>_<FT>_<H1>_<H2>[_cN_sMxG][_<hand*>][_<k*>][_<progress*>]";

impl std::str::FromStr for NnueArch {
    type Err = String;

    /// Parse a YaneuraOu architecture name without the `YANEURAOU_ENGINE_`
    /// prefix. This is intentionally not compatible with the old
    /// `<L1>x2-<L2>-<L3>` shorthand.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.to_ascii_uppercase().starts_with("YANEURAOU_ENGINE_") {
            return Err(format!("invalid arch `{s}`: pass the architecture name without the YANEURAOU_ENGINE_ prefix"));
        }
        let parts: Vec<&str> = s.split('_').collect();
        let ft8 = parts.get(0).is_some_and(|x| x.eq_ignore_ascii_case("SFNN"))
            && parts.get(1).is_some_and(|x| x.eq_ignore_ascii_case("FT8"));
        let index = if ft8 { 2 } else { 1 };
        let half = parts.get(index).is_some_and(|x| x.eq_ignore_ascii_case("halfkahm2"));
        let marker = parts.get(index + 1).is_some_and(|x| x.eq_ignore_ascii_case("CYF"));
        if half && (ft8 || marker) {
            let mut i = index + 1 + usize::from(marker);
            let mut flags = 0u8;
            for (word, bit) in [("ThreatFull",1), ("NEE",2), ("EK",4)] {
                if parts.get(i).is_some_and(|x| x.eq_ignore_ascii_case(word)) { flags |= bit; i += 1; }
            }
            if flags & 2 != 0 && flags & 1 == 0 { return Err("CYF NEE requires ThreatFull".into()); }
            if !ft8 && !marker { return Err("CYF mixed FT requires the CYF marker".into()); }
            let normalized = format!("SFNN_halfkahm2_{}", parts[i..].join("_"));
            let mut arch: NnueArch = normalized.parse()?;
            if arch.l1 % 64 != 0 { return Err("CYF FT width must be a multiple of 64".into()); }
            if !matches!(arch.l2 % 8, 0 | 7) {
                return Err("CYF SFNN H1 must be 8n without shortcut or 8n-1 with shortcut".into());
            }
            arch.cyf_ft8 = ft8; arch.cyf_mixed = !ft8;
            arch.cyf_flags = flags; arch.cyf_marker = marker;
            return Ok(arch);
        }
        if s.eq_ignore_ascii_case("SFNN1536") {
            return NnueArch::new(
                NnueArchFamily::Sfnn,
                NnueArchFeature::Halfkahm2,
                1536,
                15,
                32,
                Some(LayerStackMode::Kingrank3by3),
            )
            .validate_dims(s);
        }

        let tokens: Vec<&str> = s.split('_').collect();
        if tokens.len() < 5 {
            return Err(format!(
                "invalid arch `{s}`: expected `NNUE_<feature>_<L1>x2_<L2>_<L3>` or `{SFNN_ARCH_EXPECTED}`"
            ));
        }

        let family = match tokens[0].to_ascii_uppercase().as_str() {
            "NNUE" => NnueArchFamily::Nnue,
            "SFNN" => NnueArchFamily::Sfnn,
            other => {
                return Err(format!("invalid arch `{s}`: first component must be NNUE or SFNN, got `{other}`"));
            }
        };
        let feature = NnueArchFeature::parse(tokens[1], family, s)?;

        match family {
            NnueArchFamily::Nnue => {
                if tokens.len() != 5 {
                    return Err(format!("invalid arch `{s}`: expected `NNUE_<feature>_<L1>x2_<L2>_<L3>`"));
                }
                let l1_part = tokens[2]
                    .strip_suffix("x2")
                    .or_else(|| tokens[2].strip_suffix("X2"))
                    .ok_or_else(|| format!("invalid arch `{s}`: `{}` must end with `x2`", tokens[2]))?;
                let l1: usize = l1_part
                    .parse()
                    .map_err(|_| format!("invalid arch `{s}`: L1 `{l1_part}` is not a positive integer"))?;
                let l2: usize = tokens[3]
                    .parse()
                    .map_err(|_| format!("invalid arch `{s}`: L2 `{}` is not a positive integer", tokens[3]))?;
                let l3: usize = tokens[4]
                    .parse()
                    .map_err(|_| format!("invalid arch `{s}`: L3 `{}` is not a positive integer", tokens[4]))?;
                NnueArch::new(family, feature, l1, l2, l3, None).validate_dims(s)
            }
            NnueArchFamily::Sfnn => {
                if tokens.len() < 5 {
                    return Err(format!("invalid arch `{s}`: expected `{SFNN_ARCH_EXPECTED}`"));
                }
                let l1: usize = tokens[2]
                    .parse()
                    .map_err(|_| format!("invalid arch `{s}`: FT `{}` is not a positive integer", tokens[2]))?;
                let l2: usize = tokens[3]
                    .parse()
                    .map_err(|_| format!("invalid arch `{s}`: H1 `{}` is not a positive integer", tokens[3]))?;
                let l3: usize = tokens[4]
                    .parse()
                    .map_err(|_| format!("invalid arch `{s}`: H2 `{}` is not a positive integer", tokens[4]))?;

                if tokens.len() == 5 {
                    return NnueArch::new(family, feature, l1, l2, l3, Some(LayerStackMode::Single)).validate_dims(s);
                }

                let mut layerstack_start = 5usize;
                let mut sfnn_l1_common_shard = None;
                if let Some(common_raw) = tokens[5].strip_prefix('c').or_else(|| tokens[5].strip_prefix('C')) {
                    if common_raw.is_empty() {
                        return Err(format!("invalid arch `{s}`: SFNN common token `{}` must look like cN", tokens[5]));
                    }
                    let common_size = common_raw.parse::<usize>().map_err(|_| {
                        format!("invalid arch `{s}`: SFNN common size `{common_raw}` is not an integer")
                    })?;
                    let shard_token = tokens.get(6).ok_or_else(|| {
                        format!("invalid arch `{s}`: common+shard SFNN L1 requires shard token like s256x8")
                    })?;
                    let shard_raw =
                        shard_token.strip_prefix('s').or_else(|| shard_token.strip_prefix('S')).ok_or_else(|| {
                            format!("invalid arch `{s}`: SFNN shard token `{shard_token}` must look like sMxG")
                        })?;
                    let (shard_size_raw, group_count_raw) =
                        shard_raw.split_once('x').or_else(|| shard_raw.split_once('X')).ok_or_else(|| {
                            format!("invalid arch `{s}`: SFNN shard token `{shard_token}` must look like sMxG")
                        })?;
                    let shard_size = shard_size_raw.parse::<usize>().map_err(|_| {
                        format!("invalid arch `{s}`: SFNN shard size `{shard_size_raw}` is not an integer")
                    })?;
                    let group_count = group_count_raw.parse::<usize>().map_err(|_| {
                        format!("invalid arch `{s}`: SFNN shard group count `{group_count_raw}` is not an integer")
                    })?;
                    sfnn_l1_common_shard = Some((common_size, shard_size, group_count));
                    layerstack_start = 7;
                } else if let Some(group_raw) = tokens[5].strip_prefix('g').or_else(|| tokens[5].strip_prefix('G')) {
                    let replacement = if let Ok(group_count) = group_raw.parse::<usize>() {
                        if group_count > 0 && l1 % group_count == 0 {
                            format!("c0_s{}x{group_count}", l1 / group_count)
                        } else {
                            "c0_sMxG".to_string()
                        }
                    } else {
                        "c0_sMxG".to_string()
                    };
                    return Err(format!(
                        "invalid arch `{s}`: `_gN` shorthand is no longer supported; use `_{replacement}` instead"
                    ));
                }
                let layerstack_spec = tokens[layerstack_start..].join("_");
                let layerstack = parse_sfnn_layerstack_spec(&layerstack_spec, s)?;
                let arch = NnueArch::new(family, feature, l1, l2, l3, Some(layerstack));
                let arch = if let Some((common_size, shard_size, group_count)) = sfnn_l1_common_shard {
                    arch.with_sfnn_l1_common_shard(common_size, shard_size, group_count)
                } else {
                    arch
                };
                arch.validate_dims(s)
            }
        }
    }
}


impl EvalType {
    pub fn default_net_id(self) -> &'static str {
        match self {
            EvalType::Kppt => "shogi_kppt",
            EvalType::KppKkpt => "shogi_kpp_kkpt",
            EvalType::NnueHalfkp => "shogi_nnue_halfkp",
            EvalType::NnueKp => "shogi_nnue_kp",
            EvalType::NnueKa2 => "shogi_nnue_ka2",
            EvalType::NnueHalfkpe9 => "shogi_nnue_halfkpe9",
            EvalType::NnueHalfkpvm => "shogi_nnue_halfkpvm",
            EvalType::SfnnHalfka1hm => "shogi_sfnn_halfka1hm",
            EvalType::SfnnHalfka2hm => "shogi_sfnn_halfka2hm",
            EvalType::SfnnHalfka2 => "shogi_sfnn_halfka2",
            EvalType::SfnnKa2 => "shogi_sfnn_ka2",
        }
    }

    /// Does this internal target have a separate NNUE/SFNN architecture
    /// segment? KPPT-family targets are selected directly as `--arch KPPT`
    /// / `--arch KPP_KKPT`; NNUE / SFNN targets are inferred from a full
    /// YaneuraOu architecture string.
    pub fn uses_arch(self) -> bool {
        match self {
            EvalType::Kppt | EvalType::KppKkpt => false,
            EvalType::NnueHalfkp
            | EvalType::NnueKp
            | EvalType::NnueKa2
            | EvalType::NnueHalfkpe9
            | EvalType::NnueHalfkpvm
            | EvalType::SfnnHalfka1hm
            | EvalType::SfnnHalfka2hm
            | EvalType::SfnnHalfka2
            | EvalType::SfnnKa2 => true,
        }
    }

    /// Does this eval type use LayerStacks? Only the SFNN family
    /// (LayerStacks-based architectures) does; the rest of the NNUE family
    /// is single-stack.
    pub fn uses_layerstack(self) -> bool {
        matches!(self, EvalType::SfnnHalfka1hm | EvalType::SfnnHalfka2hm | EvalType::SfnnHalfka2 | EvalType::SfnnKa2)
    }

    /// Stable internal target name used in output directories, logs, and
    /// resume signatures. This is inferred from `--arch`; it is no longer a
    /// public `--eval-type` CLI value.
    pub fn cli_name(self) -> &'static str {
        match self {
            EvalType::Kppt => "KPPT",
            EvalType::KppKkpt => "KPP_KKPT",
            EvalType::NnueHalfkp => "NNUE_HALFKP",
            EvalType::NnueKp => "NNUE_KP",
            EvalType::NnueKa2 => "NNUE_KA2",
            EvalType::NnueHalfkpe9 => "NNUE_HALFKPE9",
            EvalType::NnueHalfkpvm => "NNUE_HALFKPVM",
            EvalType::SfnnHalfka1hm => "SFNN_HALFKA1HM",
            EvalType::SfnnHalfka2hm => "SFNN_HALFKA2HM",
            EvalType::SfnnHalfka2 => "SFNN_HALFKA2",
            EvalType::SfnnKa2 => "SFNN_KA2",
        }
    }

    /// On-disk KPP layout to write at checkpoint time. KK / KKP / NNUE eval
    /// types don't have a KPP file so this is ignored.
    pub fn kpp_format(self) -> KppFormat {
        match self {
            EvalType::KppKkpt => KppFormat::KppKkpt,
            _ => KppFormat::Kppt,
        }
    }
}

