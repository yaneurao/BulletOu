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

