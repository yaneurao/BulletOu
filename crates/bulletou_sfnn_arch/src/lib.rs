use bulletou_lib::game::inputs::{ShogiHalfKaHm1, ShogiHalfKaHm2, ShogiHalfKaHm2Cyf, ShogiHalfKaHm2CyfOptions, ShogiHalfKa2, ShogiKa2, SparseInputType};
use bulletou_lib::value::nnue_save::NnueFeatureSet;
use bulletou_lib::sfnn2_file::CYF_ARCH;
use bulletou_layerstack::{FullThreatArch, NnueArch, LayerStackMode, parse_sfnn_layerstack_spec};
const OLD_CYF_ARCH: &str = "SFNNV20_HALFKAHM2_CYF_THREATFULL_NEE_EK_1024_16_32_PROGRESS8";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaCppSfnnFeatureKind {
    Halfka1hm,
    Halfka2hm,
    Halfka2hmCyf,
    Halfka2hmCyfMixed,
    CyfVariant(NnueArch),
    CyfFull { symdedup: bool },
    Halfka2,
    Ka2,
}

impl CudaCppSfnnFeatureKind {
    pub fn options(a: NnueArch) -> ShogiHalfKaHm2CyfOptions {
        ShogiHalfKaHm2CyfOptions::new(a.cyf_flags & 1 != 0, a.cyf_flags & 2 != 0, a.cyf_flags & 4 != 0)
    }
    pub fn train_label(self) -> &'static str {
        match self {
            Self::Halfka1hm => "SFNN_HALFKA1HM",
            Self::Halfka2hm => "SFNN_HALFKA2HM",
            Self::Halfka2hmCyf => "SFNN_HALFKA2HM_CYF_FT8",
            Self::Halfka2hmCyfMixed => "SFNN_HALFKA2HM_CYF_MIXED",
            Self::CyfVariant(_) | Self::CyfFull { .. } => "SFNN_HALFKA2HM_CYF",
            Self::Halfka2 => "SFNN_HALFKA2",
            Self::Ka2 => "SFNN_KA2",
        }
    }

    pub fn source_label(self) -> &'static str {
        match self {
            Self::Halfka1hm => "HalfKA_hm1",
            Self::Halfka2hm => "HalfKA_hm2",
            Self::Halfka2hmCyf | Self::Halfka2hmCyfMixed => "HalfKA_hm2 CYF ThreatFull NEE EK",
            Self::CyfVariant(_) | Self::CyfFull { .. } => "HalfKA_hm2 CYF",
            Self::Halfka2 => "HalfKA2",
            Self::Ka2 => "KA2",
        }
    }

    pub fn input_label(self) -> &'static str {
        match self {
            Self::Halfka1hm => "halfkahm1",
            Self::Halfka2hm => "halfkahm2",
            Self::Halfka2hmCyf | Self::Halfka2hmCyfMixed => "halfkahm2_cyf",
            Self::CyfFull { symdedup: true } => "halfkahm2_cyf_threat_symdedup",
            Self::CyfFull { symdedup: false } => "halfkahm2_cyf_threat",
            Self::CyfVariant(a) => match a.cyf_flags {
                0 => "halfkahm2_cyf_base", 1 => "halfkahm2_cyf_threat", 3 => "halfkahm2_cyf_threat_nee",
                4 => "halfkahm2_cyf_ek", 5 => "halfkahm2_cyf_threat_ek", 7 => "halfkahm2_cyf",
                _ => unreachable!("invalid CYF flags"),
            },
            Self::Halfka2 => "halfka2",
            Self::Ka2 => "ka2",
        }
    }

    pub fn feature_set(self) -> NnueFeatureSet {
        match self {
            Self::Halfka1hm => NnueFeatureSet::HalfKaHm1,
            Self::Halfka2hm => NnueFeatureSet::HalfKaHm2,
            Self::Halfka2hmCyf | Self::Halfka2hmCyfMixed | Self::CyfVariant(_) | Self::CyfFull { .. } => NnueFeatureSet::HalfKaHm2,
            Self::Halfka2 => NnueFeatureSet::HalfKa2,
            Self::Ka2 => NnueFeatureSet::Ka2,
        }
    }

    pub fn base_input_size(self) -> usize {
        match self {
            Self::Halfka1hm => ShogiHalfKaHm1.num_inputs(),
            Self::Halfka2hm => ShogiHalfKaHm2.num_inputs(),
            Self::Halfka2hmCyf | Self::Halfka2hmCyfMixed => ShogiHalfKaHm2Cyf.num_inputs(),
            Self::CyfFull { symdedup } => ShogiHalfKaHm2CyfOptions::full_threat(symdedup).input_size(),
            Self::CyfVariant(a) => Self::options(a).input_size(),
            Self::Halfka2 => ShogiHalfKa2.num_inputs(),
            Self::Ka2 => ShogiKa2.num_inputs(),
        }
    }

    pub fn virtual_rows(self) -> usize {
        match self {
            Self::Halfka2 | Self::Halfka2hm | Self::Halfka2hmCyf | Self::Halfka2hmCyfMixed | Self::CyfVariant(_) | Self::CyfFull { .. } => bulletou_lib::game::inputs::PIECE_INPUTS,
            Self::Halfka1hm | Self::Ka2 => 0,
        }
    }

    pub fn training_input_size(self) -> usize {
        self.base_input_size() + self.virtual_rows()
    }


    pub fn max_active(self) -> usize {
        match self {
            Self::Halfka1hm => ShogiHalfKaHm1.max_active(),
            Self::Halfka2hm => ShogiHalfKaHm2.max_active(),
            Self::Halfka2hmCyf | Self::Halfka2hmCyfMixed => ShogiHalfKaHm2Cyf.max_active(),
            Self::CyfFull { symdedup } => ShogiHalfKaHm2CyfOptions::full_threat(symdedup).active_bound(),
            Self::CyfVariant(a) => Self::options(a).active_bound(),
            Self::Halfka2 => ShogiHalfKa2.max_active(),
            Self::Ka2 => ShogiKa2.max_active(),
        }
    }
}


#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReferenceArch {
    CyfFull(FullThreatArch),
    Halfka,
    HalfkaK5,
    HalfkaK5Ft1536,
    HalfkaK5Ft2048,
    HalfkaK5Ft2304,
    HalfkaK8,
    HalfkaK8Ft1536,
    HalfkaK8Ft2048,
    HalfkaK8Ft2304,
    HalfkaK8Hand4,
    Cyf,
    Halfka1536,
    Halfka2048,
    Halfka2304,
    Cyf1536,
    Cyf2048,
    Cyf2304,
    Cyf1536H64K4,
}
impl ReferenceArch {
    pub fn parse(s: &str) -> Result<Self, String> {
        let upper = s.to_ascii_uppercase();
        let canonical = if let Some(suffix) = upper.strip_prefix("SFNN2_") {
            format!("SFNNV20_{suffix}")
        } else { upper };
        if let Some(profile) = FullThreatArch::parse(&canonical) {
            return Ok(Self::CyfFull(profile));
        }
        if canonical == OLD_CYF_ARCH {
            Err(format!("use the explicit CYF_EK spelling: {CYF_ARCH}"))
        } else {
            for arch in [Self::Halfka,Self::HalfkaK5,Self::HalfkaK5Ft1536,Self::HalfkaK5Ft2048,Self::HalfkaK5Ft2304,Self::HalfkaK8,Self::HalfkaK8Ft1536,Self::HalfkaK8Ft2048,Self::HalfkaK8Ft2304,Self::HalfkaK8Hand4,Self::Halfka1536,Self::Halfka2048,Self::Halfka2304,
                Self::Cyf,Self::Cyf1536,Self::Cyf2048,Self::Cyf2304,Self::Cyf1536H64K4] {
                if canonical.eq_ignore_ascii_case(&arch.name()) { return Ok(arch); }
            }
            Err(format!("unsupported SFNNv20 reference arch: {s}"))
        }
    }
    pub fn width(self) -> usize {
        match self { Self::CyfFull(profile) => profile.width, Self::Halfka | Self::HalfkaK5 | Self::HalfkaK8 | Self::HalfkaK8Hand4 | Self::Cyf => 1024, Self::Halfka1536 | Self::HalfkaK5Ft1536 | Self::HalfkaK8Ft1536 | Self::Cyf1536 | Self::Cyf1536H64K4 => 1536,
            Self::Halfka2048 | Self::HalfkaK5Ft2048 | Self::HalfkaK8Ft2048 | Self::Cyf2048 => 2048, Self::Halfka2304 | Self::HalfkaK5Ft2304 | Self::HalfkaK8Ft2304 | Self::Cyf2304 => 2304 }
    }
    pub fn is_k5(self) -> bool { matches!(self, Self::HalfkaK5 | Self::HalfkaK5Ft1536 | Self::HalfkaK5Ft2048 | Self::HalfkaK5Ft2304) }
    pub fn is_k8(self) -> bool { matches!(self, Self::HalfkaK8 | Self::HalfkaK8Ft1536 | Self::HalfkaK8Ft2048 | Self::HalfkaK8Ft2304) }
    pub fn king_stack(self) -> Option<&'static str> {
        match self {
            Self::Cyf1536H64K4 => Some("k4k4"),
            Self::CyfFull(profile) => profile.king,
            _ => None,
        }
    }
    pub fn ek_rows(self) -> usize { if self.is_cyf() && !matches!(self, Self::CyfFull(_)) { 1296 } else { 0 } }
    pub fn is_cyf(self) -> bool { matches!(self, Self::CyfFull(_) | Self::Cyf | Self::Cyf1536 | Self::Cyf2048 | Self::Cyf2304 | Self::Cyf1536H64K4) }
    pub fn h2(self) -> usize { if self.king_stack().is_some() { 64 } else { 32 } }
    pub fn name(self) -> String {
        if let Self::CyfFull(profile) = self { return profile.cli_name().to_ascii_uppercase(); }
        if self.king_stack().is_some() { "SFNNV20_HALFKAHM2_CYF_THREATFULL_NEE_CYF_EK_1536_16_64_K4K4".into() }
        else if self == Self::HalfkaK8Hand4 { "SFNNV20_HALFKAHM2_1024_16_32_K8K8_PROGRESS8_HAND4".into() }
        else if self.is_cyf() { format!("SFNNV20_HALFKAHM2_CYF_THREATFULL_NEE_CYF_EK_{}_16_32_PROGRESS8",self.width()) }
        else { format!("SFNNV20_HALFKAHM2_{}_16_32_{}_PROGRESS8",self.width(),if self.is_k8() { "K8K8" } else if self.is_k5() { "K5K5" } else { "K3K3" }) }
    }
    pub fn feature(self) -> CudaCppSfnnFeatureKind {
        if let Self::CyfFull(profile) = self {
            CudaCppSfnnFeatureKind::CyfFull { symdedup: profile.symdedup }
        } else if self.is_cyf() { CudaCppSfnnFeatureKind::Halfka2hmCyf } else { CudaCppSfnnFeatureKind::Halfka2hm }
    }
    pub fn rows(self) -> usize {
        self.feature().base_input_size()
    }
    pub fn hand_king(self) -> Option<(usize, usize)> {
        let Self::CyfFull(profile) = self else { return None };
        profile.hand?;
        let spec = self.layerstack().ok()?;
        Some((spec.factorizer_king_axis_dim(),spec.factorizer_hand_axis_dim()))
    }
    pub fn pair_axes(self) -> Result<usize, String> {
        if let Some((k,h)) = self.hand_king() {
            return bulletou_cuda_cpp::sfnn2_dense::hand_king_axes(k,h)
                .ok_or_else(|| "invalid SFNNv20 hand and king axes".into());
        }
        bulletou_cuda_cpp::sfnn2_dense::pair_axes(self.stacks()).ok_or_else(|| "invalid SFNNv20 pair axes".into())
    }
    pub fn stacks(self) -> usize {
        self.layerstack().expect("validated SFNNv20 layer stack").num_stacks()
    }
    pub fn layerstack(self) -> Result<LayerStackMode, String> {
        if let Self::CyfFull(FullThreatArch { king: Some(k), hand: Some(h), .. }) = self {
            return parse_sfnn_layerstack_spec(&format!("{h}_{k}"), "SFNNv20");
        }
        parse_sfnn_layerstack_spec(if let Some(king) = self.king_stack() { king } else if self == Self::HalfkaK8Hand4 { "hand4_k8k8_progress8" } else if self.is_cyf() { "progress8" } else if self.is_k8() { "k8k8_progress8" } else if self.is_k5() { "k5k5_progress8" } else { "k3k3_progress8" }, "SFNNv20")
    }
}

