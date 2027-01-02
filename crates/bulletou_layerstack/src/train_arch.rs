//! Training architecture parsing and canonical names.
use crate::{EvalType, FullThreatArch, NnueArch};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainArch {
    Kppt,
    KppKkpt,
    Nnue(NnueArch),
    Sfnn2(Sfnn2Arch),
}


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sfnn2Arch {
    CyfFull(FullThreatArch),
    Halfkahm2,
    Halfkahm2K5,
    Halfkahm2K5Ft1536,
    Halfkahm2K5Ft2048,
    Halfkahm2K5Ft2304,
    Halfkahm2K8,
    Halfkahm2K8Ft1536,
    Halfkahm2K8Ft2048,
    Halfkahm2K8Ft2304,
    Halfkahm2K8Hand4,
    CyfThreatNeeCyfEk,
    Halfkahm2Ft1536,
    Halfkahm2Ft2048,
    Halfkahm2Ft2304,
    CyfFt1536,
    CyfFt2048,
    CyfFt2304,
    CyfFt1536H64K4,
}

impl Sfnn2Arch {
    pub fn cli_name(self) -> String {
        match self {
            Self::CyfFull(arch) => return arch.cli_name(),
            Self::Halfkahm2 => "SFNNv20_halfkahm2_1024_16_32_k3k3_progress8",
            Self::Halfkahm2K5 => "SFNNv20_halfkahm2_1024_16_32_k5k5_progress8",
            Self::Halfkahm2K5Ft1536 => "SFNNv20_halfkahm2_1536_16_32_k5k5_progress8",
            Self::Halfkahm2K5Ft2048 => "SFNNv20_halfkahm2_2048_16_32_k5k5_progress8",
            Self::Halfkahm2K5Ft2304 => "SFNNv20_halfkahm2_2304_16_32_k5k5_progress8",
            Self::Halfkahm2K8 => "SFNNv20_halfkahm2_1024_16_32_k8k8_progress8",
            Self::Halfkahm2K8Ft1536 => "SFNNv20_halfkahm2_1536_16_32_k8k8_progress8",
            Self::Halfkahm2K8Ft2048 => "SFNNv20_halfkahm2_2048_16_32_k8k8_progress8",
            Self::Halfkahm2K8Ft2304 => "SFNNv20_halfkahm2_2304_16_32_k8k8_progress8",
            Self::Halfkahm2K8Hand4 => "SFNNv20_halfkahm2_1024_16_32_k8k8_progress8_hand4",
            Self::CyfThreatNeeCyfEk => "SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1024_16_32_Progress8",
            Self::Halfkahm2Ft1536 => "SFNNv20_halfkahm2_1536_16_32_k3k3_progress8",
            Self::Halfkahm2Ft2048 => "SFNNv20_halfkahm2_2048_16_32_k3k3_progress8",
            Self::Halfkahm2Ft2304 => "SFNNv20_halfkahm2_2304_16_32_k3k3_progress8",
            Self::CyfFt1536 => "SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1536_16_32_Progress8",
            Self::CyfFt2048 => "SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_2048_16_32_Progress8",
            Self::CyfFt2304 => "SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_2304_16_32_Progress8",
            Self::CyfFt1536H64K4 => "SFNNv20_halfkahm2_CYF_ThreatFull_NEE_CYF_EK_1536_16_64_k4k4",
        }.to_owned()
    }
}

impl TrainArch {
    pub fn eval_type(self) -> EvalType {
        match self {
            Self::Kppt => EvalType::Kppt,
            Self::KppKkpt => EvalType::KppKkpt,
            Self::Nnue(arch) => arch.expected_eval_type(),
            Self::Sfnn2(_) => EvalType::SfnnHalfka2hm,
        }
    }

    pub fn nnue_arch(self) -> Option<NnueArch> {
        match self {
            Self::Kppt | Self::KppKkpt | Self::Sfnn2(_) => None,
            Self::Nnue(arch) => Some(arch),
        }
    }

    pub fn cli_name(self) -> String {
        match self {
            Self::Kppt => "KPPT".to_string(),
            Self::KppKkpt => "KPP_KKPT".to_string(),
            Self::Nnue(arch) => arch.cli_name(),
            Self::Sfnn2(arch) => arch.cli_name(),
        }
    }
}

impl std::fmt::Display for TrainArch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.cli_name())
    }
}

impl std::str::FromStr for TrainArch {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let upper = s.to_ascii_uppercase();
        let canonical = if let Some(suffix) = upper.strip_prefix("SFNN2_") {
            format!("SFNNV20_{suffix}")
        } else { upper };
        if s.eq_ignore_ascii_case("KPPT") {
            return Ok(Self::Kppt);
        }
        if s.eq_ignore_ascii_case("KPP_KKPT") || s.eq_ignore_ascii_case("KPP-KKPT") {
            return Ok(Self::KppKkpt);
        }
        if let Some(profile) = FullThreatArch::parse(&canonical) {
            return Ok(Self::Sfnn2(Sfnn2Arch::CyfFull(profile)));
        }
        for arch in [Sfnn2Arch::Halfkahm2, Sfnn2Arch::Halfkahm2K5, Sfnn2Arch::Halfkahm2K5Ft1536, Sfnn2Arch::Halfkahm2K5Ft2048, Sfnn2Arch::Halfkahm2K5Ft2304, Sfnn2Arch::Halfkahm2K8, Sfnn2Arch::Halfkahm2K8Ft1536, Sfnn2Arch::Halfkahm2K8Ft2048, Sfnn2Arch::Halfkahm2K8Ft2304, Sfnn2Arch::Halfkahm2K8Hand4, Sfnn2Arch::CyfThreatNeeCyfEk, Sfnn2Arch::Halfkahm2Ft1536,
            Sfnn2Arch::Halfkahm2Ft2048, Sfnn2Arch::Halfkahm2Ft2304, Sfnn2Arch::CyfFt1536,
            Sfnn2Arch::CyfFt2048, Sfnn2Arch::CyfFt2304, Sfnn2Arch::CyfFt1536H64K4] {
            if canonical.eq_ignore_ascii_case(&arch.cli_name()) {
                return Ok(Self::Sfnn2(arch));
            }
        }
        if canonical.starts_with("SFNNV20_") {
            return Err(format!("unsupported SFNNv20 training architecture `{s}`; CYF entering-king features use CYF_EK"));
        }
        NnueArch::from_str(s).map(Self::Nnue)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_architectures_parse_and_keep_canonical_names() {
        let modern: TrainArch = "SFNNv20_halfkahm2_1024_16_32_k3k3_progress8".parse().unwrap();
        let legacy_alias: TrainArch = "SFNN2_halfkahm2_1024_16_32_k3k3_progress8".parse().unwrap();
        assert_eq!(modern, legacy_alias);
        assert!(modern.cli_name().starts_with("SFNNv20_"));
        assert_eq!(modern.eval_type(), EvalType::SfnnHalfka2hm);
        assert!(modern.nnue_arch().is_none());
        for name in ["SFNNv20_halfkahm2_ThreatFullSD_1536_16_64_k4k4",
            "SFNNv20_halfkahm2_ThreatFullSD_2304_16_64_k4k4",
            "SFNNv20_halfkahm2_ThreatFullSD_1536_16_64_k29k29_hand4"] {
            let arch: TrainArch = name.parse().unwrap();
            assert!(matches!(arch, TrainArch::Sfnn2(_)), "{name}");
            assert!(arch.cli_name().eq_ignore_ascii_case(name), "{}", arch.cli_name());
        }
        assert!(matches!("SFNN_halfka2_1024_7_64_k3k3".parse::<TrainArch>().unwrap(), TrainArch::Nnue(_)));
        assert!(matches!("KPPT".parse::<TrainArch>().unwrap(), TrainArch::Kppt));
        assert!("SFNNv20_halfkahm2_1024_15_64_progress8".parse::<TrainArch>().is_err());
    }
}
