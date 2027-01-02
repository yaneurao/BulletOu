//! Common command-line setting types.
use clap::ValueEnum;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[clap(rename_all = "kebab-case")]
pub enum BackendKind {
    /// Windows-native C++/CUDA trainer.
    CudaCpp,
}

impl BackendKind {
    pub fn cli_name(self) -> &'static str {
        match self {
            BackendKind::CudaCpp => "cuda-cpp",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[clap(rename_all = "kebab-case")]
pub enum SfnnInitBiasMode {
    Zero,
    Random,
}

impl SfnnInitBiasMode {
    pub fn cli_name(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::Random => "random",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValidationPositionCount {
    All,
    Count(usize),
}

impl ValidationPositionCount {
    pub fn limit(self) -> Option<usize> {
        match self {
            Self::All => None,
            Self::Count(n) => Some(n),
        }
    }
}

impl std::str::FromStr for ValidationPositionCount {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if value == "all" {
            return Ok(Self::All);
        }
        value.parse::<usize>().map(Self::Count).map_err(|_| "expected a position count (integer) or 'all'".to_string())
    }
}

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
#[clap(rename_all = "lowercase")]
pub enum TestSampleMode {
    Random,
    Sequential,
}

impl TestSampleMode {
    pub fn cli_name(self) -> &'static str {
        match self {
            TestSampleMode::Random => "random",
            TestSampleMode::Sequential => "sequential",
        }
    }
}

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
#[clap(rename_all = "lowercase")]
pub enum QuantizedRoundMode {
    Floor,
    Nearest,
}

impl QuantizedRoundMode {
    pub fn cli_name(self) -> &'static str {
        match self {
            QuantizedRoundMode::Floor => "floor",
            QuantizedRoundMode::Nearest => "nearest",
        }
    }
}

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
#[clap(rename_all = "kebab_case")]
pub enum QuantizedTestMode {
    CpuExact,
    Gpu,
}

impl QuantizedTestMode {
    pub fn cli_name(self) -> &'static str {
        match self {
            QuantizedTestMode::CpuExact => "cpu-exact",
            QuantizedTestMode::Gpu => "gpu",
        }
    }
}

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
#[clap(rename_all = "lowercase")]
pub enum QuantizedCalibrateObjective {
    Loss,
    Accuracy,
}

impl QuantizedCalibrateObjective {
    pub fn cli_name(self) -> &'static str {
        match self {
            Self::Loss => "loss",
            Self::Accuracy => "accuracy",
        }
    }
}

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
#[clap(rename_all = "lowercase")]
pub enum LrScheduleKind {
    #[value(name = "one-cycle", alias = "one_cycle")]
    OneCycle,
    Wsd,
    Step,
    Geometric,
    Cos,
    Plateau,
}

impl LrScheduleKind {
    pub fn cli_name(self) -> &'static str {
        match self {
            LrScheduleKind::OneCycle => "one-cycle",
            LrScheduleKind::Wsd => "wsd",
            LrScheduleKind::Step => "step",
            LrScheduleKind::Geometric => "geometric",
            LrScheduleKind::Cos => "cos",
            LrScheduleKind::Plateau => "plateau",
        }
    }
}

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
#[clap(rename_all = "lowercase")]
pub enum OptimizerKind {
    Ranger,
    Sgd,
    RAdam,
    AdamW,
    #[value(name = "tatara-sgd")]
    TataraSgd,
}

impl OptimizerKind {
    pub fn cli_name(self) -> &'static str {
        match self {
            OptimizerKind::Ranger => "ranger",
            OptimizerKind::Sgd => "sgd",
            OptimizerKind::RAdam => "radam",
            OptimizerKind::AdamW => "adamw",
            OptimizerKind::TataraSgd => "tatara-sgd",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn command_line_names_and_aliases_are_stable() {
        assert_eq!(<BackendKind as ValueEnum>::from_str("cuda-cpp", false).unwrap(), BackendKind::CudaCpp);
        assert_eq!(<OptimizerKind as ValueEnum>::from_str("radam", false).unwrap(), OptimizerKind::RAdam);
        assert_eq!(<OptimizerKind as ValueEnum>::from_str("tatara-sgd", false).unwrap(), OptimizerKind::TataraSgd);
        assert_eq!(<LrScheduleKind as ValueEnum>::from_str("one-cycle", false).unwrap(), LrScheduleKind::OneCycle);
        assert_eq!(<LrScheduleKind as ValueEnum>::from_str("one_cycle", false).unwrap(), LrScheduleKind::OneCycle);
        assert_eq!(LrScheduleKind::OneCycle.cli_name(), "one-cycle");
        assert_eq!(<QuantizedTestMode as ValueEnum>::from_str("cpu-exact", false).unwrap(), QuantizedTestMode::CpuExact);
        assert_eq!(<TestSampleMode as ValueEnum>::from_str("sequential", false).unwrap(), TestSampleMode::Sequential);
        assert!(<OptimizerKind as ValueEnum>::from_str("not-an-optimizer", false).is_err());
    }

    #[test]
    fn validation_position_count_keeps_all_distinct_from_numbers() {
        assert_eq!(ValidationPositionCount::from_str("all").unwrap().limit(), None);
        assert_eq!(ValidationPositionCount::from_str("0").unwrap().limit(), Some(0));
        assert_eq!(ValidationPositionCount::from_str("123").unwrap().limit(), Some(123));
        assert!(ValidationPositionCount::from_str("-1").is_err());
    }
}
