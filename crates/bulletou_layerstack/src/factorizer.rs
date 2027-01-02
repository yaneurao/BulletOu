//! LayerStack factorizer selection and coefficient parsing.
use crate::LayerStackMode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SfnnFactorizerSpec {
    pub shared: bool,
    pub king_axis: bool,
    pub hand_axis: bool,
    pub progress_axis: bool,
    pub king_hand_pair: bool,
    pub king_progress_pair: bool,
    pub hand_progress_pair: bool,
    pub explicit_king_axis: bool,
    pub explicit_hand_axis: bool,
    pub explicit_progress_axis: bool,
    pub explicit_king_hand_pair: bool,
    pub explicit_king_progress_pair: bool,
    pub explicit_hand_progress_pair: bool,
}

impl SfnnFactorizerSpec {
    pub const NONE: Self = Self {
        shared: false,
        king_axis: false,
        hand_axis: false,
        progress_axis: false,
        king_hand_pair: false,
        king_progress_pair: false,
        hand_progress_pair: false,
        explicit_king_axis: false,
        explicit_hand_axis: false,
        explicit_progress_axis: false,
        explicit_king_hand_pair: false,
        explicit_king_progress_pair: false,
        explicit_hand_progress_pair: false,
    };
    pub const SHARED: Self = Self { shared: true, ..Self::NONE };
    pub const AXIS: Self = Self { shared: true, king_axis: true, hand_axis: true, progress_axis: true, ..Self::NONE };
    pub const PAIR: Self = Self {
        shared: true,
        king_axis: true,
        hand_axis: true,
        progress_axis: true,
        king_hand_pair: true,
        king_progress_pair: true,
        hand_progress_pair: true,
        ..Self::NONE
    };

    pub fn normalize(mut self) -> Self {
        if self.king_axis
            || self.hand_axis
            || self.progress_axis
            || self.king_hand_pair
            || self.king_progress_pair
            || self.hand_progress_pair
        {
            self.shared = true;
        }
        self
    }

    pub fn effective_for_layerstack(mut self, layerstack: LayerStackMode) -> Self {
        if self.king_axis && !self.explicit_king_axis && layerstack.factorizer_king_axis_dim() == 0 {
            self.king_axis = false;
        }
        if self.hand_axis && !self.explicit_hand_axis && layerstack.factorizer_hand_axis_dim() == 0 {
            self.hand_axis = false;
        }
        if self.progress_axis && !self.explicit_progress_axis && layerstack.progress_bucket_count() <= 1 {
            self.progress_axis = false;
        }
        let has_king = layerstack.factorizer_king_axis_dim() != 0;
        let has_hand = layerstack.factorizer_hand_axis_dim() != 0;
        let has_progress = layerstack.progress_bucket_count() > 1;
        if self.king_hand_pair && !self.explicit_king_hand_pair && !(has_king && has_hand) {
            self.king_hand_pair = false;
        }
        if self.king_progress_pair && !self.explicit_king_progress_pair && !(has_king && has_progress) {
            self.king_progress_pair = false;
        }
        if self.hand_progress_pair && !self.explicit_hand_progress_pair && !(has_hand && has_progress) {
            self.hand_progress_pair = false;
        }
        self.normalize()
    }

    pub fn config_string(self) -> String {
        format!(
            "shared={},king_axis={},hand_axis={},progress_axis={},king_hand_pair={},king_progress_pair={},hand_progress_pair={}",
            u8::from(self.shared),
            u8::from(self.king_axis),
            u8::from(self.hand_axis),
            u8::from(self.progress_axis),
            u8::from(self.king_hand_pair),
            u8::from(self.king_progress_pair),
            u8::from(self.hand_progress_pair)
        )
    }

    pub fn any_pair(self) -> bool {
        self.king_hand_pair || self.king_progress_pair || self.hand_progress_pair
    }

    pub fn any_axis(self) -> bool {
        self.king_axis || self.hand_axis || self.progress_axis || self.any_pair()
    }

    pub fn any(self) -> bool {
        self.shared || self.any_axis()
    }

    pub fn label(self) -> String {
        if !self.shared && !self.king_axis && !self.hand_axis && !self.any_pair() {
            return "none".to_string();
        }
        let mut parts = Vec::new();
        if self.shared {
            parts.push("shared");
        }
        if self.king_axis {
            parts.push("king-axis");
        }
        if self.hand_axis {
            parts.push("hand-axis");
        }
        if self.progress_axis {
            parts.push("progress-axis");
        }
        if self.king_hand_pair {
            parts.push("king-hand");
        }
        if self.king_progress_pair {
            parts.push("king-progress");
        }
        if self.hand_progress_pair {
            parts.push("hand-progress");
        }
        parts.join("+")
    }
}

impl std::str::FromStr for SfnnFactorizerSpec {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let raw = raw.trim();
        if raw.is_empty() {
            return Err("empty SFNN factorizer spec".to_string());
        }
        match raw.to_ascii_lowercase().as_str() {
            "none" | "off" | "false" | "0" => return Ok(Self::NONE),
            "shared" | "on" | "true" | "1" => return Ok(Self::SHARED),
            "axis" | "axes" => return Ok(Self::AXIS),
            "pair" | "pairs" => return Ok(Self::PAIR),
            _ => {}
        }

        let mut spec = Self::NONE;
        for token in raw.split(',') {
            let token = token.trim().to_ascii_lowercase();
            if token.is_empty() {
                return Err(format!("invalid SFNN factorizer spec `{raw}`: empty comma-separated token"));
            }
            match token.as_str() {
                "shared" => {
                    spec.shared = true;
                }
                "axis" | "axes" => {
                    spec.shared = true;
                    spec.king_axis = true;
                    spec.hand_axis = true;
                    spec.progress_axis = true;
                }
                "pair" | "pairs" => {
                    spec.shared = true;
                    spec.king_axis = true;
                    spec.hand_axis = true;
                    spec.progress_axis = true;
                    spec.king_hand_pair = true;
                    spec.king_progress_pair = true;
                    spec.hand_progress_pair = true;
                }
                "king-hand" | "hand-king" | "king_hand" | "hand_king" | "kh" | "hk" => {
                    spec.shared = true;
                    spec.king_hand_pair = true;
                    spec.explicit_king_hand_pair = true;
                }
                "king-progress" | "progress-king" | "king_progress" | "progress_king" | "kp" | "pk" => {
                    spec.shared = true;
                    spec.king_progress_pair = true;
                    spec.explicit_king_progress_pair = true;
                }
                "hand-progress" | "progress-hand" | "hand_progress" | "progress_hand" | "hp" | "ph" => {
                    spec.shared = true;
                    spec.hand_progress_pair = true;
                    spec.explicit_hand_progress_pair = true;
                }
                "none" | "off" => {
                    spec = Self::NONE;
                }
                _ => {
                    let (key, value) = token.split_once('=').ok_or_else(|| {
                        format!(
                            "invalid SFNN factorizer token `{token}`: expected shared, axis, pair, king-hand, king-progress, hand-progress, none, king=axis/shared/none, hand=axis/shared/none, or progress=axis/shared/none"
                        )
                    })?;
                    let axis_value = match value {
                        "axis" | "axes" => Some(true),
                        "shared" | "none" | "off" => Some(false),
                        _ => None,
                    }
                    .ok_or_else(|| {
                        format!("invalid SFNN factorizer token `{token}`: value must be axis, shared, or none")
                    })?;
                    match key {
                        "king" | "k" => {
                            spec.king_axis = axis_value;
                            spec.explicit_king_axis = axis_value;
                            if value == "shared" {
                                spec.shared = true;
                            }
                        }
                        "hand" | "h" => {
                            spec.hand_axis = axis_value;
                            spec.explicit_hand_axis = axis_value;
                            if value == "shared" {
                                spec.shared = true;
                            }
                        }
                        "progress" | "prog" | "p" => {
                            spec.progress_axis = axis_value;
                            spec.explicit_progress_axis = axis_value;
                            if value == "shared" {
                                spec.shared = true;
                            }
                        }
                        _ => {
                            return Err(format!(
                                "invalid SFNN factorizer token `{token}`: key must be king, hand, or progress"
                            ));
                        }
                    }
                    if axis_value {
                        spec.shared = true;
                    }
                }
            }
        }
        Ok(spec.normalize())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SfnnFactorizerAlphaSpec {
    // Supplied only by --ft-factorizer-alpha, not by the L1 alpha parser.
    pub ft: f32,
    pub shared: f32,
    pub king_axis: f32,
    pub hand_axis: f32,
    pub progress_axis: f32,
    pub king_hand_pair: f32,
    pub king_progress_pair: f32,
    pub hand_progress_pair: f32,
}

impl SfnnFactorizerAlphaSpec {
    pub const MAX: f32 = 100.0;
    pub const ONE: Self = Self {
        ft: 1.0,
        shared: 1.0,
        king_axis: 1.0,
        hand_axis: 1.0,
        progress_axis: 1.0,
        king_hand_pair: 1.0,
        king_progress_pair: 1.0,
        hand_progress_pair: 1.0,
    };

    pub fn is_default(self) -> bool {
        self.shared == 1.0
            && self.king_axis == 1.0
            && self.hand_axis == 1.0
            && self.progress_axis == 1.0
            && self.king_hand_pair == 1.0
            && self.king_progress_pair == 1.0
            && self.hand_progress_pair == 1.0
    }

    pub fn pair_axis_multipliers_are_default(self) -> bool {
        self.king_hand_pair == 1.0 && self.king_progress_pair == 1.0 && self.hand_progress_pair == 1.0
    }

    pub fn config_string(self) -> String {
        format!(
            "shared={:.9},king_axis={:.9},hand_axis={:.9},progress_axis={:.9},king_hand_pair={:.9},king_progress_pair={:.9},hand_progress_pair={:.9}",
            self.shared,
            self.king_axis,
            self.hand_axis,
            self.progress_axis,
            self.king_hand_pair,
            self.king_progress_pair,
            self.hand_progress_pair
        )
    }

    pub fn label(self) -> String {
        format!(
            "shared={:.3}, king={:.3}, hand={:.3}, progress={:.3}, kh_pair={:.3}, kp_pair={:.3}, hp_pair={:.3}",
            self.shared,
            self.king_axis,
            self.hand_axis,
            self.progress_axis,
            self.king_hand_pair,
            self.king_progress_pair,
            self.hand_progress_pair
        )
    }

    pub fn parse_value(token: &str, raw: &str) -> Result<f32, String> {
        let value: f32 = token
            .trim()
            .parse()
            .map_err(|_| format!("invalid SFNN factorizer alpha `{raw}`: `{token}` is not a number"))?;
        if !(value.is_finite() && (0.0..=Self::MAX).contains(&value)) {
            return Err(format!(
                "invalid SFNN factorizer alpha `{raw}`: value must be finite and in [0, {}] (got {value})",
                Self::MAX
            ));
        }
        Ok(value)
    }
}

impl std::str::FromStr for SfnnFactorizerAlphaSpec {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let raw = raw.trim();
        if raw.is_empty() {
            return Err("empty SFNN factorizer alpha spec".to_string());
        }

        if !raw.contains('=') && !raw.contains(',') {
            let value = Self::parse_value(raw, raw)?;
            return Ok(Self {
                ft: 1.0,
                shared: value,
                king_axis: value,
                hand_axis: value,
                progress_axis: value,
                king_hand_pair: value,
                king_progress_pair: value,
                hand_progress_pair: value,
            });
        }

        let mut spec = Self::ONE;
        for token in raw.split(',') {
            let token = token.trim();
            if token.is_empty() {
                return Err(format!("invalid SFNN factorizer alpha `{raw}`: empty comma-separated token"));
            }
            let (key, value) = token.split_once('=').ok_or_else(|| {
                format!(
                    "invalid SFNN factorizer alpha token `{token}`: expected 0.95, all=0.95, axis=0.95, shared=0.95, king=0.95, hand=0.95, progress=0.95, pair=0.95, king_hand_pair=0.95, king_progress_pair=0.95, or hand_progress_pair=0.95"
                )
            })?;
            let value = Self::parse_value(value, raw)?;
            match key.trim().to_ascii_lowercase().as_str() {
                "all" | "*" => {
                    spec.shared = value;
                    spec.king_axis = value;
                    spec.hand_axis = value;
                    spec.progress_axis = value;
                    spec.king_hand_pair = value;
                    spec.king_progress_pair = value;
                    spec.hand_progress_pair = value;
                }
                "axis" | "axes" => {
                    spec.king_axis = value;
                    spec.hand_axis = value;
                    spec.progress_axis = value;
                }
                "pair" | "pairs" | "p" => {
                    spec.king_hand_pair = value;
                    spec.king_progress_pair = value;
                    spec.hand_progress_pair = value;
                }
                "shared" | "common" => spec.shared = value,
                "king" | "king_axis" | "k" => spec.king_axis = value,
                "hand" | "hand_axis" | "h" => spec.hand_axis = value,
                "progress" | "progress_axis" | "prog" => spec.progress_axis = value,
                "king_hand_pair" | "king-hand-pair" | "king_hand" | "king-hand" | "hand_king" | "hand-king" | "kh"
                | "hk" => {
                    spec.king_hand_pair = value;
                }
                "king_progress_pair" | "king-progress-pair" | "king_progress" | "king-progress" | "progress_king"
                | "progress-king" | "kp" | "pk" => {
                    spec.king_progress_pair = value;
                }
                "hand_progress_pair" | "hand-progress-pair" | "hand_progress" | "hand-progress" | "progress_hand"
                | "progress-hand" | "hp" | "ph" => {
                    spec.hand_progress_pair = value;
                }
                _ => {
                    return Err(format!(
                        "invalid SFNN factorizer alpha token `{token}`: key must be all, axis, shared, king, hand, progress, pair, king_hand_pair, king_progress_pair, or hand_progress_pair"
                    ));
                }
            }
        }
        Ok(spec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shorthand_retains_only_available_axes() {
        let spec: SfnnFactorizerSpec = "pair".parse().unwrap();
        let spec = spec.effective_for_layerstack(LayerStackMode::Kingrank3by3);
        assert!(spec.shared && spec.king_axis);
        assert!(!spec.hand_axis && !spec.progress_axis && !spec.any_pair());
        assert_eq!(spec.label(), "shared+king-axis");
        let explicit: SfnnFactorizerSpec = "king=axis,hand=axis".parse().unwrap();
        let explicit = explicit.effective_for_layerstack(LayerStackMode::Kingrank3by3);
        assert!(explicit.hand_axis && explicit.explicit_hand_axis);
        assert!("unknown".parse::<SfnnFactorizerSpec>().is_err());
    }

    #[test]
    fn factorizer_alpha_parses_and_rejects_invalid_values() {
        let alpha: SfnnFactorizerAlphaSpec = "all=0.8,king=0.5,pair=0.25".parse().unwrap();
        assert_eq!((alpha.ft, alpha.shared, alpha.king_axis, alpha.hand_axis), (1.0, 0.8, 0.5, 0.8));
        assert_eq!((alpha.king_hand_pair, alpha.king_progress_pair, alpha.hand_progress_pair), (0.25, 0.25, 0.25));
        assert!("nan".parse::<SfnnFactorizerAlphaSpec>().is_err());
        assert!("101".parse::<SfnnFactorizerAlphaSpec>().is_err());
        assert!("shared=-1".parse::<SfnnFactorizerAlphaSpec>().is_err());
        assert!(SfnnFactorizerAlphaSpec::ONE.is_default());
    }
}
