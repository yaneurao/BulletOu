//! Deterministic Stockfish-style initialization for the SFNN2 reference model.
//! The distribution and bucket sharing follow nnue-pytorch; the RNG stream differs.

#[derive(Debug)]
pub struct InitialModel {
    /// FT weight/bias, bucket L1 weight/bias, L2 weight/bias, output weight/bias,
    /// followed by optional shared L1 weight/bias.
    pub groups: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, Copy)]
pub struct Shape {
    pub physical_rows: usize,
    pub virtual_rows: usize,
    pub width: usize,
    pub stacks: usize,
    pub shared_l1: bool,
}

struct Random(u64);
impl Random {
    fn uniform(&mut self, limit: f32) -> f32 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        let unit = (z >> 40) as f32 / 16_777_216.0;
        (2.0 * unit - 1.0) * limit
    }
    fn vec(&mut self, n: usize, limit: f32) -> Vec<f32> {
        (0..n).map(|_| self.uniform(limit)).collect()
    }
}

impl InitialModel {
    /// Stockfish-style initial values in the experimental compact Threat layout.
    /// Shared FT and L1 factorizer rows start at zero, as in the full-width path.
    pub fn new_with_partial_threat(shape: Shape, layout: crate::sfnn2_threat::PackedLayout,
        seed: u64) -> Result<Self, &'static str> {
        Self::new_with_partial_threat_h2(shape, layout, seed, 32)
    }

    pub fn new_with_partial_threat_h2(shape: Shape, layout: crate::sfnn2_threat::PackedLayout,
        seed: u64, h2: usize) -> Result<Self, &'static str> {
        if !matches!(h2, 32 | 64) { return Err("invalid SFNNv20 L2 width"); }
        if layout != crate::sfnn2_threat::PackedLayout::new(layout.width, layout.threat_width,
            layout.piece_rows, layout.ek_rows, layout.shared_piece_rows, layout.threat_factorizer)? {
            return Err("invalid partial Threat initialization layout");
        }
        let physical_rows = layout.piece_rows.checked_add(crate::sfnn2_threat::THREAT_ROWS)
            .and_then(|n| n.checked_add(layout.ek_rows)).ok_or("invalid partial Threat initialization shape")?;
        if shape.physical_rows != physical_rows || shape.virtual_rows != layout.shared_piece_rows ||
            shape.width != layout.width || shape.physical_rows > 1_000_000 ||
            shape.virtual_rows > 1_000_000 - shape.physical_rows ||
            shape.stacks == 0 || shape.stacks > 4096 || shape.width > 4096 {
            return Err("invalid partial Threat initialization shape");
        }
        let mut rng = Random(seed);
        let mut ft = Vec::with_capacity(layout.elements);
        for (rows, width) in [(layout.piece_rows, layout.width),
            (crate::sfnn2_threat::THREAT_ROWS, layout.threat_width), (layout.ek_rows, layout.width)] {
            if rows == 0 { continue; }
            let limit = 1.0 / (rows as f32).sqrt();
            ft.extend((0..rows * width).map(|_| rng.uniform(limit)));
        }
        ft.resize(layout.elements, 0.0);
        let ft_bias = rng.vec(shape.width, 1.0 / (physical_rows as f32).sqrt());
        let l1_limit = 1.0 / (shape.width as f32).sqrt();
        let l2_limit = 1.0 / 32.0_f32.sqrt();
        let output_width = 32 + 2*h2;
        let out_limit = 1.0 / (output_width as f32).sqrt();
        let l1 = rng.vec(16 * shape.width, l1_limit).repeat(shape.stacks);
        let b1 = rng.vec(16, l1_limit).repeat(shape.stacks);
        let l2 = rng.vec(32 * h2, l2_limit).repeat(shape.stacks);
        let b2 = rng.vec(h2, l2_limit).repeat(shape.stacks);
        let output = rng.vec(output_width, out_limit).repeat(shape.stacks);
        let mut groups = vec![ft, ft_bias, l1, b1, l2, b2, output, vec![0.0; shape.stacks]];
        if shape.shared_l1 {
            groups.push(vec![0.0; 16 * shape.width]);
            groups.push(vec![0.0; 16]);
        }
        Ok(Self { groups })
    }

    pub fn new(shape: Shape, seed: u64) -> Result<Self, &'static str> {
        if shape.physical_rows == 0
            || shape.physical_rows > 1_000_000
            || shape.virtual_rows > 1_000_000 - shape.physical_rows
            || shape.width == 0
            || shape.width > 4096
            || shape.width % 2 != 0
            || shape.stacks == 0
            || shape.stacks > 4096
        {
            return Err("invalid SFNNv20 initialization shape");
        }
        let mut rng = Random(seed);
        let ft_limit = 1.0 / (shape.physical_rows as f32).sqrt();
        let mut ft = if shape.physical_rows == 291_321 {
            // HalfKA_hm2, CYF ThreatFull, and CYF_EK are separate feature blocks.
            let mut values = Vec::with_capacity((shape.physical_rows + shape.virtual_rows) * shape.width);
            for rows in [73_305usize, 216_720, 1_296] {
                let limit = 1.0 / (rows as f32).sqrt();
                values.extend((0..rows * shape.width).map(|_| rng.uniform(limit)));
            }
            values
        } else {
            rng.vec(shape.physical_rows * shape.width, ft_limit)
        };
        ft.resize((shape.physical_rows + shape.virtual_rows) * shape.width, 0.0);
        let ft_bias = rng.vec(shape.width, ft_limit);
        let l1_limit = 1.0 / (shape.width as f32).sqrt();
        let l2_limit = 1.0 / 32.0_f32.sqrt();
        let out_limit = 1.0 / 96.0_f32.sqrt();
        let l1 = rng.vec(16 * shape.width, l1_limit).repeat(shape.stacks);
        let b1 = rng.vec(16, l1_limit).repeat(shape.stacks);
        let l2 = rng.vec(32 * 32, l2_limit).repeat(shape.stacks);
        let b2 = rng.vec(32, l2_limit).repeat(shape.stacks);
        let output = rng.vec(96, out_limit).repeat(shape.stacks);
        let mut groups = vec![ft, ft_bias, l1, b1, l2, b2, output, vec![0.0; shape.stacks]];
        if shape.shared_l1 {
            groups.push(vec![0.0; 16 * shape.width]);
            groups.push(vec![0.0; 16]);
        }
        Ok(Self { groups })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn partial_threat_initialization_uses_compact_blocks_and_zero_shared_rows() {
        use crate::sfnn2_threat::{PackedLayout, THREAT_ROWS};
        let layout = PackedLayout::new(4, 2, 10, 2, 3, true).unwrap();
        let shape = Shape { physical_rows: 10 + THREAT_ROWS + 2, virtual_rows: 3,
            width: 4, stacks: 2, shared_l1: true };
        let model = InitialModel::new_with_partial_threat(shape, layout, 17).unwrap();
        assert_eq!(model.groups[0].len(), layout.elements);
        assert!(model.groups[0][layout.shared_piece_offset..].iter().all(|&v| v == 0.0));
        for (start, end, rows) in [(0, layout.threat_offset, layout.piece_rows),
            (layout.threat_offset, layout.ek_offset, THREAT_ROWS),
            (layout.ek_offset, layout.shared_piece_offset, layout.ek_rows)] {
            let limit = 1.0 / (rows as f32).sqrt();
            assert!(model.groups[0][start..end].iter().all(|v| v.abs() <= limit));
            assert!(model.groups[0][start..end].iter().any(|&v| v != 0.0));
        }
        assert_eq!(&model.groups[2][..64], &model.groups[2][64..]);
        assert_eq!(model.groups, InitialModel::new_with_partial_threat(shape, layout, 17).unwrap().groups);
        let model64 = InitialModel::new_with_partial_threat_h2(shape, layout, 17, 64).unwrap();
        assert_eq!((model64.groups[4].len(), model64.groups[5].len(), model64.groups[6].len()), (2*32*64, 2*64, 2*160));
        assert_eq!(&model64.groups[4][..2048], &model64.groups[4][2048..]);
        assert!(model64.groups[6].iter().all(|v| v.abs() <= 1.0/160.0_f32.sqrt()));
        let mut bad = layout; bad.elements -= 1;
        assert!(InitialModel::new_with_partial_threat(shape, bad, 17).is_err());
        assert!(InitialModel::new_with_partial_threat(Shape { width: 8, ..shape }, layout, 17).is_err());
    }
    #[test]
    fn initial_distributions_follow_stockfish_uniform_fan_in() {
        let shape = Shape { physical_rows: 4096, virtual_rows: 16, width: 128, stacks: 2, shared_l1: true };
        let model = InitialModel::new(shape, 314159).unwrap();
        // nn.Linear's default uniform distribution has variance bound^2/3.
        for (values, bound) in [
            (&model.groups[0][..shape.physical_rows * shape.width], 1.0 / (shape.physical_rows as f32).sqrt()),
            (&model.groups[2][..16 * shape.width], 1.0 / (shape.width as f32).sqrt()),
            (&model.groups[4][..32 * 32], 1.0 / 32.0_f32.sqrt()),
        ] {
            let mean = values.iter().map(|&v| v as f64).sum::<f64>() / values.len() as f64;
            let variance = values.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / values.len() as f64;
            assert!(values.iter().all(|v| v.abs() <= bound));
            assert!((variance / ((bound as f64).powi(2) / 3.0) - 1.0).abs() < 0.12);
        }
        assert!(model.groups[0][shape.physical_rows * shape.width..].iter().all(|&v| v == 0.0));
        assert!(model.groups[8].iter().chain(&model.groups[9]).all(|&v| v == 0.0));
    }
    #[test]
    fn initialized_units_vary_but_buckets_and_shared_parameters_match() {
        let shape = Shape { physical_rows: 5, virtual_rows: 2, width: 4, stacks: 3, shared_l1: true };
        let a = InitialModel::new(shape, 42).unwrap();
        let b = InitialModel::new(shape, 42).unwrap();
        assert_eq!(a.groups, b.groups);
        assert_ne!(a.groups, InitialModel::new(shape, 43).unwrap().groups);
        assert!(a.groups[0][20..].iter().all(|&v| v == 0.0));
        assert!(a.groups[8].iter().chain(&a.groups[9]).all(|&v| v == 0.0));
        assert!(a.groups[7].iter().all(|&v| v == 0.0));
        for (i, n) in [(2, 64), (3, 16), (4, 1024), (5, 32), (6, 96)] {
            assert_eq!(&a.groups[i][..n], &a.groups[i][n..2 * n]);
            assert_ne!(a.groups[i][0], a.groups[i][1]);
        }
        assert!(InitialModel::new(Shape { width: 3, ..shape }, 1).is_err());
    }
    #[test]
    fn cyf_feature_blocks_do_not_all_round_to_zero() {
        let model = InitialModel::new(
            Shape { physical_rows: 291_321, virtual_rows: 1629, width: 2, stacks: 1, shared_l1: true },
            1,
        )
        .unwrap();
        let ft = &model.groups[0];
        for (start, end) in [(0, 73_305), (73_305, 290_025), (290_025, 291_321)] {
            let block = &ft[start * 2..end * 2];
            assert!(block.iter().any(|x| (x * 256.0).round_ties_even() != 0.0), "block {start}..{end}");
        }
        assert!(ft[291_321 * 2..].iter().all(|&x| x == 0.0));
    }
}
