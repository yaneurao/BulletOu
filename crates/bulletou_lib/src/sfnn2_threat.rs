//! SFNNv20 full-Threat pair and partial-width layouts.

/// Empty-board attack counts per attacker class, in ThreatFull order.
pub const ATTACK_COUNTS: [usize; 9] = [72, 324, 112, 328, 416, 816, 1296, 1104, 1552];
pub const THREAT_ROWS: usize = 216_720;
pub const THREAT_PAIRS: usize = 2 * 9 * 2 * 9;

/// Packed FT optimizer groups. Only real piece/Threat rows receive the
/// corresponding physical learning-rate multiplier; shared rows use base LR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizerGroup { Piece, Threat, Ek, SharedPiece, SharedThreat }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptimizerRange { pub group: OptimizerGroup, pub start: usize, pub end: usize }

/// Offsets in the packed FT weight and optimizer arrays, measured in f32s.
/// The order is physical piece, physical Threat, physical EK, shared piece,
/// shared Threat. Threat and shared Threat use the compact column width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedLayout {
    pub width: usize,
    pub threat_width: usize,
    pub piece_rows: usize,
    pub ek_rows: usize,
    pub shared_piece_rows: usize,
    pub threat_factorizer: bool,
    pub threat_offset: usize,
    pub ek_offset: usize,
    pub shared_piece_offset: usize,
    pub shared_threat_offset: usize,
    pub elements: usize,
}

impl PackedLayout {
    pub fn new(width: usize, threat_width: usize, piece_rows: usize, ek_rows: usize,
        shared_piece_rows: usize, threat_factorizer: bool) -> Result<Self, &'static str> {
        if full_column(width, threat_width, 0).is_none() || piece_rows == 0 {
            return Err("invalid partial Threat layout dimensions");
        }
        let mul = |a: usize, b: usize| a.checked_mul(b).ok_or("partial Threat layout overflow");
        let add = |a: usize, b: usize| a.checked_add(b).ok_or("partial Threat layout overflow");
        let threat_offset = mul(piece_rows, width)?;
        let ek_offset = add(threat_offset, mul(THREAT_ROWS, threat_width)?)?;
        let shared_piece_offset = add(ek_offset, mul(ek_rows, width)?)?;
        let shared_threat_offset = add(shared_piece_offset, mul(shared_piece_rows, width)?)?;
        let elements = add(shared_threat_offset, if threat_factorizer { mul(THREAT_PAIRS, threat_width)? } else { 0 })?;
        Ok(Self { width, threat_width, piece_rows, ek_rows, shared_piece_rows, threat_factorizer,
            threat_offset, ek_offset, shared_piece_offset, shared_threat_offset, elements })
    }

    /// Return the physical and, when enabled, shared weight offsets for a row.
    pub fn threat_weight_offsets(&self, row: usize, column: usize) -> Option<(usize, Option<usize>)> {
        if column >= self.threat_width { return None; }
        let pair = threat_pair(row)?;
        let physical = self.threat_offset + row * self.threat_width + column;
        let shared = self.threat_factorizer.then(|| self.shared_threat_offset + pair * self.threat_width + column);
        Some((physical, shared))
    }

    /// Nonempty contiguous groups covering the packed weight/state arrays.
    pub fn optimizer_ranges(&self) -> Vec<OptimizerRange> {
        let intervals = [
            (OptimizerGroup::Piece, 0, self.threat_offset),
            (OptimizerGroup::Threat, self.threat_offset, self.ek_offset),
            (OptimizerGroup::Ek, self.ek_offset, self.shared_piece_offset),
            (OptimizerGroup::SharedPiece, self.shared_piece_offset, self.shared_threat_offset),
            (OptimizerGroup::SharedThreat, self.shared_threat_offset, self.elements),
        ];
        intervals.into_iter().filter_map(|(group, start, end)|
            (start != end).then_some(OptimizerRange { group, start, end })).collect()
    }

    /// Expand a folded compact Threat row to the full FT width.
    pub fn expand_threat_row(&self, weights: &[f32], row: usize, output: &mut [f32]) -> Result<(), &'static str> {
        if weights.len() != self.elements || output.len() != self.width || row >= THREAT_ROWS {
            return Err("invalid partial Threat row buffers");
        }
        output.fill(0.0);
        for column in 0..self.threat_width {
            let (physical, shared) = self.threat_weight_offsets(row, column).unwrap();
            let factor = shared.map_or(0.0, |i| weights[i]);
            output[full_column(self.width, self.threat_width, column).unwrap()] = weights[physical] + factor;
        }
        Ok(())
    }

    /// Expand one physical FT row after folding its factorizer. This permits
    /// streaming export into an existing full-width engine format without
    /// allocating a full expanded weight matrix.
    pub fn folded_physical_row(&self, weights: &[f32], row: usize, output: &mut [f32]) -> Result<(), &'static str> {
        let rows = self.piece_rows.checked_add(THREAT_ROWS).and_then(|n| n.checked_add(self.ek_rows))
            .ok_or("partial Threat feature count overflow")?;
        if weights.len() != self.elements || output.len() != self.width || row >= rows {
            return Err("invalid packed FT export buffers");
        }
        if row < self.piece_rows {
            let physical = row * self.width;
            let shared = (self.shared_piece_rows > 0).then(|| self.shared_piece_offset + (row % self.shared_piece_rows) * self.width);
            for col in 0..self.width {
                output[col] = weights[physical + col] + shared.map_or(0.0, |start| weights[start + col]);
            }
        } else if row < self.piece_rows + THREAT_ROWS {
            self.expand_threat_row(weights, row - self.piece_rows, output)?;
        } else {
            let offset = self.ek_offset + (row - self.piece_rows - THREAT_ROWS) * self.width;
            output.copy_from_slice(&weights[offset..offset+self.width]);
        }
        Ok(())
    }

    /// Accumulate a full-width row gradient into packed physical and shared rows.
    pub fn accumulate_threat_gradient(&self, gradients: &mut [f32], row: usize, upstream: &[f32]) -> Result<(), &'static str> {
        if gradients.len() != self.elements || upstream.len() != self.width || row >= THREAT_ROWS {
            return Err("invalid partial Threat gradient buffers");
        }
        for column in 0..self.threat_width {
            let (physical, shared) = self.threat_weight_offsets(row, column).unwrap();
            let gradient = upstream[full_column(self.width, self.threat_width, column).unwrap()];
            gradients[physical] += gradient;
            if let Some(shared) = shared { gradients[shared] += gradient; }
        }
        Ok(())
    }

    /// Unquantized FT preactivation for one perspective. Input row indices use
    /// piece, Threat, EK order; negative indices are padding. This scalar oracle
    /// includes both piece and Threat factorizer contributions.
    pub fn accumulate_features(&self, weights: &[f32], bias: &[f32], indices: &[i32], output: &mut [f32]) -> Result<(), &'static str> {
        self.accumulate_features_mode(weights, bias, indices, output, false)
    }

    /// SFNNv20 fake-quantization rounds each folded row and bias to 1/256,
    /// without clipping out-of-range weights. Backward uses the identity STE.
    pub fn accumulate_features_mode(&self, weights: &[f32], bias: &[f32], indices: &[i32], output: &mut [f32], fake_quant: bool) -> Result<(), &'static str> {
        let rows = self.piece_rows.checked_add(THREAT_ROWS).and_then(|n| n.checked_add(self.ek_rows))
            .ok_or("partial Threat feature count overflow")?;
        if weights.len() != self.elements || bias.len() != self.width || output.len() != self.width
            || indices.iter().any(|&i| i >= 0 && i as usize >= rows) {
            return Err("invalid partial Threat feature buffers");
        }
        let round = |v: f32| if fake_quant { (v * 256.0).round_ties_even() / 256.0 } else { v };
        for col in 0..self.width { output[col] = round(bias[col]); }
        for &index in indices {
            if index < 0 { continue; }
            let row = index as usize;
            if row < self.piece_rows {
                let physical = row * self.width;
                let shared = (self.shared_piece_rows > 0).then(|| self.shared_piece_offset + (row % self.shared_piece_rows) * self.width);
                for col in 0..self.width {
                    output[col] += round(weights[physical + col] + shared.map_or(0.0, |start| weights[start + col]));
                }
            } else if row < self.piece_rows + THREAT_ROWS {
                let threat = row - self.piece_rows;
                for col in 0..self.threat_width {
                    let (physical, shared) = self.threat_weight_offsets(threat, col).unwrap();
                    let full = full_column(self.width, self.threat_width, col).unwrap();
                    output[full] += round(weights[physical] + shared.map_or(0.0, |i| weights[i]));
                }
            } else {
                let offset = self.ek_offset + (row - self.piece_rows - THREAT_ROWS) * self.width;
                for col in 0..self.width { output[col] += round(weights[offset + col]); }
            }
        }
        Ok(())
    }

    /// Accumulate the gradient of one perspective's FT preactivation.
    pub fn accumulate_feature_gradients(&self, gradients: &mut [f32], bias_gradient: &mut [f32],
        indices: &[i32], upstream: &[f32]) -> Result<(), &'static str> {
        let rows = self.piece_rows.checked_add(THREAT_ROWS).and_then(|n| n.checked_add(self.ek_rows))
            .ok_or("partial Threat feature count overflow")?;
        if gradients.len() != self.elements || bias_gradient.len() != self.width || upstream.len() != self.width
            || indices.iter().any(|&i| i >= 0 && i as usize >= rows) {
            return Err("invalid partial Threat gradient buffers");
        }
        for col in 0..self.width { bias_gradient[col] += upstream[col]; }
        for &index in indices {
            if index < 0 { continue; }
            let row = index as usize;
            if row < self.piece_rows {
                let physical = row * self.width;
                let shared = (self.shared_piece_rows > 0).then(|| self.shared_piece_offset + (row % self.shared_piece_rows) * self.width);
                for col in 0..self.width {
                    gradients[physical + col] += upstream[col];
                    if let Some(start) = shared { gradients[start + col] += upstream[col]; }
                }
            } else if row < self.piece_rows + THREAT_ROWS {
                self.accumulate_threat_gradient(gradients, row - self.piece_rows, upstream)?;
            } else {
                let offset = self.ek_offset + (row - self.piece_rows - THREAT_ROWS) * self.width;
                for col in 0..self.width { gradients[offset + col] += upstream[col]; }
            }
        }
        Ok(())
    }
}

/// Pair ordinal for a ThreatFull row, excluding its piece-square offset.
/// The same ordinal is used for the shared Threat factorizer row.
pub fn threat_pair(row: usize) -> Option<usize> {
    if row >= THREAT_ROWS { return None; }
    let side = row / (THREAT_ROWS / 2);
    let mut within = row % (THREAT_ROWS / 2);
    for (class, &count) in ATTACK_COUNTS.iter().enumerate() {
        let class_rows = count * 18;
        if within < class_rows {
            return Some(side * 162 + class * 18 + within / count);
        }
        within -= class_rows;
    }
    None
}

/// Map a compact Threat column onto the complete pairwise FT accumulator.
/// Both FT halves receive the first `threat_width / 2` columns.
pub fn full_column(width: usize, threat_width: usize, column: usize) -> Option<usize> {
    if width == 0 || width % 2 != 0 || threat_width == 0 || threat_width % 2 != 0
        || threat_width > width || column >= threat_width {
        return None;
    }
    let half = threat_width / 2;
    Some(if column < half { column } else { width / 2 + column - half })
}

/// Fold one compact physical row and its pair-shared row into an FT row.
/// Columns outside the partial width are zero. This scalar implementation is
/// also an oracle for the CUDA kernels and the quantized export path.
pub fn fold_row(physical: &[f32], shared: &[f32], full: &mut [f32]) -> Result<(), &'static str> {
    if physical.len() != shared.len() || full_column(full.len(), physical.len(), 0).is_none() {
        return Err("invalid Threat row dimensions");
    }
    full.fill(0.0);
    for (column, (&weight, &factor)) in physical.iter().zip(shared).enumerate() {
        full[full_column(full.len(), physical.len(), column).unwrap()] = weight + factor;
    }
    Ok(())
}

/// Accumulate the gradient of a full FT row into its compact physical and
/// shared rows. Repeated calls sum the contributions to a shared pair.
pub fn accumulate_row_gradient(full: &[f32], physical: &mut [f32], shared: &mut [f32]) -> Result<(), &'static str> {
    if physical.len() != shared.len() || full_column(full.len(), physical.len(), 0).is_none() {
        return Err("invalid Threat gradient dimensions");
    }
    for column in 0..physical.len() {
        let grad = full[full_column(full.len(), physical.len(), column).unwrap()];
        physical[column] += grad;
        shared[column] += grad;
    }
    Ok(())
}

/// Project the effective row into the SFNNv20 i8 interval, preserving shared weights.
pub fn clip_row(physical: &mut [f32], shared: Option<&[f32]>) -> Result<(), &'static str> {
    if physical.is_empty() || shared.is_some_and(|s| s.len() != physical.len()) {
        return Err("invalid Threat clip dimensions");
    }
    if physical.iter().chain(shared.into_iter().flatten()).any(|x| !x.is_finite()) {
        return Err("non-finite Threat clip weight");
    }
    const LIMIT: f32 = 127.0 / 256.0;
    for (i, weight) in physical.iter_mut().enumerate() {
        let factor = shared.map_or(0.0, |s| s[i]);
        *weight = (*weight + factor).clamp(-LIMIT, LIMIT) - factor;
    }
    Ok(())
}

/// Apply the SFNNv20 pairwise clipped activation to both perspectives.
pub fn activate_ft(first: &[f32], second: &[f32], output: &mut [f32], fake_quant: bool) -> Result<(), &'static str> {
    let width = first.len();
    if width == 0 || width % 2 != 0 || second.len() != width || output.len() != width
        || first.iter().chain(second).any(|v| !v.is_finite()) {
        return Err("invalid partial Threat FT activation buffers");
    }
    let half = width / 2;
    let cap = 255.0 / 256.0;
    for (side, input) in [first, second].into_iter().enumerate() {
        for unit in 0..half {
            let value = input[unit].clamp(0.0, cap) * input[unit + half].clamp(0.0, cap);
            output[side * half + unit] = if fake_quant { (value * 128.0 + 1e-5).floor() / 128.0 } else { value };
        }
    }
    Ok(())
}

/// Backpropagate through the clipped activation; quantization uses identity STE.
pub fn activate_ft_backward(first: &[f32], second: &[f32], upstream: &[f32],
    first_grad: &mut [f32], second_grad: &mut [f32]) -> Result<(), &'static str> {
    let width = first.len();
    if width == 0 || width % 2 != 0 || second.len() != width || upstream.len() != width
        || first_grad.len() != width || second_grad.len() != width
        || first.iter().chain(second).any(|v| !v.is_finite()) {
        return Err("invalid partial Threat FT activation gradient buffers");
    }
    let half = width / 2;
    let cap = 255.0 / 256.0;
    for (side, (input, grad)) in [(first, first_grad), (second, second_grad)].into_iter().enumerate() {
        for unit in 0..half {
            let x = input[unit]; let y = input[unit + half]; let g = upstream[side * half + unit];
            grad[unit] = if x > 0.0 && x < cap { g * y.clamp(0.0, cap) } else { 0.0 };
            grad[unit + half] = if y > 0.0 && y < cap { g * x.clamp(0.0, cap) } else { 0.0 };
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_threat_rows_cover_each_ordered_pair() {
        let mut offset = 0;
        for side in 0..2 {
            for (class, &count) in ATTACK_COUNTS.iter().enumerate() {
                for target in 0..18 {
                    let pair = side * 162 + class * 18 + target;
                    assert_eq!(threat_pair(offset), Some(pair));
                    assert_eq!(threat_pair(offset + count - 1), Some(pair));
                    offset += count;
                }
            }
        }
        assert_eq!(offset, THREAT_ROWS);
        assert_eq!(threat_pair(offset), None);
    }

    #[test]
    fn compact_columns_preserve_the_two_ft_halves() {
        for (column, expected) in [(0, 0), (255, 255), (256, 768), (511, 1023)] {
            assert_eq!(full_column(1536, 512, column), Some(expected));
        }
        for column in 0..1536 { assert_eq!(full_column(1536, 1536, column), Some(column)); }
        for (width, threat, col) in [(0, 2, 0), (3, 2, 0), (4, 0, 0), (4, 3, 0), (4, 6, 0), (4, 2, 2)] {
            assert_eq!(full_column(width, threat, col), None);
        }
    }

    #[test]
    fn factorizer_fold_and_gradient_use_only_partial_columns() {
        let mut full = [99.0; 8];
        fold_row(&[1.0, 2.0, 3.0, 4.0], &[0.5, 1.0, 1.5, 2.0], &mut full).unwrap();
        assert_eq!(full, [1.5, 3.0, 0.0, 0.0, 4.5, 6.0, 0.0, 0.0]);
        let mut physical = [0.0; 4];
        let mut shared = [0.0; 4];
        let gradient = [1.0, 2.0, 99.0, 99.0, 3.0, 4.0, 99.0, 99.0];
        accumulate_row_gradient(&gradient, &mut physical, &mut shared).unwrap();
        accumulate_row_gradient(&gradient, &mut physical, &mut shared).unwrap();
        assert_eq!(physical, [2.0, 4.0, 6.0, 8.0]);
        assert_eq!(shared, physical);
        assert!(fold_row(&[0.0], &[0.0], &mut full).is_err());
    }

    #[test]
    fn packed_layout_places_threat_and_shared_rows_without_overlap() {
        let layout = PackedLayout::new(8, 4, 3, 2, 5, true).unwrap();
        assert_eq!(layout.threat_offset, 24);
        assert_eq!(layout.ek_offset, 24 + THREAT_ROWS * 4);
        assert_eq!(layout.shared_piece_offset, layout.ek_offset + 16);
        assert_eq!(layout.shared_threat_offset, layout.shared_piece_offset + 40);
        assert_eq!(layout.elements, layout.shared_threat_offset + THREAT_PAIRS * 4);
        let ranges = layout.optimizer_ranges();
        assert_eq!(ranges.iter().map(|r| r.group).collect::<Vec<_>>(), vec![OptimizerGroup::Piece,
            OptimizerGroup::Threat, OptimizerGroup::Ek, OptimizerGroup::SharedPiece, OptimizerGroup::SharedThreat]);
        assert_eq!(ranges[0].start, 0);
        assert!(ranges.windows(2).all(|r| r[0].end == r[1].start));
        assert_eq!(ranges.last().unwrap().end, layout.elements);
        let (first, first_shared) = layout.threat_weight_offsets(0, 0).unwrap();
        assert_eq!((first, first_shared), (layout.threat_offset, Some(layout.shared_threat_offset)));
        let (last, last_shared) = layout.threat_weight_offsets(THREAT_ROWS - 1, 3).unwrap();
        assert_eq!(last + 1, layout.ek_offset);
        assert_eq!(last_shared.unwrap() + 1, layout.elements);
        assert_eq!(layout.threat_weight_offsets(THREAT_ROWS, 0), None);
        assert_eq!(layout.threat_weight_offsets(0, 4), None);
        let no_factor = PackedLayout::new(8, 4, 3, 0, 0, false).unwrap();
        assert_eq!(no_factor.threat_weight_offsets(0, 0).unwrap().1, None);
        assert_eq!(no_factor.elements, no_factor.shared_threat_offset);
        assert_eq!(no_factor.optimizer_ranges().iter().map(|r| r.group).collect::<Vec<_>>(),
            vec![OptimizerGroup::Piece, OptimizerGroup::Threat]);
        assert!(PackedLayout::new(usize::MAX - 1, 2, 2, 0, 0, false).is_err());
    }

    #[test]
    fn packed_shared_pair_is_folded_and_collects_both_rows_gradients() {
        let layout = PackedLayout::new(4, 2, 1, 0, 1, true).unwrap();
        let mut weights = vec![0.0; layout.elements];
        let (a, shared) = layout.threat_weight_offsets(0, 0).unwrap();
        let (b, shared_b) = layout.threat_weight_offsets(1, 0).unwrap();
        assert_eq!(shared, shared_b);
        weights[a] = 2.0;
        weights[b] = 3.0;
        weights[shared.unwrap()] = 5.0;
        let mut output = [0.0; 4];
        layout.expand_threat_row(&weights, 0, &mut output).unwrap();
        assert_eq!(output, [7.0, 0.0, 0.0, 0.0]);
        layout.expand_threat_row(&weights, 1, &mut output).unwrap();
        assert_eq!(output, [8.0, 0.0, 0.0, 0.0]);
        let mut gradients = vec![0.0; layout.elements];
        layout.accumulate_threat_gradient(&mut gradients, 0, &[2.0, 100.0, 0.0, 100.0]).unwrap();
        layout.accumulate_threat_gradient(&mut gradients, 1, &[3.0, 100.0, 0.0, 100.0]).unwrap();
        assert_eq!((gradients[a], gradients[b], gradients[shared.unwrap()]), (2.0, 3.0, 5.0));
        assert!(layout.expand_threat_row(&weights[..weights.len()-1], 0, &mut output).is_err());
    }

    #[test]
    fn clip_preserves_shared_and_projects_effective_values() {
        let shared = [0.25, -0.25, 0.125];
        let mut physical = [1.0, -1.0, 0.125];
        clip_row(&mut physical, Some(&shared)).unwrap();
        let limit = 127.0 / 256.0;
        assert_eq!(physical, [limit - 0.25, -limit + 0.25, 0.125]);
        assert_eq!(shared, [0.25, -0.25, 0.125]);
        let mut plain = [1.0, -1.0];
        clip_row(&mut plain, None).unwrap();
        assert_eq!(plain, [limit, -limit]);
        assert!(clip_row(&mut plain, Some(&[0.0])).is_err());
    }

    #[test]
    fn ft_accumulation_combines_piece_threat_ek_and_padding() {
        let layout = PackedLayout::new(4, 2, 2, 1, 1, true).unwrap();
        let mut weights = vec![0.0; layout.elements];
        weights[..8].copy_from_slice(&[1.0; 8]);
        weights[layout.shared_piece_offset..layout.shared_piece_offset+4].fill(2.0);
        weights[layout.threat_offset..layout.threat_offset+4].fill(3.0);
        weights[layout.shared_threat_offset..layout.shared_threat_offset+2].fill(4.0);
        weights[layout.ek_offset..layout.ek_offset+4].fill(5.0);
        let mut output = [0.0; 4];
        layout.accumulate_features(&weights, &[1.0; 4], &[0,1,2,3,(2+THREAT_ROWS) as i32,-1], &mut output).unwrap();
        assert_eq!(output, [26.0,12.0,26.0,12.0]);
        layout.folded_physical_row(&weights, 0, &mut output).unwrap();
        assert_eq!(output, [3.0; 4]);
        layout.folded_physical_row(&weights, 2, &mut output).unwrap();
        assert_eq!(output, [7.0,0.0,7.0,0.0]);
        layout.folded_physical_row(&weights, 2+THREAT_ROWS, &mut output).unwrap();
        assert_eq!(output, [5.0; 4]);
        assert!(layout.folded_physical_row(&weights, 3+THREAT_ROWS, &mut output).is_err());
        assert!(layout.accumulate_features(&weights, &[1.0; 4], &[(3+THREAT_ROWS) as i32], &mut output).is_err());
        let mut gradients = vec![0.0; layout.elements];
        let mut bias_grad = [0.0; 4];
        layout.accumulate_feature_gradients(&mut gradients, &mut bias_grad,
            &[0,1,2,3,(2+THREAT_ROWS) as i32,-1], &[1.0,2.0,3.0,4.0]).unwrap();
        assert_eq!(bias_grad, [1.0,2.0,3.0,4.0]);
        assert_eq!(&gradients[layout.shared_piece_offset..layout.shared_piece_offset+4], &[2.0,4.0,6.0,8.0]);
        assert_eq!(&gradients[layout.shared_threat_offset..layout.shared_threat_offset+2], &[2.0,6.0]);
        assert_eq!(&gradients[layout.ek_offset..layout.ek_offset+4], &[1.0,2.0,3.0,4.0]);
        let indices = [0,1,2,3,(2+THREAT_ROWS) as i32,-1];
        let upstream = [1.0,2.0,3.0,4.0];
        let objective = |w: &[f32]| {
            let mut values = [0.0; 4];
            layout.accumulate_features(w, &[1.0; 4], &indices, &mut values).unwrap();
            values.iter().zip(upstream).map(|(v,g)| v*g).sum::<f32>()
        };
        for index in [0, layout.threat_offset, layout.ek_offset, layout.shared_piece_offset, layout.shared_threat_offset] {
            let old = weights[index];
            weights[index] = old + 0.01;
            let plus = objective(&weights);
            weights[index] = old - 0.01;
            let minus = objective(&weights);
            weights[index] = old;
            assert!(((plus - minus) / 0.02 - gradients[index]).abs() < 0.002);
        }
    }

    #[test]
    fn fake_quantization_rounds_folded_weights_without_clipping() {
        let layout = PackedLayout::new(4, 2, 1, 0, 1, true).unwrap();
        let mut weights = vec![0.0; layout.elements];
        weights[0] = 1.0;
        weights[layout.shared_piece_offset] = 1.5 / 256.0;
        weights[layout.threat_offset] = 0.5 / 256.0;
        weights[layout.shared_threat_offset] = 1.0 / 256.0;
        let mut out = [0.0; 4];
        layout.accumulate_features_mode(&weights, &[0.5/256.0, 0.0, 0.0, 0.0], &[0, 1], &mut out, true).unwrap();
        assert_eq!(out[0], 1.0 + 4.0 / 256.0);
        assert_eq!(out[1..], [0.0; 3]);
    }

    #[test]
    fn pairwise_ft_activation_and_gradient_respect_clamps() {
        let first = [0.5, -1.0, 0.25, 2.0];
        let second = [0.25, 0.5, 0.5, 0.25];
        let mut out = [0.0; 4];
        activate_ft(&first, &second, &mut out, false).unwrap();
        assert_eq!(out, [0.125, 0.0, 0.125, 0.125]);
        let (mut a, mut b) = ([0.0; 4], [0.0; 4]);
        activate_ft_backward(&first, &second, &[1.0, 2.0, 3.0, 4.0], &mut a, &mut b).unwrap();
        assert_eq!(a, [0.25, 0.0, 0.5, 0.0]);
        assert_eq!(b, [1.5, 1.0, 0.75, 2.0]);
        activate_ft(&first, &second, &mut out, true).unwrap();
        assert_eq!(out, [0.125, 0.0, 0.125, 0.125]);
        assert!(activate_ft(&[f32::NAN, 0.0], &[0.0; 2], &mut [0.0; 2], true).is_err());
    }
}
