//! SFNNv20 full-Threat pair and partial-width layouts.

/// Empty-board attack counts per attacker class, in ThreatFull order.
pub const ATTACK_COUNTS: [usize; 9] = [72, 324, 112, 328, 416, 816, 1296, 1104, 1552];
pub const THREAT_ROWS: usize = 216_720;
pub const THREAT_PAIRS: usize = 2 * 9 * 2 * 9;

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
}
