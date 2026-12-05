//! Scalar integer reference for the CYF FT8 feature transformer.
//!
//! This is a correctness reference for quantized validation, not the CUDA
//! training implementation. It deliberately models the engine's i16 wrapping.

/// Evaluate both views of the FT8 transformer. `weights` is row-major and
/// `bias.len()` is the FT width. The returned vector contains the STM half
/// followed by the NSTM half. Duplicate indices contribute repeatedly.
pub fn ft8_transform(bias: &[i16], weights: &[i8], stm: &[usize], nstm: &[usize]) -> Result<Vec<u8>, String> {
    let width = bias.len();
    if width == 0 || width % 2 != 0 || weights.len() % width != 0 {
        return Err("FT8 requires a nonzero even FT width and complete weight rows".into());
    }
    let rows = weights.len() / width;
    if stm.iter().chain(nstm).any(|&i| i >= rows) {
        return Err(format!("FT8 input row is outside the {rows}-row weight table"));
    }
    let mut output = Vec::with_capacity(width);
    for indices in [stm, nstm] {
        let mut acc: Vec<i16> = bias.iter().map(|&b| b.wrapping_mul(2)).collect();
        for &index in indices {
            for (acc, &w) in acc.iter_mut().zip(&weights[index * width..(index + 1) * width]) {
                *acc = acc.wrapping_add(i16::from(w).wrapping_mul(2));
            }
        }
        let half = width / 2;
        for i in 0..half {
            let a = i32::from(acc[i]).clamp(0, 254);
            let b = i32::from(acc[i + half]).clamp(0, 254);
            output.push(((a * b) >> 9) as u8);
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_specification_and_counts_repeated_rows() {
        // Paired lanes have the fixture's 48, 16 and 63 quantized weights.
        let weights = [48, 48, 16, 16, 63, 63];
        assert_eq!(ft8_transform(&[0, 0], &weights, &[0, 1], &[1]).unwrap(), [32, 2]);
        assert_eq!(ft8_transform(&[0, 0], &weights, &[1, 1], &[]).unwrap(), [8, 0]);
    }
    #[test]
    fn wraps_signed_accumulator_and_checks_bounds() {
        assert_eq!(ft8_transform(&[16383, 16383], &[1, 1], &[0], &[]).unwrap(), [0, 126]);
        assert!(ft8_transform(&[0, 0], &[1, 2], &[1], &[]).is_err());
        assert!(ft8_transform(&[0], &[1], &[], &[]).is_err());
    }
}
