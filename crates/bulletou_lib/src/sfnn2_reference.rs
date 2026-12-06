//! Scalar SFNN2 dense reference. This does not implement training or export.

#[derive(Debug)]
pub struct Weights<'a> {
    pub input: usize,
    pub h1: usize,
    pub h2: usize,
    pub w1: &'a [f64],
    pub b1: &'a [f64],
    pub w2: &'a [f64],
    pub b2: &'a [f64],
    pub w3: &'a [f64],
    pub b3: f64,
}

#[derive(Debug)]
pub struct Gradients {
    pub input: Vec<f64>,
    pub w1: Vec<f64>,
    pub b1: Vec<f64>,
    pub w2: Vec<f64>,
    pub b2: Vec<f64>,
    pub w3: Vec<f64>,
    pub b3: f64,
}

fn validate(w: &Weights<'_>, input: &[f64]) {
    assert!(w.h1 >= 2 && w.h2 > 0 && w.input > 0);
    assert_eq!(input.len(), w.input);
    assert_eq!(w.w1.len(), w.input * w.h1);
    assert_eq!(w.b1.len(), w.h1);
    assert_eq!(w.w2.len(), 2 * w.h1 * w.h2);
    assert_eq!(w.b2.len(), w.h2);
    assert_eq!(w.w3.len(), 2 * (w.h1 + w.h2));
}

fn activate(h: &[f64]) -> Vec<f64> {
    const CAP: f64 = 127.0 / 128.0;
    h.iter().map(|v| (v * v).min(CAP)).chain(h.iter().map(|v| v.clamp(0.0, CAP))).collect()
}

fn activation_backward(h: &[f64], gradient: &[f64]) -> Vec<f64> {
    (0..h.len())
        .map(|i| {
            let v = h[i];
            let square = if v * v < 127.0 / 128.0 { 2.0 * v } else { 0.0 };
            let linear = if v > 0.0 && v < 127.0 / 128.0 { 1.0 } else { 0.0 };
            square * gradient[i] + linear * gradient[h.len() + i]
        })
        .collect()
}

fn affine(w: &[f64], b: &[f64], x: &[f64]) -> Vec<f64> {
    w.chunks_exact(x.len())
        .zip(b)
        .map(|(row, bias)| row.iter().zip(x).map(|(a, v)| a * v).sum::<f64>() + bias)
        .collect()
}

/// FT accumulator and pairwise transform for one perspective. Active feature
/// rows are supplied in order. Accumulation models signed i16 wrapping.
pub fn integer_ft(width: usize, weights: &[i8], bias: &[i16], active: &[usize]) -> Option<Vec<u8>> {
    if width == 0 || width % 2 != 0 || weights.len() % width != 0 || bias.len() != width {
        return None;
    }
    let mut acc = bias.to_vec();
    for &feature in active {
        let offset = feature.checked_mul(width)?;
        let row = weights.get(offset..offset.checked_add(width)?)?;
        for (v, &weight) in acc.iter_mut().zip(row) {
            *v = v.wrapping_add(i16::from(weight));
        }
    }
    Some(
        (0..width / 2)
            .map(|i| {
                let x = i32::from(acc[i]).clamp(0, 255);
                let y = i32::from(acc[i + width / 2]).clamp(0, 255);
                ((x * y) >> 9) as u8
            })
            .collect(),
    )
}

/// Forward and analytic gradient of the unquantized dense network for one bucket.
/// Activation derivatives at clamp boundaries use zero; weights are row-major.
pub fn forward_backward(w: &Weights<'_>, input: &[f64]) -> (f64, Gradients) {
    validate(w, input);
    let h1 = affine(w.w1, w.b1, input);
    let a1 = activate(&h1);
    let h2 = affine(w.w2, w.b2, &a1);
    let a2 = activate(&h2);
    let a3: Vec<f64> = a1.iter().chain(&a2).copied().collect();
    let output = w.w3.iter().zip(&a3).map(|(a, b)| a * b).sum::<f64>() + w.b3 + h1[w.h1 - 2] - h1[w.h1 - 1];
    let g2 = activation_backward(&h2, &w.w3[a1.len()..]);
    let mut ga1 = w.w3[..a1.len()].to_vec();
    for (row, g) in w.w2.chunks_exact(a1.len()).zip(&g2) {
        for (dst, weight) in ga1.iter_mut().zip(row) {
            *dst += g * weight;
        }
    }
    let mut g1 = activation_backward(&h1, &ga1);
    g1[w.h1 - 2] += 1.0;
    g1[w.h1 - 1] -= 1.0;
    let mut gx = vec![0.0; w.input];
    for (row, g) in w.w1.chunks_exact(w.input).zip(&g1) {
        for (dst, weight) in gx.iter_mut().zip(row) {
            *dst += g * weight;
        }
    }
    let w1 = g1.iter().flat_map(|g| input.iter().map(move |x| g * x)).collect();
    let w2 = g2.iter().flat_map(|g| a1.iter().map(move |x| g * x)).collect();
    (output, Gradients { input: gx, w1, b1: g1, w2, b2: g2, w3: a3, b3: 1.0 })
}

/// Integer dense inference for one bucket. Bias and weight scales must match the
/// SFNN2 specification; `input` already contains the quantized FT pair values.
/// Rejects overflow rather than silently relying on target-specific wrapping.
pub fn integer_forward(
    input: &[u8],
    h1: usize,
    h2: usize,
    w1: &[i8],
    b1: &[i32],
    w2: &[i8],
    b2: &[i32],
    w3: &[i8],
    b3: i32,
) -> Option<i32> {
    if input.is_empty()
        || h1 < 2
        || h2 == 0
        || w1.len() != input.len().checked_mul(h1)?
        || b1.len() != h1
        || w2.len() != 2usize.checked_mul(h1)?.checked_mul(h2)?
        || b2.len() != h2
        || w3.len() != 2usize.checked_mul(h1.checked_add(h2)?)?
    {
        return None;
    }
    fn dot(row: &[i8], x: &[u8], bias: i32) -> Option<i32> {
        let sum = row.iter().zip(x).fold(i64::from(bias), |s, (&w, &v)| s + i64::from(w) * i64::from(v));
        i32::try_from(sum).ok()
    }
    fn act(h: &[i32], bits: u32) -> Vec<u8> {
        h.iter()
            .map(|&v| ((i64::from(v) * i64::from(v)) >> (2 * bits + 7)).min(127) as u8)
            .chain(h.iter().map(|&v| (v >> bits).clamp(0, 127) as u8))
            .collect()
    }
    let v1: Vec<i32> =
        w1.chunks_exact(input.len()).zip(b1).map(|(row, &b)| dot(row, input, b)).collect::<Option<_>>()?;
    let a1 = act(&v1, 7);
    let v2: Vec<i32> = w2.chunks_exact(a1.len()).zip(b2).map(|(row, &b)| dot(row, &a1, b)).collect::<Option<_>>()?;
    let a2 = act(&v2, 6);
    let a3: Vec<u8> = a1.into_iter().chain(a2).collect();
    let out = i64::from(dot(w3, &a3, b3)?) + i64::from(v1[h1 - 2]) - i64::from(v1[h1 - 1]);
    i32::try_from(out).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_dense_gradient_matches_finite_differences() {
        let mut w1 = vec![0.2, -0.1, -0.3, 0.4, 0.1, 0.2];
        let mut b1 = vec![0.1, 0.2, -0.1];
        let mut w2 = vec![0.07; 12];
        let mut b2 = vec![0.15, -0.25];
        let mut w3 = vec![0.2, -0.1, 0.3, 0.5, 0.1, -0.3, 0.4, -0.2, 0.6, 0.1];
        let mut x = vec![0.3, -0.2];
        let mut b3 = 0.12;
        macro_rules! eval {
            () => {
                forward_backward(
                    &Weights { input: 2, h1: 3, h2: 2, w1: &w1, b1: &b1, w2: &w2, b2: &b2, w3: &w3, b3 },
                    &x,
                )
            };
        }
        let (_, g) = eval!();
        macro_rules! check {
            ($v:ident, $g:expr) => {
                for i in 0..$v.len() {
                    $v[i] += 1e-6;
                    let plus = eval!().0;
                    $v[i] -= 2e-6;
                    let minus = eval!().0;
                    $v[i] += 1e-6;
                    assert!(((plus - minus) / 2e-6 - $g[i]).abs() < 1e-8, "{}[{i}]", stringify!($v));
                }
            };
        }
        check!(w1, g.w1);
        check!(b1, g.b1);
        check!(w2, g.w2);
        check!(b2, g.b2);
        check!(w3, g.w3);
        check!(x, g.input);
        b3 += 1e-6;
        let plus = eval!().0;
        b3 -= 2e-6;
        let minus = eval!().0;
        assert!(((plus - minus) / 2e-6 - g.b3).abs() < 1e-8);
    }

    #[test]
    fn integer_forward_combines_direct_and_shortcut_paths() {
        // h1=[128,-128]; a1=[0,0,1,0], h2=64; a2=[0,1].
        let result = integer_forward(&[1], 2, 1, &[0, 0], &[128, -128], &[0, 0, 0, 0], &[64], &[0, 0, 3, 0, 0, 5], 7);
        assert_eq!(result, Some(3 + 5 + 7 + 128 - (-128)));
        assert_eq!(integer_forward(&[1], 2, 1, &[0], &[0, 0], &[0; 4], &[0], &[0; 6], 0), None);
    }

    #[test]
    fn integer_ft_clamps_and_wraps_before_multiplication() {
        assert_eq!(integer_ft(4, &[1, 1, 1, 1], &[254, -2, 254, 32000], &[0]), Some(vec![127, 0]));
        assert_eq!(integer_ft(2, &[1, 0], &[i16::MAX, 255], &[0]), Some(vec![0]));
        assert_eq!(integer_ft(2, &[1, 0], &[0, 0], &[1]), None);
    }

    #[test]
    fn sfnn2_spec_fixture_has_expected_integer_output() {
        let ft = integer_ft(1024, &[], &vec![256; 1024], &[]).unwrap();
        let input = [ft.as_slice(), ft.as_slice()].concat();
        let mut b1 = vec![0; 16];
        b1[14] = 16384;
        b1[15] = 8192;
        let mut w3 = vec![0; 96];
        for (index, weight) in [(14, 1), (15, 2), (30, 3), (31, 4)] {
            w3[index] = weight;
        }
        let raw =
            integer_forward(&input, 16, 32, &vec![0; 16 * 1024], &b1, &vec![0; 32 * 32], &vec![0; 32], &w3, 5).unwrap();
        assert_eq!(raw, 9025);
        assert_eq!(i64::from(raw) * 600 / 16384, 330);
    }
}
