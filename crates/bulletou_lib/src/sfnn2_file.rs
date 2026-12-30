//! SFNN2 16-32 interchange format with selectable FT width.
use std::io::{self, Read, Write};

pub const VERSION: u32 = 0x3253_4659;
pub const NETWORK_HASH: u32 = 0x3253_4e4e;
pub const FT_HASH: u32 = 0x5f13_4ab8;
pub const ARCH: &str = "SFNNV20_HALFKAHM2_1024_16_32_K3K3_PROGRESS8";
pub const FT_ROWS: usize = 73_305;
pub const FT_WIDTH: usize = 1024;
pub const STACKS: usize = 72;
pub const FILE_BYTES: usize = 76_341_115;
pub const CYF_ARCH: &str = "SFNNV20_HALFKAHM2_CYF_THREATFULL_NEE_CYF_EK_1024_16_32_PROGRESS8";
pub const CYF_FT_ROWS: usize = 291_321;
pub const CYF_STACKS: usize = 8;
pub const CYF_FILE_BYTES: usize = 12
    + CYF_ARCH.len()
    + 4
    + FT_WIDTH * 2
    + CYF_FT_ROWS * FT_WIDTH
    + CYF_STACKS * (4 + 16 * 4 + 16 * FT_WIDTH + 32 * 4 + 32 * 32 + 4 + 96);

#[derive(Debug, PartialEq)]
pub struct Bucket {
    pub b1: Vec<i32>,
    pub w1: Vec<i8>,
    pub b2: Vec<i32>,
    pub w2: Vec<i8>,
    pub b3: i32,
    pub w3: Vec<i8>,
}

#[derive(Debug, PartialEq)]
pub struct Network {
    pub ft_bias: Vec<i16>,
    pub ft_weights: Vec<i8>,
    pub buckets: Vec<Bucket>,
}

/// CYF ThreatFull NEE CYF_EK uses the same dense format with eight stacks.
#[derive(Debug, PartialEq)]
pub struct CyfNetwork {
    pub inner: Network,
}

/// Unfactorized floating-point weights in the reference runner's group order.
pub struct FloatWeights<'a> {
    pub ft: &'a [f32],
    pub ft_bias: &'a [f32],
    pub l1: &'a [f32],
    pub l1_bias: &'a [f32],
    pub l2: &'a [f32],
    pub l2_bias: &'a [f32],
    pub output: &'a [f32],
    pub output_bias: &'a [f32],
}

/// L1 parameters shared by every bucket, in output-major order.
pub struct SharedL1<'a> {
    pub weights: &'a [f32],
    pub bias: &'a [f32],
}

/// Quantize non-FT parameters without materializing a full-width FT matrix.
/// `w.ft` is not used by this function.
pub fn quantize_auxiliary(w: &FloatWeights<'_>, shared_l1: Option<&SharedL1<'_>>,
    stacks: usize, width: usize) -> io::Result<(Vec<i16>, Vec<Bucket>)> {
    let h2 = if stacks == 0 { 0 } else { w.l2_bias.len() / stacks };
    if width == 0 || width > 4096 || width % 2 != 0 || stacks == 0 || stacks > 4096 ||
        !matches!(h2, 32 | 64) ||
        shared_l1.is_some_and(|s| s.weights.len() != 16*width || s.bias.len() != 16) ||
        w.ft_bias.len() != width || w.l1.len() != stacks*16*width || w.l1_bias.len() != stacks*16 ||
        w.l2.len() != stacks*32*h2 || w.l2_bias.len() != stacks*h2 ||
        w.output.len() != stacks*(32+2*h2) || w.output_bias.len() != stacks {
        return Err(invalid("invalid SFNNv20 auxiliary weight shape"));
    }
    let q8 = |v: &[f32], scale| -> io::Result<Vec<i8>> {
        v.iter().map(|&x| quantize(x, scale, 127).map(|q| q as i8)).collect()
    };
    let q32 = |v: &[f32], scale| -> io::Result<Vec<i32>> {
        v.iter().map(|&x| quantize(x, scale, i32::MAX)).collect()
    };
    let bias = w.ft_bias.iter().map(|&x| quantize(x,256.0,32767).map(|v| v as i16)).collect::<io::Result<Vec<_>>>()?;
    let mut buckets = Vec::with_capacity(stacks);
    for k in 0..stacks {
        let l1 = &w.l1[k*16*width..(k+1)*16*width];
        let b1 = &w.l1_bias[k*16..(k+1)*16];
        let (w1,b1) = if let Some(shared) = shared_l1 {
            (l1.iter().zip(shared.weights).map(|(&a,&b)| quantize(a+b,128.0,127).map(|v| v as i8)).collect::<io::Result<Vec<_>>>()?,
             b1.iter().zip(shared.bias).map(|(&a,&b)| quantize(a+b,16384.0,i32::MAX)).collect::<io::Result<Vec<_>>>()?)
        } else { (q8(l1,128.0)?, q32(b1,16384.0)?) };
        let output_width = 32 + 2*h2;
        buckets.push(Bucket { b1, w1, b2: q32(&w.l2_bias[k*h2..(k+1)*h2],8192.0)?,
            w2: q8(&w.l2[k*32*h2..(k+1)*32*h2],64.0)?,
            b3: quantize(w.output_bias[k],16384.0,i32::MAX)?, w3: q8(&w.output[k*output_width..(k+1)*output_width],128.0)? });
    }
    Ok((bias,buckets))
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// Stockfish-compatible round-to-nearest, ties-to-even and symmetric range.
/// `scale` must be the exact layer scale specified by the file format.
pub fn quantize(value: f32, scale: f32, max: i32) -> io::Result<i32> {
    if !value.is_finite() || !scale.is_finite() || scale <= 0.0 || max <= 0 {
        return Err(invalid("non-finite SFNNv20 value or invalid quantization scale"));
    }
    let rounded = (value * scale).round_ties_even();
    if !rounded.is_finite() || f64::from(rounded).abs() > f64::from(max) {
        return Err(invalid("SFNNv20 quantized value outside symmetric range"));
    }
    Ok(rounded as i32)
}

/// Stream folded compact FT rows as full-width i8 rows for the existing
/// SFNNv20 format. This does not write the header or dense layers; callers
/// should write into a staged file because an invalid row may fail midway.
pub fn write_packed_ft_rows(w: &mut impl Write, layout: crate::sfnn2_threat::PackedLayout,
    weights: &[f32]) -> io::Result<()> {
    write_packed_ft_rows_impl(w, layout, weights, false)
}

fn write_packed_ft_rows_impl(w: &mut impl Write, layout: crate::sfnn2_threat::PackedLayout,
    weights: &[f32], clip: bool) -> io::Result<()> {
    write_packed_ft_rows_format(w, layout, weights, clip, false)
}

fn write_packed_ft_rows_format(w: &mut impl Write, layout: crate::sfnn2_threat::PackedLayout,
    weights: &[f32], clip: bool, compact: bool) -> io::Result<()> {
    let expected = crate::sfnn2_threat::PackedLayout::new(layout.width, layout.threat_width,
        layout.piece_rows, layout.ek_rows, layout.shared_piece_rows, layout.threat_factorizer).map_err(invalid)?;
    if layout != expected || weights.len() != layout.elements {
        return Err(invalid("invalid packed SFNNv20 FT export layout"));
    }
    let rows = layout.piece_rows.checked_add(crate::sfnn2_threat::THREAT_ROWS)
        .and_then(|n| n.checked_add(layout.ek_rows)).ok_or_else(|| invalid("packed SFNNv20 FT row count overflow"))?;
    use rayon::prelude::*;
    // Keep the output ordered and bounded. Compact Threat rows store only
    // the active prefix of each half, even when exporting a very wide FT.
    let threat_end = layout.piece_rows + crate::sfnn2_threat::THREAT_ROWS;
    let mut bytes = Vec::new();
    for (start, end, stride) in [
        (0, layout.piece_rows, layout.width),
        (layout.piece_rows, threat_end, if compact { layout.threat_width } else { layout.width }),
        (threat_end, rows, layout.width),
    ] {
        let block = ((8 << 20) / stride).max(1);
        for base in (start..end).step_by(block) {
            bytes.resize((end - base).min(block) * stride, 0u8);
            bytes.par_chunks_mut(stride).enumerate().with_min_len(32).try_for_each_init(
                || vec![0.0; layout.width],
                |folded, (i, out)| -> io::Result<()> {
                    layout.folded_physical_row(weights, base + i, folded).map_err(invalid)?;
                    let half = stride / 2;
                    let values = folded[..half].iter().chain(&folded[layout.width / 2..layout.width / 2 + half]);
                    for (byte, &v) in out.iter_mut().zip(values) {
                        if !v.is_finite() { return Err(invalid("non-finite packed FT weight")); }
                        let v = if clip { v.clamp(-127.0 / 256.0, 127.0 / 256.0) } else { v };
                        *byte = quantize(v, 256.0, 127)? as i8 as u8;
                    }
                    Ok(())
                })?;
            w.write_all(&bytes)?;
        }
    }
    Ok(())
}

/// Write the existing full-width SFNNv20 file format using compact FT weights.
/// The caller must supply a staged writer: FT quantization can fail mid-file.
/// A full-width file preserves compatibility but not partial-width inference speed.
pub fn write_packed_network(mut w: impl Write, arch: &str, layout: crate::sfnn2_threat::PackedLayout,
    weights: &[f32], ft_bias: &[i16], buckets: &[Bucket]) -> io::Result<()> {
    write_packed_network_impl(&mut w, arch, layout, weights, ft_bias, buckets, false, false)
}

fn write_packed_network_impl(mut w: impl Write, arch: &str, layout: crate::sfnn2_threat::PackedLayout,
    weights: &[f32], ft_bias: &[i16], buckets: &[Bucket], clip: bool, compact: bool) -> io::Result<()> {
    let expected = crate::sfnn2_threat::PackedLayout::new(layout.width, layout.threat_width,
        layout.piece_rows, layout.ek_rows, layout.shared_piece_rows, layout.threat_factorizer).map_err(invalid)?;
    let rows = layout.piece_rows.checked_add(crate::sfnn2_threat::THREAT_ROWS)
        .and_then(|n| n.checked_add(layout.ek_rows)).ok_or_else(|| invalid("packed SFNNv20 FT row count overflow"))?;
    if layout != expected || weights.len() != layout.elements || layout.width > 4096 || rows > 1_000_000 ||
        arch.is_empty() || arch.len() > u32::MAX as usize || buckets.is_empty() || buckets.len() > 4096 ||
        ft_bias.len() != layout.width || ft_bias.contains(&i16::MIN) {
        return Err(invalid("invalid packed SFNNv20 network layout"));
    }
    let h2 = buckets[0].b2.len();
    if !matches!(h2, 32 | 64) { return Err(invalid("invalid packed SFNNv20 L2 width")); }
    for b in buckets {
        if b.b1.len() != 16 || b.w1.len() != 16*layout.width || b.b2.len() != h2 ||
            b.w2.len() != 32*h2 || b.w3.len() != 32+2*h2 || b.b1.contains(&i32::MIN) ||
            b.b2.contains(&i32::MIN) || b.b3 == i32::MIN || b.w1.contains(&i8::MIN) ||
            b.w2.contains(&i8::MIN) || b.w3.contains(&i8::MIN) {
            return Err(invalid("invalid packed SFNNv20 dense bucket"));
        }
    }
    if arch.contains(",ThreatWidth=") { return Err(invalid("duplicate ThreatWidth in architecture")); }
    let arch = if compact && layout.threat_width != layout.width {
        format!("{arch},ThreatWidth={}", layout.threat_width)
    } else { arch.to_owned() };
    put_u32(&mut w, VERSION)?;
    put_u32(&mut w, NETWORK_HASH)?;
    put_u32(&mut w, arch.len() as u32)?;
    w.write_all(arch.as_bytes())?;
    put_u32(&mut w, FT_HASH)?;
    for &v in ft_bias { w.write_all(&v.to_le_bytes())?; }
    write_packed_ft_rows_format(&mut w, layout, weights, clip, compact)?;
    for b in buckets {
        put_u32(&mut w, NETWORK_HASH)?;
        put_i32s(&mut w, &b.b1)?;
        put_i8s(&mut w, &b.w1)?;
        put_i32s(&mut w, &b.b2)?;
        put_i8s(&mut w, &b.w2)?;
        put_i32s(&mut w, &[b.b3])?;
        put_i8s(&mut w, &b.w3)?;
    }
    Ok(())
}

/// Quantize an entire compact-FT model into the existing full-width format.
/// L1 shared tensors, when present, are folded by `quantize_auxiliary`.
pub fn write_packed_network_from_float(w: impl Write, arch: &str, layout: crate::sfnn2_threat::PackedLayout,
    weights: &FloatWeights<'_>, shared_l1: Option<&SharedL1<'_>>, stacks: usize) -> io::Result<()> {
    let (ft_bias, buckets) = quantize_auxiliary(weights, shared_l1, stacks, layout.width)?;
    write_packed_network(w, arch, layout, weights.ft, &ft_bias, &buckets)
}

/// As above, project only the exported FT effective weights into int8 range.
/// The live optimizer state and factorizer tensors are not modified.
pub fn write_packed_network_from_float_clipped(w: impl Write, arch: &str, layout: crate::sfnn2_threat::PackedLayout,
    weights: &FloatWeights<'_>, shared_l1: Option<&SharedL1<'_>>, stacks: usize) -> io::Result<()> {
    let (ft_bias, buckets) = quantize_auxiliary(weights, shared_l1, stacks, layout.width)?;
    write_packed_network_impl(w, arch, layout, weights.ft, &ft_bias, &buckets, true, false)
}

/// Export partial Threat rows compactly and record their width in the header.
pub fn write_compact_threat_network_from_float_clipped(w: impl Write, arch: &str,
    layout: crate::sfnn2_threat::PackedLayout, weights: &FloatWeights<'_>,
    shared_l1: Option<&SharedL1<'_>>, stacks: usize) -> io::Result<()> {
    let (ft_bias, buckets) = quantize_auxiliary(weights, shared_l1, stacks, layout.width)?;
    write_packed_network_impl(w, arch, layout, weights.ft, &ft_bias, &buckets, true, true)
}
fn put_u32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn put_i32s(w: &mut impl Write, values: &[i32]) -> io::Result<()> {
    for &v in values {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}
fn put_i8s(w: &mut impl Write, values: &[i8]) -> io::Result<()> {
    let mut block = [0u8; 65536];
    for chunk in values.chunks(block.len()) {
        for (dst, &v) in block.iter_mut().zip(chunk) {
            *dst = v as u8;
        }
        w.write_all(&block[..chunk.len()])?;
    }
    Ok(())
}
fn get_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn get_i32s(r: &mut impl Read, n: usize) -> io::Result<Vec<i32>> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(get_u32(r)? as i32);
    }
    Ok(out)
}
fn get_i8s(r: &mut impl Read, n: usize) -> io::Result<Vec<i8>> {
    let mut bytes = vec![0u8; n];
    r.read_exact(&mut bytes)?;
    Ok(bytes.into_iter().map(|x| x as i8).collect())
}

impl Network {
    /// Convert unfactorized reference weights; out-of-range values are errors.
    pub fn from_float(w: &FloatWeights<'_>) -> io::Result<Self> {
        Self::from_float_with_factorizers(w, None, None)
    }

    /// Fold the HalfKA_hm2 FT factorizer before quantization, without modifying the input.
    pub fn from_factorized_float(w: &FloatWeights<'_>, alpha: f32) -> io::Result<Self> {
        Self::from_float_with_factorizers(w, Some(alpha), None)
    }

    /// Fold optional FT and L1 shared parameters before quantizing each bucket.
    pub fn from_float_with_factorizers(
        w: &FloatWeights<'_>,
        factorizer: Option<f32>,
        shared_l1: Option<&SharedL1<'_>>,
    ) -> io::Result<Self> {
        Self::from_float_layout(w, factorizer, shared_l1, FT_ROWS, STACKS, FT_ROWS, FT_WIDTH)
    }

    pub fn from_float_layout(
        w: &FloatWeights<'_>,
        factorizer: Option<f32>,
        shared_l1: Option<&SharedL1<'_>>,
        rows: usize,
        stacks: usize,
        factorized_rows: usize,
        width: usize,
    ) -> io::Result<Self> {
        if width == 0 || width > 4096 || width % 2 != 0 || rows == 0 || rows > 1_000_000 || factorized_rows > rows || stacks == 0 || stacks > 4096 {
            return Err(invalid("invalid SFNNv20 layout"));
        }
        if factorizer.is_some_and(|alpha| !alpha.is_finite() || alpha < 0.0) {
            return Err(invalid("invalid SFNNv20 FT factorizer coefficient"));
        }
        if shared_l1.is_some_and(|s| s.weights.len() != 16 * width || s.bias.len() != 16) {
            return Err(invalid("invalid SFNNv20 L1 factorizer shape"));
        }
        const VIRTUAL_ROWS: usize = 1629;
        let expected_ft_rows = rows + if factorizer.is_some() { VIRTUAL_ROWS } else { 0 };
        if w.ft.len() != expected_ft_rows * width
            || w.ft_bias.len() != width
            || w.l1.len() != stacks * 16 * width
            || w.l1_bias.len() != stacks * 16
            || w.l2.len() != stacks * 32 * 32
            || w.l2_bias.len() != stacks * 32
            || w.output.len() != stacks * 96
            || w.output_bias.len() != stacks
        {
            return Err(invalid("invalid SFNNv20 float weight shape"));
        }
        let q8 = |v: &[f32], scale| -> io::Result<Vec<i8>> {
            v.iter().map(|&x| quantize(x, scale, 127).map(|q| q as i8)).collect()
        };
        let (ft_bias, buckets) = quantize_auxiliary(w, shared_l1, stacks, width)?;
        let ft_weights = if let Some(alpha) = factorizer {
            let mut folded = Vec::with_capacity(rows * width);
            for row in 0..rows {
                let virtual_offset = (rows + row % VIRTUAL_ROWS) * width;
                let real_offset = row * width;
                for unit in 0..width {
                    let value = if row < factorized_rows {
                        w.ft[real_offset + unit] + alpha * w.ft[virtual_offset + unit]
                    } else {
                        w.ft[real_offset + unit]
                    };
                    folded.push(quantize(value, 256.0, 127)? as i8);
                }
            }
            folded
        } else {
            q8(w.ft, 256.0)?
        };
        Ok(Self { ft_bias, ft_weights, buckets })
    }

    fn validate_layout(&self, rows: usize, stacks: usize, width: usize) -> io::Result<()> {
        if width == 0 || width > 4096 || width % 2 != 0 || rows == 0 || rows > 1_000_000 || stacks == 0 || stacks > 4096 {
            return Err(invalid("invalid SFNNv20 layout"));
        }
        if self.ft_bias.len() != width || self.ft_weights.len() != rows * width || self.buckets.len() != stacks {
            return Err(invalid("invalid SFNNv20 FT or bucket shape"));
        }
        if self.ft_bias.contains(&i16::MIN) || self.ft_weights.contains(&i8::MIN) {
            return Err(invalid("SFNNv20 FT value outside symmetric quantization range"));
        }
        let h2 = self.buckets[0].b2.len();
        if !matches!(h2, 32 | 64) { return Err(invalid("invalid SFNNv20 L2 width")); }
        for b in &self.buckets {
            if b.b1.len() != 16
                || b.w1.len() != 16 * width
                || b.b2.len() != h2
                || b.w2.len() != 32 * h2
                || b.w3.len() != 32 + 2*h2
            {
                return Err(invalid("invalid SFNNv20 dense bucket shape"));
            }
            if b.b1.contains(&i32::MIN)
                || b.b2.contains(&i32::MIN)
                || b.b3 == i32::MIN
                || b.w1.contains(&i8::MIN)
                || b.w2.contains(&i8::MIN)
                || b.w3.contains(&i8::MIN)
            {
                return Err(invalid("SFNNv20 dense value outside symmetric quantization range"));
            }
        }
        Ok(())
    }

    /// Validates the complete network before writing any bytes.
    pub fn write(&self, mut w: impl Write) -> io::Result<()> {
        self.write_layout(&mut w, ARCH, FT_ROWS, STACKS, FT_WIDTH)
    }

    pub fn write_layout(&self, mut w: impl Write, arch: &str, rows: usize, stacks: usize, width: usize) -> io::Result<()> {
        self.validate_layout(rows, stacks, width)?;
        put_u32(&mut w, VERSION)?;
        put_u32(&mut w, NETWORK_HASH)?;
        put_u32(&mut w, arch.len() as u32)?;
        w.write_all(arch.as_bytes())?;
        put_u32(&mut w, FT_HASH)?;
        for &v in &self.ft_bias {
            w.write_all(&v.to_le_bytes())?;
        }
        put_i8s(&mut w, &self.ft_weights)?;
        for b in &self.buckets {
            put_u32(&mut w, NETWORK_HASH)?;
            put_i32s(&mut w, &b.b1)?;
            put_i8s(&mut w, &b.w1)?;
            put_i32s(&mut w, &b.b2)?;
            put_i8s(&mut w, &b.w2)?;
            put_i32s(&mut w, &[b.b3])?;
            put_i8s(&mut w, &b.w3)?;
        }
        Ok(())
    }

    /// Reads one complete file, rejecting unknown headers, truncation, and trailing bytes.
    pub fn read(r: impl Read) -> io::Result<Self> {
        Self::read_layout(r, ARCH, FT_ROWS, STACKS, FT_WIDTH)
    }

    pub fn read_layout(mut r: impl Read, expected_arch: &str, rows: usize, stacks: usize, width: usize) -> io::Result<Self> {
        Self::read_layout_with_h2(&mut r, expected_arch, rows, stacks, width, 32)
    }

    pub fn read_layout_with_h2(mut r: impl Read, expected_arch: &str, rows: usize, stacks: usize, width: usize, h2: usize) -> io::Result<Self> {
        if !matches!(h2, 32 | 64) { return Err(invalid("invalid SFNNv20 L2 width")); }
        if width == 0 || width > 4096 || width % 2 != 0 || rows == 0 || rows > 1_000_000 || stacks == 0 || stacks > 4096 {
            return Err(invalid("invalid SFNNv20 layout"));
        }
        if get_u32(&mut r)? != VERSION || get_u32(&mut r)? != NETWORK_HASH {
            return Err(invalid("invalid SFNNv20 header"));
        }
        let legacy = expected_arch.replacen("SFNNV20_", "SFNN2_", 1);
        let arch_len = get_u32(&mut r)? as usize;
        if arch_len > expected_arch.len().max(legacy.len()) + 32 {
            return Err(invalid("invalid SFNNv20 header"));
        }
        let mut arch = vec![0u8; arch_len];
        r.read_exact(&mut arch)?;
        let arch = std::str::from_utf8(&arch).map_err(|_| invalid("invalid SFNNv20 architecture"))?;
        let (base_arch, threat_width) = if let Some((base, token)) = arch.split_once(",ThreatWidth=") {
            let with_ek = rows == CYF_FT_ROWS && expected_arch.contains("_CYF_THREATFULL_");
            let without_ek = rows == FT_ROWS + crate::sfnn2_threat::THREAT_ROWS
                && (expected_arch.contains("_HALFKAHM2_THREATFULL_") || expected_arch.contains("_HALFKAHM2_THREATFULLSD_"));
            if !(with_ek || without_ek) || token.is_empty()
                || !token.bytes().all(|b| b.is_ascii_digit()) {
                return Err(invalid("invalid ThreatWidth architecture"));
            }
            let n: usize = token.parse().map_err(|_| invalid("invalid ThreatWidth"))?;
            if n == 0 || n >= width || n % 2 != 0 { return Err(invalid("invalid ThreatWidth")); }
            (base, Some(n))
        } else { (arch, None) };
        if (base_arch != expected_arch && base_arch != legacy) || get_u32(&mut r)? != FT_HASH {
            return Err(invalid("invalid SFNNv20 architecture or FT hash"));
        }
        let mut ft_bias = Vec::with_capacity(width);
        for _ in 0..width {
            let mut bytes = [0u8; 2];
            r.read_exact(&mut bytes)?;
            ft_bias.push(i16::from_le_bytes(bytes));
        }
        let ft_weights = if let Some(t) = threat_width {
            let mut weights = vec![0i8; rows * width];
            let piece_len = FT_ROWS * width;
            weights[..piece_len].copy_from_slice(&get_i8s(&mut r, piece_len)?);
            for row in 0..crate::sfnn2_threat::THREAT_ROWS {
                let compact = get_i8s(&mut r, t)?;
                let start = piece_len + row * width;
                weights[start..start+t/2].copy_from_slice(&compact[..t/2]);
                weights[start+width/2..start+width/2+t/2].copy_from_slice(&compact[t/2..]);
            }
            let offset = piece_len + crate::sfnn2_threat::THREAT_ROWS * width;
            weights[offset..].copy_from_slice(&get_i8s(&mut r, rows * width - offset)?);
            weights
        } else { get_i8s(&mut r, rows * width)? };
        let mut buckets = Vec::with_capacity(stacks);
        for _ in 0..stacks {
            if get_u32(&mut r)? != NETWORK_HASH {
                return Err(invalid("invalid SFNNv20 bucket hash"));
            }
            let b1 = get_i32s(&mut r, 16)?;
            let w1 = get_i8s(&mut r, 16 * width)?;
            let b2 = get_i32s(&mut r, h2)?;
            let w2 = get_i8s(&mut r, 32 * h2)?;
            let b3 = get_u32(&mut r)? as i32;
            let w3 = get_i8s(&mut r, 32 + 2*h2)?;
            buckets.push(Bucket { b1, w1, b2, w2, b3, w3 });
        }
        let mut trailing = [0u8; 1];
        if r.read(&mut trailing)? != 0 {
            return Err(invalid("trailing SFNNv20 bytes"));
        }
        let network = Self { ft_bias, ft_weights, buckets };
        network.validate_layout(rows, stacks, width)?;
        Ok(network)
    }
}

impl CyfNetwork {
    /// FT factorizer applies only to the 73,305 piece rows, not ThreatFull/EK.
    pub fn from_float_with_factorizers(
        w: &FloatWeights<'_>,
        alpha: Option<f32>,
        shared_l1: Option<&SharedL1<'_>>,
    ) -> io::Result<Self> {
        Ok(Self { inner: Network::from_float_layout(w, alpha, shared_l1, CYF_FT_ROWS, CYF_STACKS, FT_ROWS, FT_WIDTH)? })
    }
    pub fn write(&self, w: impl Write) -> io::Result<()> {
        self.inner.write_layout(w, CYF_ARCH, CYF_FT_ROWS, CYF_STACKS, FT_WIDTH)
    }
    pub fn read(r: impl Read) -> io::Result<Self> {
        Ok(Self { inner: Network::read_layout(r, CYF_ARCH, CYF_FT_ROWS, CYF_STACKS, FT_WIDTH)? })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn auxiliary_quantization_supports_16_64_and_bucket_boundaries() {
        let bias = vec![0.0; 4]; let l1 = vec![0.0; 2*16*4]; let l1b = vec![0.0; 2*16];
        let mut l2 = vec![0.0; 2*32*64]; l2[32*64] = 3.0/64.0;
        let mut l2b = vec![0.0; 2*64]; l2b[64] = 2.0/8192.0;
        let mut out = vec![0.0; 2*160]; out[160] = 5.0/128.0;
        let outb = vec![0.0; 2];
        let w = FloatWeights { ft: &[], ft_bias: &bias, l1: &l1, l1_bias: &l1b,
            l2: &l2, l2_bias: &l2b, output: &out, output_bias: &outb };
        let (_, buckets) = quantize_auxiliary(&w, None, 2, 4).unwrap();
        assert_eq!((buckets[0].w2.len(), buckets[0].b2.len(), buckets[0].w3.len()), (2048,64,160));
        assert_eq!((buckets[0].w2[0], buckets[1].w2[0], buckets[1].b2[0], buckets[1].w3[0]), (0,3,2,5));
    }
    #[test]
    fn compact_threat_profiles_require_matching_header_without_ek() {
        let layout = crate::sfnn2_threat::PackedLayout::new(4, 2, FT_ROWS, 0, 1629, true).unwrap();
        let weights = vec![0.0; layout.elements];
        let rows = FT_ROWS + crate::sfnn2_threat::THREAT_ROWS;
        let full = "SFNNV20_HALFKAHM2_THREATFULL_4_16_64_K4K4";
        let sd = "SFNNV20_HALFKAHM2_THREATFULLSD_4_16_64_K4K4";
        for (arch, wrong) in [(full, sd), (sd, full)] {
            let bucket = Bucket { b1: vec![0;16], w1: vec![0;64], b2: vec![0;64],
                w2: vec![0;2048], b3: 7, w3: vec![0;160] };
            let mut bytes = Vec::new();
            write_packed_network_impl(&mut bytes, arch, layout, &weights, &[0;4], &[bucket], false, true).unwrap();
            assert!(Network::read_layout_with_h2(&bytes[..], wrong, rows, 1, 4, 64).is_err());
            let net = Network::read_layout_with_h2(&bytes[..], arch, rows, 1, 4, 64).unwrap();
            assert_eq!(net.ft_weights.len(), rows * 4);
        }
    }
    #[test]
    fn compact_threat_16_64_file_roundtrip() {
        use crate::sfnn2_threat::PackedLayout;
        let layout = PackedLayout::new(4, 2, FT_ROWS, 1296, 1629, true).unwrap();
        let mut weights = vec![0.0; layout.elements];
        weights[layout.threat_offset + 1] = -4.0/256.0;
        let mut bucket = Bucket { b1: vec![0;16], w1: vec![0;64], b2: vec![0;64],
            w2: vec![0;2048], b3: 7, w3: vec![0;160] };
        bucket.b2[63] = 321; bucket.w2[2047] = -5; bucket.w3[159] = 9;
        let arch = "SFNNV20_HALFKAHM2_CYF_THREATFULL_NEE_CYF_EK_4_16_64_K4K4";
        let mut bytes = Vec::new();
        write_packed_network_impl(&mut bytes, arch, layout, &weights, &[0;4], &[bucket], false, true).unwrap();
        let net = Network::read_layout_with_h2(&bytes[..], arch, CYF_FT_ROWS, 1, 4, 64).unwrap();
        assert_eq!((net.buckets[0].b2[63], net.buckets[0].w2[2047], net.buckets[0].w3[159]), (321,-5,9));
        assert_eq!(&net.ft_weights[FT_ROWS*4..FT_ROWS*4+4], &[0,0,-4,0]);
        assert!(Network::read_layout(&bytes[..], arch, CYF_FT_ROWS, 1, 4).is_err());
    }
    #[test]
    fn compact_threat_network_roundtrips_and_preserves_full_width_format() {
        use crate::sfnn2_threat::{PackedLayout, THREAT_ROWS};
        let layout = PackedLayout::new(4, 2, FT_ROWS, 1296, 1629, true).unwrap();
        let mut weights = vec![0.0; layout.elements];
        weights[0] = 1.0 / 256.0;
        weights[layout.threat_offset] = 3.0 / 256.0;
        weights[layout.threat_offset + 1] = -4.0 / 256.0;
        weights[layout.shared_threat_offset] = 2.0 / 256.0;
        weights[layout.ek_offset] = 5.0 / 256.0;
        let bucket = Bucket { b1: vec![0;16], w1: vec![0;64], b2: vec![0;32],
            w2: vec![0;1024], b3: 7, w3: vec![0;96] };
        let arch = "SFNNV20_HALFKAHM2_CYF_THREATFULL_NEE_CYF_EK_4_16_32_PROGRESS8";
        let mut full = Vec::new();
        write_packed_network(&mut full, arch, layout, &weights, &[1,2,3,4], std::slice::from_ref(&bucket)).unwrap();
        let mut compact = Vec::new();
        write_packed_network_impl(&mut compact, arch, layout, &weights, &[1,2,3,4], &[bucket], false, true).unwrap();
        assert_eq!(full.len() - compact.len(), THREAT_ROWS * 2 - ",ThreatWidth=2".len());
        assert!(compact.windows(",ThreatWidth=2".len()).any(|x| x == b",ThreatWidth=2"));
        let full_net = Network::read_layout(&full[..], arch, CYF_FT_ROWS, 1, 4).unwrap();
        let compact_net = Network::read_layout(&compact[..], arch, CYF_FT_ROWS, 1, 4).unwrap();
        assert_eq!(compact_net, full_net);
        assert_eq!(&compact_net.ft_weights[FT_ROWS*4..FT_ROWS*4+4], &[5,0,-4,0]);
        assert!(Network::read_layout(&compact[..compact.len()-1], arch, CYF_FT_ROWS, 1, 4).is_err());
        let mut malformed = compact.clone();
        let pos = malformed.windows(13).position(|x| x == b"ThreatWidth=2").unwrap();
        malformed[pos+12] = b'3';
        assert!(Network::read_layout(&malformed[..], arch, CYF_FT_ROWS, 1, 4).is_err());
        let full_layout = PackedLayout::new(4, 4, 1, 0, 1, false).unwrap();
        let full_weights = vec![0.0; full_layout.elements];
        let bucket = Bucket { b1: vec![0;16], w1: vec![0;64], b2: vec![0;32],
            w2: vec![0;1024], b3: 0, w3: vec![0;96] };
        let mut original = Vec::new();
        let mut new_format = Vec::new();
        write_packed_network(&mut original, arch, full_layout, &full_weights, &[0;4], std::slice::from_ref(&bucket)).unwrap();
        write_packed_network_impl(&mut new_format, arch, full_layout, &full_weights, &[0;4], &[bucket], false, true).unwrap();
        assert_eq!(original, new_format);
    }
    #[test]
    fn auxiliary_quantization_preserves_layer_scales_and_shared_l1() {
        let ft_bias = vec![1.0/256.0; 4];
        let l1 = vec![1.0/128.0; 64]; let l1_bias = vec![1.0/16384.0; 16];
        let l2 = vec![3.0/64.0; 1024]; let l2_bias = vec![2.0/8192.0; 32];
        let output = vec![5.0/128.0; 96]; let output_bias = vec![4.0/16384.0];
        let shared_w = vec![2.0/128.0;64]; let shared_b = vec![2.0/16384.0;16];
        let w = FloatWeights { ft: &[], ft_bias: &ft_bias, l1: &l1, l1_bias: &l1_bias,
            l2: &l2, l2_bias: &l2_bias, output: &output, output_bias: &output_bias };
        let (bias, buckets) = quantize_auxiliary(&w, Some(&SharedL1 { weights: &shared_w, bias: &shared_b }), 1, 4).unwrap();
        assert_eq!(bias, vec![1;4]); assert_eq!(buckets[0].w1, vec![3;64]); assert_eq!(buckets[0].b1, vec![3;16]);
        assert_eq!(buckets[0].w2, vec![3;1024]); assert_eq!(buckets[0].b2, vec![2;32]);
        assert_eq!(buckets[0].w3, vec![5;96]); assert_eq!(buckets[0].b3, 4);
        let (_, ordinary) = quantize_auxiliary(&w, None, 1, 4).unwrap();
        assert_eq!(ordinary[0].w1, vec![1;64]); assert_eq!(ordinary[0].b1, vec![1;16]);
    }
    #[test]
    fn packed_ft_export_folds_shared_rows_and_zero_fills_unused_columns() {
        use crate::sfnn2_threat::{PackedLayout, THREAT_ROWS};
        let layout = PackedLayout::new(4, 2, 1, 1, 1, true).unwrap();
        let mut weights = vec![0.0; layout.elements];
        weights[0] = 1.0 / 256.0;
        weights[layout.shared_piece_offset] = 2.0 / 256.0;
        weights[layout.threat_offset] = 3.0 / 256.0;
        weights[layout.shared_threat_offset] = 4.0 / 256.0;
        weights[layout.ek_offset] = -5.0 / 256.0;
        let mut bytes = Vec::new();
        write_packed_ft_rows(&mut bytes, layout, &weights).unwrap();
        assert_eq!(bytes.len(), (1 + THREAT_ROWS + 1) * 4);
        assert_eq!(&bytes[..4], &[3,0,0,0]);
        assert_eq!(&bytes[4..8], &[7,0,0,0]);
        let mut compact = Vec::new();
        write_packed_ft_rows_format(&mut compact, layout, &weights, true, true).unwrap();
        let mut expected = bytes[..4].to_vec();
        for row in bytes[4..4 + THREAT_ROWS * 4].chunks_exact(4) {
            expected.extend_from_slice(&[row[0], row[2]]);
        }
        expected.extend_from_slice(&bytes[4 + THREAT_ROWS * 4..]);
        assert_eq!(compact, expected);
        assert_eq!(&bytes[(1+THREAT_ROWS)*4..], &[(-5i8) as u8,0,0,0]);
        weights[0] = 1.0;
        assert!(write_packed_ft_rows(&mut Vec::new(), layout, &weights).is_err());
        let mut clipped = Vec::new();
        write_packed_ft_rows_impl(&mut clipped, layout, &weights, true).unwrap();
        assert_eq!(clipped[0], 127);
        assert_eq!(weights[0], 1.0);
        weights[0] = f32::NAN;
        assert!(write_packed_ft_rows_impl(&mut Vec::new(), layout, &weights, true).is_err());
    }
    #[test]
    fn packed_network_export_reads_as_existing_full_width_format() {
        use crate::sfnn2_threat::{PackedLayout, THREAT_ROWS};
        let layout = PackedLayout::new(4, 2, 1, 1, 1, true).unwrap();
        let mut weights = vec![0.0; layout.elements];
        weights[0] = 1.0/256.0;
        weights[layout.shared_piece_offset] = 2.0/256.0;
        weights[layout.threat_offset] = 3.0/256.0;
        weights[layout.shared_threat_offset] = 4.0/256.0;
        weights[layout.ek_offset] = -5.0/256.0;
        let bucket = Bucket { b1: vec![0;16], w1: vec![0;64], b2: vec![0;32],
            w2: vec![0;1024], b3: 7, w3: vec![0;96] };
        let mut bytes = Vec::new();
        write_packed_network(&mut bytes, ARCH, layout, &weights, &[1,2,3,4], &[bucket]).unwrap();
        let decoded = Network::read_layout(&bytes[..], ARCH, 1+THREAT_ROWS+1, 1, 4).unwrap();
        assert_eq!(decoded.ft_bias, vec![1,2,3,4]);
        assert_eq!(&decoded.ft_weights[..8], &[3,0,0,0,7,0,0,0]);
        assert_eq!(&decoded.ft_weights[(1+THREAT_ROWS)*4..], &[-5,0,0,0]);
        assert_eq!(decoded.buckets[0].b3, 7);
        let bad = Bucket { b1: vec![], w1: vec![0;64], b2: vec![0;32], w2: vec![0;1024], b3: 0, w3: vec![0;96] };
        let mut untouched = Vec::new();
        assert!(write_packed_network(&mut untouched, ARCH, layout, &weights, &[0;4], &[bad]).is_err());
        assert!(untouched.is_empty());
    }
    #[test]
    fn packed_float_network_export_quantizes_all_layers() {
        use crate::sfnn2_threat::{PackedLayout, THREAT_ROWS};
        let layout = PackedLayout::new(4, 2, 1, 0, 1, true).unwrap();
        let mut ft = vec![0.0;layout.elements];
        ft[0] = 1.0/256.0; ft[layout.shared_piece_offset] = 2.0/256.0;
        ft[layout.threat_offset] = 3.0/256.0; ft[layout.shared_threat_offset] = 4.0/256.0;
        let ft_bias = vec![1.0/256.0;4]; let l1 = vec![1.0/128.0;64]; let l1_bias = vec![0.0;16];
        let l2 = vec![0.0;1024]; let l2_bias = vec![0.0;32]; let output = vec![0.0;96]; let output_bias = vec![0.0];
        let shared_w = vec![2.0/128.0;64]; let shared_b = vec![0.0;16];
        let w = FloatWeights { ft:&ft, ft_bias:&ft_bias, l1:&l1, l1_bias:&l1_bias, l2:&l2,
            l2_bias:&l2_bias, output:&output, output_bias:&output_bias };
        let mut bytes = Vec::new();
        write_packed_network_from_float(&mut bytes, ARCH, layout, &w,
            Some(&SharedL1 { weights:&shared_w, bias:&shared_b }), 1).unwrap();
        let decoded = Network::read_layout(&bytes[..], ARCH, 1+THREAT_ROWS, 1, 4).unwrap();
        assert_eq!(decoded.ft_bias, vec![1;4]);
        assert_eq!(&decoded.ft_weights[..8], &[3,0,0,0,7,0,0,0]);
        assert_eq!(decoded.buckets[0].w1, vec![3;64]);
    }
    #[test]
    fn packed_fake_ft_matches_exported_integer_ft() {
        use crate::sfnn2_threat::{activate_ft, PackedLayout, THREAT_ROWS};
        let layout = PackedLayout::new(4,2,1,0,1,true).unwrap();
        let mut ft = vec![0.0;layout.elements];
        ft[..4].fill(0.125); ft[layout.shared_piece_offset..layout.shared_piece_offset+4].fill(0.125);
        ft[layout.threat_offset..layout.threat_offset+2].fill(0.125);
        ft[layout.shared_threat_offset..layout.shared_threat_offset+2].fill(0.125);
        let bias = vec![0.125;4]; let l1 = vec![0.0;64]; let l1_bias = vec![0.0;16];
        let l2 = vec![0.0;1024]; let l2_bias = vec![0.0;32]; let output = vec![0.0;96]; let output_bias = vec![0.0];
        let w = FloatWeights { ft:&ft, ft_bias:&bias, l1:&l1, l1_bias:&l1_bias, l2:&l2,
            l2_bias:&l2_bias, output:&output, output_bias:&output_bias };
        let mut bytes=Vec::new(); write_packed_network_from_float(&mut bytes,ARCH,layout,&w,None,1).unwrap();
        let net=Network::read_layout(&bytes[..],ARCH,1+THREAT_ROWS,1,4).unwrap();
        let mut a=[0.0;4]; let mut b=[0.0;4]; let mut activation=[0.0;4];
        layout.accumulate_features_mode(&ft,&bias,&[0,1],&mut a,true).unwrap();
        layout.accumulate_features_mode(&ft,&bias,&[0,-1],&mut b,true).unwrap();
        activate_ft(&a,&b,&mut activation,true).unwrap();
        let first=crate::sfnn2_reference::integer_ft(4,&net.ft_weights,&net.ft_bias,&[0,1]).unwrap();
        let second=crate::sfnn2_reference::integer_ft(4,&net.ft_weights,&net.ft_bias,&[0]).unwrap();
        let expected:Vec<f32>=first.into_iter().chain(second).map(|v| f32::from(v)/128.0).collect();
        assert_eq!(activation.as_slice(),expected);
    }
    #[test]
    fn variable_ft_width_roundtrips_factorized_weights() {
        for width in [1024, 1536, 2048, 2304] {
            let rows = 2; let stacks = 2;
            let mut ft = vec![0.0; (rows+1629)*width];
            ft[0] = 2.0/256.0; ft[rows*width] = 2.0/256.0;
            let ft_bias = vec![0.0; width];
            let l1 = vec![0.0; stacks*16*width]; let l1_bias = vec![0.0; stacks*16];
            let l2 = vec![0.0; stacks*1024]; let l2_bias = vec![0.0; stacks*32];
            let output = vec![0.0; stacks*96]; let output_bias = vec![0.0; stacks];
            let w = FloatWeights { ft: &ft, ft_bias: &ft_bias, l1: &l1, l1_bias: &l1_bias,
                l2: &l2, l2_bias: &l2_bias, output: &output, output_bias: &output_bias };
            let net = Network::from_float_layout(&w, Some(0.5), None, rows, stacks, rows, width).unwrap();
            assert_eq!(net.ft_weights[0], 3);
            let arch = format!("SFNNV20_HALFKAHM2_{width}_16_32_K3K3_PROGRESS8");
            let mut bytes = Vec::new();
            net.write_layout(&mut bytes, &arch, rows, stacks, width).unwrap();
            assert_eq!(Network::read_layout(&bytes[..], &arch, rows, stacks, width).unwrap(),net);
            let legacy = arch.replacen("SFNNV20_", "SFNN2_", 1);
            let mut old_bytes = Vec::new();
            net.write_layout(&mut old_bytes, &legacy, rows, stacks, width).unwrap();
            assert_eq!(Network::read_layout(&old_bytes[..], &arch, rows, stacks, width).unwrap(), net);
            assert!(Network::read_layout(&old_bytes[..], &arch.replace("K3K3", "K5K5"), rows, stacks, width).is_err());
        }
    }
    #[test]
    #[ignore = "allocates ~600 MiB for CYF format round-trip"]
    fn cyf_format_roundtrip_and_arch_isolation() {
        let bucket = || Bucket {
            b1: vec![0; 16],
            w1: vec![0; 16 * FT_WIDTH],
            b2: vec![0; 32],
            w2: vec![0; 1024],
            b3: 0,
            w3: vec![0; 96],
        };
        let mut net = CyfNetwork {
            inner: Network {
                ft_bias: vec![0; FT_WIDTH],
                ft_weights: vec![0; CYF_FT_ROWS * FT_WIDTH],
                buckets: (0..CYF_STACKS).map(|_| bucket()).collect(),
            },
        };
        for (row, value) in [(0, 1), (FT_ROWS - 1, 2), (FT_ROWS, 3), (290_024, 4), (290_025, 5), (CYF_FT_ROWS - 1, 6)] {
            net.inner.ft_weights[row * FT_WIDTH] = value;
        }
        net.inner.buckets[7].b3 = 123;
        let mut bytes = Vec::new();
        net.write(&mut bytes).unwrap();
        assert_eq!(bytes.len(), CYF_FILE_BYTES);
        assert!(Network::read(bytes.as_slice()).is_err());
        let loaded = CyfNetwork::read(bytes.as_slice()).unwrap();
        assert_eq!(loaded, net);
        bytes.push(0);
        assert!(CyfNetwork::read(bytes.as_slice()).is_err());
    }
    #[test]
    fn float_weights_convert_in_runner_order_and_validate() {
        let mut ft = vec![0.0; FT_ROWS * FT_WIDTH];
        ft[FT_WIDTH + 2] = -1.5 / 256.0;
        let ft_bias = vec![1.0; FT_WIDTH];
        let mut l1 = vec![0.0; STACKS * 16 * FT_WIDTH];
        l1[71 * 16 * FT_WIDTH + 5] = 3.0 / 128.0;
        let mut l1_bias = vec![0.0; STACKS * 16];
        l1_bias[71 * 16 + 14] = 1.0;
        l1_bias[71 * 16 + 15] = 0.5;
        let l2 = vec![0.0; STACKS * 1024];
        let l2_bias = vec![0.0; STACKS * 32];
        let mut output = vec![0.0; STACKS * 96];
        for (i, value) in [(14, 1.0), (15, 2.0), (30, 3.0), (31, 4.0)] {
            output[71 * 96 + i] = value / 128.0;
        }
        let mut output_bias = vec![0.0; STACKS];
        output_bias[71] = 5.0 / 16384.0;
        let w = FloatWeights {
            ft: &ft,
            ft_bias: &ft_bias,
            l1: &l1,
            l1_bias: &l1_bias,
            l2: &l2,
            l2_bias: &l2_bias,
            output: &output,
            output_bias: &output_bias,
        };
        let net = Network::from_float(&w).unwrap();
        assert_eq!(net.ft_weights[FT_WIDTH + 2], -2);
        assert_eq!(net.buckets[71].w1[5], 3);
        let b = &net.buckets[71];
        assert_eq!(
            crate::sfnn2_reference::integer_forward(
                &vec![0; FT_WIDTH],
                16,
                32,
                &b.w1,
                &b.b1,
                &b.w2,
                &b.b2,
                &b.w3,
                b.b3
            ),
            Some(9025)
        );
        let invalid_shape = FloatWeights { ft: &ft[..1], ..w };
        assert!(Network::from_float(&invalid_shape).is_err());
        let mut invalid_output = output.clone();
        invalid_output[0] = 1.0;
        let invalid_range = FloatWeights { output: &invalid_output, ..w };
        assert!(Network::from_float(&invalid_range).is_err());
        let mut factorized_ft = ft.clone();
        factorized_ft.resize((FT_ROWS + 1629) * FT_WIDTH, 0.0);
        factorized_ft[(FT_ROWS + 1) * FT_WIDTH + 2] = 1.0 / 256.0;
        let factorized = FloatWeights { ft: &factorized_ft, ..w };
        assert!(Network::from_factorized_float(&factorized, f32::NAN).is_err());
        assert!(Network::from_factorized_float(&factorized, -1.0).is_err());
        let mut shared_w = vec![0.0; 16 * FT_WIDTH];
        let mut shared_b = vec![0.0; 16];
        shared_w[5] = 1.0 / 128.0;
        shared_b[14] = 0.25;
        let shared = SharedL1 { weights: &shared_w, bias: &shared_b };
        let invalid_shared = SharedL1 { weights: &shared_w[..1], bias: &shared_b };
        assert!(Network::from_float_with_factorizers(&factorized, Some(0.5), Some(&invalid_shared)).is_err());
        let folded = Network::from_float_with_factorizers(&factorized, Some(0.5), Some(&shared)).unwrap();
        assert_eq!(folded.ft_weights[FT_WIDTH + 2], -1);
        assert_eq!(folded.ft_weights[1630 * FT_WIDTH + 2], 0); // 0.5 ties to even
        assert_eq!(folded.buckets[71].w1[5], 4);
        assert_eq!(folded.buckets[0].w1[5], 1);
        assert_eq!(folded.buckets[71].b1[14], 20480);
    }
    #[test]
    fn quantization_rounds_ties_even_and_rejects_overflow() {
        assert_eq!(quantize(0.5 / 256.0, 256.0, 127).unwrap(), 0);
        assert_eq!(quantize(1.5 / 256.0, 256.0, 127).unwrap(), 2);
        assert_eq!(quantize(-1.5 / 256.0, 256.0, 127).unwrap(), -2);
        assert_eq!(quantize(127.0 / 256.0, 256.0, 127).unwrap(), 127);
        assert!(quantize(-128.0 / 256.0, 256.0, 127).is_err());
        assert!(quantize(f32::NAN, 256.0, 127).is_err());
        assert!(quantize(1.0, 0.0, 127).is_err());
        assert!(quantize(2_147_483_648.0, 1.0, i32::MAX).is_err());
    }
    #[test]
    fn v1_fixture_roundtrip_and_reject_corruption() {
        let mut buckets = Vec::new();
        for _ in 0..STACKS {
            buckets.push(Bucket {
                b1: vec![0; 16],
                w1: vec![0; 16 * 1024],
                b2: vec![0; 32],
                w2: vec![0; 32 * 32],
                b3: 0,
                w3: vec![0; 96],
            });
        }
        let mut net = Network { ft_bias: vec![256; FT_WIDTH], ft_weights: vec![0; FT_ROWS * FT_WIDTH], buckets };
        for b in &mut net.buckets {
            b.b1[14] = 16384;
            b.b1[15] = 8192;
            b.b3 = 5;
            for (i, v) in [(14, 1), (15, 2), (30, 3), (31, 4)] {
                b.w3[i] = v;
            }
        }
        let mut bytes = Vec::new();
        net.write(&mut bytes).unwrap();
        assert_eq!(bytes.len(), FILE_BYTES);
        let restored = Network::read(bytes.as_slice()).unwrap();
        assert_eq!(restored, net);
        let ft = crate::sfnn2_reference::integer_ft(FT_WIDTH, &restored.ft_weights, &restored.ft_bias, &[]).unwrap();
        let input = [ft.as_slice(), ft.as_slice()].concat();
        for bucket in &restored.buckets {
            assert_eq!(
                crate::sfnn2_reference::integer_forward(
                    &input, 16, 32, &bucket.w1, &bucket.b1, &bucket.w2, &bucket.b2, &bucket.w3, bucket.b3
                ),
                Some(9025)
            );
        }
        bytes.push(0);
        assert!(Network::read(bytes.as_slice()).is_err());
        bytes.pop();
        bytes[0] ^= 1;
        assert!(Network::read(bytes.as_slice()).is_err());
        net.buckets[0].w1[0] = -128;
        let mut output = Vec::new();
        assert!(net.write(&mut output).is_err());
        assert!(output.is_empty());
    }
}
