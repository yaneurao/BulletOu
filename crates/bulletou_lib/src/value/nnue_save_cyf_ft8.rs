//! FT8 CYF header and feature-transformer serialization.
//!
//! This writes the prefix of the engine format; SFNN stack parameters must
//! follow separately. The caller supplies already folded effective weights.
use std::io::{self, Write};
use crate::game::inputs::CYF_INPUTS;

pub const FT8_ARCH: &str = "SFNN_FT8_HALFKAHM2_CYF_THREATFULL_NEE_EK_1024_15_64_PROGRESS8";
pub const FT8_WIDTH: usize = 1024;
const VERSION: u32 = 0x3854_4659;
const NETWORK_HASH: u32 = 0x3c20_3b32;
const FT_HASH: u32 = 0x5f13_4ab8;

fn quantise(value: f32, low: f64, high: f64) -> i32 {
    (f64::from(value) * 127.0).round().clamp(low, high) as i32
}

fn write_header<W: Write>(out: &mut W) -> io::Result<()> {
    out.write_all(&VERSION.to_le_bytes())?;
    out.write_all(&NETWORK_HASH.to_le_bytes())?;
    out.write_all(&(FT8_ARCH.len() as u32).to_le_bytes())?;
    out.write_all(FT8_ARCH.as_bytes())?;
    out.write_all(&FT_HASH.to_le_bytes())
}

fn write_bias<W: Write>(out: &mut W, values: &[f32]) -> io::Result<()> {
    for &v in values {
        let q = quantise(v, i16::MIN as f64, i16::MAX as f64) as i16;
        out.write_all(&q.to_le_bytes())?;
    }
    Ok(())
}

fn write_weights<W: Write>(out: &mut W, values: &[f32]) -> io::Result<()> {
    let mut bytes = [0u8; 65536];
    for chunk in values.chunks(bytes.len()) {
        for (dst, &v) in bytes.iter_mut().zip(chunk) {
            *dst = (quantise(v, i8::MIN as f64, i8::MAX as f64) as i8) as u8;
        }
        out.write_all(&bytes[..chunk.len()])?;
    }
    Ok(())
}

/// Write the FT8 header, i16 biases, and row-major i8 FT weights.
///
/// This writes neither SFNN stacks nor progress.bin. It rejects invalid
/// lengths and non-finite inputs before touching the writer.
pub fn write_ft8_transformer_prefix<W: Write>(mut out: W, bias: &[f32], weights: &[f32]) -> io::Result<()> {
    let expected = CYF_INPUTS * FT8_WIDTH;
    if bias.len() != FT8_WIDTH || weights.len() != expected {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,
            format!("FT8 expected {FT8_WIDTH} biases and {expected} weights, got {} and {}", bias.len(), weights.len())));
    }
    if bias.iter().chain(weights).any(|x| !x.is_finite()) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "FT8 weights must be finite"));
    }
    write_header(&mut out)?;
    write_bias(&mut out, bias)?;
    write_weights(&mut out, weights)
}

/// Folded output-major SFNN parameters in bucket-major order. L2 rows have
/// logical width 30; the file representation pads each row to width 32.
pub struct Ft8Stacks<'a> {
    pub l1_weights: &'a [f32], pub l1_biases: &'a [f32],
    pub l2_weights: &'a [f32], pub l2_biases: &'a [f32],
    pub l3_weights: &'a [f32], pub l3_biases: &'a [f32],
}

fn q_scaled(v: f32, scale: f64, low: f64, high: f64) -> i32 {
    (f64::from(v) * scale).round().clamp(low, high) as i32
}

/// Write a complete 8-bucket nn.bin. All factorizer terms must already be
/// folded into the supplied weights; progress.bin is a separate file.
pub fn write_ft8_model<W: Write>(mut out: W, ft_bias: &[f32], ft_weights: &[f32], stacks: &Ft8Stacks<'_>) -> io::Result<()> {
    let tensors = [
        ("l1_weights", stacks.l1_weights, 8 * 16 * 1024), ("l1_biases", stacks.l1_biases, 8 * 16),
        ("l2_weights", stacks.l2_weights, 8 * 64 * 30), ("l2_biases", stacks.l2_biases, 8 * 64),
        ("l3_weights", stacks.l3_weights, 8 * 64), ("l3_biases", stacks.l3_biases, 8),
    ];
    for (name, values, expected) in tensors {
        if values.len() != expected || values.iter().any(|v| !v.is_finite()) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("invalid FT8 {name}: expected {expected} finite values, got {}", values.len())));
        }
    }
    write_ft8_transformer_prefix(&mut out, ft_bias, ft_weights)?;
    write_stacks(&mut out, stacks)
}

fn write_stacks<W: Write>(mut out: W, stacks: &Ft8Stacks<'_>) -> io::Result<()> {
    for stack in 0..8 {
        out.write_all(&0x6333_718au32.to_le_bytes())?;
        for &b in &stacks.l1_biases[stack * 16..(stack + 1) * 16] {
            out.write_all(&q_scaled(b, 8128.0, i32::MIN as f64, i32::MAX as f64).to_le_bytes())?;
        }
        for &w in &stacks.l1_weights[stack * 16 * 1024..(stack + 1) * 16 * 1024] {
            out.write_all(&[(q_scaled(w, 64.0, -128.0, 127.0) as i8) as u8])?;
        }
        for &b in &stacks.l2_biases[stack * 64..(stack + 1) * 64] {
            out.write_all(&q_scaled(b, 8128.0, i32::MIN as f64, i32::MAX as f64).to_le_bytes())?;
        }
        for row in 0..64 {
            let start = (stack * 64 + row) * 30;
            for &w in &stacks.l2_weights[start..start + 30] {
                out.write_all(&[(q_scaled(w, 64.0, -128.0, 127.0) as i8) as u8])?;
            }
            out.write_all(&[0, 0])?;
        }
        out.write_all(&q_scaled(stacks.l3_biases[stack], 8128.0, i32::MIN as f64, i32::MAX as f64).to_le_bytes())?;
        for &w in &stacks.l3_weights[stack * 64..(stack + 1) * 64] {
            out.write_all(&[(q_scaled(w, 64.0, -128.0, 127.0) as i8) as u8])?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn header_rounding_and_saturation_match_ft8_format() {
        let mut header = Vec::new(); write_header(&mut header).unwrap();
        assert_eq!(&header[..4], &VERSION.to_le_bytes());
        assert_eq!(&header[4..8], &NETWORK_HASH.to_le_bytes());
        assert_eq!(&header[8..12], &(FT8_ARCH.len() as u32).to_le_bytes());
        assert_eq!(&header[12..12 + FT8_ARCH.len()], FT8_ARCH.as_bytes());
        assert_eq!(&header[12 + FT8_ARCH.len()..], &FT_HASH.to_le_bytes());
        let values = [-1.0, -0.5, 0.0, 0.5, 1.0, 10.0];
        let mut bytes = Vec::new(); write_weights(&mut bytes, &values).unwrap();
        assert_eq!(bytes, [129, 192, 0, 64, 127, 127]);
        bytes.clear(); write_bias(&mut bytes, &values).unwrap();
        let decoded: Vec<i16> = bytes.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!(decoded, [-127, -64, 0, 64, 127, 1270]);
    }
    #[test]
    fn bad_shapes_do_not_write() {
        let mut bytes = Vec::new();
        assert!(write_ft8_transformer_prefix(&mut bytes, &[], &[]).is_err());
        assert!(bytes.is_empty());
    }

    #[test]
    fn dense_stacks_follow_layout_and_zero_padding() {
        let (mut l1w, mut l1b) = (vec![0.0; 8 * 16 * 1024], vec![0.0; 8 * 16]);
        let (mut l2w, mut l2b) = (vec![0.0; 8 * 64 * 30], vec![0.0; 8 * 64]);
        let (mut l3w, mut l3b) = (vec![0.0; 8 * 64], vec![0.0; 8]);
        l1w[0] = -0.5; l1b[0] = 0.5; l2w[29] = 0.5; l2b[0] = -0.5; l3w[0] = -0.5; l3b[0] = 0.5;
        let stacks = Ft8Stacks { l1_weights: &l1w, l1_biases: &l1b, l2_weights: &l2w, l2_biases: &l2b, l3_weights: &l3w, l3_biases: &l3b };
        let mut out = Vec::new(); write_stacks(&mut out, &stacks).unwrap();
        assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 0x6333_718a);
        assert_eq!(i32::from_le_bytes(out[4..8].try_into().unwrap()), 4064);
        let l1w_start = 4 + 16 * 4;
        assert_eq!(out[l1w_start] as i8, -32);
        let l2b_start = l1w_start + 16 * 1024;
        assert_eq!(i32::from_le_bytes(out[l2b_start..l2b_start + 4].try_into().unwrap()), -4064);
        let l2w_start = l2b_start + 64 * 4;
        assert_eq!(out[l2w_start + 29], 32);
        assert_eq!(&out[l2w_start + 30..l2w_start + 32], &[0, 0]);
        let l3b_start = l2w_start + 64 * 32;
        assert_eq!(i32::from_le_bytes(out[l3b_start..l3b_start + 4].try_into().unwrap()), 4064);
        assert_eq!(out[l3b_start + 4] as i8, -32);
        assert_eq!(out.len(), 8 * (4 + 16 * 4 + 16 * 1024 + 64 * 4 + 64 * 32 + 4 + 64));
    }

    #[test]
    #[ignore = "requires BULLETOU_CYF_REFERENCE pointing to an engine-generated zero nn.bin and 1.2 GiB RAM"]
    fn prefix_matches_engine_generated_zero_model() {
        use std::io::Read;
        struct Compare<R>(R);
        impl<R: Read> Write for Compare<R> {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                let mut reference = vec![0; bytes.len()];
                self.0.read_exact(&mut reference)?;
                if reference != bytes { return Err(io::Error::new(io::ErrorKind::InvalidData, "FT8 prefix differs")); }
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> { Ok(()) }
        }
        let path = std::env::var_os("BULLETOU_CYF_REFERENCE").expect("BULLETOU_CYF_REFERENCE");
        let file = std::fs::File::open(path).unwrap();
        let mut reader = std::io::BufReader::new(file);
        let weights = vec![0.0; CYF_INPUTS * FT8_WIDTH];
        write_ft8_transformer_prefix(Compare(&mut reader), &vec![0.0; FT8_WIDTH], &weights).unwrap();
        let mut hash = [0u8; 4];
        reader.read_exact(&mut hash).unwrap();
        assert_eq!(u32::from_le_bytes(hash), 0x6333_718a);
    }

    #[test]
    #[ignore = "requires BULLETOU_CYF_RANDOM_REFERENCE and approximately 1.5 GiB RAM"]
    fn prefix_roundtrips_engine_generated_nonzero_model() {
        use std::io::{Read, Seek, SeekFrom};
        struct Compare<R>(R);
        impl<R: Read> Write for Compare<R> {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                let mut reference = vec![0; bytes.len()];
                self.0.read_exact(&mut reference)?;
                if reference != bytes { return Err(io::Error::new(io::ErrorKind::InvalidData, "FT8 prefix differs")); }
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> { Ok(()) }
        }
        let path = std::env::var_os("BULLETOU_CYF_RANDOM_REFERENCE").expect("BULLETOU_CYF_RANDOM_REFERENCE");
        let mut reference = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        reference.seek(SeekFrom::Start((12 + FT8_ARCH.len() + 4) as u64)).unwrap();
        let mut bias_bytes = vec![0u8; FT8_WIDTH * 2];
        reference.read_exact(&mut bias_bytes).unwrap();
        let bias: Vec<f32> = bias_bytes.chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 127.0).collect();
        let mut bytes = vec![0u8; CYF_INPUTS * FT8_WIDTH];
        reference.read_exact(&mut bytes).unwrap();
        let weights: Vec<f32> = bytes.into_iter().map(|b| (b as i8) as f32 / 127.0).collect();
        reference.seek(SeekFrom::Start(0)).unwrap();
        write_ft8_transformer_prefix(Compare(&mut reference), &bias, &weights).unwrap();
        let mut hash = [0u8; 4]; reference.read_exact(&mut hash).unwrap();
        assert_eq!(u32::from_le_bytes(hash), 0x6333_718a);
    }

    #[test]
    #[ignore = "requires BULLETOU_CYF_REFERENCE and approximately 1.2 GiB RAM"]
    fn complete_zero_model_matches_engine_generator() {
        use std::io::Read;
        struct Compare<R>(R);
        impl<R: Read> Write for Compare<R> {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                let mut reference = vec![0; bytes.len()]; self.0.read_exact(&mut reference)?;
                if reference != bytes { return Err(io::Error::new(io::ErrorKind::InvalidData, "model differs")); }
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> { Ok(()) }
        }
        let path = std::env::var_os("BULLETOU_CYF_REFERENCE").expect("BULLETOU_CYF_REFERENCE");
        let mut reader = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let ft = vec![0.0; CYF_INPUTS * FT8_WIDTH];
        let (l1w, l1b) = (vec![0.0; 8 * 16 * 1024], vec![0.0; 8 * 16]);
        let (l2w, l2b) = (vec![0.0; 8 * 64 * 30], vec![0.0; 8 * 64]);
        let (l3w, l3b) = (vec![0.0; 8 * 64], vec![0.0; 8]);
        let stacks = Ft8Stacks { l1_weights: &l1w, l1_biases: &l1b, l2_weights: &l2w, l2_biases: &l2b, l3_weights: &l3w, l3_biases: &l3b };
        write_ft8_model(Compare(&mut reader), &vec![0.0; FT8_WIDTH], &ft, &stacks).unwrap();
        let mut tail = [0; 1]; assert_eq!(reader.read(&mut tail).unwrap(), 0);
    }
}
