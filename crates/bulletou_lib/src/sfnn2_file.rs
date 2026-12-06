//! SFNN2 1024-16-32 interchange format. The training path is not yet wired up.
use std::io::{self, Read, Write};

pub const VERSION: u32 = 0x3253_4659;
pub const NETWORK_HASH: u32 = 0x3253_4e4e;
pub const FT_HASH: u32 = 0x5f13_4ab8;
pub const ARCH: &str = "SFNN2_HALFKAHM2_1024_16_32_K3K3_PROGRESS8";
pub const FT_ROWS: usize = 73_305;
pub const FT_WIDTH: usize = 1024;
pub const STACKS: usize = 72;
pub const FILE_BYTES: usize = 76_341_113;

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

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// Stockfish-compatible round-to-nearest, ties-to-even and symmetric range.
/// `scale` must be the exact layer scale specified by the file format.
pub fn quantize(value: f32, scale: f32, max: i32) -> io::Result<i32> {
    if !value.is_finite() || !scale.is_finite() || scale <= 0.0 || max <= 0 {
        return Err(invalid("non-finite SFNN2 value or invalid quantization scale"));
    }
    let rounded = (value * scale).round_ties_even();
    if !rounded.is_finite() || f64::from(rounded).abs() > f64::from(max) {
        return Err(invalid("SFNN2 quantized value outside symmetric range"));
    }
    Ok(rounded as i32)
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
    fn validate(&self) -> io::Result<()> {
        if self.ft_bias.len() != FT_WIDTH || self.ft_weights.len() != FT_ROWS * FT_WIDTH || self.buckets.len() != STACKS
        {
            return Err(invalid("invalid SFNN2 FT or bucket shape"));
        }
        if self.ft_bias.contains(&i16::MIN) || self.ft_weights.contains(&i8::MIN) {
            return Err(invalid("SFNN2 FT value outside symmetric quantization range"));
        }
        for b in &self.buckets {
            if b.b1.len() != 16
                || b.w1.len() != 16 * 1024
                || b.b2.len() != 32
                || b.w2.len() != 32 * 32
                || b.w3.len() != 96
            {
                return Err(invalid("invalid SFNN2 dense bucket shape"));
            }
            if b.b1.contains(&i32::MIN)
                || b.b2.contains(&i32::MIN)
                || b.b3 == i32::MIN
                || b.w1.contains(&i8::MIN)
                || b.w2.contains(&i8::MIN)
                || b.w3.contains(&i8::MIN)
            {
                return Err(invalid("SFNN2 dense value outside symmetric quantization range"));
            }
        }
        Ok(())
    }

    /// Validates the complete network before writing any bytes.
    pub fn write(&self, mut w: impl Write) -> io::Result<()> {
        self.validate()?;
        put_u32(&mut w, VERSION)?;
        put_u32(&mut w, NETWORK_HASH)?;
        put_u32(&mut w, ARCH.len() as u32)?;
        w.write_all(ARCH.as_bytes())?;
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
    pub fn read(mut r: impl Read) -> io::Result<Self> {
        if get_u32(&mut r)? != VERSION || get_u32(&mut r)? != NETWORK_HASH || get_u32(&mut r)? != ARCH.len() as u32 {
            return Err(invalid("invalid SFNN2 header"));
        }
        let mut arch = vec![0u8; ARCH.len()];
        r.read_exact(&mut arch)?;
        if arch != ARCH.as_bytes() || get_u32(&mut r)? != FT_HASH {
            return Err(invalid("invalid SFNN2 architecture or FT hash"));
        }
        let mut ft_bias = Vec::with_capacity(FT_WIDTH);
        for _ in 0..FT_WIDTH {
            let mut bytes = [0u8; 2];
            r.read_exact(&mut bytes)?;
            ft_bias.push(i16::from_le_bytes(bytes));
        }
        let ft_weights = get_i8s(&mut r, FT_ROWS * FT_WIDTH)?;
        let mut buckets = Vec::with_capacity(STACKS);
        for _ in 0..STACKS {
            if get_u32(&mut r)? != NETWORK_HASH {
                return Err(invalid("invalid SFNN2 bucket hash"));
            }
            let b1 = get_i32s(&mut r, 16)?;
            let w1 = get_i8s(&mut r, 16 * 1024)?;
            let b2 = get_i32s(&mut r, 32)?;
            let w2 = get_i8s(&mut r, 32 * 32)?;
            let b3 = get_u32(&mut r)? as i32;
            let w3 = get_i8s(&mut r, 96)?;
            buckets.push(Bucket { b1, w1, b2, w2, b3, w3 });
        }
        let mut trailing = [0u8; 1];
        if r.read(&mut trailing)? != 0 {
            return Err(invalid("trailing SFNN2 bytes"));
        }
        let network = Self { ft_bias, ft_weights, buckets };
        network.validate()?;
        Ok(network)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
