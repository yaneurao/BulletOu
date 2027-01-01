//! Disk interchange for the isolated SFNN2 reference runner, not production resume.
use super::{RangerParamStateReadback, sfnn2_ft::Factorizer, sfnn2_runner::Snapshot};
use std::{
    fs::{self, OpenOptions},
    io::{self, BufReader, BufWriter, Read, Write},
    path::Path,
};

const MAGIC: &[u8; 8] = b"BOSF2S01";
const MAGIC_SHARED_L1: &[u8; 8] = b"BOSF2S02";
const MAGIC_FT: &[u8; 8] = b"BOSF2S03";
const MAGIC_FT_SHARED_L1: &[u8; 8] = b"BOSF2S04";
const MAGIC_PAIR_L1: &[u8; 8] = b"BOSF2S05";
const MAGIC_FT_PAIR_L1: &[u8; 8] = b"BOSF2S06";
// Packed FT uses the dense-only checkpoint with pair factorization and 64 L2 units.
const MAGIC_HAND_KING: &[u8; 8] = b"BOSF2S08";
const MAGIC_PAIR_L1_H2_64: &[u8; 8] = b"BOSF2S07";
// The SFNNv20 cursor includes a JSON manifest of all teacher shards.
// Keep the allocation bounded on read and use the same limit in packed frames.
pub const MAX_CURSOR: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub batch: usize,
    pub active: usize,
    pub rows: usize,
    pub width: usize,
    pub stacks: usize,
}

impl Shape {
    pub(crate) fn lengths(self) -> io::Result<[usize; 8]> {
        if self.batch == 0
            || self.batch > 16_777_216
            || self.active == 0
            || self.active > 4096
            || self.rows == 0
            || self.rows > 1_000_000
            || self.width == 0
            || self.width > 4096
            || self.width % 2 != 0
            || self.stacks == 0
            || self.stacks > 4096
        {
            return Err(invalid("invalid SFNNv20 checkpoint shape"));
        }
        Ok([
            self.rows * self.width,
            self.width,
            self.stacks * 16 * self.width,
            self.stacks * 16,
            self.stacks * 32 * 32,
            self.stacks * 32,
            self.stacks * 96,
            self.stacks,
        ])
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Checkpoint {
    pub shape: Shape,
    pub epoch: u64,
    pub superbatch: u64,
    pub optimizer_step: u64,
    /// Exact opaque cursor bytes; its interpretation belongs to the teacher loader.
    pub teacher_cursor: Vec<u8>,
    pub snapshot: Snapshot,
}

fn invalid(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}
fn put_u64(w: &mut impl Write, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn get_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn put_floats(w: &mut impl Write, values: &[f32]) -> io::Result<()> {
    let mut bytes = [0u8; 16384];
    for chunk in values.chunks(bytes.len() / 4) {
        for (i, v) in chunk.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        w.write_all(&bytes[..chunk.len() * 4])?;
    }
    Ok(())
}
fn get_floats(r: &mut impl Read, n: usize) -> io::Result<Vec<f32>> {
    let mut out = Vec::with_capacity(n);
    let mut bytes = [0u8; 16384];
    while out.len() < n {
        let count = (n - out.len()).min(bytes.len() / 4);
        r.read_exact(&mut bytes[..count * 4])?;
        for v in bytes[..count * 4].chunks_exact(4) {
            out.push(f32::from_le_bytes([v[0], v[1], v[2], v[3]]));
        }
    }
    Ok(out)
}

impl Checkpoint {
    // Stable FNV-style checksum over metadata and the exact f32 bit patterns.
    // Detects accidental corruption; this is not an authentication mechanism.
    fn checksum(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            h = (h ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        };
        for v in [
            self.shape.batch as u64,
            self.shape.active as u64,
            self.shape.rows as u64,
            self.shape.width as u64,
            self.shape.stacks as u64,
            self.epoch,
            self.superbatch,
            self.optimizer_step,
            self.teacher_cursor.len() as u64,
        ] {
            mix(v);
        }
        for &v in &self.teacher_cursor {
            mix(u64::from(v));
        }
        if let Some(f) = self.snapshot.ft_factorizer {
            mix(f.base as u64);
            mix(f.virtual_rows as u64);
            mix(u64::from(f.alpha.to_bits()));
        }
        for i in 0..self.snapshot.weights.len() {
            let o = &self.snapshot.optimizer[i];
            for values in [&self.snapshot.weights[i], &o.momentum, &o.velocity, &o.slow_params] {
                for v in values {
                    mix(u64::from(v.to_bits()));
                }
            }
        }
        h
    }
    pub(crate) fn validate(&self) -> io::Result<()> {
        let mut lengths = self.shape.lengths()?.to_vec();
        if self.snapshot.weights.get(5).is_some_and(|b| b.len() == self.shape.stacks * 64) {
            if self.snapshot.weights.len() != 12 || self.snapshot.ft_factorizer.is_some() {
                return Err(invalid("unsupported SFNNv20 64-unit checkpoint layout"));
            }
            lengths[4] = self.shape.stacks * 32 * 64;
            lengths[5] = self.shape.stacks * 64;
            lengths[6] = self.shape.stacks * 160;
        }
        if matches!(self.snapshot.weights.len(), 10 | 12) && self.snapshot.optimizer.len() == self.snapshot.weights.len() {
            lengths.extend([16 * self.shape.width, 16]);
        }
        if self.snapshot.weights.len() == 12 {
            let axes = self.snapshot.weights[11].len()/16;
            if crate::sfnn2_dense::pair_axes(self.shape.stacks) != Some(axes)
                && !(self.snapshot.weights[5].len() == self.shape.stacks*64
                    && crate::sfnn2_dense::is_hand_king(self.shape.stacks,axes)) {
                return Err(invalid("invalid SFNNv20 pair layout"));
            }
            lengths.extend([axes * 16 * self.shape.width, axes * 16]);
        }
        // Epoch zero is the production scheduler's independent warmup epoch.
        if self.teacher_cursor.len() > MAX_CURSOR {
            return Err(invalid("checkpoint cursor too large"));
        }
        if self.superbatch == 0
            || self.optimizer_step == 0
            || !matches!(self.snapshot.weights.len(), 8 | 10 | 12)
            || self.snapshot.optimizer.len() != self.snapshot.weights.len()
        {
            return Err(invalid("invalid SFNNv20 checkpoint metadata"));
        }
        if self.snapshot.ft_factorizer.is_some_and(|f| {
            f.base == 0
                || f.virtual_rows == 0
                || f.base.checked_add(f.virtual_rows) != Some(self.shape.rows)
                || !f.alpha.is_finite()
                || f.alpha < 0.0
        }) {
            return Err(invalid("invalid SFNNv20 checkpoint FT factorizer"));
        }
        for (i, &n) in lengths.iter().enumerate() {
            let o = &self.snapshot.optimizer[i];
            let w = &self.snapshot.weights[i];
            if w.len() != n
                || o.momentum.len() != n
                || o.velocity.len() != n
                || o.slow_params.len() != n
                || w.iter().chain(&o.momentum).chain(&o.velocity).chain(&o.slow_params).any(|v| !v.is_finite())
            {
                return Err(invalid("invalid SFNNv20 checkpoint tensor"));
            }
        }
        Ok(())
    }

    pub(crate) fn write_to(&self, mut w: impl Write) -> io::Result<()> {
        self.validate()?;
        let magic = match (self.snapshot.ft_factorizer.is_some(), self.snapshot.weights.len()) {
            (false, 8) => MAGIC,
            (false, 10) => MAGIC_SHARED_L1,
            (true, 8) => MAGIC_FT,
            (true, 10) => MAGIC_FT_SHARED_L1,
            (false, 12) if crate::sfnn2_dense::is_hand_king(self.shape.stacks,self.snapshot.weights[11].len()/16) => MAGIC_HAND_KING,
            (false, 12) if self.snapshot.weights[5].len() == self.shape.stacks * 64 => MAGIC_PAIR_L1_H2_64,
            (false, 12) => MAGIC_PAIR_L1,
            (true, 12) => MAGIC_FT_PAIR_L1,
            _ => return Err(invalid("invalid SFNNv20 group count")),
        };
        w.write_all(magic)?;
        for v in [self.shape.batch, self.shape.active, self.shape.rows, self.shape.width, self.shape.stacks] {
            put_u64(&mut w, v as u64)?;
        }
        if magic == MAGIC_HAND_KING { put_u64(&mut w, (self.snapshot.weights[11].len()/16) as u64)?; }
        for v in [self.epoch, self.superbatch, self.optimizer_step, self.teacher_cursor.len() as u64] {
            put_u64(&mut w, v)?;
        }
        w.write_all(&self.teacher_cursor)?;
        if let Some(f) = self.snapshot.ft_factorizer {
            put_u64(&mut w, f.base as u64)?;
            put_u64(&mut w, f.virtual_rows as u64)?;
            put_u64(&mut w, u64::from(f.alpha.to_bits()))?;
        }
        for i in 0..self.snapshot.weights.len() {
            let o = &self.snapshot.optimizer[i];
            for values in [&self.snapshot.weights[i], &o.momentum, &o.velocity, &o.slow_params] {
                put_floats(&mut w, values)?;
            }
        }
        put_u64(&mut w, self.checksum())?;
        Ok(())
    }

    pub fn read_from(mut r: impl Read) -> io::Result<Self> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if ![MAGIC, MAGIC_SHARED_L1, MAGIC_FT, MAGIC_FT_SHARED_L1, MAGIC_PAIR_L1, MAGIC_FT_PAIR_L1, MAGIC_PAIR_L1_H2_64, MAGIC_HAND_KING].contains(&&magic) {
            return Err(invalid("invalid SFNNv20 checkpoint magic"));
        }
        let mut dim = || -> io::Result<usize> {
            usize::try_from(get_u64(&mut r)?).map_err(|_| invalid("checkpoint dimension overflow"))
        };
        let shape = Shape { batch: dim()?, active: dim()?, rows: dim()?, width: dim()?, stacks: dim()? };
        let mut lengths = shape.lengths()?.to_vec();
        if &magic == MAGIC_PAIR_L1_H2_64 || &magic == MAGIC_HAND_KING {
            lengths[4] = shape.stacks * 32 * 64;
            lengths[5] = shape.stacks * 64;
            lengths[6] = shape.stacks * 160;
        }
        if &magic == MAGIC_SHARED_L1 || &magic == MAGIC_FT_SHARED_L1 || &magic == MAGIC_PAIR_L1 || &magic == MAGIC_FT_PAIR_L1 || &magic == MAGIC_PAIR_L1_H2_64 || &magic == MAGIC_HAND_KING {
            lengths.extend([16 * shape.width, 16]);
        }
        if &magic == MAGIC_PAIR_L1 || &magic == MAGIC_FT_PAIR_L1 || &magic == MAGIC_PAIR_L1_H2_64 || &magic == MAGIC_HAND_KING {
            let axes = if &magic == MAGIC_HAND_KING {
                let axes = dim()?;
                if !crate::sfnn2_dense::is_hand_king(shape.stacks,axes) { return Err(invalid("invalid hand king axes")); }
                axes
            } else { crate::sfnn2_dense::pair_axes(shape.stacks).ok_or_else(|| invalid("invalid SFNNv20 pair layout"))? };
            lengths.extend([axes * 16 * shape.width, axes * 16]);
        }
        let epoch = get_u64(&mut r)?;
        let superbatch = get_u64(&mut r)?;
        let optimizer_step = get_u64(&mut r)?;
        let cursor_len = usize::try_from(get_u64(&mut r)?).map_err(|_| invalid("checkpoint cursor length overflow"))?;
        if cursor_len > MAX_CURSOR {
            return Err(invalid("checkpoint cursor too large"));
        }
        let mut teacher_cursor = vec![0; cursor_len];
        r.read_exact(&mut teacher_cursor)?;
        let ft_factorizer = if &magic == MAGIC_FT || &magic == MAGIC_FT_SHARED_L1 || &magic == MAGIC_FT_PAIR_L1 {
            let base = usize::try_from(get_u64(&mut r)?).map_err(|_| invalid("FT factorizer base overflow"))?;
            let virtual_rows = usize::try_from(get_u64(&mut r)?).map_err(|_| invalid("FT factorizer rows overflow"))?;
            let bits = u32::try_from(get_u64(&mut r)?).map_err(|_| invalid("FT factorizer coefficient overflow"))?;
            Some(Factorizer { base, virtual_rows, alpha: f32::from_bits(bits) })
        } else {
            None
        };
        let mut weights = Vec::with_capacity(lengths.len());
        let mut optimizer = Vec::with_capacity(lengths.len());
        for n in lengths {
            weights.push(get_floats(&mut r, n)?);
            optimizer.push(RangerParamStateReadback {
                momentum: get_floats(&mut r, n)?,
                velocity: get_floats(&mut r, n)?,
                slow_params: get_floats(&mut r, n)?,
            });
        }
        let saved_checksum = get_u64(&mut r)?;
        let mut trailing = [0];
        if r.read(&mut trailing)? != 0 {
            return Err(invalid("trailing SFNNv20 checkpoint bytes"));
        }
        let state = Self {
            shape,
            epoch,
            superbatch,
            optimizer_step,
            teacher_cursor,
            snapshot: Snapshot { weights, optimizer, ft_factorizer },
        };
        state.validate()?;
        if state.checksum() != saved_checksum {
            return Err(invalid("SFNNv20 checkpoint checksum mismatch"));
        }
        Ok(state)
    }

    /// Writes a fresh checkpoint transactionally. Never replaces an existing file.
    pub fn save_new(&self, path: &Path) -> io::Result<()> {
        self.validate()?;
        let filename = path.file_name().ok_or_else(|| invalid("invalid checkpoint filename"))?;
        let mut partial = filename.to_os_string();
        partial.push(".partial");
        let temp = path.with_file_name(partial);
        let file = OpenOptions::new().write(true).create_new(true).open(&temp)?;
        let result = (|| {
            let mut writer = BufWriter::new(file);
            self.write_to(&mut writer)?;
            writer.flush()?;
            writer.get_ref().sync_all()?;
            drop(writer);
            // hard_link fails if path exists, even on platforms where rename replaces it.
            fs::hard_link(&temp, path)
        })();
        let cleanup = fs::remove_file(&temp);
        match (result, cleanup) {
            (Err(e), _) => Err(e),
            (Ok(()), Err(e)) => Err(e),
            (Ok(()), Ok(())) => Ok(()),
        }
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        Self::read_from(BufReader::new(fs::File::open(path)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k4_pair_h2_64_checkpoint_roundtrips_and_rejects_corruption() {
        let shape = Shape { batch: 2, active: 3, rows: 1, width: 4, stacks: 16 };
        let mut lengths = shape.lengths().unwrap().to_vec();
        lengths[4] = 16*32*64; lengths[5] = 16*64; lengths[6] = 16*160;
        lengths.extend([16*4, 16, 8*16*4, 8*16]);
        let weights = lengths.iter().map(|&n| vec![0.25; n]).collect::<Vec<_>>();
        let optimizer = lengths.iter().map(|&n| RangerParamStateReadback {
            momentum: vec![0.5; n], velocity: vec![0.125; n], slow_params: vec![0.25; n],
        }).collect();
        let checkpoint = Checkpoint { shape, epoch: 1, superbatch: 2, optimizer_step: 3,
            teacher_cursor: vec![1,2], snapshot: Snapshot { weights, optimizer, ft_factorizer: None } };
        let mut data = Vec::new();
        checkpoint.write_to(&mut data).unwrap();
        assert_eq!(&data[..8], MAGIC_PAIR_L1_H2_64);
        assert_eq!(Checkpoint::read_from(data.as_slice()).unwrap(), checkpoint);
        let n = data.len(); data[n-9] ^= 1;
        assert!(Checkpoint::read_from(data.as_slice()).is_err());
        assert!(Checkpoint::read_from(&data[..n-1]).is_err());
    }

    #[test]
    fn k5_pair_checkpoint_roundtrips() {
        let shape = Shape { batch: 1, active: 1, rows: 1, width: 2, stacks: 200 };
        let mut lengths = shape.lengths().unwrap().to_vec();
        lengths.extend([16 * shape.width, 16, 218 * 16 * shape.width, 218 * 16]);
        let weights = lengths.iter().map(|&n| vec![0.25; n]).collect::<Vec<_>>();
        let optimizer = lengths.iter().map(|&n| RangerParamStateReadback {
            momentum: vec![0.5; n], velocity: vec![0.125; n], slow_params: vec![0.25; n],
        }).collect();
        let checkpoint = Checkpoint { shape, epoch: 1, superbatch: 1, optimizer_step: 1,
            teacher_cursor: vec![1], snapshot: Snapshot { weights, optimizer, ft_factorizer: None } };
        let mut data = Vec::new();
        checkpoint.write_to(&mut data).unwrap();
        assert_eq!(Checkpoint::read_from(data.as_slice()).unwrap(), checkpoint);
    }

    #[test]
    fn warmup_epoch_zero_checkpoint_roundtrips_and_rejects_invalid_progress() {
        let shape = Shape { batch: 1, active: 1, rows: 1, width: 2, stacks: 1 };
        let lengths = shape.lengths().unwrap();
        let weights = lengths.iter().map(|&n| vec![0.25; n]).collect::<Vec<_>>();
        let optimizer = lengths.iter().map(|&n| RangerParamStateReadback {
            momentum: vec![0.5; n], velocity: vec![0.125; n], slow_params: vec![0.25; n],
        }).collect();
        let mut checkpoint = Checkpoint {
            shape, epoch: 0, superbatch: 3, optimizer_step: 7,
            teacher_cursor: vec![1, 2, 3],
            snapshot: Snapshot { weights, optimizer, ft_factorizer: None },
        };
        let mut data = Vec::new();
        checkpoint.write_to(&mut data).unwrap();
        assert_eq!(Checkpoint::read_from(data.as_slice()).unwrap(), checkpoint);
        checkpoint.teacher_cursor.resize(MAX_CURSOR + 1, 0);
        assert!(checkpoint.write_to(Vec::new()).is_err());
        checkpoint.teacher_cursor.truncate(3);
        checkpoint.superbatch = 0;
        assert!(checkpoint.write_to(Vec::new()).is_err());
        checkpoint.superbatch = 3;
        checkpoint.optimizer_step = 0;
        assert!(checkpoint.write_to(Vec::new()).is_err());
    }
}
