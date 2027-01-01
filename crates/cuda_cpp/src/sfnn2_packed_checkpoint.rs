//! Combined reference checkpoint for dense layers and packed Threat FT.
//! Not yet wired into the production trainer or its checkpoint directory.
use crate::{sfnn2_checkpoint::{Checkpoint, Shape}, sfnn2_threat::PackedFtSnapshot,
    sfnn2_threat_checkpoint};
use std::{fs::{self, File, OpenOptions}, io::{self, BufWriter, Read, Seek, SeekFrom, Write}, path::Path};

const MAGIC: &[u8; 8] = b"BOPACK01";
const HEADER: u64 = 24;

fn invalid(s: &str) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, s) }
fn number(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0; 8]; r.read_exact(&mut b)?; Ok(u64::from_le_bytes(b))
}

/// Read and validate the packed layout before allocating checkpoint tensors.
pub fn peek_ft_shape(path: &Path) -> io::Result<crate::sfnn2_threat::PackedFtShape> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    let mut magic = [0; 8]; file.read_exact(&mut magic)?;
    if &magic != MAGIC { return Err(invalid("invalid packed checkpoint magic")); }
    let dense_len = number(&mut file)?;
    let ft_len = number(&mut file)?;
    if HEADER.checked_add(dense_len).and_then(|n| n.checked_add(ft_len)) != Some(size) {
        return Err(invalid("packed checkpoint length mismatch"));
    }
    validate_dense_frame(&mut file, dense_len)?;
    file.seek(SeekFrom::Start(HEADER + dense_len))?;
    file.read_exact(&mut magic)?;
    if &magic != b"BOPTFT01" { return Err(invalid("invalid packed FT frame magic")); }
    let mut fields = [0u64; 9];
    for field in &mut fields { *field = number(&mut file)?; }
    let dim = |i| usize::try_from(fields[i]).map_err(|_| invalid("packed FT dimension overflow"));
    let flag = |i| match fields[i] { 0 => Ok(false), 1 => Ok(true), _ => Err(invalid("invalid packed FT flag")) };
    let shape = crate::sfnn2_threat::PackedFtShape { batch: dim(0)?, active: dim(1)?, width: dim(2)?,
        threat_width: dim(3)?, piece_rows: dim(4)?, ek_rows: dim(5)?, shared_piece_rows: dim(6)?,
        threat_factorizer: fields[7] == 2 || flag(7)?, threat_square_factorize: fields[7] == 2, fake_quant: flag(8)? };
    let n = shape.weight_elements().map_err(|_| invalid("invalid packed FT shape"))?;
    if sfnn2_threat_checkpoint::file_size(n, shape.width)? != ft_len {
        return Err(invalid("packed FT frame length mismatch"));
    }
    Ok(shape)
}

/// The dense checkpoint uses an all-zero, one-row FT placeholder. The actual
/// FT, including its bias and optimizer, lives exclusively in `ft`.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedCheckpoint { pub dense: Checkpoint, pub ft: PackedFtSnapshot }

impl PackedCheckpoint {
    pub(crate) fn validate(&self) -> io::Result<()> {
        self.ft.validate().map_err(|_| invalid("invalid packed FT state"))?;
        let d = &self.dense;
        d.validate()?;
        let s = self.ft.shape;
        if d.shape.rows != 1 || d.shape.batch != s.batch || d.shape.active != s.active ||
            d.shape.width != s.width || d.optimizer_step != self.ft.optimizer_step ||
            d.snapshot.ft_factorizer.is_some() || !matches!(d.snapshot.weights.len(), 10 | 12) ||
            d.snapshot.optimizer.len() != d.snapshot.weights.len() {
            return Err(invalid("packed FT and dense checkpoint metadata differ"));
        }
        for i in 0..2 {
            let o = &d.snapshot.optimizer[i];
            if d.snapshot.weights[i].iter().chain(&o.momentum).chain(&o.velocity).chain(&o.slow_params)
                .any(|&x| x != 0.0) {
                return Err(invalid("dense FT placeholder must be zero"));
            }
        }
        Ok(())
    }

    /// Publish a complete file atomically without replacing an existing one.
    pub fn save_new(&self, path: &Path) -> io::Result<()> {
        self.validate()?;
        let filename = path.file_name().ok_or_else(|| invalid("invalid checkpoint filename"))?;
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .map_err(|_| invalid("invalid system clock"))?.as_nanos();
        let mut name = filename.to_os_string();
        name.push(format!(".{}.{}.partial", std::process::id(), nonce));
        let temp = path.with_file_name(name);
        let file = OpenOptions::new().write(true).create_new(true).open(&temp)?;
        let result = (|| {
            let mut w = BufWriter::new(file);
            w.write_all(MAGIC)?;
            w.write_all(&[0; 16])?;
            let dense_start = w.stream_position()?;
            self.dense.write_to(&mut w)?;
            let packed_start = w.stream_position()?;
            sfnn2_threat_checkpoint::write_validated_to(&mut w, &self.ft)?;
            let end = w.stream_position()?;
            w.seek(SeekFrom::Start(8))?;
            w.write_all(&(packed_start - dense_start).to_le_bytes())?;
            w.write_all(&(end - packed_start).to_le_bytes())?;
            w.flush()?;
            w.get_ref().sync_all()?;
            drop(w);
            fs::hard_link(&temp, path)
        })();
        let cleanup = fs::remove_file(&temp);
        match (result, cleanup) { (Err(e), _) => Err(e), (Ok(()), Err(e)) => Err(e), (Ok(()), Ok(())) => Ok(()) }
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        let mut magic = [0; 8]; file.read_exact(&mut magic)?;
        if &magic != MAGIC { return Err(invalid("invalid packed checkpoint magic")); }
        let dense_len = number(&mut file)?;
        let ft_len = number(&mut file)?;
        if HEADER.checked_add(dense_len).and_then(|v| v.checked_add(ft_len)) != Some(size) {
            return Err(invalid("packed checkpoint length mismatch"));
        }
        validate_dense_frame(&mut file, dense_len)?;
        file.seek(SeekFrom::Start(HEADER))?;
        let dense = Checkpoint::read_from((&mut file).take(dense_len))?;
        let ft = sfnn2_threat_checkpoint::read_from((&mut file).take(ft_len), ft_len)?;
        let result = Self { dense, ft };
        result.validate()?;
        Ok(result)
    }
}

// Check tensor dimensions against the frame size before the legacy reader
// allocates tensors. The dense subframe has no FT factorizer and has either a
// shared or a pair L1 factorizer.
fn validate_dense_frame(file: &mut File, len: u64) -> io::Result<()> {
    if len < 88 { return Err(invalid("dense checkpoint frame too short")); }
    file.seek(SeekFrom::Start(HEADER))?;
    let mut magic = [0; 8]; file.read_exact(&mut magic)?;
    let pair = match &magic { b"BOSF2S02" => false, b"BOSF2S05" | b"BOSF2S07" | b"BOSF2S08" => true,
        _ => return Err(invalid("unsupported dense checkpoint frame")) };
    let mut dim = || usize::try_from(number(file)?).map_err(|_| invalid("dense dimension overflow"));
    let shape = Shape { batch: dim()?, active: dim()?, rows: dim()?, width: dim()?, stacks: dim()? };
    if shape.rows != 1 { return Err(invalid("dense checkpoint FT placeholder must have one row")); }
    let mut sizes = shape.lengths()?.to_vec();
    let hand_king = &magic == b"BOSF2S08";
    if &magic == b"BOSF2S07" || hand_king {
        sizes[4] = shape.stacks * 32 * 64;
        sizes[5] = shape.stacks * 64;
        sizes[6] = shape.stacks * 160;
    }
    sizes.extend([16 * shape.width, 16]);
    if pair {
        let axes = if hand_king {
            let axes = dim()?;
            if !crate::sfnn2_dense::is_hand_king(shape.stacks,axes) { return Err(invalid("invalid hand king axes")); }
            axes
        } else { crate::sfnn2_dense::pair_axes(shape.stacks).ok_or_else(|| invalid("invalid dense pair layout"))? };
        sizes.extend([axes * 16 * shape.width, axes * 16]);
    }
    let _epoch = number(file)?; let _superbatch = number(file)?; let _step = number(file)?;
    let cursor = number(file)?;
    if cursor > crate::sfnn2_checkpoint::MAX_CURSOR as u64 { return Err(invalid("dense checkpoint cursor too large")); }
    let elements = sizes.into_iter().try_fold(0u64, |n, x| n.checked_add(x as u64))
        .ok_or_else(|| invalid("dense checkpoint length overflow"))?;
    let expected = elements.checked_mul(16).and_then(|n| n.checked_add(if hand_king { 96 } else { 88 }))
        .and_then(|n| n.checked_add(cursor)).ok_or_else(|| invalid("dense checkpoint length overflow"))?;
    if expected != len { return Err(invalid("dense checkpoint frame length mismatch")); }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{RangerParamStateReadback, sfnn2_runner::Snapshot,
        sfnn2_threat::{PackedFtOptimizerKind, PackedFtShape}};

    fn fixture() -> PackedCheckpoint {
        let shape = Shape { batch: 1, active: 2, rows: 1, width: 2, stacks: 8 };
        let mut lengths = shape.lengths().unwrap().to_vec();
        lengths.extend([16 * shape.width, 16]);
        let state = |n| RangerParamStateReadback { momentum: vec![0.0; n], velocity: vec![0.0; n], slow_params: vec![0.0; n] };
        let weights = lengths.iter().enumerate().map(|(i, &n)| vec![if i < 2 { 0.0 } else { 0.125 }; n]).collect();
        let optimizer = lengths.iter().map(|&n| state(n)).collect();
        let dense = Checkpoint { shape, epoch: 2, superbatch: 3, optimizer_step: 7, teacher_cursor: vec![4, 5, 6],
            snapshot: Snapshot { weights, optimizer, ft_factorizer: None } };
        let ft_shape = PackedFtShape { batch: 1, active: 2, width: 2, threat_width: 2, piece_rows: 1,
            ek_rows: 0, shared_piece_rows: 1, threat_factorizer: true, threat_square_factorize: false, fake_quant: true };
        let n = ft_shape.weight_elements().unwrap();
        let ft = PackedFtSnapshot { shape: ft_shape, weights: vec![0.25; n], bias: vec![0.125; 2],
            weight_optimizer: state(n), bias_optimizer: state(2), optimizer_step: 7,
            optimizer_kind: Some(PackedFtOptimizerKind::AdamW) };
        PackedCheckpoint { dense, ft }
    }

    #[test]
    fn complete_checkpoint_roundtrip_and_corruption_checks() {
        let mut state = fixture();
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("bulletou-packed-complete-{}-{nonce}.bin", std::process::id()));
        state.save_new(&path).unwrap();
        assert_eq!(peek_ft_shape(&path).unwrap(), state.ft.shape);
        assert_eq!(PackedCheckpoint::load(&path).unwrap(), state);
        assert!(state.save_new(&path).is_err());
        state.ft.optimizer_step += 1;
        assert!(state.validate().is_err());
        state.ft.optimizer_step -= 1;
        state.dense.snapshot.weights[0][0] = 1.0;
        assert!(state.validate().is_err());
        let mut bytes = fs::read(&path).unwrap();
        let original = bytes.clone();
        let dense_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        bytes[HEADER as usize + dense_len + 110] ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert!(PackedCheckpoint::load(&path).unwrap_err().to_string().contains("checksum"));
        bytes = original;
        bytes[HEADER as usize + 40] = 0xff; // corrupt dense dimension, before allocation
        fs::write(&path, &bytes).unwrap();
        assert!(PackedCheckpoint::load(&path).is_err());
        assert!(peek_ft_shape(&path).is_err());
        bytes.pop();
        fs::write(&path, &bytes).unwrap();
        assert!(PackedCheckpoint::load(&path).is_err());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn large_teacher_manifest_roundtrips_in_packed_checkpoint() {
        let mut state = fixture();
        state.dense.teacher_cursor = vec![123; 128 * 1024];
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("bulletou-packed-manifest-{}-{nonce}.bin", std::process::id()));
        state.save_new(&path).unwrap();
        assert_eq!(peek_ft_shape(&path).unwrap(), state.ft.shape);
        assert_eq!(PackedCheckpoint::load(&path).unwrap(), state);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn pair_l1_checkpoint_preserves_full_state() {
        let mut state = fixture();
        let width = state.dense.shape.width;
        for n in [8 * 16 * width, 8 * 16] {
            state.dense.snapshot.weights.push(vec![0.125; n]);
            state.dense.snapshot.optimizer.push(RangerParamStateReadback {
                momentum: vec![0.25; n], velocity: vec![0.5; n], slow_params: vec![0.75; n] });
        }
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("bulletou-packed-pair-{}-{nonce}.bin", std::process::id()));
        state.save_new(&path).unwrap();
        assert_eq!(PackedCheckpoint::load(&path).unwrap(), state);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn k4_h64_packed_frame_preflight_and_resume() {
        // Same number of stacks, distinct sharing: k8k8 vs k4k4_hand4.
        for (stacks,axes) in [(16,8),(64,16),(64,28),(256,32),(256,84)] {
            let mut state=fixture(); state.dense.shape.stacks=stacks;
            let mut sizes=state.dense.shape.lengths().unwrap().to_vec();
            sizes[4]=stacks*32*64; sizes[5]=stacks*64; sizes[6]=stacks*160;
            sizes.extend([16*2,16,axes*16*2,axes*16]);
            state.dense.snapshot.weights=sizes.iter().enumerate().map(|(i,&n)| vec![if i<2 {0.0}else{0.125};n]).collect();
            state.dense.snapshot.optimizer=sizes.iter().map(|&n| RangerParamStateReadback {
                momentum:vec![0.0;n],velocity:vec![0.0;n],slow_params:vec![0.0;n] }).collect();
            let nonce=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let path=std::env::temp_dir().join(format!("bulletou-packed-k4-h64-{}-{nonce}.bin",std::process::id()));
            state.save_new(&path).unwrap(); assert_eq!(peek_ft_shape(&path).unwrap(),state.ft.shape);
            assert_eq!(PackedCheckpoint::load(&path).unwrap(),state); fs::remove_file(path).unwrap();
        }
    }
}
