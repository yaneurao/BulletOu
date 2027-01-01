//! Isolated packed FT reference snapshot format, not a production checkpoint.
use crate::sfnn2_threat::{PackedFtOptimizerKind, PackedFtShape, PackedFtSnapshot};
use crate::RangerParamStateReadback;
use std::{fs::{self, OpenOptions}, io::{self, BufReader, BufWriter, Read, Write}, path::Path};

const MAGIC: &[u8; 8] = b"BOPTFT01";
const HEADER_BYTES: u64 = 104; // magic, eleven u64 values, checksum
const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const PRIME: u64 = 0x0000_0100_0000_01b3;

fn invalid(message: &str) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, message) }
fn mix(hash: &mut u64, bytes: &[u8]) { for &b in bytes { *hash = (*hash ^ u64::from(b)).wrapping_mul(PRIME); } }
fn put(w: &mut impl Write, hash: &mut u64, bytes: &[u8]) -> io::Result<()> { w.write_all(bytes)?; mix(hash, bytes); Ok(()) }
fn get(r: &mut impl Read, hash: &mut u64, bytes: &mut [u8]) -> io::Result<()> { r.read_exact(bytes)?; mix(hash, bytes); Ok(()) }
fn put_u64(w: &mut impl Write, h: &mut u64, value: u64) -> io::Result<()> { put(w, h, &value.to_le_bytes()) }
fn get_u64(r: &mut impl Read, h: &mut u64) -> io::Result<u64> { let mut b = [0;8]; get(r,h,&mut b)?; Ok(u64::from_le_bytes(b)) }

#[cfg(target_endian = "little")]
fn float_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding; the shared view cannot outlive the source.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

fn read_floats(r: &mut impl Read, hash: &mut u64, count: usize) -> io::Result<Vec<f32>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| invalid("packed FT snapshot allocation failed"))?;
    values.resize(count, 0.0);
    #[cfg(target_endian = "little")]
    {
        // SAFETY: the destination is initialized and exclusively borrowed.
        // f32 has no padding and every four-byte pattern is a valid f32.
        let bytes = unsafe { std::slice::from_raw_parts_mut(
            values.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(values.as_slice())) };
        const BLOCK: usize = 4 << 20;
        if bytes.len() <= BLOCK {
            get(r, hash, bytes)?;
        } else {
            // Hash completed blocks in file order, without copying or
            // allocating a second tensor. Dropping tx also ends a short read.
            std::thread::scope(|scope| -> io::Result<()> {
                let (tx, rx) = std::sync::mpsc::sync_channel::<&[u8]>(2);
                let worker = scope.spawn(move || {
                    for block in rx { mix(hash, block); }
                });
                for block in bytes.chunks_mut(BLOCK) {
                    r.read_exact(block)?;
                    tx.send(block).map_err(|_| io::Error::other("FT checksum worker stopped"))?;
                }
                drop(tx);
                worker.join().map_err(|_| io::Error::other("FT checksum thread failed"))
            })?;
        }
    }
    #[cfg(target_endian = "big")]
    {
        let mut bytes = [0; 16384];
        for chunk in values.chunks_mut(bytes.len() / 4) {
            let src = &mut bytes[..chunk.len() * 4];
            get(r, hash, src)?;
            for (v, b) in chunk.iter_mut().zip(src.chunks_exact(4)) {
                *v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
    }
    Ok(values)
}
pub(crate) fn file_size(elements: usize, width: usize) -> io::Result<u64> {
    u64::try_from(elements.checked_add(width).ok_or_else(|| invalid("snapshot size overflow"))?)
        .ok().and_then(|n| n.checked_mul(16)).and_then(|n| n.checked_add(HEADER_BYTES))
        .ok_or_else(|| invalid("snapshot size overflow"))
}

// Both save paths validate the immutable snapshot before opening the file.
pub(crate) fn write_validated_to(mut w: impl Write, state: &PackedFtSnapshot) -> io::Result<()> {
    let mut hash = OFFSET;
    put(&mut w, &mut hash, MAGIC)?;
    let s = state.shape;
    for value in [s.batch as u64,s.active as u64,s.width as u64,s.threat_width as u64,
        s.piece_rows as u64,s.ek_rows as u64,s.shared_piece_rows as u64,
        if s.threat_square_factorize { 2 } else { u64::from(s.threat_factorizer) },u64::from(s.fake_quant),state.optimizer_step,
        match state.optimizer_kind { None => 0, Some(PackedFtOptimizerKind::RAdam) => 1, Some(PackedFtOptimizerKind::AdamW) => 2, Some(PackedFtOptimizerKind::Ranger) => 3 }] {
        put_u64(&mut w,&mut hash,value)?;
    }
    let tensors = [&state.weights,&state.weight_optimizer.momentum,&state.weight_optimizer.velocity,
        &state.weight_optimizer.slow_params,&state.bias,&state.bias_optimizer.momentum,
        &state.bias_optimizer.velocity,&state.bias_optimizer.slow_params];
    // Compute the original byte-for-byte checksum concurrently with disk I/O.
    #[cfg(target_endian = "little")]
    std::thread::scope(|scope| -> io::Result<()> {
        let worker = scope.spawn(|| {
            for values in tensors { mix(&mut hash, float_bytes(values)); }
        });
        for values in tensors {
            for chunk in float_bytes(values).chunks(4 << 20) { w.write_all(chunk)?; }
        }
        worker.join().map_err(|_| io::Error::other("FT checksum thread failed"))
    })?;
    #[cfg(target_endian = "big")]
    for values in tensors {
        for v in values { put(&mut w, &mut hash, &v.to_le_bytes())?; }
    }
    w.write_all(&hash.to_le_bytes())
}

/// Persist a reference FT snapshot without replacing an existing destination.
/// The complete file is staged next to the destination before publication.
pub fn save_new(path: &Path, state: &PackedFtSnapshot) -> io::Result<()> {
    state.validate().map_err(|_| invalid("invalid packed FT snapshot"))?;
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| invalid("system clock before epoch"))?.as_nanos();
    let mut name = path.file_name().ok_or_else(|| invalid("snapshot destination has no filename"))?.to_os_string();
    name.push(format!(".{}.{}.partial", std::process::id(), nonce));
    let partial = path.with_file_name(name);
    let mut created = false;
    let result = (|| {
        let file = OpenOptions::new().write(true).create_new(true).open(&partial)?;
        created = true;
        let mut w = BufWriter::new(file);
        write_validated_to(&mut w, state)?;
        w.flush()?;
        let file = w.into_inner().map_err(|e| e.into_error())?;
        file.sync_all()?;
        fs::hard_link(&partial,path)?;
        Ok(())
    })();
    let cleanup = if created { fs::remove_file(&partial) } else { Ok(()) };
    match (result,cleanup) {
        (Err(e),_) => Err(e),
        (Ok(()),Err(e)) => Err(io::Error::new(e.kind(),format!("snapshot saved but staging cleanup failed: {e}"))),
        (Ok(()),Ok(())) => Ok(()),
    }
}

/// Load and validate a complete reference snapshot, checking its exact size
/// before allocating its tensors and verifying a checksum before returning.
pub fn load(path: &Path) -> io::Result<PackedFtSnapshot> {
    let file = fs::File::open(path)?;
    let actual_size = file.metadata()?.len();
    read_from(BufReader::new(file), actual_size)
}

pub(crate) fn read_from(mut r: impl Read, actual_size: u64) -> io::Result<PackedFtSnapshot> {
    let mut hash = OFFSET; let mut magic = [0;8]; get(&mut r,&mut hash,&mut magic)?;
    if &magic != MAGIC { return Err(invalid("invalid packed FT snapshot magic")); }
    let mut fields = [0u64;11];
    for v in &mut fields { *v = get_u64(&mut r,&mut hash)?; }
    let usize_at = |i| usize::try_from(fields[i]).map_err(|_| invalid("snapshot dimension overflow"));
    let boolean = |i| match fields[i] { 0 => Ok(false), 1 => Ok(true), _ => Err(invalid("invalid snapshot flag")) };
    let shape = PackedFtShape { batch:usize_at(0)?, active:usize_at(1)?, width:usize_at(2)?,
        threat_width:usize_at(3)?, piece_rows:usize_at(4)?, ek_rows:usize_at(5)?, shared_piece_rows:usize_at(6)?,
        threat_factorizer: fields[7] == 2 || boolean(7)?, threat_square_factorize: fields[7] == 2, fake_quant:boolean(8)? };
    let optimizer_kind = match fields[10] { 0 => None, 1 => Some(PackedFtOptimizerKind::RAdam),
        2 => Some(PackedFtOptimizerKind::AdamW), 3 => Some(PackedFtOptimizerKind::Ranger), _ => return Err(invalid("invalid snapshot optimizer")) };
    if fields[9] == u64::MAX || (fields[9] == 0) != optimizer_kind.is_none() { return Err(invalid("invalid snapshot optimizer step")); }
    let elements = shape.weight_elements().map_err(|_| invalid("invalid packed FT snapshot shape"))?;
    if actual_size != file_size(elements,shape.width)? { return Err(invalid("packed FT snapshot length mismatch")); }
    let weights = read_floats(&mut r,&mut hash,elements)?;
    let momentum = read_floats(&mut r,&mut hash,elements)?;
    let velocity = read_floats(&mut r,&mut hash,elements)?;
    let slow_params = read_floats(&mut r,&mut hash,elements)?;
    let bias = read_floats(&mut r,&mut hash,shape.width)?;
    let bm = read_floats(&mut r,&mut hash,shape.width)?;
    let bv = read_floats(&mut r,&mut hash,shape.width)?;
    let bs = read_floats(&mut r,&mut hash,shape.width)?;
    let mut stored = [0;8]; r.read_exact(&mut stored)?;
    if u64::from_le_bytes(stored) != hash { return Err(invalid("packed FT snapshot checksum mismatch")); }
    let mut trailing = [0u8;1];
    if r.read(&mut trailing)? != 0 { return Err(invalid("trailing packed FT snapshot bytes")); }
    let snapshot = PackedFtSnapshot { shape, weights, bias,
        weight_optimizer:RangerParamStateReadback { momentum,velocity,slow_params },
        bias_optimizer:RangerParamStateReadback { momentum:bm,velocity:bv,slow_params:bs },
        optimizer_step:fields[9], optimizer_kind };
    snapshot.validate().map_err(|_| invalid("invalid packed FT snapshot values"))?;
    Ok(snapshot)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_tensor_hashes_in_order_and_rejects_short_reads() {
        let n = (3 << 20) + 7;
        let bytes: Vec<u8> = (0..4*n).map(|i| (i ^ (i >> 21)) as u8).collect();
        let mut expected = OFFSET;
        mix(&mut expected, &bytes);
        let mut actual = OFFSET;
        let values = read_floats(&mut bytes.as_slice(), &mut actual, n).unwrap();
        assert_eq!(actual, expected);
        for (value, b) in values.iter().zip(bytes.chunks_exact(4)) {
            assert_eq!(value.to_le_bytes(), b);
        }
        let mut short = &bytes[..bytes.len()-1];
        assert_eq!(read_floats(&mut short, &mut actual, n).unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn snapshot_roundtrip_rejects_overwrite_corruption_and_truncation() {
        let shape = PackedFtShape { batch:1, active:2, width:2, threat_width:2,
            piece_rows:1, ek_rows:1, shared_piece_rows:1, threat_factorizer:true, threat_square_factorize: false, fake_quant:true };
        let n = shape.weight_elements().unwrap();
        let group = |n| RangerParamStateReadback { momentum:vec![0.125;n], velocity:vec![0.25;n], slow_params:vec![0.5;n] };
        let state = PackedFtSnapshot { shape, weights:vec![0.125;n], bias:vec![0.25;2],
            weight_optimizer:group(n), bias_optimizer:group(2), optimizer_step:3,
            optimizer_kind:Some(PackedFtOptimizerKind::AdamW) };
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("bulletou-packed-ft-{}-{nonce}.bin",std::process::id()));
        let mut ranger = state.clone();
        ranger.optimizer_kind = Some(PackedFtOptimizerKind::Ranger);
        save_new(&path, &ranger).unwrap();
        assert_eq!(load(&path).unwrap(), ranger);
        fs::remove_file(&path).unwrap();
        save_new(&path,&state).unwrap();
        assert_eq!(load(&path).unwrap(),state);
        assert_eq!(fs::metadata(&path).unwrap().len(),file_size(n,2).unwrap());
        assert!(save_new(&path,&state).is_err());
        assert_eq!(load(&path).unwrap(),state);
        let mut bytes=fs::read(&path).unwrap();
        bytes[150] ^= 1;
        fs::write(&path,&bytes).unwrap();
        assert!(load(&path).unwrap_err().to_string().contains("checksum"));
        bytes.pop();
        fs::write(&path,&bytes).unwrap();
        assert!(load(&path).unwrap_err().to_string().contains("length"));
        assert!(path.starts_with(std::env::temp_dir()));
        fs::remove_file(path).unwrap();
    }
}
