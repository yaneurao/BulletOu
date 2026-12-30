//! Teacher cursor encoding for the experimental SFNN2 checkpoint.
//! A cursor alone does not identify the teacher or preserve shuffle buffers.
use crate::value::TeacherDataloaderPos;

const MAGIC: &[u8; 8] = b"SF2POS01";

pub fn encode(pos: TeacherDataloaderPos) -> Result<[u8; 24], &'static str> {
    let plies = u64::try_from(pos.plies).map_err(|_| "teacher plies overflow")?;
    let mut bytes = [0; 24];
    bytes[..8].copy_from_slice(MAGIC);
    bytes[8..16].copy_from_slice(&pos.byte_offset.to_le_bytes());
    bytes[16..24].copy_from_slice(&plies.to_le_bytes());
    Ok(bytes)
}

pub fn decode(bytes: &[u8]) -> Result<TeacherDataloaderPos, &'static str> {
    if bytes.len() != 24 || &bytes[..8] != MAGIC {
        return Err("invalid SFNNv20 teacher cursor");
    }
    let byte_offset = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let plies =
        usize::try_from(u64::from_le_bytes(bytes[16..24].try_into().unwrap())).map_err(|_| "teacher plies overflow")?;
    Ok(TeacherDataloaderPos { byte_offset, plies })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cursor_roundtrip_and_bad_encoding() {
        let p = TeacherDataloaderPos { byte_offset: u64::MAX, plies: 12345 };
        let mut bytes = encode(p).unwrap();
        assert_eq!(decode(&bytes).unwrap(), p);
        assert!(decode(&bytes[..23]).is_err());
        bytes[0] ^= 1;
        assert!(decode(&bytes).is_err());
    }
}
