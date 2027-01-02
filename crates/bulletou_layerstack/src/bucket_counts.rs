//! Serialized LayerStack bucket-frequency counts.
use std::path::Path;
use crate::{LayerStackMode, NnueArch};

const SFNN_BUCKET_COUNT_MAGIC: &[u8; 8] = b"BOUCNT1\0";

const SFNN_BUCKET_COUNT_VERSION: u32 = 1;

#[derive(Debug, Clone)]
pub struct SfnnBucketCounts {
    pub arch: String,
    pub positions: u64,
    pub counts: Vec<u32>,
}

impl SfnnBucketCounts {
    pub fn stack_count(&self) -> usize {
        self.counts.len()
    }

    pub fn write_sorted_csv(&self, path: &Path) -> Result<(), String> {
        use std::io::Write as _;
        let mut rows: Vec<_> = self.counts.iter().copied().enumerate().collect();
        rows.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut writer = std::io::BufWriter::new(std::fs::File::create(path)
            .map_err(|e| format!("failed to create {}: {e}", path.display()))?);
        writeln!(writer, "bucket,count").map_err(|e| e.to_string())?;
        for (bucket, count) in rows {
            writeln!(writer, "{bucket},{count}").map_err(|e| e.to_string())?;
        }
        writer.flush().map_err(|e| format!("failed to write {}: {e}", path.display()))
    }

    pub fn write_to_path(&self, path: &Path) -> Result<(), String> {
        let arch_bytes = self.arch.as_bytes();
        if arch_bytes.len() > u32::MAX as usize {
            return Err("bucket-count arch string is too long".to_string());
        }
        let stack_count_u32 = u32::try_from(self.counts.len())
            .map_err(|_| format!("bucket-count stack count {} does not fit in u32", self.counts.len()))?;
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|err| format!("failed to create bucket-count output directory {}: {err}", parent.display()))?;
        }
        let mut writer = std::io::BufWriter::new(
            std::fs::File::create(path).map_err(|err| format!("failed to create {}: {err}", path.display()))?,
        );
        use std::io::Write as _;
        writer
            .write_all(SFNN_BUCKET_COUNT_MAGIC)
            .and_then(|_| writer.write_all(&SFNN_BUCKET_COUNT_VERSION.to_le_bytes()))
            .and_then(|_| writer.write_all(&(arch_bytes.len() as u32).to_le_bytes()))
            .and_then(|_| writer.write_all(arch_bytes))
            .and_then(|_| writer.write_all(&self.positions.to_le_bytes()))
            .and_then(|_| writer.write_all(&stack_count_u32.to_le_bytes()))
            .map_err(|err| format!("failed to write {} header: {err}", path.display()))?;
        for &count in &self.counts {
            writer
                .write_all(&count.to_le_bytes())
                .map_err(|err| format!("failed to write {} counts: {err}", path.display()))?;
        }
        writer.flush().map_err(|err| format!("failed to flush {}: {err}", path.display()))
    }

    pub fn read_from_path(path: &Path) -> Result<Self, String> {
        use std::io::Read as _;
        let mut reader = std::io::BufReader::new(
            std::fs::File::open(path)
                .map_err(|err| format!("failed to open bucket-count file {}: {err}", path.display()))?,
        );
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic).map_err(|err| format!("failed to read {} magic: {err}", path.display()))?;
        if &magic != SFNN_BUCKET_COUNT_MAGIC {
            return Err(format!("{} is not a BulletOu SFNN bucket-count file", path.display()));
        }
        let version = read_le_u32(&mut reader, path, "version")?;
        if version != SFNN_BUCKET_COUNT_VERSION {
            return Err(format!(
                "{} has unsupported bucket-count version {}; expected {}",
                path.display(),
                version,
                SFNN_BUCKET_COUNT_VERSION
            ));
        }
        let arch_len = read_le_u32(&mut reader, path, "arch_len")? as usize;
        let mut arch_bytes = vec![0u8; arch_len];
        reader
            .read_exact(&mut arch_bytes)
            .map_err(|err| format!("failed to read {} arch string: {err}", path.display()))?;
        let arch = String::from_utf8(arch_bytes)
            .map_err(|err| format!("{} has invalid UTF-8 arch string: {err}", path.display()))?;
        let positions = read_le_u64(&mut reader, path, "positions")?;
        let stack_count = read_le_u32(&mut reader, path, "stack_count")? as usize;
        let mut counts = Vec::with_capacity(stack_count);
        for index in 0..stack_count {
            counts.push(read_le_u32(&mut reader, path, &format!("count[{index}]"))?);
        }
        Ok(Self { arch, positions, counts })
    }

    pub fn validate_for_arch(&self, path: &Path, arch: NnueArch, layerstack: LayerStackMode) -> Result<(), String> {
        let expected_arch = arch.cli_name();
        if self.arch != expected_arch {
            return Err(format!(
                "{} was built for arch `{}`, but current --arch is `{}`",
                path.display(),
                self.arch,
                expected_arch
            ));
        }
        let expected_stacks = layerstack.num_stacks();
        if self.counts.len() != expected_stacks {
            return Err(format!(
                "{} has {} stack counts, but arch `{}` expects {}",
                path.display(),
                self.counts.len(),
                expected_arch,
                expected_stacks
            ));
        }
        Ok(())
    }

    pub fn nonzero_count(&self) -> usize {
        self.counts.iter().filter(|&&count| count != 0).count()
    }

    pub fn min_nonzero(&self) -> u32 {
        self.counts.iter().copied().filter(|&count| count != 0).min().unwrap_or(0)
    }

    pub fn max(&self) -> u32 {
        self.counts.iter().copied().max().unwrap_or(0)
    }
}

fn read_le_u32(reader: &mut impl std::io::Read, path: &Path, label: &str) -> Result<u32, String> {
    let mut bytes = [0u8; 4];
    reader.read_exact(&mut bytes).map_err(|err| format!("failed to read {} {label}: {err}", path.display()))?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_le_u64(reader: &mut impl std::io::Read, path: &Path, label: &str) -> Result<u64, String> {
    let mut bytes = [0u8; 8];
    reader.read_exact(&mut bytes).map_err(|err| format!("failed to read {} {label}: {err}", path.display()))?;
    Ok(u64::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NnueArchFamily, NnueArchFeature};

    #[test]
    fn bucket_count_format_roundtrip_and_validation() {
        let root = std::env::temp_dir().join(format!("bulletou-bucket-format-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir(&root).unwrap();
        let path = root.join("counts.bin");
        let csv = root.join("counts.csv");
        let arch = NnueArch::new(NnueArchFamily::Sfnn, NnueArchFeature::Halfka2, 1024, 7, 64,
            Some(LayerStackMode::Kingrank3by3));
        let counts = SfnnBucketCounts { arch: arch.cli_name(), positions: 15, counts: vec![0, 1, 2, 3, 4, 5, 0, 0, 0] };
        counts.write_to_path(&path).unwrap();
        let mut expected = b"BOUCNT1\0".to_vec();
        expected.extend_from_slice(&1u32.to_le_bytes());
        expected.extend_from_slice(&(counts.arch.len() as u32).to_le_bytes());
        expected.extend_from_slice(counts.arch.as_bytes());
        expected.extend_from_slice(&15u64.to_le_bytes());
        expected.extend_from_slice(&9u32.to_le_bytes());
        for &count in &counts.counts { expected.extend_from_slice(&count.to_le_bytes()); }
        assert_eq!(std::fs::read(&path).unwrap(), expected);
        let loaded = SfnnBucketCounts::read_from_path(&path).unwrap();
        assert_eq!((&loaded.arch, loaded.positions, &loaded.counts), (&counts.arch, counts.positions, &counts.counts));
        loaded.validate_for_arch(&path, arch, LayerStackMode::Kingrank3by3).unwrap();
        assert!(loaded.validate_for_arch(&path, arch, LayerStackMode::Kingrank9by9).is_err());
        loaded.write_sorted_csv(&csv).unwrap();
        assert_eq!(std::fs::read_to_string(&csv).unwrap().lines().nth(1), Some("5,5"));
        std::fs::write(&path, b"badmagic").unwrap();
        assert!(SfnnBucketCounts::read_from_path(&path).is_err());
        std::fs::remove_file(path).unwrap();
        std::fs::remove_file(csv).unwrap();
        std::fs::remove_dir(root).unwrap();
    }
}
