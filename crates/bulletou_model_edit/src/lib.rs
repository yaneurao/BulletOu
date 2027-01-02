use std::path::{Path, PathBuf};
use clap::Parser;
use bulletou_layerstack::{LayerStackMode, NnueArch, NnueArchFamily};
use bulletou_lib::value::nnue_save::{pad32 as nnue_pad32};
use bulletou_lib::value::nnue_save_sfnn1536::{LEB128_MAGIC, NNUE_VERSION as SFNN_NNUE_VERSION, NETWORK_HASH_SFNN};
const NETWORK_HASH_SFNN_LEGACY_SUISHO11PLUS: u32 = 0x633376A4;
fn read_i32_le(bytes: &[u8], pos: usize, label: &str) -> Result<i32, String> {
    let end = pos.checked_add(4).ok_or_else(|| format!("{label}: offset overflow"))?;
    let slice = bytes.get(pos..end).ok_or_else(|| format!("{label}: truncated at byte {pos}"))?;
    Ok(i32::from_le_bytes(slice.try_into().expect("slice len checked")))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NerfLayerSet {
    pub fc0: bool,
    pub fc1: bool,
    pub fc2: bool,
}

impl Default for NerfLayerSet {
    fn default() -> Self {
        Self { fc0: false, fc1: true, fc2: true }
    }
}

impl std::str::FromStr for NerfLayerSet {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut set = Self { fc0: false, fc1: false, fc2: false };
        for raw in s.split(',') {
            let token = raw.trim().to_ascii_lowercase();
            if token.is_empty() {
                continue;
            }
            match token.as_str() {
                "all" => {
                    set.fc0 = true;
                    set.fc1 = true;
                    set.fc2 = true;
                }
                "fc0" | "l1" => set.fc0 = true,
                "fc1" | "l2" => set.fc1 = true,
                "fc2" | "out" | "output" => set.fc2 = true,
                _ => {
                    return Err(format!("invalid --layers token `{raw}`: expected comma-separated fc0,fc1,fc2 or all"));
                }
            }
        }
        if !(set.fc0 || set.fc1 || set.fc2) {
            return Err("--layers must select at least one of fc0,fc1,fc2".to_string());
        }
        Ok(set)
    }
}

impl std::fmt::Display for NerfLayerSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut parts = Vec::new();
        if self.fc0 {
            parts.push("fc0");
        }
        if self.fc1 {
            parts.push("fc1");
        }
        if self.fc2 {
            parts.push("fc2");
        }
        write!(f, "{}", parts.join(","))
    }
}

#[derive(Parser, Debug, Clone)]
#[command(name = "bulletou nerf")]
#[command(about = "Post-process a YaneuraOu nn.bin by adding reproducible ±1 noise to selected i8 weights")]
pub struct NerfArgs {
    /// Input YaneuraOu-compatible `nn.bin`.
    #[arg(long)]
    pub input: PathBuf,

    /// Output path for the nerfed `nn.bin`.
    #[arg(long)]
    pub output: PathBuf,

    /// Network architecture in YaneuraOu Makefile form with the
    /// `YANEURAOU_ENGINE_` prefix removed, e.g.
    /// `SFNN_halfka2_1024_7_64_k3k3`.
    #[arg(long)]
    pub arch: NnueArch,

    /// Comma-separated layer list. Only i8 weights are changed; biases,
    /// FeatureTransformer, hashes, and padding weights are left intact.
    #[arg(long, default_value = "fc2,fc1")]
    pub layers: NerfLayerSet,

    /// Number of random +/-1 mutation attempts. The same weight may be
    /// selected multiple times.
    #[arg(long)]
    pub count: usize,

    /// RNG seed. Defaults to 1 for reproducible output.
    #[arg(long, default_value = "1")]
    pub seed: u64,
}

impl NerfArgs {
    pub fn effective_layerstack(&self) -> LayerStackMode {
        self.arch.layerstack.unwrap_or(LayerStackMode::Kingrank3by3)
    }

    pub fn validate_arch_flags(&self) -> Result<(), String> {
        if self.arch.cyf_ft8 || self.arch.cyf_mixed { return Err("nerf does not yet support CYF models".into()); }
        if self.arch.family != NnueArchFamily::Sfnn {
            return Err(format!(
                "--arch {} is not an SFNN architecture; nerf currently supports only SFNN nn.bin layouts",
                self.arch.cli_name()
            ));
        }
        Ok(())
    }
}


// ----- nerf ---------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NerfLayerId {
    Fc0,
    Fc1,
    Fc2,
}

#[derive(Debug, Clone, Copy)]
struct NerfCandidate {
    pub offset: usize,
    pub layer: NerfLayerId,
}

#[derive(Default, Debug, Clone)]
pub struct NerfReport {
    pub candidate_weights: usize,
    pub fc0_candidates: usize,
    pub fc1_candidates: usize,
    pub fc2_candidates: usize,
    pub selected: usize,
    pub changed: usize,
    pub saturated_noops: usize,
}

#[derive(Clone, Debug)]
struct NerfRng(u64);

impl NerfRng {
    fn from_seed(seed: u64) -> Self {
        Self(if seed == 0 {
            // Keep state non-zero even if the user explicitly passes 0.
            0xA076_1D64_78BD_642F
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn gen_index(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        (self.next_u64() as usize) % upper
    }

    fn gen_delta(&mut self) -> i16 {
        if self.next_u64() & 1 == 0 { -1 } else { 1 }
    }
}

pub fn read_u32_le(bytes: &[u8], pos: usize, label: &str) -> Result<u32, String> {
    let end = pos.checked_add(4).ok_or_else(|| format!("{label}: offset overflow"))?;
    let slice = bytes.get(pos..end).ok_or_else(|| format!("{label}: truncated at byte {pos}"))?;
    Ok(u32::from_le_bytes(slice.try_into().expect("slice len checked")))
}

fn skip_leb128_block(bytes: &[u8], pos: usize, label: &str) -> Result<usize, String> {
    let magic_end = pos.checked_add(LEB128_MAGIC.len()).ok_or_else(|| format!("{label}: offset overflow"))?;
    if bytes.get(pos..magic_end) != Some(LEB128_MAGIC) {
        return Err(format!(
            "{label}: missing LEB128 magic at byte {pos}; this command currently expects an SFNN nn.bin"
        ));
    }
    let size_pos = magic_end;
    let payload_size = read_u32_le(bytes, size_pos, label)? as usize;
    let payload_start = size_pos + 4;
    let payload_end =
        payload_start.checked_add(payload_size).ok_or_else(|| format!("{label}: payload size overflow"))?;
    if payload_end > bytes.len() {
        return Err(format!(
            "{label}: payload claims {payload_size} byte(s) at byte {payload_start}, beyond file size {}",
            bytes.len()
        ));
    }
    Ok(payload_end)
}

fn sfnn_network_base_offset(bytes: &[u8]) -> Result<usize, String> {
    if bytes.len() < 12 {
        return Err("input is too small to contain an NNUE header".to_string());
    }
    let version = read_u32_le(bytes, 0, "NNUE header")?;
    if version != SFNN_NNUE_VERSION {
        return Err(format!("NNUE version mismatch: expected 0x{SFNN_NNUE_VERSION:08X}, got 0x{version:08X}"));
    }
    let desc_len = read_u32_le(bytes, 8, "NNUE header desc_len")? as usize;
    let desc_start = 12usize;
    let desc_end = desc_start.checked_add(desc_len).ok_or_else(|| "NNUE header desc_len overflow".to_string())?;
    if desc_end > bytes.len() {
        return Err(format!("NNUE header description claims {desc_len} byte(s), beyond file size {}", bytes.len()));
    }

    let ft_hash_pos = desc_end;
    let mut pos = ft_hash_pos.checked_add(4).ok_or_else(|| "FeatureTransformer hash offset overflow".to_string())?;
    if pos > bytes.len() {
        return Err("truncated before FeatureTransformer hash".to_string());
    }
    pos = skip_leb128_block(bytes, pos, "FeatureTransformer biases")?;
    pos = skip_leb128_block(bytes, pos, "FeatureTransformer weights")?;
    Ok(pos)
}

fn collect_sfnn_nerf_candidates(
    bytes: &[u8],
    arch: NnueArch,
    layerstack: LayerStackMode,
    layers: NerfLayerSet,
) -> Result<(Vec<NerfCandidate>, NerfReport), String> {
    let network_base = sfnn_network_base_offset(bytes)?;
    let (ft_size, hidden1, hidden2) = arch.dims();
    let l1_out = hidden1 + 1;
    let fc0_pad_in = nnue_pad32(ft_size);
    let fc1_real_in = hidden1 * 2;
    let fc1_pad_in = nnue_pad32(fc1_real_in);
    let fc2_pad_in = nnue_pad32(hidden2);
    let stack_count = layerstack.num_stacks();

    let fc0_bias_bytes = l1_out * 4;
    let fc0_weight_bytes = l1_out * fc0_pad_in;
    let fc1_bias_bytes = hidden2 * 4;
    let fc1_weight_bytes = hidden2 * fc1_pad_in;
    let fc2_bias_bytes = 4;
    let fc2_weight_bytes = fc2_pad_in;
    let stack_bytes =
        4 + fc0_bias_bytes + fc0_weight_bytes + fc1_bias_bytes + fc1_weight_bytes + fc2_bias_bytes + fc2_weight_bytes;
    let expected_len = network_base
        .checked_add(stack_bytes * stack_count)
        .ok_or_else(|| "SFNN network byte count overflow".to_string())?;
    if expected_len != bytes.len() {
        return Err(format!(
            "SFNN payload size mismatch for --arch {arch} / LayerStack {}: expected file size {expected_len}, got {}. \
             Check that --arch matches the engine architecture.",
            layerstack.cli_name(),
            bytes.len()
        ));
    }

    let mut out = Vec::new();
    let mut report = NerfReport::default();

    for stack in 0..stack_count {
        let mut pos = network_base + stack * stack_bytes;
        pos += 4; // Network hash.

        pos += fc0_bias_bytes;
        let fc0_weights = pos;
        if layers.fc0 {
            for o in 0..l1_out {
                for i in 0..ft_size {
                    out.push(NerfCandidate { offset: fc0_weights + o * fc0_pad_in + i, layer: NerfLayerId::Fc0 });
                    report.fc0_candidates += 1;
                }
            }
        }
        pos += fc0_weight_bytes;

        pos += fc1_bias_bytes;
        let fc1_weights = pos;
        if layers.fc1 {
            for o in 0..hidden2 {
                for i in 0..fc1_real_in {
                    out.push(NerfCandidate { offset: fc1_weights + o * fc1_pad_in + i, layer: NerfLayerId::Fc1 });
                    report.fc1_candidates += 1;
                }
            }
        }
        pos += fc1_weight_bytes;

        pos += fc2_bias_bytes;
        let fc2_weights = pos;
        if layers.fc2 {
            for i in 0..hidden2 {
                out.push(NerfCandidate { offset: fc2_weights + i, layer: NerfLayerId::Fc2 });
                report.fc2_candidates += 1;
            }
        }
        pos += fc2_weight_bytes;

        debug_assert_eq!(pos, network_base + (stack + 1) * stack_bytes);
    }

    report.candidate_weights = out.len();
    Ok((out, report))
}

fn collect_sfnn_l3b_offsets(bytes: &[u8], arch: NnueArch, layerstack: LayerStackMode) -> Result<Vec<usize>, String> {
    let network_base = sfnn_network_base_offset(bytes)?;
    let (ft_size, hidden1, hidden2) = arch.dims();
    let l1_out = hidden1 + 1;
    let fc0_pad_in = nnue_pad32(ft_size);
    let fc1_real_in = hidden1 * 2;
    let fc1_pad_in = nnue_pad32(fc1_real_in);
    let fc2_pad_in = nnue_pad32(hidden2);
    let stack_count = layerstack.num_stacks();

    let fc0_bias_bytes = l1_out * 4;
    let fc0_weight_bytes = l1_out * fc0_pad_in;
    let fc1_bias_bytes = hidden2 * 4;
    let fc1_weight_bytes = hidden2 * fc1_pad_in;
    let fc2_bias_bytes = 4;
    let fc2_weight_bytes = fc2_pad_in;
    let stack_bytes =
        4 + fc0_bias_bytes + fc0_weight_bytes + fc1_bias_bytes + fc1_weight_bytes + fc2_bias_bytes + fc2_weight_bytes;
    let expected_len = network_base
        .checked_add(stack_bytes * stack_count)
        .ok_or_else(|| "SFNN network byte count overflow".to_string())?;
    if expected_len != bytes.len() {
        return Err(format!(
            "SFNN payload size mismatch for --arch {arch} / LayerStack {}: expected file size {expected_len}, got {}. \
             Check that --arch matches the engine architecture.",
            layerstack.cli_name(),
            bytes.len()
        ));
    }

    let mut offsets = Vec::with_capacity(stack_count);
    for stack in 0..stack_count {
        let mut pos = network_base + stack * stack_bytes;
        let hash = read_u32_le(bytes, pos, "SFNN network hash")?;
        if hash != NETWORK_HASH_SFNN && hash != NETWORK_HASH_SFNN_LEGACY_SUISHO11PLUS {
            return Err(format!(
                "SFNN stack {stack} network hash mismatch: expected 0x{NETWORK_HASH_SFNN:08X} or legacy 0x{NETWORK_HASH_SFNN_LEGACY_SUISHO11PLUS:08X}, got 0x{hash:08X}"
            ));
        }
        pos += 4; // network hash
        pos += fc0_bias_bytes;
        pos += fc0_weight_bytes;
        pos += fc1_bias_bytes;
        pos += fc1_weight_bytes;
        offsets.push(pos);
        pos += fc2_bias_bytes;
        pos += fc2_weight_bytes;
        debug_assert_eq!(pos, network_base + (stack + 1) * stack_bytes);
    }
    Ok(offsets)
}

pub fn patch_sfnn_l3b_delta(
    mut bytes: Vec<u8>,
    arch: NnueArch,
    layerstack: LayerStackMode,
    raw_delta: i32,
) -> Result<Vec<u8>, String> {
    let offsets = collect_sfnn_l3b_offsets(&bytes, arch, layerstack)?;
    for (stack, &offset) in offsets.iter().enumerate() {
        let old = read_i32_le(&bytes, offset, "SFNN l3 bias")?;
        let new = old.checked_add(raw_delta).ok_or_else(|| {
            format!("SFNN stack {stack} l3 bias overflow: {old} + raw_delta {raw_delta} does not fit i32")
        })?;
        let end = offset + 4;
        bytes[offset..end].copy_from_slice(&new.to_le_bytes());
    }
    Ok(bytes)
}

fn nerf_sfnn_bytes(mut bytes: Vec<u8>, args: &NerfArgs) -> Result<(Vec<u8>, NerfReport), String> {
    let layerstack = args.effective_layerstack();
    let (candidates, mut report) = collect_sfnn_nerf_candidates(&bytes, args.arch, layerstack, args.layers)?;
    if args.count > 0 && candidates.is_empty() {
        return Err(format!(
            "--layers {} produced no candidate weights; choose at least one weight layer",
            args.layers
        ));
    }

    let mut rng = NerfRng::from_seed(args.seed);
    for _ in 0..args.count {
        let candidate = candidates[rng.gen_index(candidates.len())];
        match candidate.layer {
            NerfLayerId::Fc0 | NerfLayerId::Fc1 | NerfLayerId::Fc2 => {}
        }
        let old = bytes[candidate.offset] as i8;
        let delta = rng.gen_delta();
        let new = ((old as i16) + delta).clamp(i8::MIN as i16, i8::MAX as i16) as i8;
        if new == old {
            report.saturated_noops += 1;
        } else {
            bytes[candidate.offset] = new as u8;
            report.changed += 1;
        }
    }
    report.selected = args.count;
    Ok((bytes, report))
}

pub fn copy_progress_sidecar_for_nn_bin(input: &Path, output: &Path, arch: NnueArch) -> Result<(), String> {
    if arch.layerstack.is_none_or(|mode| mode.progress_bucket_count() <= 1) {
        return Ok(());
    }
    let source = input.with_file_name("progress.bin");
    let destination = output.with_file_name("progress.bin");
    let bytes = std::fs::read(&source).map_err(|e| format!("failed to read {}: {e}", source.display()))?;
    bulletou_lib::game::outputs::ShogiSfnnProgressQ16Params::from_bin_bytes(&bytes)?;
    if destination.exists() {
        let existing =
            std::fs::read(&destination).map_err(|e| format!("failed to read {}: {e}", destination.display()))?;
        if existing != bytes {
            return Err(format!(
                "{} contains a different classifier; choose a separate output directory",
                destination.display()
            ));
        }
    } else {
        if let Some(parent) = destination.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        std::fs::write(&destination, bytes).map_err(|e| format!("failed to write {}: {e}", destination.display()))?;
    }
    Ok(())
}

pub fn run_nerf(args: &NerfArgs) -> Result<NerfReport, String> {
    args.validate_arch_flags()?;
    if args.input == args.output {
        return Err("--input and --output must be different paths".to_string());
    }
    if args.output.exists() {
        let input_canon = std::fs::canonicalize(&args.input)
            .map_err(|e| format!("failed to canonicalize {}: {e}", args.input.display()))?;
        let output_canon = std::fs::canonicalize(&args.output)
            .map_err(|e| format!("failed to canonicalize {}: {e}", args.output.display()))?;
        if input_canon == output_canon {
            return Err("--input and --output resolve to the same file".to_string());
        }
    }
    if args.count == 0 {
        eprintln!("note: --count 0 copies the input without changing weights");
    }

    let bytes = std::fs::read(&args.input).map_err(|e| format!("failed to read {}: {e}", args.input.display()))?;
    let (nerfed, report) = nerf_sfnn_bytes(bytes, args)?;

    if let Some(parent) = args.output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
    }
    copy_progress_sidecar_for_nn_bin(&args.input, &args.output, args.arch)?;
    std::fs::write(&args.output, nerfed).map_err(|e| format!("failed to write {}: {e}", args.output.display()))?;

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bulletou_layerstack::NnueArchFeature;
    use bulletou_lib::game::outputs::ShogiSfnnProgressQ16Params;

    fn empty_leb128_block() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(LEB128_MAGIC);
        out.extend_from_slice(&0u32.to_le_bytes());
        out
    }

    fn fake_sfnn_nn_bin(arch: NnueArch, stacks: usize) -> Vec<u8> {
        let (ft_size, hidden1, hidden2) = arch.dims();
        let mut bytes = Vec::new();
        let desc = b"test-sfnn";
        bytes.extend_from_slice(&SFNN_NNUE_VERSION.to_le_bytes());
        bytes.extend_from_slice(&0x3C20_3B32u32.to_le_bytes());
        bytes.extend_from_slice(&(desc.len() as u32).to_le_bytes());
        bytes.extend_from_slice(desc);
        bytes.extend_from_slice(&0x5F13_4AB8u32.to_le_bytes());
        bytes.extend_from_slice(&empty_leb128_block());
        bytes.extend_from_slice(&empty_leb128_block());

        let l1_out = hidden1 + 1;
        let fc0_pad_in = nnue_pad32(ft_size);
        let fc1_real_in = hidden1 * 2;
        let fc1_pad_in = nnue_pad32(fc1_real_in);
        let fc2_pad_in = nnue_pad32(hidden2);
        for _ in 0..stacks {
            bytes.extend_from_slice(&0x6333_718Au32.to_le_bytes());
            bytes.resize(bytes.len() + l1_out * 4, 0);
            bytes.resize(bytes.len() + l1_out * fc0_pad_in, 0);
            bytes.resize(bytes.len() + hidden2 * 4, 0);
            bytes.resize(bytes.len() + hidden2 * fc1_pad_in, 0);
            bytes.resize(bytes.len() + 4, 0);
            bytes.resize(bytes.len() + fc2_pad_in, 0);
        }
        bytes
    }

    #[test]
    fn nerf_layer_set_parses_comma_list() {
        let layers: NerfLayerSet = "fc2,fc1".parse().unwrap();
        assert!(!layers.fc0);
        assert!(layers.fc1);
        assert!(layers.fc2);

        let layers: NerfLayerSet = "all".parse().unwrap();
        assert!(layers.fc0);
        assert!(layers.fc1);
        assert!(layers.fc2);

        assert!("fc3".parse::<NerfLayerSet>().is_err());
    }

    #[test]
    fn sfnn_nerf_collects_only_real_weight_bytes() {
        let arch =
            NnueArch::new(NnueArchFamily::Sfnn, NnueArchFeature::Halfka2, 32, 1, 4, Some(LayerStackMode::Kingrank3by3));
        let bytes = fake_sfnn_nn_bin(arch, LayerStackMode::Kingrank3by3.num_stacks());
        let (candidates, report) =
            collect_sfnn_nerf_candidates(&bytes, arch, LayerStackMode::Kingrank3by3, "fc1,fc2".parse().unwrap())
                .unwrap();

        // fc1: 9 stacks * hidden2(4) * real input(hidden1*2 = 2)
        // fc2: 9 stacks * hidden2(4)
        assert_eq!(report.fc0_candidates, 0);
        assert_eq!(report.fc1_candidates, 9 * 4 * 2);
        assert_eq!(report.fc2_candidates, 9 * 4);
        assert_eq!(candidates.len(), report.fc1_candidates + report.fc2_candidates);
    }

    #[test]
    fn sfnn_l3b_patch_adds_delta_to_every_stack_without_resizing() {
        let arch =
            NnueArch::new(NnueArchFamily::Sfnn, NnueArchFeature::Halfka2, 32, 1, 4, Some(LayerStackMode::Kingrank3by3));
        let layerstack = LayerStackMode::Kingrank3by3;
        let mut bytes = fake_sfnn_nn_bin(arch, layerstack.num_stacks());
        let offsets = collect_sfnn_l3b_offsets(&bytes, arch, layerstack).unwrap();
        assert_eq!(offsets.len(), layerstack.num_stacks());
        for (stack, &offset) in offsets.iter().enumerate() {
            let value = 1000 + stack as i32;
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }

        let patched = patch_sfnn_l3b_delta(bytes.clone(), arch, layerstack, 77).unwrap();
        assert_eq!(patched.len(), bytes.len());
        for (stack, &offset) in offsets.iter().enumerate() {
            assert_eq!(read_i32_le(&patched, offset, "l3b").unwrap(), 1077 + stack as i32);
        }
    }

    #[test]
    fn sfnn_network_base_offset_has_no_embedded_progress() {
        let arch =
            NnueArch::new(NnueArchFamily::Sfnn, NnueArchFeature::Halfka2, 32, 1, 4, Some(LayerStackMode::Kingrank3by3));
        let layerstack = LayerStackMode::Kingrank3by3;
        let bytes = fake_sfnn_nn_bin(arch, layerstack.num_stacks());
        let base = sfnn_network_base_offset(&bytes).unwrap();
        assert_eq!(read_u32_le(&bytes, base, "network").unwrap(), NETWORK_HASH_SFNN);

        let offsets = collect_sfnn_l3b_offsets(&bytes, arch, layerstack).unwrap();
        assert_eq!(offsets.len(), layerstack.num_stacks());
        assert!(offsets[0] > base);
    }

    #[test]
    fn progress_sidecar_follows_postprocessed_nn_without_overwriting_other_classifier() {
        let arch: NnueArch = "SFNN_halfka2_1024_8_64_progress8".parse().unwrap();
        let root = std::env::temp_dir().join(format!(
            "bulletou-progress-copy-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let bytes = ShogiSfnnProgressQ16Params::zero().to_bin_bytes();
        std::fs::write(root.join("progress.bin"), &bytes).unwrap();
        let input = root.join("nn.bin");
        let output = root.join("new").join("nn.bin");
        copy_progress_sidecar_for_nn_bin(&input, &output, arch).unwrap();
        assert_eq!(std::fs::read(output.with_file_name("progress.bin")).unwrap(), bytes);
        copy_progress_sidecar_for_nn_bin(&input, &input, arch).unwrap();
        std::fs::write(output.with_file_name("progress.bin"), b"other classifier").unwrap();
        assert!(copy_progress_sidecar_for_nn_bin(&input, &output, arch).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn sfnn_nerf_allows_repeated_weight_edits() {
        let arch =
            NnueArch::new(NnueArchFamily::Sfnn, NnueArchFeature::Halfka2, 32, 1, 4, Some(LayerStackMode::Kingrank3by3));
        let input = fake_sfnn_nn_bin(arch, LayerStackMode::Kingrank3by3.num_stacks());
        let args = NerfArgs {
            input: PathBuf::from("in.nn"),
            output: PathBuf::from("out.nn"),
            arch,
            layers: "fc2".parse().unwrap(),
            count: 50,
            seed: 123,
        };
        let (output, report) = nerf_sfnn_bytes(input.clone(), &args).unwrap();
        assert_eq!(report.fc2_candidates, 9 * 4);
        assert!(report.selected > report.fc2_candidates, "test should exercise repeated selection");
        assert_eq!(report.selected, 50);
        assert_eq!(report.changed, 50);
        assert_eq!(report.saturated_noops, 0);

        let diffs = input.iter().zip(output.iter()).filter(|(a, b)| a != b).count();
        assert!(diffs <= report.fc2_candidates, "final differing bytes cannot exceed the candidate set");
        assert!(diffs > 0, "at least one byte should differ after repeated edits");
    }
}
