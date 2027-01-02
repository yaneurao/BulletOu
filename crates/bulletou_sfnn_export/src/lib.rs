//! SFNNv20 weight folding and network export.
use std::path::Path;
use bulletou_lib::sfnn2_file;
use bulletou_sfnn_arch::ReferenceArch;

pub fn fold_sfnn2_pair_l1(arch: ReferenceArch, residual: &[f32], shared: &[f32], axis: &[f32], stride: usize) -> Result<Vec<f32>, String> {
        let stacks = arch.stacks();
        let axes = arch.pair_axes()?;
        let hand_king = arch.hand_king();
        let king_side = arch.king_stack().map(|_| stacks.isqrt());
        if residual.len() != stacks*stride || shared.len() != stride || axis.len() != axes*stride {
            return Err("invalid SFNNv20 pair L1 export shape".into());
        }
        let mut out = vec![0.0; residual.len()];
        for b in 0..stacks {
            let p = b % 8; let king = (b / 8) % 64; let hand = b / 512;
            let terms = if let Some((n,h)) = hand_king {
                let k = b%(n*n);
                let hand = b/(n*n);
                vec![k/n, n+k%n, 2*n+hand/h, 2*n+h+hand%h, 2*n+2*h+k]
            } else if let Some(n) = king_side { vec![b/n, n+b%n] }
                else if stacks == 72 { vec![king/3, 3+king%3, 6+p*9+king, 78+p] }
                else if stacks == 200 { vec![king/5, 5+king%5, 10+p*25+king, 210+p] }
                else if stacks == 512 { vec![king/8, 8+king%8, 16+p*64+king, 528+p] }
                else if stacks == 2048 { vec![king/8, 8+king%8, 16+hand/2, 18+hand%2, 20+hand*64+king, 276+p*64+king, 788+p*4+hand, 820+p] } else { vec![p] };
            for i in 0..stride {
                let mut factor = shared[i];
                for &a in &terms { factor += axis[a*stride+i]; }
                out[b*stride+i] = residual[b*stride+i] + factor;
            }
        }
        Ok(out)
}

/// The optimizer bounds components independently. Saturate the sum only for
/// the int8 view, exactly as in QAT and qvalid. Bias stays in the i32 path.
pub fn export_l1(arch: ReferenceArch, groups: &[Vec<f32>]) -> Result<(Vec<f32>, Vec<f32>), String> {
    let fold = |i: usize, stride: usize| {
        if groups.len() == 12 {
            return fold_sfnn2_pair_l1(arch, &groups[i], &groups[i+6], &groups[i+8], stride);
        }
        let shared = &groups[i+6];
        if shared.len() != stride || groups[i].len() != arch.stacks()*stride {
            return Err("invalid SFNNv20 shared L1 export shape".to_string());
        }
        Ok(groups[i].iter().zip(shared.iter().cycle()).map(|(r,s)| r + s).collect())
    };
    let mut weights = fold(2, 16*arch.width())?;
    for w in &mut weights {
        if !w.is_finite() { return Err("non-finite SFNNv20 L1 weight".into()); }
        *w = w.clamp(-127.0/128.0, 127.0/128.0);
    }
    Ok((weights, fold(3, 16)?))
}

pub fn export_nn_bin(path: &Path, groups: &[Vec<f32>], arch: ReferenceArch) -> Result<(), String> {
    use std::io::Write;
    if !matches!(groups.len(), 10 | 12) {
        return Err("SFNNv20 reference expects FT and L1 factorizers".into());
    }
    let (l1, l1_bias) = export_l1(arch, groups)?;
    let w = sfnn2_file::FloatWeights {
        ft: &groups[0],
        ft_bias: &groups[1],
        l1: &l1,
        l1_bias: &l1_bias,
        l2: &groups[4],
        l2_bias: &groups[5],
        output: &groups[6],
        output_bias: &groups[7],
    };
    let network = sfnn2_file::Network::from_float_layout(&w, Some(1.0), None,
        arch.rows(), arch.stacks(), if arch.is_cyf() { sfnn2_file::FT_ROWS } else { arch.rows() }, arch.width())
        .map_err(|e| e.to_string())?;
    let mut partial_name = path.file_name().ok_or("invalid nn.bin path")?.to_os_string();
    partial_name.push(".partial");
    let partial = path.with_file_name(partial_name);
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&partial).map_err(|e| e.to_string())?;
    let result = (|| -> std::io::Result<()> {
        let mut out = std::io::BufWriter::new(file);
        network.write_layout(&mut out, &arch.name(), arch.rows(), arch.stacks(), arch.width())?;
        out.flush()?;
        out.get_ref().sync_all()?;
        drop(out);
        std::fs::hard_link(&partial, path)
    })();
    let cleanup = std::fs::remove_file(&partial);
    result.map_err(|e| e.to_string())?;
    cleanup.map_err(|e| format!("nn.bin saved, but partial cleanup failed: {e}"))?;
    Ok(())
}

pub fn fold_square_weights(layout: bulletou_lib::sfnn2_threat::PackedLayout, raw: &[f32]) -> Result<Vec<f32>, String> {
    use rayon::prelude::*;
    let tw = layout.threat_width;
    if layout.threat_factorizer || raw.len() != layout.elements + (324 + 55584) * tw {
        return Err("invalid Threat square export shape".into());
    }
    let (base, shared) = raw.split_at(layout.elements);
    let mut folded = base.to_vec();
    let partners = bulletou_lib::game::inputs::threat_square_partners();
    folded[layout.threat_offset..layout.ek_offset].par_chunks_mut(tw).enumerate().for_each(|(row, dst)| {
        let pair = bulletou_lib::sfnn2_threat::threat_pair(row).unwrap();
        let [a,b,c] = partners[row].map(|id| (324 + id as usize)*tw);
        for col in 0..tw {
            dst[col] += shared[pair*tw+col] + shared[a+col] + shared[b+col] + shared[c+col];
        }
    });
    Ok(folded)
}

/// Export compact Threat rows, recording partial width in the network header.
pub fn export_packed_nn_bin(path: &Path, state: &bulletou_cuda_cpp::sfnn2_packed_checkpoint::PackedCheckpoint,
    arch: ReferenceArch) -> Result<(), String> {
    use std::io::Write;
    let s = state.ft.shape;
    if !arch.is_cyf() || s.width != arch.width() || s.piece_rows != sfnn2_file::FT_ROWS ||
        s.ek_rows != arch.ek_rows() || s.shared_piece_rows != 1629 || state.dense.shape.stacks != arch.stacks() {
        return Err("packed Threat export architecture differs from checkpoint".into());
    }
    let groups = &state.dense.snapshot.weights;
    if !matches!(groups.len(), 10 | 12) { return Err("packed Threat export requires shared or pair L1".into()); }
    let (l1, l1_bias) = export_l1(arch, groups)?;
    let layout = bulletou_lib::sfnn2_threat::PackedLayout::new(s.width, s.threat_width,
        s.piece_rows, s.ek_rows, s.shared_piece_rows, s.threat_factorizer && !s.threat_square_factorize).map_err(str::to_owned)?;
    let folded;
    let ft = if s.threat_square_factorize {
        folded = fold_square_weights(layout, &state.ft.weights)?;
        &folded
    } else { &state.ft.weights };
    let weights = sfnn2_file::FloatWeights { ft, ft_bias: &state.ft.bias,
        l1: &l1,
        l1_bias: &l1_bias, l2: &groups[4], l2_bias: &groups[5],
        output: &groups[6], output_bias: &groups[7] };

    let mut name = path.file_name().ok_or("invalid nn.bin path")?.to_os_string(); name.push(".partial");
    let partial = path.with_file_name(name);
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&partial).map_err(|e| e.to_string())?;
    let result = (|| -> std::io::Result<()> {
        let mut out = std::io::BufWriter::new(file);
        sfnn2_file::write_compact_threat_network_from_float_clipped(&mut out, &arch.name(), layout, &weights,
            None, arch.stacks())?;
        out.flush()?;
        out.get_ref().sync_all()?;
        drop(out);
        std::fs::hard_link(&partial, path)
    })();
    let cleanup = std::fs::remove_file(&partial);
    result.map_err(|e| e.to_string())?;
    cleanup.map_err(|e| format!("nn.bin saved, but partial cleanup failed: {e}"))?;
    Ok(())
}

/// Project effective FT weights on a detached export copy. The factorizer is
/// applied only to piece rows; virtual rows and the live model are unchanged.
pub fn clip_export_ft(ft: &mut [f32], physical: usize, virtual_rows: usize, width: usize, factorized_rows: usize) -> Result<(), String> {
    let rows = physical.checked_add(virtual_rows).ok_or("FT export shape overflow")?;
    if virtual_rows == 0 || width == 0 || factorized_rows > physical || rows.checked_mul(width) != Some(ft.len()) {
        return Err("invalid FT export shape".into());
    }
    let limit = 127.0 / 256.0;
    for row in 0..physical {
        for col in 0..width {
            let i = row * width + col;
            let shared = if row < factorized_rows { ft[(physical + row % virtual_rows) * width + col] } else { 0.0 };
            let effective = ft[i] + shared;
            if !effective.is_finite() || !shared.is_finite() {
                return Err("non-finite FT export weight".into());
            }
            ft[i] = effective.clamp(-limit, limit) - shared;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_clip_preserves_live_weights_and_only_factors_piece_rows() {
        let live = vec![0.7, -0.7, 0.45, -0.45, 0.8, -0.8, 0.1, -0.1];
        let mut export = live.clone();
        clip_export_ft(&mut export, 3, 1, 2, 2).unwrap();
        let limit = 127.0 / 256.0;
        for row in 0..3 {
            for col in 0..2 {
                let shared = if row < 2 { live[6 + col] } else { 0.0 };
                assert!(((export[row * 2 + col] + shared) - (live[row * 2 + col] + shared).clamp(-limit, limit)).abs() < 1e-6);
            }
        }
        assert_eq!(&export[6..], &live[6..]);
        assert_eq!(live, vec![0.7, -0.7, 0.45, -0.45, 0.8, -0.8, 0.1, -0.1]);
        assert!(clip_export_ft(&mut export, 3, 1, 2, 4).is_err());
        export[0] = f32::NAN;
        assert!(clip_export_ft(&mut export, 3, 1, 2, 2).is_err());
    }
}
