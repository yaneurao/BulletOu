//! SFNNv20 training runner initialization and checkpoint restoration.
use bulletou_cuda_cpp::{Context, sfnn2_checkpoint, sfnn2_ft, sfnn2_runner};
use bulletou_lib::{sfnn2_file, sfnn2_init};
use bulletou_sfnn_arch::ReferenceArch;

/// Construct the same runner for a fresh run or a scheduled resume.
pub fn make_sfnn2_runner(
    ctx: &Context, arch: ReferenceArch, batch: usize, active: usize, seed: u64,
    state: Option<&sfnn2_checkpoint::Checkpoint>, pair: bool,
) -> Result<sfnn2_runner::Runner, String> {
    let factorizer = sfnn2_ft::Factorizer { base: arch.rows(), virtual_rows: 1629, alpha: 1.0 };
    let fresh;
    let groups = if let Some(state) = state {
        if state.shape.batch != batch || state.shape.active != active
            || state.shape.rows != arch.rows() + 1629 || state.shape.width != arch.width()
            || state.shape.stacks != arch.stacks() || state.snapshot.weights.len() != if pair { 12 } else { 10 }
            || state.snapshot.ft_factorizer != Some(factorizer)
        {
            return Err("SFNNv20 checkpoint architecture, factorizer or batch layout differs".into());
        }
        &state.snapshot.weights
    } else {
        let mut initial = sfnn2_init::InitialModel::new(sfnn2_init::Shape {
            physical_rows: arch.rows(), virtual_rows: 1629, width: arch.width(),
            stacks: arch.stacks(), shared_l1: true,
        }, seed).map_err(str::to_owned)?.groups;
        if pair {
            let axes = arch.pair_axes()?;
            initial.push(vec![0.0; axes * 16 * arch.width()]);
            initial.push(vec![0.0; axes * 16]);
        }
        fresh = initial;
        &fresh
    };
    let init = sfnn2_runner::InitialWeights {
        ft: &groups[0], ft_bias: &groups[1], l1: &groups[2], l1_bias: &groups[3],
        l2: &groups[4], l2_bias: &groups[5], output: &groups[6], output_bias: &groups[7],
    };
    let mut runner = sfnn2_runner::Runner::new_with_factorizer(ctx, batch, active, arch.rows() + 1629,
        arch.width(), arch.stacks(), init, Some(factorizer)).map_err(|e| e.to_string())?
        .with_shared_l1(ctx, &groups[8], &groups[9]).map_err(|e| e.to_string())?;
    if pair { runner = runner.with_pair_l1(ctx, &groups[10], &groups[11]).map_err(|e| e.to_string())?; }
    if let Some(state) = state {
        runner.restore(ctx, &state.snapshot).map_err(|e| e.to_string())?;
    }
    Ok(runner)
}

/// Build a compact Threat runner from a fresh initialization or a validated
/// packed checkpoint.
pub fn make_sfnn2_packed_runner(
    ctx: &Context, arch: ReferenceArch, batch: usize, active: usize, seed: u64,
    threat_width: usize, threat_factorizer: bool, threat_square_factorize: bool, pair: bool,
    state: Option<&bulletou_cuda_cpp::sfnn2_packed_checkpoint::PackedCheckpoint>,
) -> Result<sfnn2_runner::Runner, String> {
    use bulletou_cuda_cpp::sfnn2_threat::PackedFtShape;
    use bulletou_lib::sfnn2_threat::PackedLayout;
    if !arch.is_cyf() { return Err("partial Threat requires a CYF ThreatFull architecture".into()); }
    let piece_rows = sfnn2_file::FT_ROWS;
    let ek_rows = arch.ek_rows();
    let layout = PackedLayout::new(arch.width(), threat_width, piece_rows, ek_rows, 1629, threat_factorizer)
        .map_err(str::to_owned)?;
    let shape = PackedFtShape { batch, active, width: arch.width(), threat_width, piece_rows, ek_rows,
        shared_piece_rows: 1629, threat_factorizer, threat_square_factorize, fake_quant: false };
    let initial;
    let groups = if let Some(state) = state {
        if state.dense.shape.batch != batch || state.dense.shape.active != active ||
            state.dense.shape.width != arch.width() || state.dense.shape.stacks != arch.stacks() ||
            state.dense.snapshot.weights.len() != if pair { 12 } else { 10 } {
            return Err("packed Threat checkpoint architecture or L1 factorizer differs".into());
        }
        let mut expected = shape; expected.fake_quant = state.ft.shape.fake_quant;
        if state.ft.shape != expected { return Err("packed Threat checkpoint FT layout differs".into()); }
        &state.dense.snapshot.weights
    } else {
        let mut model = sfnn2_init::InitialModel::new_with_partial_threat_h2(sfnn2_init::Shape {
            physical_rows: arch.rows(), virtual_rows: 1629, width: arch.width(),
            stacks: arch.stacks(), shared_l1: true,
        }, layout, seed, arch.h2()).map_err(str::to_owned)?;
        if threat_square_factorize { model.groups[0].resize(layout.elements + 55584 * threat_width, 0.0); }
        if pair {
            let axes = arch.pair_axes()?;
            model.groups.push(vec![0.0; axes * 16 * arch.width()]);
            model.groups.push(vec![0.0; axes * 16]);
        }
        initial = model.groups;
        &initial
    };
    let (ft, bias) = state.map_or((&groups[0][..], &groups[1][..]), |s| (&s.ft.weights[..], &s.ft.bias[..]));
    let init = sfnn2_runner::InitialWeights { ft: &[], ft_bias: &[], l1: &groups[2], l1_bias: &groups[3],
        l2: &groups[4], l2_bias: &groups[5], output: &groups[6], output_bias: &groups[7] };
    let mut runner = sfnn2_runner::Runner::new_with_packed_threat(ctx, shape, arch.stacks(), ft, bias, init)
        .map_err(|e| e.to_string())?.with_shared_l1(ctx, &groups[8], &groups[9]).map_err(|e| e.to_string())?;
    if pair { runner = runner.with_pair_l1(ctx, &groups[10], &groups[11]).map_err(|e| e.to_string())?; }
    if let Some(state) = state { runner.restore_packed_checkpoint(ctx, state).map_err(|e| e.to_string())?; }
    Ok(runner)
}


use bulletou_lib::game::inputs::{ShogiHalfKaHm1, ShogiHalfKaHm2, ShogiHalfKaHm2Cyf, ShogiHalfKaHm2CyfOptions, ShogiHalfKa2, ShogiKa2};
use bulletou_sfnn_arch::CudaCppSfnnFeatureKind;

// Compile the loader once per input type. Only the callback once per batch
// is dynamically dispatched; feature extraction stays statically dispatched.
pub fn dispatch_sfnn_teacher_batches(
    feature_kind: CudaCppSfnnFeatureKind,
    config: &bulletou_lib::value::SfnnTeacherBatchConfig<'_>,
    batch_count: usize,
    single_epoch: bool,
    visitor: &mut dyn FnMut(bulletou_lib::value::SfnnTeacherBatch) -> Result<(), String>,
) -> Result<usize, String> {
    use bulletou_lib::value::for_each_sfnn_teacher_fast_batch_packed as for_each_sfnn_teacher_fast_batch;
    use bulletou_lib::value::for_each_sfnn_teacher_fast_batch_single_epoch;

    match (feature_kind, single_epoch) {
        (CudaCppSfnnFeatureKind::CyfFull { symdedup }, false) => for_each_sfnn_teacher_fast_batch(
            ShogiHalfKaHm2CyfOptions::full_threat(symdedup), feature_kind.input_label(), config, batch_count, visitor),
        (CudaCppSfnnFeatureKind::CyfVariant(a), false) => for_each_sfnn_teacher_fast_batch(
            CudaCppSfnnFeatureKind::options(a), feature_kind.input_label(), config, batch_count, visitor),
        (CudaCppSfnnFeatureKind::CyfFull { symdedup }, true) => for_each_sfnn_teacher_fast_batch_single_epoch(
            ShogiHalfKaHm2CyfOptions::full_threat(symdedup), feature_kind.input_label(), config, batch_count, visitor),
        (CudaCppSfnnFeatureKind::CyfVariant(a), true) => for_each_sfnn_teacher_fast_batch_single_epoch(
            CudaCppSfnnFeatureKind::options(a), feature_kind.input_label(), config, batch_count, visitor),
        (CudaCppSfnnFeatureKind::Halfka2hmCyf | CudaCppSfnnFeatureKind::Halfka2hmCyfMixed, false) =>
            for_each_sfnn_teacher_fast_batch(ShogiHalfKaHm2Cyf, feature_kind.input_label(), config, batch_count, visitor),
        (CudaCppSfnnFeatureKind::Halfka2hmCyf | CudaCppSfnnFeatureKind::Halfka2hmCyfMixed, true) =>
            for_each_sfnn_teacher_fast_batch_single_epoch(ShogiHalfKaHm2Cyf, feature_kind.input_label(), config, batch_count, visitor),
        (CudaCppSfnnFeatureKind::Halfka1hm, false) => {
            for_each_sfnn_teacher_fast_batch(ShogiHalfKaHm1, feature_kind.input_label(), config, batch_count, visitor)
        }
        (CudaCppSfnnFeatureKind::Halfka2hm, false) => {
            for_each_sfnn_teacher_fast_batch(ShogiHalfKaHm2, feature_kind.input_label(), config, batch_count, visitor)
        }
        (CudaCppSfnnFeatureKind::Halfka2, false) => {
            for_each_sfnn_teacher_fast_batch(ShogiHalfKa2, feature_kind.input_label(), config, batch_count, visitor)
        }
        (CudaCppSfnnFeatureKind::Ka2, false) => {
            for_each_sfnn_teacher_fast_batch(ShogiKa2, feature_kind.input_label(), config, batch_count, visitor)
        }
        (CudaCppSfnnFeatureKind::Halfka1hm, true) => for_each_sfnn_teacher_fast_batch_single_epoch(
            ShogiHalfKaHm1,
            feature_kind.input_label(),
            config,
            batch_count,
            visitor,
        ),
        (CudaCppSfnnFeatureKind::Halfka2hm, true) => for_each_sfnn_teacher_fast_batch_single_epoch(
            ShogiHalfKaHm2,
            feature_kind.input_label(),
            config,
            batch_count,
            visitor,
        ),
        (CudaCppSfnnFeatureKind::Halfka2, true) => for_each_sfnn_teacher_fast_batch_single_epoch(
            ShogiHalfKa2,
            feature_kind.input_label(),
            config,
            batch_count,
            visitor,
        ),
        (CudaCppSfnnFeatureKind::Ka2, true) => for_each_sfnn_teacher_fast_batch_single_epoch(
            ShogiKa2,
            feature_kind.input_label(),
            config,
            batch_count,
            visitor,
        ),
    }
    .map_err(|e| e.to_string())
}

