//! Correctness-first SFNN2 dense CUDA path. Not yet used by the trainer.
use super::*;

/// Pure king-pair stacks use one axis per king. Progress and hand
/// combinations retain their existing checkpoint layouts.
pub fn pair_axes(stacks: usize) -> Option<usize> {
    match stacks {
        8 => Some(8),
        72 => Some(86),
        200 => Some(218),
        512 => Some(536),
        2048 => Some(828),
        9 | 16 | 25 | 64 | 81 | 169 | 441 | 841 => Some(2 * stacks.isqrt()),
        _ => None,
    }
}

/// A king pair shared over all hands plus each side's king and hand.
/// Equal stack counts can represent different factorizations.
pub fn hand_king_axes(k: usize, h: usize) -> Option<usize> {
    if !matches!(k, 3|4|5|8|9|13|21|29) || !matches!(h, 2|4|8|16|32) || k*k*h*h > 4096 {
        return None;
    }
    Some(2*k + 2*h + k*k)
}

pub(crate) fn is_hand_king(stacks: usize, axes: usize) -> bool {
    let side = stacks.isqrt();
    [2,4,8,16,32].into_iter().any(|h| {
        let k = side/h;
        hand_king_axes(k,h) == Some(axes) && k*k*h*h == stacks
    })
}

unsafe extern "C" {
    fn bulletou_sfnn2_pair_l1(ctx: *mut ffi::BulletOuCudaCppContext, residual: *mut ffi::BulletOuCudaCppF32Buffer,
        shared: *mut ffi::BulletOuCudaCppF32Buffer, axis: *mut ffi::BulletOuCudaCppF32Buffer,
        out: *mut ffi::BulletOuCudaCppF32Buffer, stride: usize, stacks: usize, mode: i32,
        quant: *mut ffi::BulletOuCudaCppF32Buffer) -> i32;
    fn bulletou_sfnn2_transpose_ft(ctx: *mut ffi::BulletOuCudaCppContext, input: *mut ffi::BulletOuCudaCppF32Buffer,
        output: *mut ffi::BulletOuCudaCppF32Buffer, batch: usize, width: usize) -> i32;
    fn bulletou_sfnn2_prepare_l1(ctx: *mut ffi::BulletOuCudaCppContext, weights: *mut ffi::BulletOuCudaCppF32Buffer,
        shared: *mut ffi::BulletOuCudaCppF32Buffer, output: *mut ffi::BulletOuCudaCppF32Buffer, inputs: usize, stacks: usize, fake: i32) -> i32;
    fn bulletou_sfnn2_l1_clip_shared(
        ctx: *mut ffi::BulletOuCudaCppContext,
        residual: *mut ffi::BulletOuCudaCppF32Buffer,
        shared: *mut ffi::BulletOuCudaCppF32Buffer,
        inputs: usize,
        stacks: usize,
    ) -> i32;
    fn bulletou_sfnn2_dense_reference(
        ctx: *mut ffi::BulletOuCudaCppContext,
        x: *mut ffi::BulletOuCudaCppF32Buffer,
        buckets: *mut ffi::BulletOuCudaCppI32Buffer,
        w1: *mut ffi::BulletOuCudaCppF32Buffer,
        b1: *mut ffi::BulletOuCudaCppF32Buffer,
        w2: *mut ffi::BulletOuCudaCppF32Buffer,
        b2: *mut ffi::BulletOuCudaCppF32Buffer,
        w3: *mut ffi::BulletOuCudaCppF32Buffer,
        b3: *mut ffi::BulletOuCudaCppF32Buffer,
        upstream: *mut ffi::BulletOuCudaCppF32Buffer,
        output: *mut ffi::BulletOuCudaCppF32Buffer,
        gx: *mut ffi::BulletOuCudaCppF32Buffer,
        gw1: *mut ffi::BulletOuCudaCppF32Buffer,
        gb1: *mut ffi::BulletOuCudaCppF32Buffer,
        gw2: *mut ffi::BulletOuCudaCppF32Buffer,
        gb2: *mut ffi::BulletOuCudaCppF32Buffer,
        gw3: *mut ffi::BulletOuCudaCppF32Buffer,
        gb3: *mut ffi::BulletOuCudaCppF32Buffer,
        batch: usize,
        inputs: usize,
        stacks: usize,
        qat: i32,
        shared_w: *mut ffi::BulletOuCudaCppF32Buffer,
        shared_b: *mut ffi::BulletOuCudaCppF32Buffer,
        gshared_w: *mut ffi::BulletOuCudaCppF32Buffer,
        gshared_b: *mut ffi::BulletOuCudaCppF32Buffer,
        cache: *mut ffi::BulletOuCudaCppF32Buffer,
        quant_w1: *mut ffi::BulletOuCudaCppF32Buffer,
        transposed: i32,
        rows: *mut ffi::BulletOuCudaCppF32Buffer, byte_rows: i32, draw: *mut L1Draw<'_>,
    ) -> i32;
}

pub(crate) fn pair_l1(ctx: &Context, residual: &F32Buffer, shared: &F32Buffer, axis: &F32Buffer,
    out: Option<&F32Buffer>, stride: usize, stacks: usize, mode: i32) -> Result<()> {
    check(unsafe { bulletou_sfnn2_pair_l1(ctx.as_ptr(), residual.as_ptr(), shared.as_ptr(), axis.as_ptr(),
        out.map_or(std::ptr::null_mut(), F32Buffer::as_ptr), stride, stacks, mode, std::ptr::null_mut()) })
}

/// Fold pair weights once, retaining FP32 for the fake-quantization escape value.
#[cfg(test)]
pub(crate) fn fold_pair_qat(ctx: &Context, residual: &F32Buffer, shared: &F32Buffer, axis: &F32Buffer,
    out: &F32Buffer, stride: usize, stacks: usize, quant: &F32Buffer) -> Result<()> {
    check(unsafe { bulletou_sfnn2_pair_l1(ctx.as_ptr(), residual.as_ptr(), shared.as_ptr(), axis.as_ptr(),
        out.as_ptr(), stride, stacks, 0, quant.as_ptr()) })
}

/// Fold individually clipped L1 weights. Saturate only the quantized view.
pub(crate) fn fold_bounded_pair(ctx: &Context, residual: &F32Buffer, shared: &F32Buffer, axis: &F32Buffer,
    out: &F32Buffer, stride: usize, stacks: usize, quant: Option<&F32Buffer>) -> Result<()> {
    check(unsafe { bulletou_sfnn2_pair_l1(ctx.as_ptr(), residual.as_ptr(), shared.as_ptr(), axis.as_ptr(),
        out.as_ptr(), stride, stacks, 4, quant.map_or(std::ptr::null_mut(), F32Buffer::as_ptr)) })
}

#[cfg(test)]
pub(crate) fn clip_and_fold_pair(ctx: &Context, residual: &F32Buffer, shared: &F32Buffer, axis: &F32Buffer,
    out: &F32Buffer, stride: usize, stacks: usize, quant: Option<&F32Buffer>) -> Result<()> {
    check(unsafe { bulletou_sfnn2_pair_l1(ctx.as_ptr(), residual.as_ptr(), shared.as_ptr(), axis.as_ptr(),
        out.as_ptr(), stride, stacks, 3, quant.map_or(std::ptr::null_mut(), F32Buffer::as_ptr)) })
}

pub struct SharedL1<'a> {
    pub weights: &'a F32Buffer,
    pub bias: &'a F32Buffer,
    /// Both gradient buffers are required when computing gradients.
    pub gradients: Option<SharedL1Gradients<'a>>,
}
pub struct SharedL1Gradients<'a> {
    pub weights: &'a F32Buffer,
    pub bias: &'a F32Buffer,
}

/// Clip residual L1 weights against bounds offset by the shared weights.
pub fn clip_l1_shared(
    ctx: &Context,
    residual: &F32Buffer,
    shared: &F32Buffer,
    inputs: usize,
    stacks: usize,
) -> Result<()> {
    check(unsafe { bulletou_sfnn2_l1_clip_shared(ctx.as_ptr(), residual.as_ptr(), shared.as_ptr(), inputs, stacks) })
}

pub struct Weights<'a> {
    pub w1: &'a F32Buffer,
    pub b1: &'a F32Buffer,
    pub w2: &'a F32Buffer,
    pub b2: &'a F32Buffer,
    pub w3: &'a F32Buffer,
    pub b3: &'a F32Buffer,
}
pub struct Gradients<'a> {
    pub upstream: &'a F32Buffer,
    pub input: &'a F32Buffer,
    pub w1: &'a F32Buffer,
    pub b1: &'a F32Buffer,
    pub w2: &'a F32Buffer,
    pub b2: &'a F32Buffer,
    pub w3: &'a F32Buffer,
    pub b3: &'a F32Buffer,
}

/// Computes the floating-point dense path. Gradients are overwritten, not accumulated.
/// Invalid bucket indexes produce NaN output and no gradients for that sample.
pub fn forward_backward(
    ctx: &Context,
    input: &F32Buffer,
    buckets: &I32Buffer,
    weights: Weights<'_>,
    output: &F32Buffer,
    gradients: Option<Gradients<'_>>,
    batch: usize,
    inputs: usize,
    stacks: usize,
) -> Result<()> {
    forward_backward_mode(ctx, input, buckets, weights, output, gradients, batch, inputs, stacks, false)
}

/// Quantized integer forward with an identity STE for weights and activations.
pub fn forward_backward_mode(
    ctx: &Context,
    input: &F32Buffer,
    buckets: &I32Buffer,
    weights: Weights<'_>,
    output: &F32Buffer,
    gradients: Option<Gradients<'_>>,
    batch: usize,
    inputs: usize,
    stacks: usize,
    qat: bool,
) -> Result<()> {
    forward_backward_shared(ctx, input, buckets, weights, output, gradients, batch, inputs, stacks, qat, None)
}

pub fn forward_backward_shared(
    ctx: &Context,
    input: &F32Buffer,
    buckets: &I32Buffer,
    weights: Weights<'_>,
    output: &F32Buffer,
    gradients: Option<Gradients<'_>>,
    batch: usize,
    inputs: usize,
    stacks: usize,
    qat: bool,
    shared: Option<SharedL1<'_>>,
) -> Result<()> {
    forward_backward_shared_cached(ctx, input, buckets, weights, output, gradients, batch, inputs, stacks, qat, shared, None)
}

// Forward and backward must use identical inputs, weights, buckets and QAT mode.
pub(crate) fn forward_backward_shared_cached(
    ctx: &Context, input: &F32Buffer, buckets: &I32Buffer, weights: Weights<'_>,
    output: &F32Buffer, gradients: Option<Gradients<'_>>, batch: usize, inputs: usize,
    stacks: usize, qat: bool, shared: Option<SharedL1<'_>>, cache: Option<&F32Buffer>,
) -> Result<()> {
    forward_backward_shared_prepared(ctx, input, buckets, weights, output, gradients, batch, inputs, stacks, qat, shared, cache, None)
}

#[cfg(test)]
pub(crate) fn prepare_l1(ctx: &Context, weights: &F32Buffer, shared: Option<&F32Buffer>, output: &F32Buffer,
    inputs: usize, stacks: usize) -> Result<()> {
    prepare_l1_mode(ctx, weights, shared, output, inputs, stacks, false)
}
pub(crate) fn prepare_l1_mode(ctx: &Context, weights: &F32Buffer, shared: Option<&F32Buffer>, output: &F32Buffer,
    inputs: usize, stacks: usize, fake: bool) -> Result<()> {
    check(unsafe { bulletou_sfnn2_prepare_l1(ctx.as_ptr(), weights.as_ptr(),
        shared.map_or(std::ptr::null_mut(), F32Buffer::as_ptr), output.as_ptr(), inputs, stacks, i32::from(fake)) })
}

pub(crate) fn forward_backward_shared_prepared(
    ctx: &Context, input: &F32Buffer, buckets: &I32Buffer, weights: Weights<'_>,
    output: &F32Buffer, gradients: Option<Gradients<'_>>, batch: usize, inputs: usize,
    stacks: usize, qat: bool, shared: Option<SharedL1<'_>>, cache: Option<&F32Buffer>, quant_w1: Option<&F32Buffer>,
) -> Result<()> {
    forward_backward_shared_prepared_layout(ctx, input, buckets, weights, output, gradients, batch, inputs, stacks, qat, shared, cache, quant_w1, false)
}

pub(crate) fn transpose_ft(ctx: &Context, input: &F32Buffer, output: &F32Buffer, batch: usize, width: usize) -> Result<()> {
    check(unsafe { bulletou_sfnn2_transpose_ft(ctx.as_ptr(), input.as_ptr(), output.as_ptr(), batch, width) })
}

pub(crate) fn forward_backward_shared_prepared_layout(
    ctx: &Context, input: &F32Buffer, buckets: &I32Buffer, weights: Weights<'_>,
    output: &F32Buffer, gradients: Option<Gradients<'_>>, batch: usize, inputs: usize,
    stacks: usize, qat: bool, shared: Option<SharedL1<'_>>, cache: Option<&F32Buffer>, quant_w1: Option<&F32Buffer>, transposed: bool,
) -> Result<()> {
    forward_backward_shared_mode(ctx, input, buckets, weights, output, gradients, batch, inputs, stacks,
        i32::from(qat), shared, cache, quant_w1, transposed)
}
pub(crate) fn forward_backward_shared_mode(
    ctx: &Context, input: &F32Buffer, buckets: &I32Buffer, weights: Weights<'_>,
    output: &F32Buffer, gradients: Option<Gradients<'_>>, batch: usize, inputs: usize,
    stacks: usize, qat_mode: i32, shared: Option<SharedL1<'_>>, cache: Option<&F32Buffer>, quant_w1: Option<&F32Buffer>, transposed: bool,
) -> Result<()> {
    forward_backward_with_rows(ctx, input, buckets, weights, output, gradients, batch, inputs, stacks,
        qat_mode, shared, cache, quant_w1, transposed, None, false)
}

// Optional row-major copy of the same FT activations, retained by packed FT.
pub(crate) fn forward_backward_with_rows(
    ctx: &Context, input: &F32Buffer, buckets: &I32Buffer, weights: Weights<'_>,
    output: &F32Buffer, gradients: Option<Gradients<'_>>, batch: usize, inputs: usize,
    stacks: usize, qat_mode: i32, shared: Option<SharedL1<'_>>, cache: Option<&F32Buffer>, quant_w1: Option<&F32Buffer>, transposed: bool,
    rows: Option<&F32Buffer>, byte_rows: bool,
) -> Result<()> {
    forward_backward_draw(ctx, input, buckets, weights, output, gradients, batch, inputs, stacks,
        qat_mode, shared, cache, quant_w1, transposed, rows, byte_rows, None)
}

// Lifetimes keep the FT runner buffers alive while dense backward selects rows.
#[repr(C)]
pub(super) struct L1Draw<'a> {
    factors: *mut ffi::BulletOuCudaCppF32Buffer,
    state: *mut ffi::BulletOuCudaCppI32Buffer,
    scratch: *mut ffi::BulletOuCudaCppF32Buffer,
    seed: u64, step: u64, keep: f32, selected: i32,
    pub(super) defer_gx: i32, pub(super) deferred_stacks: i32,
    _borrow: std::marker::PhantomData<&'a ()>,
}

impl<'a> L1Draw<'a> {
    pub(super) fn new(factors: &'a F32Buffer, state: &'a I32Buffer, scratch: &'a F32Buffer,
        seed: u64, step: u64, keep: f32) -> Self {
        Self { factors: factors.as_ptr(), state: state.as_ptr(), scratch: scratch.as_ptr(),
            seed, step, keep, selected: 0, defer_gx: 0, deferred_stacks: 0, _borrow: std::marker::PhantomData }
    }
    pub(super) fn deferred() -> Self {
        Self { factors: std::ptr::null_mut(), state: std::ptr::null_mut(), scratch: std::ptr::null_mut(),
            seed: 0, step: 0, keep: 1.0, selected: 0, defer_gx: 1, deferred_stacks: 0,
            _borrow: std::marker::PhantomData }
    }
    pub(super) fn selected(&self) -> bool { self.selected != 0 }
}

pub(crate) fn forward_backward_draw(
    ctx: &Context, input: &F32Buffer, buckets: &I32Buffer, weights: Weights<'_>,
    output: &F32Buffer, gradients: Option<Gradients<'_>>, batch: usize, inputs: usize,
    stacks: usize, qat_mode: i32, shared: Option<SharedL1<'_>>, cache: Option<&F32Buffer>, quant_w1: Option<&F32Buffer>, transposed: bool,
    rows: Option<&F32Buffer>, byte_rows: bool, draw: Option<&mut L1Draw<'_>>,
) -> Result<()> {
    if gradients.is_some() && shared.as_ref().is_some_and(|s| s.gradients.is_none()) {
        return Err(CudaCppError::message("SFNNv20 shared L1 gradients are required"));
    }
    let ptr = |v: Option<&F32Buffer>| v.map_or(std::ptr::null_mut(), F32Buffer::as_ptr);
    // The CUDA entry point validates device ownership, lengths, and shape.
    check(unsafe {
        bulletou_sfnn2_dense_reference(
            ctx.as_ptr(),
            input.as_ptr(),
            buckets.as_ptr(),
            weights.w1.as_ptr(),
            weights.b1.as_ptr(),
            weights.w2.as_ptr(),
            weights.b2.as_ptr(),
            weights.w3.as_ptr(),
            weights.b3.as_ptr(),
            ptr(gradients.as_ref().map(|g| g.upstream)),
            output.as_ptr(),
            ptr(gradients.as_ref().map(|g| g.input)),
            ptr(gradients.as_ref().map(|g| g.w1)),
            ptr(gradients.as_ref().map(|g| g.b1)),
            ptr(gradients.as_ref().map(|g| g.w2)),
            ptr(gradients.as_ref().map(|g| g.b2)),
            ptr(gradients.as_ref().map(|g| g.w3)),
            ptr(gradients.as_ref().map(|g| g.b3)),
            batch,
            inputs,
            stacks,
            qat_mode,
            ptr(shared.as_ref().map(|s| s.weights)),
            ptr(shared.as_ref().map(|s| s.bias)),
            ptr(shared.as_ref().and_then(|s| s.gradients.as_ref()).map(|g| g.weights)),
            ptr(shared.as_ref().and_then(|s| s.gradients.as_ref()).map(|g| g.bias)),
            ptr(cache),
            ptr(quant_w1),
            i32::from(transposed),
            ptr(rows), i32::from(byte_rows), draw.map_or(std::ptr::null_mut(), |d| d),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires CUDA"]
    fn qat_row_dot_matches_float_accumulation_and_fallbacks() {
        let ctx = Context::new(0).unwrap();
        let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
        for h2 in [32, 64] {
            let (batch, inputs, stacks) = (17, 1536, 6);
            let mut rows: Vec<_> = (0..batch*inputs).map(|i| ((i*11)%37) as f32 / 128.).collect();
            rows[..inputs].fill(127./128.); // partial-sum bound
            rows[6*inputs+8] = 0.013; // off grid
            let x = f(&rows);
            let buckets = I32Buffer::from_host(&ctx, &(0..batch as i32).map(|i| i%stacks as i32).collect::<Vec<_>>()).unwrap();
            let mut weights: Vec<_> = (0..stacks*16*inputs).map(|i| ((i*7%31) as f32-15.) / 128.).collect();
            weights[16*inputs+13] = 1.5; // out-of-range weight sentinel
            let w1=f(&weights); let b1=f(&vec![0.012;stacks*16]);
            let varied = |n: usize| (0..n).map(|i| ((i*17%53) as f32-26.)/256.).collect::<Vec<_>>();
            let w2=f(&varied(stacks*h2*32)); let b2=f(&varied(stacks*h2));
            let mut head=varied(stacks*(32+2*h2));
            head[2*(32+2*h2)+31] = -4.; // parallel bound
            head[3*(32+2*h2)+32+h2] = 513./128.; // serial weight fallback
            let w3=f(&head); let b3=f(&[0.,0.,0.,0.,2048.,0.125]); // serial bias fallback
            let quant=F32Buffer::new(&ctx,weights.len()/4).unwrap();
            prepare_l1_mode(&ctx,&w1,None,&quant,inputs,stacks,true).unwrap();
            // The non-grid row exercises only the floating-point path.
            let mut words = vec![0.0f32; rows.len()];
            for (word, chunk) in words.iter_mut().zip(rows.chunks_exact(4)) {
                let bytes = std::array::from_fn(|i| (chunk[i]*128.) as u8);
                *word = f32::from_bits(u32::from_le_bytes(bytes));
            }
            let packed = f(&words);
            let run = |fast: bool, bytes: bool| {
                let x = if bytes { &packed } else { &x };
                let out=F32Buffer::new(&ctx,batch).unwrap();
                let cache=F32Buffer::new(&ctx,batch*(49+3*h2)).unwrap();
                // A finite marker from an earlier batch must never suppress fallback.
                cache.fill(&ctx, 123.0).unwrap();
                forward_backward_with_rows(&ctx,&x,&buckets,
                    Weights {w1:&w1,b1:&b1,w2:&w2,b2:&b2,w3:&w3,b3:&b3},
                    &out,None,batch,inputs,stacks,2,None,Some(&cache),Some(&quant),false,fast.then_some(x),bytes).unwrap();
                (out.download(&ctx).unwrap(), cache.download(&ctx).unwrap())
            };
            // Engine-integer validation shares only the L1 dot product with
            // QAT. Test both shifts, both skip units and every cached output
            // against direct on-the-fly quantization, including fallback rows.
            prepare_l1_mode(&ctx,&w1,None,&quant,inputs,stacks,false).unwrap();
            let integer = |fast: bool| {
                let out = F32Buffer::new(&ctx, batch).unwrap();
                let cache = F32Buffer::new(&ctx, batch*(49+3*h2)).unwrap();
                cache.fill(&ctx, 123.0).unwrap();
                forward_backward_with_rows(&ctx,&x,&buckets,
                    Weights {w1:&w1,b1:&b1,w2:&w2,b2:&b2,w3:&w3,b3:&b3},
                    &out,None,batch,inputs,stacks,1,None,Some(&cache),fast.then_some(&quant),
                    false,fast.then_some(&x),false).unwrap();
                (out.download(&ctx).unwrap(), cache.download(&ctx).unwrap())
            };
            assert_eq!(integer(true), integer(false));
            prepare_l1_mode(&ctx,&w1,None,&quant,inputs,stacks,true).unwrap();
            let (fast, cached) = run(true, false);
            let (reference, expected) = run(false, false);
            let (byte_out, byte_cache) = run(true, true);
            for sample in 0..batch {
                if sample == 6 { continue; }
                assert_eq!(byte_out[sample].to_bits(), reference[sample].to_bits());
                let stride = 49+3*h2;
                for i in sample*stride..(sample+1)*stride {
                    assert_eq!(byte_cache[i].to_bits(), expected[i].to_bits(), "h2={h2} index={i}");
                }
            }
            for (i,(x,y)) in fast.iter().chain(&cached).zip(reference.iter().chain(&expected)).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "h2={h2} index={i} fast={x} reference={y}");
            }
        }
    }

    #[test]
    fn dense_16_64_last_unit_has_correct_forward_and_gradient() {
        let ctx = Context::new(0).unwrap();
        let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
        let x = f(&[0.25, 0.5]); let buckets = I32Buffer::from_host(&ctx, &[0]).unwrap();
        let w1 = f(&vec![0.0;32]); let b1 = f(&vec![0.5;16]);
        let w2 = f(&vec![0.0;2048]); let b2 = f(&vec![0.5;64]);
        let mut output_w = vec![0.0;160]; output_w[32+63] = 0.25; output_w[32+64+63] = 0.5;
        let w3 = f(&output_w); let b3 = f(&[0.0]); let out = F32Buffer::new(&ctx,1).unwrap();
        let g = f(&[1.0]); let gx = F32Buffer::new(&ctx,2).unwrap();
        let gw1 = F32Buffer::new(&ctx,32).unwrap(); let gb1 = F32Buffer::new(&ctx,16).unwrap();
        let gw2 = F32Buffer::new(&ctx,2048).unwrap(); let gb2 = F32Buffer::new(&ctx,64).unwrap();
        let gw3 = F32Buffer::new(&ctx,160).unwrap(); let gb3 = F32Buffer::new(&ctx,1).unwrap();
        forward_backward(&ctx,&x,&buckets,Weights { w1:&w1,b1:&b1,w2:&w2,b2:&b2,w3:&w3,b3:&b3 },&out,
            Some(Gradients { upstream:&g,input:&gx,w1:&gw1,b1:&gb1,w2:&gw2,b2:&gb2,w3:&gw3,b3:&gb3 }),1,2,1).unwrap();
        assert!((out.download(&ctx).unwrap()[0]-0.3125).abs()<1e-6);
        assert!((gb2.download(&ctx).unwrap()[63]-0.75).abs()<1e-6);
        assert!((gw3.download(&ctx).unwrap()[159]-0.5).abs()<1e-6);
    }
    #[test]
    fn dense_16_64_agrees_with_16_32_when_extra_units_are_zero() {
        let ctx=Context::new(0).unwrap();
        let f=|v:&[f32]| F32Buffer::from_host(&ctx,v).unwrap();
        let x=f(&[0.25,0.5]); let bucket=I32Buffer::from_host(&ctx,&[0]).unwrap();
        let w1=f(&vec![0.02;32]); let b1=f(&vec![0.1;16]);
        let w2_32=f(&vec![0.02;1024]); let b2_32=f(&vec![0.1;32]);
        let mut w2=vec![0.0;2048]; w2[..1024].fill(0.02);
        let mut b2=vec![0.0;64]; b2[..32].fill(0.1);
        let w2_64=f(&w2); let b2_64=f(&b2);
        let w3_32=f(&vec![0.03;96]); let mut w3=vec![0.0;160];
        w3[..64].fill(0.03); w3[96..128].fill(0.03);
        let w3_64=f(&w3); let b3=f(&[0.0]);
        for mode in 0..=2 {
            let mut outputs=Vec::new();
            for h2 in [32,64] {
                let out=F32Buffer::new(&ctx,1).unwrap(); let cache=F32Buffer::new(&ctx,49+3*h2).unwrap();
                let g=f(&[1.0]); let gx=F32Buffer::new(&ctx,2).unwrap();
                let gw1=F32Buffer::new(&ctx,32).unwrap(); let gb1=F32Buffer::new(&ctx,16).unwrap();
                let gw2=F32Buffer::new(&ctx,32*h2).unwrap(); let gb2=F32Buffer::new(&ctx,h2).unwrap();
                let gw3=F32Buffer::new(&ctx,32+2*h2).unwrap(); let gb3=F32Buffer::new(&ctx,1).unwrap();
                let (w2,b2,w3)=if h2==32 { (&w2_32,&b2_32,&w3_32) } else { (&w2_64,&b2_64,&w3_64) };
                let weights=|| Weights{w1:&w1,b1:&b1,w2,b2,w3,b3:&b3};
                forward_backward_shared_mode(&ctx,&x,&bucket,weights(),&out,None,1,2,1,mode,None,Some(&cache),None,false).unwrap();
                forward_backward_shared_mode(&ctx,&x,&bucket,weights(),&out,Some(Gradients{upstream:&g,input:&gx,w1:&gw1,b1:&gb1,w2:&gw2,b2:&gb2,w3:&gw3,b3:&gb3}),1,2,1,mode,None,Some(&cache),None,false).unwrap();
                outputs.push((out.download(&ctx).unwrap()[0],gb1.download(&ctx).unwrap(),gb2.download(&ctx).unwrap()));
            }
            assert!((outputs[0].0-outputs[1].0).abs()<1e-6, "mode {mode}");
            for (a,b) in outputs[0].1.iter().zip(&outputs[1].1) { assert!((a-b).abs()<1e-6, "mode {mode}"); }
            for (a,b) in outputs[0].2.iter().zip(&outputs[1].2[..32]) { assert!((a-b).abs()<1e-6, "mode {mode}"); }
        }
    }
    // Isolate the environment-controlled kernels in separate processes, so the
    // comparison is safe even when the test harness runs tests concurrently.
    #[test]
    fn reuse_input_forward_matches_reference() {
        let run = |reuse: bool| {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command.args(["--exact", "sfnn2_dense::tests::reuse_input_forward_fixture", "--ignored", "--nocapture"])
                .env("BULLETOU_SFNN2_L1_REUSE_REFERENCE", "1");
            if reuse { command.env("BULLETOU_SFNN2_L1_REUSE_INPUT", "1"); }
            else { command.env_remove("BULLETOU_SFNN2_L1_REUSE_INPUT"); }
            let result = command.output().unwrap();
            assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
            let text = String::from_utf8(result.stdout).unwrap();
            text.lines().find_map(|line| line.split_once("DENSE_BITS:").map(|(_, bits)| bits.to_owned())).unwrap()
        };
        assert_eq!(run(false), run(true));
    }

    #[test]
    #[ignore = "fixture invoked in isolated processes by reuse_input_forward_matches_reference"]
    fn reuse_input_forward_fixture() {
        let ctx = Context::new(0).unwrap();
        let mut bits = Vec::new();
        for inputs in [1024, 1536, 2048, 2304] {
          for h2 in [32, 64] {
            let (batch, stacks) = (3, 2);
            let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
            let mut x_host: Vec<f32> = (0..batch*inputs).map(|i| (i % 101) as f32 / 128.0).collect();
            x_host[batch*3+1] = f32::NAN;
            let x = f(&x_host);
            let buckets = I32Buffer::from_host(&ctx, &[0, 1, -1]).unwrap();
            let mut w1_host: Vec<f32> = (0..stacks*16*inputs).map(|i| ((i % 23) as f32-11.0)/256.0).collect();
            w1_host[2] = 1.5;
            let w1=f(&w1_host); let b1=f(&vec![0.1;stacks*16]);
            let mut w2_host=vec![0.03;stacks*32*h2]; w2_host[0]=2.5; w2_host[1]=-2.5;
            let mut w3_host=vec![0.02;stacks*(32+2*h2)]; w3_host[0]=1.5; w3_host[1]=-1.5;
            let w2=f(&w2_host); let b2=f(&vec![0.04;stacks*h2]);
            let w3=f(&w3_host); let b3=f(&vec![0.0;stacks]);
            let shared_w=f(&vec![0.01;16*inputs]); let shared_b=f(&vec![0.02;16]);
            for use_shared in [false, true] {
                let quant=F32Buffer::new(&ctx,(stacks*16*inputs+3)/4).unwrap();
                prepare_l1_mode(&ctx,&w1,use_shared.then_some(&shared_w),&quant,inputs,stacks,true).unwrap();
              for mode in [0,2] {
                for use_quant in if mode == 0 { vec![false] } else { vec![false, true] } {
                    let out=F32Buffer::new(&ctx,batch).unwrap();
                    let cache=F32Buffer::new(&ctx,batch*(49+3*h2)).unwrap(); cache.fill(&ctx,0.0).unwrap();
                    forward_backward_shared_mode(&ctx,&x,&buckets,
                        Weights {w1:&w1,b1:&b1,w2:&w2,b2:&b2,w3:&w3,b3:&b3},
                        &out,None,batch,inputs,stacks,mode,
                        use_shared.then_some(SharedL1 { weights:&shared_w,bias:&shared_b,gradients:None }),
                        Some(&cache),use_quant.then_some(&quant),true).unwrap();
                    bits.extend(out.download(&ctx).unwrap().into_iter().map(f32::to_bits));
                    bits.extend(cache.download(&ctx).unwrap().into_iter().map(f32::to_bits));
                    let upstream=f(&[0.25,-0.5,0.75]);
                    let grads=[batch*inputs,stacks*16*inputs,stacks*16,stacks*32*h2,stacks*h2,stacks*(32+2*h2),stacks]
                        .map(|n| F32Buffer::new(&ctx,n).unwrap());
                    let shared_gw=F32Buffer::new(&ctx,16*inputs).unwrap(); let shared_gb=F32Buffer::new(&ctx,16).unwrap();
                    forward_backward_shared_mode(&ctx,&x,&buckets,
                        Weights {w1:&w1,b1:&b1,w2:&w2,b2:&b2,w3:&w3,b3:&b3}, &out,
                        Some(Gradients {upstream:&upstream,input:&grads[0],w1:&grads[1],b1:&grads[2],
                            w2:&grads[3],b2:&grads[4],w3:&grads[5],b3:&grads[6]}), batch,inputs,stacks,mode,
                        use_shared.then_some(SharedL1 {weights:&shared_w,bias:&shared_b,
                            gradients:Some(SharedL1Gradients {weights:&shared_gw,bias:&shared_gb})}),
                        Some(&cache),use_quant.then_some(&quant),true).unwrap();
                    for grad in &grads { bits.extend(grad.download(&ctx).unwrap().into_iter().map(f32::to_bits)); }
                    if use_shared {
                        bits.extend(shared_gw.download(&ctx).unwrap().into_iter().map(f32::to_bits));
                        bits.extend(shared_gb.download(&ctx).unwrap().into_iter().map(f32::to_bits));
                    }
                }
              }
            }
          }
        }
        println!("DENSE_BITS:{}", bits.iter().map(|v| format!("{v:08x}")).collect::<String>());
    }
    #[test]
    fn tiled_l1_gradients_match_reference_with_irregular_buckets() {
        let ctx = Context::new(0).unwrap();
        let full_batch = std::env::var_os("BULLETOU_SFNN2_L1_TEST_FULL_BATCH").is_some();
        for qat in [0, 2] {
        // Exercise both input layouts with the same dimensions, including
        // a partial final tile and the largest bucket reduction split.
        for (inputs, rows) in if full_batch { vec![(1536, false), (1536, true)] } else {
            vec![(132, false), (132, true), (256, true), (768, true), (1024, false),
                 // Sparse row tiles, including an odd number of 64-column blocks.
                 (1600, true), (4096, true),
                 (1536, true), (1536, false), (2048, false), (2304, true)]
        } {
        for h2 in if full_batch { vec![64] } else if inputs == 1536 { vec![32,64] } else { vec![32] } {
            let (batch, stacks) = if full_batch { (65536,16) } else if inputs == 256 { (65*128,65) } else {
                // Exercise each reduction split, including sparse bucket sets.
                (1025, match inputs { 132 | 1600 | 4096 => 72, 768 => 16, 1024 => 8, _ => 4 })
            };
            let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
            let mut host_x: Vec<f32> = (0..batch * inputs).map(|i| (i % 17) as f32 / 128.0).collect();
            host_x[if rows { 15*inputs+3 } else { batch*3+15 }] = f32::NAN;
            let x = f(&host_x);
            // Exercise an unsplit bucket at the threshold, a split bucket just
            // above it, a heavily populated bucket, invalid and empty buckets.
            let buckets: Vec<i32> = (0..batch).map(|i| if full_batch {
                if i % 101 == 0 { -1 } else if i < batch * 3 / 4 { 0 } else { 1 + (i % 15) as i32 }
            }
                else if i < 64 { 1 } else if i < 129 { 2 }
                else if i % 101 == 0 { -1 } else { 0 }).collect();
            let buckets = I32Buffer::from_host(&ctx, &buckets).unwrap();
            let mut w1_host: Vec<f32> = (0..stacks*16*inputs).map(|i| ((i % 11) as f32 - 5.0) / 256.0).collect();
            w1_host[0] = 2.1;
            if qat == 2 && inputs >= 1536 {
                // Row 0 of bucket 2 exceeds the exact integer sum bound.
                for (i, w) in w1_host[32*inputs..33*inputs].iter_mut().enumerate() {
                    *w = (127 - i%13) as f32 / 128.0;
                }
            }
            let w1 = f(&w1_host);
            let b1 = f(&vec![0.1; stacks*16]);
            // Distinguish every lane, both L2 groups and both activation branches.
            // Uniform weights can conceal a wrong broadcast or a swapped column.
            let varied = |n: usize, period: usize| f(&(0..n)
                .map(|i| ((i * 17 % period) as f32 - (period/2) as f32) / 512.0).collect::<Vec<_>>());
            let w2 = varied(stacks*32*h2, 43);
            let b2 = varied(stacks*h2, 53);
            let w3 = varied(stacks*(32+2*h2), 61);
            let b3 = f(&vec![0.0; stacks]);
            let upstream = f(&(0..batch).map(|i| ((i % 13) as f32 - 6.0) / 128.0).collect::<Vec<_>>());
            let output = F32Buffer::new(&ctx, batch).unwrap();
            let cache = F32Buffer::new(&ctx, batch * (49+3*h2)).unwrap();
            let quant = F32Buffer::new(&ctx, (stacks*16*inputs+3)/4).unwrap();
            prepare_l1_mode(&ctx, &w1, None, &quant, inputs, stacks, true).unwrap();
            let make_grads = || [batch*inputs, stacks*16*inputs, stacks*16, stacks*32*h2,
                stacks*h2, stacks*(32+2*h2), stacks].map(|n| F32Buffer::new(&ctx,n).unwrap());
            let fast = make_grads();
            let reference = make_grads();
            // Run the fast QAT row path on the packed FT representation;
            // leave the reference inputs as floats, including invalid samples.
            let packed = (rows && qat == 2).then(|| {
                let mut words = vec![0.0f32; host_x.len()];
                for (word, chunk) in words.iter_mut().zip(host_x.chunks_exact(4)) {
                    let bytes = std::array::from_fn(|i| if chunk[i].is_nan() { 255 } else { (chunk[i]*128.) as u8 });
                    *word = f32::from_bits(u32::from_le_bytes(bytes));
                }
                f(&words)
            });
            let run_draw = |grads: Option<&[F32Buffer; 7]>, cached: Option<&F32Buffer>, draw: Option<&mut L1Draw<'_>>| {
                // A prior update may leave arbitrary data, even in empty buckets.
                if let Some(g) = grads {
                    for buffer in &g[1..] { buffer.fill(&ctx,123.).unwrap(); }
                }
                let bytes = packed.as_ref().filter(|_| cached.is_some());
                let input = bytes.unwrap_or(&x);
                forward_backward_draw(
                &ctx, input, &buckets, Weights { w1: &w1, b1: &b1, w2: &w2, b2: &b2, w3: &w3, b3: &b3 },
                &output, grads.map(|g| Gradients { upstream: &upstream, input: &g[0], w1: &g[1], b1: &g[2],
                    w2: &g[3], b2: &g[4], w3: &g[5], b3: &g[6] }),
                batch, inputs, stacks, qat, None, cached, (qat == 2).then_some(&quant), !rows, rows.then_some(input), bytes.is_some(), draw).unwrap();
            };
            let run = |g: Option<&[F32Buffer;7]>, c: Option<&F32Buffer>| run_draw(g,c,None);
            run(None, Some(&cache));
            if rows && qat == 0 && inputs % 32 == 0 {
                let actual = output.download(&ctx).unwrap();
                run(None, None);
                let expected = output.download(&ctx).unwrap();
                for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                    assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                        "FP32 L1 row {i} inputs={inputs} actual={a} expected={b}");
                }
            }
            if batch >= stacks*64 && std::env::var_os("BULLETOU_L1_NORM_REFERENCE").is_none() {
                let factors = F32Buffer::new(&ctx,batch).unwrap();
                let scratch = F32Buffer::new(&ctx,stacks*256).unwrap();
                let state = I32Buffer::new(&ctx,4*130).unwrap();
                let mut draw = L1Draw::new(&factors,&state,&scratch,42,1,0.5);
                fast[0].fill(&ctx,123.).unwrap();
                run_draw(Some(&fast),Some(&cache),Some(&mut draw));
                assert!(draw.selected());
                if qat == 2 {
                    // Compare every used entry with the original 128-thread
                    // tree, including the escape byte for w1_host[0].
                    let gram = scratch.download(&ctx).unwrap();
                    let q = |i: usize| (w1_host[i]*128.).round_ties_even()/128.;
                    for bucket in 0..3 {
                        for row in 0..16 {
                            for col in row..16 {
                                let mut sums = [0.0f32;128];
                                for i in 0..inputs {
                                    sums[i%128] += q((16*bucket+row)*inputs+i)*q((16*bucket+col)*inputs+i);
                                }
                                for d in [16,8,4,2,1] {
                                    for warp in [0,32,64,96] {
                                        for j in warp..warp+d { sums[j] += sums[j+d]; }
                                    }
                                }
                                let dot = (sums[0]+sums[32])+(sums[64]+sums[96]);
                                let expected = if row == col { dot } else { 2.*dot };
                                assert_eq!(gram[256*bucket+16*row+col].to_bits(), expected.to_bits(),
                                    "Gram inputs={inputs} bucket={bucket} row={row} col={col}");
                            }
                        }
                    }
                }
                let kept = fast[0].download(&ctx).unwrap();
                let factors = factors.download(&ctx).unwrap();
                run(None, Some(&cache));
                run(Some(&fast),Some(&cache));
                let all = fast[0].download(&ctx).unwrap();
                if stacks > 64 {
                    // The L1 draw above is supported, but a deferred product
                    // for the ordinary FT draw exceeds the bucket limit.
                    let mut fallback = L1Draw::deferred();
                    reference[0].fill(&ctx, 123.).unwrap();
                    run(None, Some(&cache));
                    run_draw(Some(&reference), Some(&cache), Some(&mut fallback));
                    assert!(!fallback.selected());
                    assert_eq!(fallback.deferred_stacks, 0);
                    assert!(reference[0].download(&ctx).unwrap() == all);
                } else if inputs >= 1024 {
                    let mut deferred = L1Draw::deferred();
                    run(None, Some(&cache));
                    run_draw(Some(&reference),Some(&cache),Some(&mut deferred));
                    assert_eq!(deferred.deferred_stacks, stacks as i32);
                    let gx = reference[0].download(&ctx).unwrap();
                    for sample in 0..batch.min(160) {
                        for col in [0, 13, inputs/2, inputs-1] {
                            let mut g = 0.0f32;
                            if gx[sample] > 0.0 {
                                let bucket = gx[sample] as usize - 1;
                                for unit in 0..16 {
                                    let d = gx[batch+sample*16+unit];
                                    g = d.mul_add(gx[17*batch+(bucket*16+unit)*inputs+col],g);
                                }
                            }
                            assert_eq!(g, all[sample*inputs+col], "deferred gx {sample} {col}");
                        }
                    }
                }
                let mut scales = Vec::new();
                for (i,&f) in factors.iter().enumerate() {
                    let row = i*inputs..(i+1)*inputs;
                    let ref_row = &all[row.clone()];
                    if f != 0. {
                        assert!(kept[row] == *ref_row, "retained gradient mismatch: {inputs}, {qat}, {i}");
                        if f > 1.01 && f < 19.99 {
                            scales.push(f as f64 * ref_row.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt());
                        }
                    } else if ref_row.iter().any(|&x| x != 0.) {
                        assert!(kept[row].iter().all(|&x| x == 123.), "discarded row overwritten");
                    }
                }
                assert!(scales.len() > batch/10 && factors.contains(&0.));
                let avg = scales.iter().sum::<f64>() / scales.len() as f64;
                assert!(scales.iter().all(|&v| (v-avg).abs() < 0.001*avg), "bad Gram norms");
            } else { run(Some(&fast), Some(&cache)); }
            run(Some(&reference), None);
            for (layer, (a,b)) in fast.iter().zip(&reference).enumerate() {
                for (i, (x,y)) in a.download(&ctx).unwrap().iter().zip(b.download(&ctx).unwrap()).enumerate() {
                    if layer == 0 && i / inputs == 15 { continue; } // Uncached reference leaves this invalid input gradient unwritten.
                    assert!((x-y).abs() < 0.0001*(1.0+y.abs()), "layer={layer} i={i} fast={x} reference={y}");
                }
            }
        }
        }
        }
    }
    #[test]
    #[ignore = "GPU benchmark: allocates about 0.4 GiB"]
    fn benchmark_hand4_k8_pair_l1() {
        let ctx=Context::new(0).unwrap();
        let stacks=2048; let stride=16*1024; let axes=828;
        let residual=F32Buffer::new(&ctx,stacks*stride).unwrap();
        let shared=F32Buffer::new(&ctx,stride).unwrap();
        let axis=F32Buffer::new(&ctx,axes*stride).unwrap();
        let out=F32Buffer::new(&ctx,stacks*stride).unwrap();
        for mode in 0..=2 {
            let run=|| pair_l1(&ctx,&residual,&shared,&axis,if mode==0 {Some(&out)} else {None},stride,stacks,mode).unwrap();
            run(); ctx.synchronize().unwrap();
            let start=std::time::Instant::now();
            for _ in 0..5 { run(); }
            ctx.synchronize().unwrap();
            eprintln!("hand4-k8 pair mode={mode} mean_ms={:.3}",start.elapsed().as_secs_f64()*200.0);
        }
    }

    #[test]
    fn wide_hand_king_reductions_match_two_pass_bitwise() {
        let ctx = Context::new(0).unwrap();
        // Repeat a narrow input across all tiles so the existing two-pass
        // path supplies the reference for every output, including scratch.
        for (k,h) in [(8,2),(5,4)] {
            let stacks = k*k*h*h;
            let axes = hand_king_axes(k,h).unwrap();
            let run = |stride: usize| {
                let src: Vec<f32> = (0..stacks*stride).map(|i| {
                    let j = (i/stride*16+i%16) as u32;
                    (j.wrapping_mul(2654435761) as i32 as f32) * 1.0e-9
                }).collect();
                let src = F32Buffer::from_host(&ctx,&src).unwrap();
                let global = F32Buffer::new(&ctx,stride).unwrap();
                let axis = F32Buffer::new(&ctx,axes*stride).unwrap();
                let scratch = F32Buffer::new(&ctx,stacks*stride).unwrap();
                pair_l1(&ctx,&src,&global,&axis,Some(&scratch),stride,stacks,1).unwrap();
                let mut out = global.download(&ctx).unwrap();
                out.extend(axis.download(&ctx).unwrap());
                out.extend_from_slice(&scratch.download(&ctx).unwrap()[..h*h*stride]);
                out
            };
            let reference = run(16);
            for stride in [16384,24576] {
                for (i,x) in run(stride).into_iter().enumerate() {
                    assert_eq!(x.to_bits(),reference[i/stride*16+i%16].to_bits(),
                        "k={k} h={h} stride={stride} index={i}");
                }
            }
        }
    }

    #[test]
    fn pair_fold_gradients_and_effective_clip_match_reference() {
        let ctx = Context::new(0).unwrap();
        let old = [8usize, 9, 16, 25, 64, 81, 169, 441, 841, 72, 200, 512, 2048];
        for (stacks, kdim, hdim) in old.map(|s| (s,0,0)).into_iter().chain([
            (3364,29,2),(64,4,2),(256,4,4),(256,8,2),(4096,8,8)
        ]) {
            let axes = if hdim == 0 { pair_axes(stacks).unwrap() } else { hand_king_axes(kdim,hdim).unwrap() }; let stride = 16;
            let residual: Vec<f32> = (0..stacks*stride).map(|i| (i as f32 % 7.0 - 3.0) * 0.4).collect();
            let shared: Vec<f32> = [0.1, -0.2, 0.3].into_iter().cycle().take(stride).collect();
            let axis: Vec<f32> = (0..axes*stride).map(|i| (i as f32 % 11.0 - 5.0) * 0.01).collect();
            let grad: Vec<f32> = (0..stacks*stride).map(|i| (i as f32 % 13.0 - 6.0) * 0.02).collect();
            let r = F32Buffer::from_host(&ctx, &residual).unwrap(); let s = F32Buffer::from_host(&ctx, &shared).unwrap();
            let a = F32Buffer::from_host(&ctx, &axis).unwrap(); let out = F32Buffer::new(&ctx, stacks*stride).unwrap();
            pair_l1(&ctx,&r,&s,&a,Some(&out),stride,stacks,0).unwrap();
            let actual = out.download(&ctx).unwrap();
            let bytes = F32Buffer::new(&ctx, stacks*stride/4).unwrap();
            prepare_l1_mode(&ctx,&out,None,&bytes,1,stacks,true).unwrap();
            let expected = bytes.download(&ctx).unwrap();
            let fused = F32Buffer::new(&ctx, stacks*stride/4).unwrap();
            fold_pair_qat(&ctx,&r,&s,&a,&out,stride,stacks,&fused).unwrap();
            assert_eq!(actual, out.download(&ctx).unwrap());
            for (x,y) in fused.download(&ctx).unwrap().iter().zip(expected) {
                assert_eq!(x.to_bits(),y.to_bits(), "stacks={stacks}");
            }
            let sg = F32Buffer::new(&ctx, stride).unwrap(); let ag = F32Buffer::new(&ctx, axes*stride).unwrap();
            let g = F32Buffer::from_host(&ctx, &grad).unwrap();
            pair_l1(&ctx,&g,&sg,&ag,Some(&out),stride,stacks,1).unwrap();
            let mut expected_s = vec![0.0; stride]; let mut expected_a = vec![0.0; axes*stride];
            for b in 0..stacks {
                let p=b%8; let k=(b/8)%64; let h=b/512;
                let terms = if hdim != 0 {
                    let king = b%(kdim*kdim);
                    let hand = b/(kdim*kdim);
                    vec![king/kdim,kdim+king%kdim,2*kdim+hand/hdim,2*kdim+hdim+hand%hdim,2*kdim+2*hdim+king]
                } else if stacks.isqrt().pow(2) == stacks { let n = stacks.isqrt(); vec![b/n,n+b%n] }
                    else if stacks == 72 { vec![k/3,3+k%3,6+p*9+k,78+p] }
                    else if stacks == 200 { vec![k/5,5+k%5,10+p*25+k,210+p] }
                    else if stacks == 512 { vec![k/8,8+k%8,16+p*64+k,528+p] }
                    else if stacks == 2048 { vec![k/8,8+k%8,16+h/2,18+h%2,20+h*64+k,276+p*64+k,788+p*4+h,820+p] } else { vec![p] };
                for i in 0..stride {
                    let mut factor=shared[i];
                    for &id in &terms { factor += axis[id*stride+i]; expected_a[id*stride+i] += grad[b*stride+i]; }
                    expected_s[i] += grad[b*stride+i];
                    assert!((actual[b*stride+i] - (residual[b*stride+i]+factor)).abs() < 1e-6);
                }
            }
            for (x,y) in sg.download(&ctx).unwrap().iter().zip(expected_s) { assert!((x-y).abs() < 1e-5); }
            for (x,y) in ag.download(&ctx).unwrap().iter().zip(expected_a) { assert!((x-y).abs() < 1e-5); }
            pair_l1(&ctx,&r,&s,&a,None,stride,stacks,2).unwrap();
            pair_l1(&ctx,&r,&s,&a,Some(&out),stride,stacks,0).unwrap();
            let clipped = r.download(&ctx).unwrap();
            let effective = out.download(&ctx).unwrap();
            for value in &effective { assert!(value.abs() <= 127.0/128.0 + 1e-6); }
            prepare_l1_mode(&ctx,&out,None,&bytes,1,stacks,true).unwrap();
            for qat in [false,true] {
                r.upload(&ctx,&residual).unwrap();
                out.upload(&ctx,&grad).unwrap();
                clip_and_fold_pair(&ctx,&r,&s,&a,&out,stride,stacks,qat.then_some(&fused)).unwrap();
                assert_eq!(clipped,r.download(&ctx).unwrap());
                if qat {
                    for (x,y) in fused.download(&ctx).unwrap().iter().zip(bytes.download(&ctx).unwrap()) {
                        assert_eq!(x.to_bits(),y.to_bits(), "stacks={stacks}");
                    }
                } else {
                    assert_eq!(effective,out.download(&ctx).unwrap());
                }
            }
        }
    }
    #[test]
    fn stockfish_fake_quant_dense_matches_pytorch_forward_and_gradients() {
        let ctx = Context::new(0).unwrap();
        let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
        let x=f(&[0.25,0.25,0.125,0.0]); let buckets=I32Buffer::from_host(&ctx,&[0]).unwrap();
        let mut a=vec![0.0;64]; a[0]=1.2; a[5]=-1.2; let w1=f(&a);
        let mut s=vec![0.0;64]; s[0]=0.1; let shared=f(&s); let shared_b=f(&[0.0;16]);
        let mut a=vec![0.0;16]; a[0]=0.1; a[1]=0.2; a[14]=0.2; a[15]=-0.1; let b1=f(&a);
        let mut a=vec![0.0;1024]; a[0]=2.5; let w2=f(&a);
        let mut a=vec![0.0;32]; a[0]=0.05; let b2=f(&a);
        let mut a=vec![0.0;96]; a[0]=1.1; a[16]=0.5; a[32]=1.1; a[64]=0.5; let w3=f(&a); let b3=f(&[0.01]);
        let out=F32Buffer::new(&ctx,1).unwrap(); let up=f(&[1.0]); let gx=F32Buffer::new(&ctx,4).unwrap();
        let gw1=F32Buffer::new(&ctx,64).unwrap(); let gb1=F32Buffer::new(&ctx,16).unwrap();
        let gw2=F32Buffer::new(&ctx,1024).unwrap(); let gb2=F32Buffer::new(&ctx,32).unwrap();
        let gw3=F32Buffer::new(&ctx,96).unwrap(); let gb3=F32Buffer::new(&ctx,1).unwrap();
        let sgw=F32Buffer::new(&ctx,64).unwrap(); let sgb=F32Buffer::new(&ctx,16).unwrap();
        let quant=F32Buffer::new(&ctx,16).unwrap(); let cache=F32Buffer::new(&ctx,145).unwrap();
        prepare_l1_mode(&ctx,&w1,Some(&shared),&quant,4,1,true).unwrap();
        for prepared in [None, Some(&quant)] {
            let weights=|| Weights { w1:&w1,b1:&b1,w2:&w2,b2:&b2,w3:&w3,b3:&b3 };
            forward_backward_shared_mode(&ctx,&x,&buckets,weights(),&out,None,1,4,1,2,
                Some(SharedL1 { weights:&shared,bias:&shared_b,gradients:None }),Some(&cache),prepared,false).unwrap();
            assert!((out.download(&ctx).unwrap()[0]-1.231666684).abs()<2e-6);
            forward_backward_shared_mode(&ctx,&x,&buckets,weights(),&out,
                Some(Gradients { upstream:&up,input:&gx,w1:&gw1,b1:&gb1,w2:&gw2,b2:&gb2,w3:&gw3,b3:&gb3 }),1,4,1,2,
                Some(SharedL1 { weights:&shared,bias:&shared_b,gradients:Some(SharedL1Gradients { weights:&sgw,bias:&sgb }) }),Some(&cache),prepared,false).unwrap();
            let check = |actual:f32, expected:f32| assert!((actual-expected).abs()<2e-5,"{actual} != {expected}");
            check(gx.download(&ctx).unwrap()[0],6.261312); check(gw1.download(&ctx).unwrap()[0],1.2069999);
            check(sgw.download(&ctx).unwrap()[0],1.2069999); let bias=gb1.download(&ctx).unwrap();
            check(bias[0],4.8279996); check(bias[14],1.0); check(bias[15],-1.0);
            check(gw2.download(&ctx).unwrap()[0],0.2874908); check(gb2.download(&ctx).unwrap()[0],1.5999489);
            let g=gw3.download(&ctx).unwrap(); for (i,v) in [(0,0.1796875),(16,0.421875),(32,0.2421875),(64,0.4921875)] { check(g[i],v); }
            check(gb3.download(&ctx).unwrap()[0],1.0);
        }
    }
    #[test]
    fn stockfish_fake_quant_dense_clamp_gradient_uses_quantized_boundary() {
        let ctx=Context::new(0).unwrap(); let f=|v:&[f32]| F32Buffer::from_host(&ctx,v).unwrap();
        let x=f(&[0.0;4]); let buckets=I32Buffer::from_host(&ctx,&[0]).unwrap(); let up=f(&[1.0]);
        let w1=f(&[0.0;64]); let w2=f(&[0.0;1024]); let b2=f(&[0.0;32]);
        let mut a=[0.0;96]; a[16]=1.0; let w3=f(&a); let b3=f(&[0.0]);
        let out=F32Buffer::new(&ctx,1).unwrap(); let gx=F32Buffer::new(&ctx,4).unwrap();
        let gw1=F32Buffer::new(&ctx,64).unwrap(); let gb1=F32Buffer::new(&ctx,16).unwrap();
        let gw2=F32Buffer::new(&ctx,1024).unwrap(); let gb2=F32Buffer::new(&ctx,32).unwrap();
        let gw3=F32Buffer::new(&ctx,96).unwrap(); let gb3=F32Buffer::new(&ctx,1).unwrap();
        let cache=F32Buffer::new(&ctx,145).unwrap();
        for (v,expected) in [(0.0,1.0),(127.0/128.0,1.0),(127.0/128.0+1.0/16384.0,1.0),(1.0,0.0)] {
            let mut a=[0.0;16]; a[0]=v; let b1=f(&a);
            let weights=|| Weights { w1:&w1,b1:&b1,w2:&w2,b2:&b2,w3:&w3,b3:&b3 };
            forward_backward_shared_mode(&ctx,&x,&buckets,weights(),&out,None,1,4,1,2,None,Some(&cache),None,false).unwrap();
            forward_backward_shared_mode(&ctx,&x,&buckets,weights(),&out,Some(Gradients { upstream:&up,input:&gx,w1:&gw1,b1:&gb1,
                w2:&gw2,b2:&gb2,w3:&gw3,b3:&gb3 }),1,4,1,2,None,Some(&cache),None,false).unwrap();
            assert_eq!(gb1.download(&ctx).unwrap()[0],expected,"v={v}");
        }
    }
    #[test]
    fn shared_warp_reduction_matches_bucket_gradients_for_full_and_partial_warps() {
        let ctx = Context::new(0).unwrap();
        let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
        let w1_values: Vec<f32> = (0..128).map(|i| if i < 4 || i % 3 != 0 { 0.1 } else { -0.4 }).collect();
        let w1 = f(&w1_values); let b1 = f(&[0.1; 32]);
        let w2 = f(&[0.01; 2048]); let b2 = f(&[0.1; 64]);
        let w3 = f(&[0.05; 192]); let b3 = f(&[0.0; 2]);
        let shared_w = f(&[0.125; 64]); let shared_b = f(&[0.05; 16]);
        for batch in [31, 32, 33, 64, 65, 128, 129] {
            for (invalid, pattern) in [(false, 0), (false, 1), (false, 2), (true, 0), (true, 1), (true, 2)] {
                let inputs: Vec<f32> = (0..batch * 4).map(|i| if pattern == 2 {
                    [-1.5, -1.0, 0.0, 127.0/128.0, 1.0, 1.5, 0.5][i % 7]
                } else { (1 + i % 7) as f32 / 32.0 }).collect();
                let mut bucket_values: Vec<i32> = (0..batch).map(|i| match pattern {
                    0 => 0, 1 => (i % 2) as i32, _ => ((i*i + 3*i) % 7 < 3) as i32,
                }).collect();
                if invalid { bucket_values[batch / 2] = -1; }
                let upstream: Vec<f32> = (0..batch).map(|i| if pattern == 0 && batch == 33 { 0.0 } else { (i as f32 % 9.0 - 4.0) / 17.0 }).collect();
                let x = f(&inputs); let buckets = I32Buffer::from_host(&ctx, &bucket_values).unwrap();
                let up = f(&upstream); let out = F32Buffer::new(&ctx, batch).unwrap();
                let gx = F32Buffer::new(&ctx, batch * 4).unwrap();
                let gw1 = F32Buffer::new(&ctx, 128).unwrap(); let gb1 = F32Buffer::new(&ctx, 32).unwrap();
                let gw2 = F32Buffer::new(&ctx, 2048).unwrap(); let gb2 = F32Buffer::new(&ctx, 64).unwrap();
                let gw3 = F32Buffer::new(&ctx, 192).unwrap(); let gb3 = F32Buffer::new(&ctx, 2).unwrap();
                let sgw = F32Buffer::new(&ctx, 64).unwrap(); let sgb = F32Buffer::new(&ctx, 16).unwrap();
                for qat in [false, true] {
                    forward_backward_shared(&ctx, &x, &buckets, Weights { w1: &w1, b1: &b1, w2: &w2,
                        b2: &b2, w3: &w3, b3: &b3 }, &out,
                        Some(Gradients { upstream: &up, input: &gx, w1: &gw1, b1: &gb1,
                            w2: &gw2, b2: &gb2, w3: &gw3, b3: &gb3 }),
                        batch, 4, 2, qat, Some(SharedL1 { weights: &shared_w, bias: &shared_b,
                            gradients: Some(SharedL1Gradients { weights: &sgw, bias: &sgb }) })).unwrap();
                    let bucket_w = gw1.download(&ctx).unwrap(); let shared = sgw.download(&ctx).unwrap();
                    let bucket_b = gb1.download(&ctx).unwrap(); let shared_bias = sgb.download(&ctx).unwrap();
                    // Compare each bucket independently with single-sample launches,
                    // which cannot use the warp-grouped atomic path.
                    if batch == 65 && invalid {
                        let mut expected_w = vec![0.0f32; 128];
                        let mut expected_b = vec![0.0f32; 32];
                        let mut expected_w2 = vec![0.0f32; 2048];
                        let mut expected_b2 = vec![0.0f32; 64];
                        let mut expected_w3 = vec![0.0f32; 192];
                        let mut expected_b3 = vec![0.0f32; 2];
                        for sample in 0..batch {
                            if bucket_values[sample] < 0 { continue; }
                            let sx = f(&inputs[sample*4..sample*4+4]);
                            let sbucket = I32Buffer::from_host(&ctx, &bucket_values[sample..sample+1]).unwrap();
                            let sup = f(&upstream[sample..sample+1]);
                            let sout = F32Buffer::new(&ctx, 1).unwrap();
                            let sgx = F32Buffer::new(&ctx, 4).unwrap();
                            let sgw1 = F32Buffer::new(&ctx, 128).unwrap();
                            let sgb1 = F32Buffer::new(&ctx, 32).unwrap();
                            let sgw2 = F32Buffer::new(&ctx, 2048).unwrap();
                            let sgb2 = F32Buffer::new(&ctx, 64).unwrap();
                            let sgw3 = F32Buffer::new(&ctx, 192).unwrap();
                            let sgb3 = F32Buffer::new(&ctx, 2).unwrap();
                            let sample_shared_w = F32Buffer::new(&ctx, 64).unwrap();
                            let sample_shared_b = F32Buffer::new(&ctx, 16).unwrap();
                            forward_backward_shared(&ctx, &sx, &sbucket, Weights { w1: &w1, b1: &b1,
                                w2: &w2, b2: &b2, w3: &w3, b3: &b3 }, &sout,
                                Some(Gradients { upstream: &sup, input: &sgx, w1: &sgw1, b1: &sgb1,
                                    w2: &sgw2, b2: &sgb2, w3: &sgw3, b3: &sgb3 }),
                                1, 4, 2, qat, Some(SharedL1 { weights: &shared_w, bias: &shared_b,
                                    gradients: Some(SharedL1Gradients { weights: &sample_shared_w, bias: &sample_shared_b }) })).unwrap();
                            for (acc, value) in expected_w.iter_mut().zip(sgw1.download(&ctx).unwrap()) { *acc += value; }
                            for (acc, value) in expected_b.iter_mut().zip(sgb1.download(&ctx).unwrap()) { *acc += value; }
                            for (acc, value) in expected_w2.iter_mut().zip(sgw2.download(&ctx).unwrap()) { *acc += value; }
                            for (acc, value) in expected_b2.iter_mut().zip(sgb2.download(&ctx).unwrap()) { *acc += value; }
                            for (acc, value) in expected_w3.iter_mut().zip(sgw3.download(&ctx).unwrap()) { *acc += value; }
                            for (acc, value) in expected_b3.iter_mut().zip(sgb3.download(&ctx).unwrap()) { *acc += value; }
                        }
                        for (actual, expected) in [(gw2.download(&ctx).unwrap(), expected_w2),
                            (gb2.download(&ctx).unwrap(), expected_b2), (gw3.download(&ctx).unwrap(), expected_w3),
                            (gb3.download(&ctx).unwrap(), expected_b3)] {
                            for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
                                assert!((a - b).abs() < 2e-5, "dense gradient={i}, qat={qat}: {a} != {b}");
                            }
                        }
                        for i in 0..128 { assert!((bucket_w[i] - expected_w[i]).abs() < 2e-5,
                            "bucket weight={i}, qat={qat}: {} != {}", bucket_w[i], expected_w[i]); }
                        for i in 0..32 { assert!((bucket_b[i] - expected_b[i]).abs() < 2e-5,
                            "bucket bias={i}, qat={qat}: {} != {}", bucket_b[i], expected_b[i]); }
                    }
                    for i in 0..64 {
                        assert!((shared[i] - bucket_w[i] - bucket_w[64+i]).abs() < 2e-5,
                            "batch={batch}, invalid={invalid}, qat={qat}, weight={i}");
                    }
                    for i in 0..16 {
                        assert!((shared_bias[i] - bucket_b[i] - bucket_b[16+i]).abs() < 2e-5,
                            "batch={batch}, invalid={invalid}, qat={qat}, bias={i}");
                    }
                    let baseline = [&out, &gx, &gw1, &gb1, &gw2, &gb2, &gw3, &gb3, &sgw, &sgb]
                        .map(|buffer| buffer.download(&ctx).unwrap());
                    let cache = F32Buffer::new(&ctx, batch * 145).unwrap();
                    let quant_w1 = F32Buffer::new(&ctx, 32).unwrap();
                    if qat { prepare_l1(&ctx, &w1, Some(&shared_w), &quant_w1, 4, 2).unwrap(); }
                    forward_backward_shared_prepared(&ctx, &x, &buckets, Weights { w1: &w1, b1: &b1, w2: &w2,
                        b2: &b2, w3: &w3, b3: &b3 }, &out, None, batch, 4, 2, qat,
                        Some(SharedL1 { weights: &shared_w, bias: &shared_b, gradients: None }), Some(&cache), qat.then_some(&quant_w1)).unwrap();
                    forward_backward_shared_prepared(&ctx, &x, &buckets, Weights { w1: &w1, b1: &b1, w2: &w2,
                        b2: &b2, w3: &w3, b3: &b3 }, &out,
                        Some(Gradients { upstream: &up, input: &gx, w1: &gw1, b1: &gb1,
                            w2: &gw2, b2: &gb2, w3: &gw3, b3: &gb3 }), batch, 4, 2, qat,
                        Some(SharedL1 { weights: &shared_w, bias: &shared_b,
                            gradients: Some(SharedL1Gradients { weights: &sgw, bias: &sgb }) }), Some(&cache), qat.then_some(&quant_w1)).unwrap();
                    for (group, (buffer, expected)) in [&out, &gx, &gw1, &gb1, &gw2, &gb2, &gw3, &gb3, &sgw, &sgb]
                        .into_iter().zip(baseline.iter()).enumerate() {
                        for (i, (&actual, &reference)) in buffer.download(&ctx).unwrap().iter().zip(expected).enumerate() {
                            assert!((actual.is_nan() && reference.is_nan()) || (actual-reference).abs() < 2e-5,
                                "batch={batch}, invalid={invalid}, qat={qat}, group={group}, i={i}, {actual} != {reference}");
                        }
                    }
                    let transposed = F32Buffer::new(&ctx, batch * 4).unwrap();
                    transpose_ft(&ctx, &x, &transposed, batch, 4).unwrap();
                    let actual_x = transposed.download(&ctx).unwrap();
                    for sample in 0..batch { for j in 0..4 { assert_eq!(actual_x[j*batch+sample], inputs[sample*4+j]); } }
                    forward_backward_shared_prepared_layout(&ctx, &transposed, &buckets, Weights { w1: &w1, b1: &b1, w2: &w2,
                        b2: &b2, w3: &w3, b3: &b3 }, &out, None, batch, 4, 2, qat,
                        Some(SharedL1 { weights: &shared_w, bias: &shared_b, gradients: None }), Some(&cache), qat.then_some(&quant_w1), true).unwrap();
                    forward_backward_shared_prepared_layout(&ctx, &transposed, &buckets, Weights { w1: &w1, b1: &b1, w2: &w2,
                        b2: &b2, w3: &w3, b3: &b3 }, &out,
                        Some(Gradients { upstream: &up, input: &gx, w1: &gw1, b1: &gb1,
                            w2: &gw2, b2: &gb2, w3: &gw3, b3: &gb3 }), batch, 4, 2, qat,
                        Some(SharedL1 { weights: &shared_w, bias: &shared_b,
                            gradients: Some(SharedL1Gradients { weights: &sgw, bias: &sgb }) }), Some(&cache), qat.then_some(&quant_w1), true).unwrap();
                    for (group, (buffer, expected)) in [&out, &gx, &gw1, &gb1, &gw2, &gb2, &gw3, &gb3, &sgw, &sgb]
                        .into_iter().zip(baseline.iter()).enumerate() {
                        for (i, (&actual, &reference)) in buffer.download(&ctx).unwrap().iter().zip(expected).enumerate() {
                            assert!((actual.is_nan() && reference.is_nan()) || (actual-reference).abs() < 2e-5,
                                "transpose batch={batch}, invalid={invalid}, qat={qat}, group={group}, i={i}, {actual} != {reference}");
                        }
                    }
                    if batch == 65 && invalid && qat && pattern != 2 {
                        // Reuse a populated cache and force integer overflow in
                        // forward: backward must not consume the previous values.
                        let overflow_b1 = f(&[1.0e10; 32]);
                        forward_backward_shared_cached(&ctx, &x, &buckets, Weights { w1: &w1, b1: &overflow_b1,
                            w2: &w2, b2: &b2, w3: &w3, b3: &b3 }, &out, None, batch, 4, 2, true,
                            Some(SharedL1 { weights: &shared_w, bias: &shared_b, gradients: None }), Some(&cache)).unwrap();
                        forward_backward_shared_cached(&ctx, &x, &buckets, Weights { w1: &w1, b1: &overflow_b1,
                            w2: &w2, b2: &b2, w3: &w3, b3: &b3 }, &out,
                            Some(Gradients { upstream: &up, input: &gx, w1: &gw1, b1: &gb1,
                                w2: &gw2, b2: &gb2, w3: &gw3, b3: &gb3 }), batch, 4, 2, true,
                            Some(SharedL1 { weights: &shared_w, bias: &shared_b,
                                gradients: Some(SharedL1Gradients { weights: &sgw, bias: &sgb }) }), Some(&cache)).unwrap();
                        assert!(out.download(&ctx).unwrap().iter().all(|x| x.is_nan()));
                        for buffer in [&gx, &gw1, &gb1, &gw2, &gb2, &gw3, &gb3, &sgw, &sgb] {
                            assert!(buffer.download(&ctx).unwrap().iter().all(|&x| x == 0.0));
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn prepared_l1_quantizes_effective_weights_with_ties_to_even() {
        let ctx = Context::new(0).unwrap();
        let pattern = [-200.0, -127.0, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 127.0, 200.0];
        let expected = [-127i8, -127, -2, -2, 0, 0, 2, 2, 127, 127];
        let shared_values = vec![0.25f32; 64];
        let residual: Vec<f32> = (0..64).map(|i| pattern[i%pattern.len()] / 128.0 - shared_values[i]).collect();
        let weights = F32Buffer::from_host(&ctx, &residual).unwrap();
        let shared = F32Buffer::from_host(&ctx, &shared_values).unwrap();
        let output = F32Buffer::new(&ctx, 16).unwrap();
        prepare_l1(&ctx, &weights, Some(&shared), &output, 4, 1).unwrap();
        let bytes: Vec<u8> = output.download(&ctx).unwrap().iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
        for (i, &b) in bytes.iter().enumerate() {
            assert_eq!(b as i8, expected[i%expected.len()], "weight {i}");
        }
        let plain_values: Vec<f32> = (0..64).map(|i| pattern[i%pattern.len()] / 128.0).collect();
        let plain = F32Buffer::from_host(&ctx, &plain_values).unwrap();
        prepare_l1(&ctx, &plain, None, &output, 4, 1).unwrap();
        let bytes: Vec<u8> = output.download(&ctx).unwrap().iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
        for (i, &b) in bytes.iter().enumerate() {
            assert_eq!(b as i8, expected[i%expected.len()], "unshared weight {i}");
        }
    }
    #[test]
    fn shared_l1_matches_folded_forward_gradients_and_clip() {
        let ctx = Context::new(0).unwrap();
        let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
        let x = f(&[0.25, 0.5, 0.5, 0.25]);
        let buckets = I32Buffer::from_host(&ctx, &[0, 1]).unwrap();
        let residual = vec![0.1; 64];
        let shared = vec![0.125; 32];
        let folded = vec![0.225; 64];
        let bias = vec![0.1; 32];
        let shared_bias = vec![0.05; 16];
        let folded_bias = vec![0.15; 32];
        let w1 = f(&residual);
        let fw1 = f(&folded);
        let sw = f(&shared);
        let b1 = f(&bias);
        let fb1 = f(&folded_bias);
        let sb = f(&shared_bias);
        let w2 = f(&[0.01; 2048]);
        let b2 = f(&[0.1; 64]);
        let w3 = f(&[0.05; 192]);
        let b3 = f(&[0.0; 2]);
        let up = f(&[1.0, -0.5]);
        let out = F32Buffer::new(&ctx, 2).unwrap();
        let fout = F32Buffer::new(&ctx, 2).unwrap();
        let gx = F32Buffer::new(&ctx, 4).unwrap();
        let fgx = F32Buffer::new(&ctx, 4).unwrap();
        let gw1 = F32Buffer::new(&ctx, 64).unwrap();
        let fgw1 = F32Buffer::new(&ctx, 64).unwrap();
        let gb1 = F32Buffer::new(&ctx, 32).unwrap();
        let fgb1 = F32Buffer::new(&ctx, 32).unwrap();
        let gw2 = F32Buffer::new(&ctx, 2048).unwrap();
        let gb2 = F32Buffer::new(&ctx, 64).unwrap();
        let gw3 = F32Buffer::new(&ctx, 192).unwrap();
        let gb3 = F32Buffer::new(&ctx, 2).unwrap();
        let sgw = F32Buffer::new(&ctx, 32).unwrap();
        let sgb = F32Buffer::new(&ctx, 16).unwrap();
        for qat in [false, true] {
            forward_backward_shared(
                &ctx,
                &x,
                &buckets,
                Weights { w1: &w1, b1: &b1, w2: &w2, b2: &b2, w3: &w3, b3: &b3 },
                &out,
                Some(Gradients {
                    upstream: &up,
                    input: &gx,
                    w1: &gw1,
                    b1: &gb1,
                    w2: &gw2,
                    b2: &gb2,
                    w3: &gw3,
                    b3: &gb3,
                }),
                2,
                2,
                2,
                qat,
                Some(SharedL1 {
                    weights: &sw,
                    bias: &sb,
                    gradients: Some(SharedL1Gradients { weights: &sgw, bias: &sgb }),
                }),
            )
            .unwrap();
            forward_backward_mode(
                &ctx,
                &x,
                &buckets,
                Weights { w1: &fw1, b1: &fb1, w2: &w2, b2: &b2, w3: &w3, b3: &b3 },
                &fout,
                Some(Gradients {
                    upstream: &up,
                    input: &fgx,
                    w1: &fgw1,
                    b1: &fgb1,
                    w2: &gw2,
                    b2: &gb2,
                    w3: &gw3,
                    b3: &gb3,
                }),
                2,
                2,
                2,
                qat,
            )
            .unwrap();
            for (a, b) in out.download(&ctx).unwrap().iter().zip(fout.download(&ctx).unwrap()) {
                assert!((a - b).abs() < 1e-6);
            }
            for (a, b) in gx.download(&ctx).unwrap().iter().zip(fgx.download(&ctx).unwrap()) {
                assert!((a - b).abs() < 1e-6);
            }
            let g = gw1.download(&ctx).unwrap();
            let fg = fgw1.download(&ctx).unwrap();
            let sg = sgw.download(&ctx).unwrap();
            for i in 0..64 {
                assert!((g[i] - fg[i]).abs() < 1e-6);
            }
            for i in 0..32 {
                assert!((sg[i] - g[i] - g[32 + i]).abs() < 1e-6);
            }
            let bg = gb1.download(&ctx).unwrap();
            let bs = sgb.download(&ctx).unwrap();
            for i in 0..16 {
                assert!((bs[i] - bg[i] - bg[16 + i]).abs() < 1e-6);
            }
        }
        let input_residual: Vec<f32> = (0..64)
            .map(|i| match i % 3 {
                0 => 2.0,
                1 => -2.0,
                _ => 0.1,
            })
            .collect();
        let high = f(&input_residual);
        let shared_before = sw.download(&ctx).unwrap();
        clip_l1_shared(&ctx, &high, &sw, 2, 2).unwrap();
        let clipped = high.download(&ctx).unwrap();
        assert_eq!(sw.download(&ctx).unwrap(), shared_before);
        for (v, initial) in clipped.iter().zip(input_residual) {
            assert_eq!(*v, initial.clamp(-127.0 / 128.0 - 0.125, 127.0 / 128.0 - 0.125));
        }
    }
    #[test]
    fn qat_dense_matches_integer_fixture() {
        let ctx = Context::new(0).unwrap();
        let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
        let x = f(&[127.0 / 128.0]);
        let buckets = I32Buffer::from_host(&ctx, &[0]).unwrap();
        let w1 = f(&[0.0; 16]);
        let mut b = [0.0; 16];
        b[14] = 1.0;
        b[15] = 0.5;
        let b1 = f(&b);
        let w2 = f(&[0.0; 1024]);
        let b2 = f(&[0.0; 32]);
        let mut weights = [0.0; 96];
        for (index, value) in [(14, 1.0), (15, 2.0), (30, 3.0), (31, 4.0)] {
            weights[index] = value / 128.0;
        }
        let w3 = f(&weights);
        let b3 = f(&[5.0 / 16384.0]);
        let out = F32Buffer::new(&ctx, 1).unwrap();
        forward_backward_mode(
            &ctx,
            &x,
            &buckets,
            Weights { w1: &w1, b1: &b1, w2: &w2, b2: &b2, w3: &w3, b3: &b3 },
            &out,
            None,
            1,
            1,
            1,
            true,
        )
        .unwrap();
        assert_eq!(out.download(&ctx).unwrap()[0], 9025.0 / 16384.0);
    }
    #[test]
    fn qat_dense_ste_propagates_direct_and_l2_paths() {
        let ctx = Context::new(0).unwrap();
        let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
        let x = f(&[0.5]);
        let buckets = I32Buffer::from_host(&ctx, &[0]).unwrap();
        let mut a = [0.0; 16];
        a[0] = 0.25;
        let w1 = f(&a);
        let mut a = [0.0; 16];
        a[0] = 0.125;
        let b1 = f(&a);
        let mut a = [0.0; 1024];
        a[16] = 0.5;
        let w2 = f(&a);
        let b2 = f(&[0.0; 32]);
        let mut a = [0.0; 96];
        a[0] = 0.125;
        a[16] = 0.25;
        a[32] = 0.125;
        a[64] = 0.5;
        let w3 = f(&a);
        let b3 = f(&[0.0]);
        let up = f(&[1.0]);
        let out = F32Buffer::new(&ctx, 1).unwrap();
        let gx = F32Buffer::new(&ctx, 1).unwrap();
        let gw1 = F32Buffer::new(&ctx, 16).unwrap();
        let gb1 = F32Buffer::new(&ctx, 16).unwrap();
        let gw2 = F32Buffer::new(&ctx, 1024).unwrap();
        let gb2 = F32Buffer::new(&ctx, 32).unwrap();
        let gw3 = F32Buffer::new(&ctx, 96).unwrap();
        let gb3 = F32Buffer::new(&ctx, 1).unwrap();
        forward_backward_mode(
            &ctx,
            &x,
            &buckets,
            Weights { w1: &w1, b1: &b1, w2: &w2, b2: &b2, w3: &w3, b3: &b3 },
            &out,
            Some(Gradients { upstream: &up, input: &gx, w1: &gw1, b1: &gb1, w2: &gw2, b2: &gb2, w3: &gw3, b3: &gb3 }),
            1,
            1,
            1,
            true,
        )
        .unwrap();
        assert_eq!(out.download(&ctx).unwrap()[0], 2208.0 / 16384.0);
        assert_eq!(gx.download(&ctx).unwrap()[0], 0.14453125);
        assert_eq!(gb1.download(&ctx).unwrap()[0], 0.578125);
        assert_eq!(gw1.download(&ctx).unwrap()[0], 0.2890625);
        assert_eq!(gw2.download(&ctx).unwrap()[16], 0.1328125);
        assert_eq!(gb2.download(&ctx).unwrap()[0], 0.53125);
    }
    #[test]
    fn hidden_clamp_and_square_have_distinct_boundaries() {
        let ctx = Context::new(0).unwrap();
        let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
        let x = f(&[0.0]);
        let buckets = I32Buffer::from_host(&ctx, &[0]).unwrap();
        let w1 = f(&[0.0; 16]);
        let mut bh = [0.0; 16];
        bh[0] = 0.995;
        let b1 = f(&bh);
        let w2 = f(&[0.0; 1024]);
        let b2 = f(&[0.0; 32]);
        let mut ow = [0.0; 96];
        ow[0] = 1.0;
        ow[16] = 1.0;
        let w3 = f(&ow);
        let b3 = f(&[0.0]);
        let up = f(&[1.0]);
        let out = F32Buffer::new(&ctx, 1).unwrap();
        let gx = F32Buffer::new(&ctx, 1).unwrap();
        let gw1 = F32Buffer::new(&ctx, 16).unwrap();
        let gb1 = F32Buffer::new(&ctx, 16).unwrap();
        let gw2 = F32Buffer::new(&ctx, 1024).unwrap();
        let gb2 = F32Buffer::new(&ctx, 32).unwrap();
        let gw3 = F32Buffer::new(&ctx, 96).unwrap();
        let gb3 = F32Buffer::new(&ctx, 1).unwrap();
        forward_backward(
            &ctx,
            &x,
            &buckets,
            Weights { w1: &w1, b1: &b1, w2: &w2, b2: &b2, w3: &w3, b3: &b3 },
            &out,
            Some(Gradients { upstream: &up, input: &gx, w1: &gw1, b1: &gb1, w2: &gw2, b2: &gb2, w3: &gw3, b3: &gb3 }),
            1,
            1,
            1,
        )
        .unwrap();
        assert!((out.download(&ctx).unwrap()[0] - (0.995 * 0.995 + 127.0 / 128.0)).abs() < 1e-6);
        assert!((gb1.download(&ctx).unwrap()[0] - 1.99).abs() < 1e-6);
    }
    #[test]
    fn shortcut_and_bucket_gradients() {
        let ctx = Context::new(0).unwrap();
        let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
        let x = f(&[0.25, 0.5, 0.5, 0.25]);
        let buckets = I32Buffer::from_host(&ctx, &[0, 1]).unwrap();
        let w1 = f(&[0.0; 64]);
        let mut bias = [0.0; 32];
        bias[14] = 0.2;
        bias[15] = 0.3;
        bias[30] = 0.5;
        bias[31] = 0.1;
        let b1 = f(&bias);
        let w2 = f(&[0.0; 2048]);
        let b2 = f(&[0.0; 64]);
        let w3 = f(&[0.0; 192]);
        let b3 = f(&[0.0; 2]);
        let upstream = f(&[1.0, 2.0]);
        let out = F32Buffer::new(&ctx, 2).unwrap();
        let gx = F32Buffer::new(&ctx, 4).unwrap();
        let gw1 = F32Buffer::new(&ctx, 64).unwrap();
        let gb1 = F32Buffer::new(&ctx, 32).unwrap();
        let gw2 = F32Buffer::new(&ctx, 2048).unwrap();
        let gb2 = F32Buffer::new(&ctx, 64).unwrap();
        let gw3 = F32Buffer::new(&ctx, 192).unwrap();
        let gb3 = F32Buffer::new(&ctx, 2).unwrap();
        forward_backward(
            &ctx,
            &x,
            &buckets,
            Weights { w1: &w1, b1: &b1, w2: &w2, b2: &b2, w3: &w3, b3: &b3 },
            &out,
            Some(Gradients {
                upstream: &upstream,
                input: &gx,
                w1: &gw1,
                b1: &gb1,
                w2: &gw2,
                b2: &gb2,
                w3: &gw3,
                b3: &gb3,
            }),
            2,
            2,
            2,
        )
        .unwrap();
        let y = out.download(&ctx).unwrap();
        assert!((y[0] + 0.1).abs() < 1e-6 && (y[1] - 0.4).abs() < 1e-6);
        let g = gb1.download(&ctx).unwrap();
        assert_eq!([g[14], g[15], g[30], g[31]], [1.0, -1.0, 2.0, -2.0]);
        assert_eq!(gb3.download(&ctx).unwrap(), vec![1.0, 2.0]);
        let g = gw3.download(&ctx).unwrap();
        assert!((g[14] - 0.04).abs() < 1e-6 && (g[96 + 14] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn all_dense_paths_match_finite_differences() {
        let ctx = Context::new(0).unwrap();
        let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
        let mut hx = vec![0.3, -0.2];
        let mut hw1 = vec![0.02; 32];
        let mut hb1 = vec![0.15; 16];
        hb1[14] = 0.23;
        hb1[15] = -0.17;
        let mut hw2 = vec![0.025; 1024];
        let mut hb2 = vec![0.12; 32];
        let mut hw3 = vec![0.01; 96];
        let mut hb3 = vec![0.05];
        let x = f(&hx);
        let w1 = f(&hw1);
        let b1 = f(&hb1);
        let w2 = f(&hw2);
        let b2 = f(&hb2);
        let w3 = f(&hw3);
        let b3 = f(&hb3);
        let buckets = I32Buffer::from_host(&ctx, &[0]).unwrap();
        let out = F32Buffer::new(&ctx, 1).unwrap();
        let upstream = f(&[1.0]);
        let gx = F32Buffer::new(&ctx, 2).unwrap();
        let gw1 = F32Buffer::new(&ctx, 32).unwrap();
        let gb1 = F32Buffer::new(&ctx, 16).unwrap();
        let gw2 = F32Buffer::new(&ctx, 1024).unwrap();
        let gb2 = F32Buffer::new(&ctx, 32).unwrap();
        let gw3 = F32Buffer::new(&ctx, 96).unwrap();
        let gb3 = F32Buffer::new(&ctx, 1).unwrap();
        let weights = || Weights { w1: &w1, b1: &b1, w2: &w2, b2: &b2, w3: &w3, b3: &b3 };
        forward_backward(
            &ctx,
            &x,
            &buckets,
            weights(),
            &out,
            Some(Gradients {
                upstream: &upstream,
                input: &gx,
                w1: &gw1,
                b1: &gb1,
                w2: &gw2,
                b2: &gb2,
                w3: &gw3,
                b3: &gb3,
            }),
            1,
            2,
            1,
        )
        .unwrap();
        let eval = || {
            forward_backward(&ctx, &x, &buckets, weights(), &out, None, 1, 2, 1).unwrap();
            out.download(&ctx).unwrap()[0]
        };
        macro_rules! check {
            ($host:ident,$dev:ident,$grad:ident,$i:expr) => {{
                let index = $i;
                let expected = $grad.download(&ctx).unwrap()[index];
                $host[index] += 0.01;
                $dev.upload(&ctx, &$host).unwrap();
                let plus = eval();
                $host[index] -= 0.02;
                $dev.upload(&ctx, &$host).unwrap();
                let minus = eval();
                $host[index] += 0.01;
                $dev.upload(&ctx, &$host).unwrap();
                let actual = (plus - minus) / 0.02;
                assert!(
                    (actual - expected).abs() < 0.0002,
                    "{}[{}]: {} vs {}",
                    stringify!($host),
                    index,
                    actual,
                    expected
                );
            }};
        }
        check!(hx, x, gx, 0);
        check!(hw1, w1, gw1, 0);
        check!(hw1, w1, gw1, 28);
        check!(hb1, b1, gb1, 0);
        check!(hb1, b1, gb1, 14);
        check!(hb1, b1, gb1, 15);
        check!(hw2, w2, gw2, 0);
        check!(hb2, b2, gb2, 0);
        check!(hw3, w3, gw3, 0);
        check!(hw3, w3, gw3, 32);
        check!(hw3, w3, gw3, 64);
        check!(hb3, b3, gb3, 0);
    }
}
