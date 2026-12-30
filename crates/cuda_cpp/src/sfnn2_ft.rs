//! Correctness-first sparse SFNN2 FT. Not yet connected to the trainer.
use super::*;

unsafe extern "C" {
    fn bulletou_sfnn2_ft_range_stats(ctx: *mut ffi::BulletOuCudaCppContext, weights: *mut ffi::BulletOuCudaCppF32Buffer,
        out: *mut ffi::BulletOuCudaCppF32Buffer, base: usize, virtual_rows: usize, width: usize, alpha: f32) -> i32;
    fn bulletou_sfnn2_prepare_ft(ctx: *mut ffi::BulletOuCudaCppContext, weights: *mut ffi::BulletOuCudaCppF32Buffer,
        out: *mut ffi::BulletOuCudaCppF32Buffer, physical: usize, virtual_rows: usize, width: usize, alpha: f32, fake: i32) -> i32;
    fn bulletou_sfnn2_probe(
        ctx: *mut ffi::BulletOuCudaCppContext,
        weights: *mut ffi::BulletOuCudaCppF32Buffer,
        indices: *mut ffi::BulletOuCudaCppI32Buffer,
        output: *mut ffi::BulletOuCudaCppF32Buffer,
        n: usize,
    ) -> i32;
    fn bulletou_sfnn2_ft_clip_effective(
        ctx: *mut ffi::BulletOuCudaCppContext,
        weights: *mut ffi::BulletOuCudaCppF32Buffer,
        base: usize,
        virtual_rows: usize,
        width: usize,
        alpha: f32,
    ) -> i32;
    fn bulletou_sfnn2_ft_reference(
        ctx: *mut ffi::BulletOuCudaCppContext,
        stm: *mut ffi::BulletOuCudaCppI32Buffer,
        nstm: *mut ffi::BulletOuCudaCppI32Buffer,
        weights: *mut ffi::BulletOuCudaCppF32Buffer,
        bias: *mut ffi::BulletOuCudaCppF32Buffer,
        upstream: *mut ffi::BulletOuCudaCppF32Buffer,
        output: *mut ffi::BulletOuCudaCppF32Buffer,
        gw: *mut ffi::BulletOuCudaCppF32Buffer,
        gb: *mut ffi::BulletOuCudaCppF32Buffer,
        batch: usize,
        active: usize,
        rows: usize,
        width: usize,
        qat: i32,
        base: usize,
        virtual_rows: usize,
        alpha: f32,
        cache: *mut ffi::BulletOuCudaCppF32Buffer,
        quant_ft: *mut ffi::BulletOuCudaCppF32Buffer,
        half_grad: i32,
        output_transposed: i32,
    ) -> i32;
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FtRangeStats { pub raw_exceeded: u64, pub quantized_exceeded: u64, pub max_abs: f32, pub total: u64 }

pub fn range_stats(ctx: &Context, weights: &F32Buffer, base: usize, virtual_rows: usize,
    width: usize, alpha: f32) -> Result<FtRangeStats> {
    let out = F32Buffer::new(ctx, 5)?;
    check(unsafe { bulletou_sfnn2_ft_range_stats(ctx.as_ptr(), weights.as_ptr(), out.as_ptr(), base, virtual_rows, width, alpha) })?;
    let v=out.download(ctx)?;
    let u64_at = |i: usize| u64::from(v[i].to_bits()) | (u64::from(v[i+1].to_bits()) << 32);
    Ok(FtRangeStats { raw_exceeded: u64_at(0), quantized_exceeded: u64_at(2), max_abs: v[4], total: (base*width) as u64 })
}

pub fn probe(ctx: &Context, weights: &F32Buffer, offsets: &[usize]) -> Result<Vec<f32>> {
    if offsets.is_empty() {
        return Ok(Vec::new());
    }
    if offsets.iter().any(|&i| i >= weights.len() || i > i32::MAX as usize) {
        return Err(CudaCppError::message("invalid SFNNv20 probe offset"));
    }
    let host: Vec<i32> = offsets.iter().map(|&v| v as i32).collect();
    let indices = I32Buffer::from_host(ctx, &host)?;
    let output = F32Buffer::new(ctx, host.len())?;
    check(unsafe {
        bulletou_sfnn2_probe(ctx.as_ptr(), weights.as_ptr(), indices.as_ptr(), output.as_ptr(), host.len())
    })?;
    output.download(ctx)
}

/// Stockfish-style projection: clip the folded FT weight, change physical rows only.
pub fn clip_effective(
    ctx: &Context,
    weights: &F32Buffer,
    base: usize,
    virtual_rows: usize,
    width: usize,
    alpha: f32,
) -> Result<()> {
    check(unsafe { bulletou_sfnn2_ft_clip_effective(ctx.as_ptr(), weights.as_ptr(), base, virtual_rows, width, alpha) })
}

pub struct Gradients<'a> {
    pub upstream: &'a F32Buffer,
    pub weights: &'a F32Buffer,
    pub bias: &'a F32Buffer,
}

/// Virtual row for physical row r is `base + r % virtual_rows`. For known CYF
/// layouts only the first 73,305 HalfKA rows are factorized; extras are not.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Factorizer {
    pub base: usize,
    pub virtual_rows: usize,
    pub alpha: f32,
}

/// Float FT forward/backward. Negative indices denote padding; non-negative out-of-range
/// indices produce NaN for the affected output. Parameter gradients are overwritten.
pub fn forward_backward(
    ctx: &Context,
    stm: &I32Buffer,
    nstm: &I32Buffer,
    weights: &F32Buffer,
    bias: &F32Buffer,
    output: &F32Buffer,
    gradients: Option<Gradients<'_>>,
    batch: usize,
    active: usize,
    rows: usize,
    width: usize,
) -> Result<()> {
    forward_backward_mode(ctx, stm, nstm, weights, bias, output, gradients, batch, active, rows, width, false)
}

/// FT8 fake quantization for unfactorized rows; real and virtual weights must
/// be folded before this call. Uses an identity STE for quantization.
pub fn forward_backward_mode(
    ctx: &Context,
    stm: &I32Buffer,
    nstm: &I32Buffer,
    weights: &F32Buffer,
    bias: &F32Buffer,
    output: &F32Buffer,
    gradients: Option<Gradients<'_>>,
    batch: usize,
    active: usize,
    rows: usize,
    width: usize,
    qat: bool,
) -> Result<()> {
    forward_backward_factorized(ctx, stm, nstm, weights, bias, output, gradients, batch, active, rows, width, qat, None)
}

/// Computes physical + alpha * virtual before quantization and propagates its STE to both rows.
pub fn forward_backward_factorized(
    ctx: &Context,
    stm: &I32Buffer,
    nstm: &I32Buffer,
    weights: &F32Buffer,
    bias: &F32Buffer,
    output: &F32Buffer,
    gradients: Option<Gradients<'_>>,
    batch: usize,
    active: usize,
    rows: usize,
    width: usize,
    qat: bool,
    factorizer: Option<Factorizer>,
) -> Result<()> {
    forward_backward_factorized_cached(ctx, stm, nstm, weights, bias, output, gradients, batch, active, rows, width, qat, factorizer, None)
}

// Forward and backward must use the same input, weights and factorizer.
pub(crate) fn forward_backward_factorized_cached(
    ctx: &Context, stm: &I32Buffer, nstm: &I32Buffer, weights: &F32Buffer, bias: &F32Buffer,
    output: &F32Buffer, gradients: Option<Gradients<'_>>, batch: usize, active: usize,
    rows: usize, width: usize, qat: bool, factorizer: Option<Factorizer>, cache: Option<&F32Buffer>,
) -> Result<()> {
    forward_backward_factorized_prepared(ctx, stm, nstm, weights, bias, output, gradients,
        batch, active, rows, width, qat, factorizer, cache, None)
}

#[cfg(test)]
pub(crate) fn prepare_ft(ctx: &Context, weights: &F32Buffer, out: &F32Buffer, rows: usize,
    width: usize, factorizer: Option<Factorizer>) -> Result<()> {
    prepare_ft_mode(ctx, weights, out, rows, width, factorizer, false)
}
pub(crate) fn prepare_ft_mode(ctx: &Context, weights: &F32Buffer, out: &F32Buffer, rows: usize,
    width: usize, factorizer: Option<Factorizer>, fake: bool) -> Result<()> {
    let (physical, virtual_rows, alpha) = factorizer.map_or((rows, 0, 0.0), |f| (f.base, f.virtual_rows, f.alpha));
    check(unsafe { bulletou_sfnn2_prepare_ft(ctx.as_ptr(), weights.as_ptr(), out.as_ptr(), physical, virtual_rows, width, alpha, i32::from(fake)) })
}

pub(crate) fn forward_backward_factorized_prepared(
    ctx: &Context, stm: &I32Buffer, nstm: &I32Buffer, weights: &F32Buffer, bias: &F32Buffer,
    output: &F32Buffer, gradients: Option<Gradients<'_>>, batch: usize, active: usize,
    rows: usize, width: usize, qat: bool, factorizer: Option<Factorizer>, cache: Option<&F32Buffer>, quant_ft: Option<&F32Buffer>,
) -> Result<()> {
    forward_backward_factorized_with_half_grad(ctx, stm, nstm, weights, bias, output, gradients,
        batch, active, rows, width, qat, factorizer, cache, quant_ft, false)
}

pub(crate) fn forward_backward_factorized_with_half_grad(
    ctx: &Context, stm: &I32Buffer, nstm: &I32Buffer, weights: &F32Buffer, bias: &F32Buffer,
    output: &F32Buffer, gradients: Option<Gradients<'_>>, batch: usize, active: usize,
    rows: usize, width: usize, qat: bool, factorizer: Option<Factorizer>, cache: Option<&F32Buffer>,
    quant_ft: Option<&F32Buffer>, half_grad: bool,
) -> Result<()> {
    forward_backward_factorized_mode(ctx, stm, nstm, weights, bias, output, gradients, batch, active, rows, width,
        i32::from(qat), factorizer, cache, quant_ft, half_grad)
}

pub(crate) fn forward_backward_factorized_mode(
    ctx: &Context, stm: &I32Buffer, nstm: &I32Buffer, weights: &F32Buffer, bias: &F32Buffer,
    output: &F32Buffer, gradients: Option<Gradients<'_>>, batch: usize, active: usize,
    rows: usize, width: usize, qat_mode: i32, factorizer: Option<Factorizer>, cache: Option<&F32Buffer>,
    quant_ft: Option<&F32Buffer>, half_grad: bool,
) -> Result<()> {
    forward_backward_factorized_layout(ctx,stm,nstm,weights,bias,output,gradients,batch,active,rows,width,
        qat_mode,factorizer,cache,quant_ft,half_grad,false)
}

pub(crate) fn forward_backward_factorized_layout(
    ctx: &Context, stm: &I32Buffer, nstm: &I32Buffer, weights: &F32Buffer, bias: &F32Buffer,
    output: &F32Buffer, gradients: Option<Gradients<'_>>, batch: usize, active: usize,
    rows: usize, width: usize, qat_mode: i32, factorizer: Option<Factorizer>, cache: Option<&F32Buffer>,
    quant_ft: Option<&F32Buffer>, half_grad: bool, output_transposed: bool,
) -> Result<()> {
    let ptr = |v: Option<&F32Buffer>| v.map_or(std::ptr::null_mut(), F32Buffer::as_ptr);
    let f = factorizer.unwrap_or(Factorizer { base: 0, virtual_rows: 0, alpha: 0.0 });
    if factorizer.is_some() && (f.virtual_rows == 0 || f.base.checked_add(f.virtual_rows) != Some(rows)) {
        return Err(CudaCppError::message("invalid SFNNv20 FT factorizer dimensions"));
    }
    // The backend validates shape, ownership, and all buffer lengths.
    check(unsafe {
        bulletou_sfnn2_ft_reference(
            ctx.as_ptr(),
            stm.as_ptr(),
            nstm.as_ptr(),
            weights.as_ptr(),
            bias.as_ptr(),
            ptr(gradients.as_ref().map(|g| g.upstream)),
            output.as_ptr(),
            ptr(gradients.as_ref().map(|g| g.weights)),
            ptr(gradients.as_ref().map(|g| g.bias)),
            batch,
            active,
            rows,
            width,
            qat_mode,
            f.base,
            f.virtual_rows,
            f.alpha,
            ptr(cache),
            ptr(quant_ft),
            i32::from(half_grad),
            i32::from(output_transposed),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fused_transposed_forward_matches_forward_and_transpose() {
        let ctx=Context::new(0).unwrap();
        for width in [128usize,1024,1536,2048,2304] {
            let (batch,active,base,virtual_rows)=(19,3,4,2);
            for factorized in [false,true] {
                let rows=base+virtual_rows;
                let mut stm=Vec::new(); let mut nstm=Vec::new();
                for sample in 0..batch {
                    stm.extend_from_slice(&[0,if sample%5==0 { rows as i32 } else {1},-1]);
                    nstm.extend_from_slice(&[2,if sample%3==0 {3} else {-1},-1]);
                }
                let stm=I32Buffer::from_host(&ctx,&stm).unwrap(); let nstm=I32Buffer::from_host(&ctx,&nstm).unwrap();
                let mut host:Vec<f32>=(0..rows*width).map(|i| ((i%31) as f32-15.0)/256.0).collect();
                host[0]=0.75; host[width/2+1]=-0.75; host[width+3]=f32::NAN;
                let weights=F32Buffer::from_host(&ctx,&host).unwrap();
                let bias=F32Buffer::from_host(&ctx,&(0..width).map(|i| (i%5) as f32/8.0).collect::<Vec<_>>()).unwrap();
                let normal=F32Buffer::new(&ctx,batch*width).unwrap(); let fused=F32Buffer::new(&ctx,batch*width).unwrap();
                let nc=F32Buffer::new(&ctx,batch*width/2).unwrap(); nc.fill(&ctx,0.0).unwrap();
                let fc=F32Buffer::new(&ctx,batch*width/2).unwrap(); fc.fill(&ctx,0.0).unwrap();
                let factor=factorized.then_some(Factorizer {base,virtual_rows,alpha:0.5});
                let quant=F32Buffer::new(&ctx,((if factorized {base} else {rows})*width+3)/4).unwrap();
                prepare_ft_mode(&ctx,&weights,&quant,rows,width,factor,true).unwrap();
                forward_backward_factorized_layout(&ctx,&stm,&nstm,&weights,&bias,&normal,None,batch,active,rows,width,
                    2,factor,Some(&nc),Some(&quant),false,false).unwrap();
                forward_backward_factorized_layout(&ctx,&stm,&nstm,&weights,&bias,&fused,None,batch,active,rows,width,
                    2,factor,Some(&fc),Some(&quant),false,true).unwrap();
                let a=normal.download(&ctx).unwrap(); let b=fused.download(&ctx).unwrap();
                for s in 0..batch { for j in 0..width {
                    let (x,y)=(a[s*width+j],b[j*batch+s]);
                    assert!((x.is_nan() && y.is_nan()) || x.to_bits()==y.to_bits(),"width={width} sample={s} unit={j}: {x} != {y}");
                }}
                assert_eq!(nc.download(&ctx).unwrap().iter().map(|v|v.to_bits()).collect::<Vec<_>>(),
                    fc.download(&ctx).unwrap().iter().map(|v|v.to_bits()).collect::<Vec<_>>());
            }
        }
    }
    #[test]
    #[ignore = "GPU timing benchmark"]
    fn benchmark_float_forward() {
        let ctx=Context::new(0).unwrap();
        let (batch,active,width,base,virtual_rows)=(65536,40,1024,73305,1629);
        let rows=base+virtual_rows;
        let ids:Vec<i32>=(0..batch*active).map(|i| ((i*43)%base) as i32).collect();
        let stm=I32Buffer::from_host(&ctx,&ids).unwrap(); let nstm=I32Buffer::from_host(&ctx,&ids).unwrap();
        let weights=F32Buffer::new(&ctx,rows*width).unwrap(); weights.fill(&ctx,0.001).unwrap();
        let bias=F32Buffer::from_host(&ctx,&vec![0.25;width]).unwrap();
        let output=F32Buffer::new(&ctx,batch*width).unwrap();
        let factor=Some(Factorizer {base,virtual_rows,alpha:0.5});
        let run=|| forward_backward_factorized_mode(&ctx,&stm,&nstm,&weights,&bias,&output,None,batch,active,rows,width,0,factor,None,None,false).unwrap();
        run(); ctx.synchronize().unwrap(); let start=std::time::Instant::now();
        for _ in 0..20 { run(); } ctx.synchronize().unwrap();
        eprintln!("FT_FLOAT_FORWARD_MS={:.3}",start.elapsed().as_secs_f64()*50.0);
    }
    #[test]
    fn paired_float_forward_matches_reference() {
        let ctx=Context::new(0).unwrap();
        for width in [12usize,1024,1536,2048,2304] {
            let (batch,active,base,virtual_rows)=(3,3,4,2); let rows=base+virtual_rows;
            let stm=I32Buffer::from_host(&ctx,&[0,1,-1, 2,3,-1, 0,4,-1]).unwrap();
            let nstm=I32Buffer::from_host(&ctx,&[1,2,-1, 0,3,-1, 0,2,-1]).unwrap();
            let mut host:Vec<f32>=(0..rows*width).map(|i| ((i%31) as f32-15.0)/256.0).collect();
            host[0]=0.75; host[width+3]=f32::NAN;
            let weights=F32Buffer::from_host(&ctx,&host).unwrap();
            let bias=F32Buffer::from_host(&ctx,&(0..width).map(|i| (i%5) as f32/8.0).collect::<Vec<_>>()).unwrap();
            let fast=F32Buffer::new(&ctx,batch*width).unwrap(); let reference=F32Buffer::new(&ctx,batch*width).unwrap();
            let cache=F32Buffer::new(&ctx,batch*width/2).unwrap();
            for factor in [None,Some(Factorizer {base,virtual_rows,alpha:0.5})] {
                for (out,c) in [(&fast,None),(&reference,Some(&cache))] {
                    forward_backward_factorized_mode(&ctx,&stm,&nstm,&weights,&bias,out,None,batch,active,rows,width,0,factor,c,None,false).unwrap();
                }
                for (i,(a,b)) in fast.download(&ctx).unwrap().iter().zip(reference.download(&ctx).unwrap()).enumerate() {
                    assert!((a.is_nan() && b.is_nan()) || a.to_bits()==b.to_bits(),"width={width} index={i}: {a} != {b}");
                }
            }
        }
    }
    #[test]
    fn paired_fake_forward_matches_reference_including_out_of_range() {
        let ctx = Context::new(0).unwrap();
        for width in [12usize, 1024, 1536, 2048, 2304] {
            let batch=3; let active=3; let base=4; let virtual_rows=2; let rows=base+virtual_rows;
            let stm=I32Buffer::from_host(&ctx,&[0,1,-1, 2,3,-1, 0,4,-1]).unwrap();
            let nstm=I32Buffer::from_host(&ctx,&[1,2,-1, 0,3,-1, 0,2,-1]).unwrap();
            let mut host: Vec<f32>=(0..rows*width).map(|i| ((i%31) as f32-15.0)/256.0).collect();
            host[0]=0.75; host[width/2+1]=-0.75; host[width+3]=f32::NAN;
            let weights=F32Buffer::from_host(&ctx,&host).unwrap();
            let bias=F32Buffer::from_host(&ctx,&(0..width).map(|i| (i%5) as f32/8.0).collect::<Vec<_>>()).unwrap();
            let out_fast=F32Buffer::new(&ctx,batch*width).unwrap(); let out_ref=F32Buffer::new(&ctx,batch*width).unwrap();
            let cache_fast=F32Buffer::new(&ctx,batch*width/2).unwrap(); let cache_ref=F32Buffer::new(&ctx,batch*width/2).unwrap();
            let quant=F32Buffer::new(&ctx,(base*width+3)/4).unwrap();
            let factor=Some(Factorizer {base,virtual_rows,alpha:0.5});
            prepare_ft_mode(&ctx,&weights,&quant,rows,width,factor,true).unwrap();
            for (output,cache,q) in [(&out_fast,&cache_fast,Some(&quant)),(&out_ref,&cache_ref,None)] {
                forward_backward_factorized_mode(&ctx,&stm,&nstm,&weights,&bias,output,None,batch,active,
                    rows,width,2,factor,Some(cache),q,false).unwrap();
            }
            let a=out_fast.download(&ctx).unwrap(); let b=out_ref.download(&ctx).unwrap();
            let ca=cache_fast.download(&ctx).unwrap(); let cb=cache_ref.download(&ctx).unwrap();
            for i in 0..a.len() {
                assert!((a[i].is_nan() && b[i].is_nan()) || a[i]==b[i],"width={width} index={i} fast={} ref={}",a[i],b[i]);
                if i%2==0 && a[i].is_finite() && a[i+1].is_finite() {
                    assert_eq!(ca[i/2].to_bits(),cb[i/2].to_bits(),"cache width={width} index={i}");
                }
            }
        }
    }
    #[test]
    fn paired_fake_forward_cyf_extra_fallback_skips_factorizer() {
        let ctx=Context::new(0).unwrap();
        let (batch,active,width,base,virtual_rows)=(1,2,128,74_601,1_629);
        let rows=base+virtual_rows;
        let stm=I32Buffer::from_host(&ctx,&[0,73_306]).unwrap();
        let nstm=I32Buffer::from_host(&ctx,&[-1,-1]).unwrap();
        let mut host=vec![0.0;rows*width];
        host[73_306*width]=0.75;
        host[(base+73_306%virtual_rows)*width]=0.25;
        let weights=F32Buffer::from_host(&ctx,&host).unwrap();
        let mut biases=vec![0.25;width]; biases[0]=-0.375;
        let bias=F32Buffer::from_host(&ctx,&biases).unwrap();
        let fast=F32Buffer::new(&ctx,batch*width).unwrap(); let reference=F32Buffer::new(&ctx,batch*width).unwrap();
        let fc=F32Buffer::new(&ctx,batch*width/2).unwrap(); let rc=F32Buffer::new(&ctx,batch*width/2).unwrap();
        let quant=F32Buffer::new(&ctx,(base*width+3)/4).unwrap();
        let factor=Some(Factorizer {base,virtual_rows,alpha:1.0});
        prepare_ft_mode(&ctx,&weights,&quant,rows,width,factor,true).unwrap();
        for (out,cache,q) in [(&fast,&fc,Some(&quant)),(&reference,&rc,None)] {
            forward_backward_factorized_mode(&ctx,&stm,&nstm,&weights,&bias,out,None,batch,active,rows,width,2,
                factor,Some(cache),q,false).unwrap();
        }
        assert_eq!(fast.download(&ctx).unwrap(),reference.download(&ctx).unwrap());
        assert_eq!(fc.download(&ctx).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            rc.download(&ctx).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        let transposed=F32Buffer::new(&ctx,batch*width).unwrap(); let tc=F32Buffer::new(&ctx,batch*width/2).unwrap();
        forward_backward_factorized_layout(&ctx,&stm,&nstm,&weights,&bias,&transposed,None,batch,active,rows,width,2,
            factor,Some(&tc),Some(&quant),false,true).unwrap();
        assert_eq!(transposed.download(&ctx).unwrap(),reference.download(&ctx).unwrap());
        assert_eq!(tc.download(&ctx).unwrap().iter().map(|x|x.to_bits()).collect::<Vec<_>>(),
            rc.download(&ctx).unwrap().iter().map(|x|x.to_bits()).collect::<Vec<_>>());
        // CYF extra features must also skip the factorizer in unquantized forward.
        for (out, cache) in [(&fast,None),(&reference,Some(&rc))] {
            forward_backward_factorized_mode(&ctx,&stm,&nstm,&weights,&bias,out,None,batch,active,rows,width,0,
                factor,cache,None,false).unwrap();
        }
        assert_eq!(fast.download(&ctx).unwrap(),reference.download(&ctx).unwrap());
    }
    #[test]
    fn inverse_index_half_gradients_match_reference_with_factorizer() {
        let ctx = Context::new(0).unwrap();
        for qat in [0, 2] {
        for width in [1024, 1536, 2048, 2304] {
            let (batch, base, virtual_rows, active) = (1025, 73_305, 1_629, 3);
            let rows = base + virtual_rows;
            let mut stm = Vec::with_capacity(batch * active);
            let mut nstm = Vec::with_capacity(batch * active);
            for i in 0..batch {
                stm.extend_from_slice(&[0, 1_629, if i % 2 == 0 { 4 } else { -1 }]);
                nstm.extend_from_slice(&[1, 1_630, if i % 3 == 0 { 4 } else { -1 }]);
            }
            let stm = I32Buffer::from_host(&ctx, &stm).unwrap();
            let nstm = I32Buffer::from_host(&ctx, &nstm).unwrap();
            let mut initial_weights = vec![0.0; rows * width];
            for row in [0, 1, 4, 1_629, 1_630, base, base + 1, base + 4] {
                for unit in 0..width {
                    initial_weights[row * width + unit] = ((unit % 9) as f32 - 4.0) / 2048.0;
                }
            }
            let weights = F32Buffer::from_host(&ctx, &initial_weights).unwrap();
            drop(initial_weights);
            let mut biases = vec![0.25; width];
            biases[width / 2..].fill(0.5);
            biases[0] = -0.25;
            biases[1] = 1.5;
            let bias = F32Buffer::from_host(&ctx, &biases).unwrap();
            let upstream_values: Vec<f32> = (0..batch * width)
                .map(|i| if i % 997 == 0 { 0.1 } else { ((i % 13) as f32 - 6.0) / 4096.0 }).collect();
            let upstream = F32Buffer::from_host(&ctx, &upstream_values).unwrap();
            let out = F32Buffer::new(&ctx, batch * width).unwrap();
            let cache = F32Buffer::new(&ctx, batch * width / 2).unwrap();
            let fast_weights = F32Buffer::new(&ctx, rows * width).unwrap();
            let reference_weights = F32Buffer::new(&ctx, rows * width).unwrap();
            let fast_bias = F32Buffer::new(&ctx, width).unwrap();
            let reference_bias = F32Buffer::new(&ctx, width).unwrap();
            let float_cache=F32Buffer::new(&ctx,2*batch*width).unwrap();
            let factor = Some(Factorizer { base, virtual_rows, alpha: 0.5 });
            let run = |gradient, cache_arg, half| forward_backward_factorized_mode(
                &ctx, &stm, &nstm, &weights, &bias, &out, gradient, batch, active,
                rows, width, qat, factor, cache_arg, None, half).unwrap();
            for half in [false, true] {
                run(None, Some(&cache), half);
                run(Some(Gradients { upstream: &upstream, weights: &fast_weights, bias: &fast_bias }), Some(&cache), half);
                let fast_counts = if half { Some(ctx.take_ft_half_grad_counts().unwrap()) } else { None };
                // Without the cache the correctness-first kernel recomputes activations.
                run(Some(Gradients { upstream: &upstream, weights: &reference_weights, bias: &reference_bias }), None, half);
                if let Some(fast_counts) = fast_counts {
                    assert_eq!(fast_counts, ctx.take_ft_half_grad_counts().unwrap());
                    assert!(fast_counts[0] > 0);
                }
                let offsets: Vec<usize> = [0, 1, 4, 1_629, 1_630, 5, base, base + 1, base + 4]
                    .into_iter().flat_map(|row| [0, 17, width/2, width-1].map(move |unit| row * width + unit)).collect();
                let fast = probe(&ctx, &fast_weights, &offsets).unwrap();
                let reference = probe(&ctx, &reference_weights, &offsets).unwrap();
                for (a, b) in fast.iter().zip(&reference) {
                    assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "fast={a} reference={b}");
                }
                for (a, b) in fast_bias.download(&ctx).unwrap().iter().zip(reference_bias.download(&ctx).unwrap()) {
                    assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "fast={a} reference={b}");
                }
                if qat == 0 {
                    run(None,Some(&float_cache),half);
                    run(Some(Gradients { upstream:&upstream,weights:&fast_weights,bias:&fast_bias }),Some(&float_cache),half);
                    if half { assert_eq!(fast_counts.unwrap(),ctx.take_ft_half_grad_counts().unwrap()); }
                    let cached=probe(&ctx,&fast_weights,&offsets).unwrap();
                    for (a,b) in cached.iter().zip(&reference) {
                        assert!((a-b).abs() <= 1e-5*(1.0+b.abs()),"cached={a} reference={b}");
                    }
                    for (a,b) in fast_bias.download(&ctx).unwrap().iter().zip(reference_bias.download(&ctx).unwrap()) {
                        assert!((a-b).abs() <= 1e-5*(1.0+b.abs()),"cached={a} reference={b}");
                    }
                }
            }
        }
        }
    }
    #[test]
    fn cyf_inverse_index_excludes_extra_features_from_virtual_gradient() {
        let ctx = Context::new(0).unwrap();
        let (batch,width,base,virtual_rows,active)=(1024,1024,291_321,1_629,2);
        let rows=base+virtual_rows;
        let stm=I32Buffer::from_host(&ctx,&[0,73_306].repeat(batch)).unwrap();
        let nstm=I32Buffer::from_host(&ctx,&[-1,-1].repeat(batch)).unwrap();
        let weights=F32Buffer::new(&ctx,rows*width).unwrap(); weights.fill(&ctx,0.0).unwrap();
        let bias=F32Buffer::from_host(&ctx,&vec![0.25;width]).unwrap();
        let upstream=F32Buffer::from_host(&ctx,&vec![1.0/1024.0;batch*width]).unwrap();
        let output=F32Buffer::new(&ctx,batch*width).unwrap();
        let cache=F32Buffer::new(&ctx,batch*width/2).unwrap();
        let gw=F32Buffer::new(&ctx,rows*width).unwrap(); let gb=F32Buffer::new(&ctx,width).unwrap();
        let factor=Some(Factorizer { base,virtual_rows,alpha:0.5 });
        for qat in [0, 2] {
        let run=|g,c,half| forward_backward_factorized_mode(&ctx,&stm,&nstm,&weights,&bias,&output,g,batch,active,
            rows,width,qat,factor,c,None,half).unwrap();
        for half in [false,true] {
            run(None,Some(&cache),half);
            run(Some(Gradients { upstream:&upstream,weights:&gw,bias:&gb }),Some(&cache),half);
            let offsets=[0,73_306*width,base*width,(base+73_306%virtual_rows)*width];
            let fast=probe(&ctx,&gw,&offsets).unwrap();
            run(Some(Gradients { upstream:&upstream,weights:&gw,bias:&gb }),None,half);
            let reference=probe(&ctx,&gw,&offsets).unwrap();
            for (a,b) in fast.iter().zip(&reference) { assert!((a-b).abs()<1e-5,"fast={a} reference={b}"); }
            assert!(fast[0]>0.0 && fast[1]>0.0);
            assert!((fast[2]-0.5*fast[0]).abs()<1e-5);
            assert_eq!(fast[3],0.0);
        }
        }
    }
    #[test]
    fn effective_range_stats_distinguish_raw_and_quantized_overflow() {
        let ctx=Context::new(0).unwrap();
        let base=3; let width=4; let virtual_rows=1;
        let physical=[0.0,0.49,0.5,-0.5, 0.1,0.4965,-0.497,0.51, -0.1,0.4,-0.4,0.0];
        let virtual_w=[0.01,0.0,0.0,0.0];
        let values: Vec<f32>=physical.into_iter().chain(virtual_w).collect();
        let w=F32Buffer::from_host(&ctx,&values).unwrap();
        let stats=range_stats(&ctx,&w,base,virtual_rows,width,1.0).unwrap();
        let mut raw=0; let mut quant=0; let mut max_abs=0.0f32;
        for i in 0..base*width {
            let v=values[i]+values[base*width+i%width];
            raw+=u64::from(v.abs()>127.0/256.0);
            quant+=u64::from((v*256.0).round_ties_even().abs()>127.0);
            max_abs=max_abs.max(v.abs());
        }
        assert_eq!((stats.total,stats.raw_exceeded,stats.quantized_exceeded),(12,raw,quant));
        assert!((stats.max_abs-max_abs).abs()<1e-6);
        clip_effective(&ctx,&w,base,virtual_rows,width,1.0).unwrap();
        let clipped=range_stats(&ctx,&w,base,virtual_rows,width,1.0).unwrap();
        assert_eq!(clipped.quantized_exceeded,0);
        assert!(clipped.max_abs<=127.0/256.0+1e-6);
    }
    #[test]
    fn stockfish_fake_quant_keeps_out_of_range_ft_and_ste() {
        let ctx = Context::new(0).unwrap();
        let weights = F32Buffer::from_host(&ctx, &[0.8,0.4,-0.3,0.2, -0.7,0.1,0.55,0.4, 0.03,-0.01,0.02,-0.02]).unwrap();
        let bias = F32Buffer::from_host(&ctx, &[0.1;4]).unwrap();
        let ids = I32Buffer::from_host(&ctx, &[0,1]).unwrap();
        let output = F32Buffer::new(&ctx, 4).unwrap();
        let cache = F32Buffer::new(&ctx, 4).unwrap();
        let quant = F32Buffer::new(&ctx, 2).unwrap();
        let upstream = F32Buffer::from_host(&ctx, &[1.0;4]).unwrap();
        let gw = F32Buffer::new(&ctx, 12).unwrap(); let gb = F32Buffer::new(&ctx, 4).unwrap();
        let factorizer = Some(Factorizer { base: 2, virtual_rows: 1, alpha: 0.5 });
        prepare_ft_mode(&ctx, &weights, &quant, 3, 4, factorizer, true).unwrap();
        for prepared in [None, Some(&quant)] {
            forward_backward_factorized_mode(&ctx, &ids, &ids, &weights, &bias, &output, None,
                1, 2, 3, 4, 2, factorizer, Some(&cache), prepared, false).unwrap();
            let out = output.download(&ctx).unwrap();
            for (a,b) in out.iter().zip([0.0859375,0.3984375,0.0859375,0.3984375]) { assert!((a-b).abs()<1e-7); }
            forward_backward_factorized_mode(&ctx, &ids, &ids, &weights, &bias, &output,
                Some(Gradients { upstream: &upstream, weights: &gw, bias: &gb }),
                1, 2, 3, 4, 2, factorizer, Some(&cache), prepared, false).unwrap();
            let expected = [0.7421875, 1.3671875, 0.46875, 1.1796875];
            for (a,b) in gb.download(&ctx).unwrap().iter().zip(expected) { assert!((a-b).abs()<1e-6); }
            for row in gw.download(&ctx).unwrap().chunks_exact(4) {
                for (a,b) in row.iter().zip(expected) { assert!((a-b).abs()<1e-6); }
            }
        }
        forward_backward_factorized_mode(&ctx, &ids, &ids, &weights, &bias, &output, None,
            1, 2, 3, 4, 1, factorizer, None, None, false).unwrap();
        assert_ne!(output.download(&ctx).unwrap(), vec![0.0859375,0.3984375,0.0859375,0.3984375],
            "engine-integer evaluation must remain separate from fake quantization");
    }
    #[test]
    fn stockfish_fake_quant_ft_clamp_boundaries_match_fused_kernel() {
        let ctx=Context::new(0).unwrap();
        let weights=F32Buffer::from_host(&ctx,&[0.0;4]).unwrap();
        let bias=F32Buffer::from_host(&ctx,&[0.0,255.0/256.0,0.5,0.5]).unwrap();
        let ids=I32Buffer::from_host(&ctx,&[-1]).unwrap();
        let out=F32Buffer::new(&ctx,4).unwrap(); let cache=F32Buffer::new(&ctx,4).unwrap();
        let up=F32Buffer::from_host(&ctx,&[1.0;4]).unwrap(); let gw=F32Buffer::new(&ctx,4).unwrap(); let gb=F32Buffer::new(&ctx,4).unwrap();
        forward_backward_factorized_mode(&ctx,&ids,&ids,&weights,&bias,&out,None,1,1,1,4,2,None,Some(&cache),None,false).unwrap();
        forward_backward_factorized_mode(&ctx,&ids,&ids,&weights,&bias,&out,
            Some(Gradients { upstream:&up,weights:&gw,bias:&gb }),1,1,1,4,2,None,Some(&cache),None,false).unwrap();
        let g=gb.download(&ctx).unwrap();
        for (x,y) in g.iter().zip([0.0,0.0,0.0,510.0/256.0]) { assert!((x-y).abs()<1e-6,"{x} != {y}"); }
    }
    #[test]
    fn stockfish_fake_quant_ft_bias_and_accumulator_do_not_wrap() {
        let ctx=Context::new(0).unwrap();
        let weights=F32Buffer::from_host(&ctx,&[-127.9,0.0]).unwrap();
        let bias=F32Buffer::from_host(&ctx,&[128.0,0.5]).unwrap();
        let ids=I32Buffer::from_host(&ctx,&[0]).unwrap(); let out=F32Buffer::new(&ctx,2).unwrap();
        let quant=F32Buffer::new(&ctx,1).unwrap();
        prepare_ft_mode(&ctx,&weights,&quant,1,2,None,true).unwrap();
        for prepared in [None,Some(&quant)] {
            forward_backward_factorized_mode(&ctx,&ids,&ids,&weights,&bias,&out,None,1,1,1,2,2,None,None,prepared,false).unwrap();
            assert_eq!(out.download(&ctx).unwrap(),vec![0.046875;2]);
        }
    }
    #[test]
    fn qat_cache_matches_recomputed_forward_and_gradients() {
        let ctx = Context::new(0).unwrap();
        let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
        let batch = 4; let active = 2; let width = 8;
        let stm = I32Buffer::from_host(&ctx, &[0, 1, 1, 2, 2, -1, 4, -1]).unwrap();
        let nstm = I32Buffer::from_host(&ctx, &[2, 1, 1, 0, 0, -1, 4, -1]).unwrap();
        let bias = f(&[-0.02, 0.0, 254.0/256.0, 255.0/256.0, 0.15, 0.5, 1.1, 0.01]);
        let up = f(&(0..batch*width).map(|i| (i as f32 - 13.0) / 37.0).collect::<Vec<_>>());
        for factorizer in [None, Some(Factorizer { base: 3, virtual_rows: 1, alpha: 0.5 })] {
            let rows = if factorizer.is_some() { 4 } else { 3 };
            let weights = f(&(0..rows*width).map(|i| (i as f32 % 7.0 - 3.0)/256.0).collect::<Vec<_>>());
            let out = F32Buffer::new(&ctx, batch*width).unwrap();
            let gw = F32Buffer::new(&ctx, rows*width).unwrap();
            let gb = F32Buffer::new(&ctx, width).unwrap();
            forward_backward_factorized(&ctx, &stm, &nstm, &weights, &bias, &out,
                Some(Gradients { upstream: &up, weights: &gw, bias: &gb }),
                batch, active, rows, width, true, factorizer).unwrap();
            let baseline = [&out, &gw, &gb].map(|b| b.download(&ctx).unwrap());
            let cache = F32Buffer::new(&ctx, batch*width/2).unwrap();
            let physical = factorizer.map_or(rows, |f| f.base);
            let quant_ft = F32Buffer::new(&ctx, (physical*width+3)/4).unwrap();
            prepare_ft(&ctx, &weights, &quant_ft, rows, width, factorizer).unwrap();
            forward_backward_factorized_prepared(&ctx, &stm, &nstm, &weights, &bias, &out,
                None, batch, active, rows, width, true, factorizer, Some(&cache), Some(&quant_ft)).unwrap();
            forward_backward_factorized_prepared(&ctx, &stm, &nstm, &weights, &bias, &out,
                Some(Gradients { upstream: &up, weights: &gw, bias: &gb }),
                batch, active, rows, width, true, factorizer, Some(&cache), Some(&quant_ft)).unwrap();
            for (buffer, expected) in [&out, &gw, &gb].into_iter().zip(baseline) {
                for (actual, reference) in buffer.download(&ctx).unwrap().iter().zip(expected) {
                    assert!((actual.is_nan() && reference.is_nan()) || (actual-reference).abs() < 2e-6,
                        "factorizer={factorizer:?}, {actual} != {reference}");
                }
            }
        }
    }
    #[test]
    fn half_weight_gradients_scale_round_clip_and_leave_bias_full_precision() {
        let ctx = Context::new(0).unwrap();
        let stm = I32Buffer::from_host(&ctx, &[0]).unwrap();
        let nstm = I32Buffer::from_host(&ctx, &[-1]).unwrap();
        let weights = F32Buffer::from_host(&ctx, &[0.0; 4]).unwrap();
        let bias = F32Buffer::from_host(&ctx, &[0.25, 0.5]).unwrap();
        let upstream = F32Buffer::from_host(&ctx, &[1.0003/8192.0, 0.0]).unwrap();
        let output = F32Buffer::new(&ctx, 2).unwrap();
        let gw = F32Buffer::new(&ctx, 4).unwrap(); let gb = F32Buffer::new(&ctx, 2).unwrap();
        let factorizer = Some(Factorizer { base: 1, virtual_rows: 1, alpha: 0.5 });
        forward_backward_factorized_with_half_grad(&ctx, &stm, &nstm, &weights, &bias, &output,
            Some(Gradients { upstream: &upstream, weights: &gw, bias: &gb }), 1, 1, 2, 2, false, factorizer, None, None, true).unwrap();
        let got = gw.download(&ctx).unwrap(); let biases = gb.download(&ctx).unwrap();
        assert_eq!(got, vec![1.0/16384.0, 0.5/16384.0, 0.5/16384.0, 0.25/16384.0]);
        assert_eq!(biases, vec![1.0003/16384.0, 1.0003/32768.0]);
        assert_eq!(ctx.take_ft_half_grad_counts().unwrap(), [0, 0]);
        upstream.upload(&ctx, &[1000.0, 0.0]).unwrap();
        forward_backward_factorized_with_half_grad(&ctx, &stm, &nstm, &weights, &bias, &output,
            Some(Gradients { upstream: &upstream, weights: &gw, bias: &gb }), 1, 1, 2, 2, false, factorizer, None, None, true).unwrap();
        let got = gw.download(&ctx).unwrap();
        assert_eq!(got, vec![65504.0/16384.0, 65504.0/16384.0, 32752.0/16384.0, 32752.0/16384.0]);
        assert_eq!(gb.download(&ctx).unwrap(), vec![500.0, 250.0]);
        assert_eq!(ctx.take_ft_half_grad_counts().unwrap(), [2, 0]);
        forward_backward_factorized(&ctx, &stm, &nstm, &weights, &bias, &output,
            Some(Gradients { upstream: &upstream, weights: &gw, bias: &gb }), 1, 1, 2, 2, false, factorizer).unwrap();
        assert_eq!(gw.download(&ctx).unwrap(), vec![500.0, 250.0, 250.0, 125.0]);
    }
    #[test]
    fn prepared_ft_rounds_after_factorizer_and_clips_to_i8() {
        let ctx = Context::new(0).unwrap();
        let weights = F32Buffer::from_host(&ctx, &[0.0, 1.0/256.0, -1.0/256.0, -3.0,
            1.0/256.0, 1.0/256.0, -1.0/256.0, 0.0]).unwrap();
        let output = F32Buffer::new(&ctx, 1).unwrap();
        prepare_ft(&ctx, &weights, &output, 2, 4,
            Some(Factorizer { base: 1, virtual_rows: 1, alpha: 0.5 })).unwrap();
        let bytes = output.download(&ctx).unwrap()[0].to_bits().to_le_bytes();
        assert_eq!(bytes.map(|b| b as i8), [0, 2, -2, -127]);
        let plain = F32Buffer::from_host(&ctx, &[0.5/256.0, 1.5/256.0, -1.5/256.0, 3.0]).unwrap();
        prepare_ft(&ctx, &plain, &output, 1, 4, None).unwrap();
        let bytes = output.download(&ctx).unwrap()[0].to_bits().to_le_bytes();
        assert_eq!(bytes.map(|b| b as i8), [0, 2, -2, 127]);
    }
    #[test]
    fn probe_reads_selected_cells_and_rejects_invalid_offsets() {
        let ctx = Context::new(0).unwrap();
        let w = F32Buffer::from_host(&ctx, &[1.0, -2.0, 3.0]).unwrap();
        assert_eq!(probe(&ctx, &w, &[2, 0, 2]).unwrap(), vec![3.0, 1.0, 3.0]);
        assert!(probe(&ctx, &w, &[3]).is_err());
        assert!(probe(&ctx, &w, &[]).unwrap().is_empty());
    }
    #[test]
    fn cyf_extra_rows_do_not_receive_halfka_factorizer() {
        let ctx = Context::new(0).unwrap();
        let base = 291_321usize;
        let virtual_rows = 1629usize;
        let width = 2usize;
        let mut weights = vec![0.0; (base + virtual_rows) * width];
        weights[0] = 0.1;
        weights[1] = 0.1;
        weights[73_305 * width] = 0.05;
        weights[73_305 * width + 1] = 0.05;
        weights[base * width] = 0.2;
        weights[base * width + 1] = 0.4;
        let w = F32Buffer::from_host(&ctx, &weights).unwrap();
        let bias = F32Buffer::from_host(&ctx, &[0.1, 0.1]).unwrap();
        let idx = I32Buffer::from_host(&ctx, &[0, 73_305]).unwrap();
        let empty = I32Buffer::from_host(&ctx, &[-1, -1]).unwrap();
        let out = F32Buffer::new(&ctx, 2).unwrap();
        let up = F32Buffer::from_host(&ctx, &[1.0, 0.0]).unwrap();
        let gw = F32Buffer::new(&ctx, weights.len()).unwrap();
        let gb = F32Buffer::new(&ctx, 2).unwrap();
        forward_backward_factorized(
            &ctx,
            &idx,
            &empty,
            &w,
            &bias,
            &out,
            Some(Gradients { upstream: &up, weights: &gw, bias: &gb }),
            1,
            2,
            base + virtual_rows,
            width,
            false,
            Some(Factorizer { base, virtual_rows, alpha: 1.0 }),
        )
        .unwrap();
        assert!((out.download(&ctx).unwrap()[0] - 0.45 * 0.65).abs() < 1e-6);
        let g = gw.download(&ctx).unwrap();
        assert!((g[base * width] - 0.65).abs() < 1e-6);
        assert!((g[base * width + 1] - 0.45).abs() < 1e-6);
        let factorizer = Some(Factorizer { base, virtual_rows, alpha: 1.0 });
        forward_backward_factorized(&ctx, &idx, &empty, &w, &bias, &out,
            Some(Gradients { upstream: &up, weights: &gw, bias: &gb }),
            1, 2, base + virtual_rows, width, true, factorizer).unwrap();
        let baseline_out = out.download(&ctx).unwrap();
        let baseline_gw = gw.download(&ctx).unwrap();
        let baseline_gb = gb.download(&ctx).unwrap();
        let cache = F32Buffer::new(&ctx, width/2).unwrap();
        let quant_ft = F32Buffer::new(&ctx, (base*width+3)/4).unwrap();
        prepare_ft(&ctx, &w, &quant_ft, base+virtual_rows, width, factorizer).unwrap();
        forward_backward_factorized_prepared(&ctx, &idx, &empty, &w, &bias, &out, None,
            1, 2, base + virtual_rows, width, true, factorizer, Some(&cache), Some(&quant_ft)).unwrap();
        forward_backward_factorized_prepared(&ctx, &idx, &empty, &w, &bias, &out,
            Some(Gradients { upstream: &up, weights: &gw, bias: &gb }),
            1, 2, base + virtual_rows, width, true, factorizer, Some(&cache), Some(&quant_ft)).unwrap();
        assert_eq!(out.download(&ctx).unwrap(), baseline_out);
        assert_eq!(gw.download(&ctx).unwrap(), baseline_gw);
        assert_eq!(gb.download(&ctx).unwrap(), baseline_gb);
        weights[73_305 * width] = 1.0;
        w.upload(&ctx, &weights).unwrap();
        clip_effective(&ctx, &w, base, virtual_rows, width, 1.0).unwrap();
        let projected = w.download(&ctx).unwrap();
        assert_eq!(projected[73_305 * width], 127.0 / 256.0);
        assert_eq!(&projected[base * width..base * width + 2], &weights[base * width..base * width + 2]);
    }
    #[test]
    fn clip_effective_changes_only_physical_rows() {
        let ctx = Context::new(0).unwrap();
        let initial = [1.0, -1.0, 0.1, -0.1, 0.25, -0.25, 0.3, -0.3, 0.8, -0.8, -0.4, 0.4];
        let weights = F32Buffer::from_host(&ctx, &initial).unwrap();
        clip_effective(&ctx, &weights, 4, 2, 2, 0.5).unwrap();
        let got = weights.download(&ctx).unwrap();
        assert_eq!(&got[8..], &initial[8..]);
        let limit = 127.0 / 256.0;
        for row in 0..4 {
            for u in 0..2 {
                let shared = 0.5 * initial[8 + (row % 2) * 2 + u];
                let expected = (initial[row * 2 + u] + shared).clamp(-limit, limit) - shared;
                assert_eq!(got[row * 2 + u], expected);
            }
        }
        let plain = F32Buffer::from_host(&ctx, &[1.0, -1.0]).unwrap();
        clip_effective(&ctx, &plain, 1, 0, 2, 1.0).unwrap();
        assert_eq!(plain.download(&ctx).unwrap(), vec![limit, -limit]);
        assert!(clip_effective(&ctx, &plain, 1, 0, 2, f32::NAN).is_err());
    }
    #[test]
    fn factorized_ft_folds_before_quantizing_and_accumulates_shared_gradients() {
        let ctx = Context::new(0).unwrap();
        let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
        let idx = I32Buffer::from_host(&ctx, &[0, 1]).unwrap();
        let empty = I32Buffer::from_host(&ctx, &[-1, -1]).unwrap();
        let weights = [0.5 / 256.0, 0.12, 0.09, 0.14, 1.0 / 256.0, 0.06];
        let folded = [
            weights[0] + 0.5 * weights[4],
            weights[1] + 0.5 * weights[5],
            weights[2] + 0.5 * weights[4],
            weights[3] + 0.5 * weights[5],
        ];
        let w = f(&weights);
        let wf = f(&folded);
        let bias = f(&[0.2, 0.3]);
        let upstream = f(&[1.0, 0.0]);
        let out = F32Buffer::new(&ctx, 2).unwrap();
        let expected_out = F32Buffer::new(&ctx, 2).unwrap();
        let gw = F32Buffer::new(&ctx, 6).unwrap();
        let gwf = F32Buffer::new(&ctx, 4).unwrap();
        let gb = F32Buffer::new(&ctx, 2).unwrap();
        let gbf = F32Buffer::new(&ctx, 2).unwrap();
        for qat in [false, true] {
            forward_backward_factorized(
                &ctx,
                &idx,
                &empty,
                &w,
                &bias,
                &out,
                Some(Gradients { upstream: &upstream, weights: &gw, bias: &gb }),
                1,
                2,
                3,
                2,
                qat,
                Some(Factorizer { base: 2, virtual_rows: 1, alpha: 0.5 }),
            )
            .unwrap();
            forward_backward_mode(
                &ctx,
                &idx,
                &empty,
                &wf,
                &bias,
                &expected_out,
                Some(Gradients { upstream: &upstream, weights: &gwf, bias: &gbf }),
                1,
                2,
                2,
                2,
                qat,
            )
            .unwrap();
            assert_eq!(out.download(&ctx).unwrap(), expected_out.download(&ctx).unwrap());
            let g = gw.download(&ctx).unwrap();
            let expected = gwf.download(&ctx).unwrap();
            assert_eq!(&g[..4], &expected);
            for unit in 0..2 {
                assert!((g[4 + unit] - 0.5 * (g[unit] + g[2 + unit])).abs() < 1e-6);
            }
            assert_eq!(gb.download(&ctx).unwrap(), gbf.download(&ctx).unwrap());
        }
    }
    #[test]
    fn qat_ft_matches_integer_fixture() {
        let ctx = Context::new(0).unwrap();
        let indices = I32Buffer::from_host(&ctx, &[-1]).unwrap();
        let weights = F32Buffer::from_host(&ctx, &[0.0, 0.0]).unwrap();
        let bias = F32Buffer::from_host(&ctx, &[1.0, 1.0]).unwrap();
        let out = F32Buffer::new(&ctx, 2).unwrap();
        forward_backward_mode(&ctx, &indices, &indices, &weights, &bias, &out, None, 1, 1, 1, 2, true).unwrap();
        assert_eq!(out.download(&ctx).unwrap(), vec![127.0 / 128.0; 2]);
    }
    #[test]
    fn qat_ft_ste_uses_quantized_accumulators() {
        let ctx = Context::new(0).unwrap();
        let idx = I32Buffer::from_host(&ctx, &[-1]).unwrap();
        let weights = F32Buffer::from_host(&ctx, &[0.0, 0.0]).unwrap();
        let bias = F32Buffer::from_host(&ctx, &[0.25, 0.5]).unwrap();
        let up = F32Buffer::from_host(&ctx, &[1.0, 0.0]).unwrap();
        let out = F32Buffer::new(&ctx, 2).unwrap();
        let gw = F32Buffer::new(&ctx, 2).unwrap();
        let gb = F32Buffer::new(&ctx, 2).unwrap();
        forward_backward_mode(
            &ctx,
            &idx,
            &idx,
            &weights,
            &bias,
            &out,
            Some(Gradients { upstream: &up, weights: &gw, bias: &gb }),
            1,
            1,
            1,
            2,
            true,
        )
        .unwrap();
        assert_eq!(out.download(&ctx).unwrap(), vec![0.125, 0.125]);
        assert_eq!(gb.download(&ctx).unwrap(), vec![0.5, 0.25]);
    }
    #[test]
    fn ft_upper_boundary_matches_stockfish_scale() {
        let ctx = Context::new(0).unwrap();
        let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
        let indices = I32Buffer::from_host(&ctx, &[-1]).unwrap();
        let weights = f(&[0.0, 0.0]);
        let bias = f(&[0.997, 0.5]);
        let upstream = f(&[1.0, 0.0]);
        let out = F32Buffer::new(&ctx, 2).unwrap();
        let gw = F32Buffer::new(&ctx, 2).unwrap();
        let gb = F32Buffer::new(&ctx, 2).unwrap();
        forward_backward(
            &ctx,
            &indices,
            &indices,
            &weights,
            &bias,
            &out,
            Some(Gradients { upstream: &upstream, weights: &gw, bias: &gb }),
            1,
            1,
            1,
            2,
        )
        .unwrap();
        assert!((out.download(&ctx).unwrap()[0] - (255.0 / 256.0) * 0.5).abs() < 1e-7);
        let g = gb.download(&ctx).unwrap();
        assert_eq!(g[0], 0.0);
        assert!((g[1] - 255.0 / 256.0).abs() < 1e-7);
    }
    #[test]
    fn two_perspectives_sparse_ft_gradients_match_finite_differences() {
        let ctx = Context::new(0).unwrap();
        let f = |v: &[f32]| F32Buffer::from_host(&ctx, v).unwrap();
        let stm = I32Buffer::from_host(&ctx, &[0, 1]).unwrap();
        let nstm = I32Buffer::from_host(&ctx, &[1, -1]).unwrap();
        let mut hw = vec![0.1, 0.05, 0.15, -0.05, 0.2, 0.1, 0.05, 0.1];
        let mut hb = vec![0.2, 0.3, 0.25, 0.2];
        let weights = f(&hw);
        let bias = f(&hb);
        let upstream = f(&[0.5, -0.2, 0.3, 0.8]);
        let out = F32Buffer::new(&ctx, 4).unwrap();
        let gw = F32Buffer::new(&ctx, 8).unwrap();
        let gb = F32Buffer::new(&ctx, 4).unwrap();
        forward_backward(
            &ctx,
            &stm,
            &nstm,
            &weights,
            &bias,
            &out,
            Some(Gradients { upstream: &upstream, weights: &gw, bias: &gb }),
            1,
            2,
            2,
            4,
        )
        .unwrap();
        let eval = || {
            forward_backward(&ctx, &stm, &nstm, &weights, &bias, &out, None, 1, 2, 2, 4).unwrap();
            out.download(&ctx).unwrap().iter().zip([0.5, -0.2, 0.3, 0.8]).map(|(x, g)| x * g).sum::<f32>()
        };
        macro_rules! check {
            ($host:ident,$dev:ident,$grad:ident,$i:expr) => {{
                let index = $i;
                let expected = $grad.download(&ctx).unwrap()[index];
                $host[index] += 0.001;
                $dev.upload(&ctx, &$host).unwrap();
                let plus = eval();
                $host[index] -= 0.002;
                $dev.upload(&ctx, &$host).unwrap();
                let minus = eval();
                $host[index] += 0.001;
                $dev.upload(&ctx, &$host).unwrap();
                assert!(((plus - minus) / 0.002 - expected).abs() < 0.0001, "{}[{index}]", stringify!($host));
            }};
        }
        for i in 0..8 {
            check!(hw, weights, gw, i);
        }
        for i in 0..4 {
            check!(hb, bias, gb, i);
        }
    }
}
