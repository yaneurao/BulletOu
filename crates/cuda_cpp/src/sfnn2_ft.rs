//! Correctness-first sparse SFNN2 FT. Not yet connected to the trainer.
use super::*;

unsafe extern "C" {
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
    ) -> i32;
}

pub struct Gradients<'a> {
    pub upstream: &'a F32Buffer,
    pub weights: &'a F32Buffer,
    pub bias: &'a F32Buffer,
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
    let ptr = |v: Option<&F32Buffer>| v.map_or(std::ptr::null_mut(), F32Buffer::as_ptr);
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
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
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
