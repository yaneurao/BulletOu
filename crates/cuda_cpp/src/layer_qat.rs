//! Non-BN layer QAT. When L1/L2/L3 are all selected, dense forward uses
//! integer arithmetic with tatara-style continuous activation STEs.
use super::*;

#[derive(Debug, Default)]
pub(crate) struct State {
    ft: Option<(F32Buffer, F32Buffer)>,
    l2: Option<(F32Buffer, F32Buffer)>,
    l3: Option<(F32Buffer, F32Buffer)>,
    signature: Option<(bool, bool, bool, bool, usize, u32)>,
}

pub(crate) fn enabled(lr: SfnnLayerLrMultipliers) -> bool {
    lr.qat_ft || lr.qat_l2 || lr.qat_l3
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    #[test]
    #[ignore = "requires CUDA; checks FT8 QAT through the training step"]
    fn ft8_qat_step_clips_weights_but_not_biases() {
        let ctx = Context::new(0).unwrap();
        let shape = crate::tests::tiny_sfnn_shape();
        let mut w = crate::tests::tiny_sfnn_weights(shape);
        let ft = vec![2.0; w.l0w.len()];
        let bias = vec![-0.5; shape.ft_size];
        w.l0w = &ft; w.l0b = &bias;
        w.l2fw = None; w.l2fb = None; w.l3fw = None; w.l3fb = None;
        let batch = SfnnTrainStepHostBatch { stm_indices: &[0], nstm_indices: &[0], buckets: &[0],
            targets: &[0.5], entry_weights: &[1.0], batch_size: 1, max_active: 1 };
        for (ft8, expected) in [(false, 126.0f32 / 127.0), (true, 31.0 / 127.0)] {
            let mut r = SfnnTrainStepRunner::new(&ctx, w, 1, 1).unwrap();
            let lr = SfnnLayerLrMultipliers { qat_ft: true, qat_ft_i8: ft8,
                qat_l1: true, qat_l2: true, qat_l3: true, ..Default::default() };
            r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx, RangerUpdateParams::default(),
                ScalarLossKind::BceWithLogits, 1.0, batch, true, false, lr).unwrap();
            for actual in r.forward_workspace.combined.download(&ctx).unwrap() {
                assert!((actual - expected).abs() < 1e-6, "ft8={ft8}: {actual} != {expected}");
            }
        }
        assert!(SfnnLayerLrMultipliers { qat_ft_i8: true, ..Default::default() }.validate().is_err());
    }
    #[test]
    #[ignore = "requires CUDA; compares FT8 i8 weights and i16 biases against scalar quantization"]
    fn ft8_qat_weight_range_differs_from_bias_range() {
        let ctx = Context::new(0).unwrap();
        let values = [-1000.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 1000.0];
        let input = F32Buffer::from_host(&ctx, &values).unwrap();
        for (lo, hi) in [(-128.0f32, 127.0f32), (-32768.0, 32767.0)] {
            let out = F32Buffer::new(&ctx, values.len()).unwrap();
            check(unsafe { bulletou_layer_qat(ctx.as_ptr(), input.as_ptr(), out.as_ptr(),
                127.0, lo, hi, 0, 0, 1, 1.0) }).unwrap();
            let actual = out.download(&ctx).unwrap();
            for (&x, &v) in values.iter().zip(&actual) {
                let expected = (f64::from(x) * 127.0).round().clamp(f64::from(lo), f64::from(hi)) as f32 / 127.0;
                assert!((v - expected).abs() < 1e-5, "x={x}, expected={expected}, actual={v}");
            }
        }
        let source = F32Buffer::from_host(&ctx, &[1.0, 0.5]).unwrap();
        let out = F32Buffer::new(&ctx, 2).unwrap();
        assert!(check(unsafe { bulletou_layer_qat(ctx.as_ptr(), source.as_ptr(), out.as_ptr(),
            127.0, -128.0, 127.0, 1, 1, 1, 1.0) }).is_err());
    }
    #[test]
    #[ignore = "requires CUDA; checks CYF factorizer boundaries and FT8 quantization"]
    fn cyf_ft8_factorizer_only_folds_piece_rows() {
        const BASE: usize = 291_321;
        const VR: usize = 1_629;
        let ctx = Context::new(0).unwrap();
        let mut weights = vec![0.0f32; BASE + VR];
        weights[0] = 0.25;
        weights[73_304] = 0.5;
        weights[73_305] = 0.75;
        weights[BASE - 1] = -0.5;
        weights[BASE] = 2.0;
        weights[BASE + 73_304 % VR] = -0.5;
        let input = F32Buffer::from_host(&ctx, &weights).unwrap();
        let out = F32Buffer::new(&ctx, weights.len()).unwrap();
        check(unsafe { bulletou_layer_qat(ctx.as_ptr(), input.as_ptr(), out.as_ptr(),
            127.0, -128.0, 127.0, BASE, VR, 1, 0.5) }).unwrap();
        let actual = out.download(&ctx).unwrap();
        for row in [0, 73_304, 73_305, BASE - 1] {
            let value = weights[row] + if row < 73_305 { 0.5 * weights[BASE + row % VR] } else { 0.0 };
            let expected = (f64::from(value) * 127.0).round().clamp(-128.0, 127.0) as f32 / 127.0;
            assert!((actual[row] - expected).abs() < 1e-6, "row={row}: {} != {expected}", actual[row]);
        }
        assert!(actual[BASE..].iter().all(|&v| v == 0.0));
    }

    #[test]
    #[ignore = "requires CUDA; checks FT8 QAT folding across all CYF input sizes"]
    fn cyf_variant_ft8_qat_fold_preserves_extra_rows() {
        const VR:usize=1629;
        let ctx=Context::new(0).unwrap();
        for base in [73_305usize,74_601,290_025,291_321] {
            let mut w=vec![0.0; base+VR]; w[0]=0.25; w[base]=0.5;
            if base>73_305 {w[73_305]=0.75;}
            let src=F32Buffer::from_host(&ctx,&w).unwrap(); let out=F32Buffer::new(&ctx,w.len()).unwrap();
            check(unsafe {bulletou_layer_qat(ctx.as_ptr(),src.as_ptr(),out.as_ptr(),127.0,-128.0,127.0,base,VR,1,0.5)}).unwrap();
            let actual=out.download(&ctx).unwrap();
            assert!((actual[0]-64.0/127.0).abs()<1e-6, "base={base}");
            if base>73_305 {assert!((actual[73_305]-95.0/127.0).abs()<1e-6,"base={base}");}
            assert!(actual[base..].iter().all(|&v|v==0.0));
        }
    }

    #[test]
    #[ignore = "requires CUDA and full CYF FT allocation; compares exact QAT with all_optim"]
    fn cyf_ft8_dense_qat_with_fp16_matches_integer_reference() {
        const BASE: usize = 291_321;
        const VR: usize = 1_629;
        const WIDTH: usize = 1024;
        const BATCH: usize = 1024;
        let ctx = Context::new(0).unwrap();
        let shape = SfnnForwardShape { input_size: BASE + VR, ft_size: WIDTH, l1_hidden: 15,
            l1_skip: true, l2_size: 64, num_stacks: 8, l1_group_count: 1, l1_common_size: 0,
            l1_shard_size: 0, factorizer_king_axis_dim: 0, factorizer_hand_axis_dim: 0,
            factorizer_progress_axis: false, factorizer_king_hand_pair: false,
            factorizer_king_progress_pair: false, factorizer_hand_progress_pair: false };
        let ft = vec![0.01; shape.input_size * WIDTH];
        let ft_bias = vec![0.1; WIDTH];
        let l1w = vec![0.02; 8 * 16 * WIDTH]; let l1b = vec![0.01; 8 * 16];
        let l2w = vec![0.02; 8 * 64 * 30]; let l2b = vec![0.01; 8 * 64];
        let l3w = vec![0.02; 8 * 64]; let l3b = vec![0.01; 8];
        let w = SfnnForwardHostWeights { shape, l0w: &ft, l0b: &ft_bias, l1w: &l1w, l1b: &l1b,
            l1fw: None, l1fb: None, l1axw: None, l1axb: None, l2w: &l2w, l2b: &l2b,
            l2fw: None, l2fb: None, l2axw: None, l2axb: None, l3w: &l3w, l3b: &l3b,
            l3fw: None, l3fb: None, l3axw: None, l3axb: None };
        let mut r = SfnnTrainStepRunner::new(&ctx, w, BATCH, 3).unwrap();
        drop(ft);
        let indices = [1, 73_305, 291_320].repeat(BATCH);
        let buckets = vec![0; BATCH]; let targets = vec![0.25; BATCH]; let entry_weights = vec![1.0; BATCH];
        let batch = SfnnTrainStepHostBatch { stm_indices: &indices, nstm_indices: &indices,
            buckets: &buckets, targets: &targets, entry_weights: &entry_weights, batch_size: BATCH, max_active: 3 };
        let lr = SfnnLayerLrMultipliers { qat_ft: true, qat_ft_i8: true, qat_ft_virtual_rows: VR,
            qat_l1: true, qat_l2: true, qat_l3: true, ..Default::default() };
        let mut reference = Vec::new();
        for half in [false, true] {
            ctx.set_sfnn_ft_fp16(half).unwrap(); ctx.set_sfnn_ft_fp16_grad(half).unwrap();
            ctx.set_sfnn_ft_fp16_act(half).unwrap();
            r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx, RangerUpdateParams::default(),
                ScalarLossKind::BceWithLogits, 1.0, batch, true, false, lr).unwrap();
            let actual = r.forward_workspace.combined.download(&ctx).unwrap();
            assert!(actual.iter().all(|v| (*v - 2.0 / 127.0).abs() < 1e-7), "unexpected FT QAT output: {}", actual[0]);
            if half { assert_eq!(actual, reference); } else { reference = actual; }
        }
    }

    #[test]
    #[ignore = "requires CUDA and EK-only FT allocation; compares exact QAT with all_optim"]
    fn cyf_ek_ft8_dense_qat_with_fp16_matches_integer_reference() {
        const BASE: usize = 74_601;
        const VR: usize = 1_629;
        const WIDTH: usize = 1024;
        const BATCH: usize = 1024;
        let ctx = Context::new(0).unwrap();
        let shape = SfnnForwardShape { input_size: BASE + VR, ft_size: WIDTH, l1_hidden: 15,
            l1_skip: true, l2_size: 64, num_stacks: 8, l1_group_count: 1, l1_common_size: 0,
            l1_shard_size: 0, factorizer_king_axis_dim: 0, factorizer_hand_axis_dim: 0,
            factorizer_progress_axis: false, factorizer_king_hand_pair: false,
            factorizer_king_progress_pair: false, factorizer_hand_progress_pair: false };
        let ft = vec![0.01; shape.input_size * WIDTH];
        let ft_bias = vec![0.1; WIDTH];
        let l1w = vec![0.02; 8 * 16 * WIDTH]; let l1b = vec![0.01; 8 * 16];
        let l2w = vec![0.02; 8 * 64 * 30]; let l2b = vec![0.01; 8 * 64];
        let l3w = vec![0.02; 8 * 64]; let l3b = vec![0.01; 8];
        let w = SfnnForwardHostWeights { shape, l0w: &ft, l0b: &ft_bias, l1w: &l1w, l1b: &l1b,
            l1fw: None, l1fb: None, l1axw: None, l1axb: None, l2w: &l2w, l2b: &l2b,
            l2fw: None, l2fb: None, l2axw: None, l2axb: None, l3w: &l3w, l3b: &l3b,
            l3fw: None, l3fb: None, l3axw: None, l3axb: None };
        let mut r = SfnnTrainStepRunner::new(&ctx, w, BATCH, 3).unwrap();
        drop(ft);
        let indices = [1, 73_305, 74_600].repeat(BATCH);
        let buckets = vec![0; BATCH]; let targets = vec![0.25; BATCH]; let entry_weights = vec![1.0; BATCH];
        let batch = SfnnTrainStepHostBatch { stm_indices: &indices, nstm_indices: &indices,
            buckets: &buckets, targets: &targets, entry_weights: &entry_weights, batch_size: BATCH, max_active: 3 };
        let lr = SfnnLayerLrMultipliers { qat_ft: true, qat_ft_i8: true, qat_ft_virtual_rows: VR,
            qat_l1: true, qat_l2: true, qat_l3: true, ..Default::default() };
        let mut reference = Vec::new();
        for half in [false, true] {
            ctx.set_sfnn_ft_fp16(half).unwrap(); ctx.set_sfnn_ft_fp16_grad(half).unwrap();
            ctx.set_sfnn_ft_fp16_act(half).unwrap();
            r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx, RangerUpdateParams::default(),
                ScalarLossKind::BceWithLogits, 1.0, batch, true, false, lr).unwrap();
            let actual = r.forward_workspace.combined.download(&ctx).unwrap();
            assert!(actual.iter().all(|v| (*v - 2.0 / 127.0).abs() < 1e-7), "unexpected FT QAT output: {}", actual[0]);
            if half { assert_eq!(actual, reference); } else { reference = actual; }
        }
    }

    #[test]
    #[ignore = "requires CUDA; exact integer FT must be used by dense QAT"]
    fn dense_qat_ft_forward_uses_integer_pair_product() {
        let ctx=Context::new(0).unwrap();
        let shape=crate::tests::tiny_sfnn_shape();
        let mut w=crate::tests::tiny_sfnn_weights(shape);
        let zeros=vec![0.0;w.l0w.len()]; let bias=vec![64.0/127.0;shape.ft_size];
        w.l0w=&zeros; w.l0b=&bias; w.l2fw=None;w.l2fb=None;w.l3fw=None;w.l3fb=None;
        let mut r=SfnnTrainStepRunner::new(&ctx,w,1,1).unwrap();
        let lr=SfnnLayerLrMultipliers {qat_ft:true,qat_l1:true,qat_l2:true,qat_l3:true,..Default::default()};
        let batch=SfnnTrainStepHostBatch {stm_indices:&[0],nstm_indices:&[0],buckets:&[0],
            targets:&[0.5],entry_weights:&[1.0],batch_size:1,max_active:1};
        r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx,RangerUpdateParams::default(),
            ScalarLossKind::BceWithLogits,1.0,batch,true,false,lr).unwrap();
        let got=r.forward_workspace.combined.download(&ctx).unwrap();
        assert!(got.iter().all(|v|(*v-32.0/127.0).abs()<1e-7),"dense QAT FT: {got:?}");
    }

    #[test]
    #[ignore = "requires CUDA; FT integer wrap must also determine backward activations"]
    fn dense_qat_ft_backward_uses_wrapped_integer_activation() {
        let ctx=Context::new(0).unwrap();
        let shape=crate::tests::tiny_sfnn_shape();
        let mut w=crate::tests::tiny_sfnn_weights(shape);
        let mut ft=vec![0.0;w.l0w.len()];
        ft[0]=32767.0/127.0;
        let bias=vec![65.0/127.0;shape.ft_size];
        w.l0w=&ft; w.l0b=&bias; w.l2fw=None; w.l2fb=None; w.l3fw=None; w.l3fb=None;
        let mut r=SfnnTrainStepRunner::new(&ctx,w,1,1).unwrap();
        let lr=SfnnLayerLrMultipliers {qat_ft:true,qat_l1:true,qat_l2:true,qat_l3:true,..Default::default()};
        let batch=SfnnTrainStepHostBatch {stm_indices:&[0],nstm_indices:&[1],buckets:&[0],
            targets:&[0.5],entry_weights:&[1.0],batch_size:1,max_active:1};
        r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx,RangerUpdateParams::default(),
            ScalarLossKind::BceWithLogits,1.0,batch,true,false,lr).unwrap();
        let stm=r.forward_workspace.stm_l0.download(&ctx).unwrap();
        let nstm=r.forward_workspace.nstm_l0.download(&ctx).unwrap();
        assert!((stm[0]-64.0/127.0).abs()<1e-6,"wrapped stm={}",stm[0]);
        assert!((nstm[0]-65.0/127.0).abs()<1e-6,"nstm={}",nstm[0]);
    }

    #[test]
    #[ignore = "requires CUDA; compares 3528-bucket pair QAT gradients with scalar STE"]
    fn sgd_dense_qat_3528_bucket_gradients_match_scalar_ste() {
        let ctx=Context::new(0).unwrap();
        for (batch_size,l1_hidden,l2_size) in [(8usize,2usize,2usize),(1024,15,64)] {
        for qat_ft in [false,true] {
        let mut w=crate::tests::tiny_sfnn_weights(crate::tests::tiny_sfnn_shape());
        // HalfKA_hm2 base + FT factorizer rows, with the production bucket layout.
        w.shape.input_size=73305+1629;w.shape.num_stacks=3528;w.shape.factorizer_king_axis_dim=21;
        w.shape.factorizer_progress_axis=true;w.shape.factorizer_king_progress_pair=true;
        w.shape.l1_hidden=l1_hidden;w.shape.l2_size=l2_size;
        let s=w.shape;let n=s.l1_out();let d=s.ft_size;let m=s.l2_size;let h=s.l1_hidden;
        let mut l0w=vec![0.0;s.input_size*d];l0w[..w.l0w.len()].copy_from_slice(w.l0w);
        for f in 0..4 {for j in 0..d {l0w[(73305+f)*d+j]=0.02;}}
        let l1w=vec![0.125;s.num_stacks*n*d];let l1b=vec![0.25;s.num_stacks*n];
        let l1fw=vec![0.03125;d*n];let l1fb=vec![0.0;n];
        let l1axw=vec![0.015625;s.factorizer_axis_count()*d*n];
        let l1axb=vec![0.0;s.factorizer_axis_count()*n];
        let l2_weight=0.015625f32;
        let l2w=vec![l2_weight;s.num_stacks*m*2*h];let mut l2b=vec![0.25;s.num_stacks*m];
        for b in 0..s.num_stacks {for u in 0..m {
            l2b[b*m+u]=match u%3 {0=>0.25,1=>-0.25,_=>1.25};
        }}
        let mut l3w=vec![0.0;s.num_stacks*m];
        for b in 0..s.num_stacks {for u in 0..m {l3w[b*m+u]=if u%2==0 {0.5}else{-0.25};}}
        let l3b=vec![0.03125;s.num_stacks];
        w.l0w=&l0w;w.l1w=&l1w;w.l1b=&l1b;w.l1fw=Some(&l1fw);w.l1fb=Some(&l1fb);
        w.l1axw=Some(&l1axw);w.l1axb=Some(&l1axb);
        w.l2w=&l2w;w.l2b=&l2b;w.l2fw=None;w.l2fb=None;
        w.l3w=&l3w;w.l3b=&l3b;w.l3fw=None;w.l3fb=None;
        let bucket_pattern=[0,1,7,8,120,120,3527,3527];
        let stm_pattern=[0,1,2,3,1,2,0,3];let nstm_pattern=[2,0,1,0,3,1,2,1];
        let target_pattern=[0.1,0.2,0.3,0.4,0.6,0.7,0.8,0.9];
        let buckets:Vec<i32>=(0..batch_size).map(|i|bucket_pattern[i%8]).collect();
        let stm:Vec<i32>=(0..batch_size).map(|i|stm_pattern[i%8]).collect();
        let nstm:Vec<i32>=(0..batch_size).map(|i|nstm_pattern[i%8]).collect();
        let targets:Vec<f32>=(0..batch_size).map(|i|target_pattern[i%8]).collect();
        let entry_weights=vec![1.0;batch_size];
        let batch=SfnnTrainStepHostBatch {stm_indices:&stm,nstm_indices:&nstm,buckets:&buckets,
            targets:&targets,entry_weights:&entry_weights,batch_size,max_active:1};
        let mut r=SfnnTrainStepRunner::new(&ctx,w,batch_size,1).unwrap();
        let lr=SfnnLayerLrMultipliers {qat_ft,qat_ft_virtual_rows:1629,qat_l1:true,qat_l2:true,qat_l3:true,..Default::default()};
        r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx,RangerUpdateParams::default(),
            ScalarLossKind::BceWithLogits,1.0,batch,true,false,lr).unwrap();
        let x=r.forward_workspace.combined.download(&ctx).unwrap();
        let l1=r.forward_workspace.l1.download(&ctx).unwrap();
        let x2=r.forward_workspace.l2_input.download(&ctx).unwrap();
        let x3=r.forward_workspace.l2.download(&ctx).unwrap();
        let out=r.forward_workspace.download_output(&ctx).unwrap();
        let stm_ft=r.forward_workspace.stm_l0.download(&ctx).unwrap();
        let nstm_ft=r.forward_workspace.nstm_l0.download(&ctx).unwrap();
        let mut e0w=vec![0.0f64;w.l0w.len()];let mut e0b=vec![0.0f64;w.l0b.len()];
        let mut e1w=vec![0.0f64;l1w.len()];let mut e1b=vec![0.0f64;l1b.len()];
        let mut efw=vec![0.0f64;l1fw.len()];let mut efb=vec![0.0f64;l1fb.len()];
        let mut eaw=vec![0.0f64;l1axw.len()];let mut eab=vec![0.0f64;l1axb.len()];
        let mut e2w=vec![0.0f64;l2w.len()];let mut e2b=vec![0.0f64;l2b.len()];
        let mut e3w=vec![0.0f64;l3w.len()];let mut e3b=vec![0.0f64;l3b.len()];
        for i in 0..batch_size {
            let b=buckets[i] as usize;let k=b/8;let p=b%8;
            let axes=[k/21,21+k%21,42+p*441+k,3570+p];
            let delta=(1.0/(1.0+(-f64::from(out[i])).exp())-f64::from(targets[i]))/batch_size as f64;
            e3b[b]+=delta;let mut dx2=vec![0.0f64;2*h];
            for u in 0..m {
                e3w[b*m+u]+=delta*f64::from(x3[i*m+u]);
                let pre=f64::from(l2b[b*m+u])+(0..2*h).map(|j|f64::from(x2[i*2*h+j])*f64::from(l2_weight)).sum::<f64>();
                let g=if pre>0.0 && pre<1.0 {delta*f64::from(l3w[b*m+u])}else{0.0};
                e2b[b*m+u]+=g;
                for j in 0..2*h {e2w[(b*m+u)*2*h+j]+=g*f64::from(x2[i*2*h+j]);dx2[j]+=g*f64::from(l2_weight);}
            }
            let mut sum_l1_gradient=0.0;
            for u in 0..n {
                let v=f64::from(l1[i*n+u]);
                let g=if u==h {delta}else{let sq=v*v*127.0/128.0;
                    (if sq>0.0 && sq<1.0 {dx2[u]*2.0*v*127.0/128.0}else{0.0})+
                    (if v>0.0 && v<1.0 {dx2[h+u]}else{0.0})};
                sum_l1_gradient+=g;
                e1b[b*n+u]+=g;efb[u]+=g;for &a in &axes {eab[a*n+u]+=g;}
                for j in 0..d {let dw=g*f64::from(x[i*d+j]);
                    e1w[(b*n+u)*d+j]+=dw;efw[j*n+u]+=dw;for &a in &axes {eaw[a*d*n+j*n+u]+=dw;}}
            }
            // Every folded L1 weight equals 0.125 + 0.03125 + 4*0.015625.
            for (features,acts) in [(&stm,&stm_ft),(&nstm,&nstm_ft)] {
                for j in 0..d/2 {
                    let a=f64::from(acts[i*d+j]);let bval=f64::from(acts[i*d+d/2+j]);
                    let g=sum_l1_gradient*0.21875*127.0/128.0;
                    let ga=if a>0.0 && a<1.0 {g*bval}else{0.0};
                    let gb=if bval>0.0 && bval<1.0 {g*a}else{0.0};
                    let feature=features[i] as usize;
                    e0w[feature*d+j]+=ga;e0w[feature*d+d/2+j]+=gb;
                    let virtual_feature=73305+feature%1629;
                    e0w[virtual_feature*d+j]+=ga;e0w[virtual_feature*d+d/2+j]+=gb;
                    e0b[j]+=ga;e0b[d/2+j]+=gb;
                }
            }
        }
        let compare=|name:&str,buffer:&F32Buffer,expected:&[f64]| {
            let got=buffer.download(&ctx).unwrap();
            for (i,(&a,&b)) in got.iter().zip(expected).enumerate() {
                assert!((f64::from(a)-b).abs()<2e-7+1e-5*b.abs(),"{name}[{i}] got={a} expected={b}");
            }
            assert!(expected.iter().any(|v|v.abs()>1e-6),"{name} did not exercise gradients");
        };
        compare("l0w",&r.backward_workspace.l0w_gradients,&e0w);compare("l0b",&r.backward_workspace.l0b_gradients,&e0b);
        compare("l1w",&r.backward_workspace.l1w_gradients,&e1w);compare("l1b",&r.backward_workspace.l1b_gradients,&e1b);
        compare("l1fw",&r.backward_workspace.l1fw_gradients,&efw);compare("l1fb",&r.backward_workspace.l1fb_gradients,&efb);
        compare("l1axw",&r.backward_workspace.l1axw_gradients,&eaw);compare("l1axb",&r.backward_workspace.l1axb_gradients,&eab);
        compare("l2w",&r.backward_workspace.l2w_gradients,&e2w);compare("l2b",&r.backward_workspace.l2b_gradients,&e2b);
        compare("l3w",&r.backward_workspace.l3w_gradients,&e3w);compare("l3b",&r.backward_workspace.l3b_gradients,&e3b);
        }
        }
    }
    #[test]
    #[ignore = "requires CUDA; checks the integer-QAT loss direction"]
    fn sgd_dense_qat_output_bias_gradient_matches_lattice_loss_difference() {
        let ctx = Context::new(0).unwrap();
        let mut w = crate::tests::tiny_sfnn_weights(crate::tests::tiny_sfnn_shape());
        w.l2fw = None; w.l2fb = None; w.l3fw = None; w.l3fb = None;
        w.l3b = &[0.0, 0.0];
        let mut r = SfnnTrainStepRunner::new(&ctx, w, 1, 1).unwrap();
        let lr = SfnnLayerLrMultipliers { qat_l1: true, qat_l2: true, qat_l3: true, ..Default::default() };
        let batch = || SfnnTrainStepHostBatch { stm_indices: &[0], nstm_indices: &[2], buckets: &[0],
            targets: &[1.0], entry_weights: &[1.0], batch_size: 1, max_active: 1 };
        let params = RangerUpdateParams { sgd_momentum: Some(0.0), ..Default::default() };
        let eval = |r: &mut SfnnTrainStepRunner| {
            r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx, params,
                ScalarLossKind::BceWithLogits, 1.0, batch(), true, false, lr).unwrap();
            let z = r.forward_workspace.download_output(&ctx).unwrap()[0] as f64;
            (1.0 + (-z).exp()).ln()
        };
        let base = eval(&mut r);
        let grad = r.backward_workspace.l3b_gradients.download(&ctx).unwrap()[0] as f64;
        let h = 1.0f32 / 8128.0;
        r.weights.l3b.upload(&ctx, &[h, 0.0]).unwrap();
        let plus = eval(&mut r);
        r.weights.l3b.upload(&ctx, &[-h, 0.0]).unwrap();
        let minus = eval(&mut r);
        let finite = (plus - minus) / (2.0 * h as f64);
        assert!((finite - grad).abs() < 0.001, "base={base} grad={grad} finite={finite}");
    }
    #[test]
    #[ignore = "requires CUDA; checks SGD through QAT forward and backward"]
    fn sgd_dense_qat_decreases_fixed_batch_bce() {
        let ctx = Context::new(0).unwrap();
        let mut w = crate::tests::tiny_sfnn_weights(crate::tests::tiny_sfnn_shape());
        w.l2fw = None; w.l2fb = None; w.l3fw = None; w.l3fb = None;
        let mut r = SfnnTrainStepRunner::new(&ctx, w, 4, 1).unwrap();
        let lr = SfnnLayerLrMultipliers { qat_l1: true, qat_l2: true, qat_l3: true, ..Default::default() };
        let batch = || SfnnTrainStepHostBatch { stm_indices: &[0, 1, 2, 3], nstm_indices: &[2, 0, 1, 0],
            buckets: &[0, 1, 0, 1], targets: &[1.0, 0.0, 1.0, 0.0], entry_weights: &[1.0; 4],
            batch_size: 4, max_active: 1 };
        let mut initial = 0.0;
        let mut last = 0.0;
        for step in 1..=200 {
            let params = RangerUpdateParams { sgd_momentum: Some(0.9),
                radam: RAdamUpdateParams { step, learning_rate: 0.02, ..Default::default() }, ..Default::default() };
            r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx, params,
                ScalarLossKind::BceWithLogits, 1.0, batch(), true, true, lr).unwrap();
            let z = r.forward_workspace.download_output(&ctx).unwrap();
            let targets = [1.0f64, 0.0, 1.0, 0.0];
            last = z.iter().zip(targets).map(|(&z, t)| {
                let z = z as f64; (z.max(0.0) - z * t) + (-z.abs()).exp().ln_1p()
            }).sum::<f64>() / 4.0;
            if step == 1 { initial = last; }
        }
        assert!(last < initial - 0.05, "initial={initial}, final={last}");
    }
    #[test]
    #[ignore = "requires CUDA; checks the shared skip path against integer-QAT loss"]
    fn sgd_dense_qat_shared_skip_bias_matches_lattice_loss_difference() {
        let ctx = Context::new(0).unwrap();
        let mut w = crate::tests::tiny_sfnn_weights(crate::tests::tiny_sfnn_shape());
        w.l2fw = None; w.l2fb = None; w.l3fw = None; w.l3fb = None;
        w.l1fb = Some(&[0.0, 0.0, 0.0]);
        let mut r = SfnnTrainStepRunner::new(&ctx, w, 1, 1).unwrap();
        let lr = SfnnLayerLrMultipliers { qat_l1: true, qat_l2: true, qat_l3: true, ..Default::default() };
        let batch = || SfnnTrainStepHostBatch { stm_indices: &[0], nstm_indices: &[2], buckets: &[0],
            targets: &[1.0], entry_weights: &[1.0], batch_size: 1, max_active: 1 };
        let params = RangerUpdateParams { sgd_momentum: Some(0.0), ..Default::default() };
        let eval = |r: &mut SfnnTrainStepRunner| {
            r.forward_workspace.invalidate_l1_qat();
            r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx, params,
                ScalarLossKind::BceWithLogits, 1.0, batch(), true, false, lr).unwrap();
            let z = r.forward_workspace.download_output(&ctx).unwrap()[0] as f64;
            (1.0 + (-z).exp()).ln()
        };
        let base = eval(&mut r);
        let grad = r.backward_workspace.l1fb_gradients.download(&ctx).unwrap()[2] as f64;
        let h = 1.0f32 / 8128.0;
        r.weights.l1fb.as_ref().unwrap().upload(&ctx, &[0.0, 0.0, h]).unwrap();
        let plus = eval(&mut r);
        r.weights.l1fb.as_ref().unwrap().upload(&ctx, &[0.0, 0.0, -h]).unwrap();
        let minus = eval(&mut r);
        let finite = (plus - minus) / (2.0 * h as f64);
        assert!((finite - grad).abs() < 0.001, "base={base} grad={grad} finite={finite}");
    }
    pub(crate) fn integer_dense_expected(ctx:&Context, fw:&SfnnForwardWorkspace, proxy:&SfnnForwardDeviceWeights,
        shape:SfnnForwardShape, buckets:&[i32]) -> Vec<f32> {
        integer_dense_expected_with_lattice_input(ctx, fw, proxy, shape, buckets, false)
    }
    pub(crate) fn integer_dense_expected_with_lattice_input(ctx:&Context, fw:&SfnnForwardWorkspace,
        proxy:&SfnnForwardDeviceWeights, shape:SfnnForwardShape, buckets:&[i32], lattice:bool) -> Vec<f32> {
        let combined=fw.combined.download(ctx).unwrap();
        let l1w=proxy.l1w.download(ctx).unwrap(); let l1b=proxy.l1b.download(ctx).unwrap();
        let l2w=proxy.l2w.download(ctx).unwrap(); let l2b=proxy.l2b.download(ctx).unwrap();
        let l3w=proxy.l3w.download(ctx).unwrap(); let l3b=proxy.l3b.download(ctx).unwrap();
        let l1out=shape.l1_out(); let l2in=shape.l2_in();
        let qbias=|v:f32| (f64::from(v)*8128.0).round() as i32;
        let qweight=|v:f32| (v*64.0).round() as i32;
        let mut out=Vec::new();
        for (sample,&bucket) in buckets.iter().enumerate() {
            let stack=bucket as usize;
            let x:Vec<i32>=combined[sample*shape.ft_size..(sample+1)*shape.ft_size].iter()
                .map(|&v| { let x=(f64::from(v)*127.0).clamp(0.0,127.0); if lattice { x.round() as i32 } else { x.floor() as i32 } }).collect();
            let mut r1=vec![0i32;l1out];
            for u in 0..l1out {
                let row=stack*l1out+u;
                let sum=x.iter().enumerate().fold(i64::from(qbias(l1b[row])),|s,(j,&v)|
                    s+i64::from(v)*i64::from(qweight(l1w[row*shape.ft_size+j])));
                r1[u]=sum as i32;
            }
            let mut x2=vec![0i32;l2in];
            for u in 0..shape.l1_hidden {
                x2[u]=((i64::from(r1[u]).pow(2)>>19).min(127)) as i32;
                x2[shape.l1_hidden+u]=(r1[u]>>6).clamp(0,127);
            }
            let mut x3=vec![0i32;shape.l2_size];
            for u in 0..shape.l2_size {
                let row=stack*shape.l2_size+u;
                let sum=x2.iter().enumerate().fold(i64::from(qbias(l2b[row])),|s,(j,&v)|
                    s+i64::from(v)*i64::from(qweight(l2w[row*l2in+j])));
                x3[u]=((sum as i32)>>6).clamp(0,127);
            }
            let sum=x3.iter().enumerate().fold(i64::from(qbias(l3b[stack])),|s,(j,&v)|
                s+i64::from(v)*i64::from(qweight(l3w[stack*shape.l2_size+j])));
            let raw=(sum+if shape.l1_skip {i64::from(r1[shape.l1_hidden])} else {0}) as i32;
            out.push((f64::from(raw)/8128.0) as f32);
        }
        out
    }
    #[test]
    #[ignore = "requires CUDA; integer dense QAT with pair and compact L1"]
    fn dense_qat_pair_and_compact_match_integer_reference() {
        let ctx=Context::new(0).unwrap();
        for compact in [false,true] {
            let shape=SfnnForwardShape { input_size:4,ft_size:if compact {192}else{8},l1_hidden:3,l1_skip:true,
                l2_size:4,num_stacks:648,l1_group_count:if compact {2}else{1},
                l1_common_size:if compact {64}else{0},l1_shard_size:if compact {64}else{0},
                factorizer_king_axis_dim:9,factorizer_hand_axis_dim:0,factorizer_progress_axis:true,
                factorizer_king_hand_pair:false,factorizer_king_progress_pair:true,factorizer_hand_progress_pair:false };
            let n=shape.l1_out(); let ax=shape.factorizer_axis_count();
            let ftw=vec![0.03125;shape.input_size*shape.ft_size]; let ftb=vec![0.25;shape.ft_size];
            let l1w=vec![0.021;shape.l1w_len().unwrap()]; let l1b=vec![0.031;shape.num_stacks*n];
            let l1fw=vec![0.003;shape.ft_size*n]; let l1fb=vec![0.002;n];
            let l1aw=vec![0.001;ax*shape.ft_size*n]; let l1ab=vec![0.001;ax*n];
            let l2w=vec![0.13;shape.num_stacks*shape.l2_size*shape.l2_in()]; let l2b=vec![0.04;shape.num_stacks*shape.l2_size];
            let l3w=vec![0.12;shape.num_stacks*shape.l2_size]; let l3b=vec![0.03;shape.num_stacks];
            let host=SfnnForwardHostWeights {shape,l0w:&ftw,l0b:&ftb,l1w:&l1w,l1b:&l1b,
                l1fw:Some(&l1fw),l1fb:Some(&l1fb),l1axw:Some(&l1aw),l1axb:Some(&l1ab),
                l2w:&l2w,l2b:&l2b,l2fw:None,l2fb:None,l2axw:None,l2axb:None,
                l3w:&l3w,l3b:&l3b,l3fw:None,l3fb:None,l3axw:None,l3axb:None};
            let mut r=SfnnTrainStepRunner::new(&ctx,host,4,1).unwrap();
            r.set_factorizer_axis_confidences(&ctx,Some(&vec![0.75;ax])).unwrap();
            let ps=SfnnForwardShape {l1_group_count:1,l1_common_size:0,l1_shard_size:0,
                factorizer_king_axis_dim:0,factorizer_hand_axis_dim:0,factorizer_progress_axis:false,
                factorizer_king_hand_pair:false,factorizer_king_progress_pair:false,factorizer_hand_progress_pair:false,..shape};
            let proxy=SfnnForwardDeviceWeights::new_dense(&ctx,ps).unwrap();
            r.build_quantized_proxy(&ctx,shape.input_size,0,&proxy).unwrap();
            let hb=SfnnForwardHostBatch {stm_indices:&[0,1,2,3],nstm_indices:&[3,2,1,0],
                buckets:&[0,1,646,647],batch_size:4,max_active:1};
            let db=SfnnForwardDeviceBatch::from_host(&ctx,hb).unwrap();
            let fw=SfnnForwardWorkspace::new(&ctx,SfnnForwardWorkspaceLayout::new(ps,4)).unwrap();
            sfnn_forward_device(&ctx,&db,&proxy,&fw).unwrap();
            let expected=integer_dense_expected(&ctx,&fw,&proxy,ps,hb.buckets);
            let batch=SfnnTrainStepHostBatch {stm_indices:hb.stm_indices,nstm_indices:hb.nstm_indices,buckets:hb.buckets,
                targets:&[0.1,0.3,0.7,0.9],entry_weights:&[1.0;4],batch_size:4,max_active:1};
            let lr=SfnnLayerLrMultipliers {qat_ft:true,qat_l1:true,qat_l2:true,qat_l3:true,..Default::default()};
            r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx,RangerUpdateParams::default(),
                ScalarLossKind::BceWithLogits,1.0,batch,true,false,lr).unwrap();
            let actual=r.forward_workspace.download_output(&ctx).unwrap();
            for (a,e) in actual.iter().zip(expected){assert!((a-e).abs()<1e-6,"compact={compact}: {a} vs {e}");}
            assert_eq!(r.weights.l1w.download(&ctx).unwrap(),l1w);
            let first=r.backward_workspace.l1w_gradients.download(&ctx).unwrap();
            assert!(first.iter().all(|v|v.is_finite()));
            assert!(first.iter().any(|v|v.abs()>1e-8));
            r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx,RangerUpdateParams::default(),
                ScalarLossKind::BceWithLogits,1.0,batch,true,false,lr).unwrap();
            let second=r.backward_workspace.l1w_gradients.download(&ctx).unwrap();
            for (a,b) in first.iter().zip(second) {
                assert!((2.0*a-b).abs()<1e-6+1e-4*a.abs(),"compact={compact}: {a} vs {b}");
            }
        }
    }
    #[test]
    #[ignore = "requires CUDA; verifies both STEs when integer activations round to zero"]
    fn dense_qat_zero_lattice_values_keep_positive_ste_gradients() {
        let ctx=Context::new(0).unwrap();
        let mut w=crate::tests::tiny_sfnn_weights(crate::tests::tiny_sfnn_shape());
        let shape=w.shape; let n=shape.l1_out(); let l2in=shape.l2_in();
        let l1w=vec![0.0;shape.num_stacks*n*shape.ft_size];
        let mut l1b=vec![0.0;shape.num_stacks*n]; l1b[0]=1.0/8128.0;
        let mut l2w=vec![0.0;shape.num_stacks*shape.l2_size*l2in]; l2w[shape.l1_hidden]=1.0;
        let mut l2b=vec![0.0;shape.num_stacks*shape.l2_size]; l2b[0]=1.0/8128.0;
        let mut l3w=vec![0.0;shape.num_stacks*shape.l2_size]; l3w[0]=1.0;
        let l3b=vec![0.0;shape.num_stacks];
        w.l1w=&l1w; w.l1b=&l1b; w.l1fw=None; w.l1fb=None;
        w.l2w=&l2w; w.l2b=&l2b; w.l2fw=None; w.l2fb=None;
        w.l3w=&l3w; w.l3b=&l3b; w.l3fw=None; w.l3fb=None;
        let mut r=SfnnTrainStepRunner::new(&ctx,w,1,1).unwrap();
        let batch=SfnnTrainStepHostBatch {stm_indices:&[0],nstm_indices:&[1],buckets:&[0],
            targets:&[1.0],entry_weights:&[1.0],batch_size:1,max_active:1};
        let lr=SfnnLayerLrMultipliers {qat_l1:true,qat_l2:true,qat_l3:true,..Default::default()};
        r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx,RangerUpdateParams::default(),
            ScalarLossKind::BceWithLogits,1.0,batch,true,false,lr).unwrap();
        assert_eq!(r.forward_workspace.l2.download(&ctx).unwrap()[0],0.0);
        assert!(r.backward_workspace.l2b_gradients.download(&ctx).unwrap()[0].abs()>0.1);
        assert!(r.backward_workspace.l1b_gradients.download(&ctx).unwrap()[0].abs()>0.1);
    }
    #[test]
    #[ignore = "requires CUDA; checks the STE near both quantized L2 clamp boundaries"]
    fn dense_qat_sub_lattice_l2_bias_passes_gradient() {
        let ctx=Context::new(0).unwrap();
        for (bias, expected_output, passes) in [(-0.25/8128.0,0.0,false),(0.25/8128.0,0.0,true),
            (1.0-0.25/8128.0,1.0,true),(1.0+0.25/8128.0,1.0,false)] {
        let mut w=crate::tests::tiny_sfnn_weights(crate::tests::tiny_sfnn_shape());
        let shape=w.shape; let n=shape.l1_out(); let l2in=shape.l2_in();
        let l1w=vec![0.0;shape.num_stacks*n*shape.ft_size];
        let l1b=vec![0.0;shape.num_stacks*n];
        let l2w=vec![0.0;shape.num_stacks*shape.l2_size*l2in];
        let mut l2b=vec![0.0;shape.num_stacks*shape.l2_size]; l2b[0]=bias;
        let mut l3w=vec![0.0;shape.num_stacks*shape.l2_size]; l3w[0]=1.0;
        let l3b=vec![0.0;shape.num_stacks];
        w.l1w=&l1w;w.l1b=&l1b;w.l1fw=None;w.l1fb=None;
        w.l2w=&l2w;w.l2b=&l2b;w.l2fw=None;w.l2fb=None;
        w.l3w=&l3w;w.l3b=&l3b;w.l3fw=None;w.l3fb=None;
        let mut r=SfnnTrainStepRunner::new(&ctx,w,1,1).unwrap();
        let batch=SfnnTrainStepHostBatch {stm_indices:&[0],nstm_indices:&[1],buckets:&[0],
            targets:&[1.0],entry_weights:&[1.0],batch_size:1,max_active:1};
        let lr=SfnnLayerLrMultipliers {qat_l1:true,qat_l2:true,qat_l3:true,..Default::default()};
        r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx,RangerUpdateParams::default(),
            ScalarLossKind::BceWithLogits,1.0,batch,true,false,lr).unwrap();
        assert_eq!(r.forward_workspace.l2.download(&ctx).unwrap()[0],expected_output);
        let grad=r.backward_workspace.l2b_gradients.download(&ctx).unwrap()[0];
        if passes { assert!(grad.abs()>0.1,"bias={bias} grad={grad}"); }
        else { assert_eq!(grad,0.0,"bias={bias}"); }
        }
    }
    #[test]
    #[ignore = "requires CUDA; checks the STE near both quantized L1 clamp boundaries"]
    fn dense_qat_sub_lattice_l1_bias_passes_gradient() {
        let ctx = Context::new(0).unwrap();
        for (bias, passes) in [(-0.25/8128.0,false),(0.25/8128.0,true),
            (1.0-0.25/8128.0,true),(1.0+0.25/8128.0,false)] {
            let mut w=crate::tests::tiny_sfnn_weights(crate::tests::tiny_sfnn_shape());
            let shape=w.shape; let n=shape.l1_out(); let l2in=shape.l2_in();
            let l1w=vec![0.0;shape.num_stacks*n*shape.ft_size];
            let mut l1b=vec![0.0;shape.num_stacks*n]; l1b[0]=bias;
            let mut l2w=vec![0.0;shape.num_stacks*shape.l2_size*l2in];
            l2w[shape.l1_hidden]=0.5;
            let mut l2b=vec![0.0;shape.num_stacks*shape.l2_size]; l2b[0]=0.25;
            let mut l3w=vec![0.0;shape.num_stacks*shape.l2_size]; l3w[0]=1.0;
            let l3b=vec![0.0;shape.num_stacks];
            w.l1w=&l1w; w.l1b=&l1b; w.l1fw=None; w.l1fb=None;
            w.l2w=&l2w; w.l2b=&l2b; w.l2fw=None; w.l2fb=None;
            w.l3w=&l3w; w.l3b=&l3b; w.l3fw=None; w.l3fb=None;
            let mut r=SfnnTrainStepRunner::new(&ctx,w,1,1).unwrap();
            let batch=SfnnTrainStepHostBatch {stm_indices:&[0],nstm_indices:&[1],buckets:&[0],
                targets:&[1.0],entry_weights:&[1.0],batch_size:1,max_active:1};
            let lr=SfnnLayerLrMultipliers {qat_l1:true,qat_l2:true,qat_l3:true,..Default::default()};
            r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx,RangerUpdateParams::default(),
                ScalarLossKind::BceWithLogits,1.0,batch,true,false,lr).unwrap();
            let grad=r.backward_workspace.l1b_gradients.download(&ctx).unwrap()[0];
            if passes { assert!(grad.abs()>0.1,"bias={bias} grad={grad}"); }
            else { assert_eq!(grad,0.0,"bias={bias}"); }
        }
    }
    #[test]
    #[ignore = "requires CUDA; verifies the L1 STE uses the fully folded pair bias"]
    fn dense_qat_sub_lattice_pair_bias_passes_gradient() {
        let ctx=Context::new(0).unwrap();
        for (offset,passes) in [(0.25/8128.0,true),(-0.25/8128.0,false)] {
            let mut w=crate::tests::tiny_sfnn_weights(crate::tests::tiny_sfnn_shape());
            w.shape.num_stacks=72;
            w.shape.factorizer_king_axis_dim=3;
            w.shape.factorizer_progress_axis=true;
            w.shape.factorizer_king_progress_pair=true;
            let shape=w.shape; let n=shape.l1_out(); let l2in=shape.l2_in();
            let l1w=vec![0.0;shape.num_stacks*n*shape.ft_size];
            let mut l1b=vec![0.0;shape.num_stacks*n]; l1b[0]=0.125;
            let l1fw=vec![0.0;shape.ft_size*n];
            let mut l1fb=vec![0.0;n]; l1fb[0]=-0.25;
            let l1axw=vec![0.0;shape.factorizer_axis_count()*shape.ft_size*n];
            let mut l1axb=vec![0.0;shape.factorizer_axis_count()*n]; l1axb[6*n]=0.125+offset;
            let mut l2w=vec![0.0;shape.num_stacks*shape.l2_size*l2in]; l2w[shape.l1_hidden]=0.5;
            let mut l2b=vec![0.0;shape.num_stacks*shape.l2_size]; l2b[0]=0.25;
            let mut l3w=vec![0.0;shape.num_stacks*shape.l2_size]; l3w[0]=1.0;
            let l3b=vec![0.0;shape.num_stacks];
            w.l1w=&l1w;w.l1b=&l1b;w.l1fw=Some(&l1fw);w.l1fb=Some(&l1fb);
            w.l1axw=Some(&l1axw);w.l1axb=Some(&l1axb);
            w.l2w=&l2w;w.l2b=&l2b;w.l2fw=None;w.l2fb=None;
            w.l3w=&l3w;w.l3b=&l3b;w.l3fw=None;w.l3fb=None;
            let mut r=SfnnTrainStepRunner::new(&ctx,w,1,1).unwrap();
            let batch=SfnnTrainStepHostBatch {stm_indices:&[0],nstm_indices:&[1],buckets:&[0],
                targets:&[1.0],entry_weights:&[1.0],batch_size:1,max_active:1};
            let lr=SfnnLayerLrMultipliers {qat_l1:true,qat_l2:true,qat_l3:true,..Default::default()};
            r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx,RangerUpdateParams::default(),
                ScalarLossKind::BceWithLogits,1.0,batch,true,false,lr).unwrap();
            let grad=r.backward_workspace.l1b_gradients.download(&ctx).unwrap()[0];
            if passes { assert!(grad.abs()>0.1,"offset={offset} grad={grad}"); }
            else { assert_eq!(grad,0.0,"offset={offset}"); }
        }
    }
    #[test]
    #[ignore = "requires CUDA; checks the square STE at rounded L1 bias boundaries"]
    fn dense_qat_sub_lattice_l1_square_gradient() {
        let ctx=Context::new(0).unwrap();
        for (bias,passes) in [(0.25/8128.0,true),((8160.0-0.25)/8128.0,true),
            ((8160.0+0.25)/8128.0,false),((-8160.0+0.25)/8128.0,true),
            ((-8160.0-0.25)/8128.0,false)] {
            let mut w=crate::tests::tiny_sfnn_weights(crate::tests::tiny_sfnn_shape());
            let shape=w.shape; let n=shape.l1_out();let l2in=shape.l2_in();
            let l1w=vec![0.0;shape.num_stacks*n*shape.ft_size];
            let mut l1b=vec![0.0;shape.num_stacks*n];l1b[0]=bias;
            let mut l2w=vec![0.0;shape.num_stacks*shape.l2_size*l2in];l2w[0]=0.25;
            let mut l2b=vec![0.0;shape.num_stacks*shape.l2_size];l2b[0]=0.25;
            let mut l3w=vec![0.0;shape.num_stacks*shape.l2_size];l3w[0]=1.0;
            let l3b=vec![0.0;shape.num_stacks];
            w.l1w=&l1w;w.l1b=&l1b;w.l1fw=None;w.l1fb=None;
            w.l2w=&l2w;w.l2b=&l2b;w.l2fw=None;w.l2fb=None;
            w.l3w=&l3w;w.l3b=&l3b;w.l3fw=None;w.l3fb=None;
            let mut r=SfnnTrainStepRunner::new(&ctx,w,1,1).unwrap();
            let batch=SfnnTrainStepHostBatch {stm_indices:&[0],nstm_indices:&[1],buckets:&[0],
                targets:&[1.0],entry_weights:&[1.0],batch_size:1,max_active:1};
            let lr=SfnnLayerLrMultipliers {qat_l1:true,qat_l2:true,qat_l3:true,..Default::default()};
            r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx,RangerUpdateParams::default(),
                ScalarLossKind::BceWithLogits,1.0,batch,true,false,lr).unwrap();
            let grad=r.backward_workspace.l1b_gradients.download(&ctx).unwrap()[0];
            if passes {assert!(grad.abs()>1e-7,"bias={bias} grad={grad}");}
            else {assert_eq!(grad,0.0,"bias={bias}");}
        }
    }
    #[test]
    #[ignore = "requires CUDA; square identity STE must use the unrounded L1 bias"]
    fn dense_qat_l1_square_uses_bias_fraction_away_from_boundary() {
        let ctx=Context::new(0).unwrap();
        for bias in [1.25/8128.0,-1.25/8128.0,1000.25/8128.0] {
            let mut w=crate::tests::tiny_sfnn_weights(crate::tests::tiny_sfnn_shape());
            let shape=w.shape; let n=shape.l1_out();let l2in=shape.l2_in();
            let l1w=vec![0.0;shape.num_stacks*n*shape.ft_size];
            let mut l1b=vec![0.0;shape.num_stacks*n];l1b[0]=bias;
            let mut l2w=vec![0.0;shape.num_stacks*shape.l2_size*l2in];l2w[0]=0.25;
            let mut l2b=vec![0.0;shape.num_stacks*shape.l2_size];l2b[0]=0.25;
            let mut l3w=vec![0.0;shape.num_stacks*shape.l2_size];l3w[0]=1.0;
            let l3b=vec![0.0;shape.num_stacks];
            w.l1w=&l1w;w.l1b=&l1b;w.l1fw=None;w.l1fb=None;
            w.l2w=&l2w;w.l2b=&l2b;w.l2fw=None;w.l2fb=None;
            w.l3w=&l3w;w.l3b=&l3b;w.l3fw=None;w.l3fb=None;
            let mut r=SfnnTrainStepRunner::new(&ctx,w,1,1).unwrap();
            let batch=SfnnTrainStepHostBatch {stm_indices:&[0],nstm_indices:&[1],buckets:&[0],
                targets:&[1.0],entry_weights:&[1.0],batch_size:1,max_active:1};
            let lr=SfnnLayerLrMultipliers {qat_l1:true,qat_l2:true,qat_l3:true,..Default::default()};
            r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx,RangerUpdateParams::default(),
                ScalarLossKind::BceWithLogits,1.0,batch,true,false,lr).unwrap();
            let output=r.forward_workspace.download_output(&ctx).unwrap()[0];
            let grad=r.backward_workspace.l1b_gradients.download(&ctx).unwrap()[0];
            let expected=(1.0/(1.0+(-output).exp())-1.0)*0.25*2.0*bias*(127.0/128.0);
            assert!((grad-expected).abs()<1e-8,"bias={bias} grad={grad} expected={expected}");
        }
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn rejects_only_all_zero_quantized_ft() {
        let ctx = Context::new(0).unwrap();
        let w = F32Buffer::from_host(&ctx, &[0.002, -0.002]).unwrap();
        let b = F32Buffer::from_host(&ctx, &[0.0]).unwrap();
        let mut pair = None;
        prepare(&ctx, &mut pair, &w, &b, true, true, 0, 0, 1, 1.0, false).unwrap();
        let (qw, qb) = pair.as_ref().unwrap();
        assert!(reject_zero_ft(&ctx, qw, qb).unwrap_err().to_string().contains("rounded every"));
        let nonzero = F32Buffer::from_host(&ctx, &[1.0 / 127.0]).unwrap();
        assert!(reject_zero_ft(&ctx, qw, &nonzero).is_ok());
        assert!(reject_zero_ft(&ctx, &nonzero, qb).is_ok());
        assert_eq!(w.download(&ctx).unwrap(), vec![0.002, -0.002]);
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn all_layer_qat_matches_quantized_proxy_with_ft_factorizer() {
        const BASE: usize = 131949;
        const VR: usize = 1629;
        let ctx = Context::new(0).unwrap();
        let mut w = crate::tests::tiny_sfnn_weights(crate::tests::tiny_sfnn_shape());
        w.l2fw = None;
        w.l2fb = None;
        w.l3fw = None;
        w.l3fb = None;
        w.shape.input_size = BASE + VR;
        let ft: Vec<f32> = (0..w.shape.input_size * w.shape.ft_size).map(|i| 0.003 * ((i % 11) as f32 - 4.0)).collect();
        w.l0w = &ft;
        let mut r = SfnnTrainStepRunner::new(&ctx, w, 4, 1).unwrap();
        r.factorizer_alpha.ft = 0.7;
        let shape = SfnnForwardShape { input_size: BASE, ..w.shape };
        let proxy = SfnnForwardDeviceWeights::new_dense(&ctx, shape).unwrap();
        r.build_quantized_proxy(&ctx, BASE, VR, &proxy).unwrap();
        let hb = SfnnForwardHostBatch {
            stm_indices: &[0, 1629, 1, 1630],
            nstm_indices: &[2, 1631, 3, 1632],
            buckets: &[0, 1, 0, 1],
            batch_size: 4,
            max_active: 1,
        };
        let batch = SfnnForwardDeviceBatch::from_host(&ctx, hb).unwrap();
        let fw = SfnnForwardWorkspace::new(&ctx, SfnnForwardWorkspaceLayout::new(shape, 4)).unwrap();
        sfnn_forward_device(&ctx, &batch, &proxy, &fw).unwrap();
        let expected = integer_dense_expected(&ctx, &fw, &proxy, shape, hb.buckets);
        let lr = SfnnLayerLrMultipliers {
            qat_ft: true,
            qat_l1: true,
            qat_l2: true,
            qat_l3: true,
            qat_ft_virtual_rows: VR,
            ..Default::default()
        };
        r.step_no_readback_with_loss_finalize_update_lr_multipliers_and_dirty_buckets(
            &ctx,
            RangerUpdateParams::default(),
            ScalarLossKind::SigmoidPow { pow_exp: 2.0 },
            1.0,
            SfnnTrainStepHostBatch {
                stm_indices: hb.stm_indices,
                nstm_indices: hb.nstm_indices,
                buckets: hb.buckets,
                targets: &[0.2, 0.8, 0.3, 0.7],
                entry_weights: &[1.0; 4],
                batch_size: 4,
                max_active: 1,
            },
            true,
            false,
            lr,
            None,
        )
        .unwrap();
        let actual = r.forward_workspace.download_output(&ctx).unwrap();
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-6, "{a} vs {e}");
        }
        let g = r.backward_workspace.l0w_gradients.download(&ctx).unwrap();
        assert!(g.iter().any(|v| v.abs() > 1e-10));
        for piece in 0..4 {
            for u in 0..w.shape.ft_size {
                let sum: f32 = (0..81).map(|k| g[(k * VR + piece) * w.shape.ft_size + u]).sum();
                assert!((g[(BASE + piece) * w.shape.ft_size + u] - 0.7 * sum).abs() < 1e-6);
            }
        }
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn halfkahm2_all_layer_qat_matches_quantized_proxy_with_ft_factorizer() {
        const BASE: usize = 73305;
        const VR: usize = 1629;
        let ctx = Context::new(0).unwrap();
        let mut w = crate::tests::tiny_sfnn_weights(crate::tests::tiny_sfnn_shape());
        w.l2fw = None;
        w.l2fb = None;
        w.l3fw = None;
        w.l3fb = None;
        w.shape.input_size = BASE + VR;
        let ft: Vec<f32> = (0..w.shape.input_size * w.shape.ft_size).map(|i| 0.003 * ((i % 11) as f32 - 4.0)).collect();
        w.l0w = &ft;
        let mut r = SfnnTrainStepRunner::new(&ctx, w, 4, 1).unwrap();
        r.factorizer_alpha.ft = 0.7;
        let shape = SfnnForwardShape { input_size: BASE, ..w.shape };
        let proxy = SfnnForwardDeviceWeights::new_dense(&ctx, shape).unwrap();
        r.build_quantized_proxy(&ctx, BASE, VR, &proxy).unwrap();
        let hb = SfnnForwardHostBatch {
            stm_indices: &[0, 1629, 1, 1630],
            nstm_indices: &[2, 1631, 3, 1632],
            buckets: &[0, 1, 0, 1],
            batch_size: 4,
            max_active: 1,
        };
        let batch = SfnnForwardDeviceBatch::from_host(&ctx, hb).unwrap();
        let fw = SfnnForwardWorkspace::new(&ctx, SfnnForwardWorkspaceLayout::new(shape, 4)).unwrap();
        sfnn_forward_device(&ctx, &batch, &proxy, &fw).unwrap();
        let expected = integer_dense_expected(&ctx, &fw, &proxy, shape, hb.buckets);
        let lr = SfnnLayerLrMultipliers {
            qat_ft: true,
            qat_l1: true,
            qat_l2: true,
            qat_l3: true,
            qat_ft_virtual_rows: VR,
            ..Default::default()
        };
        r.step_no_readback_with_loss_finalize_update_lr_multipliers_and_dirty_buckets(
            &ctx,
            RangerUpdateParams::default(),
            ScalarLossKind::SigmoidPow { pow_exp: 2.0 },
            1.0,
            SfnnTrainStepHostBatch {
                stm_indices: hb.stm_indices,
                nstm_indices: hb.nstm_indices,
                buckets: hb.buckets,
                targets: &[0.2, 0.8, 0.3, 0.7],
                entry_weights: &[1.0; 4],
                batch_size: 4,
                max_active: 1,
            },
            true,
            false,
            lr,
            None,
        )
        .unwrap();
        let actual = r.forward_workspace.download_output(&ctx).unwrap();
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-6, "{a} vs {e}");
        }
        let g = r.backward_workspace.l0w_gradients.download(&ctx).unwrap();
        assert!(g.iter().any(|v| v.abs() > 1e-10));
        for piece in 0..4 {
            for u in 0..w.shape.ft_size {
                let sum: f32 = (0..45).map(|k| g[(k * VR + piece) * w.shape.ft_size + u]).sum();
                assert!((g[(BASE + piece) * w.shape.ft_size + u] - 0.7 * sum).abs() < 1e-6);
            }
        }
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn qat_rounding_matches_f64_export_at_half_boundaries() {
        let ctx = Context::new(0).unwrap();
        let w = F32Buffer::from_host(&ctx, &[-0.0669291317_f32]).unwrap();
        let b = F32Buffer::from_host(&ctx, &[-1.96770418_f32, 1032.0859375_f32, -1032.0859375_f32]).unwrap();
        let mut q = None;
        prepare(&ctx, &mut q, &w, &b, true, true, 0, 0, 1, 1.0, false).unwrap();
        let actual = q.as_ref().unwrap().0.download(&ctx).unwrap()[0];
        let expected = ((f64::from(-0.0669291317_f32) * 127.0).round() as f32) / 127.0;
        assert!((actual - expected).abs() < 1e-7, "{actual} != {expected}");
        let mut q = None;
        prepare(&ctx, &mut q, &w, &b, true, false, 0, 0, 1, 1.0, false).unwrap();
        let actual = q.as_ref().unwrap().1.download(&ctx).unwrap()[0];
        let expected = ((f64::from(-1.96770418_f32) * 8128.0).round() as f32) / 8128.0;
        assert!((actual - expected).abs() < 1e-7, "{actual} != {expected}");
        for (actual, source) in q.as_ref().unwrap().1.download(&ctx).unwrap().into_iter()
            .zip([-1.96770418_f32, 1032.0859375_f32, -1032.0859375_f32]) {
            let expected = ((f64::from(source) * 8128.0).round() as f32) / 8128.0;
            assert_eq!(actual, expected);
        }
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn selected_qat_rounding_and_ft_fold() {
        let ctx = Context::new(0).unwrap();
        let w = F32Buffer::from_host(&ctx, &[0.101, -0.205, 1.25, -1.5, 0.033, -0.071]).unwrap();
        let b = F32Buffer::from_host(&ctx, &[0.0123, -0.1234]).unwrap();
        let mut q = None;
        prepare(&ctx, &mut q, &w, &b, true, true, 2, 1, 2, 0.5, false).unwrap();
        let (qw, qb) = q.as_ref().unwrap();
        let actual = qw.download(&ctx).unwrap();
        let source = w.download(&ctx).unwrap();
        for j in 0..4 {
            let v = source[j] + 0.5 * source[4 + j % 2];
            assert!((actual[j] - (v * 127.0).round() / 127.0).abs() < 1e-6);
        }
        assert_eq!(&actual[4..], &[0.0, 0.0]);
        assert!((qb.download(&ctx).unwrap()[0] - (0.0123f32 * 127.0).round() / 127.0).abs() < 1e-6);
        let w = F32Buffer::from_host(&ctx, &[-3.0, -0.101, 0.205, 3.0]).unwrap();
        q = None;
        prepare(&ctx, &mut q, &w, &b, true, false, 0, 0, 1, 1.0, false).unwrap();
        let actual = q.as_ref().unwrap().0.download(&ctx).unwrap();
        assert_eq!(actual, vec![-2.0, -6.0 / 64.0, 13.0 / 64.0, 127.0 / 64.0]);
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn selected_qat_steps_restore_masters_and_update_with_bpu() {
        let ctx = Context::new(0).unwrap();
        let upload_ctx = Context::new(0).unwrap();
        for bits in 1..8 {
            let shape = crate::tests::tiny_sfnn_shape();
            let mut w = crate::tests::tiny_sfnn_weights(shape);
            w.l2fw = None;
            w.l2fb = None;
            w.l3fw = None;
            w.l3fb = None;
            let mut r = SfnnTrainStepRunner::new(&ctx, w, 4, 1).unwrap();
            let lr = SfnnLayerLrMultipliers {
                qat_ft: bits & 1 != 0,
                qat_l2: bits & 2 != 0,
                qat_l3: bits & 4 != 0,
                qat_l1: true,
                ..Default::default()
            };
            let mut params = RangerUpdateParams::default();
            params.radam.step = 1;
            params.radam.learning_rate = 0.001;
            let batch = SfnnTrainStepHostBatch {
                stm_indices: &[0, 1, 2, 3],
                nstm_indices: &[2, 3, 0, 1],
                buckets: &[0, 1, 0, 1],
                targets: &[0.2, 0.8, 0.3, 0.7],
                entry_weights: &[1.0; 4],
                batch_size: 4,
                max_active: 1,
            };
            r.step_no_readback_with_loss_finalize_update_lr_multipliers_and_dirty_buckets(
                &ctx,
                params,
                ScalarLossKind::SigmoidPow { pow_exp: 2.0 },
                1.0,
                batch,
                true,
                false,
                lr,
                None,
            )
            .unwrap();
            assert_eq!(r.weights.l0w.download(&ctx).unwrap(), w.l0w);
            assert_eq!(r.weights.l2w.download(&ctx).unwrap(), w.l2w);
            assert_eq!(r.weights.l3w.download(&ctx).unwrap(), w.l3w);
            assert_eq!(r.pending_gradient_batches, 1);
            let batch = SfnnTrainStepHostBatch {
                stm_indices: &[0, 1, 2, 3],
                nstm_indices: &[2, 3, 0, 1],
                buckets: &[0, 1, 0, 1],
                targets: &[0.2, 0.8, 0.3, 0.7],
                entry_weights: &[1.0; 4],
                batch_size: 4,
                max_active: 1,
            };
            r.step_profiled_no_readback_with_update_lr_multipliers_and_dirty_buckets(
                &ctx,
                params,
                ScalarLossKind::SigmoidPow { pow_exp: 2.0 },
                1.0,
                batch,
                true,
                lr,
                None,
            )
            .unwrap();
            assert_eq!(r.pending_gradient_batches, 0);
            let updated = r.weights.l3w.download(&ctx).unwrap();
            assert!(updated.iter().all(|v| v.is_finite()));
            assert_ne!(updated, w.l3w);
            let batch = SfnnTrainStepHostBatch {
                stm_indices: &[0, 1, 2, 3],
                nstm_indices: &[2, 3, 0, 1],
                buckets: &[0, 1, 0, 1],
                targets: &[0.2, 0.8, 0.3, 0.7],
                entry_weights: &[1.0; 4],
                batch_size: 4,
                max_active: 1,
            };
            params.radam.step = 2;
            r.step_pipelined_no_readback_with_loss_finalize_update_lr_multipliers_and_dirty_buckets(
                &ctx,
                &upload_ctx,
                params,
                ScalarLossKind::SigmoidPow { pow_exp: 2.0 },
                1.0,
                batch,
                true,
                true,
                lr,
                None,
            )
            .unwrap();
            assert!(r.read_loss(&ctx).unwrap().mean.is_finite());
            let before = r.weights.l0w.download(&ctx).unwrap();
            let fail: Result<()> =
                step(&mut r, &ctx, params, lr, false, None, |_, _| Err(CudaCppError::message("test failure")));
            assert!(fail.is_err());
            assert_eq!(r.weights.l0w.download(&ctx).unwrap(), before);
        }
    }
}

unsafe extern "C" {
    fn bulletou_dense_qat_begin(ctx: *mut ffi::BulletOuCudaCppContext,
        l2_bias: *mut ffi::BulletOuCudaCppF32Buffer, l3_bias: *mut ffi::BulletOuCudaCppF32Buffer,
        batch: usize, l1_out: usize, l2_size: usize, stacks: usize, integer_ft: i32) -> i32;
    fn bulletou_dense_qat_end(ctx: *mut ffi::BulletOuCudaCppContext);
    fn bulletou_layer_qat_nonzero(ctx: *mut ffi::BulletOuCudaCppContext,
        w: *mut ffi::BulletOuCudaCppF32Buffer, b: *mut ffi::BulletOuCudaCppF32Buffer,
        flag: *mut ffi::BulletOuCudaCppF32Buffer) -> i32;
    fn bulletou_layer_qat(
        ctx: *mut ffi::BulletOuCudaCppContext,
        src: *mut ffi::BulletOuCudaCppF32Buffer,
        dst: *mut ffi::BulletOuCudaCppF32Buffer,
        scale: f32,
        lo: f32,
        hi: f32,
        base: usize,
        virtual_rows: usize,
        width: usize,
        alpha: f32,
    ) -> i32;
}

fn prepare(
    ctx: &Context,
    pair: &mut Option<(F32Buffer, F32Buffer)>,
    w: &F32Buffer,
    b: &F32Buffer,
    on: bool,
    ft: bool,
    base: usize,
    vr: usize,
    width: usize,
    alpha: f32,
    ft_i8: bool,
) -> Result<()> {
    if !on {
        *pair = None;
        return Ok(());
    }
    if pair.is_none() {
        *pair = Some((F32Buffer::new(ctx, w.len())?, F32Buffer::new(ctx, b.len())?));
    }
    let (qw, qb) = pair.as_ref().unwrap();
    for (src, dst, scale, lo, hi, rows) in [
        (
            w,
            qw,
            if ft { 127.0 } else { 64.0 },
            if ft && !ft_i8 { -32768.0 } else { -128.0 },
            if ft && !ft_i8 { 32767.0 } else { 127.0 },
            vr,
        ),
        (
            b,
            qb,
            if ft { 127.0 } else { 8128.0 },
            if ft { -32768.0 } else { -2147483648.0 },
            if ft { 32767.0 } else { 2147483647.0 },
            0,
        ),
    ] {
        check(unsafe {
            bulletou_layer_qat(
                ctx.as_ptr(),
                src.as_ptr(),
                dst.as_ptr(),
                scale,
                lo,
                hi,
                if rows > 0 { base } else { 0 },
                rows,
                width,
                alpha,
            )
        })?;
    }
    Ok(())
}

fn reject_zero_ft(ctx: &Context, w: &F32Buffer, b: &F32Buffer) -> Result<()> {
    let flag = F32Buffer::from_host(ctx, &[0.0])?;
    check(unsafe { bulletou_layer_qat_nonzero(ctx.as_ptr(), w.as_ptr(), b.as_ptr(), flag.as_ptr()) })?;
    if flag.download(ctx)?[0] == 0.0 {
        let message = "FT QAT rounded every effective FT weight and bias to zero (scale=127); pairwise FT gradients vanish. Training stopped. Use --sfnn-init-ft-glorot for scratch initialization, or disable --sfnn-qat-ft until a trained checkpoint is available. No options were automatically changed.";
        use std::io::IsTerminal;
        let color = std::env::var("BULLETOU_COLOR").unwrap_or_default();
        if std::env::var_os("NO_COLOR").is_none() && !color.eq_ignore_ascii_case("never")
            && (color.eq_ignore_ascii_case("always") || std::io::stderr().is_terminal()) {
            eprintln!("\x1b[1;33mWARNING: {message}\x1b[0m");
        } else {
            eprintln!("WARNING: {message}");
        }
        return Err(CudaCppError::message(message));
    }
    Ok(())
}

impl State {
    pub(crate) fn invalidate(&mut self) {
        // Keep large proxy allocations across worker restores.
        self.signature = None;
    }
    fn swap(&mut self, w: &mut SfnnForwardDeviceWeights) {
        for (pair, ww, bb) in [
            (&mut self.ft, &mut w.l0w, &mut w.l0b),
            (&mut self.l2, &mut w.l2w, &mut w.l2b),
            (&mut self.l3, &mut w.l3w, &mut w.l3b),
        ] {
            if let Some((qw, qb)) = pair {
                std::mem::swap(qw, ww);
                std::mem::swap(qb, bb);
            }
        }
    }
}

pub(crate) fn step<T>(
    r: &mut SfnnTrainStepRunner,
    ctx: &Context,
    params: RangerUpdateParams,
    lr: SfnnLayerLrMultipliers,
    update: bool,
    dirty: Option<&[i32]>,
    run: impl FnOnce(&mut SfnnTrainStepRunner, SfnnLayerLrMultipliers) -> Result<T>,
) -> Result<T> {
    if r.batch_norm.is_some() {
        return Err(CudaCppError::message("Layer QAT requires no BN; use BN QAT instead"));
    }
    if (lr.qat_l2 && (r.weights.l2fw.is_some() || r.weights.l2axw.is_some()))
        || (lr.qat_l3 && (r.weights.l3fw.is_some() || r.weights.l3axw.is_some()))
    {
        return Err(CudaCppError::message(
            "Layer QAT does not support legacy L2/L3 factorizer tensors; fold them first",
        ));
    }
    let vr = lr.qat_ft_virtual_rows;
    let base = r.shape.input_size.checked_sub(vr).ok_or_else(|| CudaCppError::message("invalid QAT FT layout"))?;
    let cyf_layout = matches!(base, 73_305 | 74_601 | 290_025 | 291_321) && vr == 1_629;
    if vr > 0 && (base == 0 || (base % vr != 0 && !cyf_layout) || (lr.qat_ft_i8 && !cyf_layout)) {
        return Err(CudaCppError::message("invalid QAT FT factorizer layout"));
    }
    let mut q = std::mem::take(&mut r.layer_qat);
    let result = (|| {
        let signature = (lr.qat_ft, lr.qat_ft_i8, lr.qat_l2, lr.qat_l3, vr, r.factorizer_alpha.ft.to_bits());
        // Masters are unchanged within a gradient-accumulation group. Never
        // reuse across an update or restore (both reset pending batches).
        let refresh = r.pending_gradient_batches == 0 || q.signature != Some(signature);
        if refresh {
            prepare(
                ctx,
                &mut q.ft,
                &r.weights.l0w,
                &r.weights.l0b,
                lr.qat_ft,
                true,
                base,
                vr,
                r.shape.ft_size,
                r.factorizer_alpha.ft,
                lr.qat_ft_i8,
            )?;
            // One scalar readback only on activation/layout change/restore,
            // never on every batch. Check actual folded, quantized tensors.
            if q.signature != Some(signature) {
                if let Some((w, b)) = &q.ft { reject_zero_ft(ctx, w, b)?; }
            }
            prepare(ctx, &mut q.l2, &r.weights.l2w, &r.weights.l2b, lr.qat_l2, false, 0, 0, 1, 1.0, false)?;
            prepare(ctx, &mut q.l3, &r.weights.l3w, &r.weights.l3b, lr.qat_l3, false, 0, 0, 1, 1.0, false)?;
            q.signature = Some(signature);
        }
        let dense = lr.qat_l1 && lr.qat_l2 && lr.qat_l3;
        if dense {
            if std::env::var_os("BULLETOU_EXPERIMENT_RECYCLE_STEPS").is_some() {
                return Err(CudaCppError::message("dense QAT does not support the experimental recycle path"));
            }
            // SAFETY: master bias buffers live through the nested training step.
            check(unsafe { bulletou_dense_qat_begin(ctx.as_ptr(), r.weights.l2b.as_ptr(), r.weights.l3b.as_ptr(),
                r.batch_size, r.shape.l1_out(), r.shape.l2_size, r.shape.num_stacks, i32::from(lr.qat_ft)) })?;
        }
        q.swap(&mut r.weights);
        let inner = SfnnLayerLrMultipliers { qat_ft: false, qat_ft_i8: false, qat_l2: false, qat_l3: false, ..lr };
        let value = run(r, inner);
        if dense {
            // SAFETY: this only clears context-local mode and borrowed pointers.
            unsafe { bulletou_dense_qat_end(ctx.as_ptr()) };
        }
        // Restore masters even after a failed forward/backward; optimizers and
        // serialization never see fake-quantized tensors.
        q.swap(&mut r.weights);
        let value = value?;
        if update {
            r.update_weights_with_lr_multipliers_and_dirty_buckets(ctx, params, lr, dirty)?;
        }
        Ok(value)
    })();
    r.layer_qat = q;
    result
}
