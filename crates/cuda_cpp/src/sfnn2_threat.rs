//! Reference CUDA operations for compact Threat weights. Not connected to Runner yet.
use super::*;

unsafe extern "C" {
    fn bulletou_sfnn2_threat_expand(ctx: *mut ffi::BulletOuCudaCppContext,
        physical: *mut ffi::BulletOuCudaCppF32Buffer, shared: *mut ffi::BulletOuCudaCppF32Buffer,
        output: *mut ffi::BulletOuCudaCppF32Buffer, first: usize, rows: usize,
        width: usize, threat_width: usize) -> i32;
    fn bulletou_sfnn2_threat_accumulate(ctx: *mut ffi::BulletOuCudaCppContext,
        upstream: *mut ffi::BulletOuCudaCppF32Buffer, physical: *mut ffi::BulletOuCudaCppF32Buffer,
        shared: *mut ffi::BulletOuCudaCppF32Buffer, first: usize, rows: usize,
        width: usize, threat_width: usize) -> i32;
    fn bulletou_sfnn2_threat_clip(ctx: *mut ffi::BulletOuCudaCppContext,
        physical: *mut ffi::BulletOuCudaCppF32Buffer, shared: *mut ffi::BulletOuCudaCppF32Buffer,
        first: usize, rows: usize, width: usize, threat_width: usize) -> i32;
}

/// Clip each folded weight to the SFNNv20 i8 interval, changing physical rows only.
pub fn clip(ctx: &Context, physical: &F32Buffer, shared: Option<&F32Buffer>,
    first: usize, rows: usize, width: usize, threat_width: usize) -> Result<()> {
    check(unsafe { bulletou_sfnn2_threat_clip(ctx.as_ptr(), physical.as_ptr(),
        shared.map_or(std::ptr::null_mut(), |v| v.as_ptr()), first, rows, width, threat_width) })
}

/// Expand a contiguous slice of compact Threat rows into full-width folded rows.
/// `physical` starts at `first`; `shared` contains all 324 pair rows if enabled.
pub fn expand(ctx: &Context, physical: &F32Buffer, shared: Option<&F32Buffer>, output: &F32Buffer,
    first: usize, rows: usize, width: usize, threat_width: usize) -> Result<()> {
    check(unsafe { bulletou_sfnn2_threat_expand(ctx.as_ptr(), physical.as_ptr(),
        shared.map_or(std::ptr::null_mut(), |v| v.as_ptr()), output.as_ptr(),
        first, rows, width, threat_width) })
}

/// Add full-width gradients to compact physical and optional shared gradients.
/// The caller owns initialisation and clearing of both output buffers.
pub fn accumulate(ctx: &Context, upstream: &F32Buffer, physical: &F32Buffer, shared: Option<&F32Buffer>,
    first: usize, rows: usize, width: usize, threat_width: usize) -> Result<()> {
    check(unsafe { bulletou_sfnn2_threat_accumulate(ctx.as_ptr(), upstream.as_ptr(), physical.as_ptr(),
        shared.map_or(std::ptr::null_mut(), |v| v.as_ptr()), first, rows, width, threat_width) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA; run after the active training process has stopped"]
    fn compact_rows_expand_and_accumulate_across_pair_boundary() {
        let ctx = Context::new(0).unwrap();
        // Rows 70, 71 belong to pair 0; 72, 73 belong to pair 1.
        let physical = F32Buffer::from_host(&ctx, &[1.0; 16]).unwrap();
        let mut shared_values = vec![0.0; 324 * 4];
        shared_values[..4].fill(2.0);
        shared_values[4..8].fill(3.0);
        let shared = F32Buffer::from_host(&ctx, &shared_values).unwrap();
        let output = F32Buffer::new(&ctx, 32).unwrap();
        expand(&ctx, &physical, Some(&shared), &output, 70, 4, 8, 4).unwrap();
        let actual = output.download(&ctx).unwrap();
        for row in 0..4 {
            let value = if row < 2 { 3.0 } else { 4.0 };
            assert_eq!(&actual[row*8..row*8+8], &[value,value,0.0,0.0,value,value,0.0,0.0]);
        }
        let upstream = F32Buffer::from_host(&ctx, &[1.0; 32]).unwrap();
        let physical_grad = F32Buffer::from_host(&ctx, &[0.0; 16]).unwrap();
        let shared_grad = F32Buffer::from_host(&ctx, &vec![0.0; 324*4]).unwrap();
        accumulate(&ctx, &upstream, &physical_grad, Some(&shared_grad), 70, 4, 8, 4).unwrap();
        assert_eq!(physical_grad.download(&ctx).unwrap(), vec![1.0; 16]);
        let shared_actual = shared_grad.download(&ctx).unwrap();
        assert_eq!(&shared_actual[..8], &[2.0; 8]);
        assert!(shared_actual[8..].iter().all(|&v| v == 0.0));
        expand(&ctx, &physical, None, &output, 70, 4, 8, 4).unwrap();
        assert_eq!(&output.download(&ctx).unwrap()[..8], &[1.0,1.0,0.0,0.0,1.0,1.0,0.0,0.0]);
        accumulate(&ctx, &upstream, &physical_grad, None, 70, 4, 8, 4).unwrap();
        assert_eq!(physical_grad.download(&ctx).unwrap(), vec![2.0; 16]);
        assert!(expand(&ctx, &physical, None, &output, 70, 4, 8, 3).is_err());
        assert!(expand(&ctx, &physical, Some(&shared), &output, 216719, 4, 8, 4).is_err());
        clip(&ctx, &physical, Some(&shared), 70, 4, 8, 4).unwrap();
        expand(&ctx, &physical, Some(&shared), &output, 70, 4, 8, 4).unwrap();
        let limit = 127.0 / 256.0;
        assert_eq!(&output.download(&ctx).unwrap()[..8], &[limit,limit,0.0,0.0,limit,limit,0.0,0.0]);
        assert_eq!(shared.download(&ctx).unwrap(), shared_values);
    }
}
