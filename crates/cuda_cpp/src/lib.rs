use std::{error, ffi::CStr, fmt, os::raw::c_char, ptr::NonNull};

pub mod batch_norm;
mod bn_qat;
mod layer_qat;
pub mod l2_revive;
pub mod l1_revive;
pub mod ft_revive;
mod revive_common;
pub mod revival_rng;
pub mod ft_factorizer_switch;
pub mod l1_factorizer_switch;
pub mod sfnn2_dense;
pub mod sfnn2_ft;
pub mod sfnn2_threat;
pub mod sfnn2_threat_checkpoint;
pub mod sfnn2_packed_checkpoint;
pub mod sfnn2_runner;
pub mod sfnn2_checkpoint;

#[derive(Debug, Clone, PartialEq)]
pub struct CudaCppError {
    message: String,
}

impl CudaCppError {
    fn from_last_error(code: i32) -> Self {
        let mut bytes = vec![0i8; 1024];
        let fallback = format!("C++/CUDA backend failed with code {code}");
        // SAFETY: `bytes` is a valid writable C buffer.
        let status = unsafe { ffi::bulletou_cuda_cpp_last_error(bytes.as_mut_ptr(), bytes.len()) };
        if status == 0 {
            // SAFETY: the backend always nul-terminates on success.
            let message = unsafe { CStr::from_ptr(bytes.as_ptr()) }.to_string_lossy().into_owned();
            if message.is_empty() { Self { message: fallback } } else { Self { message } }
        } else {
            Self { message: fallback }
        }
    }

    fn message(message: impl Into<String>) -> Self {
        Self { message: message.into() }
    }
}

impl fmt::Display for CudaCppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl error::Error for CudaCppError {}

pub type Result<T> = std::result::Result<T, CudaCppError>;

#[derive(Debug)]
pub struct Context {
    raw: NonNull<ffi::BulletOuCudaCppContext>,
    sfnn_ft_fp16: std::cell::Cell<bool>,
}

impl Context {
    pub fn set_sfnn_ft_fp16_act(&self, enabled: bool) -> Result<()> {
        check(unsafe { ffi::bulletou_cuda_cpp_context_set_sfnn_ft_fp16_act(self.as_ptr(), i32::from(enabled)) })
    }
    pub fn set_sfnn_ft_fp16_grad(&self, enabled: bool) -> Result<()> {
        check(unsafe { ffi::bulletou_cuda_cpp_context_set_sfnn_ft_fp16_grad(self.as_ptr(), i32::from(enabled)) })
    }
    pub fn take_ft_half_grad_clipped(&self) -> Result<u64> {
        Ok(self.take_ft_half_grad_counts()?[0])
    }
    /// Returns counts of clipped values and NaNs, respectively, and resets both.
    pub fn take_ft_half_grad_counts(&self) -> Result<[u64; 2]> {
        let mut counts = [0; 2];
        check(unsafe { ffi::bulletou_cuda_cpp_context_take_ft_half_grad_counts(self.as_ptr(), counts.as_mut_ptr()) })?;
        Ok(counts)
    }
    pub fn set_sfnn_ft_fp16(&self, enabled: bool) -> Result<()> {
        check(unsafe { ffi::bulletou_cuda_cpp_context_set_sfnn_ft_fp16(self.as_ptr(), i32::from(enabled)) })?;
        self.sfnn_ft_fp16.set(enabled);
        Ok(())
    }
    /// Release disabled FT FP16 caches at a mode boundary, not between batches.
    /// The selected flags must be disabled first. The clipping counter is kept.
    pub fn release_sfnn_ft_fp16_scratch(&self, weights: bool, gradients: bool, activations: bool) -> Result<()> {
        check(unsafe { ffi::bulletou_cuda_cpp_context_release_sfnn_ft_fp16_scratch(
            self.as_ptr(), i32::from(weights), i32::from(gradients), i32::from(activations)) })
    }
    pub fn new(device: i32) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out pointer.
        check(unsafe { ffi::bulletou_cuda_cpp_context_create(device, &mut raw) })?;
        let raw = NonNull::new(raw).ok_or_else(|| CudaCppError::message("C++/CUDA context_create returned null"))?;
        Ok(Self { raw, sfnn_ft_fp16: std::cell::Cell::new(false) })
    }

    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: `self.raw` is owned by this wrapper and valid until Drop.
        check(unsafe { ffi::bulletou_cuda_cpp_context_synchronize(self.raw.as_ptr()) })
    }

    pub fn begin_capture(&self) -> Result<()> {
        // SAFETY: `self.raw` is owned by this wrapper and valid until Drop.
        check(unsafe { ffi::bulletou_cuda_cpp_graph_begin_capture(self.raw.as_ptr()) })
    }

    pub fn end_capture(&self) -> Result<GraphExec> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out pointer and `self.raw` is valid.
        check(unsafe { ffi::bulletou_cuda_cpp_graph_end_capture(self.raw.as_ptr(), &mut raw) })?;
        let raw = NonNull::new(raw).ok_or_else(|| CudaCppError::message("C++/CUDA graph_end_capture returned null"))?;
        Ok(GraphExec { raw })
    }

    fn as_ptr(&self) -> *mut ffi::BulletOuCudaCppContext {
        self.raw.as_ptr()
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is owned by this wrapper and should be destroyed once.
        let _ = unsafe { ffi::bulletou_cuda_cpp_context_destroy(self.raw.as_ptr()) };
    }
}

#[derive(Debug)]
pub struct Event {
    raw: NonNull<ffi::BulletOuCudaCppEvent>,
}

impl Event {
    pub fn new(ctx: &Context) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out pointer and `ctx` is valid.
        check(unsafe { ffi::bulletou_cuda_cpp_event_create(ctx.as_ptr(), &mut raw) })?;
        let raw = NonNull::new(raw).ok_or_else(|| CudaCppError::message("C++/CUDA event_create returned null"))?;
        Ok(Self { raw })
    }

    pub fn record(&self, ctx: &Context) -> Result<()> {
        // SAFETY: `self.raw` and `ctx` are valid.
        check(unsafe { ffi::bulletou_cuda_cpp_event_record(ctx.as_ptr(), self.raw.as_ptr()) })
    }

    pub fn wait(&self, ctx: &Context) -> Result<()> {
        // SAFETY: `self.raw` and `ctx` are valid.
        check(unsafe { ffi::bulletou_cuda_cpp_event_wait(ctx.as_ptr(), self.raw.as_ptr()) })
    }

    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: `self.raw` is valid until Drop.
        check(unsafe { ffi::bulletou_cuda_cpp_event_synchronize(self.raw.as_ptr()) })
    }

    pub fn elapsed_ms_since(&self, start: &Event) -> Result<f32> {
        let mut out = 0.0;
        // SAFETY: both events are valid and `out` is a valid out pointer.
        check(unsafe { ffi::bulletou_cuda_cpp_event_elapsed_ms(start.raw.as_ptr(), self.raw.as_ptr(), &mut out) })?;
        Ok(out)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is owned by this wrapper and should be destroyed once.
        let _ = unsafe { ffi::bulletou_cuda_cpp_event_destroy(self.raw.as_ptr()) };
    }
}

#[derive(Debug)]
pub struct GraphExec {
    raw: NonNull<ffi::BulletOuCudaCppGraphExec>,
}

impl GraphExec {
    pub fn launch(&self, ctx: &Context) -> Result<()> {
        // SAFETY: `self.raw` and `ctx` are valid.
        check(unsafe { ffi::bulletou_cuda_cpp_graph_launch(ctx.as_ptr(), self.raw.as_ptr()) })
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is owned by this wrapper and should be destroyed once.
        let _ = unsafe { ffi::bulletou_cuda_cpp_graph_destroy(self.raw.as_ptr()) };
    }
}

#[derive(Debug)]
pub struct F32Buffer {
    raw: NonNull<ffi::BulletOuCudaCppF32Buffer>,
    len: usize,
}

#[derive(Debug)]
struct FtHalfMoments {
    raw: NonNull<ffi::BulletOuCudaCppHalfMoments>,
}

impl FtHalfMoments {
    fn new(ctx: &Context, state: &RangerParamState, sgd: bool) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        check(unsafe { ffi::bulletou_cuda_cpp_ft_half_moments_create(ctx.as_ptr(), state.momentum.as_ptr(),
            state.velocity.as_ptr(), state.momentum.len(), i32::from(sgd), &mut raw) })?;
        Ok(Self { raw: NonNull::new(raw).ok_or_else(|| CudaCppError::message("FT FP16 moment allocation returned null"))? })
    }
    fn decode(&self, ctx: &Context, state: &RangerParamState) -> Result<()> {
        self.decode_buffers(ctx, &state.momentum, &state.velocity)
    }
    fn decode_buffers(&self, ctx: &Context, momentum: &F32Buffer, velocity: &F32Buffer) -> Result<()> {
        check(unsafe { ffi::bulletou_cuda_cpp_ft_half_moments_decode(ctx.as_ptr(), self.raw.as_ptr(),
            momentum.as_ptr(), velocity.as_ptr()) })
    }
    fn decode_range(&self, ctx: &Context, momentum: &F32Buffer, velocity: &F32Buffer,
        offset: usize, count: usize) -> Result<()> {
        check(unsafe { ffi::bulletou_cuda_cpp_ft_half_moments_decode_range(ctx.as_ptr(), self.raw.as_ptr(),
            momentum.as_ptr(), velocity.as_ptr(), offset, count) })
    }
    #[cfg(test)]
    fn take_clipped(&self, ctx: &Context) -> Result<u64> {
        Ok(self.take_counts(ctx)?[0])
    }
    fn take_counts(&self, ctx: &Context) -> Result<[u64; 2]> {
        let mut counts = [0; 2];
        check(unsafe { ffi::bulletou_cuda_cpp_ft_half_moments_take_counts(ctx.as_ptr(), self.raw.as_ptr(), counts.as_mut_ptr()) })?;
        Ok(counts)
    }
}

impl Drop for FtHalfMoments {
    fn drop(&mut self) { let _ = unsafe { ffi::bulletou_cuda_cpp_ft_half_moments_destroy(self.raw.as_ptr()) }; }
}

#[derive(Debug)]
pub struct I32Buffer {
    raw: NonNull<ffi::BulletOuCudaCppI32Buffer>,
    len: usize,
}

#[derive(Debug)]
pub struct F32PinnedBuffer {
    raw: NonNull<ffi::BulletOuCudaCppPinnedF32Buffer>,
    len: usize,
}

#[derive(Debug)]
pub struct I32PinnedBuffer {
    raw: NonNull<ffi::BulletOuCudaCppPinnedI32Buffer>,
    len: usize,
}

#[derive(Debug)]
pub struct F32UploadSlot {
    buffer: F32Buffer,
    ready: Event,
}

#[derive(Debug)]
pub struct I32UploadSlot {
    buffer: I32Buffer,
    ready: Event,
}

impl F32UploadSlot {
    pub fn new(upload_ctx: &Context, len: usize) -> Result<Self> {
        Ok(Self { buffer: F32Buffer::new(upload_ctx, len)?, ready: Event::new(upload_ctx)? })
    }

    pub fn upload(&self, upload_ctx: &Context, values: &[f32]) -> Result<()> {
        self.buffer.upload(upload_ctx, values)?;
        self.ready.record(upload_ctx)
    }

    pub fn wait_on<'a>(&'a self, compute_ctx: &Context) -> Result<&'a F32Buffer> {
        self.ready.wait(compute_ctx)?;
        Ok(&self.buffer)
    }

    pub fn buffer(&self) -> &F32Buffer {
        &self.buffer
    }
}

impl I32UploadSlot {
    pub fn new(upload_ctx: &Context, len: usize) -> Result<Self> {
        Ok(Self { buffer: I32Buffer::new(upload_ctx, len)?, ready: Event::new(upload_ctx)? })
    }

    pub fn upload(&self, upload_ctx: &Context, values: &[i32]) -> Result<()> {
        self.buffer.upload(upload_ctx, values)?;
        self.ready.record(upload_ctx)
    }

    pub fn wait_on<'a>(&'a self, compute_ctx: &Context) -> Result<&'a I32Buffer> {
        self.ready.wait(compute_ctx)?;
        Ok(&self.buffer)
    }

    pub fn buffer(&self) -> &I32Buffer {
        &self.buffer
    }
}

impl F32PinnedBuffer {
    pub fn new(ctx: &Context, len: usize) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out pointer and `ctx` is valid.
        check(unsafe { ffi::bulletou_cuda_cpp_pinned_f32_buffer_create(ctx.as_ptr(), len, &mut raw) })?;
        let raw = NonNull::new(raw)
            .ok_or_else(|| CudaCppError::message("C++/CUDA pinned_f32_buffer_create returned null"))?;
        Ok(Self { raw, len })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn upload_to_device(&self, ctx: &Context, dst: &F32Buffer, values: &[f32]) -> Result<()> {
        if values.len() > self.len {
            return Err(CudaCppError::message(format!(
                "staged f32 upload length {} exceeds pinned buffer length {}",
                values.len(),
                self.len
            )));
        }
        if values.len() > dst.len() {
            return Err(CudaCppError::message(format!(
                "staged f32 upload length {} exceeds device buffer length {}",
                values.len(),
                dst.len()
            )));
        }
        // SAFETY: host slice is copied into an owned pinned host buffer before enqueueing the device copy.
        check(unsafe {
            ffi::bulletou_cuda_cpp_f32_upload_staged(
                ctx.as_ptr(),
                dst.as_ptr(),
                self.raw.as_ptr(),
                values.as_ptr(),
                values.len(),
            )
        })
    }
}

impl Drop for F32PinnedBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is owned by this wrapper and should be destroyed once.
        let _ = unsafe { ffi::bulletou_cuda_cpp_pinned_f32_buffer_destroy(self.raw.as_ptr()) };
    }
}

/// Owned, page-locked CPU storage. The inner allocation stays private so it
/// cannot be used by an asynchronous staging operation while borrowed here.
#[derive(Debug)]
pub struct PinnedBytes {
    owner: I32PinnedBuffer,
    ptr: NonNull<u8>,
}

// SAFETY: the pointer is stable and accessible from any host thread. Mutable
// access requires an exclusive borrow. Drop selects the allocating CUDA device.
unsafe impl Send for PinnedBytes {}
unsafe impl Sync for PinnedBytes {}

impl PinnedBytes {
    pub fn new(ctx: &Context, bytes: usize) -> Result<Self> {
        if bytes == 0 || bytes > isize::MAX as usize - 3 {
            return Err(CudaCppError::message("invalid pinned byte length"));
        }
        let owner = I32PinnedBuffer::new(ctx, bytes.div_ceil(4))?;
        // SAFETY: this newly allocated buffer has not been submitted to any stream.
        let ptr = NonNull::new(unsafe { ffi::bulletou_cuda_cpp_pinned_bytes(owner.raw.as_ptr()) })
            .ok_or_else(|| CudaCppError::message("null pinned storage"))?;
        // SAFETY: initialize all bytes before exposing safe slices.
        unsafe { ptr.as_ptr().write_bytes(0, owner.len() * 4); }
        Ok(Self { owner, ptr })
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: owner holds the initialized allocation for the borrow.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.owner.len() * 4) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: the allocation is private and exclusively borrowed.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.owner.len() * 4) }
    }
}

impl I32PinnedBuffer {
    pub fn new(ctx: &Context, len: usize) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out pointer and `ctx` is valid.
        check(unsafe { ffi::bulletou_cuda_cpp_pinned_i32_buffer_create(ctx.as_ptr(), len, &mut raw) })?;
        let raw = NonNull::new(raw)
            .ok_or_else(|| CudaCppError::message("C++/CUDA pinned_i32_buffer_create returned null"))?;
        Ok(Self { raw, len })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn upload_to_device(&self, ctx: &Context, dst: &I32Buffer, values: &[i32]) -> Result<()> {
        if values.len() > self.len {
            return Err(CudaCppError::message(format!(
                "staged i32 upload length {} exceeds pinned buffer length {}",
                values.len(),
                self.len
            )));
        }
        if values.len() > dst.len() {
            return Err(CudaCppError::message(format!(
                "staged i32 upload length {} exceeds device buffer length {}",
                values.len(),
                dst.len()
            )));
        }
        // SAFETY: host slice is copied into an owned pinned host buffer before enqueueing the device copy.
        check(unsafe {
            ffi::bulletou_cuda_cpp_i32_upload_staged(
                ctx.as_ptr(),
                dst.as_ptr(),
                self.raw.as_ptr(),
                values.as_ptr(),
                values.len(),
            )
        })
    }
}

impl Drop for I32PinnedBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is owned by this wrapper and should be destroyed once.
        let _ = unsafe { ffi::bulletou_cuda_cpp_pinned_i32_buffer_destroy(self.raw.as_ptr()) };
    }
}

impl F32Buffer {
    pub fn new(ctx: &Context, len: usize) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out pointer and `ctx` is valid.
        check(unsafe { ffi::bulletou_cuda_cpp_f32_buffer_create(ctx.as_ptr(), len, &mut raw) })?;
        let raw = NonNull::new(raw).ok_or_else(|| CudaCppError::message("C++/CUDA f32_buffer_create returned null"))?;
        Ok(Self { raw, len })
    }

    pub fn from_host(ctx: &Context, values: &[f32]) -> Result<Self> {
        let buffer = Self::new(ctx, values.len())?;
        buffer.upload(ctx, values)?;
        Ok(buffer)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn upload(&self, ctx: &Context, values: &[f32]) -> Result<()> {
        if values.len() > self.len {
            return Err(CudaCppError::message(format!(
                "upload length {} exceeds device buffer length {}",
                values.len(),
                self.len
            )));
        }
        // SAFETY: host slice is valid for `values.len()`; backend validates device buffer length.
        check(unsafe {
            ffi::bulletou_cuda_cpp_f32_upload(ctx.as_ptr(), self.raw.as_ptr(), values.as_ptr(), values.len())
        })
    }

    pub fn download(&self, ctx: &Context) -> Result<Vec<f32>> {
        let mut out = vec![0.0; self.len];
        self.download_prefix(ctx, &mut out)?;
        Ok(out)
    }

    pub fn download_prefix(&self, ctx: &Context, out: &mut [f32]) -> Result<()> {
        if out.len() > self.len {
            return Err(CudaCppError::message(format!(
                "download length {} exceeds device buffer length {}",
                out.len(),
                self.len
            )));
        }
        // SAFETY: host slice is valid for `out.len()`; backend validates device buffer length.
        check(unsafe {
            ffi::bulletou_cuda_cpp_f32_download(ctx.as_ptr(), self.raw.as_ptr(), out.as_mut_ptr(), out.len())
        })
    }

    pub fn fill(&self, ctx: &Context, value: f32) -> Result<()> {
        // SAFETY: backend validates device buffer length.
        check(unsafe { ffi::bulletou_cuda_cpp_f32_fill(ctx.as_ptr(), self.raw.as_ptr(), value, self.len) })
    }

    pub fn copy_from(&self, ctx: &Context, src: &F32Buffer) -> Result<()> {
        if self.len != src.len {
            return Err(CudaCppError::message(format!(
                "f32 device copy length mismatch: dst={}, src={}",
                self.len, src.len
            )));
        }
        // SAFETY: both device buffers are owned wrappers; backend validates context, device, and length.
        check(unsafe {
            ffi::bulletou_cuda_cpp_f32_copy_device(ctx.as_ptr(), self.raw.as_ptr(), src.raw.as_ptr(), self.len)
        })
    }

    pub fn try_clone_device(&self, ctx: &Context) -> Result<F32Buffer> {
        let out = F32Buffer::new(ctx, self.len)?;
        out.copy_from(ctx, self)?;
        Ok(out)
    }

    fn as_ptr(&self) -> *mut ffi::BulletOuCudaCppF32Buffer {
        self.raw.as_ptr()
    }
}

impl Drop for F32Buffer {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is owned by this wrapper and should be destroyed once.
        let _ = unsafe { ffi::bulletou_cuda_cpp_f32_buffer_destroy(self.raw.as_ptr()) };
    }
}

impl I32Buffer {
    pub fn new(ctx: &Context, len: usize) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: `raw` is a valid out pointer and `ctx` is valid.
        check(unsafe { ffi::bulletou_cuda_cpp_i32_buffer_create(ctx.as_ptr(), len, &mut raw) })?;
        let raw = NonNull::new(raw).ok_or_else(|| CudaCppError::message("C++/CUDA i32_buffer_create returned null"))?;
        Ok(Self { raw, len })
    }

    pub fn from_host(ctx: &Context, values: &[i32]) -> Result<Self> {
        let buffer = Self::new(ctx, values.len())?;
        buffer.upload(ctx, values)?;
        Ok(buffer)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn upload(&self, ctx: &Context, values: &[i32]) -> Result<()> {
        if values.len() > self.len {
            return Err(CudaCppError::message(format!(
                "i32 upload length {} exceeds device buffer length {}",
                values.len(),
                self.len
            )));
        }
        // SAFETY: host slice is valid for `values.len()`; backend validates device buffer length.
        check(unsafe {
            ffi::bulletou_cuda_cpp_i32_upload(ctx.as_ptr(), self.raw.as_ptr(), values.as_ptr(), values.len())
        })
    }

    pub fn download(&self, ctx: &Context) -> Result<Vec<i32>> {
        let mut out = vec![0; self.len];
        self.download_prefix(ctx, &mut out)?;
        Ok(out)
    }

    pub fn download_prefix(&self, ctx: &Context, out: &mut [i32]) -> Result<()> {
        if out.len() > self.len {
            return Err(CudaCppError::message(format!(
                "i32 download length {} exceeds device buffer length {}",
                out.len(),
                self.len
            )));
        }
        // SAFETY: host slice is valid for `out.len()`; backend validates device buffer length.
        check(unsafe {
            ffi::bulletou_cuda_cpp_i32_download(ctx.as_ptr(), self.raw.as_ptr(), out.as_mut_ptr(), out.len())
        })
    }

    pub fn copy_from(&self, ctx: &Context, src: &I32Buffer) -> Result<()> {
        if self.len != src.len {
            return Err(CudaCppError::message(format!(
                "i32 device copy length mismatch: dst={}, src={}",
                self.len, src.len
            )));
        }
        // SAFETY: both device buffers are owned wrappers; backend validates context, device, and length.
        check(unsafe {
            ffi::bulletou_cuda_cpp_i32_copy_device(ctx.as_ptr(), self.raw.as_ptr(), src.raw.as_ptr(), self.len)
        })
    }

    pub fn try_clone_device(&self, ctx: &Context) -> Result<I32Buffer> {
        let out = I32Buffer::new(ctx, self.len)?;
        out.copy_from(ctx, self)?;
        Ok(out)
    }

    fn as_ptr(&self) -> *mut ffi::BulletOuCudaCppI32Buffer {
        self.raw.as_ptr()
    }
}

impl Drop for I32Buffer {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is owned by this wrapper and should be destroyed once.
        let _ = unsafe { ffi::bulletou_cuda_cpp_i32_buffer_destroy(self.raw.as_ptr()) };
    }
}

/// Quantized integer tensors for FT8 validation, in engine row order.
pub struct SfnnFt8ExactWeights {
    pub inputs: usize, pub ft: usize, pub hidden: usize, pub l2: usize, pub stacks: usize,
    pub l1pad: usize, pub l2pad: usize, pub l3pad: usize, pub skip: bool,
    pub l0w: Vec<i16>, pub l0b: Vec<i16>, pub l1w: Vec<i8>, pub l1b: Vec<i32>,
    pub l2w: Vec<i8>, pub l2b: Vec<i32>, pub l3w: Vec<i8>, pub l3b: Vec<i32>,
}

/// Whole-validation counts: FT shared by views; dense counts are bucket-major,
/// with a position count followed by L1, L1-square and L2 unit counts.
pub struct SfnnFt8Saturation {
    pub ft: Vec<u64>,
    pub dense: Vec<u64>,
}

/// Execute exact FT8 integer inference; outputs are engine raw integer scores.
pub fn sfnn_ft8_exact_validation(ctx: &Context, weights: &SfnnFt8ExactWeights,
    stm: &[i32], nstm: &[i32], buckets: &[i32], active: usize, chunk_size: usize) -> Result<Vec<i32>> {
    Ok(sfnn_ft8_exact_validation_inner(ctx, weights, stm, nstm, buckets, active, chunk_size, false)?.0)
}

/// Exact scores and FT upper-clamp hits per original FT unit, across both perspectives.
pub fn sfnn_ft8_exact_validation_with_saturation(ctx: &Context, weights: &SfnnFt8ExactWeights,
    stm: &[i32], nstm: &[i32], buckets: &[i32], active: usize, chunk_size: usize) -> Result<(Vec<i32>, SfnnFt8Saturation)> {
    sfnn_ft8_exact_validation_inner(ctx, weights, stm, nstm, buckets, active, chunk_size, true)
}

fn sfnn_ft8_exact_validation_inner(ctx: &Context, weights: &SfnnFt8ExactWeights,
    stm: &[i32], nstm: &[i32], buckets: &[i32], active: usize, chunk_size: usize,
    collect_saturation: bool) -> Result<(Vec<i32>, SfnnFt8Saturation)> {
    let w = weights;
    let batch = buckets.len();
    let dense_len = w.hidden.checked_mul(2).and_then(|x| x.checked_add(w.l2))
        .and_then(|x| x.checked_add(1)).and_then(|x| x.checked_mul(w.stacks))
        .ok_or_else(|| CudaCppError::message("FT8 saturation shape overflow"))?;
    let expected = w.hidden.checked_add(usize::from(w.skip)).and_then(|l1out| Some((
        w.inputs.checked_mul(w.ft)?, w.stacks.checked_mul(l1out)?.checked_mul(w.l1pad)?,
        w.stacks.checked_mul(l1out)?, w.stacks.checked_mul(w.l2)?.checked_mul(w.l2pad)?,
        w.stacks.checked_mul(w.l2)?, w.stacks.checked_mul(w.l3pad)?,
        batch.min(chunk_size).checked_mul(active)?, batch.min(chunk_size).checked_mul(w.ft)?,
        batch.min(chunk_size).checked_mul(l1out)?, batch.min(chunk_size).checked_mul(w.l2)?,
    )));
    let Some((l0_len,l1_len,l1b_len,l2_len,l2b_len,l3_len,_,_,_,_)) = expected else {
        return Err(CudaCppError::message("FT8 exact validation shape overflow"));
    };
    if active == 0 || chunk_size == 0 || stm.len() != batch.saturating_mul(active) || nstm.len() != stm.len()
        || w.inputs == 0 || w.ft == 0 || w.ft % 2 != 0 || w.hidden == 0 || w.l2 == 0 || w.stacks == 0
        || w.l1pad < w.ft || w.l2pad < w.hidden.saturating_mul(2) || w.l3pad < w.l2
        || w.l0w.len() != l0_len || w.l0b.len() != w.ft || w.l1w.len() != l1_len || w.l1b.len() != l1b_len
        || w.l2w.len() != l2_len || w.l2b.len() != l2b_len || w.l3w.len() != l3_len || w.l3b.len() != w.stacks
        || buckets.iter().any(|&x| x < 0 || x as usize >= w.stacks)
        || stm.iter().chain(nstm).any(|&x| x >= 0 && x as usize >= w.inputs) {
        return Err(CudaCppError::message("invalid FT8 exact validation batch or shape"));
    }
    let checked = |values: &[i32]| I32Buffer::from_host(ctx, values);
    let to_i16 = |v: &[i16]| v.iter().map(|&x| i32::from(x)).collect::<Vec<_>>();
    let to_i8 = |v: &[i8]| v.iter().map(|&x| i32::from(x)).collect::<Vec<_>>();
    let l0w = checked(&to_i16(&w.l0w))?; let l0b = checked(&to_i16(&w.l0b))?;
    let l1w = checked(&to_i8(&w.l1w))?; let l1b = checked(&w.l1b)?;
    let l2w = checked(&to_i8(&w.l2w))?; let l2b = checked(&w.l2b)?;
    let l3w = checked(&to_i8(&w.l3w))?; let l3b = checked(&w.l3b)?;
    let cap = batch.min(chunk_size);
    if cap == 0 { return Ok((Vec::new(), SfnnFt8Saturation { ft: vec![0; w.ft], dense: vec![0; dense_len] })); }
    let stm_d = I32Buffer::new(ctx, cap * active)?; let nstm_d = I32Buffer::new(ctx, cap * active)?;
    let buckets_d = I32Buffer::new(ctx, cap)?;
    let ft_d = I32Buffer::new(ctx, cap * w.ft)?;
    let l1_d = I32Buffer::new(ctx, cap * (w.hidden + usize::from(w.skip)))?;
    let l2_d = I32Buffer::new(ctx, cap * w.l2)?; let out_d = I32Buffer::new(ctx, cap)?;
    let flags_d = collect_saturation.then(|| I32Buffer::new(ctx, cap * w.ft)).transpose()?;
    let counts_d = collect_saturation.then(|| I32Buffer::new(ctx, w.ft)).transpose()?;
    let dense_d = collect_saturation.then(|| I32Buffer::new(ctx, dense_len)).transpose()?;
    let mut counts = SfnnFt8Saturation { ft: vec![0; w.ft], dense: vec![0; dense_len] };
    let mut chunk_counts = vec![0i32; w.ft];
    let mut chunk_dense = vec![0i32; dense_len];
    let mut out = vec![0; batch];
    for start in (0..batch).step_by(cap) {
        let n = cap.min(batch - start);
        stm_d.upload(ctx, &stm[start * active..(start + n) * active])?;
        nstm_d.upload(ctx, &nstm[start * active..(start + n) * active])?;
        buckets_d.upload(ctx, &buckets[start..start + n])?;
        check(unsafe { ffi::bulletou_sfnn_ft8_exact_validation(ctx.as_ptr(), stm_d.as_ptr(), nstm_d.as_ptr(),
            buckets_d.as_ptr(), l0w.as_ptr(), l0b.as_ptr(), l1w.as_ptr(), l1b.as_ptr(), l2w.as_ptr(), l2b.as_ptr(),
            l3w.as_ptr(), l3b.as_ptr(), ft_d.as_ptr(), l1_d.as_ptr(), l2_d.as_ptr(), out_d.as_ptr(),
            flags_d.as_ref().map_or(std::ptr::null_mut(), |x| x.as_ptr()),
            counts_d.as_ref().map_or(std::ptr::null_mut(), |x| x.as_ptr()),
            dense_d.as_ref().map_or(std::ptr::null_mut(), |x| x.as_ptr()),
            n, active, w.inputs, w.ft, w.hidden, w.l2, w.stacks, w.l1pad, w.l2pad, w.l3pad, i32::from(w.skip)) })?;
        out_d.download_prefix(ctx, &mut out[start..start + n])?;
        if let Some(device_counts) = &counts_d {
            device_counts.download_prefix(ctx, &mut chunk_counts)?;
            for (total, &value) in counts.ft.iter_mut().zip(&chunk_counts) {
                *total += u64::try_from(value).map_err(|_| CudaCppError::message("negative FT8 saturation count"))?;
            }
        }
        if let Some(device_counts) = &dense_d {
            device_counts.download_prefix(ctx, &mut chunk_dense)?;
            for (total, &value) in counts.dense.iter_mut().zip(&chunk_dense) {
                *total += u64::try_from(value).map_err(|_| CudaCppError::message("negative FT8 dense saturation count"))?;
            }
        }
    }
    Ok((out, counts))
}

pub fn device_name(device: i32) -> Result<String> {
    let mut bytes = vec![0i8; 256];
    // SAFETY: `bytes` is a valid writable C buffer.
    check(unsafe { ffi::bulletou_cuda_cpp_device_name(device, bytes.as_mut_ptr(), bytes.len()) })?;
    // SAFETY: backend returns a nul-terminated string on success.
    Ok(unsafe { CStr::from_ptr(bytes.as_ptr()) }.to_string_lossy().into_owned())
}

pub fn axpy_host(device: i32, a: f32, x: &[f32], y: &[f32]) -> Result<Vec<f32>> {
    if x.len() != y.len() {
        return Err(CudaCppError::message(format!("axpy length mismatch: x={} y={}", x.len(), y.len())));
    }
    let mut out = vec![0.0; x.len()];
    // SAFETY: all slices have identical length and valid pointers for `len` elements.
    check(unsafe { ffi::bulletou_cuda_cpp_axpy_host(device, x.len(), a, x.as_ptr(), y.as_ptr(), out.as_mut_ptr()) })?;
    Ok(out)
}

pub fn axpy_device(ctx: &Context, len: usize, a: f32, x: &F32Buffer, y: &F32Buffer, out: &F32Buffer) -> Result<()> {
    // SAFETY: backend validates buffer lengths and device ownership.
    check(unsafe { ffi::bulletou_cuda_cpp_axpy_device(ctx.as_ptr(), len, a, x.as_ptr(), y.as_ptr(), out.as_ptr()) })
}

fn scale_axis_rows_f32_device(
    ctx: &Context,
    values: &F32Buffer,
    row_scales: &F32Buffer,
    row_count: usize,
    row_len: usize,
) -> Result<()> {
    if row_len == 0 {
        return Err(CudaCppError::message("axis row scaling row_len must be greater than zero"));
    }
    let expected =
        row_count.checked_mul(row_len).ok_or_else(|| CudaCppError::message("axis row scaling length overflow"))?;
    if values.len() != expected {
        return Err(CudaCppError::message(format!(
            "axis row scaling value length mismatch: values={}, expected {expected} ({row_count} x {row_len})",
            values.len()
        )));
    }
    expect_len("axis row scaling factors", row_count, row_scales.len())?;
    // SAFETY: backend validates buffer lengths and device ownership.
    check(unsafe {
        ffi::bulletou_cuda_cpp_scale_axis_rows_f32_device(
            ctx.as_ptr(),
            values.as_ptr(),
            values.len(),
            row_scales.as_ptr(),
            row_count,
            row_len,
        )
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NnueForwardShape {
    pub input_size: usize,
    pub l1: usize,
    pub l2: usize,
    pub l3: usize,
}

pub const NNUE_HALFKP_256X2_32_32: NnueForwardShape = NnueForwardShape { input_size: 125_388, l1: 256, l2: 32, l3: 32 };

pub fn nnue_l0w_len(shape: NnueForwardShape) -> Result<usize> {
    checked_product("l0w", &[shape.input_size, shape.l1])
}

fn nnue_l0w_len_saturating(shape: NnueForwardShape) -> usize {
    shape.input_size.saturating_mul(shape.l1)
}

#[derive(Debug, Clone, Copy)]
pub struct NnueForwardHostBatch<'a> {
    pub stm_indices: &'a [i32],
    pub nstm_indices: &'a [i32],
    pub batch_size: usize,
    pub max_active: usize,
}

impl NnueForwardHostBatch<'_> {
    pub fn validate(self) -> Result<()> {
        if self.batch_size == 0 {
            return Err(CudaCppError::message("NNUE batch_size must be greater than zero"));
        }
        if self.max_active == 0 {
            return Err(CudaCppError::message("NNUE max_active must be greater than zero"));
        }
        let sparse_len = self
            .batch_size
            .checked_mul(self.max_active)
            .ok_or_else(|| CudaCppError::message("NNUE sparse batch length overflow"))?;
        expect_len("stm_indices", sparse_len, self.stm_indices.len())?;
        expect_len("nstm_indices", sparse_len, self.nstm_indices.len())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct NnueForwardHostWeights<'a> {
    pub shape: NnueForwardShape,
    pub l0w: &'a [f32],
    pub l0b: &'a [f32],
    pub l1w: &'a [f32],
    pub l1b: &'a [f32],
    pub l2w: &'a [f32],
    pub l2b: &'a [f32],
    pub outw: &'a [f32],
    pub outb: &'a [f32],
}

impl NnueForwardHostWeights<'_> {
    pub fn validate(self) -> Result<()> {
        let shape = self.shape;
        validate_nnue_shape(shape)?;
        expect_len("l0w", nnue_l0w_len(shape)?, self.l0w.len())?;
        expect_len("l0b", shape.l1, self.l0b.len())?;
        expect_len("l1w", checked_product("l1w", &[shape.l1, 2, shape.l2])?, self.l1w.len())?;
        expect_len("l1b", shape.l2, self.l1b.len())?;
        expect_len("l2w", checked_product("l2w", &[shape.l2, shape.l3])?, self.l2w.len())?;
        expect_len("l2b", shape.l3, self.l2b.len())?;
        expect_len("outw", shape.l3, self.outw.len())?;
        expect_len("outb", 1, self.outb.len())
    }
}

#[derive(Debug)]
pub struct NnueForwardDeviceBatch {
    pub batch_size: usize,
    pub max_active: usize,
    pub stm_indices: I32Buffer,
    pub nstm_indices: I32Buffer,
}

impl NnueForwardDeviceBatch {
    pub fn from_host(ctx: &Context, batch: NnueForwardHostBatch<'_>) -> Result<Self> {
        batch.validate()?;
        Ok(Self {
            batch_size: batch.batch_size,
            max_active: batch.max_active,
            stm_indices: I32Buffer::from_host(ctx, batch.stm_indices)?,
            nstm_indices: I32Buffer::from_host(ctx, batch.nstm_indices)?,
        })
    }

    fn validate(&self) -> Result<()> {
        let sparse_len = self
            .batch_size
            .checked_mul(self.max_active)
            .ok_or_else(|| CudaCppError::message("NNUE sparse batch length overflow"))?;
        expect_len("device stm_indices", sparse_len, self.stm_indices.len())?;
        expect_len("device nstm_indices", sparse_len, self.nstm_indices.len())
    }
}

#[derive(Debug)]
pub struct NnueForwardDeviceWeights {
    pub shape: NnueForwardShape,
    pub l0w: F32Buffer,
    pub l0b: F32Buffer,
    pub l1w: F32Buffer,
    pub l1b: F32Buffer,
    pub l2w: F32Buffer,
    pub l2b: F32Buffer,
    pub outw: F32Buffer,
    pub outb: F32Buffer,
}

impl NnueForwardDeviceWeights {
    pub fn from_host(ctx: &Context, weights: NnueForwardHostWeights<'_>) -> Result<Self> {
        weights.validate()?;
        Ok(Self {
            shape: weights.shape,
            l0w: F32Buffer::from_host(ctx, weights.l0w)?,
            l0b: F32Buffer::from_host(ctx, weights.l0b)?,
            l1w: F32Buffer::from_host(ctx, weights.l1w)?,
            l1b: F32Buffer::from_host(ctx, weights.l1b)?,
            l2w: F32Buffer::from_host(ctx, weights.l2w)?,
            l2b: F32Buffer::from_host(ctx, weights.l2b)?,
            outw: F32Buffer::from_host(ctx, weights.outw)?,
            outb: F32Buffer::from_host(ctx, weights.outb)?,
        })
    }

    fn validate(&self) -> Result<()> {
        let shape = self.shape;
        validate_nnue_shape(shape)?;
        expect_len("device l0w", nnue_l0w_len(shape)?, self.l0w.len())?;
        expect_len("device l0b", shape.l1, self.l0b.len())?;
        expect_len("device l1w", checked_product("l1w", &[shape.l1, 2, shape.l2])?, self.l1w.len())?;
        expect_len("device l1b", shape.l2, self.l1b.len())?;
        expect_len("device l2w", checked_product("l2w", &[shape.l2, shape.l3])?, self.l2w.len())?;
        expect_len("device l2b", shape.l3, self.l2b.len())?;
        expect_len("device outw", shape.l3, self.outw.len())?;
        expect_len("device outb", 1, self.outb.len())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NnueForwardWorkspaceLayout {
    pub shape: NnueForwardShape,
    pub batch_size: usize,
}

impl NnueForwardWorkspaceLayout {
    pub fn new(shape: NnueForwardShape, batch_size: usize) -> Self {
        Self { shape, batch_size }
    }

    pub fn l0_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.l1)
    }

    pub fn combined_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.l1).saturating_mul(2)
    }

    pub fn hidden1_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.l2)
    }

    pub fn hidden2_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.l3)
    }

    pub fn output_len(self) -> usize {
        self.batch_size
    }

    fn validate(self) -> Result<()> {
        validate_nnue_shape(self.shape)?;
        if self.batch_size == 0 {
            Err(CudaCppError::message("NNUE workspace batch_size must be greater than zero"))
        } else {
            Ok(())
        }
    }
}

#[derive(Debug)]
pub struct NnueForwardWorkspace {
    pub layout: NnueForwardWorkspaceLayout,
    pub stm_l0: F32Buffer,
    pub nstm_l0: F32Buffer,
    pub combined: F32Buffer,
    pub hidden1: F32Buffer,
    pub hidden2: F32Buffer,
    pub output: F32Buffer,
}

impl NnueForwardWorkspace {
    pub fn new(ctx: &Context, layout: NnueForwardWorkspaceLayout) -> Result<Self> {
        layout.validate()?;
        Ok(Self {
            layout,
            stm_l0: F32Buffer::new(ctx, layout.l0_len())?,
            nstm_l0: F32Buffer::new(ctx, layout.l0_len())?,
            combined: F32Buffer::new(ctx, layout.combined_len())?,
            hidden1: F32Buffer::new(ctx, layout.hidden1_len())?,
            hidden2: F32Buffer::new(ctx, layout.hidden2_len())?,
            output: F32Buffer::new(ctx, layout.output_len())?,
        })
    }

    fn validate(&self) -> Result<()> {
        self.layout.validate()?;
        expect_len("workspace stm_l0", self.layout.l0_len(), self.stm_l0.len())?;
        expect_len("workspace nstm_l0", self.layout.l0_len(), self.nstm_l0.len())?;
        expect_len("workspace combined", self.layout.combined_len(), self.combined.len())?;
        expect_len("workspace hidden1", self.layout.hidden1_len(), self.hidden1.len())?;
        expect_len("workspace hidden2", self.layout.hidden2_len(), self.hidden2.len())?;
        expect_len("workspace output", self.layout.output_len(), self.output.len())
    }

    pub fn download_output(&self, ctx: &Context) -> Result<Vec<f32>> {
        self.output.download(ctx)
    }
}

pub fn nnue_forward_host(
    device: i32,
    batch: NnueForwardHostBatch<'_>,
    weights: NnueForwardHostWeights<'_>,
) -> Result<Vec<f32>> {
    batch.validate()?;
    weights.validate()?;
    let mut out = vec![0.0; batch.batch_size];
    let shape = weights.shape;
    // SAFETY: all slices have been length-validated against the shape and batch layout.
    check(unsafe {
        ffi::bulletou_cuda_cpp_nnue_forward_host(
            device,
            shape.input_size,
            shape.l1,
            shape.l2,
            shape.l3,
            batch.batch_size,
            batch.max_active,
            batch.stm_indices.as_ptr(),
            batch.nstm_indices.as_ptr(),
            weights.l0w.as_ptr(),
            weights.l0b.as_ptr(),
            weights.l1w.as_ptr(),
            weights.l1b.as_ptr(),
            weights.l2w.as_ptr(),
            weights.l2b.as_ptr(),
            weights.outw.as_ptr(),
            weights.outb.as_ptr(),
            out.as_mut_ptr(),
        )
    })?;
    Ok(out)
}

pub fn nnue_forward_device(
    ctx: &Context,
    batch: &NnueForwardDeviceBatch,
    weights: &NnueForwardDeviceWeights,
    workspace: &NnueForwardWorkspace,
) -> Result<()> {
    batch.validate()?;
    weights.validate()?;
    workspace.validate()?;
    if workspace.layout.batch_size != batch.batch_size {
        return Err(CudaCppError::message(format!(
            "NNUE workspace batch mismatch: workspace={} batch={}",
            workspace.layout.batch_size, batch.batch_size
        )));
    }
    if workspace.layout.shape != weights.shape {
        return Err(CudaCppError::message(format!(
            "NNUE workspace shape mismatch: workspace={:?} weights={:?}",
            workspace.layout.shape, weights.shape
        )));
    }
    let shape = weights.shape;
    // SAFETY: all device buffers have been length-validated; backend validates device ownership.
    check(unsafe {
        ffi::bulletou_cuda_cpp_nnue_forward_device(
            ctx.as_ptr(),
            shape.input_size,
            shape.l1,
            shape.l2,
            shape.l3,
            batch.batch_size,
            batch.max_active,
            batch.stm_indices.as_ptr(),
            batch.nstm_indices.as_ptr(),
            weights.l0w.as_ptr(),
            weights.l0b.as_ptr(),
            weights.l1w.as_ptr(),
            weights.l1b.as_ptr(),
            weights.l2w.as_ptr(),
            weights.l2b.as_ptr(),
            weights.outw.as_ptr(),
            weights.outb.as_ptr(),
            workspace.stm_l0.as_ptr(),
            workspace.nstm_l0.as_ptr(),
            workspace.combined.as_ptr(),
            workspace.hidden1.as_ptr(),
            workspace.hidden2.as_ptr(),
            workspace.output.as_ptr(),
        )
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SfnnForwardShape {
    pub input_size: usize,
    pub ft_size: usize,
    pub l1_hidden: usize,
    /// Whether the first SFNN affine layer has one extra linear output that is
    /// added directly to the final scalar output. BulletOu architecture names
    /// derive this automatically: H1=7/15/31/... uses the skip connection,
    /// while H1=8/16/32/... does not.
    pub l1_skip: bool,
    pub l2_size: usize,
    pub num_stacks: usize,
    /// `1` means normal dense stacked L1 unless the common+shard fields
    /// below are non-zero. Values greater than one mean grouped L1:
    /// `ft_size / l1_group_count` inputs connect to
    /// `l1_out / l1_group_count` outputs in each group.
    ///
    /// For common+shard L1 this is the shard group count: each output
    /// group sees the common prefix plus its own shard.
    pub l1_group_count: usize,
    /// Common input prefix size for common+shard SFNN L1. This may be `0`
    /// for pure grouped L1 expressed as `c0_sMxG`.
    pub l1_common_size: usize,
    /// Per-shard input size for common+shard SFNN L1. `0` disables
    /// common+shard mode unless `l1_common_size` is also non-zero, which is
    /// rejected as an invalid partial common+shard shape.
    pub l1_shard_size: usize,
    /// Per-axis factorizer dimension for king-bucketed LayerStacks. A value of
    /// 29 means buckets can be decomposed as `king_friend * 29 + king_enemy`.
    /// `0` means there is no king axis.
    pub factorizer_king_axis_dim: usize,
    /// Per-axis factorizer dimension for hand-bucketed LayerStacks. A value of
    /// 32 means buckets can be decomposed as `hand_stm * 32 + hand_non_stm`.
    /// `0` means there is no hand axis.
    pub factorizer_hand_axis_dim: usize,
    /// Add one factorizer component for each progress bucket.
    pub factorizer_progress_axis: bool,
    /// Add one factorizer component for each king-bucket x hand-bucket pair.
    pub factorizer_king_hand_pair: bool,
    /// Add one factorizer component for each king-bucket x progress-bucket pair.
    pub factorizer_king_progress_pair: bool,
    /// Add one factorizer component for each hand-bucket x progress-bucket pair.
    pub factorizer_hand_progress_pair: bool,
}

impl SfnnForwardShape {
    pub fn has_l1_skip(self) -> bool {
        self.l1_skip
    }

    pub fn l1_out(self) -> usize {
        self.l1_hidden + usize::from(self.l1_skip)
    }

    pub fn l2_in(self) -> usize {
        self.l1_hidden * 2
    }

    pub fn pairwise_size(self) -> usize {
        self.ft_size / 2
    }

    pub fn l1_group_count(self) -> usize {
        self.l1_group_count
    }

    pub fn has_grouped_l1(self) -> bool {
        self.l1_group_count > 1 && !self.has_common_shard_l1()
    }

    pub fn has_common_shard_l1(self) -> bool {
        self.l1_common_size != 0 || self.l1_shard_size != 0
    }

    pub fn has_compact_l1(self) -> bool {
        self.has_grouped_l1() || self.has_common_shard_l1()
    }

    pub fn l1_group_input(self) -> usize {
        self.ft_size / self.l1_group_count
    }

    pub fn l1_group_output(self) -> usize {
        self.l1_out() / self.l1_group_count
    }

    pub fn l1_common_shard_input(self) -> usize {
        self.l1_common_size + self.l1_shard_size
    }

    pub fn l1w_len(self) -> Result<usize> {
        if self.has_common_shard_l1() {
            if self.l1_group_count == 0
                || self.l1_shard_size == 0
                || self.l1_common_size + self.l1_shard_size * self.l1_group_count != self.ft_size
                || self.l1_out() % self.l1_group_count != 0
            {
                return Err(CudaCppError::message(format!(
                    "SFNN common+shard L1 shape dimensions are invalid: {self:?}"
                )));
            }
            checked_product("sfnn common+shard l1w", &[self.num_stacks, self.l1_out(), self.l1_common_shard_input()])
        } else if self.has_grouped_l1() {
            if self.l1_group_count == 0
                || self.ft_size % self.l1_group_count != 0
                || self.l1_out() % self.l1_group_count != 0
            {
                return Err(CudaCppError::message(format!("SFNN grouped-L1 shape dimensions are invalid: {self:?}")));
            }
            checked_product(
                "sfnn grouped l1w",
                &[self.num_stacks, self.l1_group_count, self.l1_group_output(), self.l1_group_input()],
            )
        } else {
            checked_product("sfnn l1w", &[self.num_stacks, self.l1_out(), self.ft_size])
        }
    }

    pub fn l1w_len_saturating(self) -> usize {
        if self.has_common_shard_l1() {
            self.num_stacks.saturating_mul(self.l1_out()).saturating_mul(self.l1_common_shard_input())
        } else if self.has_grouped_l1() {
            self.num_stacks
                .saturating_mul(self.l1_group_count)
                .saturating_mul(self.l1_group_output())
                .saturating_mul(self.l1_group_input())
        } else {
            self.num_stacks.saturating_mul(self.l1_out()).saturating_mul(self.ft_size)
        }
    }

    pub fn factorizer_axis_count(self) -> usize {
        self.factorizer_base_axis_count()
            .saturating_add(self.factorizer_pair_count())
            .saturating_add(self.factorizer_progress_axis_count())
    }

    pub fn factorizer_base_axis_count(self) -> usize {
        self.factorizer_king_axis_dim.saturating_mul(2).saturating_add(self.factorizer_hand_axis_dim.saturating_mul(2))
    }

    pub fn factorizer_king_bucket_count(self) -> usize {
        if self.factorizer_king_axis_dim == 0 {
            1
        } else {
            self.factorizer_king_axis_dim.saturating_mul(self.factorizer_king_axis_dim)
        }
    }

    pub fn factorizer_hand_bucket_count(self) -> usize {
        if self.factorizer_hand_axis_dim == 0 {
            1
        } else {
            self.factorizer_hand_axis_dim.saturating_mul(self.factorizer_hand_axis_dim)
        }
    }

    pub fn factorizer_stack_count(self) -> usize {
        self.factorizer_king_bucket_count().saturating_mul(self.factorizer_hand_bucket_count())
    }

    pub fn factorizer_progress_multiplier(self) -> usize {
        let factorizer_stack_count = self.factorizer_stack_count();
        if factorizer_stack_count == 0 || self.num_stacks % factorizer_stack_count != 0 {
            1
        } else {
            self.num_stacks / factorizer_stack_count
        }
    }

    pub fn factorizer_king_hand_pair_count(self) -> usize {
        if self.factorizer_king_hand_pair {
            self.factorizer_king_bucket_count().saturating_mul(self.factorizer_hand_bucket_count())
        } else {
            0
        }
    }

    pub fn factorizer_king_progress_pair_count(self) -> usize {
        if self.factorizer_king_progress_pair {
            self.factorizer_king_bucket_count().saturating_mul(self.factorizer_progress_multiplier())
        } else {
            0
        }
    }

    pub fn factorizer_hand_progress_pair_count(self) -> usize {
        if self.factorizer_hand_progress_pair {
            self.factorizer_hand_bucket_count().saturating_mul(self.factorizer_progress_multiplier())
        } else {
            0
        }
    }

    pub fn factorizer_pair_count(self) -> usize {
        self.factorizer_king_hand_pair_count()
            .saturating_add(self.factorizer_king_progress_pair_count())
            .saturating_add(self.factorizer_hand_progress_pair_count())
    }

    pub fn factorizer_progress_axis_count(self) -> usize {
        if self.factorizer_progress_axis { self.factorizer_progress_multiplier() } else { 0 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SfnnFactorizerActive {
    pub shared: bool,
    pub king_axis: bool,
    pub hand_axis: bool,
    pub progress_axis: bool,
    pub king_hand_pair: bool,
    pub king_progress_pair: bool,
    pub hand_progress_pair: bool,
}

impl SfnnFactorizerActive {
    pub const NONE: Self = Self {
        shared: false,
        king_axis: false,
        hand_axis: false,
        progress_axis: false,
        king_hand_pair: false,
        king_progress_pair: false,
        hand_progress_pair: false,
    };
    pub const SHARED: Self = Self { shared: true, ..Self::NONE };

    pub fn any(self) -> bool {
        self.shared
            || self.king_axis
            || self.hand_axis
            || self.progress_axis
            || self.king_hand_pair
            || self.king_progress_pair
            || self.hand_progress_pair
    }

    pub fn any_axis(self) -> bool {
        self.king_axis
            || self.hand_axis
            || self.progress_axis
            || self.king_hand_pair
            || self.king_progress_pair
            || self.hand_progress_pair
    }

    pub fn active_axis_count(self, shape: SfnnForwardShape) -> usize {
        let king = if self.king_axis { shape.factorizer_king_axis_dim.saturating_mul(2) } else { 0 };
        let hand = if self.hand_axis { shape.factorizer_hand_axis_dim.saturating_mul(2) } else { 0 };
        let king_hand = if self.king_hand_pair {
            shape.factorizer_king_bucket_count().saturating_mul(shape.factorizer_hand_bucket_count())
        } else {
            0
        };
        let king_progress = if self.king_progress_pair {
            shape.factorizer_king_bucket_count().saturating_mul(shape.factorizer_progress_multiplier())
        } else {
            0
        };
        let hand_progress = if self.hand_progress_pair {
            shape.factorizer_hand_bucket_count().saturating_mul(shape.factorizer_progress_multiplier())
        } else {
            0
        };
        let progress = if self.progress_axis { shape.factorizer_progress_axis_count() } else { 0 };
        king.saturating_add(hand)
            .saturating_add(king_hand)
            .saturating_add(king_progress)
            .saturating_add(hand_progress)
            .saturating_add(progress)
    }

    fn from_available(weights: &SfnnForwardDeviceWeights) -> Self {
        Self {
            shared: weights.l2fw.is_some() || weights.l3fw.is_some() || weights.l1fw.is_some(),
            king_axis: weights.shape.factorizer_king_axis_dim > 0
                && (weights.l2axw.is_some() || weights.l3axw.is_some() || weights.l1axw.is_some()),
            hand_axis: weights.shape.factorizer_hand_axis_dim > 0
                && (weights.l2axw.is_some() || weights.l3axw.is_some() || weights.l1axw.is_some()),
            progress_axis: weights.shape.factorizer_progress_axis
                && (weights.l2axw.is_some() || weights.l3axw.is_some() || weights.l1axw.is_some()),
            king_hand_pair: weights.shape.factorizer_king_hand_pair
                && (weights.l2axw.is_some() || weights.l3axw.is_some() || weights.l1axw.is_some()),
            king_progress_pair: weights.shape.factorizer_king_progress_pair
                && (weights.l2axw.is_some() || weights.l3axw.is_some() || weights.l1axw.is_some()),
            hand_progress_pair: weights.shape.factorizer_hand_progress_pair
                && (weights.l2axw.is_some() || weights.l3axw.is_some() || weights.l1axw.is_some()),
        }
    }

    fn from_host(weights: SfnnForwardHostWeights<'_>) -> Self {
        Self {
            shared: weights.l2fw.is_some() || weights.l3fw.is_some() || weights.l1fw.is_some(),
            king_axis: weights.shape.factorizer_king_axis_dim > 0
                && (weights.l2axw.is_some() || weights.l3axw.is_some() || weights.l1axw.is_some()),
            hand_axis: weights.shape.factorizer_hand_axis_dim > 0
                && (weights.l2axw.is_some() || weights.l3axw.is_some() || weights.l1axw.is_some()),
            progress_axis: weights.shape.factorizer_progress_axis
                && (weights.l2axw.is_some() || weights.l3axw.is_some() || weights.l1axw.is_some()),
            king_hand_pair: weights.shape.factorizer_king_hand_pair
                && (weights.l2axw.is_some() || weights.l3axw.is_some() || weights.l1axw.is_some()),
            king_progress_pair: weights.shape.factorizer_king_progress_pair
                && (weights.l2axw.is_some() || weights.l3axw.is_some() || weights.l1axw.is_some()),
            hand_progress_pair: weights.shape.factorizer_hand_progress_pair
                && (weights.l2axw.is_some() || weights.l3axw.is_some() || weights.l1axw.is_some()),
        }
    }

    fn validate_for_shape(self, shape: SfnnForwardShape) -> Result<()> {
        // CUDA lays out later axis rows using the active pair flags.  Those
        // flags must match the allocation whenever any axis is in use.
        if self.any_axis()
            && (self.king_hand_pair != shape.factorizer_king_hand_pair
                || self.king_progress_pair != shape.factorizer_king_progress_pair
                || self.hand_progress_pair != shape.factorizer_hand_progress_pair)
        {
            return Err(CudaCppError::message(
                "SFNN active pair layout differs from the allocated layout; rebuild the factorizer layout before changing pair settings",
            ));
        }
        if self.king_axis && shape.factorizer_king_axis_dim == 0 {
            return Err(CudaCppError::message("SFNN king-axis factorizer is active but the shape has no king axis"));
        }
        if self.hand_axis && shape.factorizer_hand_axis_dim == 0 {
            return Err(CudaCppError::message("SFNN hand-axis factorizer is active but the shape has no hand axis"));
        }
        if self.progress_axis && (!shape.factorizer_progress_axis || shape.factorizer_progress_multiplier() <= 1) {
            return Err(CudaCppError::message(
                "SFNN progress-axis factorizer is active but the shape has no progress axis",
            ));
        }
        if self.king_hand_pair && !(shape.factorizer_king_axis_dim != 0 && shape.factorizer_hand_axis_dim != 0) {
            return Err(CudaCppError::message("SFNN king-hand pair factorizer requires both king and hand axes"));
        }
        if self.king_progress_pair
            && !(shape.factorizer_king_axis_dim != 0 && shape.factorizer_progress_multiplier() > 1)
        {
            return Err(CudaCppError::message("SFNN king-progress pair factorizer requires king and progress axes"));
        }
        if self.hand_progress_pair
            && !(shape.factorizer_hand_axis_dim != 0 && shape.factorizer_progress_multiplier() > 1)
        {
            return Err(CudaCppError::message("SFNN hand-progress pair factorizer requires hand and progress axes"));
        }
        if self.any_axis() && shape.factorizer_axis_count() == 0 {
            return Err(CudaCppError::message("SFNN axis factorizer is active but the shape has no factorizer axes"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SfnnFactorizerAlpha {
    pub ft: f32,
    pub shared: f32,
    pub king_axis: f32,
    pub hand_axis: f32,
    pub progress_axis: f32,
    pub pair: f32,
}

impl SfnnFactorizerAlpha {
    pub const ONE: Self = Self { ft: 1.0, shared: 1.0, king_axis: 1.0, hand_axis: 1.0, progress_axis: 1.0, pair: 1.0 };
    const MAX: f32 = 100.0;

    fn validate(self) -> Result<()> {
        for (name, value) in [
            ("ft", self.ft),
            ("shared", self.shared),
            ("king-axis", self.king_axis),
            ("hand-axis", self.hand_axis),
            ("progress-axis", self.progress_axis),
            ("pair", self.pair),
        ] {
            if !(value.is_finite() && (0.0..=Self::MAX).contains(&value)) {
                return Err(CudaCppError::message(format!(
                    "SFNN factorizer alpha for {name} must be finite and in [0, {}]",
                    Self::MAX
                )));
            }
        }
        Ok(())
    }
}

pub fn shared_rebase_ratio(old: f32, new: f32) -> Result<f32> {
    if !old.is_finite() || !new.is_finite() || !(0.0..=100.0).contains(&old) || !(0.0..=100.0).contains(&new) {
        return Err(CudaCppError::message("shared rebase coefficients must be finite and in [0, 100]"));
    }
    if old == new {
        return Ok(1.0);
    }
    let ratio = if new == 0.0 { 0.0 } else { old / new };
    if !ratio.is_finite()
        || (old > 0.0
            && new > 0.0
            && (ratio == 0.0
                || !(ratio * ratio).is_finite()
                || !(1.0 / ratio).is_finite()
                || !(1.0 / (ratio * ratio)).is_finite()))
    {
        return Err(CudaCppError::message("shared rebase ratio is not representable; no clipping is performed"));
    }
    Ok(ratio)
}

fn rebase_shared_device(
    ctx: &Context,
    base: &F32Buffer,
    base_state: &RangerParamState,
    shared: &F32Buffer,
    shared_state: &RangerParamState,
    gates: Option<&F32Buffer>,
    base_count: usize,
    shared_count: usize,
    shared_offset: usize,
    input_dim: usize,
    output_dim: usize,
    old: f32,
    new: f32,
) -> Result<()> {
    shared_rebase_ratio(old, new)?;
    if old == new {
        return Ok(());
    }
    // SAFETY: runner validates ownership/shapes; backend validates all lengths.
    check(unsafe {
        ffi::bulletou_cuda_cpp_rebase_shared_device(
            ctx.as_ptr(),
            base.as_ptr(),
            base_state.slow_params.as_ptr(),
            base_state.momentum.as_ptr(),
            base_state.velocity.as_ptr(),
            shared.as_ptr(),
            shared_state.slow_params.as_ptr(),
            shared_state.momentum.as_ptr(),
            shared_state.velocity.as_ptr(),
            gates.map_or(std::ptr::null_mut(), F32Buffer::as_ptr),
            base_count,
            shared_count,
            shared_offset,
            input_dim,
            output_dim,
            old,
            new,
        )
    })
}

#[derive(Debug, Clone, Copy)]
pub struct SfnnForwardHostBatch<'a> {
    pub stm_indices: &'a [i32],
    pub nstm_indices: &'a [i32],
    pub buckets: &'a [i32],
    pub batch_size: usize,
    pub max_active: usize,
}

impl SfnnForwardHostBatch<'_> {
    pub fn validate(self) -> Result<()> {
        if self.batch_size == 0 {
            return Err(CudaCppError::message("SFNN batch_size must be greater than zero"));
        }
        if self.max_active == 0 {
            return Err(CudaCppError::message("SFNN max_active must be greater than zero"));
        }
        let sparse_len = self
            .batch_size
            .checked_mul(self.max_active)
            .ok_or_else(|| CudaCppError::message("SFNN sparse batch length overflow"))?;
        expect_len("sfnn stm_indices", sparse_len, self.stm_indices.len())?;
        expect_len("sfnn nstm_indices", sparse_len, self.nstm_indices.len())?;
        expect_len("sfnn buckets", self.batch_size, self.buckets.len())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SfnnForwardHostWeights<'a> {
    pub shape: SfnnForwardShape,
    pub l0w: &'a [f32],
    pub l0b: &'a [f32],
    pub l1w: &'a [f32],
    pub l1b: &'a [f32],
    pub l1fw: Option<&'a [f32]>,
    pub l1fb: Option<&'a [f32]>,
    pub l1axw: Option<&'a [f32]>,
    pub l1axb: Option<&'a [f32]>,
    pub l2w: &'a [f32],
    pub l2b: &'a [f32],
    pub l2fw: Option<&'a [f32]>,
    pub l2fb: Option<&'a [f32]>,
    pub l2axw: Option<&'a [f32]>,
    pub l2axb: Option<&'a [f32]>,
    pub l3w: &'a [f32],
    pub l3b: &'a [f32],
    pub l3fw: Option<&'a [f32]>,
    pub l3fb: Option<&'a [f32]>,
    pub l3axw: Option<&'a [f32]>,
    pub l3axb: Option<&'a [f32]>,
}

impl SfnnForwardHostWeights<'_> {
    pub fn validate(self) -> Result<()> {
        let shape = self.shape;
        validate_sfnn_shape(shape)?;
        expect_len("sfnn l0w", checked_product("sfnn l0w", &[shape.input_size, shape.ft_size])?, self.l0w.len())?;
        expect_len("sfnn l0b", shape.ft_size, self.l0b.len())?;
        expect_len("sfnn l1w", shape.l1w_len()?, self.l1w.len())?;
        expect_len("sfnn l1b", checked_product("sfnn l1b", &[shape.num_stacks, shape.l1_out()])?, self.l1b.len())?;
        match (self.l1fw, self.l1fb) {
            (Some(l1fw), Some(l1fb)) => {
                expect_len("sfnn l1fw", checked_product("sfnn l1fw", &[shape.ft_size, shape.l1_out()])?, l1fw.len())?;
                expect_len("sfnn l1fb", shape.l1_out(), l1fb.len())?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("SFNN l1fw requires l1fb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN l1fb requires l1fw")),
        }
        match (self.l1axw, self.l1axb) {
            (Some(l1axw), Some(l1axb)) => {
                let axes = shape.factorizer_axis_count();
                if axes == 0 {
                    return Err(CudaCppError::message("SFNN axis-factorized L1 weights require at least one axis"));
                }
                expect_len(
                    "sfnn l1axw",
                    checked_product("sfnn l1axw", &[axes, shape.ft_size, shape.l1_out()])?,
                    l1axw.len(),
                )?;
                expect_len("sfnn l1axb", checked_product("sfnn l1axb", &[axes, shape.l1_out()])?, l1axb.len())?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("SFNN l1axw requires l1axb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN l1axb requires l1axw")),
        }
        expect_len(
            "sfnn l2w",
            checked_product("sfnn l2w", &[shape.num_stacks, shape.l2_size, shape.l2_in()])?,
            self.l2w.len(),
        )?;
        expect_len("sfnn l2b", checked_product("sfnn l2b", &[shape.num_stacks, shape.l2_size])?, self.l2b.len())?;
        match (self.l2fw, self.l2fb) {
            (Some(l2fw), Some(l2fb)) => {
                expect_len("sfnn l2fw", checked_product("sfnn l2fw", &[shape.l2_size, shape.l2_in()])?, l2fw.len())?;
                expect_len("sfnn l2fb", shape.l2_size, l2fb.len())?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("SFNN l2fw requires l2fb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN l2fb requires l2fw")),
        }
        match (self.l2axw, self.l2axb) {
            (Some(l2axw), Some(l2axb)) => {
                let axes = shape.factorizer_axis_count();
                if axes == 0 {
                    return Err(CudaCppError::message("SFNN axis-factorized L2 weights require at least one axis"));
                }
                expect_len(
                    "sfnn l2axw",
                    checked_product("sfnn l2axw", &[axes, shape.l2_size, shape.l2_in()])?,
                    l2axw.len(),
                )?;
                expect_len("sfnn l2axb", checked_product("sfnn l2axb", &[axes, shape.l2_size])?, l2axb.len())?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("SFNN l2axw requires l2axb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN l2axb requires l2axw")),
        }
        expect_len("sfnn l3w", checked_product("sfnn l3w", &[shape.num_stacks, shape.l2_size])?, self.l3w.len())?;
        expect_len("sfnn l3b", shape.num_stacks, self.l3b.len())?;
        match (self.l3fw, self.l3fb) {
            (Some(l3fw), Some(l3fb)) => {
                expect_len("sfnn l3fw", shape.l2_size, l3fw.len())?;
                expect_len("sfnn l3fb", 1, l3fb.len())?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("SFNN l3fw requires l3fb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN l3fb requires l3fw")),
        }
        match (self.l3axw, self.l3axb) {
            (Some(l3axw), Some(l3axb)) => {
                let axes = shape.factorizer_axis_count();
                if axes == 0 {
                    return Err(CudaCppError::message("SFNN axis-factorized L3 weights require at least one axis"));
                }
                expect_len("sfnn l3axw", checked_product("sfnn l3axw", &[axes, shape.l2_size])?, l3axw.len())?;
                expect_len("sfnn l3axb", axes, l3axb.len())?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("SFNN l3axw requires l3axb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN l3axb requires l3axw")),
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct SfnnForwardDeviceBatch {
    pub batch_size: usize,
    pub max_active: usize,
    pub stm_indices: I32Buffer,
    pub nstm_indices: I32Buffer,
    pub buckets: I32Buffer,
}

impl SfnnForwardDeviceBatch {
    pub fn from_host(ctx: &Context, batch: SfnnForwardHostBatch<'_>) -> Result<Self> {
        batch.validate()?;
        Ok(Self {
            batch_size: batch.batch_size,
            max_active: batch.max_active,
            stm_indices: I32Buffer::from_host(ctx, batch.stm_indices)?,
            nstm_indices: I32Buffer::from_host(ctx, batch.nstm_indices)?,
            buckets: I32Buffer::from_host(ctx, batch.buckets)?,
        })
    }

    fn validate(&self) -> Result<()> {
        let sparse_len = self
            .batch_size
            .checked_mul(self.max_active)
            .ok_or_else(|| CudaCppError::message("SFNN sparse batch length overflow"))?;
        expect_len("device sfnn stm_indices", sparse_len, self.stm_indices.len())?;
        expect_len("device sfnn nstm_indices", sparse_len, self.nstm_indices.len())?;
        expect_len("device sfnn buckets", self.batch_size, self.buckets.len())
    }
}

#[derive(Debug)]
pub struct SfnnForwardDeviceWeights {
    pub shape: SfnnForwardShape,
    pub l0w: F32Buffer,
    pub l0b: F32Buffer,
    pub l1w: F32Buffer,
    pub l1b: F32Buffer,
    pub l1fw: Option<F32Buffer>,
    pub l1fb: Option<F32Buffer>,
    pub l1axw: Option<F32Buffer>,
    pub l1axb: Option<F32Buffer>,
    pub l2w: F32Buffer,
    pub l2b: F32Buffer,
    pub l2fw: Option<F32Buffer>,
    pub l2fb: Option<F32Buffer>,
    pub l2axw: Option<F32Buffer>,
    pub l2axb: Option<F32Buffer>,
    pub l3w: F32Buffer,
    pub l3b: F32Buffer,
    pub l3fw: Option<F32Buffer>,
    pub l3fb: Option<F32Buffer>,
    pub l3axw: Option<F32Buffer>,
    pub l3axb: Option<F32Buffer>,
}

fn upload_optional_f32(ctx: &Context, label: &str, dst: &Option<F32Buffer>, values: Option<&[f32]>) -> Result<()> {
    match (dst, values) {
        (Some(dst), Some(values)) => dst.upload(ctx, values),
        (None, None) => Ok(()),
        (Some(_), None) => {
            Err(CudaCppError::message(format!("{label}: device buffer exists but host values are absent")))
        }
        (None, Some(_)) => {
            Err(CudaCppError::message(format!("{label}: host values exist but device buffer is absent")))
        }
    }
}

fn clone_optional_f32_device(ctx: &Context, src: &Option<F32Buffer>) -> Result<Option<F32Buffer>> {
    src.as_ref().map(|buffer| buffer.try_clone_device(ctx)).transpose()
}

fn copy_optional_f32_device(
    ctx: &Context,
    label: &str,
    dst: &Option<F32Buffer>,
    src: &Option<F32Buffer>,
) -> Result<()> {
    match (dst, src) {
        (Some(dst), Some(src)) => dst.copy_from(ctx, src),
        (None, None) => Ok(()),
        (Some(_), None) => {
            Err(CudaCppError::message(format!("{label}: destination buffer exists but source is absent")))
        }
        (None, Some(_)) => {
            Err(CudaCppError::message(format!("{label}: source buffer exists but destination is absent")))
        }
    }
}

impl SfnnForwardDeviceWeights {
    pub fn new_dense(ctx: &Context, shape: SfnnForwardShape) -> Result<Self> {
        validate_sfnn_shape(shape)?;
        Ok(Self {
            shape,
            l0w: F32Buffer::new(ctx, checked_product("sfnn l0w", &[shape.input_size, shape.ft_size])?)?,
            l0b: F32Buffer::new(ctx, shape.ft_size)?,
            l1w: F32Buffer::new(ctx, shape.l1w_len()?)?,
            l1b: F32Buffer::new(ctx, checked_product("sfnn l1b", &[shape.num_stacks, shape.l1_out()])?)?,
            l1fw: None,
            l1fb: None,
            l1axw: None,
            l1axb: None,
            l2w: F32Buffer::new(ctx, checked_product("sfnn l2w", &[shape.num_stacks, shape.l2_size, shape.l2_in()])?)?,
            l2b: F32Buffer::new(ctx, checked_product("sfnn l2b", &[shape.num_stacks, shape.l2_size])?)?,
            l2fw: None,
            l2fb: None,
            l2axw: None,
            l2axb: None,
            l3w: F32Buffer::new(ctx, checked_product("sfnn l3w", &[shape.num_stacks, shape.l2_size])?)?,
            l3b: F32Buffer::new(ctx, shape.num_stacks)?,
            l3fw: None,
            l3fb: None,
            l3axw: None,
            l3axb: None,
        })
    }

    pub fn from_host(ctx: &Context, weights: SfnnForwardHostWeights<'_>) -> Result<Self> {
        weights.validate()?;
        Ok(Self {
            shape: weights.shape,
            l0w: F32Buffer::from_host(ctx, weights.l0w)?,
            l0b: F32Buffer::from_host(ctx, weights.l0b)?,
            l1w: F32Buffer::from_host(ctx, weights.l1w)?,
            l1b: F32Buffer::from_host(ctx, weights.l1b)?,
            l1fw: weights.l1fw.map(|values| F32Buffer::from_host(ctx, values)).transpose()?,
            l1fb: weights.l1fb.map(|values| F32Buffer::from_host(ctx, values)).transpose()?,
            l1axw: weights.l1axw.map(|values| F32Buffer::from_host(ctx, values)).transpose()?,
            l1axb: weights.l1axb.map(|values| F32Buffer::from_host(ctx, values)).transpose()?,
            l2w: F32Buffer::from_host(ctx, weights.l2w)?,
            l2b: F32Buffer::from_host(ctx, weights.l2b)?,
            l2fw: weights.l2fw.map(|values| F32Buffer::from_host(ctx, values)).transpose()?,
            l2fb: weights.l2fb.map(|values| F32Buffer::from_host(ctx, values)).transpose()?,
            l2axw: weights.l2axw.map(|values| F32Buffer::from_host(ctx, values)).transpose()?,
            l2axb: weights.l2axb.map(|values| F32Buffer::from_host(ctx, values)).transpose()?,
            l3w: F32Buffer::from_host(ctx, weights.l3w)?,
            l3b: F32Buffer::from_host(ctx, weights.l3b)?,
            l3fw: weights.l3fw.map(|values| F32Buffer::from_host(ctx, values)).transpose()?,
            l3fb: weights.l3fb.map(|values| F32Buffer::from_host(ctx, values)).transpose()?,
            l3axw: weights.l3axw.map(|values| F32Buffer::from_host(ctx, values)).transpose()?,
            l3axb: weights.l3axb.map(|values| F32Buffer::from_host(ctx, values)).transpose()?,
        })
    }

    pub fn upload(&self, ctx: &Context, weights: SfnnForwardHostWeights<'_>) -> Result<()> {
        weights.validate()?;
        if self.shape != weights.shape {
            return Err(CudaCppError::message(format!(
                "SFNN device weight shape mismatch: device {:?}, host {:?}",
                self.shape, weights.shape
            )));
        }
        self.l0w.upload(ctx, weights.l0w)?;
        self.l0b.upload(ctx, weights.l0b)?;
        self.l1w.upload(ctx, weights.l1w)?;
        self.l1b.upload(ctx, weights.l1b)?;
        upload_optional_f32(ctx, "sfnn l1fw", &self.l1fw, weights.l1fw)?;
        upload_optional_f32(ctx, "sfnn l1fb", &self.l1fb, weights.l1fb)?;
        upload_optional_f32(ctx, "sfnn l1axw", &self.l1axw, weights.l1axw)?;
        upload_optional_f32(ctx, "sfnn l1axb", &self.l1axb, weights.l1axb)?;
        self.l2w.upload(ctx, weights.l2w)?;
        self.l2b.upload(ctx, weights.l2b)?;
        upload_optional_f32(ctx, "sfnn l2fw", &self.l2fw, weights.l2fw)?;
        upload_optional_f32(ctx, "sfnn l2fb", &self.l2fb, weights.l2fb)?;
        upload_optional_f32(ctx, "sfnn l2axw", &self.l2axw, weights.l2axw)?;
        upload_optional_f32(ctx, "sfnn l2axb", &self.l2axb, weights.l2axb)?;
        self.l3w.upload(ctx, weights.l3w)?;
        self.l3b.upload(ctx, weights.l3b)?;
        upload_optional_f32(ctx, "sfnn l3fw", &self.l3fw, weights.l3fw)?;
        upload_optional_f32(ctx, "sfnn l3fb", &self.l3fb, weights.l3fb)?;
        upload_optional_f32(ctx, "sfnn l3axw", &self.l3axw, weights.l3axw)?;
        upload_optional_f32(ctx, "sfnn l3axb", &self.l3axb, weights.l3axb)?;
        Ok(())
    }

    pub fn try_clone_device(&self, ctx: &Context) -> Result<Self> {
        self.validate()?;
        Ok(Self {
            shape: self.shape,
            l0w: self.l0w.try_clone_device(ctx)?,
            l0b: self.l0b.try_clone_device(ctx)?,
            l1w: self.l1w.try_clone_device(ctx)?,
            l1b: self.l1b.try_clone_device(ctx)?,
            l1fw: clone_optional_f32_device(ctx, &self.l1fw)?,
            l1fb: clone_optional_f32_device(ctx, &self.l1fb)?,
            l1axw: clone_optional_f32_device(ctx, &self.l1axw)?,
            l1axb: clone_optional_f32_device(ctx, &self.l1axb)?,
            l2w: self.l2w.try_clone_device(ctx)?,
            l2b: self.l2b.try_clone_device(ctx)?,
            l2fw: clone_optional_f32_device(ctx, &self.l2fw)?,
            l2fb: clone_optional_f32_device(ctx, &self.l2fb)?,
            l2axw: clone_optional_f32_device(ctx, &self.l2axw)?,
            l2axb: clone_optional_f32_device(ctx, &self.l2axb)?,
            l3w: self.l3w.try_clone_device(ctx)?,
            l3b: self.l3b.try_clone_device(ctx)?,
            l3fw: clone_optional_f32_device(ctx, &self.l3fw)?,
            l3fb: clone_optional_f32_device(ctx, &self.l3fb)?,
            l3axw: clone_optional_f32_device(ctx, &self.l3axw)?,
            l3axb: clone_optional_f32_device(ctx, &self.l3axb)?,
        })
    }

    pub fn copy_from_device(&self, ctx: &Context, src: &Self) -> Result<()> {
        self.validate()?;
        src.validate()?;
        if self.shape != src.shape {
            return Err(CudaCppError::message(format!(
                "SFNN device weight shape mismatch while copying: dst {:?}, src {:?}",
                self.shape, src.shape
            )));
        }
        self.l0w.copy_from(ctx, &src.l0w)?;
        self.l0b.copy_from(ctx, &src.l0b)?;
        self.l1w.copy_from(ctx, &src.l1w)?;
        self.l1b.copy_from(ctx, &src.l1b)?;
        copy_optional_f32_device(ctx, "sfnn l1fw", &self.l1fw, &src.l1fw)?;
        copy_optional_f32_device(ctx, "sfnn l1fb", &self.l1fb, &src.l1fb)?;
        copy_optional_f32_device(ctx, "sfnn l1axw", &self.l1axw, &src.l1axw)?;
        copy_optional_f32_device(ctx, "sfnn l1axb", &self.l1axb, &src.l1axb)?;
        self.l2w.copy_from(ctx, &src.l2w)?;
        self.l2b.copy_from(ctx, &src.l2b)?;
        copy_optional_f32_device(ctx, "sfnn l2fw", &self.l2fw, &src.l2fw)?;
        copy_optional_f32_device(ctx, "sfnn l2fb", &self.l2fb, &src.l2fb)?;
        copy_optional_f32_device(ctx, "sfnn l2axw", &self.l2axw, &src.l2axw)?;
        copy_optional_f32_device(ctx, "sfnn l2axb", &self.l2axb, &src.l2axb)?;
        self.l3w.copy_from(ctx, &src.l3w)?;
        self.l3b.copy_from(ctx, &src.l3b)?;
        copy_optional_f32_device(ctx, "sfnn l3fw", &self.l3fw, &src.l3fw)?;
        copy_optional_f32_device(ctx, "sfnn l3fb", &self.l3fb, &src.l3fb)?;
        copy_optional_f32_device(ctx, "sfnn l3axw", &self.l3axw, &src.l3axw)?;
        copy_optional_f32_device(ctx, "sfnn l3axb", &self.l3axb, &src.l3axb)
    }

    fn validate(&self) -> Result<()> {
        let shape = self.shape;
        validate_sfnn_shape(shape)?;
        expect_len(
            "device sfnn l0w",
            checked_product("sfnn l0w", &[shape.input_size, shape.ft_size])?,
            self.l0w.len(),
        )?;
        expect_len("device sfnn l0b", shape.ft_size, self.l0b.len())?;
        expect_len("device sfnn l1w", shape.l1w_len()?, self.l1w.len())?;
        expect_len(
            "device sfnn l1b",
            checked_product("sfnn l1b", &[shape.num_stacks, shape.l1_out()])?,
            self.l1b.len(),
        )?;
        match (&self.l1fw, &self.l1fb) {
            (Some(l1fw), Some(l1fb)) => {
                expect_len(
                    "device sfnn l1fw",
                    checked_product("sfnn l1fw", &[shape.ft_size, shape.l1_out()])?,
                    l1fw.len(),
                )?;
                expect_len("device sfnn l1fb", shape.l1_out(), l1fb.len())?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("device SFNN l1fw requires l1fb")),
            (None, Some(_)) => return Err(CudaCppError::message("device SFNN l1fb requires l1fw")),
        }
        match (&self.l1axw, &self.l1axb) {
            (Some(l1axw), Some(l1axb)) => {
                let axes = shape.factorizer_axis_count();
                if axes == 0 {
                    return Err(CudaCppError::message(
                        "device SFNN axis-factorized L1 weights require at least one axis",
                    ));
                }
                expect_len(
                    "device sfnn l1axw",
                    checked_product("sfnn l1axw", &[axes, shape.ft_size, shape.l1_out()])?,
                    l1axw.len(),
                )?;
                expect_len("device sfnn l1axb", checked_product("sfnn l1axb", &[axes, shape.l1_out()])?, l1axb.len())?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("device SFNN l1axw requires l1axb")),
            (None, Some(_)) => return Err(CudaCppError::message("device SFNN l1axb requires l1axw")),
        }
        expect_len(
            "device sfnn l2w",
            checked_product("sfnn l2w", &[shape.num_stacks, shape.l2_size, shape.l2_in()])?,
            self.l2w.len(),
        )?;
        expect_len(
            "device sfnn l2b",
            checked_product("sfnn l2b", &[shape.num_stacks, shape.l2_size])?,
            self.l2b.len(),
        )?;
        match (&self.l2fw, &self.l2fb) {
            (Some(l2fw), Some(l2fb)) => {
                expect_len(
                    "device sfnn l2fw",
                    checked_product("sfnn l2fw", &[shape.l2_size, shape.l2_in()])?,
                    l2fw.len(),
                )?;
                expect_len("device sfnn l2fb", shape.l2_size, l2fb.len())?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("device SFNN l2fw requires l2fb")),
            (None, Some(_)) => return Err(CudaCppError::message("device SFNN l2fb requires l2fw")),
        }
        match (&self.l2axw, &self.l2axb) {
            (Some(l2axw), Some(l2axb)) => {
                let axes = shape.factorizer_axis_count();
                if axes == 0 {
                    return Err(CudaCppError::message(
                        "device SFNN axis-factorized L2 weights require at least one axis",
                    ));
                }
                expect_len(
                    "device sfnn l2axw",
                    checked_product("sfnn l2axw", &[axes, shape.l2_size, shape.l2_in()])?,
                    l2axw.len(),
                )?;
                expect_len("device sfnn l2axb", checked_product("sfnn l2axb", &[axes, shape.l2_size])?, l2axb.len())?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("device SFNN l2axw requires l2axb")),
            (None, Some(_)) => return Err(CudaCppError::message("device SFNN l2axb requires l2axw")),
        }
        expect_len(
            "device sfnn l3w",
            checked_product("sfnn l3w", &[shape.num_stacks, shape.l2_size])?,
            self.l3w.len(),
        )?;
        expect_len("device sfnn l3b", shape.num_stacks, self.l3b.len())?;
        match (&self.l3fw, &self.l3fb) {
            (Some(l3fw), Some(l3fb)) => {
                expect_len("device sfnn l3fw", shape.l2_size, l3fw.len())?;
                expect_len("device sfnn l3fb", 1, l3fb.len())?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("device SFNN l3fw requires l3fb")),
            (None, Some(_)) => return Err(CudaCppError::message("device SFNN l3fb requires l3fw")),
        }
        match (&self.l3axw, &self.l3axb) {
            (Some(l3axw), Some(l3axb)) => {
                let axes = shape.factorizer_axis_count();
                if axes == 0 {
                    return Err(CudaCppError::message(
                        "device SFNN axis-factorized L3 weights require at least one axis",
                    ));
                }
                expect_len("device sfnn l3axw", checked_product("sfnn l3axw", &[axes, shape.l2_size])?, l3axw.len())?;
                expect_len("device sfnn l3axb", axes, l3axb.len())?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("device SFNN l3axw requires l3axb")),
            (None, Some(_)) => return Err(CudaCppError::message("device SFNN l3axb requires l3axw")),
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SfnnForwardWorkspaceLayout {
    pub shape: SfnnForwardShape,
    pub batch_size: usize,
}

impl SfnnForwardWorkspaceLayout {
    pub fn new(shape: SfnnForwardShape, batch_size: usize) -> Self {
        Self { shape, batch_size }
    }

    pub fn l0_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.ft_size)
    }

    pub fn combined_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.ft_size)
    }

    pub fn l1_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.l1_out())
    }

    pub fn l2_input_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.l2_in())
    }

    pub fn l2_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.l2_size)
    }

    pub fn output_len(self) -> usize {
        self.batch_size
    }

    fn validate(self) -> Result<()> {
        validate_sfnn_shape(self.shape)?;
        if self.batch_size == 0 {
            Err(CudaCppError::message("SFNN workspace batch_size must be greater than zero"))
        } else {
            Ok(())
        }
    }
}

#[derive(Debug)]
struct SfnnL1Qat {
    weights: F32Buffer,
    bias: F32Buffer,
    refresh: std::cell::Cell<bool>,
    quantized: bool,
}

#[derive(Debug)]
pub struct SfnnForwardWorkspace {
    pub layout: SfnnForwardWorkspaceLayout,
    pub stm_l0: F32Buffer,
    pub nstm_l0: F32Buffer,
    pub combined: F32Buffer,
    pub l1: F32Buffer,
    pub l2_input: F32Buffer,
    pub l2: F32Buffer,
    pub output: F32Buffer,
    // Training-only fake-quantized L1, never part of a checkpoint or validation weights.
    qat_l1: Option<SfnnL1Qat>,
    qat_l1_active: std::cell::Cell<bool>,
}

mod unit_saturation_stats;
pub use unit_saturation_stats::{SfnnUnitSaturationStats, sfnn_unit_saturation_distribution};

impl SfnnForwardWorkspace {
    /// Sum of FT/L1-normal/L1-square/L2 upper counts and normalized output squares.
    /// Caller reuses 1280 floats of scratch; all intermediate activations stay on GPU.
    pub fn validation_stats(&self, ctx: &Context, partials: &F32Buffer) -> Result<[f64; 5]> {
        self.validate()?;
        expect_len("validation stats partials", 1280, partials.len())?;
        let shape = self.layout.shape;
        // SAFETY: buffers are validated above; the backend checks context and lengths.
        check(unsafe {
            ffi::bulletou_cuda_cpp_sfnn_validation_stats(
                ctx.as_ptr(), self.stm_l0.as_ptr(), self.nstm_l0.as_ptr(),
                self.l2_input.as_ptr(), self.l2.as_ptr(), self.output.as_ptr(), partials.as_ptr(),
                self.layout.batch_size, shape.ft_size, shape.l1_hidden, shape.l2_size,
            )
        })?;
        let host = partials.download(ctx)?;
        Ok(std::array::from_fn(|i| host[i * 256..(i + 1) * 256].iter().map(|v| f64::from(*v)).sum()))
    }

    pub fn new(ctx: &Context, layout: SfnnForwardWorkspaceLayout) -> Result<Self> {
        layout.validate()?;
        Ok(Self {
            layout,
            stm_l0: F32Buffer::new(ctx, layout.l0_len())?,
            nstm_l0: F32Buffer::new(ctx, layout.l0_len())?,
            combined: F32Buffer::new(ctx, layout.combined_len())?,
            l1: F32Buffer::new(ctx, layout.l1_len())?,
            l2_input: F32Buffer::new(ctx, layout.l2_input_len())?,
            l2: F32Buffer::new(ctx, layout.l2_len())?,
            output: F32Buffer::new(ctx, layout.output_len())?,
            qat_l1: None,
            qat_l1_active: std::cell::Cell::new(false),
        })
    }

    fn invalidate_l1_qat(&self) {
        if let Some(qat) = &self.qat_l1 {
            qat.refresh.set(true);
        }
    }

    fn qat_l1_backward_weights(&self) -> *mut ffi::BulletOuCudaCppF32Buffer {
        self.qat_l1.as_ref().filter(|_| self.qat_l1_active.get()).map_or(std::ptr::null_mut(), |q| q.weights.as_ptr())
    }

    fn validate(&self) -> Result<()> {
        self.layout.validate()?;
        expect_len("sfnn workspace stm_l0", self.layout.l0_len(), self.stm_l0.len())?;
        expect_len("sfnn workspace nstm_l0", self.layout.l0_len(), self.nstm_l0.len())?;
        expect_len("sfnn workspace combined", self.layout.combined_len(), self.combined.len())?;
        expect_len("sfnn workspace l1", self.layout.l1_len(), self.l1.len())?;
        expect_len("sfnn workspace l2_input", self.layout.l2_input_len(), self.l2_input.len())?;
        expect_len("sfnn workspace l2", self.layout.l2_len(), self.l2.len())?;
        expect_len("sfnn workspace output", self.layout.output_len(), self.output.len())
    }

    pub fn download_output(&self, ctx: &Context) -> Result<Vec<f32>> {
        self.output.download(ctx)
    }
}

pub fn sfnn_forward_device(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    workspace: &SfnnForwardWorkspace,
) -> Result<()> {
    sfnn_forward_device_with_factorizer(ctx, batch, weights, workspace, SfnnFactorizerActive::from_available(weights))
}

pub fn sfnn_forward_device_with_factorizer(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    workspace: &SfnnForwardWorkspace,
    factorizer: SfnnFactorizerActive,
) -> Result<()> {
    sfnn_forward_device_with_factorizer_and_alpha(ctx, batch, weights, workspace, factorizer, SfnnFactorizerAlpha::ONE)
}

pub fn sfnn_forward_device_with_factorizer_and_alpha(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    workspace: &SfnnForwardWorkspace,
    factorizer: SfnnFactorizerActive,
    factorizer_alpha: SfnnFactorizerAlpha,
) -> Result<()> {
    sfnn_forward_device_with_factorizer_impl(
        ctx,
        batch,
        weights,
        workspace,
        factorizer,
        factorizer_alpha,
        None,
        None,
        None,
        false,
    )
}

fn sfnn_forward_train_device_with_factorizer(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    workspace: &SfnnForwardWorkspace,
    factorizer: SfnnFactorizerActive,
    factorizer_alpha: SfnnFactorizerAlpha,
    folded_l0w_scratch: Option<&F32Buffer>,
    residual_count_gates: Option<&F32Buffer>,
    factorizer_axis_confidences: Option<&F32Buffer>,
) -> Result<()> {
    sfnn_forward_device_with_factorizer_impl(
        ctx,
        batch,
        weights,
        workspace,
        factorizer,
        factorizer_alpha,
        folded_l0w_scratch,
        residual_count_gates,
        factorizer_axis_confidences,
        true,
    )?;
    // The first batch of an accumulation group may reuse the empty gradient buffer.
    // Backward adds to FT gradients, so discard the temporary weights first.
    if matches!(weights.shape.input_size, 133_578 | 74_934 | 76_230 | 291_654 | 292_950)
        && !(matches!(weights.shape.input_size, 74_934 | 76_230 | 291_654 | 292_950) && ctx.sfnn_ft_fp16.get()
            && std::env::var_os("BULLETOU_FT_FP16_FOLD_REFERENCE").is_none()) {
        if let Some(scratch) = folded_l0w_scratch { scratch.fill(ctx, 0.0)?; }
    }
    Ok(())
}

fn sfnn_forward_device_with_factorizer_impl(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    workspace: &SfnnForwardWorkspace,
    factorizer: SfnnFactorizerActive,
    factorizer_alpha: SfnnFactorizerAlpha,
    folded_l0w_scratch: Option<&F32Buffer>,
    residual_count_gates: Option<&F32Buffer>,
    factorizer_axis_confidences: Option<&F32Buffer>,
    training: bool,
) -> Result<()> {
    batch.validate()?;
    weights.validate()?;
    workspace.validate()?;
    factorizer.validate_for_shape(weights.shape)?;
    factorizer_alpha.validate()?;
    if workspace.layout.batch_size != batch.batch_size {
        return Err(CudaCppError::message(format!(
            "SFNN workspace batch mismatch: workspace={} batch={}",
            workspace.layout.batch_size, batch.batch_size
        )));
    }
    if workspace.layout.shape != weights.shape {
        return Err(CudaCppError::message(format!(
            "SFNN workspace shape mismatch: workspace={:?} weights={:?}",
            workspace.layout.shape, weights.shape
        )));
    }
    let shape = weights.shape;
    if let Some(scratch) = folded_l0w_scratch {
        expect_len("sfnn folded_l0w scratch", shape.input_size * shape.ft_size, scratch.len())?;
    }
    let residual_count_gates = if let Some(gates) = residual_count_gates.filter(|_| factorizer.any()) {
        expect_len("sfnn residual count gates", shape.num_stacks, gates.len())?;
        gates.as_ptr()
    } else {
        std::ptr::null_mut()
    };
    let factorizer_axis_confidences =
        if let Some(confidences) = factorizer_axis_confidences.filter(|_| factorizer.any_axis()) {
            expect_len("sfnn factorizer axis confidences", shape.factorizer_axis_count(), confidences.len())?;
            confidences.as_ptr()
        } else {
            std::ptr::null_mut()
        };
    let (l1axw, l1axb, has_l1ax) = match (&weights.l1axw, &weights.l1axb) {
        (Some(l1axw), Some(l1axb)) if factorizer.any_axis() => (l1axw.as_ptr(), l1axb.as_ptr(), 1),
        (None, None) if factorizer.any_axis() => {
            return Err(CudaCppError::message("SFNN axis factorizer is active but L1 axis tensors are missing"));
        }
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN axis-factorized L1 state is partial")),
    };
    let (l2fw, l2fb, has_l2f) = match (&weights.l2fw, &weights.l2fb) {
        (Some(l2fw), Some(l2fb)) if factorizer.shared => (l2fw.as_ptr(), l2fb.as_ptr(), 1),
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN factorized L2 state is partial")),
    };
    let (l2axw, l2axb, has_l2ax) = match (&weights.l2axw, &weights.l2axb) {
        (Some(l2axw), Some(l2axb)) if factorizer.any_axis() => (l2axw.as_ptr(), l2axb.as_ptr(), 1),
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN axis-factorized L2 state is partial")),
    };
    let (l3fw, l3fb, has_l3f) = match (&weights.l3fw, &weights.l3fb) {
        (Some(l3fw), Some(l3fb)) if factorizer.shared => (l3fw.as_ptr(), l3fb.as_ptr(), 1),
        (None, None) => (std::ptr::null_mut(), std::ptr::null_mut(), 0),
        (Some(_), Some(_)) => (std::ptr::null_mut(), std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN factorized L3 state is partial")),
    };
    let (l3axw, l3axb, has_l3ax) = match (&weights.l3axw, &weights.l3axb) {
        (Some(l3axw), Some(l3axb)) if factorizer.any_axis() => (l3axw.as_ptr(), l3axb.as_ptr(), 1),
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN axis-factorized L3 state is partial")),
    };
    let (l1fw, l1fb, has_l1f) = match (&weights.l1fw, &weights.l1fb) {
        (Some(l1fw), Some(l1fb)) if factorizer.shared => (l1fw.as_ptr(), l1fb.as_ptr(), 1),
        (None, None) if factorizer.shared => {
            return Err(CudaCppError::message("SFNN shared factorizer is active but L1 shared tensors are missing"));
        }
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN factorized L1 state is partial")),
    };
    // Validation keeps its FP32 semantics, even when called on a training runner.
    let qat = workspace.qat_l1.as_ref().filter(|_| training);
    workspace.qat_l1_active.set(false);
    // SAFETY: all device buffers have been length-validated; backend validates device ownership.
    check(unsafe {
        ffi::bulletou_cuda_cpp_sfnn_forward_device(
            ctx.as_ptr(),
            shape.input_size,
            shape.ft_size,
            shape.l1_hidden,
            i32::from(shape.l1_skip),
            shape.l2_size,
            shape.num_stacks,
            shape.l1_group_count,
            shape.l1_common_size,
            shape.l1_shard_size,
            shape.factorizer_king_axis_dim,
            shape.factorizer_hand_axis_dim,
            batch.batch_size,
            batch.max_active,
            batch.stm_indices.as_ptr(),
            batch.nstm_indices.as_ptr(),
            batch.buckets.as_ptr(),
            weights.l0w.as_ptr(),
            folded_l0w_scratch.map_or(std::ptr::null_mut(), F32Buffer::as_ptr),
            weights.l0b.as_ptr(),
            weights.l1w.as_ptr(),
            weights.l1b.as_ptr(),
            l1fw,
            l1fb,
            has_l1f,
            l1axw,
            l1axb,
            has_l1ax,
            weights.l2w.as_ptr(),
            weights.l2b.as_ptr(),
            l2fw,
            l2fb,
            has_l2f,
            l2axw,
            l2axb,
            has_l2ax,
            weights.l3w.as_ptr(),
            weights.l3b.as_ptr(),
            l3fw,
            l3fb,
            has_l3f,
            l3axw,
            l3axb,
            has_l3ax,
            i32::from(factorizer.king_axis),
            i32::from(factorizer.hand_axis),
            i32::from(factorizer.progress_axis),
            i32::from(factorizer.king_hand_pair),
            i32::from(factorizer.king_progress_pair),
            i32::from(factorizer.hand_progress_pair),
            factorizer_alpha.ft,
            factorizer_alpha.shared,
            factorizer_alpha.king_axis,
            factorizer_alpha.hand_axis,
            factorizer_alpha.progress_axis,
            factorizer_alpha.pair,
            residual_count_gates,
            factorizer_axis_confidences,
            workspace.stm_l0.as_ptr(),
            workspace.nstm_l0.as_ptr(),
            workspace.combined.as_ptr(),
            workspace.l1.as_ptr(),
            workspace.l2_input.as_ptr(),
            workspace.l2.as_ptr(),
            workspace.output.as_ptr(),
            qat.map_or(std::ptr::null_mut(), |q| q.weights.as_ptr()),
            qat.map_or(std::ptr::null_mut(), |q| q.bias.as_ptr()),
            qat.map_or(0, |q| if q.quantized { i32::from(q.refresh.get()) } else if q.refresh.get() { -2 } else { -1 }),
        )
    })?;
    if let Some(qat) = qat {
        qat.refresh.set(false);
    }
    workspace.qat_l1_active.set(qat.is_some());
    Ok(())
}

pub fn sfnn_build_quantized_proxy_device(
    ctx: &Context,
    base_input_size: usize,
    virtual_rows: usize,
    weights: &SfnnForwardDeviceWeights,
    proxy_weights: &SfnnForwardDeviceWeights,
    factorizer: SfnnFactorizerActive,
    factorizer_alpha: SfnnFactorizerAlpha,
    residual_count_gates: Option<&F32Buffer>,
    factorizer_axis_confidences: Option<&F32Buffer>,
) -> Result<()> {
    sfnn_build_quantized_proxy_device_impl(ctx, base_input_size, virtual_rows, weights, proxy_weights,
        factorizer, factorizer_alpha, residual_count_gates, factorizer_axis_confidences, false)
}

fn sfnn_build_quantized_proxy_device_impl(
    ctx: &Context, base_input_size: usize, virtual_rows: usize,
    weights: &SfnnForwardDeviceWeights, proxy_weights: &SfnnForwardDeviceWeights,
    factorizer: SfnnFactorizerActive, factorizer_alpha: SfnnFactorizerAlpha,
    residual_count_gates: Option<&F32Buffer>, factorizer_axis_confidences: Option<&F32Buffer>,
    skip_ft_weights: bool,
) -> Result<()> {
    weights.validate()?;
    proxy_weights.validate()?;
    factorizer.validate_for_shape(weights.shape)?;
    factorizer_alpha.validate()?;
    let shape = weights.shape;
    let proxy_shape = proxy_weights.shape;
    if proxy_shape.input_size != base_input_size
        || proxy_shape.ft_size != shape.ft_size
        || proxy_shape.l1_hidden != shape.l1_hidden
        || proxy_shape.l1_skip != shape.l1_skip
        || proxy_shape.l2_size != shape.l2_size
        || proxy_shape.num_stacks != shape.num_stacks
        || proxy_shape.l1_group_count != 1
        || proxy_shape.l1_common_size != 0
        || proxy_shape.l1_shard_size != 0
        || proxy_shape.factorizer_king_axis_dim != 0
        || proxy_shape.factorizer_hand_axis_dim != 0
        || proxy_shape.factorizer_progress_axis
        || proxy_shape.factorizer_king_hand_pair
        || proxy_shape.factorizer_king_progress_pair
        || proxy_shape.factorizer_hand_progress_pair
    {
        return Err(CudaCppError::message(format!(
            "SFNN quantized GPU proxy shape mismatch: source={shape:?}, proxy={proxy_shape:?}, base_input_size={base_input_size}"
        )));
    }
    if !(shape.input_size == base_input_size
        || (virtual_rows > 0 && shape.input_size == base_input_size.saturating_add(virtual_rows)))
    {
        return Err(CudaCppError::message(format!(
            "SFNN quantized GPU proxy input mismatch: source input_size={}, base_input_size={}, virtual_rows={virtual_rows}",
            shape.input_size, base_input_size
        )));
    }
    let factorizer_axis_confidences =
        if let Some(confidences) = factorizer_axis_confidences.filter(|_| factorizer.any_axis()) {
            expect_len("sfnn factorizer axis confidences", shape.factorizer_axis_count(), confidences.len())?;
            confidences.as_ptr()
        } else {
            std::ptr::null_mut()
        };
    let residual_count_gates = if let Some(gates) = residual_count_gates.filter(|_| factorizer.any()) {
        expect_len("sfnn residual count gates", shape.num_stacks, gates.len())?;
        gates.as_ptr()
    } else {
        std::ptr::null_mut()
    };
    if proxy_weights.l1fw.is_some()
        || proxy_weights.l1fb.is_some()
        || proxy_weights.l1axw.is_some()
        || proxy_weights.l1axb.is_some()
        || proxy_weights.l2fw.is_some()
        || proxy_weights.l2fb.is_some()
        || proxy_weights.l2axw.is_some()
        || proxy_weights.l2axb.is_some()
        || proxy_weights.l3fw.is_some()
        || proxy_weights.l3fb.is_some()
        || proxy_weights.l3axw.is_some()
        || proxy_weights.l3axb.is_some()
    {
        return Err(CudaCppError::message("SFNN quantized GPU proxy destination must not contain factorizer tensors"));
    }

    let (l1fw, l1fb, has_l1f) = match (&weights.l1fw, &weights.l1fb) {
        (Some(l1fw), Some(l1fb)) if factorizer.shared => (l1fw.as_ptr(), l1fb.as_ptr(), 1),
        (None, None) if factorizer.shared => {
            return Err(CudaCppError::message("SFNN shared factorizer is active but L1 shared tensors are missing"));
        }
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN factorized L1 state is partial")),
    };
    let (l1axw, l1axb, has_l1ax) = match (&weights.l1axw, &weights.l1axb) {
        (Some(l1axw), Some(l1axb)) if factorizer.any_axis() => (l1axw.as_ptr(), l1axb.as_ptr(), 1),
        (None, None) if factorizer.any_axis() => {
            return Err(CudaCppError::message("SFNN axis factorizer is active but L1 axis tensors are missing"));
        }
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN axis-factorized L1 state is partial")),
    };
    let (l2fw, l2fb, has_l2f) = match (&weights.l2fw, &weights.l2fb) {
        (Some(l2fw), Some(l2fb)) if factorizer.shared => (l2fw.as_ptr(), l2fb.as_ptr(), 1),
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN factorized L2 state is partial")),
    };
    let (l2axw, l2axb, has_l2ax) = match (&weights.l2axw, &weights.l2axb) {
        (Some(l2axw), Some(l2axb)) if factorizer.any_axis() => (l2axw.as_ptr(), l2axb.as_ptr(), 1),
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN axis-factorized L2 state is partial")),
    };
    let (l3fw, l3fb, has_l3f) = match (&weights.l3fw, &weights.l3fb) {
        (Some(l3fw), Some(l3fb)) if factorizer.shared => (l3fw.as_ptr(), l3fb.as_ptr(), 1),
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN factorized L3 state is partial")),
    };
    let (l3axw, l3axb, has_l3ax) = match (&weights.l3axw, &weights.l3axb) {
        (Some(l3axw), Some(l3axb)) if factorizer.any_axis() => (l3axw.as_ptr(), l3axb.as_ptr(), 1),
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN axis-factorized L3 state is partial")),
    };

    // SAFETY: all buffers and shapes are validated above; backend validates device ownership and lengths.
    check(unsafe {
        ffi::bulletou_cuda_cpp_sfnn_build_quantized_proxy_device(
            ctx.as_ptr(),
            shape.input_size,
            base_input_size,
            virtual_rows,
            shape.ft_size,
            shape.l1_hidden,
            i32::from(shape.l1_skip),
            shape.l2_size,
            shape.num_stacks,
            shape.l1_group_count,
            shape.l1_common_size,
            shape.l1_shard_size,
            shape.factorizer_king_axis_dim,
            shape.factorizer_hand_axis_dim,
            weights.l0w.as_ptr(),
            weights.l0b.as_ptr(),
            weights.l1w.as_ptr(),
            weights.l1b.as_ptr(),
            l1fw,
            l1fb,
            has_l1f,
            l1axw,
            l1axb,
            has_l1ax,
            weights.l2w.as_ptr(),
            weights.l2b.as_ptr(),
            l2fw,
            l2fb,
            has_l2f,
            l2axw,
            l2axb,
            has_l2ax,
            weights.l3w.as_ptr(),
            weights.l3b.as_ptr(),
            l3fw,
            l3fb,
            has_l3f,
            l3axw,
            l3axb,
            has_l3ax,
            i32::from(factorizer.king_axis),
            i32::from(factorizer.hand_axis),
            i32::from(factorizer.progress_axis),
            i32::from(factorizer.king_hand_pair),
            i32::from(factorizer.king_progress_pair),
            i32::from(factorizer.hand_progress_pair),
            factorizer_alpha.ft,
            factorizer_alpha.shared,
            factorizer_alpha.king_axis,
            factorizer_alpha.hand_axis,
            factorizer_alpha.progress_axis,
            factorizer_alpha.pair,
            residual_count_gates,
            factorizer_axis_confidences,
            proxy_weights.l0w.as_ptr(),
            proxy_weights.l0b.as_ptr(),
            proxy_weights.l1w.as_ptr(),
            proxy_weights.l1b.as_ptr(),
            proxy_weights.l2w.as_ptr(),
            proxy_weights.l2b.as_ptr(),
            proxy_weights.l3w.as_ptr(),
            proxy_weights.l3b.as_ptr(),
            skip_ft_weights as i32,
        )
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScalarLossKind {
    BceWithLogits,
    /// Stop-gradient error weighting, normalized over this mini-batch.
    BceErrorWeighted { k: f32 },
    SigmoidPow { pow_exp: f32 },
    WinRateModel { pow_exp: f32, in_offset_over_scaling: f32 },
    /// Stockfish 2026 WRM loss with its default asymmetry and uniform sample weights.
    Stockfish2026 { pow_exp: f32, in_offset_over_scaling: f32 },
}

impl ScalarLossKind {
    fn as_ffi(self) -> i32 {
        match self {
            Self::BceWithLogits | Self::BceErrorWeighted { .. } => 2,
            Self::SigmoidPow { .. } => 0,
            Self::WinRateModel { .. } => 1,
            Self::Stockfish2026 { .. } => 3,
        }
    }

    fn loss_pow_exp(self) -> f32 {
        match self {
            Self::BceWithLogits | Self::BceErrorWeighted { .. } => 2.0,
            Self::SigmoidPow { pow_exp } => pow_exp,
            Self::WinRateModel { pow_exp, .. } => pow_exp,
            Self::Stockfish2026 { pow_exp, .. } => pow_exp,
        }
    }

    fn loss_param(self) -> f32 {
        match self {
            Self::BceWithLogits => 0.0,
            Self::BceErrorWeighted { k } => k,
            Self::SigmoidPow { .. } => 0.0,
            Self::WinRateModel { in_offset_over_scaling, .. } => in_offset_over_scaling,
            Self::Stockfish2026 { in_offset_over_scaling, .. } => in_offset_over_scaling,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ScalarLossHostBatch<'a> {
    pub outputs: &'a [f32],
    pub targets: &'a [f32],
    pub entry_weights: &'a [f32],
}

impl ScalarLossHostBatch<'_> {
    pub fn batch_size(self) -> usize {
        self.outputs.len()
    }

    pub fn validate(self) -> Result<()> {
        let batch_size = self.batch_size();
        if batch_size == 0 {
            return Err(CudaCppError::message("scalar loss batch must not be empty"));
        }
        expect_len("loss targets", batch_size, self.targets.len())?;
        expect_len("loss entry_weights", batch_size, self.entry_weights.len())
    }
}

#[derive(Debug)]
pub struct ScalarLossDeviceBatch {
    pub batch_size: usize,
    pub outputs: F32Buffer,
    pub targets: F32Buffer,
    pub entry_weights: F32Buffer,
}

impl ScalarLossDeviceBatch {
    pub fn from_host(ctx: &Context, batch: ScalarLossHostBatch<'_>) -> Result<Self> {
        batch.validate()?;
        Ok(Self {
            batch_size: batch.batch_size(),
            outputs: F32Buffer::from_host(ctx, batch.outputs)?,
            targets: F32Buffer::from_host(ctx, batch.targets)?,
            entry_weights: F32Buffer::from_host(ctx, batch.entry_weights)?,
        })
    }

    pub fn from_device(outputs: F32Buffer, targets: F32Buffer, entry_weights: F32Buffer) -> Result<Self> {
        let batch_size = outputs.len();
        if batch_size == 0 {
            return Err(CudaCppError::message("scalar loss batch must not be empty"));
        }
        expect_len("loss device targets", batch_size, targets.len())?;
        expect_len("loss device entry_weights", batch_size, entry_weights.len())?;
        Ok(Self { batch_size, outputs, targets, entry_weights })
    }

    fn validate(&self) -> Result<()> {
        if self.batch_size == 0 {
            return Err(CudaCppError::message("scalar loss batch must not be empty"));
        }
        expect_len("loss device outputs", self.batch_size, self.outputs.len())?;
        expect_len("loss device targets", self.batch_size, self.targets.len())?;
        expect_len("loss device entry_weights", self.batch_size, self.entry_weights.len())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScalarLossWorkspaceLayout {
    pub batch_size: usize,
}

impl ScalarLossWorkspaceLayout {
    pub fn new(batch_size: usize) -> Self {
        Self { batch_size }
    }

    pub fn per_sample_len(self) -> usize {
        self.batch_size
    }

    pub fn mean_output_gradients_len(self) -> usize {
        self.batch_size
    }

    pub fn reduced_len(self) -> usize {
        1
    }

    fn validate(self) -> Result<()> {
        if self.batch_size == 0 {
            Err(CudaCppError::message("scalar loss workspace batch must not be empty"))
        } else {
            Ok(())
        }
    }
}

#[derive(Debug)]
pub struct ScalarLossWorkspace {
    pub layout: ScalarLossWorkspaceLayout,
    pub per_sample: F32Buffer,
    pub mean_output_gradients: F32Buffer,
    pub weighted_sum: F32Buffer,
    pub mean: F32Buffer,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScalarLossReadback {
    pub per_sample: Vec<f32>,
    pub mean_output_gradients: Vec<f32>,
    pub weighted_sum: f32,
    pub mean: f32,
}

impl ScalarLossWorkspace {
    pub fn new(ctx: &Context, layout: ScalarLossWorkspaceLayout) -> Result<Self> {
        layout.validate()?;
        Ok(Self {
            layout,
            per_sample: F32Buffer::new(ctx, layout.per_sample_len())?,
            mean_output_gradients: F32Buffer::new(ctx, layout.mean_output_gradients_len())?,
            weighted_sum: F32Buffer::new(ctx, layout.reduced_len())?,
            mean: F32Buffer::new(ctx, layout.reduced_len())?,
        })
    }

    fn validate(&self) -> Result<()> {
        self.layout.validate()?;
        expect_len("loss workspace per_sample", self.layout.per_sample_len(), self.per_sample.len())?;
        expect_len(
            "loss workspace mean_output_gradients",
            self.layout.mean_output_gradients_len(),
            self.mean_output_gradients.len(),
        )?;
        expect_len("loss workspace weighted_sum", self.layout.reduced_len(), self.weighted_sum.len())?;
        expect_len("loss workspace mean", self.layout.reduced_len(), self.mean.len())
    }

    pub fn download(&self, ctx: &Context) -> Result<ScalarLossReadback> {
        let per_sample = self.per_sample.download(ctx)?;
        let mean_output_gradients = self.mean_output_gradients.download(ctx)?;
        let weighted_sum = self.weighted_sum.download(ctx)?;
        let mean = self.mean.download(ctx)?;
        Ok(ScalarLossReadback { per_sample, mean_output_gradients, weighted_sum: weighted_sum[0], mean: mean[0] })
    }
}

pub fn scalar_loss_host(
    device: i32,
    kind: ScalarLossKind,
    output_inv_scale: f32,
    batch: ScalarLossHostBatch<'_>,
) -> Result<ScalarLossReadback> {
    batch.validate()?;
    let batch_size = batch.batch_size();
    let mut per_sample = vec![0.0; batch_size];
    let mut mean_output_gradients = vec![0.0; batch_size];
    let mut weighted_sum = [0.0];
    let mut mean = [0.0];
    // SAFETY: all host slices have been length-validated against `batch_size`.
    check(unsafe {
        ffi::bulletou_cuda_cpp_scalar_loss_host(
            device,
            kind.as_ffi(),
            output_inv_scale,
            kind.loss_pow_exp(),
            kind.loss_param(),
            batch_size,
            batch.outputs.as_ptr(),
            batch.targets.as_ptr(),
            batch.entry_weights.as_ptr(),
            per_sample.as_mut_ptr(),
            mean_output_gradients.as_mut_ptr(),
            weighted_sum.as_mut_ptr(),
            mean.as_mut_ptr(),
        )
    })?;
    Ok(ScalarLossReadback { per_sample, mean_output_gradients, weighted_sum: weighted_sum[0], mean: mean[0] })
}

pub fn scalar_loss_device(
    ctx: &Context,
    kind: ScalarLossKind,
    output_inv_scale: f32,
    batch: &ScalarLossDeviceBatch,
    workspace: &ScalarLossWorkspace,
) -> Result<()> {
    batch.validate()?;
    scalar_loss_device_from_buffers(
        ctx,
        kind,
        output_inv_scale,
        batch.batch_size,
        &batch.outputs,
        &batch.targets,
        &batch.entry_weights,
        workspace,
    )
}

pub fn scalar_loss_device_from_buffers(
    ctx: &Context,
    kind: ScalarLossKind,
    output_inv_scale: f32,
    batch_size: usize,
    outputs: &F32Buffer,
    targets: &F32Buffer,
    entry_weights: &F32Buffer,
    workspace: &ScalarLossWorkspace,
) -> Result<()> {
    scalar_loss_device_from_buffers_with_finalize(
        ctx,
        kind,
        output_inv_scale,
        batch_size,
        outputs,
        targets,
        entry_weights,
        workspace,
        true,
    )
}

fn scalar_loss_device_from_buffers_with_finalize(
    ctx: &Context,
    kind: ScalarLossKind,
    output_inv_scale: f32,
    batch_size: usize,
    outputs: &F32Buffer,
    targets: &F32Buffer,
    entry_weights: &F32Buffer,
    workspace: &ScalarLossWorkspace,
    finalize_loss: bool,
) -> Result<()> {
    if batch_size == 0 {
        return Err(CudaCppError::message("scalar loss batch must not be empty"));
    }
    expect_len("loss device outputs", batch_size, outputs.len())?;
    expect_len("loss device targets", batch_size, targets.len())?;
    expect_len("loss device entry_weights", batch_size, entry_weights.len())?;
    workspace.validate()?;
    if workspace.layout.batch_size != batch_size {
        return Err(CudaCppError::message(format!(
            "scalar loss workspace batch mismatch: workspace={} batch={}",
            workspace.layout.batch_size, batch_size
        )));
    }
    // SAFETY: all device buffers have been length-validated; backend validates device ownership.
    check(unsafe {
        ffi::bulletou_cuda_cpp_scalar_loss_device_with_finalize(
            ctx.as_ptr(),
            kind.as_ffi(),
            output_inv_scale,
            kind.loss_pow_exp(),
            kind.loss_param(),
            batch_size,
            outputs.as_ptr(),
            targets.as_ptr(),
            entry_weights.as_ptr(),
            workspace.per_sample.as_ptr(),
            workspace.mean_output_gradients.as_ptr(),
            workspace.weighted_sum.as_ptr(),
            workspace.mean.as_ptr(),
            i32::from(finalize_loss),
        )
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NnueBackwardWorkspaceLayout {
    pub shape: NnueForwardShape,
    pub batch_size: usize,
    pub max_active: usize,
}

impl NnueBackwardWorkspaceLayout {
    pub fn new(shape: NnueForwardShape, batch_size: usize, max_active: usize) -> Self {
        Self { shape, batch_size, max_active }
    }

    pub fn hidden2_gradients_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.l3)
    }

    pub fn hidden1_gradients_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.l2)
    }

    pub fn combined_gradients_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.l1).saturating_mul(2)
    }

    pub fn l0_gradients_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.l1)
    }

    pub fn l0w_gradients_len(self) -> usize {
        nnue_l0w_len_saturating(self.shape)
    }

    pub fn l0b_gradients_len(self) -> usize {
        self.shape.l1
    }

    pub fn l1w_gradients_len(self) -> usize {
        self.shape.l1.saturating_mul(2).saturating_mul(self.shape.l2)
    }

    pub fn l1b_gradients_len(self) -> usize {
        self.shape.l2
    }

    pub fn l2w_gradients_len(self) -> usize {
        self.shape.l2.saturating_mul(self.shape.l3)
    }

    pub fn l2b_gradients_len(self) -> usize {
        self.shape.l3
    }

    pub fn outw_gradients_len(self) -> usize {
        self.shape.l3
    }

    pub fn outb_gradients_len(self) -> usize {
        1
    }

    fn validate(self) -> Result<()> {
        validate_nnue_shape(self.shape)?;
        if self.batch_size == 0 {
            Err(CudaCppError::message("NNUE backward batch_size must be greater than zero"))
        } else if self.max_active == 0 {
            Err(CudaCppError::message("NNUE backward max_active must be greater than zero"))
        } else {
            Ok(())
        }
    }
}

#[derive(Debug)]
pub struct NnueBackwardWorkspace {
    pub layout: NnueBackwardWorkspaceLayout,
    pub hidden2_gradients: F32Buffer,
    pub hidden1_gradients: F32Buffer,
    pub combined_gradients: F32Buffer,
    pub stm_l0_gradients: F32Buffer,
    pub nstm_l0_gradients: F32Buffer,
    pub l0w_gradients: F32Buffer,
    pub l0b_gradients: F32Buffer,
    pub l1w_gradients: F32Buffer,
    pub l1b_gradients: F32Buffer,
    pub l2w_gradients: F32Buffer,
    pub l2b_gradients: F32Buffer,
    pub outw_gradients: F32Buffer,
    pub outb_gradients: F32Buffer,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NnueBackwardReadback {
    pub hidden2_gradients: Vec<f32>,
    pub hidden1_gradients: Vec<f32>,
    pub combined_gradients: Vec<f32>,
    pub stm_l0_gradients: Vec<f32>,
    pub nstm_l0_gradients: Vec<f32>,
    pub l0w_gradients: Vec<f32>,
    pub l0b_gradients: Vec<f32>,
    pub l1w_gradients: Vec<f32>,
    pub l1b_gradients: Vec<f32>,
    pub l2w_gradients: Vec<f32>,
    pub l2b_gradients: Vec<f32>,
    pub outw_gradients: Vec<f32>,
    pub outb_gradients: Vec<f32>,
}

impl NnueBackwardWorkspace {
    pub fn new(ctx: &Context, layout: NnueBackwardWorkspaceLayout) -> Result<Self> {
        layout.validate()?;
        let workspace = Self {
            layout,
            hidden2_gradients: F32Buffer::new(ctx, layout.hidden2_gradients_len())?,
            hidden1_gradients: F32Buffer::new(ctx, layout.hidden1_gradients_len())?,
            combined_gradients: F32Buffer::new(ctx, layout.combined_gradients_len())?,
            stm_l0_gradients: F32Buffer::new(ctx, layout.l0_gradients_len())?,
            nstm_l0_gradients: F32Buffer::new(ctx, layout.l0_gradients_len())?,
            l0w_gradients: F32Buffer::new(ctx, layout.l0w_gradients_len())?,
            l0b_gradients: F32Buffer::new(ctx, layout.l0b_gradients_len())?,
            l1w_gradients: F32Buffer::new(ctx, layout.l1w_gradients_len())?,
            l1b_gradients: F32Buffer::new(ctx, layout.l1b_gradients_len())?,
            l2w_gradients: F32Buffer::new(ctx, layout.l2w_gradients_len())?,
            l2b_gradients: F32Buffer::new(ctx, layout.l2b_gradients_len())?,
            outw_gradients: F32Buffer::new(ctx, layout.outw_gradients_len())?,
            outb_gradients: F32Buffer::new(ctx, layout.outb_gradients_len())?,
        };
        workspace.l0w_gradients.fill(ctx, 0.0)?;
        workspace.l0b_gradients.fill(ctx, 0.0)?;
        Ok(workspace)
    }

    fn validate(&self) -> Result<()> {
        self.layout.validate()?;
        expect_len("backward hidden2_gradients", self.layout.hidden2_gradients_len(), self.hidden2_gradients.len())?;
        expect_len("backward hidden1_gradients", self.layout.hidden1_gradients_len(), self.hidden1_gradients.len())?;
        expect_len("backward combined_gradients", self.layout.combined_gradients_len(), self.combined_gradients.len())?;
        expect_len("backward stm_l0_gradients", self.layout.l0_gradients_len(), self.stm_l0_gradients.len())?;
        expect_len("backward nstm_l0_gradients", self.layout.l0_gradients_len(), self.nstm_l0_gradients.len())?;
        expect_len("backward l0w_gradients", self.layout.l0w_gradients_len(), self.l0w_gradients.len())?;
        expect_len("backward l0b_gradients", self.layout.l0b_gradients_len(), self.l0b_gradients.len())?;
        expect_len("backward l1w_gradients", self.layout.l1w_gradients_len(), self.l1w_gradients.len())?;
        expect_len("backward l1b_gradients", self.layout.l1b_gradients_len(), self.l1b_gradients.len())?;
        expect_len("backward l2w_gradients", self.layout.l2w_gradients_len(), self.l2w_gradients.len())?;
        expect_len("backward l2b_gradients", self.layout.l2b_gradients_len(), self.l2b_gradients.len())?;
        expect_len("backward outw_gradients", self.layout.outw_gradients_len(), self.outw_gradients.len())?;
        expect_len("backward outb_gradients", self.layout.outb_gradients_len(), self.outb_gradients.len())
    }

    pub fn download(&self, ctx: &Context) -> Result<NnueBackwardReadback> {
        Ok(NnueBackwardReadback {
            hidden2_gradients: self.hidden2_gradients.download(ctx)?,
            hidden1_gradients: self.hidden1_gradients.download(ctx)?,
            combined_gradients: self.combined_gradients.download(ctx)?,
            stm_l0_gradients: self.stm_l0_gradients.download(ctx)?,
            nstm_l0_gradients: self.nstm_l0_gradients.download(ctx)?,
            l0w_gradients: self.l0w_gradients.download(ctx)?,
            l0b_gradients: self.l0b_gradients.download(ctx)?,
            l1w_gradients: self.l1w_gradients.download(ctx)?,
            l1b_gradients: self.l1b_gradients.download(ctx)?,
            l2w_gradients: self.l2w_gradients.download(ctx)?,
            l2b_gradients: self.l2b_gradients.download(ctx)?,
            outw_gradients: self.outw_gradients.download(ctx)?,
            outb_gradients: self.outb_gradients.download(ctx)?,
        })
    }
}

pub fn nnue_backward_device(
    ctx: &Context,
    batch: &NnueForwardDeviceBatch,
    weights: &NnueForwardDeviceWeights,
    forward: &NnueForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &NnueBackwardWorkspace,
) -> Result<()> {
    nnue_backward_device_with_l0_zero(ctx, batch, weights, forward, loss, backward, true)
}

fn nnue_backward_device_reusing_zeroed_l0_gradients(
    ctx: &Context,
    batch: &NnueForwardDeviceBatch,
    weights: &NnueForwardDeviceWeights,
    forward: &NnueForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &NnueBackwardWorkspace,
) -> Result<()> {
    nnue_backward_device_with_l0_zero(ctx, batch, weights, forward, loss, backward, false)
}

fn nnue_backward_device_with_l0_zero(
    ctx: &Context,
    batch: &NnueForwardDeviceBatch,
    weights: &NnueForwardDeviceWeights,
    forward: &NnueForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &NnueBackwardWorkspace,
    zero_l0_gradients: bool,
) -> Result<()> {
    batch.validate()?;
    weights.validate()?;
    forward.validate()?;
    loss.validate()?;
    backward.validate()?;
    let shape = weights.shape;
    if forward.layout.shape != shape || backward.layout.shape != shape {
        return Err(CudaCppError::message(format!(
            "NNUE backward shape mismatch: weights={shape:?} forward={:?} backward={:?}",
            forward.layout.shape, backward.layout.shape
        )));
    }
    if forward.layout.batch_size != batch.batch_size
        || loss.layout.batch_size != batch.batch_size
        || backward.layout.batch_size != batch.batch_size
    {
        return Err(CudaCppError::message(format!(
            "NNUE backward batch mismatch: batch={} forward={} loss={} backward={}",
            batch.batch_size, forward.layout.batch_size, loss.layout.batch_size, backward.layout.batch_size
        )));
    }
    if backward.layout.max_active != batch.max_active {
        return Err(CudaCppError::message(format!(
            "NNUE backward max_active mismatch: batch={} backward={}",
            batch.max_active, backward.layout.max_active
        )));
    }

    // SAFETY: all device buffers have been length-validated; backend validates device ownership.
    check(unsafe {
        ffi::bulletou_cuda_cpp_nnue_backward_device(
            ctx.as_ptr(),
            shape.input_size,
            shape.l1,
            shape.l2,
            shape.l3,
            batch.batch_size,
            batch.max_active,
            batch.stm_indices.as_ptr(),
            batch.nstm_indices.as_ptr(),
            forward.combined.as_ptr(),
            forward.hidden1.as_ptr(),
            forward.hidden2.as_ptr(),
            forward.stm_l0.as_ptr(),
            forward.nstm_l0.as_ptr(),
            weights.l1w.as_ptr(),
            weights.l2w.as_ptr(),
            weights.outw.as_ptr(),
            loss.mean_output_gradients.as_ptr(),
            backward.hidden2_gradients.as_ptr(),
            backward.hidden1_gradients.as_ptr(),
            backward.combined_gradients.as_ptr(),
            backward.stm_l0_gradients.as_ptr(),
            backward.nstm_l0_gradients.as_ptr(),
            backward.l0w_gradients.as_ptr(),
            backward.l0b_gradients.as_ptr(),
            backward.l1w_gradients.as_ptr(),
            backward.l1b_gradients.as_ptr(),
            backward.l2w_gradients.as_ptr(),
            backward.l2b_gradients.as_ptr(),
            backward.outw_gradients.as_ptr(),
            backward.outb_gradients.as_ptr(),
            i32::from(zero_l0_gradients),
        )
    })
}

pub fn nnue_train_warmup_device(
    ctx: &Context,
    weights: &NnueForwardDeviceWeights,
    forward: &NnueForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &NnueBackwardWorkspace,
) -> Result<()> {
    weights.validate()?;
    forward.validate()?;
    loss.validate()?;
    backward.validate()?;
    let shape = weights.shape;
    if forward.layout.shape != shape || backward.layout.shape != shape {
        return Err(CudaCppError::message(format!(
            "NNUE warmup shape mismatch: weights={shape:?} forward={:?} backward={:?}",
            forward.layout.shape, backward.layout.shape
        )));
    }
    if loss.layout.batch_size != forward.layout.batch_size || backward.layout.batch_size != forward.layout.batch_size {
        return Err(CudaCppError::message(format!(
            "NNUE warmup batch mismatch: forward={} loss={} backward={}",
            forward.layout.batch_size, loss.layout.batch_size, backward.layout.batch_size
        )));
    }

    // SAFETY: all device buffers have been length-validated; the backend only warms dense-backward scratch buffers
    // and does not update trainable weights or optimizer state.
    check(unsafe {
        ffi::bulletou_cuda_cpp_nnue_train_warmup_device(
            ctx.as_ptr(),
            shape.input_size,
            shape.l1,
            shape.l2,
            shape.l3,
            forward.layout.batch_size,
            backward.layout.max_active,
            forward.combined.as_ptr(),
            forward.hidden1.as_ptr(),
            forward.hidden2.as_ptr(),
            weights.l1w.as_ptr(),
            weights.l2w.as_ptr(),
            weights.outw.as_ptr(),
            loss.mean_output_gradients.as_ptr(),
            backward.hidden2_gradients.as_ptr(),
            backward.hidden1_gradients.as_ptr(),
            backward.combined_gradients.as_ptr(),
            backward.l1w_gradients.as_ptr(),
            backward.l1b_gradients.as_ptr(),
            backward.l2w_gradients.as_ptr(),
            backward.l2b_gradients.as_ptr(),
            backward.outw_gradients.as_ptr(),
            backward.outb_gradients.as_ptr(),
        )
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SfnnBackwardWorkspaceLayout {
    pub shape: SfnnForwardShape,
    pub batch_size: usize,
    pub max_active: usize,
}

impl SfnnBackwardWorkspaceLayout {
    pub fn new(shape: SfnnForwardShape, batch_size: usize, max_active: usize) -> Self {
        Self { shape, batch_size, max_active }
    }

    pub fn l2_gradients_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.l2_size)
    }

    pub fn l1_gradients_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.l1_out())
    }

    pub fn l2_input_gradients_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.l2_in())
    }

    pub fn combined_gradients_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.ft_size)
    }

    pub fn l0_gradients_len(self) -> usize {
        self.batch_size.saturating_mul(self.shape.ft_size)
    }

    pub fn l0w_gradients_len(self) -> usize {
        self.shape.input_size.saturating_mul(self.shape.ft_size)
    }

    pub fn l0b_gradients_len(self) -> usize {
        self.shape.ft_size
    }

    pub fn l1w_gradients_len(self) -> usize {
        self.shape.l1w_len_saturating()
    }

    pub fn l1b_gradients_len(self) -> usize {
        self.shape.num_stacks.saturating_mul(self.shape.l1_out())
    }

    pub fn l1fw_gradients_len(self) -> usize {
        self.shape.ft_size.saturating_mul(self.shape.l1_out())
    }

    pub fn l1fb_gradients_len(self) -> usize {
        self.shape.l1_out()
    }

    pub fn l1axw_gradients_len(self) -> usize {
        self.shape.factorizer_axis_count().saturating_mul(self.shape.ft_size).saturating_mul(self.shape.l1_out())
    }

    pub fn l1axb_gradients_len(self) -> usize {
        self.shape.factorizer_axis_count().saturating_mul(self.shape.l1_out())
    }

    pub fn l2w_gradients_len(self) -> usize {
        self.shape.num_stacks.saturating_mul(self.shape.l2_size).saturating_mul(self.shape.l2_in())
    }

    pub fn l2b_gradients_len(self) -> usize {
        self.shape.num_stacks.saturating_mul(self.shape.l2_size)
    }

    pub fn l2fw_gradients_len(self) -> usize {
        self.shape.l2_size.saturating_mul(self.shape.l2_in())
    }

    pub fn l2fb_gradients_len(self) -> usize {
        self.shape.l2_size
    }

    pub fn l2axw_gradients_len(self) -> usize {
        self.shape.factorizer_axis_count().saturating_mul(self.shape.l2_size).saturating_mul(self.shape.l2_in())
    }

    pub fn l2axb_gradients_len(self) -> usize {
        self.shape.factorizer_axis_count().saturating_mul(self.shape.l2_size)
    }

    pub fn l3w_gradients_len(self) -> usize {
        self.shape.num_stacks.saturating_mul(self.shape.l2_size)
    }

    pub fn l3b_gradients_len(self) -> usize {
        self.shape.num_stacks
    }

    pub fn l3fw_gradients_len(self) -> usize {
        self.shape.l2_size
    }

    pub fn l3fb_gradients_len(self) -> usize {
        1
    }

    pub fn l3axw_gradients_len(self) -> usize {
        self.shape.factorizer_axis_count().saturating_mul(self.shape.l2_size)
    }

    pub fn l3axb_gradients_len(self) -> usize {
        self.shape.factorizer_axis_count()
    }

    fn validate(self) -> Result<()> {
        validate_sfnn_shape(self.shape)?;
        if self.batch_size == 0 {
            Err(CudaCppError::message("SFNN backward batch_size must be greater than zero"))
        } else if self.max_active == 0 {
            Err(CudaCppError::message("SFNN backward max_active must be greater than zero"))
        } else {
            Ok(())
        }
    }
}

#[derive(Debug)]
pub struct SfnnBackwardWorkspace {
    pub layout: SfnnBackwardWorkspaceLayout,
    pub l2_gradients: F32Buffer,
    pub l1_gradients: F32Buffer,
    pub l2_input_gradients: F32Buffer,
    pub combined_gradients: F32Buffer,
    pub stm_l0_gradients: F32Buffer,
    pub nstm_l0_gradients: F32Buffer,
    pub stm_l0_pre_gradients: F32Buffer,
    pub nstm_l0_pre_gradients: F32Buffer,
    pub l0w_gradients: F32Buffer,
    pub l0b_gradients: F32Buffer,
    pub l1w_gradients: F32Buffer,
    pub l1b_gradients: F32Buffer,
    pub l1fw_gradients: F32Buffer,
    pub l1fb_gradients: F32Buffer,
    pub l1axw_gradients: F32Buffer,
    pub l1axb_gradients: F32Buffer,
    pub l2w_gradients: F32Buffer,
    pub l2b_gradients: F32Buffer,
    pub l2fw_gradients: F32Buffer,
    pub l2fb_gradients: F32Buffer,
    pub l2axw_gradients: F32Buffer,
    pub l2axb_gradients: F32Buffer,
    pub l3w_gradients: F32Buffer,
    pub l3b_gradients: F32Buffer,
    pub l3fw_gradients: F32Buffer,
    pub l3fb_gradients: F32Buffer,
    pub l3axw_gradients: F32Buffer,
    pub l3axb_gradients: F32Buffer,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SfnnBackwardReadback {
    pub l2_gradients: Vec<f32>,
    pub l1_gradients: Vec<f32>,
    pub l2_input_gradients: Vec<f32>,
    pub combined_gradients: Vec<f32>,
    pub stm_l0_gradients: Vec<f32>,
    pub nstm_l0_gradients: Vec<f32>,
    pub stm_l0_pre_gradients: Vec<f32>,
    pub nstm_l0_pre_gradients: Vec<f32>,
    pub l0w_gradients: Vec<f32>,
    pub l0b_gradients: Vec<f32>,
    pub l1w_gradients: Vec<f32>,
    pub l1b_gradients: Vec<f32>,
    pub l1fw_gradients: Vec<f32>,
    pub l1fb_gradients: Vec<f32>,
    pub l1axw_gradients: Vec<f32>,
    pub l1axb_gradients: Vec<f32>,
    pub l2w_gradients: Vec<f32>,
    pub l2b_gradients: Vec<f32>,
    pub l2fw_gradients: Vec<f32>,
    pub l2fb_gradients: Vec<f32>,
    pub l2axw_gradients: Vec<f32>,
    pub l2axb_gradients: Vec<f32>,
    pub l3w_gradients: Vec<f32>,
    pub l3b_gradients: Vec<f32>,
    pub l3fw_gradients: Vec<f32>,
    pub l3fb_gradients: Vec<f32>,
    pub l3axw_gradients: Vec<f32>,
    pub l3axb_gradients: Vec<f32>,
}

impl SfnnBackwardWorkspace {
    pub fn new(ctx: &Context, layout: SfnnBackwardWorkspaceLayout) -> Result<Self> {
        layout.validate()?;
        Ok(Self {
            layout,
            l2_gradients: F32Buffer::new(ctx, layout.l2_gradients_len())?,
            l1_gradients: F32Buffer::new(ctx, layout.l1_gradients_len())?,
            l2_input_gradients: F32Buffer::new(ctx, layout.l2_input_gradients_len())?,
            combined_gradients: F32Buffer::new(ctx, layout.combined_gradients_len())?,
            stm_l0_gradients: F32Buffer::new(ctx, layout.l0_gradients_len())?,
            nstm_l0_gradients: F32Buffer::new(ctx, layout.l0_gradients_len())?,
            stm_l0_pre_gradients: F32Buffer::new(ctx, layout.l0_gradients_len())?,
            nstm_l0_pre_gradients: F32Buffer::new(ctx, layout.l0_gradients_len())?,
            l0w_gradients: F32Buffer::new(ctx, layout.l0w_gradients_len())?,
            l0b_gradients: F32Buffer::new(ctx, layout.l0b_gradients_len())?,
            l1w_gradients: F32Buffer::new(ctx, layout.l1w_gradients_len())?,
            l1b_gradients: F32Buffer::new(ctx, layout.l1b_gradients_len())?,
            l1fw_gradients: F32Buffer::new(ctx, layout.l1fw_gradients_len())?,
            l1fb_gradients: F32Buffer::new(ctx, layout.l1fb_gradients_len())?,
            l1axw_gradients: F32Buffer::new(ctx, layout.l1axw_gradients_len())?,
            l1axb_gradients: F32Buffer::new(ctx, layout.l1axb_gradients_len())?,
            l2w_gradients: F32Buffer::new(ctx, layout.l2w_gradients_len())?,
            l2b_gradients: F32Buffer::new(ctx, layout.l2b_gradients_len())?,
            l2fw_gradients: F32Buffer::new(ctx, layout.l2fw_gradients_len())?,
            l2fb_gradients: F32Buffer::new(ctx, layout.l2fb_gradients_len())?,
            l2axw_gradients: F32Buffer::new(ctx, layout.l2axw_gradients_len())?,
            l2axb_gradients: F32Buffer::new(ctx, layout.l2axb_gradients_len())?,
            l3w_gradients: F32Buffer::new(ctx, layout.l3w_gradients_len())?,
            l3b_gradients: F32Buffer::new(ctx, layout.l3b_gradients_len())?,
            l3fw_gradients: F32Buffer::new(ctx, layout.l3fw_gradients_len())?,
            l3fb_gradients: F32Buffer::new(ctx, layout.l3fb_gradients_len())?,
            l3axw_gradients: F32Buffer::new(ctx, layout.l3axw_gradients_len())?,
            l3axb_gradients: F32Buffer::new(ctx, layout.l3axb_gradients_len())?,
        })
    }

    fn validate(&self) -> Result<()> {
        self.layout.validate()?;
        expect_len("sfnn backward l2_gradients", self.layout.l2_gradients_len(), self.l2_gradients.len())?;
        expect_len("sfnn backward l1_gradients", self.layout.l1_gradients_len(), self.l1_gradients.len())?;
        expect_len(
            "sfnn backward l2_input_gradients",
            self.layout.l2_input_gradients_len(),
            self.l2_input_gradients.len(),
        )?;
        expect_len(
            "sfnn backward combined_gradients",
            self.layout.combined_gradients_len(),
            self.combined_gradients.len(),
        )?;
        expect_len("sfnn backward stm_l0_gradients", self.layout.l0_gradients_len(), self.stm_l0_gradients.len())?;
        expect_len("sfnn backward nstm_l0_gradients", self.layout.l0_gradients_len(), self.nstm_l0_gradients.len())?;
        expect_len(
            "sfnn backward stm_l0_pre_gradients",
            self.layout.l0_gradients_len(),
            self.stm_l0_pre_gradients.len(),
        )?;
        expect_len(
            "sfnn backward nstm_l0_pre_gradients",
            self.layout.l0_gradients_len(),
            self.nstm_l0_pre_gradients.len(),
        )?;
        expect_len("sfnn backward l0w_gradients", self.layout.l0w_gradients_len(), self.l0w_gradients.len())?;
        expect_len("sfnn backward l0b_gradients", self.layout.l0b_gradients_len(), self.l0b_gradients.len())?;
        expect_len("sfnn backward l1w_gradients", self.layout.l1w_gradients_len(), self.l1w_gradients.len())?;
        expect_len("sfnn backward l1b_gradients", self.layout.l1b_gradients_len(), self.l1b_gradients.len())?;
        expect_len("sfnn backward l1fw_gradients", self.layout.l1fw_gradients_len(), self.l1fw_gradients.len())?;
        expect_len("sfnn backward l1fb_gradients", self.layout.l1fb_gradients_len(), self.l1fb_gradients.len())?;
        expect_len("sfnn backward l1axw_gradients", self.layout.l1axw_gradients_len(), self.l1axw_gradients.len())?;
        expect_len("sfnn backward l1axb_gradients", self.layout.l1axb_gradients_len(), self.l1axb_gradients.len())?;
        expect_len("sfnn backward l2w_gradients", self.layout.l2w_gradients_len(), self.l2w_gradients.len())?;
        expect_len("sfnn backward l2b_gradients", self.layout.l2b_gradients_len(), self.l2b_gradients.len())?;
        expect_len("sfnn backward l2fw_gradients", self.layout.l2fw_gradients_len(), self.l2fw_gradients.len())?;
        expect_len("sfnn backward l2fb_gradients", self.layout.l2fb_gradients_len(), self.l2fb_gradients.len())?;
        expect_len("sfnn backward l2axw_gradients", self.layout.l2axw_gradients_len(), self.l2axw_gradients.len())?;
        expect_len("sfnn backward l2axb_gradients", self.layout.l2axb_gradients_len(), self.l2axb_gradients.len())?;
        expect_len("sfnn backward l3w_gradients", self.layout.l3w_gradients_len(), self.l3w_gradients.len())?;
        expect_len("sfnn backward l3b_gradients", self.layout.l3b_gradients_len(), self.l3b_gradients.len())?;
        expect_len("sfnn backward l3fw_gradients", self.layout.l3fw_gradients_len(), self.l3fw_gradients.len())?;
        expect_len("sfnn backward l3fb_gradients", self.layout.l3fb_gradients_len(), self.l3fb_gradients.len())?;
        expect_len("sfnn backward l3axw_gradients", self.layout.l3axw_gradients_len(), self.l3axw_gradients.len())?;
        expect_len("sfnn backward l3axb_gradients", self.layout.l3axb_gradients_len(), self.l3axb_gradients.len())
    }

    pub fn download(&self, ctx: &Context) -> Result<SfnnBackwardReadback> {
        Ok(SfnnBackwardReadback {
            l2_gradients: self.l2_gradients.download(ctx)?,
            l1_gradients: self.l1_gradients.download(ctx)?,
            l2_input_gradients: self.l2_input_gradients.download(ctx)?,
            combined_gradients: self.combined_gradients.download(ctx)?,
            stm_l0_gradients: self.stm_l0_gradients.download(ctx)?,
            nstm_l0_gradients: self.nstm_l0_gradients.download(ctx)?,
            stm_l0_pre_gradients: self.stm_l0_pre_gradients.download(ctx)?,
            nstm_l0_pre_gradients: self.nstm_l0_pre_gradients.download(ctx)?,
            l0w_gradients: self.l0w_gradients.download(ctx)?,
            l0b_gradients: self.l0b_gradients.download(ctx)?,
            l1w_gradients: self.l1w_gradients.download(ctx)?,
            l1b_gradients: self.l1b_gradients.download(ctx)?,
            l1fw_gradients: self.l1fw_gradients.download(ctx)?,
            l1fb_gradients: self.l1fb_gradients.download(ctx)?,
            l1axw_gradients: self.l1axw_gradients.download(ctx)?,
            l1axb_gradients: self.l1axb_gradients.download(ctx)?,
            l2w_gradients: self.l2w_gradients.download(ctx)?,
            l2b_gradients: self.l2b_gradients.download(ctx)?,
            l2fw_gradients: self.l2fw_gradients.download(ctx)?,
            l2fb_gradients: self.l2fb_gradients.download(ctx)?,
            l2axw_gradients: self.l2axw_gradients.download(ctx)?,
            l2axb_gradients: self.l2axb_gradients.download(ctx)?,
            l3w_gradients: self.l3w_gradients.download(ctx)?,
            l3b_gradients: self.l3b_gradients.download(ctx)?,
            l3fw_gradients: self.l3fw_gradients.download(ctx)?,
            l3fb_gradients: self.l3fb_gradients.download(ctx)?,
            l3axw_gradients: self.l3axw_gradients.download(ctx)?,
            l3axb_gradients: self.l3axb_gradients.download(ctx)?,
        })
    }

    fn zero_parameter_gradients(&self, ctx: &Context) -> Result<()> {
        self.l0w_gradients.fill(ctx, 0.0)?;
        self.l0b_gradients.fill(ctx, 0.0)?;
        self.l1w_gradients.fill(ctx, 0.0)?;
        self.l1b_gradients.fill(ctx, 0.0)?;
        self.l1fw_gradients.fill(ctx, 0.0)?;
        self.l1fb_gradients.fill(ctx, 0.0)?;
        self.l1axw_gradients.fill(ctx, 0.0)?;
        self.l1axb_gradients.fill(ctx, 0.0)?;
        self.l2w_gradients.fill(ctx, 0.0)?;
        self.l2b_gradients.fill(ctx, 0.0)?;
        self.l2fw_gradients.fill(ctx, 0.0)?;
        self.l2fb_gradients.fill(ctx, 0.0)?;
        self.l2axw_gradients.fill(ctx, 0.0)?;
        self.l2axb_gradients.fill(ctx, 0.0)?;
        self.l3w_gradients.fill(ctx, 0.0)?;
        self.l3b_gradients.fill(ctx, 0.0)?;
        self.l3fw_gradients.fill(ctx, 0.0)?;
        self.l3fb_gradients.fill(ctx, 0.0)?;
        self.l3axw_gradients.fill(ctx, 0.0)?;
        self.l3axb_gradients.fill(ctx, 0.0)
    }
}

pub fn sfnn_backward_device(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    forward: &SfnnForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &SfnnBackwardWorkspace,
) -> Result<()> {
    sfnn_backward_device_with_factorizer(
        ctx,
        batch,
        weights,
        forward,
        loss,
        backward,
        SfnnFactorizerActive::from_available(weights),
    )
}

pub fn sfnn_backward_device_with_factorizer(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    forward: &SfnnForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &SfnnBackwardWorkspace,
    factorizer: SfnnFactorizerActive,
) -> Result<()> {
    sfnn_backward_device_with_factorizer_and_alpha(
        ctx,
        batch,
        weights,
        forward,
        loss,
        backward,
        factorizer,
        SfnnFactorizerAlpha::ONE,
    )
}

pub fn sfnn_backward_device_with_factorizer_and_alpha(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    forward: &SfnnForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &SfnnBackwardWorkspace,
    factorizer: SfnnFactorizerActive,
    factorizer_alpha: SfnnFactorizerAlpha,
) -> Result<()> {
    sfnn_backward_device_impl(
        ctx,
        batch,
        weights,
        forward,
        loss,
        backward,
        false,
        factorizer,
        factorizer_alpha,
        None,
        None,
        None,
    )
}

pub fn sfnn_backward_train_device(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    forward: &SfnnForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &SfnnBackwardWorkspace,
) -> Result<()> {
    sfnn_backward_train_device_with_factorizer(
        ctx,
        batch,
        weights,
        forward,
        loss,
        backward,
        SfnnFactorizerActive::from_available(weights),
    )
}

pub fn sfnn_backward_train_device_with_factorizer(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    forward: &SfnnForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &SfnnBackwardWorkspace,
    factorizer: SfnnFactorizerActive,
) -> Result<()> {
    sfnn_backward_train_device_with_factorizer_and_alpha(
        ctx,
        batch,
        weights,
        forward,
        loss,
        backward,
        factorizer,
        SfnnFactorizerAlpha::ONE,
    )
}

pub fn sfnn_backward_train_device_with_factorizer_and_alpha(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    forward: &SfnnForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &SfnnBackwardWorkspace,
    factorizer: SfnnFactorizerActive,
    factorizer_alpha: SfnnFactorizerAlpha,
) -> Result<()> {
    sfnn_backward_device_impl(
        ctx,
        batch,
        weights,
        forward,
        loss,
        backward,
        true,
        factorizer,
        factorizer_alpha,
        None,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn sfnn_backward_train_device_with_factorizer_alpha_and_axis_confidences(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    forward: &SfnnForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &SfnnBackwardWorkspace,
    factorizer: SfnnFactorizerActive,
    factorizer_alpha: SfnnFactorizerAlpha,
    residual_count_gates: Option<&F32Buffer>,
    factorizer_axis_confidences: Option<&F32Buffer>,
    entry_weights: &F32Buffer,
) -> Result<()> {
    sfnn_backward_device_impl(
        ctx,
        batch,
        weights,
        forward,
        loss,
        backward,
        true,
        factorizer,
        factorizer_alpha,
        residual_count_gates,
        factorizer_axis_confidences,
        Some(entry_weights),
    )
}

pub fn sfnn_backward_train_profile_device(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    forward: &SfnnForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &SfnnBackwardWorkspace,
) -> Result<SfnnBackwardStageProfile> {
    sfnn_backward_train_profile_device_with_factorizer(
        ctx,
        batch,
        weights,
        forward,
        loss,
        backward,
        SfnnFactorizerActive::from_available(weights),
    )
}

pub fn sfnn_backward_train_profile_device_with_factorizer(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    forward: &SfnnForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &SfnnBackwardWorkspace,
    factorizer: SfnnFactorizerActive,
) -> Result<SfnnBackwardStageProfile> {
    sfnn_backward_train_profile_device_with_factorizer_and_alpha(
        ctx,
        batch,
        weights,
        forward,
        loss,
        backward,
        factorizer,
        SfnnFactorizerAlpha::ONE,
    )
}

pub fn sfnn_backward_train_profile_device_with_factorizer_and_alpha(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    forward: &SfnnForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &SfnnBackwardWorkspace,
    factorizer: SfnnFactorizerActive,
    factorizer_alpha: SfnnFactorizerAlpha,
) -> Result<SfnnBackwardStageProfile> {
    sfnn_backward_train_profile_device_with_factorizer_alpha_impl(
        ctx,
        batch,
        weights,
        forward,
        loss,
        backward,
        factorizer,
        factorizer_alpha,
        None,
        None,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn sfnn_backward_train_profile_device_with_factorizer_alpha_impl(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    forward: &SfnnForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &SfnnBackwardWorkspace,
    factorizer: SfnnFactorizerActive,
    factorizer_alpha: SfnnFactorizerAlpha,
    residual_count_gates: Option<&F32Buffer>,
    factorizer_axis_confidences: Option<&F32Buffer>,
    zero_parameter_gradients: bool,
) -> Result<SfnnBackwardStageProfile> {
    batch.validate()?;
    weights.validate()?;
    forward.validate()?;
    loss.validate()?;
    backward.validate()?;
    factorizer.validate_for_shape(weights.shape)?;
    factorizer_alpha.validate()?;
    let shape = weights.shape;
    let residual_count_gates = if let Some(gates) = residual_count_gates.filter(|_| factorizer.any()) {
        expect_len("sfnn residual count gates", shape.num_stacks, gates.len())?;
        gates.as_ptr()
    } else {
        std::ptr::null_mut()
    };
    let factorizer_axis_confidences =
        if let Some(confidences) = factorizer_axis_confidences.filter(|_| factorizer.any_axis()) {
            expect_len("sfnn factorizer axis confidences", shape.factorizer_axis_count(), confidences.len())?;
            confidences.as_ptr()
        } else {
            std::ptr::null_mut()
        };
    if forward.layout.shape != shape || backward.layout.shape != shape {
        return Err(CudaCppError::message(format!(
            "SFNN backward shape mismatch: weights={shape:?} forward={:?} backward={:?}",
            forward.layout.shape, backward.layout.shape
        )));
    }
    if forward.layout.batch_size != batch.batch_size
        || loss.layout.batch_size != batch.batch_size
        || backward.layout.batch_size != batch.batch_size
    {
        return Err(CudaCppError::message(format!(
            "SFNN backward batch mismatch: batch={} forward={} loss={} backward={}",
            batch.batch_size, forward.layout.batch_size, loss.layout.batch_size, backward.layout.batch_size
        )));
    }
    if backward.layout.max_active != batch.max_active {
        return Err(CudaCppError::message(format!(
            "SFNN backward max_active mismatch: batch={} backward={}",
            batch.max_active, backward.layout.max_active
        )));
    }
    let (l1fw, has_l1f) = match (&weights.l1fw, &weights.l1fb) {
        (Some(l1fw), Some(_)) if factorizer.shared => (l1fw.as_ptr(), 1),
        (None, None) if factorizer.shared => {
            return Err(CudaCppError::message("SFNN shared factorizer is active but L1 shared tensors are missing"));
        }
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN factorized L1 state is partial")),
    };
    let (l1axw, has_l1ax) = match (&weights.l1axw, &weights.l1axb) {
        (Some(l1axw), Some(_)) if factorizer.any_axis() => (l1axw.as_ptr(), 1),
        (None, None) if factorizer.any_axis() => {
            return Err(CudaCppError::message("SFNN axis factorizer is active but L1 axis tensors are missing"));
        }
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN axis-factorized L1 state is partial")),
    };
    let (l2fw, has_l2f) = match (&weights.l2fw, &weights.l2fb) {
        (Some(l2fw), Some(_)) if factorizer.shared => (l2fw.as_ptr(), 1),
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN factorized L2 state is partial")),
    };
    let (l2axw, has_l2ax) = match (&weights.l2axw, &weights.l2axb) {
        (Some(l2axw), Some(_)) if factorizer.any_axis() => (l2axw.as_ptr(), 1),
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN axis-factorized L2 state is partial")),
    };
    let (l3fw, has_l3f) = match (&weights.l3fw, &weights.l3fb) {
        (Some(l3fw), Some(_)) if factorizer.shared => (l3fw.as_ptr(), 1),
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN factorized L3 state is partial")),
    };
    let (l3axw, has_l3ax) = match (&weights.l3axw, &weights.l3axb) {
        (Some(l3axw), Some(_)) if factorizer.any_axis() => (l3axw.as_ptr(), 1),
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN axis-factorized L3 state is partial")),
    };

    let mut profile_ms = [0.0f32; 7];
    // SAFETY: all device buffers have been length-validated; backend validates device ownership.
    check(unsafe {
        ffi::bulletou_cuda_cpp_sfnn_backward_train_profile_device(
            ctx.as_ptr(),
            shape.input_size,
            shape.ft_size,
            shape.l1_hidden,
            i32::from(shape.l1_skip),
            shape.l2_size,
            shape.num_stacks,
            shape.l1_group_count,
            shape.l1_common_size,
            shape.l1_shard_size,
            shape.factorizer_king_axis_dim,
            shape.factorizer_hand_axis_dim,
            batch.batch_size,
            batch.max_active,
            batch.stm_indices.as_ptr(),
            batch.nstm_indices.as_ptr(),
            batch.buckets.as_ptr(),
            forward.stm_l0.as_ptr(),
            forward.nstm_l0.as_ptr(),
            forward.combined.as_ptr(),
            forward.l1.as_ptr(),
            forward.l2_input.as_ptr(),
            forward.l2.as_ptr(),
            weights.l1w.as_ptr(),
            forward.qat_l1_backward_weights(),
            l1fw,
            has_l1f,
            l1axw,
            has_l1ax,
            weights.l2w.as_ptr(),
            l2fw,
            has_l2f,
            l2axw,
            has_l2ax,
            weights.l3w.as_ptr(),
            l3fw,
            has_l3f,
            l3axw,
            has_l3ax,
            i32::from(factorizer.king_axis),
            i32::from(factorizer.hand_axis),
            i32::from(factorizer.progress_axis),
            i32::from(factorizer.king_hand_pair),
            i32::from(factorizer.king_progress_pair),
            i32::from(factorizer.hand_progress_pair),
            factorizer_alpha.ft,
            factorizer_alpha.shared,
            factorizer_alpha.king_axis,
            factorizer_alpha.hand_axis,
            factorizer_alpha.progress_axis,
            factorizer_alpha.pair,
            residual_count_gates,
            factorizer_axis_confidences,
            loss.mean_output_gradients.as_ptr(),
            backward.l2_gradients.as_ptr(),
            backward.l1_gradients.as_ptr(),
            backward.l2_input_gradients.as_ptr(),
            backward.combined_gradients.as_ptr(),
            backward.stm_l0_gradients.as_ptr(),
            backward.nstm_l0_gradients.as_ptr(),
            backward.stm_l0_pre_gradients.as_ptr(),
            backward.nstm_l0_pre_gradients.as_ptr(),
            backward.l0w_gradients.as_ptr(),
            backward.l0b_gradients.as_ptr(),
            backward.l1w_gradients.as_ptr(),
            backward.l1b_gradients.as_ptr(),
            backward.l1fw_gradients.as_ptr(),
            backward.l1fb_gradients.as_ptr(),
            backward.l1axw_gradients.as_ptr(),
            backward.l1axb_gradients.as_ptr(),
            backward.l2w_gradients.as_ptr(),
            backward.l2b_gradients.as_ptr(),
            backward.l2fw_gradients.as_ptr(),
            backward.l2fb_gradients.as_ptr(),
            backward.l2axw_gradients.as_ptr(),
            backward.l2axb_gradients.as_ptr(),
            backward.l3w_gradients.as_ptr(),
            backward.l3b_gradients.as_ptr(),
            backward.l3fw_gradients.as_ptr(),
            backward.l3fb_gradients.as_ptr(),
            backward.l3axw_gradients.as_ptr(),
            backward.l3axb_gradients.as_ptr(),
            i32::from(zero_parameter_gradients),
            profile_ms.as_mut_ptr(),
            profile_ms.len(),
        )
    })?;
    Ok(SfnnBackwardStageProfile {
        zero_ms: profile_ms[0],
        l3_ms: profile_ms[1],
        l2_ms: profile_ms[2],
        l2_input_ms: profile_ms[3],
        l1_ms: profile_ms[4],
        l0_ms: profile_ms[5],
        total_ms: profile_ms[6],
    })
}

fn sfnn_backward_device_impl(
    ctx: &Context,
    batch: &SfnnForwardDeviceBatch,
    weights: &SfnnForwardDeviceWeights,
    forward: &SfnnForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &SfnnBackwardWorkspace,
    use_train_entry: bool,
    factorizer: SfnnFactorizerActive,
    factorizer_alpha: SfnnFactorizerAlpha,
    residual_count_gates: Option<&F32Buffer>,
    factorizer_axis_confidences: Option<&F32Buffer>,
    entry_weights: Option<&F32Buffer>,
) -> Result<()> {
    batch.validate()?;
    if let Some(w) = entry_weights { expect_len("backward entry weights", batch.batch_size, w.len())?; }
    weights.validate()?;
    forward.validate()?;
    loss.validate()?;
    backward.validate()?;
    factorizer.validate_for_shape(weights.shape)?;
    factorizer_alpha.validate()?;
    let shape = weights.shape;
    let residual_count_gates = if let Some(gates) = residual_count_gates.filter(|_| factorizer.any()) {
        expect_len("sfnn residual count gates", shape.num_stacks, gates.len())?;
        gates.as_ptr()
    } else {
        std::ptr::null_mut()
    };
    let factorizer_axis_confidences =
        if let Some(confidences) = factorizer_axis_confidences.filter(|_| factorizer.any_axis()) {
            expect_len("sfnn factorizer axis confidences", shape.factorizer_axis_count(), confidences.len())?;
            confidences.as_ptr()
        } else {
            std::ptr::null_mut()
        };
    if forward.layout.shape != shape || backward.layout.shape != shape {
        return Err(CudaCppError::message(format!(
            "SFNN backward shape mismatch: weights={shape:?} forward={:?} backward={:?}",
            forward.layout.shape, backward.layout.shape
        )));
    }
    if forward.layout.batch_size != batch.batch_size
        || loss.layout.batch_size != batch.batch_size
        || backward.layout.batch_size != batch.batch_size
    {
        return Err(CudaCppError::message(format!(
            "SFNN backward batch mismatch: batch={} forward={} loss={} backward={}",
            batch.batch_size, forward.layout.batch_size, loss.layout.batch_size, backward.layout.batch_size
        )));
    }
    if backward.layout.max_active != batch.max_active {
        return Err(CudaCppError::message(format!(
            "SFNN backward max_active mismatch: batch={} backward={}",
            batch.max_active, backward.layout.max_active
        )));
    }
    let (l1fw, has_l1f) = match (&weights.l1fw, &weights.l1fb) {
        (Some(l1fw), Some(_)) if factorizer.shared => (l1fw.as_ptr(), 1),
        (None, None) if factorizer.shared => {
            return Err(CudaCppError::message("SFNN shared factorizer is active but L1 shared tensors are missing"));
        }
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN factorized L1 state is partial")),
    };
    let (l1axw, has_l1ax) = match (&weights.l1axw, &weights.l1axb) {
        (Some(l1axw), Some(_)) if factorizer.any_axis() => (l1axw.as_ptr(), 1),
        (None, None) if factorizer.any_axis() => {
            return Err(CudaCppError::message("SFNN axis factorizer is active but L1 axis tensors are missing"));
        }
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN axis-factorized L1 state is partial")),
    };
    let (l2fw, has_l2f) = match (&weights.l2fw, &weights.l2fb) {
        (Some(l2fw), Some(_)) if factorizer.shared => (l2fw.as_ptr(), 1),
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN factorized L2 state is partial")),
    };
    let (l2axw, has_l2ax) = match (&weights.l2axw, &weights.l2axb) {
        (Some(l2axw), Some(_)) if factorizer.any_axis() => (l2axw.as_ptr(), 1),
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN axis-factorized L2 state is partial")),
    };
    let (l3fw, has_l3f) = match (&weights.l3fw, &weights.l3fb) {
        (Some(l3fw), Some(_)) if factorizer.shared => (l3fw.as_ptr(), 1),
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN factorized L3 state is partial")),
    };
    let (l3axw, has_l3ax) = match (&weights.l3axw, &weights.l3axb) {
        (Some(l3axw), Some(_)) if factorizer.any_axis() => (l3axw.as_ptr(), 1),
        (Some(_), Some(_)) | (None, None) => (std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN axis-factorized L3 state is partial")),
    };

    // SAFETY: all device buffers have been length-validated; backend validates device ownership.
    let rc = unsafe {
        if use_train_entry {
            ffi::bulletou_cuda_cpp_sfnn_backward_train_device(
                ctx.as_ptr(),
                shape.input_size,
                shape.ft_size,
                shape.l1_hidden,
                i32::from(shape.l1_skip),
                shape.l2_size,
                shape.num_stacks,
                shape.l1_group_count,
                shape.l1_common_size,
                shape.l1_shard_size,
                shape.factorizer_king_axis_dim,
                shape.factorizer_hand_axis_dim,
                batch.batch_size,
                batch.max_active,
                batch.stm_indices.as_ptr(),
                batch.nstm_indices.as_ptr(),
                batch.buckets.as_ptr(),
                forward.stm_l0.as_ptr(),
                forward.nstm_l0.as_ptr(),
                forward.combined.as_ptr(),
                forward.l1.as_ptr(),
                forward.l2_input.as_ptr(),
                forward.l2.as_ptr(),
                weights.l1w.as_ptr(),
                forward.qat_l1_backward_weights(),
                l1fw,
                has_l1f,
                l1axw,
                has_l1ax,
                weights.l2w.as_ptr(),
                l2fw,
                has_l2f,
                l2axw,
                has_l2ax,
                weights.l3w.as_ptr(),
                l3fw,
                has_l3f,
                l3axw,
                has_l3ax,
                i32::from(factorizer.king_axis),
                i32::from(factorizer.hand_axis),
                i32::from(factorizer.progress_axis),
                i32::from(factorizer.king_hand_pair),
                i32::from(factorizer.king_progress_pair),
                i32::from(factorizer.hand_progress_pair),
                factorizer_alpha.ft,
                factorizer_alpha.shared,
                factorizer_alpha.king_axis,
                factorizer_alpha.hand_axis,
                factorizer_alpha.progress_axis,
                factorizer_alpha.pair,
                residual_count_gates,
                factorizer_axis_confidences,
                loss.mean_output_gradients.as_ptr(),
                backward.l2_gradients.as_ptr(),
                backward.l1_gradients.as_ptr(),
                backward.l2_input_gradients.as_ptr(),
                backward.combined_gradients.as_ptr(),
                backward.stm_l0_gradients.as_ptr(),
                backward.nstm_l0_gradients.as_ptr(),
                backward.stm_l0_pre_gradients.as_ptr(),
                backward.nstm_l0_pre_gradients.as_ptr(),
                backward.l0w_gradients.as_ptr(),
                backward.l0b_gradients.as_ptr(),
                backward.l1w_gradients.as_ptr(),
                backward.l1b_gradients.as_ptr(),
                backward.l1fw_gradients.as_ptr(),
                backward.l1fb_gradients.as_ptr(),
                backward.l1axw_gradients.as_ptr(),
                backward.l1axb_gradients.as_ptr(),
                backward.l2w_gradients.as_ptr(),
                backward.l2b_gradients.as_ptr(),
                backward.l2fw_gradients.as_ptr(),
                backward.l2fb_gradients.as_ptr(),
                backward.l2axw_gradients.as_ptr(),
                backward.l2axb_gradients.as_ptr(),
                backward.l3w_gradients.as_ptr(),
                backward.l3b_gradients.as_ptr(),
                backward.l3fw_gradients.as_ptr(),
                backward.l3fb_gradients.as_ptr(),
                backward.l3axw_gradients.as_ptr(),
                backward.l3axb_gradients.as_ptr(),
                0,
                entry_weights.map_or(std::ptr::null_mut(), |w| w.as_ptr()),
            )
        } else {
            ffi::bulletou_cuda_cpp_sfnn_backward_device(
                ctx.as_ptr(),
                shape.input_size,
                shape.ft_size,
                shape.l1_hidden,
                i32::from(shape.l1_skip),
                shape.l2_size,
                shape.num_stacks,
                shape.l1_group_count,
                shape.l1_common_size,
                shape.l1_shard_size,
                shape.factorizer_king_axis_dim,
                shape.factorizer_hand_axis_dim,
                batch.batch_size,
                batch.max_active,
                batch.stm_indices.as_ptr(),
                batch.nstm_indices.as_ptr(),
                batch.buckets.as_ptr(),
                forward.stm_l0.as_ptr(),
                forward.nstm_l0.as_ptr(),
                forward.combined.as_ptr(),
                forward.l1.as_ptr(),
                forward.l2_input.as_ptr(),
                forward.l2.as_ptr(),
                weights.l1w.as_ptr(),
                forward.qat_l1_backward_weights(),
                l1fw,
                has_l1f,
                l1axw,
                has_l1ax,
                weights.l2w.as_ptr(),
                l2fw,
                has_l2f,
                l2axw,
                has_l2ax,
                weights.l3w.as_ptr(),
                l3fw,
                has_l3f,
                l3axw,
                has_l3ax,
                i32::from(factorizer.king_axis),
                i32::from(factorizer.hand_axis),
                i32::from(factorizer.progress_axis),
                i32::from(factorizer.king_hand_pair),
                i32::from(factorizer.king_progress_pair),
                i32::from(factorizer.hand_progress_pair),
                factorizer_alpha.ft,
                factorizer_alpha.shared,
                factorizer_alpha.king_axis,
                factorizer_alpha.hand_axis,
                factorizer_alpha.progress_axis,
                factorizer_alpha.pair,
                residual_count_gates,
                factorizer_axis_confidences,
                loss.mean_output_gradients.as_ptr(),
                backward.l2_gradients.as_ptr(),
                backward.l1_gradients.as_ptr(),
                backward.l2_input_gradients.as_ptr(),
                backward.combined_gradients.as_ptr(),
                backward.stm_l0_gradients.as_ptr(),
                backward.nstm_l0_gradients.as_ptr(),
                backward.stm_l0_pre_gradients.as_ptr(),
                backward.nstm_l0_pre_gradients.as_ptr(),
                backward.l0w_gradients.as_ptr(),
                backward.l0b_gradients.as_ptr(),
                backward.l1w_gradients.as_ptr(),
                backward.l1b_gradients.as_ptr(),
                backward.l1fw_gradients.as_ptr(),
                backward.l1fb_gradients.as_ptr(),
                backward.l1axw_gradients.as_ptr(),
                backward.l1axb_gradients.as_ptr(),
                backward.l2w_gradients.as_ptr(),
                backward.l2b_gradients.as_ptr(),
                backward.l2fw_gradients.as_ptr(),
                backward.l2fb_gradients.as_ptr(),
                backward.l2axw_gradients.as_ptr(),
                backward.l2axb_gradients.as_ptr(),
                backward.l3w_gradients.as_ptr(),
                backward.l3b_gradients.as_ptr(),
                backward.l3fw_gradients.as_ptr(),
                backward.l3fb_gradients.as_ptr(),
                backward.l3axw_gradients.as_ptr(),
                backward.l3axb_gradients.as_ptr(),
            )
        }
    };
    check(rc)
}

#[derive(Debug)]
pub struct RangerParamState {
    pub momentum: F32Buffer,
    pub velocity: F32Buffer,
    pub slow_params: F32Buffer,
}

#[derive(Debug, Clone, Copy)]
pub struct RangerParamHostState<'a> {
    pub momentum: &'a [f32],
    /// RAdam second moment; for SGD, the FP32 weight-update remainder.
    pub velocity: &'a [f32],
    pub slow_params: &'a [f32],
}

#[derive(Debug, Clone, PartialEq)]
pub struct RangerParamStateReadback {
    pub momentum: Vec<f32>,
    /// RAdam second moment; for SGD, the FP32 weight-update remainder.
    pub velocity: Vec<f32>,
    pub slow_params: Vec<f32>,
}

impl RangerParamHostState<'_> {
    fn validate(self, len: usize, name: &'static str) -> Result<()> {
        expect_len(name, len, self.momentum.len())?;
        expect_len(name, len, self.velocity.len())?;
        expect_len(name, len, self.slow_params.len())
    }
}

impl RangerParamState {
    pub fn from_host_weights(ctx: &Context, weights: &[f32]) -> Result<Self> {
        let momentum = F32Buffer::new(ctx, weights.len())?;
        momentum.fill(ctx, 0.0)?;
        let velocity = F32Buffer::new(ctx, weights.len())?;
        velocity.fill(ctx, 0.0)?;
        let slow_params = F32Buffer::from_host(ctx, weights)?;
        Ok(Self { momentum, velocity, slow_params })
    }

    pub fn from_host_state(ctx: &Context, len: usize, state: RangerParamHostState<'_>) -> Result<Self> {
        state.validate(len, "optimizer state")?;
        Ok(Self {
            momentum: F32Buffer::from_host(ctx, state.momentum)?,
            velocity: F32Buffer::from_host(ctx, state.velocity)?,
            slow_params: F32Buffer::from_host(ctx, state.slow_params)?,
        })
    }

    pub fn upload(&self, ctx: &Context, len: usize, state: RangerParamHostState<'_>) -> Result<()> {
        state.validate(len, "optimizer state")?;
        self.validate(len, "optimizer state")?;
        self.momentum.upload(ctx, state.momentum)?;
        self.velocity.upload(ctx, state.velocity)?;
        self.slow_params.upload(ctx, state.slow_params)
    }

    pub fn download(&self, ctx: &Context) -> Result<RangerParamStateReadback> {
        Ok(RangerParamStateReadback {
            momentum: self.momentum.download(ctx)?,
            velocity: self.velocity.download(ctx)?,
            slow_params: self.slow_params.download(ctx)?,
        })
    }

    pub fn try_clone_device(&self, ctx: &Context) -> Result<Self> {
        Ok(Self {
            momentum: self.momentum.try_clone_device(ctx)?,
            velocity: self.velocity.try_clone_device(ctx)?,
            slow_params: self.slow_params.try_clone_device(ctx)?,
        })
    }

    pub fn copy_from_device(&self, ctx: &Context, src: &Self) -> Result<()> {
        self.momentum.copy_from(ctx, &src.momentum)?;
        self.velocity.copy_from(ctx, &src.velocity)?;
        self.slow_params.copy_from(ctx, &src.slow_params)
    }

    fn validate(&self, len: usize, name: &'static str) -> Result<()> {
        expect_len(name, len, self.momentum.len())?;
        expect_len(name, len, self.velocity.len())?;
        expect_len(name, len, self.slow_params.len())
    }
}

#[derive(Debug)]
pub struct NnueRangerOptimizerStates {
    pub l0w: RangerParamState,
    pub l0b: RangerParamState,
    pub l1w: RangerParamState,
    pub l1b: RangerParamState,
    pub l2w: RangerParamState,
    pub l2b: RangerParamState,
    pub outw: RangerParamState,
    pub outb: RangerParamState,
}

#[derive(Debug, Clone, Copy)]
pub struct NnueRangerOptimizerHostStates<'a> {
    pub l0w: RangerParamHostState<'a>,
    pub l0b: RangerParamHostState<'a>,
    pub l1w: RangerParamHostState<'a>,
    pub l1b: RangerParamHostState<'a>,
    pub l2w: RangerParamHostState<'a>,
    pub l2b: RangerParamHostState<'a>,
    pub outw: RangerParamHostState<'a>,
    pub outb: RangerParamHostState<'a>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NnueRangerOptimizerStatesReadback {
    pub l0w: RangerParamStateReadback,
    pub l0b: RangerParamStateReadback,
    pub l1w: RangerParamStateReadback,
    pub l1b: RangerParamStateReadback,
    pub l2w: RangerParamStateReadback,
    pub l2b: RangerParamStateReadback,
    pub outw: RangerParamStateReadback,
    pub outb: RangerParamStateReadback,
}

impl NnueRangerOptimizerStates {
    pub fn from_host_weights(ctx: &Context, weights: NnueForwardHostWeights<'_>) -> Result<Self> {
        weights.validate()?;
        Ok(Self {
            l0w: RangerParamState::from_host_weights(ctx, weights.l0w)?,
            l0b: RangerParamState::from_host_weights(ctx, weights.l0b)?,
            l1w: RangerParamState::from_host_weights(ctx, weights.l1w)?,
            l1b: RangerParamState::from_host_weights(ctx, weights.l1b)?,
            l2w: RangerParamState::from_host_weights(ctx, weights.l2w)?,
            l2b: RangerParamState::from_host_weights(ctx, weights.l2b)?,
            outw: RangerParamState::from_host_weights(ctx, weights.outw)?,
            outb: RangerParamState::from_host_weights(ctx, weights.outb)?,
        })
    }

    pub fn from_host_states(
        ctx: &Context,
        shape: NnueForwardShape,
        states: NnueRangerOptimizerHostStates<'_>,
    ) -> Result<Self> {
        validate_nnue_shape(shape)?;
        let l0w_len = nnue_l0w_len(shape)?;
        let l1w_len = checked_product("l1w", &[shape.l1, 2, shape.l2])?;
        let l2w_len = checked_product("l2w", &[shape.l2, shape.l3])?;
        Ok(Self {
            l0w: RangerParamState::from_host_state(ctx, l0w_len, states.l0w)?,
            l0b: RangerParamState::from_host_state(ctx, shape.l1, states.l0b)?,
            l1w: RangerParamState::from_host_state(ctx, l1w_len, states.l1w)?,
            l1b: RangerParamState::from_host_state(ctx, shape.l2, states.l1b)?,
            l2w: RangerParamState::from_host_state(ctx, l2w_len, states.l2w)?,
            l2b: RangerParamState::from_host_state(ctx, shape.l3, states.l2b)?,
            outw: RangerParamState::from_host_state(ctx, shape.l3, states.outw)?,
            outb: RangerParamState::from_host_state(ctx, 1, states.outb)?,
        })
    }

    pub fn download(&self, ctx: &Context) -> Result<NnueRangerOptimizerStatesReadback> {
        Ok(NnueRangerOptimizerStatesReadback {
            l0w: self.l0w.download(ctx)?,
            l0b: self.l0b.download(ctx)?,
            l1w: self.l1w.download(ctx)?,
            l1b: self.l1b.download(ctx)?,
            l2w: self.l2w.download(ctx)?,
            l2b: self.l2b.download(ctx)?,
            outw: self.outw.download(ctx)?,
            outb: self.outb.download(ctx)?,
        })
    }

    fn validate(&self, shape: NnueForwardShape) -> Result<()> {
        self.l0w.validate(nnue_l0w_len(shape)?, "optimizer l0w")?;
        self.l0b.validate(shape.l1, "optimizer l0b")?;
        self.l1w.validate(checked_product("l1w", &[shape.l1, 2, shape.l2])?, "optimizer l1w")?;
        self.l1b.validate(shape.l2, "optimizer l1b")?;
        self.l2w.validate(checked_product("l2w", &[shape.l2, shape.l3])?, "optimizer l2w")?;
        self.l2b.validate(shape.l3, "optimizer l2b")?;
        self.outw.validate(shape.l3, "optimizer outw")?;
        self.outb.validate(1, "optimizer outb")
    }
}

#[derive(Debug)]
pub struct SfnnRangerOptimizerStates {
    pub l0w: RangerParamState,
    pub l0b: RangerParamState,
    pub l1w: RangerParamState,
    pub l1b: RangerParamState,
    pub l1fw: Option<RangerParamState>,
    pub l1fb: Option<RangerParamState>,
    pub l1axw: Option<RangerParamState>,
    pub l1axb: Option<RangerParamState>,
    pub l2w: RangerParamState,
    pub l2b: RangerParamState,
    pub l2fw: Option<RangerParamState>,
    pub l2fb: Option<RangerParamState>,
    pub l2axw: Option<RangerParamState>,
    pub l2axb: Option<RangerParamState>,
    pub l3w: RangerParamState,
    pub l3b: RangerParamState,
    pub l3fw: Option<RangerParamState>,
    pub l3fb: Option<RangerParamState>,
    pub l3axw: Option<RangerParamState>,
    pub l3axb: Option<RangerParamState>,
}

#[derive(Debug, Clone, Copy)]
pub struct SfnnRangerOptimizerHostStates<'a> {
    pub l0w: RangerParamHostState<'a>,
    pub l0b: RangerParamHostState<'a>,
    pub l1w: RangerParamHostState<'a>,
    pub l1b: RangerParamHostState<'a>,
    pub l1fw: Option<RangerParamHostState<'a>>,
    pub l1fb: Option<RangerParamHostState<'a>>,
    pub l1axw: Option<RangerParamHostState<'a>>,
    pub l1axb: Option<RangerParamHostState<'a>>,
    pub l2w: RangerParamHostState<'a>,
    pub l2b: RangerParamHostState<'a>,
    pub l2fw: Option<RangerParamHostState<'a>>,
    pub l2fb: Option<RangerParamHostState<'a>>,
    pub l2axw: Option<RangerParamHostState<'a>>,
    pub l2axb: Option<RangerParamHostState<'a>>,
    pub l3w: RangerParamHostState<'a>,
    pub l3b: RangerParamHostState<'a>,
    pub l3fw: Option<RangerParamHostState<'a>>,
    pub l3fb: Option<RangerParamHostState<'a>>,
    pub l3axw: Option<RangerParamHostState<'a>>,
    pub l3axb: Option<RangerParamHostState<'a>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SfnnRangerOptimizerStatesReadback {
    pub l0w: RangerParamStateReadback,
    pub l0b: RangerParamStateReadback,
    pub l1w: RangerParamStateReadback,
    pub l1b: RangerParamStateReadback,
    pub l1fw: Option<RangerParamStateReadback>,
    pub l1fb: Option<RangerParamStateReadback>,
    pub l1axw: Option<RangerParamStateReadback>,
    pub l1axb: Option<RangerParamStateReadback>,
    pub l2w: RangerParamStateReadback,
    pub l2b: RangerParamStateReadback,
    pub l2fw: Option<RangerParamStateReadback>,
    pub l2fb: Option<RangerParamStateReadback>,
    pub l2axw: Option<RangerParamStateReadback>,
    pub l2axb: Option<RangerParamStateReadback>,
    pub l3w: RangerParamStateReadback,
    pub l3b: RangerParamStateReadback,
    pub l3fw: Option<RangerParamStateReadback>,
    pub l3fb: Option<RangerParamStateReadback>,
    pub l3axw: Option<RangerParamStateReadback>,
    pub l3axb: Option<RangerParamStateReadback>,
}

fn clone_optional_ranger_device(ctx: &Context, src: &Option<RangerParamState>) -> Result<Option<RangerParamState>> {
    src.as_ref().map(|state| state.try_clone_device(ctx)).transpose()
}

fn copy_optional_ranger_device(
    ctx: &Context,
    label: &str,
    dst: &Option<RangerParamState>,
    src: &Option<RangerParamState>,
) -> Result<()> {
    match (dst, src) {
        (Some(dst), Some(src)) => dst.copy_from_device(ctx, src),
        (None, None) => Ok(()),
        (Some(_), None) => {
            Err(CudaCppError::message(format!("{label}: destination state exists but source is absent")))
        }
        (None, Some(_)) => {
            Err(CudaCppError::message(format!("{label}: source state exists but destination is absent")))
        }
    }
}

fn upload_optional_ranger_host(
    ctx: &Context,
    label: &str,
    dst: &Option<RangerParamState>,
    len: usize,
    state: Option<RangerParamHostState<'_>>,
) -> Result<()> {
    match (dst, state) {
        (Some(dst), Some(state)) => dst.upload(ctx, len, state),
        (None, None) => Ok(()),
        (Some(_), None) => {
            Err(CudaCppError::message(format!("{label}: destination state exists but host state is absent")))
        }
        (None, Some(_)) => {
            Err(CudaCppError::message(format!("{label}: host state exists but destination state is absent")))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KpptTableShape {
    pub input_size: usize,
}

impl KpptTableShape {
    pub fn table_w_len(self) -> usize {
        self.input_size
    }

    pub fn table_b_len(self) -> usize {
        1
    }

    pub fn outw_len(self) -> usize {
        2
    }

    pub fn outb_len(self) -> usize {
        1
    }
}

#[derive(Debug, Clone, Copy)]
pub struct KpptTableForwardHostBatch<'a> {
    pub stm_indices: &'a [i32],
    pub nstm_indices: &'a [i32],
    pub batch_size: usize,
    pub max_active: usize,
}

impl KpptTableForwardHostBatch<'_> {
    pub fn validate(self) -> Result<()> {
        if self.batch_size == 0 {
            return Err(CudaCppError::message("KPPT table batch_size must be greater than zero"));
        }
        if self.max_active == 0 {
            return Err(CudaCppError::message("KPPT table max_active must be greater than zero"));
        }
        let sparse_len = self
            .batch_size
            .checked_mul(self.max_active)
            .ok_or_else(|| CudaCppError::message("KPPT table sparse batch length overflow"))?;
        expect_len("kppt table stm_indices", sparse_len, self.stm_indices.len())?;
        expect_len("kppt table nstm_indices", sparse_len, self.nstm_indices.len())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct KpptTableForwardHostWeights<'a> {
    pub shape: KpptTableShape,
    pub table_w: &'a [f32],
    pub table_b: &'a [f32],
    pub outw: &'a [f32],
    pub outb: &'a [f32],
}

impl KpptTableForwardHostWeights<'_> {
    pub fn validate(self) -> Result<()> {
        validate_kppt_table_shape(self.shape)?;
        expect_len("kppt table_w", self.shape.table_w_len(), self.table_w.len())?;
        expect_len("kppt table_b", self.shape.table_b_len(), self.table_b.len())?;
        expect_len("kppt outw", self.shape.outw_len(), self.outw.len())?;
        expect_len("kppt outb", self.shape.outb_len(), self.outb.len())
    }
}

#[derive(Debug)]
pub struct KpptTableForwardDeviceBatch {
    pub batch_size: usize,
    pub max_active: usize,
    pub stm_indices: I32Buffer,
    pub nstm_indices: I32Buffer,
}

impl KpptTableForwardDeviceBatch {
    pub fn from_host(ctx: &Context, batch: KpptTableForwardHostBatch<'_>) -> Result<Self> {
        batch.validate()?;
        Ok(Self {
            batch_size: batch.batch_size,
            max_active: batch.max_active,
            stm_indices: I32Buffer::from_host(ctx, batch.stm_indices)?,
            nstm_indices: I32Buffer::from_host(ctx, batch.nstm_indices)?,
        })
    }

    fn validate(&self) -> Result<()> {
        if self.batch_size == 0 {
            return Err(CudaCppError::message("KPPT table device batch_size must be greater than zero"));
        }
        if self.max_active == 0 {
            return Err(CudaCppError::message("KPPT table device max_active must be greater than zero"));
        }
        let sparse_len = self
            .batch_size
            .checked_mul(self.max_active)
            .ok_or_else(|| CudaCppError::message("KPPT table sparse batch length overflow"))?;
        expect_len("kppt table device stm_indices", sparse_len, self.stm_indices.len())?;
        expect_len("kppt table device nstm_indices", sparse_len, self.nstm_indices.len())
    }
}

#[derive(Debug)]
pub struct KpptTableForwardDeviceWeights {
    pub shape: KpptTableShape,
    pub table_w: F32Buffer,
    pub table_b: F32Buffer,
    pub outw: F32Buffer,
    pub outb: F32Buffer,
}

impl KpptTableForwardDeviceWeights {
    pub fn from_host(ctx: &Context, weights: KpptTableForwardHostWeights<'_>) -> Result<Self> {
        weights.validate()?;
        Ok(Self {
            shape: weights.shape,
            table_w: F32Buffer::from_host(ctx, weights.table_w)?,
            table_b: F32Buffer::from_host(ctx, weights.table_b)?,
            outw: F32Buffer::from_host(ctx, weights.outw)?,
            outb: F32Buffer::from_host(ctx, weights.outb)?,
        })
    }

    fn validate(&self) -> Result<()> {
        validate_kppt_table_shape(self.shape)?;
        expect_len("kppt device table_w", self.shape.table_w_len(), self.table_w.len())?;
        expect_len("kppt device table_b", self.shape.table_b_len(), self.table_b.len())?;
        expect_len("kppt device outw", self.shape.outw_len(), self.outw.len())?;
        expect_len("kppt device outb", self.shape.outb_len(), self.outb.len())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KpptTableForwardWorkspaceLayout {
    pub shape: KpptTableShape,
    pub batch_size: usize,
}

impl KpptTableForwardWorkspaceLayout {
    pub fn new(shape: KpptTableShape, batch_size: usize) -> Self {
        Self { shape, batch_size }
    }

    pub fn stm_eval_len(self) -> usize {
        self.batch_size
    }

    pub fn nstm_eval_len(self) -> usize {
        self.batch_size
    }

    pub fn output_len(self) -> usize {
        self.batch_size
    }

    fn validate(self) -> Result<()> {
        validate_kppt_table_shape(self.shape)?;
        if self.batch_size == 0 {
            Err(CudaCppError::message("KPPT table workspace batch_size must be greater than zero"))
        } else {
            Ok(())
        }
    }
}

#[derive(Debug)]
pub struct KpptTableForwardWorkspace {
    pub layout: KpptTableForwardWorkspaceLayout,
    pub stm_eval: F32Buffer,
    pub nstm_eval: F32Buffer,
    pub output: F32Buffer,
}

impl KpptTableForwardWorkspace {
    pub fn new(ctx: &Context, layout: KpptTableForwardWorkspaceLayout) -> Result<Self> {
        layout.validate()?;
        Ok(Self {
            layout,
            stm_eval: F32Buffer::new(ctx, layout.stm_eval_len())?,
            nstm_eval: F32Buffer::new(ctx, layout.nstm_eval_len())?,
            output: F32Buffer::new(ctx, layout.output_len())?,
        })
    }

    fn validate(&self) -> Result<()> {
        self.layout.validate()?;
        expect_len("kppt workspace stm_eval", self.layout.stm_eval_len(), self.stm_eval.len())?;
        expect_len("kppt workspace nstm_eval", self.layout.nstm_eval_len(), self.nstm_eval.len())?;
        expect_len("kppt workspace output", self.layout.output_len(), self.output.len())
    }
}

pub fn kppt_table_forward_device(
    ctx: &Context,
    batch: &KpptTableForwardDeviceBatch,
    weights: &KpptTableForwardDeviceWeights,
    workspace: &KpptTableForwardWorkspace,
) -> Result<()> {
    batch.validate()?;
    weights.validate()?;
    workspace.validate()?;
    if workspace.layout.shape != weights.shape {
        return Err(CudaCppError::message(format!(
            "KPPT table workspace shape mismatch: workspace={:?} weights={:?}",
            workspace.layout.shape, weights.shape
        )));
    }
    if workspace.layout.batch_size != batch.batch_size {
        return Err(CudaCppError::message(format!(
            "KPPT table workspace batch mismatch: workspace={} batch={}",
            workspace.layout.batch_size, batch.batch_size
        )));
    }
    // SAFETY: all device buffers have been length-validated; backend validates device ownership.
    check(unsafe {
        ffi::bulletou_cuda_cpp_kppt_forward_device(
            ctx.as_ptr(),
            weights.shape.input_size,
            batch.batch_size,
            batch.max_active,
            batch.stm_indices.as_ptr(),
            batch.nstm_indices.as_ptr(),
            weights.table_w.as_ptr(),
            weights.table_b.as_ptr(),
            weights.outw.as_ptr(),
            weights.outb.as_ptr(),
            workspace.stm_eval.as_ptr(),
            workspace.nstm_eval.as_ptr(),
            workspace.output.as_ptr(),
        )
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KpptTableBackwardWorkspaceLayout {
    pub shape: KpptTableShape,
    pub batch_size: usize,
    pub max_active: usize,
}

impl KpptTableBackwardWorkspaceLayout {
    pub fn new(shape: KpptTableShape, batch_size: usize, max_active: usize) -> Self {
        Self { shape, batch_size, max_active }
    }

    pub fn table_w_gradients_len(self) -> usize {
        self.shape.table_w_len()
    }

    pub fn table_b_gradients_len(self) -> usize {
        self.shape.table_b_len()
    }

    pub fn outw_gradients_len(self) -> usize {
        self.shape.outw_len()
    }

    pub fn outb_gradients_len(self) -> usize {
        self.shape.outb_len()
    }

    fn validate(self) -> Result<()> {
        validate_kppt_table_shape(self.shape)?;
        if self.batch_size == 0 {
            Err(CudaCppError::message("KPPT table backward batch_size must be greater than zero"))
        } else if self.max_active == 0 {
            Err(CudaCppError::message("KPPT table backward max_active must be greater than zero"))
        } else {
            Ok(())
        }
    }
}

#[derive(Debug)]
pub struct KpptTableBackwardWorkspace {
    pub layout: KpptTableBackwardWorkspaceLayout,
    pub table_w_gradients: F32Buffer,
    pub table_b_gradients: F32Buffer,
    pub outw_gradients: F32Buffer,
    pub outb_gradients: F32Buffer,
}

impl KpptTableBackwardWorkspace {
    pub fn new(ctx: &Context, layout: KpptTableBackwardWorkspaceLayout) -> Result<Self> {
        layout.validate()?;
        Ok(Self {
            layout,
            table_w_gradients: F32Buffer::new(ctx, layout.table_w_gradients_len())?,
            table_b_gradients: F32Buffer::new(ctx, layout.table_b_gradients_len())?,
            outw_gradients: F32Buffer::new(ctx, layout.outw_gradients_len())?,
            outb_gradients: F32Buffer::new(ctx, layout.outb_gradients_len())?,
        })
    }

    fn validate(&self) -> Result<()> {
        self.layout.validate()?;
        expect_len(
            "kppt backward table_w_gradients",
            self.layout.table_w_gradients_len(),
            self.table_w_gradients.len(),
        )?;
        expect_len(
            "kppt backward table_b_gradients",
            self.layout.table_b_gradients_len(),
            self.table_b_gradients.len(),
        )?;
        expect_len("kppt backward outw_gradients", self.layout.outw_gradients_len(), self.outw_gradients.len())?;
        expect_len("kppt backward outb_gradients", self.layout.outb_gradients_len(), self.outb_gradients.len())
    }
}

pub fn kppt_table_backward_device(
    ctx: &Context,
    batch: &KpptTableForwardDeviceBatch,
    weights: &KpptTableForwardDeviceWeights,
    forward: &KpptTableForwardWorkspace,
    loss: &ScalarLossWorkspace,
    backward: &KpptTableBackwardWorkspace,
) -> Result<()> {
    batch.validate()?;
    weights.validate()?;
    forward.validate()?;
    loss.validate()?;
    backward.validate()?;
    let shape = weights.shape;
    if forward.layout.shape != shape || backward.layout.shape != shape {
        return Err(CudaCppError::message(format!(
            "KPPT table backward shape mismatch: weights={shape:?} forward={:?} backward={:?}",
            forward.layout.shape, backward.layout.shape
        )));
    }
    if forward.layout.batch_size != batch.batch_size
        || loss.layout.batch_size != batch.batch_size
        || backward.layout.batch_size != batch.batch_size
    {
        return Err(CudaCppError::message(format!(
            "KPPT table backward batch mismatch: batch={} forward={} loss={} backward={}",
            batch.batch_size, forward.layout.batch_size, loss.layout.batch_size, backward.layout.batch_size
        )));
    }
    if backward.layout.max_active != batch.max_active {
        return Err(CudaCppError::message(format!(
            "KPPT table backward max_active mismatch: batch={} backward={}",
            batch.max_active, backward.layout.max_active
        )));
    }
    // SAFETY: all device buffers have been length-validated; backend validates device ownership.
    check(unsafe {
        ffi::bulletou_cuda_cpp_kppt_backward_device(
            ctx.as_ptr(),
            shape.input_size,
            batch.batch_size,
            batch.max_active,
            batch.stm_indices.as_ptr(),
            batch.nstm_indices.as_ptr(),
            forward.stm_eval.as_ptr(),
            forward.nstm_eval.as_ptr(),
            weights.outw.as_ptr(),
            loss.mean_output_gradients.as_ptr(),
            backward.table_w_gradients.as_ptr(),
            backward.table_b_gradients.as_ptr(),
            backward.outw_gradients.as_ptr(),
            backward.outb_gradients.as_ptr(),
        )
    })
}

#[derive(Debug, Clone, Copy)]
pub struct KpptTableTrainStepHostBatch<'a> {
    pub stm_indices: &'a [i32],
    pub nstm_indices: &'a [i32],
    pub targets: &'a [f32],
    pub entry_weights: &'a [f32],
    pub batch_size: usize,
    pub max_active: usize,
}

impl<'a> KpptTableTrainStepHostBatch<'a> {
    fn forward_batch(self) -> KpptTableForwardHostBatch<'a> {
        KpptTableForwardHostBatch {
            stm_indices: self.stm_indices,
            nstm_indices: self.nstm_indices,
            batch_size: self.batch_size,
            max_active: self.max_active,
        }
    }

    pub fn validate(self) -> Result<()> {
        self.forward_batch().validate()?;
        expect_len("kppt train targets", self.batch_size, self.targets.len())?;
        expect_len("kppt train entry_weights", self.batch_size, self.entry_weights.len())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct KpptTableTrainWeightsReadback {
    pub table_w: Vec<f32>,
    pub table_b: Vec<f32>,
    pub outw: Vec<f32>,
    pub outb: Vec<f32>,
}

#[derive(Debug)]
pub struct KpptTableRangerOptimizerStates {
    pub table_w: RangerParamState,
    pub table_b: RangerParamState,
    pub outw: RangerParamState,
    pub outb: RangerParamState,
}

#[derive(Debug, Clone, Copy)]
pub struct KpptTableRangerOptimizerHostStates<'a> {
    pub table_w: RangerParamHostState<'a>,
    pub table_b: RangerParamHostState<'a>,
    pub outw: RangerParamHostState<'a>,
    pub outb: RangerParamHostState<'a>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct KpptTableRangerOptimizerStatesReadback {
    pub table_w: RangerParamStateReadback,
    pub table_b: RangerParamStateReadback,
    pub outw: RangerParamStateReadback,
    pub outb: RangerParamStateReadback,
}

impl KpptTableRangerOptimizerStates {
    pub fn from_host_weights(ctx: &Context, weights: KpptTableForwardHostWeights<'_>) -> Result<Self> {
        weights.validate()?;
        Ok(Self {
            table_w: RangerParamState::from_host_weights(ctx, weights.table_w)?,
            table_b: RangerParamState::from_host_weights(ctx, weights.table_b)?,
            outw: RangerParamState::from_host_weights(ctx, weights.outw)?,
            outb: RangerParamState::from_host_weights(ctx, weights.outb)?,
        })
    }

    pub fn from_host_states(
        ctx: &Context,
        shape: KpptTableShape,
        states: KpptTableRangerOptimizerHostStates<'_>,
    ) -> Result<Self> {
        validate_kppt_table_shape(shape)?;
        Ok(Self {
            table_w: RangerParamState::from_host_state(ctx, shape.table_w_len(), states.table_w)?,
            table_b: RangerParamState::from_host_state(ctx, shape.table_b_len(), states.table_b)?,
            outw: RangerParamState::from_host_state(ctx, shape.outw_len(), states.outw)?,
            outb: RangerParamState::from_host_state(ctx, shape.outb_len(), states.outb)?,
        })
    }

    pub fn download(&self, ctx: &Context) -> Result<KpptTableRangerOptimizerStatesReadback> {
        Ok(KpptTableRangerOptimizerStatesReadback {
            table_w: self.table_w.download(ctx)?,
            table_b: self.table_b.download(ctx)?,
            outw: self.outw.download(ctx)?,
            outb: self.outb.download(ctx)?,
        })
    }

    fn validate(&self, shape: KpptTableShape) -> Result<()> {
        self.table_w.validate(shape.table_w_len(), "optimizer kppt table_w")?;
        self.table_b.validate(shape.table_b_len(), "optimizer kppt table_b")?;
        self.outw.validate(shape.outw_len(), "optimizer kppt outw")?;
        self.outb.validate(shape.outb_len(), "optimizer kppt outb")
    }
}

#[derive(Debug)]
pub struct KpptTableTrainStepRunner {
    pub shape: KpptTableShape,
    pub batch_size: usize,
    pub max_active: usize,
    pub device_batch: KpptTableForwardDeviceBatch,
    pub targets: F32Buffer,
    pub entry_weights: F32Buffer,
    pub weights: KpptTableForwardDeviceWeights,
    pub optimizer_states: KpptTableRangerOptimizerStates,
    pub forward_workspace: KpptTableForwardWorkspace,
    pub loss_workspace: ScalarLossWorkspace,
    pub backward_workspace: KpptTableBackwardWorkspace,
}

impl KpptTableTrainStepRunner {
    pub fn new(
        ctx: &Context,
        initial_weights: KpptTableForwardHostWeights<'_>,
        batch_size: usize,
        max_active: usize,
    ) -> Result<Self> {
        let optimizer_states = KpptTableRangerOptimizerStates::from_host_weights(ctx, initial_weights)?;
        Self::with_device_optimizer_states(ctx, initial_weights, optimizer_states, batch_size, max_active)
    }

    pub fn with_optimizer_states(
        ctx: &Context,
        initial_weights: KpptTableForwardHostWeights<'_>,
        optimizer_states: KpptTableRangerOptimizerHostStates<'_>,
        batch_size: usize,
        max_active: usize,
    ) -> Result<Self> {
        let optimizer_states =
            KpptTableRangerOptimizerStates::from_host_states(ctx, initial_weights.shape, optimizer_states)?;
        Self::with_device_optimizer_states(ctx, initial_weights, optimizer_states, batch_size, max_active)
    }

    fn with_device_optimizer_states(
        ctx: &Context,
        initial_weights: KpptTableForwardHostWeights<'_>,
        optimizer_states: KpptTableRangerOptimizerStates,
        batch_size: usize,
        max_active: usize,
    ) -> Result<Self> {
        initial_weights.validate()?;
        if batch_size == 0 {
            return Err(CudaCppError::message("KPPT table train-step batch_size must be greater than zero"));
        }
        if max_active == 0 {
            return Err(CudaCppError::message("KPPT table train-step max_active must be greater than zero"));
        }

        let shape = initial_weights.shape;
        let sparse_len = batch_size
            .checked_mul(max_active)
            .ok_or_else(|| CudaCppError::message("KPPT table train-step sparse length overflow"))?;
        Ok(Self {
            shape,
            batch_size,
            max_active,
            device_batch: KpptTableForwardDeviceBatch {
                batch_size,
                max_active,
                stm_indices: I32Buffer::new(ctx, sparse_len)?,
                nstm_indices: I32Buffer::new(ctx, sparse_len)?,
            },
            targets: F32Buffer::new(ctx, batch_size)?,
            entry_weights: F32Buffer::new(ctx, batch_size)?,
            weights: KpptTableForwardDeviceWeights::from_host(ctx, initial_weights)?,
            optimizer_states,
            forward_workspace: KpptTableForwardWorkspace::new(
                ctx,
                KpptTableForwardWorkspaceLayout::new(shape, batch_size),
            )?,
            loss_workspace: ScalarLossWorkspace::new(ctx, ScalarLossWorkspaceLayout::new(batch_size))?,
            backward_workspace: KpptTableBackwardWorkspace::new(
                ctx,
                KpptTableBackwardWorkspaceLayout::new(shape, batch_size, max_active),
            )?,
        })
    }

    pub fn step(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: KpptTableTrainStepHostBatch<'_>,
    ) -> Result<ScalarLossReadback> {
        self.step_no_readback(ctx, params, loss_kind, output_inv_scale, batch)?;
        self.read_loss(ctx)
    }

    pub fn step_no_readback(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: KpptTableTrainStepHostBatch<'_>,
    ) -> Result<()> {
        self.step_no_readback_with_loss_finalize(ctx, params, loss_kind, output_inv_scale, batch, true)
    }

    pub fn step_no_readback_with_loss_finalize(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: KpptTableTrainStepHostBatch<'_>,
        finalize_loss: bool,
    ) -> Result<()> {
        self.validate()?;
        batch.validate()?;
        if batch.batch_size != self.batch_size || batch.max_active != self.max_active {
            return Err(CudaCppError::message(format!(
                "KPPT table train-step batch layout mismatch: got batch_size={} max_active={}, expected batch_size={} max_active={}",
                batch.batch_size, batch.max_active, self.batch_size, self.max_active
            )));
        }

        self.device_batch.stm_indices.upload(ctx, batch.stm_indices)?;
        self.device_batch.nstm_indices.upload(ctx, batch.nstm_indices)?;
        self.targets.upload(ctx, batch.targets)?;
        self.entry_weights.upload(ctx, batch.entry_weights)?;

        kppt_table_forward_device(ctx, &self.device_batch, &self.weights, &self.forward_workspace)?;
        scalar_loss_device_from_buffers_with_finalize(
            ctx,
            loss_kind,
            output_inv_scale,
            self.batch_size,
            &self.forward_workspace.output,
            &self.targets,
            &self.entry_weights,
            &self.loss_workspace,
            finalize_loss,
        )?;
        kppt_table_backward_device(
            ctx,
            &self.device_batch,
            &self.weights,
            &self.forward_workspace,
            &self.loss_workspace,
            &self.backward_workspace,
        )?;
        self.update_weights(ctx, params)
    }

    pub fn read_loss(&self, ctx: &Context) -> Result<ScalarLossReadback> {
        self.loss_workspace.download(ctx)
    }

    pub fn read_weights(&self, ctx: &Context) -> Result<KpptTableTrainWeightsReadback> {
        Ok(KpptTableTrainWeightsReadback {
            table_w: self.weights.table_w.download(ctx)?,
            table_b: self.weights.table_b.download(ctx)?,
            outw: self.weights.outw.download(ctx)?,
            outb: self.weights.outb.download(ctx)?,
        })
    }

    pub fn read_optimizer_states(&self, ctx: &Context) -> Result<KpptTableRangerOptimizerStatesReadback> {
        self.optimizer_states.download(ctx)
    }

    fn validate(&self) -> Result<()> {
        validate_kppt_table_shape(self.shape)?;
        self.device_batch.validate()?;
        self.weights.validate()?;
        self.optimizer_states.validate(self.shape)?;
        self.forward_workspace.validate()?;
        self.loss_workspace.validate()?;
        self.backward_workspace.validate()?;
        expect_len("kppt train targets", self.batch_size, self.targets.len())?;
        expect_len("kppt train entry_weights", self.batch_size, self.entry_weights.len())
    }

    fn update_weights(&mut self, ctx: &Context, params: RangerUpdateParams) -> Result<()> {
        update_param_group(
            ctx,
            params,
            &self.backward_workspace.table_w_gradients,
            &self.weights.table_w,
            &self.optimizer_states.table_w,
        )?;
        update_param_group(
            ctx,
            params,
            &self.backward_workspace.table_b_gradients,
            &self.weights.table_b,
            &self.optimizer_states.table_b,
        )?;
        update_param_group(
            ctx,
            params,
            &self.backward_workspace.outw_gradients,
            &self.weights.outw,
            &self.optimizer_states.outw,
        )?;
        update_param_group(
            ctx,
            params,
            &self.backward_workspace.outb_gradients,
            &self.weights.outb,
            &self.optimizer_states.outb,
        )
    }
}

impl SfnnRangerOptimizerStates {
    pub fn from_host_weights(ctx: &Context, weights: SfnnForwardHostWeights<'_>) -> Result<Self> {
        weights.validate()?;
        Ok(Self {
            l0w: RangerParamState::from_host_weights(ctx, weights.l0w)?,
            l0b: RangerParamState::from_host_weights(ctx, weights.l0b)?,
            l1w: RangerParamState::from_host_weights(ctx, weights.l1w)?,
            l1b: RangerParamState::from_host_weights(ctx, weights.l1b)?,
            l1fw: weights.l1fw.map(|values| RangerParamState::from_host_weights(ctx, values)).transpose()?,
            l1fb: weights.l1fb.map(|values| RangerParamState::from_host_weights(ctx, values)).transpose()?,
            l1axw: weights.l1axw.map(|values| RangerParamState::from_host_weights(ctx, values)).transpose()?,
            l1axb: weights.l1axb.map(|values| RangerParamState::from_host_weights(ctx, values)).transpose()?,
            l2w: RangerParamState::from_host_weights(ctx, weights.l2w)?,
            l2b: RangerParamState::from_host_weights(ctx, weights.l2b)?,
            l2fw: weights.l2fw.map(|values| RangerParamState::from_host_weights(ctx, values)).transpose()?,
            l2fb: weights.l2fb.map(|values| RangerParamState::from_host_weights(ctx, values)).transpose()?,
            l2axw: weights.l2axw.map(|values| RangerParamState::from_host_weights(ctx, values)).transpose()?,
            l2axb: weights.l2axb.map(|values| RangerParamState::from_host_weights(ctx, values)).transpose()?,
            l3w: RangerParamState::from_host_weights(ctx, weights.l3w)?,
            l3b: RangerParamState::from_host_weights(ctx, weights.l3b)?,
            l3fw: weights.l3fw.map(|values| RangerParamState::from_host_weights(ctx, values)).transpose()?,
            l3fb: weights.l3fb.map(|values| RangerParamState::from_host_weights(ctx, values)).transpose()?,
            l3axw: weights.l3axw.map(|values| RangerParamState::from_host_weights(ctx, values)).transpose()?,
            l3axb: weights.l3axb.map(|values| RangerParamState::from_host_weights(ctx, values)).transpose()?,
        })
    }

    pub fn from_host_states(
        ctx: &Context,
        shape: SfnnForwardShape,
        states: SfnnRangerOptimizerHostStates<'_>,
    ) -> Result<Self> {
        validate_sfnn_shape(shape)?;
        let l0w_len = checked_product("sfnn l0w", &[shape.input_size, shape.ft_size])?;
        let l1w_len = shape.l1w_len()?;
        let l2w_len = checked_product("sfnn l2w", &[shape.num_stacks, shape.l2_size, shape.l2_in()])?;
        let l3w_len = checked_product("sfnn l3w", &[shape.num_stacks, shape.l2_size])?;
        let axis_count = shape.factorizer_axis_count();
        let l1axw_len = checked_product("sfnn l1axw", &[axis_count, shape.ft_size, shape.l1_out()])?;
        let l1axb_len = checked_product("sfnn l1axb", &[axis_count, shape.l1_out()])?;
        let l2fw_len = checked_product("sfnn l2fw", &[shape.l2_size, shape.l2_in()])?;
        let l2axw_len = checked_product("sfnn l2axw", &[axis_count, shape.l2_size, shape.l2_in()])?;
        let l2axb_len = checked_product("sfnn l2axb", &[axis_count, shape.l2_size])?;
        let l3axw_len = checked_product("sfnn l3axw", &[axis_count, shape.l2_size])?;
        let (l1fw, l1fb) = match (states.l1fw, states.l1fb) {
            (Some(l1fw), Some(l1fb)) => (
                {
                    Some(RangerParamState::from_host_state(
                        ctx,
                        checked_product("sfnn l1fw", &[shape.ft_size, shape.l1_out()])?,
                        l1fw,
                    )?)
                },
                Some(RangerParamState::from_host_state(ctx, shape.l1_out(), l1fb)?),
            ),
            (None, None) => (None, None),
            (Some(_), None) => return Err(CudaCppError::message("SFNN optimizer l1fw requires l1fb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN optimizer l1fb requires l1fw")),
        };
        let (l1axw, l1axb) = match (states.l1axw, states.l1axb) {
            (Some(l1axw), Some(l1axb)) => {
                if axis_count == 0 {
                    return Err(CudaCppError::message(
                        "SFNN axis-factorized optimizer state requires at least one axis",
                    ));
                }
                (
                    Some(RangerParamState::from_host_state(ctx, l1axw_len, l1axw)?),
                    Some(RangerParamState::from_host_state(ctx, l1axb_len, l1axb)?),
                )
            }
            (None, None) => (None, None),
            (Some(_), None) => return Err(CudaCppError::message("SFNN optimizer l1axw requires l1axb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN optimizer l1axb requires l1axw")),
        };
        let (l2fw, l2fb) = match (states.l2fw, states.l2fb) {
            (Some(l2fw), Some(l2fb)) => (
                Some(RangerParamState::from_host_state(ctx, l2fw_len, l2fw)?),
                Some(RangerParamState::from_host_state(ctx, shape.l2_size, l2fb)?),
            ),
            (None, None) => (None, None),
            (Some(_), None) => return Err(CudaCppError::message("SFNN optimizer l2fw requires l2fb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN optimizer l2fb requires l2fw")),
        };
        let (l2axw, l2axb) = match (states.l2axw, states.l2axb) {
            (Some(l2axw), Some(l2axb)) => {
                if axis_count == 0 {
                    return Err(CudaCppError::message(
                        "SFNN axis-factorized optimizer state requires at least one axis",
                    ));
                }
                (
                    Some(RangerParamState::from_host_state(ctx, l2axw_len, l2axw)?),
                    Some(RangerParamState::from_host_state(ctx, l2axb_len, l2axb)?),
                )
            }
            (None, None) => (None, None),
            (Some(_), None) => return Err(CudaCppError::message("SFNN optimizer l2axw requires l2axb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN optimizer l2axb requires l2axw")),
        };
        let (l3fw, l3fb) = match (states.l3fw, states.l3fb) {
            (Some(l3fw), Some(l3fb)) => (
                Some(RangerParamState::from_host_state(ctx, shape.l2_size, l3fw)?),
                Some(RangerParamState::from_host_state(ctx, 1, l3fb)?),
            ),
            (None, None) => (None, None),
            (Some(_), None) => return Err(CudaCppError::message("SFNN optimizer l3fw requires l3fb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN optimizer l3fb requires l3fw")),
        };
        let (l3axw, l3axb) = match (states.l3axw, states.l3axb) {
            (Some(l3axw), Some(l3axb)) => {
                if axis_count == 0 {
                    return Err(CudaCppError::message(
                        "SFNN axis-factorized optimizer state requires at least one axis",
                    ));
                }
                (
                    Some(RangerParamState::from_host_state(ctx, l3axw_len, l3axw)?),
                    Some(RangerParamState::from_host_state(ctx, axis_count, l3axb)?),
                )
            }
            (None, None) => (None, None),
            (Some(_), None) => return Err(CudaCppError::message("SFNN optimizer l3axw requires l3axb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN optimizer l3axb requires l3axw")),
        };
        Ok(Self {
            l0w: RangerParamState::from_host_state(ctx, l0w_len, states.l0w)?,
            l0b: RangerParamState::from_host_state(ctx, shape.ft_size, states.l0b)?,
            l1w: RangerParamState::from_host_state(ctx, l1w_len, states.l1w)?,
            l1b: RangerParamState::from_host_state(ctx, shape.num_stacks * shape.l1_out(), states.l1b)?,
            l1fw,
            l1fb,
            l1axw,
            l1axb,
            l2w: RangerParamState::from_host_state(ctx, l2w_len, states.l2w)?,
            l2b: RangerParamState::from_host_state(ctx, shape.num_stacks * shape.l2_size, states.l2b)?,
            l2fw,
            l2fb,
            l2axw,
            l2axb,
            l3w: RangerParamState::from_host_state(ctx, l3w_len, states.l3w)?,
            l3b: RangerParamState::from_host_state(ctx, shape.num_stacks, states.l3b)?,
            l3fw,
            l3fb,
            l3axw,
            l3axb,
        })
    }

    pub fn download(&self, ctx: &Context) -> Result<SfnnRangerOptimizerStatesReadback> {
        Ok(SfnnRangerOptimizerStatesReadback {
            l0w: self.l0w.download(ctx)?,
            l0b: self.l0b.download(ctx)?,
            l1w: self.l1w.download(ctx)?,
            l1b: self.l1b.download(ctx)?,
            l1fw: self.l1fw.as_ref().map(|state| state.download(ctx)).transpose()?,
            l1fb: self.l1fb.as_ref().map(|state| state.download(ctx)).transpose()?,
            l1axw: self.l1axw.as_ref().map(|state| state.download(ctx)).transpose()?,
            l1axb: self.l1axb.as_ref().map(|state| state.download(ctx)).transpose()?,
            l2w: self.l2w.download(ctx)?,
            l2b: self.l2b.download(ctx)?,
            l2fw: self.l2fw.as_ref().map(|state| state.download(ctx)).transpose()?,
            l2fb: self.l2fb.as_ref().map(|state| state.download(ctx)).transpose()?,
            l2axw: self.l2axw.as_ref().map(|state| state.download(ctx)).transpose()?,
            l2axb: self.l2axb.as_ref().map(|state| state.download(ctx)).transpose()?,
            l3w: self.l3w.download(ctx)?,
            l3b: self.l3b.download(ctx)?,
            l3fw: self.l3fw.as_ref().map(|state| state.download(ctx)).transpose()?,
            l3fb: self.l3fb.as_ref().map(|state| state.download(ctx)).transpose()?,
            l3axw: self.l3axw.as_ref().map(|state| state.download(ctx)).transpose()?,
            l3axb: self.l3axb.as_ref().map(|state| state.download(ctx)).transpose()?,
        })
    }

    pub fn upload(
        &self,
        ctx: &Context,
        shape: SfnnForwardShape,
        states: SfnnRangerOptimizerHostStates<'_>,
    ) -> Result<()> {
        validate_sfnn_shape(shape)?;
        self.validate(shape)?;
        let l0w_len = checked_product("sfnn l0w", &[shape.input_size, shape.ft_size])?;
        let l1w_len = shape.l1w_len()?;
        let l2w_len = checked_product("sfnn l2w", &[shape.num_stacks, shape.l2_size, shape.l2_in()])?;
        let l3w_len = checked_product("sfnn l3w", &[shape.num_stacks, shape.l2_size])?;
        let axis_count = shape.factorizer_axis_count();
        let l1axw_len = checked_product("sfnn l1axw", &[axis_count, shape.ft_size, shape.l1_out()])?;
        let l1axb_len = checked_product("sfnn l1axb", &[axis_count, shape.l1_out()])?;
        let l2fw_len = checked_product("sfnn l2fw", &[shape.l2_size, shape.l2_in()])?;
        let l2axw_len = checked_product("sfnn l2axw", &[axis_count, shape.l2_size, shape.l2_in()])?;
        let l2axb_len = checked_product("sfnn l2axb", &[axis_count, shape.l2_size])?;
        let l3axw_len = checked_product("sfnn l3axw", &[axis_count, shape.l2_size])?;

        self.l0w.upload(ctx, l0w_len, states.l0w)?;
        self.l0b.upload(ctx, shape.ft_size, states.l0b)?;
        self.l1w.upload(ctx, l1w_len, states.l1w)?;
        self.l1b.upload(ctx, shape.num_stacks * shape.l1_out(), states.l1b)?;
        upload_optional_ranger_host(
            ctx,
            "optimizer l1fw",
            &self.l1fw,
            checked_product("sfnn l1fw", &[shape.ft_size, shape.l1_out()])?,
            states.l1fw,
        )?;
        upload_optional_ranger_host(ctx, "optimizer l1fb", &self.l1fb, shape.l1_out(), states.l1fb)?;
        upload_optional_ranger_host(ctx, "optimizer l1axw", &self.l1axw, l1axw_len, states.l1axw)?;
        upload_optional_ranger_host(ctx, "optimizer l1axb", &self.l1axb, l1axb_len, states.l1axb)?;
        self.l2w.upload(ctx, l2w_len, states.l2w)?;
        self.l2b.upload(ctx, shape.num_stacks * shape.l2_size, states.l2b)?;
        upload_optional_ranger_host(ctx, "optimizer l2fw", &self.l2fw, l2fw_len, states.l2fw)?;
        upload_optional_ranger_host(ctx, "optimizer l2fb", &self.l2fb, shape.l2_size, states.l2fb)?;
        upload_optional_ranger_host(ctx, "optimizer l2axw", &self.l2axw, l2axw_len, states.l2axw)?;
        upload_optional_ranger_host(ctx, "optimizer l2axb", &self.l2axb, l2axb_len, states.l2axb)?;
        self.l3w.upload(ctx, l3w_len, states.l3w)?;
        self.l3b.upload(ctx, shape.num_stacks, states.l3b)?;
        upload_optional_ranger_host(ctx, "optimizer l3fw", &self.l3fw, shape.l2_size, states.l3fw)?;
        upload_optional_ranger_host(ctx, "optimizer l3fb", &self.l3fb, 1, states.l3fb)?;
        upload_optional_ranger_host(ctx, "optimizer l3axw", &self.l3axw, l3axw_len, states.l3axw)?;
        upload_optional_ranger_host(ctx, "optimizer l3axb", &self.l3axb, axis_count, states.l3axb)
    }

    pub fn try_clone_device(&self, ctx: &Context, shape: SfnnForwardShape) -> Result<Self> {
        self.validate(shape)?;
        Ok(Self {
            l0w: self.l0w.try_clone_device(ctx)?,
            l0b: self.l0b.try_clone_device(ctx)?,
            l1w: self.l1w.try_clone_device(ctx)?,
            l1b: self.l1b.try_clone_device(ctx)?,
            l1fw: clone_optional_ranger_device(ctx, &self.l1fw)?,
            l1fb: clone_optional_ranger_device(ctx, &self.l1fb)?,
            l1axw: clone_optional_ranger_device(ctx, &self.l1axw)?,
            l1axb: clone_optional_ranger_device(ctx, &self.l1axb)?,
            l2w: self.l2w.try_clone_device(ctx)?,
            l2b: self.l2b.try_clone_device(ctx)?,
            l2fw: clone_optional_ranger_device(ctx, &self.l2fw)?,
            l2fb: clone_optional_ranger_device(ctx, &self.l2fb)?,
            l2axw: clone_optional_ranger_device(ctx, &self.l2axw)?,
            l2axb: clone_optional_ranger_device(ctx, &self.l2axb)?,
            l3w: self.l3w.try_clone_device(ctx)?,
            l3b: self.l3b.try_clone_device(ctx)?,
            l3fw: clone_optional_ranger_device(ctx, &self.l3fw)?,
            l3fb: clone_optional_ranger_device(ctx, &self.l3fb)?,
            l3axw: clone_optional_ranger_device(ctx, &self.l3axw)?,
            l3axb: clone_optional_ranger_device(ctx, &self.l3axb)?,
        })
    }

    pub fn copy_from_device(&self, ctx: &Context, shape: SfnnForwardShape, src: &Self) -> Result<()> {
        self.validate(shape)?;
        src.validate(shape)?;
        self.l0w.copy_from_device(ctx, &src.l0w)?;
        self.l0b.copy_from_device(ctx, &src.l0b)?;
        self.l1w.copy_from_device(ctx, &src.l1w)?;
        self.l1b.copy_from_device(ctx, &src.l1b)?;
        copy_optional_ranger_device(ctx, "optimizer l1fw", &self.l1fw, &src.l1fw)?;
        copy_optional_ranger_device(ctx, "optimizer l1fb", &self.l1fb, &src.l1fb)?;
        copy_optional_ranger_device(ctx, "optimizer l1axw", &self.l1axw, &src.l1axw)?;
        copy_optional_ranger_device(ctx, "optimizer l1axb", &self.l1axb, &src.l1axb)?;
        self.l2w.copy_from_device(ctx, &src.l2w)?;
        self.l2b.copy_from_device(ctx, &src.l2b)?;
        copy_optional_ranger_device(ctx, "optimizer l2fw", &self.l2fw, &src.l2fw)?;
        copy_optional_ranger_device(ctx, "optimizer l2fb", &self.l2fb, &src.l2fb)?;
        copy_optional_ranger_device(ctx, "optimizer l2axw", &self.l2axw, &src.l2axw)?;
        copy_optional_ranger_device(ctx, "optimizer l2axb", &self.l2axb, &src.l2axb)?;
        self.l3w.copy_from_device(ctx, &src.l3w)?;
        self.l3b.copy_from_device(ctx, &src.l3b)?;
        copy_optional_ranger_device(ctx, "optimizer l3fw", &self.l3fw, &src.l3fw)?;
        copy_optional_ranger_device(ctx, "optimizer l3fb", &self.l3fb, &src.l3fb)?;
        copy_optional_ranger_device(ctx, "optimizer l3axw", &self.l3axw, &src.l3axw)?;
        copy_optional_ranger_device(ctx, "optimizer l3axb", &self.l3axb, &src.l3axb)
    }

    fn validate(&self, shape: SfnnForwardShape) -> Result<()> {
        self.l0w.validate(checked_product("sfnn l0w", &[shape.input_size, shape.ft_size])?, "optimizer sfnn l0w")?;
        self.l0b.validate(shape.ft_size, "optimizer sfnn l0b")?;
        self.l1w.validate(shape.l1w_len()?, "optimizer sfnn l1w")?;
        self.l1b.validate(shape.num_stacks * shape.l1_out(), "optimizer sfnn l1b")?;
        match (&self.l1fw, &self.l1fb) {
            (Some(l1fw), Some(l1fb)) => {
                l1fw.validate(checked_product("sfnn l1fw", &[shape.ft_size, shape.l1_out()])?, "optimizer sfnn l1fw")?;
                l1fb.validate(shape.l1_out(), "optimizer sfnn l1fb")?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("SFNN optimizer l1fw requires l1fb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN optimizer l1fb requires l1fw")),
        }
        match (&self.l1axw, &self.l1axb) {
            (Some(l1axw), Some(l1axb)) => {
                let axes = shape.factorizer_axis_count();
                if axes == 0 {
                    return Err(CudaCppError::message(
                        "SFNN axis-factorized optimizer state requires at least one axis",
                    ));
                }
                l1axw.validate(
                    checked_product("sfnn l1axw", &[axes, shape.ft_size, shape.l1_out()])?,
                    "optimizer sfnn l1axw",
                )?;
                l1axb.validate(checked_product("sfnn l1axb", &[axes, shape.l1_out()])?, "optimizer sfnn l1axb")?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("SFNN optimizer l1axw requires l1axb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN optimizer l1axb requires l1axw")),
        }
        self.l2w.validate(
            checked_product("sfnn l2w", &[shape.num_stacks, shape.l2_size, shape.l2_in()])?,
            "optimizer sfnn l2w",
        )?;
        self.l2b.validate(shape.num_stacks * shape.l2_size, "optimizer sfnn l2b")?;
        match (&self.l2fw, &self.l2fb) {
            (Some(l2fw), Some(l2fb)) => {
                l2fw.validate(checked_product("sfnn l2fw", &[shape.l2_size, shape.l2_in()])?, "optimizer sfnn l2fw")?;
                l2fb.validate(shape.l2_size, "optimizer sfnn l2fb")?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("SFNN optimizer l2fw requires l2fb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN optimizer l2fb requires l2fw")),
        }
        match (&self.l2axw, &self.l2axb) {
            (Some(l2axw), Some(l2axb)) => {
                let axes = shape.factorizer_axis_count();
                if axes == 0 {
                    return Err(CudaCppError::message(
                        "SFNN axis-factorized optimizer state requires at least one axis",
                    ));
                }
                l2axw.validate(
                    checked_product("sfnn l2axw", &[axes, shape.l2_size, shape.l2_in()])?,
                    "optimizer sfnn l2axw",
                )?;
                l2axb.validate(checked_product("sfnn l2axb", &[axes, shape.l2_size])?, "optimizer sfnn l2axb")?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("SFNN optimizer l2axw requires l2axb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN optimizer l2axb requires l2axw")),
        }
        self.l3w.validate(checked_product("sfnn l3w", &[shape.num_stacks, shape.l2_size])?, "optimizer sfnn l3w")?;
        self.l3b.validate(shape.num_stacks, "optimizer sfnn l3b")?;
        match (&self.l3fw, &self.l3fb) {
            (Some(l3fw), Some(l3fb)) => {
                l3fw.validate(shape.l2_size, "optimizer sfnn l3fw")?;
                l3fb.validate(1, "optimizer sfnn l3fb")?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("SFNN optimizer l3fw requires l3fb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN optimizer l3fb requires l3fw")),
        }
        match (&self.l3axw, &self.l3axb) {
            (Some(l3axw), Some(l3axb)) => {
                let axes = shape.factorizer_axis_count();
                if axes == 0 {
                    return Err(CudaCppError::message(
                        "SFNN axis-factorized optimizer state requires at least one axis",
                    ));
                }
                l3axw.validate(checked_product("sfnn l3axw", &[axes, shape.l2_size])?, "optimizer sfnn l3axw")?;
                l3axb.validate(axes, "optimizer sfnn l3axb")?;
            }
            (None, None) => {}
            (Some(_), None) => return Err(CudaCppError::message("SFNN optimizer l3axw requires l3axb")),
            (None, Some(_)) => return Err(CudaCppError::message("SFNN optimizer l3axb requires l3axw")),
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct NnueTrainStepHostBatch<'a> {
    pub stm_indices: &'a [i32],
    pub nstm_indices: &'a [i32],
    pub targets: &'a [f32],
    pub entry_weights: &'a [f32],
    pub batch_size: usize,
    pub max_active: usize,
}

impl<'a> NnueTrainStepHostBatch<'a> {
    fn forward_batch(self) -> NnueForwardHostBatch<'a> {
        NnueForwardHostBatch {
            stm_indices: self.stm_indices,
            nstm_indices: self.nstm_indices,
            batch_size: self.batch_size,
            max_active: self.max_active,
        }
    }

    pub fn validate(self) -> Result<()> {
        self.forward_batch().validate()?;
        expect_len("train targets", self.batch_size, self.targets.len())?;
        expect_len("train entry_weights", self.batch_size, self.entry_weights.len())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct NnueTrainWeightsReadback {
    pub batch_norm: batch_norm::NetworkState,
    pub l0w: Vec<f32>,
    pub l0b: Vec<f32>,
    pub l1w: Vec<f32>,
    pub l1b: Vec<f32>,
    pub l2w: Vec<f32>,
    pub l2b: Vec<f32>,
    pub outw: Vec<f32>,
    pub outb: Vec<f32>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NnueTrainStepProfile {
    pub upload_ms: f32,
    pub forward_ms: f32,
    pub loss_ms: f32,
    pub backward_ms: f32,
    pub update_ms: f32,
    pub total_ms: f32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SfnnBackwardStageProfile {
    pub zero_ms: f32,
    pub l3_ms: f32,
    pub l2_ms: f32,
    pub l2_input_ms: f32,
    pub l1_ms: f32,
    pub l0_ms: f32,
    pub total_ms: f32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SfnnTrainStepProfile {
    pub upload_ms: f32,
    pub forward_ms: f32,
    pub loss_ms: f32,
    pub backward_ms: f32,
    pub update_ms: f32,
    pub total_ms: f32,
    pub backward_stages: SfnnBackwardStageProfile,
}

#[derive(Debug)]
pub struct NnueTrainStepUploadSlot {
    pub device_batch: NnueForwardDeviceBatch,
    pub targets: F32Buffer,
    pub entry_weights: F32Buffer,
    pinned_stm_indices: I32PinnedBuffer,
    pinned_nstm_indices: I32PinnedBuffer,
    pinned_targets: F32PinnedBuffer,
    pinned_entry_weights: F32PinnedBuffer,
    upload_ready: Event,
    compute_done: Event,
    in_use: bool,
}

impl NnueTrainStepUploadSlot {
    pub fn new(ctx: &Context, batch_size: usize, max_active: usize) -> Result<Self> {
        if batch_size == 0 {
            return Err(CudaCppError::message("NNUE upload slot batch_size must be greater than zero"));
        }
        if max_active == 0 {
            return Err(CudaCppError::message("NNUE upload slot max_active must be greater than zero"));
        }
        let sparse_len = batch_size
            .checked_mul(max_active)
            .ok_or_else(|| CudaCppError::message("NNUE upload slot sparse length overflow"))?;
        Ok(Self {
            device_batch: NnueForwardDeviceBatch {
                batch_size,
                max_active,
                stm_indices: I32Buffer::new(ctx, sparse_len)?,
                nstm_indices: I32Buffer::new(ctx, sparse_len)?,
            },
            targets: F32Buffer::new(ctx, batch_size)?,
            entry_weights: F32Buffer::new(ctx, batch_size)?,
            pinned_stm_indices: I32PinnedBuffer::new(ctx, sparse_len)?,
            pinned_nstm_indices: I32PinnedBuffer::new(ctx, sparse_len)?,
            pinned_targets: F32PinnedBuffer::new(ctx, batch_size)?,
            pinned_entry_weights: F32PinnedBuffer::new(ctx, batch_size)?,
            upload_ready: Event::new(ctx)?,
            compute_done: Event::new(ctx)?,
            in_use: false,
        })
    }

    fn upload(&mut self, upload_ctx: &Context, batch: NnueTrainStepHostBatch<'_>) -> Result<()> {
        batch.validate()?;
        if batch.batch_size != self.device_batch.batch_size || batch.max_active != self.device_batch.max_active {
            return Err(CudaCppError::message(format!(
                "NNUE upload slot batch layout mismatch: got batch_size={} max_active={}, expected batch_size={} max_active={}",
                batch.batch_size, batch.max_active, self.device_batch.batch_size, self.device_batch.max_active
            )));
        }
        if self.in_use {
            // A stream wait protects the device buffers, but does not stop
            // the CPU from overwriting pinned staging memory. Wait for the
            // previous H2D copy before refilling this slot.
            self.upload_ready.synchronize()?;
            self.compute_done.wait(upload_ctx)?;
        }
        self.pinned_stm_indices.upload_to_device(upload_ctx, &self.device_batch.stm_indices, batch.stm_indices)?;
        self.pinned_nstm_indices.upload_to_device(upload_ctx, &self.device_batch.nstm_indices, batch.nstm_indices)?;
        self.pinned_targets.upload_to_device(upload_ctx, &self.targets, batch.targets)?;
        self.pinned_entry_weights.upload_to_device(upload_ctx, &self.entry_weights, batch.entry_weights)?;
        self.upload_ready.record(upload_ctx)?;
        self.in_use = true;
        Ok(())
    }

    fn wait_upload_on(&self, compute_ctx: &Context) -> Result<()> {
        self.upload_ready.wait(compute_ctx)
    }

    fn record_compute_done(&self, compute_ctx: &Context) -> Result<()> {
        self.compute_done.record(compute_ctx)
    }

    fn validate(&self, batch_size: usize, max_active: usize) -> Result<()> {
        if self.device_batch.batch_size != batch_size || self.device_batch.max_active != max_active {
            return Err(CudaCppError::message(format!(
                "NNUE upload slot layout mismatch: slot batch_size={} max_active={}, expected batch_size={} max_active={}",
                self.device_batch.batch_size, self.device_batch.max_active, batch_size, max_active
            )));
        }
        self.device_batch.validate()?;
        expect_len("nnue upload slot targets", batch_size, self.targets.len())?;
        expect_len("nnue upload slot entry_weights", batch_size, self.entry_weights.len())?;
        expect_len("nnue upload slot pinned targets", batch_size, self.pinned_targets.len())?;
        expect_len("nnue upload slot pinned entry_weights", batch_size, self.pinned_entry_weights.len())?;
        let sparse_len = batch_size
            .checked_mul(max_active)
            .ok_or_else(|| CudaCppError::message("NNUE upload slot sparse length overflow"))?;
        expect_len("nnue upload slot pinned stm_indices", sparse_len, self.pinned_stm_indices.len())?;
        expect_len("nnue upload slot pinned nstm_indices", sparse_len, self.pinned_nstm_indices.len())
    }
}

#[derive(Debug)]
pub struct NnueTrainStepRunner {
    pub batch_norm: Option<batch_norm::Network>,
    pub shape: NnueForwardShape,
    pub batch_size: usize,
    pub max_active: usize,
    pub device_batch: NnueForwardDeviceBatch,
    pub targets: F32Buffer,
    pub entry_weights: F32Buffer,
    pub weights: NnueForwardDeviceWeights,
    pub optimizer_states: NnueRangerOptimizerStates,
    pub forward_workspace: NnueForwardWorkspace,
    pub loss_workspace: ScalarLossWorkspace,
    pub backward_workspace: NnueBackwardWorkspace,
    pub upload_slots: Vec<NnueTrainStepUploadSlot>,
    pub next_upload_slot: usize,
}

impl NnueTrainStepRunner {
    pub fn configure_batch_norm(&mut self, ctx: &Context, enabled: [bool; 3],
        config: batch_norm::Config, saved: &batch_norm::NetworkState) -> Result<()> {
        let network = batch_norm::Network::new_nnue(ctx, self.shape, self.batch_size, enabled, config, saved)?;
        self.batch_norm = enabled.iter().any(|v| *v).then_some(network);
        Ok(())
    }
    pub fn new(
        ctx: &Context,
        initial_weights: NnueForwardHostWeights<'_>,
        batch_size: usize,
        max_active: usize,
    ) -> Result<Self> {
        let optimizer_states = NnueRangerOptimizerStates::from_host_weights(ctx, initial_weights)?;
        Self::with_device_optimizer_states(ctx, initial_weights, optimizer_states, batch_size, max_active)
    }

    pub fn with_optimizer_states(
        ctx: &Context,
        initial_weights: NnueForwardHostWeights<'_>,
        optimizer_states: NnueRangerOptimizerHostStates<'_>,
        batch_size: usize,
        max_active: usize,
    ) -> Result<Self> {
        let optimizer_states =
            NnueRangerOptimizerStates::from_host_states(ctx, initial_weights.shape, optimizer_states)?;
        Self::with_device_optimizer_states(ctx, initial_weights, optimizer_states, batch_size, max_active)
    }

    fn with_device_optimizer_states(
        ctx: &Context,
        initial_weights: NnueForwardHostWeights<'_>,
        optimizer_states: NnueRangerOptimizerStates,
        batch_size: usize,
        max_active: usize,
    ) -> Result<Self> {
        initial_weights.validate()?;
        if batch_size == 0 {
            return Err(CudaCppError::message("NNUE train-step batch_size must be greater than zero"));
        }
        if max_active == 0 {
            return Err(CudaCppError::message("NNUE train-step max_active must be greater than zero"));
        }

        let shape = initial_weights.shape;
        let sparse_len = batch_size
            .checked_mul(max_active)
            .ok_or_else(|| CudaCppError::message("NNUE train-step sparse length overflow"))?;
        let mut upload_slots = Vec::with_capacity(2);
        for _ in 0..2 {
            upload_slots.push(NnueTrainStepUploadSlot::new(ctx, batch_size, max_active)?);
        }
        Ok(Self {
            batch_norm: None,
            shape,
            batch_size,
            max_active,
            device_batch: NnueForwardDeviceBatch {
                batch_size,
                max_active,
                stm_indices: I32Buffer::new(ctx, sparse_len)?,
                nstm_indices: I32Buffer::new(ctx, sparse_len)?,
            },
            targets: F32Buffer::new(ctx, batch_size)?,
            entry_weights: F32Buffer::new(ctx, batch_size)?,
            weights: NnueForwardDeviceWeights::from_host(ctx, initial_weights)?,
            optimizer_states,
            forward_workspace: NnueForwardWorkspace::new(ctx, NnueForwardWorkspaceLayout::new(shape, batch_size))?,
            loss_workspace: ScalarLossWorkspace::new(ctx, ScalarLossWorkspaceLayout::new(batch_size))?,
            backward_workspace: NnueBackwardWorkspace::new(
                ctx,
                NnueBackwardWorkspaceLayout::new(shape, batch_size, max_active),
            )?,
            upload_slots,
            next_upload_slot: 0,
        })
    }

    pub fn step(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: NnueTrainStepHostBatch<'_>,
    ) -> Result<ScalarLossReadback> {
        self.step_no_readback(ctx, params, loss_kind, output_inv_scale, batch)?;
        self.read_loss(ctx)
    }

    pub fn warmup(&self, ctx: &Context) -> Result<()> {
        self.validate()?;
        nnue_train_warmup_device(
            ctx,
            &self.weights,
            &self.forward_workspace,
            &self.loss_workspace,
            &self.backward_workspace,
        )
    }

    pub fn step_no_readback(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: NnueTrainStepHostBatch<'_>,
    ) -> Result<()> {
        self.step_no_readback_with_loss_finalize(ctx, params, loss_kind, output_inv_scale, batch, true)
    }

    pub fn step_no_readback_with_loss_finalize(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: NnueTrainStepHostBatch<'_>,
        finalize_loss: bool,
    ) -> Result<()> {
        self.validate()?;
        let _bn = self.batch_norm.as_ref().map(|b| b.bind(ctx, self.batch_size, true)).transpose()?;
        batch.validate()?;
        if batch.batch_size != self.batch_size || batch.max_active != self.max_active {
            return Err(CudaCppError::message(format!(
                "NNUE train-step batch layout mismatch: got batch_size={} max_active={}, expected batch_size={} max_active={}",
                batch.batch_size, batch.max_active, self.batch_size, self.max_active
            )));
        }

        self.device_batch.stm_indices.upload(ctx, batch.stm_indices)?;
        self.device_batch.nstm_indices.upload(ctx, batch.nstm_indices)?;
        self.targets.upload(ctx, batch.targets)?;
        self.entry_weights.upload(ctx, batch.entry_weights)?;

        nnue_forward_device(ctx, &self.device_batch, &self.weights, &self.forward_workspace)?;
        scalar_loss_device_from_buffers_with_finalize(
            ctx,
            loss_kind,
            output_inv_scale,
            self.batch_size,
            &self.forward_workspace.output,
            &self.targets,
            &self.entry_weights,
            &self.loss_workspace,
            finalize_loss,
        )?;
        nnue_backward_device_reusing_zeroed_l0_gradients(
            ctx,
            &self.device_batch,
            &self.weights,
            &self.forward_workspace,
            &self.loss_workspace,
            &self.backward_workspace,
        )?;
        self.update_weights(ctx, params)
    }

    pub fn step_pipelined_no_readback(
        &mut self,
        ctx: &Context,
        upload_ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: NnueTrainStepHostBatch<'_>,
    ) -> Result<()> {
        self.step_pipelined_no_readback_with_loss_finalize(
            ctx,
            upload_ctx,
            params,
            loss_kind,
            output_inv_scale,
            batch,
            true,
        )
    }

    pub fn step_pipelined_no_readback_with_loss_finalize(
        &mut self,
        ctx: &Context,
        upload_ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: NnueTrainStepHostBatch<'_>,
        finalize_loss: bool,
    ) -> Result<()> {
        self.validate()?;
        let _bn = self.batch_norm.as_ref().map(|b| b.bind(ctx, self.batch_size, true)).transpose()?;
        batch.validate()?;
        if batch.batch_size != self.batch_size || batch.max_active != self.max_active {
            return Err(CudaCppError::message(format!(
                "NNUE train-step batch layout mismatch: got batch_size={} max_active={}, expected batch_size={} max_active={}",
                batch.batch_size, batch.max_active, self.batch_size, self.max_active
            )));
        }
        if self.upload_slots.is_empty() {
            return Err(CudaCppError::message("NNUE train-step runner has no upload slots"));
        }

        let slot_idx = self.next_upload_slot;
        self.next_upload_slot = (self.next_upload_slot + 1) % self.upload_slots.len();
        {
            let slot = &mut self.upload_slots[slot_idx];
            slot.upload(upload_ctx, batch)?;
        }
        {
            let slot = &self.upload_slots[slot_idx];
            slot.wait_upload_on(ctx)?;
            nnue_forward_device(ctx, &slot.device_batch, &self.weights, &self.forward_workspace)?;
            scalar_loss_device_from_buffers_with_finalize(
                ctx,
                loss_kind,
                output_inv_scale,
                self.batch_size,
                &self.forward_workspace.output,
                &slot.targets,
                &slot.entry_weights,
                &self.loss_workspace,
                finalize_loss,
            )?;
            nnue_backward_device_reusing_zeroed_l0_gradients(
                ctx,
                &slot.device_batch,
                &self.weights,
                &self.forward_workspace,
                &self.loss_workspace,
                &self.backward_workspace,
            )?;
        }
        self.update_weights(ctx, params)?;
        self.upload_slots[slot_idx].record_compute_done(ctx)
    }

    pub fn step_profiled_no_readback(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: NnueTrainStepHostBatch<'_>,
    ) -> Result<NnueTrainStepProfile> {
        self.validate()?;
        let _bn = self.batch_norm.as_ref().map(|b| b.bind(ctx, self.batch_size, true)).transpose()?;
        batch.validate()?;
        if batch.batch_size != self.batch_size || batch.max_active != self.max_active {
            return Err(CudaCppError::message(format!(
                "NNUE train-step batch layout mismatch: got batch_size={} max_active={}, expected batch_size={} max_active={}",
                batch.batch_size, batch.max_active, self.batch_size, self.max_active
            )));
        }

        let start = Event::new(ctx)?;
        let after_upload = Event::new(ctx)?;
        let after_forward = Event::new(ctx)?;
        let after_loss = Event::new(ctx)?;
        let after_backward = Event::new(ctx)?;
        let stop = Event::new(ctx)?;

        start.record(ctx)?;
        self.device_batch.stm_indices.upload(ctx, batch.stm_indices)?;
        self.device_batch.nstm_indices.upload(ctx, batch.nstm_indices)?;
        self.targets.upload(ctx, batch.targets)?;
        self.entry_weights.upload(ctx, batch.entry_weights)?;
        after_upload.record(ctx)?;

        nnue_forward_device(ctx, &self.device_batch, &self.weights, &self.forward_workspace)?;
        after_forward.record(ctx)?;
        scalar_loss_device_from_buffers(
            ctx,
            loss_kind,
            output_inv_scale,
            self.batch_size,
            &self.forward_workspace.output,
            &self.targets,
            &self.entry_weights,
            &self.loss_workspace,
        )?;
        after_loss.record(ctx)?;
        nnue_backward_device_reusing_zeroed_l0_gradients(
            ctx,
            &self.device_batch,
            &self.weights,
            &self.forward_workspace,
            &self.loss_workspace,
            &self.backward_workspace,
        )?;
        after_backward.record(ctx)?;
        self.update_weights(ctx, params)?;
        stop.record(ctx)?;
        stop.synchronize()?;

        Ok(NnueTrainStepProfile {
            upload_ms: after_upload.elapsed_ms_since(&start)?,
            forward_ms: after_forward.elapsed_ms_since(&after_upload)?,
            loss_ms: after_loss.elapsed_ms_since(&after_forward)?,
            backward_ms: after_backward.elapsed_ms_since(&after_loss)?,
            update_ms: stop.elapsed_ms_since(&after_backward)?,
            total_ms: stop.elapsed_ms_since(&start)?,
        })
    }

    pub fn read_loss(&self, ctx: &Context) -> Result<ScalarLossReadback> {
        self.loss_workspace.download(ctx)
    }

    pub fn read_weights(&self, ctx: &Context) -> Result<NnueTrainWeightsReadback> {
        Ok(NnueTrainWeightsReadback {
            batch_norm: self.batch_norm.as_ref().map(|b| b.read_state(ctx)).transpose()?.unwrap_or_default(),
            l0w: self.weights.l0w.download(ctx)?,
            l0b: self.weights.l0b.download(ctx)?,
            l1w: self.weights.l1w.download(ctx)?,
            l1b: self.weights.l1b.download(ctx)?,
            l2w: self.weights.l2w.download(ctx)?,
            l2b: self.weights.l2b.download(ctx)?,
            outw: self.weights.outw.download(ctx)?,
            outb: self.weights.outb.download(ctx)?,
        })
    }

    pub fn read_optimizer_states(&self, ctx: &Context) -> Result<NnueRangerOptimizerStatesReadback> {
        self.optimizer_states.download(ctx)
    }

    fn validate(&self) -> Result<()> {
        validate_nnue_shape(self.shape)?;
        self.device_batch.validate()?;
        self.weights.validate()?;
        self.optimizer_states.validate(self.shape)?;
        self.forward_workspace.validate()?;
        self.loss_workspace.validate()?;
        self.backward_workspace.validate()?;
        expect_len("train targets", self.batch_size, self.targets.len())?;
        expect_len("train entry_weights", self.batch_size, self.entry_weights.len())?;
        for slot in &self.upload_slots {
            slot.validate(self.batch_size, self.max_active)?;
        }
        Ok(())
    }

    fn update_weights(&mut self, ctx: &Context, params: RangerUpdateParams) -> Result<()> {
        update_param_group(
            ctx,
            params,
            &self.backward_workspace.l0w_gradients,
            &self.weights.l0w,
            &self.optimizer_states.l0w,
        )?;
        update_param_group(
            ctx,
            params,
            &self.backward_workspace.l0b_gradients,
            &self.weights.l0b,
            &self.optimizer_states.l0b,
        )?;
        update_param_group(
            ctx,
            params,
            &self.backward_workspace.l1w_gradients,
            &self.weights.l1w,
            &self.optimizer_states.l1w,
        )?;
        update_param_group(
            ctx,
            params,
            &self.backward_workspace.l1b_gradients,
            &self.weights.l1b,
            &self.optimizer_states.l1b,
        )?;
        update_param_group(
            ctx,
            params,
            &self.backward_workspace.l2w_gradients,
            &self.weights.l2w,
            &self.optimizer_states.l2w,
        )?;
        update_param_group(
            ctx,
            params,
            &self.backward_workspace.l2b_gradients,
            &self.weights.l2b,
            &self.optimizer_states.l2b,
        )?;
        update_param_group(
            ctx,
            params,
            &self.backward_workspace.outw_gradients,
            &self.weights.outw,
            &self.optimizer_states.outw,
        )?;
        update_param_group(
            ctx,
            params,
            &self.backward_workspace.outb_gradients,
            &self.weights.outb,
            &self.optimizer_states.outb,
        )?;
        if let Some(bn) = &self.batch_norm { bn.update(ctx, params)?; }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SfnnTrainStepHostBatch<'a> {
    pub stm_indices: &'a [i32],
    pub nstm_indices: &'a [i32],
    pub buckets: &'a [i32],
    pub targets: &'a [f32],
    pub entry_weights: &'a [f32],
    pub batch_size: usize,
    pub max_active: usize,
}

impl<'a> SfnnTrainStepHostBatch<'a> {
    fn forward_batch(self) -> SfnnForwardHostBatch<'a> {
        SfnnForwardHostBatch {
            stm_indices: self.stm_indices,
            nstm_indices: self.nstm_indices,
            buckets: self.buckets,
            batch_size: self.batch_size,
            max_active: self.max_active,
        }
    }

    pub fn validate(self) -> Result<()> {
        self.forward_batch().validate()?;
        expect_len("sfnn train targets", self.batch_size, self.targets.len())?;
        expect_len("sfnn train entry_weights", self.batch_size, self.entry_weights.len())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SfnnTrainWeightsReadback {
    pub l1_revival_flags: u8,
    /// Encoded last actual L1 reset epoch (0 = none, None = legacy unknown).
    pub l1_last_reset_epoch: Option<usize>,
    pub l1_suppress_until: Option<usize>,
    pub l2_revival_flags: u8,
    pub revival_rng: revival_rng::RevivalRng,
    pub batch_norm: batch_norm::NetworkState,
    pub l0w: Vec<f32>,
    pub l0b: Vec<f32>,
    pub l1w: Vec<f32>,
    pub l1b: Vec<f32>,
    pub l1fw: Option<Vec<f32>>,
    pub l1fb: Option<Vec<f32>>,
    pub l1axw: Option<Vec<f32>>,
    pub l1axb: Option<Vec<f32>>,
    pub l2w: Vec<f32>,
    pub l2b: Vec<f32>,
    pub l2fw: Option<Vec<f32>>,
    pub l2fb: Option<Vec<f32>>,
    pub l2axw: Option<Vec<f32>>,
    pub l2axb: Option<Vec<f32>>,
    pub l3w: Vec<f32>,
    pub l3b: Vec<f32>,
    pub l3fw: Option<Vec<f32>>,
    pub l3fb: Option<Vec<f32>>,
    pub l3axw: Option<Vec<f32>>,
    pub l3axb: Option<Vec<f32>>,
}

#[derive(Debug)]
pub struct SfnnTrainStepUploadSlot {
    pub device_batch: SfnnForwardDeviceBatch,
    pub targets: F32Buffer,
    pub entry_weights: F32Buffer,
    pinned_stm_indices: I32PinnedBuffer,
    pinned_nstm_indices: I32PinnedBuffer,
    pinned_buckets: I32PinnedBuffer,
    pinned_targets: F32PinnedBuffer,
    pinned_entry_weights: F32PinnedBuffer,
    upload_ready: Event,
    compute_done: Event,
    in_use: bool,
}

impl SfnnTrainStepUploadSlot {
    pub fn new(ctx: &Context, batch_size: usize, max_active: usize) -> Result<Self> {
        if batch_size == 0 {
            return Err(CudaCppError::message("SFNN upload slot batch_size must be greater than zero"));
        }
        if max_active == 0 {
            return Err(CudaCppError::message("SFNN upload slot max_active must be greater than zero"));
        }
        let sparse_len = batch_size
            .checked_mul(max_active)
            .ok_or_else(|| CudaCppError::message("SFNN upload slot sparse length overflow"))?;
        Ok(Self {
            device_batch: SfnnForwardDeviceBatch {
                batch_size,
                max_active,
                stm_indices: I32Buffer::new(ctx, sparse_len)?,
                nstm_indices: I32Buffer::new(ctx, sparse_len)?,
                buckets: I32Buffer::new(ctx, batch_size)?,
            },
            targets: F32Buffer::new(ctx, batch_size)?,
            entry_weights: F32Buffer::new(ctx, batch_size)?,
            pinned_stm_indices: I32PinnedBuffer::new(ctx, sparse_len)?,
            pinned_nstm_indices: I32PinnedBuffer::new(ctx, sparse_len)?,
            pinned_buckets: I32PinnedBuffer::new(ctx, batch_size)?,
            pinned_targets: F32PinnedBuffer::new(ctx, batch_size)?,
            pinned_entry_weights: F32PinnedBuffer::new(ctx, batch_size)?,
            upload_ready: Event::new(ctx)?,
            compute_done: Event::new(ctx)?,
            in_use: false,
        })
    }

    fn upload(&mut self, upload_ctx: &Context, batch: SfnnTrainStepHostBatch<'_>) -> Result<()> {
        batch.validate()?;
        if batch.batch_size != self.device_batch.batch_size || batch.max_active != self.device_batch.max_active {
            return Err(CudaCppError::message(format!(
                "SFNN upload slot batch layout mismatch: got batch_size={} max_active={}, expected batch_size={} max_active={}",
                batch.batch_size, batch.max_active, self.device_batch.batch_size, self.device_batch.max_active
            )));
        }
        if self.in_use {
            // The host writes the pinned buffers immediately; the stream
            // wait below alone protects only the device-side buffers.
            self.upload_ready.synchronize()?;
            self.compute_done.wait(upload_ctx)?;
        }
        self.pinned_stm_indices.upload_to_device(upload_ctx, &self.device_batch.stm_indices, batch.stm_indices)?;
        self.pinned_nstm_indices.upload_to_device(upload_ctx, &self.device_batch.nstm_indices, batch.nstm_indices)?;
        self.pinned_buckets.upload_to_device(upload_ctx, &self.device_batch.buckets, batch.buckets)?;
        self.pinned_targets.upload_to_device(upload_ctx, &self.targets, batch.targets)?;
        self.pinned_entry_weights.upload_to_device(upload_ctx, &self.entry_weights, batch.entry_weights)?;
        self.upload_ready.record(upload_ctx)?;
        self.in_use = true;
        Ok(())
    }

    fn wait_upload_on(&self, compute_ctx: &Context) -> Result<()> {
        self.upload_ready.wait(compute_ctx)
    }

    fn record_compute_done(&self, compute_ctx: &Context) -> Result<()> {
        self.compute_done.record(compute_ctx)
    }

    fn validate(&self, batch_size: usize, max_active: usize) -> Result<()> {
        if self.device_batch.batch_size != batch_size || self.device_batch.max_active != max_active {
            return Err(CudaCppError::message(format!(
                "SFNN upload slot layout mismatch: slot batch_size={} max_active={}, expected batch_size={} max_active={}",
                self.device_batch.batch_size, self.device_batch.max_active, batch_size, max_active
            )));
        }
        self.device_batch.validate()?;
        expect_len("sfnn upload slot targets", batch_size, self.targets.len())?;
        expect_len("sfnn upload slot entry_weights", batch_size, self.entry_weights.len())?;
        expect_len("sfnn upload slot pinned buckets", batch_size, self.pinned_buckets.len())?;
        expect_len("sfnn upload slot pinned targets", batch_size, self.pinned_targets.len())?;
        expect_len("sfnn upload slot pinned entry_weights", batch_size, self.pinned_entry_weights.len())?;
        let sparse_len = batch_size
            .checked_mul(max_active)
            .ok_or_else(|| CudaCppError::message("SFNN upload slot sparse length overflow"))?;
        expect_len("sfnn upload slot pinned stm_indices", sparse_len, self.pinned_stm_indices.len())?;
        expect_len("sfnn upload slot pinned nstm_indices", sparse_len, self.pinned_nstm_indices.len())
    }
}

#[derive(Debug)]
pub struct SfnnTrainStepRunner {
    ft_half_moments_enabled: bool,
    // Keep the rebased momentum in FP32 through the first subsequent update.
    ft_half_moments_defer_once: bool,
    ft_half_moments: Option<FtHalfMoments>,
    ft_half_moments_clipped_pending: u64,
    ft_half_moments_nan_pending: u64,
    pub l1_revival_flags: u8,
    /// Encoded last actual L1 reset epoch (0 = none, None = legacy unknown).
    pub l1_last_reset_epoch: Option<usize>,
    pub l1_suppress_until: Option<usize>,
    pub l2_revival_flags: u8,
    pub revival_rng: revival_rng::RevivalRng,
    layer_qat: layer_qat::State,
    bn_qat: Option<bn_qat::State>,
    pub batch_norm: Option<batch_norm::Network>,
    experimental_output_centers: Option<(F32Buffer, F32Buffer)>,
    output_center_sums: Option<(F32Buffer, F32Buffer)>,
    output_center_batches: usize,
    l1_center_buffers: Option<(F32Buffer, F32Buffer)>,
    l1_center_batches: usize,
    ft_saturation_guard: Option<ft_saturation_guard::State>,
    output_center_bucketwise: bool,
    pending_gradient_batches: usize,
    pub shape: SfnnForwardShape,
    pub batch_size: usize,
    pub max_active: usize,
    pub device_batch: SfnnForwardDeviceBatch,
    pub targets: F32Buffer,
    pub entry_weights: F32Buffer,
    pub dirty_buckets: I32Buffer,
    pub residual_count_decay_by_stack: F32Buffer,
    pub residual_count_decay_enabled: bool,
    pub residual_count_gates_by_stack: F32Buffer,
    pub residual_count_gates_enabled: bool,
    pub factorizer_axis_confidences: F32Buffer,
    pub factorizer_axis_confidences_enabled: bool,
    pub weights: SfnnForwardDeviceWeights,
    /// With FT FP16 moments enabled, call `synchronize_ft_optimizer_moments`
    /// before accessing the FT momentum/velocity buffers directly.
    /// Disable FP16 moments before modifying those buffers directly.
    pub optimizer_states: SfnnRangerOptimizerStates,
    pub factorizer: SfnnFactorizerActive,
    pub factorizer_alpha: SfnnFactorizerAlpha,
    pub forward_workspace: SfnnForwardWorkspace,
    pub loss_workspace: ScalarLossWorkspace,
    pub backward_workspace: SfnnBackwardWorkspace,
    pub upload_slots: Vec<SfnnTrainStepUploadSlot>,
    pub next_upload_slot: usize,
}

#[derive(Debug)]
pub struct SfnnTrainStepRunnerSnapshot {
    ft_half_moments_defer_once: bool,
    pub l1_revival_flags: u8,
    /// Encoded last actual L1 reset epoch (0 = none, None = legacy unknown).
    pub l1_last_reset_epoch: Option<usize>,
    pub l1_suppress_until: Option<usize>,
    pub l2_revival_flags: u8,
    pub revival_rng: revival_rng::RevivalRng,
    pub batch_norm: batch_norm::NetworkState,
    pub residual_count_decay_by_stack: F32Buffer,
    pub residual_count_decay_enabled: bool,
    pub residual_count_gates_by_stack: F32Buffer,
    pub residual_count_gates_enabled: bool,
    pub factorizer_axis_confidences: F32Buffer,
    pub factorizer_axis_confidences_enabled: bool,
    pub weights: SfnnForwardDeviceWeights,
    pub optimizer_states: SfnnRangerOptimizerStates,
    pub factorizer: SfnnFactorizerActive,
    pub factorizer_alpha: SfnnFactorizerAlpha,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SfnnUpdateScope {
    All,
    L2L3,
    L3Only,
    BiasOnly,
    L3BiasOnly,
}

impl Default for SfnnUpdateScope {
    fn default() -> Self {
        Self::All
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SfnnUpdateLayer {
    L0,
    L1,
    L2,
    L3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SfnnUpdateParamKind {
    Weight,
    Bias,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SfnnAxisRebaseStateKind {
    SlowParams,
    Momentum,
    Velocity,
}

impl SfnnUpdateScope {
    fn allows(self, layer: SfnnUpdateLayer, kind: SfnnUpdateParamKind) -> bool {
        match self {
            Self::All => true,
            Self::L2L3 => matches!(layer, SfnnUpdateLayer::L2 | SfnnUpdateLayer::L3),
            Self::L3Only => matches!(layer, SfnnUpdateLayer::L3),
            Self::BiasOnly => matches!(kind, SfnnUpdateParamKind::Bias),
            Self::L3BiasOnly => matches!(layer, SfnnUpdateLayer::L3) && matches!(kind, SfnnUpdateParamKind::Bias),
        }
    }
}

/// Weight decay for Stockfish-style parameter groups.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightDecayGroups {
    pub ft: f32,
    pub virtual_ft: f32,
    pub dense: f32,
    pub factorized: f32,
}
// The Ranger kernel multiplies decay by its bias-corrected step size.
// Grouped decay uses the AdamW convention: weight *= 1 - lr * decay.
fn grouped_decay_for_kernel(params: RangerUpdateParams, decay: f32, adamw: bool) -> f32 {
    if adamw || params.sgd_momentum.is_some() { return decay; }
    match params.update_scale() { Ok(scale) if scale.step_size > 0.0 => decay / scale.step_size, _ => decay }
}
impl WeightDecayGroups {
    fn validate(self) -> Result<()> {
        if [self.ft, self.virtual_ft, self.dense, self.factorized].into_iter().any(|v| !v.is_finite() || v < 0.0) {
            return Err(CudaCppError::message("weight decay must be finite and non-negative"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SfnnLayerLrMultipliers {
    /// LR multiplier for BN gamma/beta only; zero freezes affine optimizer state too.
    pub bn_affine: f32,
    /// Input-centered optimizer coordinates for L2/L3 over all accumulated batches.
    pub l2_l3_center: bool,
    /// Input-centered optimizer coordinates for dense L1 residual/shared weights.
    pub l1_center: bool,
    /// Project folded L1 fast/slow weights after updates; does not change biases or moments.
    pub l1_effective_weight_clip: bool,
    pub ft_saturation_penalty: f32,
    pub ft_saturation_rate: f32,
    pub ft_saturation_patience: usize,
    pub norm_loss_strength: f32,
    pub ft_bucket_lr_mult: f32,
    pub threat_lr_mult: f32,
    pub weight_decays: Option<WeightDecayGroups>,
    pub ft_physical_rows: usize,
    /// Row boundaries for the bucketed and ThreatFull physical FT groups.
    pub ft_bucket_rows: usize,
    pub threat_rows: usize,
    pub l0: f32,
    pub l1: f32,
    pub l2: f32,
    /// Additional multiplier for L2 bias updates, relative to L2 weights.
    pub l2_bias: f32,
    pub l3: f32,
    pub update_scope: SfnnUpdateScope,
    pub factorizer_residual_decay: f32,
    pub saturation_penalty: f32,
    pub saturation_threshold: f32,
    /// Apply tatara's per-tensor bounds after RAdam (not after Lookahead).
    /// When false, use RangerUpdateParams' bounds for every tensor.
    pub tatara_weight_clip: bool,
    /// Training-only L1 fake quantization; FP32 master parameters use identity STE.
    pub qat_l1: bool,
    pub qat_ft: bool,
    /// Quantize FT weights to i8 at QA=127 while retaining i16 FT biases.
    pub qat_ft_i8: bool,
    pub qat_l2: bool,
    pub qat_l3: bool,
    pub qat_ft_virtual_rows: usize,
}

impl Default for SfnnLayerLrMultipliers {
    fn default() -> Self {
        Self {
            bn_affine: 1.0,
            l2_l3_center: false,
            l1_center: false,
            l1_effective_weight_clip: false,
            ft_saturation_penalty: 0.0,
            ft_saturation_rate: 0.2,
            ft_saturation_patience: 1,
            norm_loss_strength: 0.0,
            ft_bucket_lr_mult: 1.0,
            threat_lr_mult: 1.0,
            weight_decays: None,
            ft_physical_rows: 0,
            ft_bucket_rows: 0,
            threat_rows: 0,
            l0: 1.0,
            l1: 1.0,
            l2: 1.0,
            l2_bias: 1.0,
            l3: 1.0,
            update_scope: SfnnUpdateScope::All,
            factorizer_residual_decay: 0.0,
            saturation_penalty: 0.0,
            saturation_threshold: 127.0,
            tatara_weight_clip: false,
            qat_l1: false,
            qat_ft: false,
            qat_ft_i8: false,
            qat_l2: false,
            qat_l3: false,
            qat_ft_virtual_rows: 0,
        }
    }
}

impl SfnnLayerLrMultipliers {
    pub fn validate(self) -> Result<()> {
        if let Some(decays) = self.weight_decays { decays.validate()?; }
        if self.qat_ft_i8 && !self.qat_ft {
            return Err(CudaCppError::message("FT8 QAT requires FT QAT enabled"));
        }
        if !self.ft_saturation_penalty.is_finite() || self.ft_saturation_penalty < 0.0
            || !self.ft_saturation_rate.is_finite() || self.ft_saturation_rate <= 0.0 || self.ft_saturation_rate > 1.0
            || self.ft_saturation_patience == 0 || self.ft_saturation_patience > i32::MAX as usize {
            return Err(CudaCppError::message("FT saturation guard requires finite strength >=0, rate in (0,1], and patience in 1..=2147483647"));
        }
        if self.ft_saturation_penalty > 0.0 && self.update_scope != SfnnUpdateScope::All {
            return Err(CudaCppError::message("FT saturation guard requires update scope all"));
        }
        if !self.norm_loss_strength.is_finite() || self.norm_loss_strength < 0.0 {
            return Err(CudaCppError::message("SFNN norm loss strength must be finite and non-negative"));
        }
        for (name, value) in [("ft_bucket", self.ft_bucket_lr_mult), ("threat", self.threat_lr_mult), ("bn_affine", self.bn_affine), ("l0", self.l0), ("l1", self.l1), ("l2", self.l2), ("l2_bias", self.l2_bias), ("l3", self.l3)] {
            if !(value.is_finite() && value >= 0.0) {
                return Err(CudaCppError::message(format!(
                    "SFNN {name} learning-rate multiplier must be finite and non-negative"
                )));
            }
        }
        if !(self.l2 * self.l2_bias).is_finite() {
            return Err(CudaCppError::message("SFNN L2 bias learning-rate multiplier overflow"));
        }
        if !(self.factorizer_residual_decay.is_finite() && self.factorizer_residual_decay >= 0.0) {
            return Err(CudaCppError::message("SFNN factorizer residual decay must be finite and non-negative"));
        }
        if !(self.saturation_penalty.is_finite() && self.saturation_penalty >= 0.0) {
            return Err(CudaCppError::message("SFNN saturation penalty must be finite and non-negative"));
        }
        if !(self.saturation_threshold.is_finite()
            && self.saturation_threshold > 0.0
            && self.saturation_threshold <= 128.0)
        {
            return Err(CudaCppError::message("SFNN saturation threshold must be finite and in (0, 128]"));
        }
        Ok(())
    }

    fn layer_multiplier(self, layer: SfnnUpdateLayer) -> f32 {
        match layer {
            SfnnUpdateLayer::L0 => self.l0,
            SfnnUpdateLayer::L1 => self.l1,
            SfnnUpdateLayer::L2 => self.l2,
            SfnnUpdateLayer::L3 => self.l3,
        }
    }

    fn param_multiplier(self, layer: SfnnUpdateLayer, kind: SfnnUpdateParamKind) -> f32 {
        if !self.update_scope.allows(layer, kind) { return 0.0; }
        let factor = if matches!((layer, kind), (SfnnUpdateLayer::L2, SfnnUpdateParamKind::Bias)) { self.l2_bias } else { 1.0 };
        self.layer_multiplier(layer) * factor
    }

    /// Whether each SGD momentum group is updated, in the same order used by
    /// `rescale_sgd_momentum_by_group`. Call after validating multipliers.
    pub fn active_momentum_groups(self) -> [bool; 8] {
        use SfnnUpdateLayer::{L0, L1, L2, L3};
        use SfnnUpdateParamKind::{Bias, Weight};
        [(L0, Weight), (L0, Bias), (L1, Weight), (L1, Bias),
         (L2, Weight), (L2, Bias), (L3, Weight), (L3, Bias)]
            .map(|(layer, kind)| self.param_multiplier(layer, kind) > 0.0)
    }

    fn factorizer_clip_params(self, params: RangerUpdateParams, layer: SfnnUpdateLayer, kind: SfnnUpdateParamKind) -> RangerUpdateParams {
        let mut result = self.clip_params(params, layer, kind);
        if let Some(decays) = self.weight_decays {
            result.radam.decay = if matches!(kind, SfnnUpdateParamKind::Weight) { grouped_decay_for_kernel(params, decays.factorized, false) } else { 0.0 };
        }
        result
    }

    fn clip_params(
        self,
        mut params: RangerUpdateParams,
        layer: SfnnUpdateLayer,
        kind: SfnnUpdateParamKind,
    ) -> RangerUpdateParams {
        if let Some(decays) = self.weight_decays {
            params.radam.decay = match (layer, kind) {
                (_, SfnnUpdateParamKind::Bias) => params.radam.decay,
                (SfnnUpdateLayer::L0, _) => grouped_decay_for_kernel(params, decays.ft, false),
                _ => params.radam.decay + grouped_decay_for_kernel(params, decays.dense, false),
            };
        }
        params.norm_loss_strength = if matches!((layer, kind), (SfnnUpdateLayer::L0, SfnnUpdateParamKind::Weight)) {
            0.0
        } else {
            self.norm_loss_strength
        };
        params.norm_loss_before = params.norm_loss_strength != 0.0
            && matches!((layer, kind), (SfnnUpdateLayer::L3, SfnnUpdateParamKind::Bias));
        if self.tatara_weight_clip {
            // FT uses i16; the output bias uses i32. L1/L2 biases deliberately
            // share the dense-weight bound, matching tatara's LayerStack trainer.
            let bounded = matches!(layer, SfnnUpdateLayer::L1 | SfnnUpdateLayer::L2)
                || matches!((layer, kind), (SfnnUpdateLayer::L3, SfnnUpdateParamKind::Weight));
            let limit = if bounded { 127.0 / 64.0 } else { f32::MAX };
            params.radam.min_weight = -limit;
            params.radam.max_weight = limit;
            params.clip_after_lookahead = false;
        }
        params
    }
}

/// Learning-rate reference for each SGD momentum group. A group keeps its
/// last active reference while frozen, including across checkpoint resumes.
#[derive(Debug, Clone, PartialEq)]
pub struct SgdMomentumReferences {
    last_lr: [Option<f32>; 8],
    active: [bool; 8],
}

impl SgdMomentumReferences {
    pub fn new() -> Self { Self { last_lr: [None; 8], active: [false; 8] } }

    /// Bootstrap older checkpoints that stored a single last-update LR.
    pub fn from_legacy_lr(lr: f32) -> Result<Self> {
        if !lr.is_finite() || lr <= 0.0 {
            return Err(CudaCppError::message("invalid legacy SGD momentum reference LR"));
        }
        Ok(Self { last_lr: [Some(lr); 8], active: [true; 8] })
    }

    /// Call once per optimizer update; `restart` denotes an epoch LR restart.
    /// A newly active group with no reference is assumed to have zero momentum.
    pub fn update(&mut self, lr: f32, active: [bool; 8], restart: bool) -> Result<[f32; 8]> {
        if !lr.is_finite() || lr <= 0.0 {
            return Err(CudaCppError::message("SGD momentum reference LR must be finite and positive"));
        }
        let mut ratios = [1.0; 8];
        for i in 0..8 {
            if active[i] {
                if (restart || !self.active[i]) && self.last_lr[i].is_some() {
                    ratios[i] = self.last_lr[i].unwrap() / lr;
                    if !ratios[i].is_finite() {
                        return Err(CudaCppError::message("SGD momentum reference ratio overflow"));
                    }
                }
            }
        }
        for i in 0..8 {
            if active[i] { self.last_lr[i] = Some(lr); }
            self.active[i] = active[i];
        }
        Ok(ratios)
    }

    /// Versioned fixed-size checkpoint payload; zero LR denotes no reference.
    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = vec![1u8];
        for i in 0..8 {
            bytes.extend_from_slice(&self.last_lr[i].unwrap_or(0.0).to_le_bytes());
            bytes.push(u8::from(self.active[i]));
        }
        bytes
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != 41 || bytes[0] != 1 {
            return Err(CudaCppError::message("invalid SGD momentum reference checkpoint format"));
        }
        let mut result = Self::new();
        for i in 0..8 {
            let offset = 1 + 5 * i;
            let lr = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            let flag = bytes[offset + 4];
            if !lr.is_finite() || lr < 0.0 || flag > 1 || (flag == 1 && lr == 0.0) {
                return Err(CudaCppError::message(format!("invalid SGD momentum reference group {i}")));
            }
            result.last_lr[i] = (lr > 0.0).then_some(lr);
            result.active[i] = flag == 1;
        }
        Ok(result)
    }
}

impl Default for SgdMomentumReferences {
    fn default() -> Self { Self::new() }
}

impl SfnnTrainStepRunner {
    /// Rebase gradient-buffer SGD momentum when the learning rate is restarted.
    /// Keep the previous velocity contribution invariant: lr_new * m_new =
    /// lr_old * m_old. Weight remainders and master weights are untouched.
    pub fn rescale_sgd_momentum(&mut self, ctx: &Context, ratio: f32) -> Result<()> {
        self.rescale_sgd_momentum_by_group(ctx, [ratio; 8])
    }

    /// Scale momentum independently for FT, L1, L2 and L3 weights/biases.
    /// Ratios are ordered [FT weight, FT bias, L1 weight, L1 bias,
    /// L2 weight, L2 bias, L3 weight, L3 bias]. Factorizer tensors follow
    /// the corresponding layer and parameter kind.
    pub fn rescale_sgd_momentum_by_group(&mut self, ctx: &Context, ratios: [f32; 8]) -> Result<()> {
        if self.pending_gradient_batches != 0 {
            return Err(CudaCppError::message("SGD momentum rebase requires an optimizer-update boundary"));
        }
        if ratios.iter().any(|ratio| !ratio.is_finite() || *ratio < 0.0) {
            return Err(CudaCppError::message("invalid SGD momentum rebase ratio"));
        }
        if ratios.iter().all(|ratio| *ratio == 1.0) { return Ok(()); }
        if ratios[0] != 1.0 {
            // Only FT weights have a half-moment cache. Preserve it when a
            // different group is rebased so FT precision and update behavior
            // do not change as a side effect of another layer's restart.
            self.invalidate_ft_half_moments(ctx)?;
            // The next epoch may enable FP16 moments after this rebase, including
            // when resuming into a freshly constructed runner.
            self.ft_half_moments_defer_once = true;
        }
        let states = &self.optimizer_states;
        let groups: [&[Option<&RangerParamState>]; 8] = [
            &[Some(&states.l0w)], &[Some(&states.l0b)],
            &[Some(&states.l1w), states.l1fw.as_ref(), states.l1axw.as_ref()],
            &[Some(&states.l1b), states.l1fb.as_ref(), states.l1axb.as_ref()],
            &[Some(&states.l2w), states.l2fw.as_ref(), states.l2axw.as_ref()],
            &[Some(&states.l2b), states.l2fb.as_ref(), states.l2axb.as_ref()],
            &[Some(&states.l3w), states.l3fw.as_ref(), states.l3axw.as_ref()],
            &[Some(&states.l3b), states.l3fb.as_ref(), states.l3axb.as_ref()],
        ];
        let mut scales = Vec::new();
        for (ratio, group) in ratios.into_iter().zip(groups) {
            if ratio == 1.0 { continue; }
            let scale = F32Buffer::from_host(ctx, &[ratio])?;
            for state in group.iter().flatten() {
                scale_axis_rows_f32_device(ctx, &state.momentum, &scale, 1, state.momentum.len())?;
            }
            scales.push(scale);
        }
        // The temporary scale buffer must remain alive until every kernel has
        // consumed it, including when training uses asynchronous uploads.
        ctx.synchronize()
    }

    /// Synchronize the public FP32 FT optimizer buffers with the optional
    /// FP16 state. `read_optimizer_states` and snapshots do this automatically.
    pub fn synchronize_ft_optimizer_moments(&self, ctx: &Context) -> Result<()> {
        self.sync_ft_half_moments(ctx)?;
        ctx.synchronize()
    }
    fn sync_ft_half_moments(&self, ctx: &Context) -> Result<()> {
        if let Some(half) = &self.ft_half_moments { half.decode(ctx, &self.optimizer_states.l0w)?; }
        Ok(())
    }

    fn invalidate_ft_half_moments(&mut self, ctx: &Context) -> Result<()> {
        if let Some(half) = &self.ft_half_moments {
            half.decode(ctx, &self.optimizer_states.l0w)?;
            let counts = half.take_counts(ctx)?;
            self.ft_half_moments_clipped_pending = self.ft_half_moments_clipped_pending.saturating_add(counts[0]);
            self.ft_half_moments_nan_pending = self.ft_half_moments_nan_pending.saturating_add(counts[1]);
        }
        self.ft_half_moments = None;
        Ok(())
    }

    pub fn set_ft_fp16_moments(&mut self, ctx: &Context, enabled: bool) -> Result<()> {
        if self.ft_half_moments_enabled == enabled { return Ok(()); }
        if self.pending_gradient_batches != 0 {
            return Err(CudaCppError::message("cannot change FT FP16 moments with pending gradients"));
        }
        if !enabled { self.invalidate_ft_half_moments(ctx)?; }
        self.ft_half_moments_enabled = enabled;
        Ok(())
    }

    pub fn take_ft_fp16_moments_clipped(&mut self, ctx: &Context) -> Result<u64> {
        Ok(self.take_ft_fp16_moments_counts(ctx)?[0])
    }
    /// Returns counts of clipped values and NaNs, respectively, and resets both.
    pub fn take_ft_fp16_moments_counts(&mut self, ctx: &Context) -> Result<[u64; 2]> {
        let counts = if let Some(half) = &self.ft_half_moments { half.take_counts(ctx)? } else { [0; 2] };
        let total = [self.ft_half_moments_clipped_pending.saturating_add(counts[0]),
            self.ft_half_moments_nan_pending.saturating_add(counts[1])];
        self.ft_half_moments_clipped_pending = 0;
        self.ft_half_moments_nan_pending = 0;
        Ok(total)
    }
    /// Build the quantized inference model, folding BN on-device when enabled.
    pub fn build_quantized_proxy(&self,ctx:&Context,base_input_size:usize,virtual_rows:usize,
        proxy:&SfnnForwardDeviceWeights)->Result<()> {
        let _bn=self.batch_norm.as_ref().map(|b|b.bind(ctx,1,false)).transpose()?;
        sfnn_build_quantized_proxy_device(ctx,base_input_size,virtual_rows,&self.weights,proxy,
            self.factorizer,self.factorizer_alpha,
            self.residual_count_gates_enabled.then_some(&self.residual_count_gates_by_stack),
            self.factorizer_axis_confidences_enabled.then_some(&self.factorizer_axis_confidences))
    }
    fn prepare_l1_qat(&mut self, ctx: &Context, enabled: bool) -> Result<()> {
        // The selected-layer wrapper temporarily owns its buffers during a
        // step. Reaching here with cached buffers means all its flags are off.
        // Release them when an epoch schedule disables selected-layer QAT.
        self.layer_qat = Default::default();
        // Fold the many-bucket pair factors into FP32 scratch once per update.
        // This uses the same fast forward/input-gradient kernels as QAT without
        // quantizing master weights, activations, or optimizer state.
        let fold_fp32 = !enabled && self.shape.num_stacks == 648 && self.shape.l1_out() == 16
            && self.batch_size >= 1024 && !self.shape.has_compact_l1()
            && self.factorizer.any_axis() && self.batch_norm.is_none()
            && !self.residual_count_gates_enabled
            && std::env::var_os("BULLETOU_DISABLE_FP32_L1_FOLD").is_none();
        if !enabled && !fold_fp32 {
            self.forward_workspace.qat_l1 = None;
            self.forward_workspace.qat_l1_active.set(false);
        } else if self.forward_workspace.qat_l1.as_ref().is_none_or(|q| q.quantized != enabled) {
            self.forward_workspace.qat_l1 = Some(SfnnL1Qat {
                weights: F32Buffer::new(ctx, self.shape.l1w_len()?)?,
                bias: F32Buffer::new(ctx, self.shape.num_stacks * self.shape.l1_out())?,
                refresh: std::cell::Cell::new(true),
                quantized: enabled,
            });
        }
        Ok(())
    }

    pub fn new(
        ctx: &Context,
        initial_weights: SfnnForwardHostWeights<'_>,
        batch_size: usize,
        max_active: usize,
    ) -> Result<Self> {
        let factorizer = SfnnFactorizerActive::from_host(initial_weights);
        Self::new_with_factorizer(ctx, initial_weights, batch_size, max_active, factorizer, SfnnFactorizerAlpha::ONE)
    }

    pub fn new_with_factorizer(
        ctx: &Context,
        initial_weights: SfnnForwardHostWeights<'_>,
        batch_size: usize,
        max_active: usize,
        factorizer: SfnnFactorizerActive,
        factorizer_alpha: SfnnFactorizerAlpha,
    ) -> Result<Self> {
        let optimizer_states = SfnnRangerOptimizerStates::from_host_weights(ctx, initial_weights)?;
        Self::with_device_optimizer_states(
            ctx,
            initial_weights,
            optimizer_states,
            batch_size,
            max_active,
            factorizer,
            factorizer_alpha,
        )
    }

    pub fn with_optimizer_states(
        ctx: &Context,
        initial_weights: SfnnForwardHostWeights<'_>,
        optimizer_states: SfnnRangerOptimizerHostStates<'_>,
        batch_size: usize,
        max_active: usize,
    ) -> Result<Self> {
        let factorizer = SfnnFactorizerActive::from_host(initial_weights);
        Self::with_optimizer_states_and_factorizer(
            ctx,
            initial_weights,
            optimizer_states,
            batch_size,
            max_active,
            factorizer,
            SfnnFactorizerAlpha::ONE,
        )
    }

    pub fn with_optimizer_states_and_factorizer(
        ctx: &Context,
        initial_weights: SfnnForwardHostWeights<'_>,
        optimizer_states: SfnnRangerOptimizerHostStates<'_>,
        batch_size: usize,
        max_active: usize,
        factorizer: SfnnFactorizerActive,
        factorizer_alpha: SfnnFactorizerAlpha,
    ) -> Result<Self> {
        let optimizer_states =
            SfnnRangerOptimizerStates::from_host_states(ctx, initial_weights.shape, optimizer_states)?;
        Self::with_device_optimizer_states(
            ctx,
            initial_weights,
            optimizer_states,
            batch_size,
            max_active,
            factorizer,
            factorizer_alpha,
        )
    }

    fn with_device_optimizer_states(
        ctx: &Context,
        initial_weights: SfnnForwardHostWeights<'_>,
        optimizer_states: SfnnRangerOptimizerStates,
        batch_size: usize,
        max_active: usize,
        factorizer: SfnnFactorizerActive,
        factorizer_alpha: SfnnFactorizerAlpha,
    ) -> Result<Self> {
        initial_weights.validate()?;
        factorizer.validate_for_shape(initial_weights.shape)?;
        factorizer_alpha.validate()?;
        if batch_size == 0 {
            return Err(CudaCppError::message("SFNN train-step batch_size must be greater than zero"));
        }
        if max_active == 0 {
            return Err(CudaCppError::message("SFNN train-step max_active must be greater than zero"));
        }

        let shape = initial_weights.shape;
        let sparse_len = batch_size
            .checked_mul(max_active)
            .ok_or_else(|| CudaCppError::message("SFNN train-step sparse length overflow"))?;
        let mut upload_slots = Vec::with_capacity(2);
        for _ in 0..2 {
            upload_slots.push(SfnnTrainStepUploadSlot::new(ctx, batch_size, max_active)?);
        }
        let weights = SfnnForwardDeviceWeights::from_host(ctx, initial_weights)?;
        let backward_workspace =
            SfnnBackwardWorkspace::new(ctx, SfnnBackwardWorkspaceLayout::new(shape, batch_size, max_active))?;
        backward_workspace.zero_parameter_gradients(ctx)?;
        Ok(Self {
            shape,
            batch_size,
            max_active,
            ft_half_moments_enabled: false,
            ft_half_moments_defer_once: false,
            ft_half_moments: None,
            ft_half_moments_clipped_pending: 0,
            ft_half_moments_nan_pending: 0,
            device_batch: SfnnForwardDeviceBatch {
                batch_size,
                max_active,
                stm_indices: I32Buffer::new(ctx, sparse_len)?,
                nstm_indices: I32Buffer::new(ctx, sparse_len)?,
                buckets: I32Buffer::new(ctx, batch_size)?,
            },
            targets: F32Buffer::new(ctx, batch_size)?,
            entry_weights: F32Buffer::new(ctx, batch_size)?,
            dirty_buckets: I32Buffer::new(ctx, shape.num_stacks)?,
            residual_count_decay_by_stack: F32Buffer::new(ctx, shape.num_stacks)?,
            residual_count_decay_enabled: false,
            residual_count_gates_by_stack: F32Buffer::new(ctx, shape.num_stacks)?,
            residual_count_gates_enabled: false,
            factorizer_axis_confidences: F32Buffer::new(ctx, shape.factorizer_axis_count())?,
            factorizer_axis_confidences_enabled: false,
            weights,
            optimizer_states,
            factorizer,
            factorizer_alpha,
            output_center_sums: None,
            output_center_batches: 0,
            l1_center_buffers: None,
            l1_center_batches: 0,
            ft_saturation_guard: None,
            batch_norm: None,
            bn_qat: None,
            layer_qat: Default::default(),
            l1_revival_flags: 0,
            l1_last_reset_epoch: Some(0),
            l1_suppress_until: Some(0),
            l2_revival_flags: 0,
            revival_rng: Default::default(),
            output_center_bucketwise: std::env::var("BULLETOU_EXPERIMENT_OUTPUT_CENTER_BUCKET").as_deref()==Ok("1"),
            pending_gradient_batches: 0,
            experimental_output_centers: if std::env::var("BULLETOU_EXPERIMENT_OUTPUT_CENTER").as_deref() == Ok("gpu")
                && std::env::var("BULLETOU_EXPERIMENT_OUTPUT_CENTER_BUCKET").as_deref() != Ok("1") {
                Some((F32Buffer::new(ctx, 32 * shape.l2_in())?, F32Buffer::new(ctx, 32 * shape.l2_size)?))
            } else { None },
            forward_workspace: SfnnForwardWorkspace::new(ctx, SfnnForwardWorkspaceLayout::new(shape, batch_size))?,
            loss_workspace: ScalarLossWorkspace::new(ctx, ScalarLossWorkspaceLayout::new(batch_size))?,
            backward_workspace,
            upload_slots,
            next_upload_slot: 0,
        })
    }

    pub fn set_residual_count_decay_by_stack(&mut self, ctx: &Context, values: Option<&[f32]>) -> Result<()> {
        match values {
            Some(values) => {
                expect_len("SFNN residual count decay by-stack coefficients", self.shape.num_stacks, values.len())?;
                for &value in values {
                    if !(value.is_finite() && value >= 0.0) {
                        return Err(CudaCppError::message(
                            "SFNN residual count decay by-stack coefficients must be finite and non-negative",
                        ));
                    }
                }
                self.residual_count_decay_by_stack.upload(ctx, values)?;
                self.residual_count_decay_enabled = values.iter().any(|&value| value != 0.0);
            }
            None => {
                self.residual_count_decay_by_stack.fill(ctx, 0.0)?;
                self.residual_count_decay_enabled = false;
            }
        }
        Ok(())
    }

    pub fn set_residual_count_gates_by_stack(&mut self, ctx: &Context, values: Option<&[f32]>) -> Result<()> {
        self.forward_workspace.invalidate_l1_qat();
        match values {
            Some(values) => {
                expect_len("SFNN residual count gates by-stack coefficients", self.shape.num_stacks, values.len())?;
                for &value in values {
                    if !(value.is_finite() && (0.0..=1.0).contains(&value)) {
                        return Err(CudaCppError::message(
                            "SFNN residual count gates by-stack coefficients must be finite and in [0, 1]",
                        ));
                    }
                }
                self.residual_count_gates_by_stack.upload(ctx, values)?;
                self.residual_count_gates_enabled = values.iter().any(|&value| value != 1.0);
            }
            None => {
                self.residual_count_gates_by_stack.fill(ctx, 1.0)?;
                self.residual_count_gates_enabled = false;
            }
        }
        Ok(())
    }

    pub fn set_factorizer_axis_confidences(&mut self, ctx: &Context, values: Option<&[f32]>) -> Result<()> {
        self.forward_workspace.invalidate_l1_qat();
        match values {
            Some(values) => {
                expect_len(
                    "SFNN factorizer axis multiplier coefficients",
                    self.shape.factorizer_axis_count(),
                    values.len(),
                )?;
                for &value in values {
                    if !(value.is_finite() && (0.0..=SfnnFactorizerAlpha::MAX).contains(&value)) {
                        return Err(CudaCppError::message(
                            "SFNN factorizer axis multiplier coefficients must be finite and within the factorizer alpha range",
                        ));
                    }
                }
                self.factorizer_axis_confidences.upload(ctx, values)?;
                self.factorizer_axis_confidences_enabled = values.iter().any(|&value| value != 1.0);
            }
            None => {
                self.factorizer_axis_confidences.fill(ctx, 1.0)?;
                self.factorizer_axis_confidences_enabled = false;
            }
        }
        Ok(())
    }

    fn scale_optional_axis_rows(
        ctx: &Context,
        values: Option<&F32Buffer>,
        row_scales: &F32Buffer,
        row_count: usize,
        row_len: usize,
    ) -> Result<()> {
        if let Some(values) = values {
            scale_axis_rows_f32_device(ctx, values, row_scales, row_count, row_len)?;
        }
        Ok(())
    }

    fn scale_optional_axis_optimizer_rows(
        ctx: &Context,
        state: Option<&RangerParamState>,
        row_scales: &F32Buffer,
        row_count: usize,
        row_len: usize,
        kind: SfnnAxisRebaseStateKind,
    ) -> Result<()> {
        let Some(state) = state else {
            return Ok(());
        };
        match kind {
            SfnnAxisRebaseStateKind::SlowParams => {
                scale_axis_rows_f32_device(ctx, &state.slow_params, row_scales, row_count, row_len)?;
            }
            SfnnAxisRebaseStateKind::Momentum => {
                scale_axis_rows_f32_device(ctx, &state.momentum, row_scales, row_count, row_len)?;
            }
            SfnnAxisRebaseStateKind::Velocity => {
                scale_axis_rows_f32_device(ctx, &state.velocity, row_scales, row_count, row_len)?;
            }
        }
        Ok(())
    }

    fn scale_axis_factorizer_weight_rows(&self, ctx: &Context, row_scales: &F32Buffer) -> Result<()> {
        let axes = self.shape.factorizer_axis_count();
        if axes == 0 {
            return Ok(());
        }
        {
            Self::scale_optional_axis_rows(
                ctx,
                self.weights.l1axw.as_ref(),
                row_scales,
                axes,
                checked_product("sfnn l1 axis rebase row", &[self.shape.ft_size, self.shape.l1_out()])?,
            )?;
            Self::scale_optional_axis_rows(ctx, self.weights.l1axb.as_ref(), row_scales, axes, self.shape.l1_out())?;
        }
        Self::scale_optional_axis_rows(
            ctx,
            self.weights.l2axw.as_ref(),
            row_scales,
            axes,
            checked_product("sfnn l2 axis rebase row", &[self.shape.l2_size, self.shape.l2_in()])?,
        )?;
        Self::scale_optional_axis_rows(ctx, self.weights.l2axb.as_ref(), row_scales, axes, self.shape.l2_size)?;
        Self::scale_optional_axis_rows(ctx, self.weights.l3axw.as_ref(), row_scales, axes, self.shape.l2_size)?;
        Self::scale_optional_axis_rows(ctx, self.weights.l3axb.as_ref(), row_scales, axes, 1)
    }

    fn scale_axis_factorizer_optimizer_rows(
        &self,
        ctx: &Context,
        row_scales: &F32Buffer,
        kind: SfnnAxisRebaseStateKind,
    ) -> Result<()> {
        let axes = self.shape.factorizer_axis_count();
        if axes == 0 {
            return Ok(());
        }
        {
            Self::scale_optional_axis_optimizer_rows(
                ctx,
                self.optimizer_states.l1axw.as_ref(),
                row_scales,
                axes,
                checked_product("sfnn l1 axis optimizer rebase row", &[self.shape.ft_size, self.shape.l1_out()])?,
                kind,
            )?;
            Self::scale_optional_axis_optimizer_rows(
                ctx,
                self.optimizer_states.l1axb.as_ref(),
                row_scales,
                axes,
                self.shape.l1_out(),
                kind,
            )?;
        }
        Self::scale_optional_axis_optimizer_rows(
            ctx,
            self.optimizer_states.l2axw.as_ref(),
            row_scales,
            axes,
            checked_product("sfnn l2 axis optimizer rebase row", &[self.shape.l2_size, self.shape.l2_in()])?,
            kind,
        )?;
        Self::scale_optional_axis_optimizer_rows(
            ctx,
            self.optimizer_states.l2axb.as_ref(),
            row_scales,
            axes,
            self.shape.l2_size,
            kind,
        )?;
        Self::scale_optional_axis_optimizer_rows(
            ctx,
            self.optimizer_states.l3axw.as_ref(),
            row_scales,
            axes,
            self.shape.l2_size,
            kind,
        )?;
        Self::scale_optional_axis_optimizer_rows(ctx, self.optimizer_states.l3axb.as_ref(), row_scales, axes, 1, kind)
    }

    fn scale_residual_stack_weight_rows(
        &self,
        ctx: &Context,
        row_scales: &F32Buffer,
        gate_l1: bool,
        gate_l2: bool,
        gate_l3: bool,
    ) -> Result<()> {
        let stacks = self.shape.num_stacks;
        if stacks == 0 {
            return Ok(());
        }
        if gate_l1 {
            Self::scale_optional_axis_rows(
                ctx,
                Some(&self.weights.l1w),
                row_scales,
                stacks,
                self.shape.l1w_len()? / stacks,
            )?;
        }
        if gate_l1 {
            Self::scale_optional_axis_rows(ctx, Some(&self.weights.l1b), row_scales, stacks, self.shape.l1_out())?;
        }
        if gate_l2 {
            Self::scale_optional_axis_rows(
                ctx,
                Some(&self.weights.l2w),
                row_scales,
                stacks,
                checked_product("sfnn l2 residual gate rebase row", &[self.shape.l2_size, self.shape.l2_in()])?,
            )?;
            Self::scale_optional_axis_rows(ctx, Some(&self.weights.l2b), row_scales, stacks, self.shape.l2_size)?;
        }
        if gate_l3 {
            Self::scale_optional_axis_rows(ctx, Some(&self.weights.l3w), row_scales, stacks, self.shape.l2_size)?;
            Self::scale_optional_axis_rows(ctx, Some(&self.weights.l3b), row_scales, stacks, 1)?;
        }
        Ok(())
    }

    fn scale_residual_stack_optimizer_rows(
        &self,
        ctx: &Context,
        row_scales: &F32Buffer,
        kind: SfnnAxisRebaseStateKind,
        gate_l1: bool,
        gate_l2: bool,
        gate_l3: bool,
    ) -> Result<()> {
        let stacks = self.shape.num_stacks;
        if stacks == 0 {
            return Ok(());
        }
        if gate_l1 {
            Self::scale_optional_axis_optimizer_rows(
                ctx,
                Some(&self.optimizer_states.l1w),
                row_scales,
                stacks,
                self.shape.l1w_len()? / stacks,
                kind,
            )?;
        }
        if gate_l1 {
            Self::scale_optional_axis_optimizer_rows(
                ctx,
                Some(&self.optimizer_states.l1b),
                row_scales,
                stacks,
                self.shape.l1_out(),
                kind,
            )?;
        }
        if gate_l2 {
            Self::scale_optional_axis_optimizer_rows(
                ctx,
                Some(&self.optimizer_states.l2w),
                row_scales,
                stacks,
                checked_product(
                    "sfnn l2 residual gate optimizer rebase row",
                    &[self.shape.l2_size, self.shape.l2_in()],
                )?,
                kind,
            )?;
            Self::scale_optional_axis_optimizer_rows(
                ctx,
                Some(&self.optimizer_states.l2b),
                row_scales,
                stacks,
                self.shape.l2_size,
                kind,
            )?;
        }
        if gate_l3 {
            Self::scale_optional_axis_optimizer_rows(
                ctx,
                Some(&self.optimizer_states.l3w),
                row_scales,
                stacks,
                self.shape.l2_size,
                kind,
            )?;
            Self::scale_optional_axis_optimizer_rows(
                ctx,
                Some(&self.optimizer_states.l3b),
                row_scales,
                stacks,
                1,
                kind,
            )?;
        }
        Ok(())
    }

    /// Discard SGD's sub-ULP update remainders before changing coordinates.
    /// Momentum and unrelated layers are left intact. The caller must only
    /// use this for SGD at an optimizer-update boundary.
    pub fn clear_sgd_factorizer_remainders(&mut self, ctx: &Context, ft: bool, l1: bool) -> Result<()> {
        if self.pending_gradient_batches != 0 {
            return Err(CudaCppError::message("SGD factorizer rebase requires an optimizer-update boundary"));
        }
        if ft { self.optimizer_states.l0w.velocity.fill(ctx, 0.0)?; }
        if l1 {
            self.optimizer_states.l1w.velocity.fill(ctx, 0.0)?;
            self.optimizer_states.l1b.velocity.fill(ctx, 0.0)?;
            for state in [&self.optimizer_states.l1axw, &self.optimizer_states.l1axb].into_iter().flatten() {
                state.velocity.fill(ctx, 0.0)?;
            }
        }
        Ok(())
    }

    /// Preserve FT/L1-shared contributions when their coefficients change.
    /// Positive -> zero folds into base and slow weights, resets mixed moments.
    /// Zero -> positive clears dormant shared weights and optimizer state.
    pub fn rebase_shared_factorizer_terms(
        &mut self,
        ctx: &Context,
        old_ft: f32,
        new_ft: f32,
        old_shared: f32,
        new_shared: f32,
    ) -> Result<()> {
        if old_ft != new_ft { self.invalidate_ft_half_moments(ctx)?; }
        self.forward_workspace.invalidate_l1_qat();
        shared_rebase_ratio(old_ft, new_ft)?;
        shared_rebase_ratio(old_shared, new_shared)?;
        let l1w_state = self.optimizer_states.l1fw.as_ref();
        let l1b_state = self.optimizer_states.l1fb.as_ref();
        let has_shared = self.weights.l1fw.is_some() && self.weights.l1fb.is_some();
        if has_shared && (l1w_state.is_none() || l1b_state.is_none()) {
            return Err(CudaCppError::message("L1 shared optimizer state missing during rebase"));
        }
        let gates = self.residual_count_gates();
        if has_shared && old_shared > 0.0 && new_shared == 0.0 {
            if let Some(gates) = gates {
                if gates.download(ctx)?.iter().any(|&g| g <= 0.0) {
                    return Err(CudaCppError::message(
                        "cannot rebase L1 shared alpha to zero: a residual count gate is zero; shared contribution cannot be folded into that bucket",
                    ));
                }
            }
        }
        const VIRTUAL: usize = 1_629;
        let base = match self.shape.input_size { 133_578 => Some(131_949), 74_934 => Some(73_305), _ => None };
        if let Some(base) = base {
            rebase_shared_device(
                ctx,
                &self.weights.l0w,
                &self.optimizer_states.l0w,
                &self.weights.l0w,
                &self.optimizer_states.l0w,
                None,
                base * self.shape.ft_size,
                VIRTUAL * self.shape.ft_size,
                base * self.shape.ft_size,
                0,
                0,
                old_ft,
                new_ft,
            )?;
        } else if old_ft != new_ft {
            return Err(CudaCppError::message("FT alpha requires SFNN HalfKA2 or HalfKA_hm2 with FT factorization enabled"));
        }
        if let (Some(w), Some(b), Some(ws), Some(bs)) =
            (self.weights.l1fw.as_ref(), self.weights.l1fb.as_ref(), l1w_state, l1b_state)
        {
            if self.shape.has_compact_l1() {
                l1_factorizer_switch::rebase_compact_shared(ctx,self.shape,&self.weights.l1w,
                    &self.optimizer_states.l1w,w,ws,gates,old_shared,new_shared)?;
            } else {
                rebase_shared_device(
                    ctx,
                    &self.weights.l1w,
                    &self.optimizer_states.l1w,
                    w,
                    ws,
                    gates,
                    self.weights.l1w.len(),
                    w.len(),
                    0,
                    self.shape.ft_size,
                    self.shape.l1_out(),
                    old_shared,
                    new_shared,
                )?;
            }
            rebase_shared_device(
                ctx,
                &self.weights.l1b,
                &self.optimizer_states.l1b,
                b,
                bs,
                gates,
                self.weights.l1b.len(),
                b.len(),
                0,
                0,
                0,
                old_shared,
                new_shared,
            )?;
        }
        Ok(())
    }

    pub fn rebase_axis_factorizer_terms(&mut self, ctx: &Context, weight_ratios: &[f32]) -> Result<()> {
        self.forward_workspace.invalidate_l1_qat();
        let axes = self.shape.factorizer_axis_count();
        expect_len("SFNN axis factorizer rebase ratios", axes, weight_ratios.len())?;
        if axes == 0 || weight_ratios.iter().all(|&ratio| ratio == 1.0) {
            return Ok(());
        }
        for &ratio in weight_ratios {
            if !(ratio.is_finite() && ratio >= 0.0) {
                return Err(CudaCppError::message(
                    "SFNN axis factorizer rebase ratios must be finite and non-negative",
                ));
            }
        }

        let momentum_ratios =
            weight_ratios.iter().map(|&ratio| if ratio > 0.0 { 1.0 / ratio } else { 0.0 }).collect::<Vec<_>>();
        let velocity_ratios = momentum_ratios.iter().map(|&ratio| ratio * ratio).collect::<Vec<_>>();

        self.factorizer_axis_confidences.upload(ctx, weight_ratios)?;
        self.scale_axis_factorizer_weight_rows(ctx, &self.factorizer_axis_confidences)?;
        self.scale_axis_factorizer_optimizer_rows(
            ctx,
            &self.factorizer_axis_confidences,
            SfnnAxisRebaseStateKind::SlowParams,
        )?;

        self.factorizer_axis_confidences.upload(ctx, momentum_ratios.as_slice())?;
        self.scale_axis_factorizer_optimizer_rows(
            ctx,
            &self.factorizer_axis_confidences,
            SfnnAxisRebaseStateKind::Momentum,
        )?;

        self.factorizer_axis_confidences.upload(ctx, velocity_ratios.as_slice())?;
        self.scale_axis_factorizer_optimizer_rows(
            ctx,
            &self.factorizer_axis_confidences,
            SfnnAxisRebaseStateKind::Velocity,
        )
    }

    pub fn rebase_residual_count_gate_terms(
        &mut self,
        ctx: &Context,
        weight_ratios: &[f32],
        old_factorizer: SfnnFactorizerActive,
        new_factorizer: SfnnFactorizerActive,
    ) -> Result<()> {
        self.forward_workspace.invalidate_l1_qat();
        let stacks = self.shape.num_stacks;
        expect_len("SFNN residual count gate rebase ratios", stacks, weight_ratios.len())?;
        if stacks == 0 || weight_ratios.iter().all(|&ratio| ratio == 1.0) {
            return Ok(());
        }
        for &ratio in weight_ratios {
            if !(ratio.is_finite() && ratio >= 0.0) {
                return Err(CudaCppError::message(
                    "SFNN residual count gate rebase ratios must be finite and non-negative",
                ));
            }
        }

        let gate_l1 = self.layer_has_active_factorizer_for(SfnnUpdateLayer::L1, old_factorizer)
            || self.layer_has_active_factorizer_for(SfnnUpdateLayer::L1, new_factorizer);
        let gate_l2 = self.layer_has_active_factorizer_for(SfnnUpdateLayer::L2, old_factorizer)
            || self.layer_has_active_factorizer_for(SfnnUpdateLayer::L2, new_factorizer);
        let gate_l3 = self.layer_has_active_factorizer_for(SfnnUpdateLayer::L3, old_factorizer)
            || self.layer_has_active_factorizer_for(SfnnUpdateLayer::L3, new_factorizer);
        if !gate_l1 && !gate_l2 && !gate_l3 {
            return Ok(());
        }

        let row_scales = F32Buffer::from_host(ctx, weight_ratios)?;
        self.scale_residual_stack_weight_rows(ctx, &row_scales, gate_l1, gate_l2, gate_l3)?;
        self.scale_residual_stack_optimizer_rows(
            ctx,
            &row_scales,
            SfnnAxisRebaseStateKind::SlowParams,
            gate_l1,
            gate_l2,
            gate_l3,
        )?;

        let momentum_ratios =
            weight_ratios.iter().map(|&ratio| if ratio > 0.0 { 1.0 / ratio } else { 0.0 }).collect::<Vec<_>>();
        let row_scales = F32Buffer::from_host(ctx, momentum_ratios.as_slice())?;
        self.scale_residual_stack_optimizer_rows(
            ctx,
            &row_scales,
            SfnnAxisRebaseStateKind::Momentum,
            gate_l1,
            gate_l2,
            gate_l3,
        )?;

        let velocity_ratios = momentum_ratios.iter().map(|&ratio| ratio * ratio).collect::<Vec<_>>();
        let row_scales = F32Buffer::from_host(ctx, velocity_ratios.as_slice())?;
        self.scale_residual_stack_optimizer_rows(
            ctx,
            &row_scales,
            SfnnAxisRebaseStateKind::Velocity,
            gate_l1,
            gate_l2,
            gate_l3,
        )
    }

    fn factorizer_axis_confidences(&self) -> Option<&F32Buffer> {
        if self.factorizer_axis_confidences_enabled && self.factorizer.any_axis() {
            Some(&self.factorizer_axis_confidences)
        } else {
            None
        }
    }

    fn residual_count_gates(&self) -> Option<&F32Buffer> {
        if self.residual_count_gates_enabled && self.factorizer.any() {
            Some(&self.residual_count_gates_by_stack)
        } else {
            None
        }
    }

    pub fn set_factorizer_config(
        &mut self,
        factorizer: SfnnFactorizerActive,
        factorizer_alpha: SfnnFactorizerAlpha,
    ) -> Result<()> {
        self.forward_workspace.invalidate_l1_qat();
        factorizer.validate_for_shape(self.shape)?;
        factorizer_alpha.validate()?;
        self.factorizer = factorizer;
        self.factorizer_alpha = factorizer_alpha;
        Ok(())
    }

    pub fn snapshot_device(&self, ctx: &Context) -> Result<SfnnTrainStepRunnerSnapshot> {
        // Snapshots do not contain accumulated gradients or the pending count.
        // Restoring one mid-update would silently discard those batches.
        if self.pending_gradient_batches != 0 {
            return Err(CudaCppError::message("SFNN snapshot requires an optimizer-update boundary; accumulated gradients are pending"));
        }
        self.sync_ft_half_moments(ctx)?;
        self.validate()?;
        Ok(SfnnTrainStepRunnerSnapshot {
            ft_half_moments_defer_once: self.ft_half_moments_defer_once,
            l1_revival_flags: self.l1_revival_flags,
            l1_last_reset_epoch: self.l1_last_reset_epoch,
            l1_suppress_until: self.l1_suppress_until,
            l2_revival_flags: self.l2_revival_flags,
            revival_rng: self.revival_rng,
            batch_norm: self.read_batch_norm_state(ctx)?,
            residual_count_decay_by_stack: self.residual_count_decay_by_stack.try_clone_device(ctx)?,
            residual_count_decay_enabled: self.residual_count_decay_enabled,
            residual_count_gates_by_stack: self.residual_count_gates_by_stack.try_clone_device(ctx)?,
            residual_count_gates_enabled: self.residual_count_gates_enabled,
            factorizer_axis_confidences: self.factorizer_axis_confidences.try_clone_device(ctx)?,
            factorizer_axis_confidences_enabled: self.factorizer_axis_confidences_enabled,
            weights: self.weights.try_clone_device(ctx)?,
            optimizer_states: self.optimizer_states.try_clone_device(ctx, self.shape)?,
            factorizer: self.factorizer,
            factorizer_alpha: self.factorizer_alpha,
        })
    }

    pub fn copy_state_from_device(&mut self, ctx: &Context, src: &SfnnTrainStepRunnerSnapshot) -> Result<()> {
        self.invalidate_ft_half_moments(ctx)?;
        self.ft_half_moments_defer_once = src.ft_half_moments_defer_once;
        self.layer_qat.invalidate();
        self.l1_revival_flags = src.l1_revival_flags;
        self.l1_last_reset_epoch = src.l1_last_reset_epoch;
        self.l1_suppress_until = src.l1_suppress_until;
        self.l2_revival_flags = src.l2_revival_flags;
        self.revival_rng = src.revival_rng;
        self.restore_batch_norm(ctx,&src.batch_norm)?;
        self.ft_saturation_guard = None;
        self.l1_center_batches = 0;
        self.output_center_batches = 0;
        self.pending_gradient_batches = 0;
        self.forward_workspace.invalidate_l1_qat();
        src.factorizer.validate_for_shape(self.shape)?;
        src.factorizer_alpha.validate()?;
        self.weights.copy_from_device(ctx, &src.weights)?;
        self.optimizer_states.copy_from_device(ctx, self.shape, &src.optimizer_states)?;
        self.residual_count_decay_by_stack.copy_from(ctx, &src.residual_count_decay_by_stack)?;
        self.residual_count_decay_enabled = src.residual_count_decay_enabled;
        self.residual_count_gates_by_stack.copy_from(ctx, &src.residual_count_gates_by_stack)?;
        self.residual_count_gates_enabled = src.residual_count_gates_enabled;
        self.factorizer_axis_confidences.copy_from(ctx, &src.factorizer_axis_confidences)?;
        self.factorizer_axis_confidences_enabled = src.factorizer_axis_confidences_enabled;
        self.backward_workspace.zero_parameter_gradients(ctx)?;
        self.factorizer = src.factorizer;
        self.factorizer_alpha = src.factorizer_alpha;
        Ok(())
    }

    pub fn upload_state_from_host(
        &mut self,
        ctx: &Context,
        weights: SfnnForwardHostWeights<'_>,
        optimizer_states: SfnnRangerOptimizerHostStates<'_>,
        factorizer: SfnnFactorizerActive,
        factorizer_alpha: SfnnFactorizerAlpha,
    ) -> Result<()> {
        self.invalidate_ft_half_moments(ctx)?;
        if self.batch_norm.is_some() {
            return Err(CudaCppError::message("host-only runner restore cannot restore BN state; use the complete device snapshot restore"));
        }
        self.ft_half_moments_defer_once = false;
        self.layer_qat.invalidate();
        self.ft_saturation_guard = None;
        self.l1_center_batches = 0;
        self.output_center_batches = 0;
        self.pending_gradient_batches = 0;
        self.forward_workspace.invalidate_l1_qat();
        weights.validate()?;
        if self.shape != weights.shape {
            return Err(CudaCppError::message(format!(
                "SFNN runner shape mismatch while restoring host state: runner {:?}, host {:?}",
                self.shape, weights.shape
            )));
        }
        factorizer.validate_for_shape(self.shape)?;
        factorizer_alpha.validate()?;
        self.weights.upload(ctx, weights)?;
        self.optimizer_states.upload(ctx, self.shape, optimizer_states)?;
        self.backward_workspace.zero_parameter_gradients(ctx)?;
        self.next_upload_slot = 0;
        self.factorizer = factorizer;
        self.factorizer_alpha = factorizer_alpha;
        Ok(())
    }

    pub fn step(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: SfnnTrainStepHostBatch<'_>,
    ) -> Result<ScalarLossReadback> {
        self.step_no_readback(ctx, params, loss_kind, output_inv_scale, batch)?;
        self.read_loss(ctx)
    }

    pub fn step_no_readback(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: SfnnTrainStepHostBatch<'_>,
    ) -> Result<()> {
        self.step_no_readback_with_loss_finalize(ctx, params, loss_kind, output_inv_scale, batch, true)
    }

    pub fn step_no_readback_with_loss_finalize(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: SfnnTrainStepHostBatch<'_>,
        finalize_loss: bool,
    ) -> Result<()> {
        self.step_no_readback_with_loss_finalize_and_update(
            ctx,
            params,
            loss_kind,
            output_inv_scale,
            batch,
            finalize_loss,
            true,
        )
    }

    pub fn step_no_readback_with_loss_finalize_and_update(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: SfnnTrainStepHostBatch<'_>,
        finalize_loss: bool,
        update_weights: bool,
    ) -> Result<()> {
        self.step_no_readback_with_loss_finalize_update_and_lr_multipliers(
            ctx,
            params,
            loss_kind,
            output_inv_scale,
            batch,
            finalize_loss,
            update_weights,
            SfnnLayerLrMultipliers::default(),
        )
    }

    pub fn step_no_readback_with_loss_finalize_update_and_lr_multipliers(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: SfnnTrainStepHostBatch<'_>,
        finalize_loss: bool,
        update_weights: bool,
        lr_multipliers: SfnnLayerLrMultipliers,
    ) -> Result<()> {
        self.step_no_readback_with_loss_finalize_update_lr_multipliers_and_dirty_buckets(
            ctx,
            params,
            loss_kind,
            output_inv_scale,
            batch,
            finalize_loss,
            update_weights,
            lr_multipliers,
            None,
        )
    }

    pub fn step_no_readback_with_loss_finalize_update_lr_multipliers_and_dirty_buckets(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: SfnnTrainStepHostBatch<'_>,
        finalize_loss: bool,
        update_weights: bool,
        lr_multipliers: SfnnLayerLrMultipliers,
        dirty_buckets: Option<&[i32]>,
    ) -> Result<()> {
        if layer_qat::enabled(lr_multipliers) {
            return layer_qat::step(self,ctx,params,lr_multipliers,update_weights,dirty_buckets,|r,lr|
                r.step_no_readback_with_loss_finalize_update_lr_multipliers_and_dirty_buckets(
                    ctx,params,loss_kind,output_inv_scale,batch,finalize_loss,false,lr,dirty_buckets));
        }
        if self.bn_qat.is_some() {
            return bn_qat::step(self,ctx,params,lr_multipliers,update_weights,dirty_buckets,|r|
                r.step_no_readback_with_loss_finalize_update_lr_multipliers_and_dirty_buckets(
                    ctx,params,loss_kind,output_inv_scale,batch,finalize_loss,false,lr_multipliers,dirty_buckets));
        }
        self.validate()?;
        lr_multipliers.validate()?;
        self.prepare_l1_qat(ctx, lr_multipliers.qat_l1)?;
        let _bn = self.bind_training_bn(ctx,lr_multipliers)?;
        batch.validate()?;
        if batch.batch_size != self.batch_size || batch.max_active != self.max_active {
            return Err(CudaCppError::message(format!(
                "SFNN train-step batch layout mismatch: got batch_size={} max_active={}, expected batch_size={} max_active={}",
                batch.batch_size, batch.max_active, self.batch_size, self.max_active
            )));
        }

        self.device_batch.stm_indices.upload(ctx, batch.stm_indices)?;
        self.device_batch.nstm_indices.upload(ctx, batch.nstm_indices)?;
        self.device_batch.buckets.upload(ctx, batch.buckets)?;
        self.targets.upload(ctx, batch.targets)?;
        self.entry_weights.upload(ctx, batch.entry_weights)?;

        let ft_guard = ft_saturation_guard::prepare(self, ctx, lr_multipliers, None)?;
        sfnn_forward_train_device_with_factorizer(
            ctx,
            &self.device_batch,
            &self.weights,
            &self.forward_workspace,
            self.factorizer,
            self.factorizer_alpha,
            (self.pending_gradient_batches == 0 && (update_weights || std::env::var_os("BULLETOU_FT_PREFOLD_REFERENCE").is_none())).then_some(&self.backward_workspace.l0w_gradients),
            self.residual_count_gates(),
            self.factorizer_axis_confidences(),
        )?;
        experimental_recycle::maybe_recycle(self, ctx, &self.device_batch, &self.entry_weights, params.radam.step, update_weights)?;
        scalar_loss_device_from_buffers_with_finalize(
            ctx,
            loss_kind,
            output_inv_scale,
            self.batch_size,
            &self.forward_workspace.output,
            &self.targets,
            &self.entry_weights,
            &self.loss_workspace,
            finalize_loss,
        )?;
        sfnn_backward_train_device_with_factorizer_alpha_and_axis_confidences(
            ctx,
            &self.device_batch,
            &self.weights,
            &self.forward_workspace,
            &self.loss_workspace,
            &self.backward_workspace,
            self.factorizer,
            self.factorizer_alpha,
            self.residual_count_gates(),
            self.factorizer_axis_confidences(),
            &self.entry_weights,
        )?;
        ft_guard.finish(self, lr_multipliers, None)?;
        experimental_output_center::accumulate(self, ctx, lr_multipliers.l2_l3_center)?;
        l1_center::accumulate(self, ctx, lr_multipliers.l1_center)?;
        self.pending_gradient_batches += 1;
        if update_weights {
            self.update_weights_with_lr_multipliers_and_dirty_buckets(ctx, params, lr_multipliers, dirty_buckets)?;
        }
        Ok(())
    }

    pub fn step_pipelined_no_readback(
        &mut self,
        ctx: &Context,
        upload_ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: SfnnTrainStepHostBatch<'_>,
    ) -> Result<()> {
        self.step_pipelined_no_readback_with_loss_finalize(
            ctx,
            upload_ctx,
            params,
            loss_kind,
            output_inv_scale,
            batch,
            true,
        )
    }

    pub fn step_pipelined_no_readback_with_loss_finalize(
        &mut self,
        ctx: &Context,
        upload_ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: SfnnTrainStepHostBatch<'_>,
        finalize_loss: bool,
    ) -> Result<()> {
        self.step_pipelined_no_readback_with_loss_finalize_and_update(
            ctx,
            upload_ctx,
            params,
            loss_kind,
            output_inv_scale,
            batch,
            finalize_loss,
            true,
        )
    }

    pub fn step_pipelined_no_readback_with_loss_finalize_and_update(
        &mut self,
        ctx: &Context,
        upload_ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: SfnnTrainStepHostBatch<'_>,
        finalize_loss: bool,
        update_weights: bool,
    ) -> Result<()> {
        self.step_pipelined_no_readback_with_loss_finalize_update_and_lr_multipliers(
            ctx,
            upload_ctx,
            params,
            loss_kind,
            output_inv_scale,
            batch,
            finalize_loss,
            update_weights,
            SfnnLayerLrMultipliers::default(),
        )
    }

    pub fn step_pipelined_no_readback_with_loss_finalize_update_and_lr_multipliers(
        &mut self,
        ctx: &Context,
        upload_ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: SfnnTrainStepHostBatch<'_>,
        finalize_loss: bool,
        update_weights: bool,
        lr_multipliers: SfnnLayerLrMultipliers,
    ) -> Result<()> {
        self.step_pipelined_no_readback_with_loss_finalize_update_lr_multipliers_and_dirty_buckets(
            ctx,
            upload_ctx,
            params,
            loss_kind,
            output_inv_scale,
            batch,
            finalize_loss,
            update_weights,
            lr_multipliers,
            None,
        )
    }

    pub fn step_pipelined_no_readback_with_loss_finalize_update_lr_multipliers_and_dirty_buckets(
        &mut self,
        ctx: &Context,
        upload_ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: SfnnTrainStepHostBatch<'_>,
        finalize_loss: bool,
        update_weights: bool,
        lr_multipliers: SfnnLayerLrMultipliers,
        dirty_buckets: Option<&[i32]>,
    ) -> Result<()> {
        if layer_qat::enabled(lr_multipliers) {
            return layer_qat::step(self,ctx,params,lr_multipliers,update_weights,dirty_buckets,|r,lr|
                r.step_pipelined_no_readback_with_loss_finalize_update_lr_multipliers_and_dirty_buckets(
                    ctx,upload_ctx,params,loss_kind,output_inv_scale,batch,finalize_loss,false,lr,dirty_buckets));
        }
        if self.bn_qat.is_some() {
            return bn_qat::step(self,ctx,params,lr_multipliers,update_weights,dirty_buckets,|r|
                r.step_pipelined_no_readback_with_loss_finalize_update_lr_multipliers_and_dirty_buckets(
                    ctx,upload_ctx,params,loss_kind,output_inv_scale,batch,finalize_loss,false,lr_multipliers,dirty_buckets));
        }
        self.validate()?;
        lr_multipliers.validate()?;
        self.prepare_l1_qat(ctx, lr_multipliers.qat_l1)?;
        let _bn = self.bind_training_bn(ctx,lr_multipliers)?;
        batch.validate()?;
        if batch.batch_size != self.batch_size || batch.max_active != self.max_active {
            return Err(CudaCppError::message(format!(
                "SFNN train-step batch layout mismatch: got batch_size={} max_active={}, expected batch_size={} max_active={}",
                batch.batch_size, batch.max_active, self.batch_size, self.max_active
            )));
        }
        if self.upload_slots.is_empty() {
            return Err(CudaCppError::message("SFNN train-step runner has no upload slots"));
        }

        let slot_idx = self.next_upload_slot;
        self.next_upload_slot = (self.next_upload_slot + 1) % self.upload_slots.len();
        let ft_guard = ft_saturation_guard::prepare(self, ctx, lr_multipliers, Some(slot_idx))?;
        {
            let slot = &mut self.upload_slots[slot_idx];
            slot.upload(upload_ctx, batch)?;
        }
        {
            let slot = &self.upload_slots[slot_idx];
            slot.wait_upload_on(ctx)?;
            sfnn_forward_train_device_with_factorizer(
                ctx,
                &slot.device_batch,
                &self.weights,
                &self.forward_workspace,
                self.factorizer,
                self.factorizer_alpha,
                (self.pending_gradient_batches == 0 && (update_weights || std::env::var_os("BULLETOU_FT_PREFOLD_REFERENCE").is_none())).then_some(&self.backward_workspace.l0w_gradients),
                self.residual_count_gates(),
                self.factorizer_axis_confidences(),
            )?;
            experimental_recycle::maybe_recycle(self, ctx, &slot.device_batch, &slot.entry_weights, params.radam.step, update_weights)?;
            scalar_loss_device_from_buffers_with_finalize(
                ctx,
                loss_kind,
                output_inv_scale,
                self.batch_size,
                &self.forward_workspace.output,
                &slot.targets,
                &slot.entry_weights,
                &self.loss_workspace,
                finalize_loss,
            )?;
            sfnn_backward_train_device_with_factorizer_alpha_and_axis_confidences(
                ctx,
                &slot.device_batch,
                &self.weights,
                &self.forward_workspace,
                &self.loss_workspace,
                &self.backward_workspace,
                self.factorizer,
                self.factorizer_alpha,
                self.residual_count_gates(),
                self.factorizer_axis_confidences(),
                &slot.entry_weights,
            )?;
        }
        ft_guard.finish(self, lr_multipliers, Some(slot_idx))?;
        experimental_output_center::accumulate_from_slot(self, ctx, lr_multipliers.l2_l3_center, Some(slot_idx))?;
        l1_center::accumulate(self, ctx, lr_multipliers.l1_center)?;
        self.pending_gradient_batches += 1;
        if update_weights {
            self.update_weights_with_lr_multipliers_and_dirty_buckets(ctx, params, lr_multipliers, dirty_buckets)?;
        }
        self.upload_slots[slot_idx].record_compute_done(ctx)
    }

    pub fn step_profiled_no_readback(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: SfnnTrainStepHostBatch<'_>,
    ) -> Result<SfnnTrainStepProfile> {
        self.step_profiled_no_readback_with_update(ctx, params, loss_kind, output_inv_scale, batch, true)
    }

    pub fn step_profiled_no_readback_with_update(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: SfnnTrainStepHostBatch<'_>,
        update_weights: bool,
    ) -> Result<SfnnTrainStepProfile> {
        self.step_profiled_no_readback_with_update_and_lr_multipliers(
            ctx,
            params,
            loss_kind,
            output_inv_scale,
            batch,
            update_weights,
            SfnnLayerLrMultipliers::default(),
        )
    }

    pub fn step_profiled_no_readback_with_update_and_lr_multipliers(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: SfnnTrainStepHostBatch<'_>,
        update_weights: bool,
        lr_multipliers: SfnnLayerLrMultipliers,
    ) -> Result<SfnnTrainStepProfile> {
        self.step_profiled_no_readback_with_update_lr_multipliers_and_dirty_buckets(
            ctx,
            params,
            loss_kind,
            output_inv_scale,
            batch,
            update_weights,
            lr_multipliers,
            None,
        )
    }

    pub fn step_profiled_no_readback_with_update_lr_multipliers_and_dirty_buckets(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        loss_kind: ScalarLossKind,
        output_inv_scale: f32,
        batch: SfnnTrainStepHostBatch<'_>,
        update_weights: bool,
        lr_multipliers: SfnnLayerLrMultipliers,
        dirty_buckets: Option<&[i32]>,
    ) -> Result<SfnnTrainStepProfile> {
        if layer_qat::enabled(lr_multipliers) {
            let start=Event::new(ctx)?; let stop=Event::new(ctx)?; start.record(ctx)?;
            let mut p=layer_qat::step(self,ctx,params,lr_multipliers,update_weights,dirty_buckets,|r,lr|
                r.step_profiled_no_readback_with_update_lr_multipliers_and_dirty_buckets(
                    ctx,params,loss_kind,output_inv_scale,batch,false,lr,dirty_buckets))?;
            stop.record(ctx)?; stop.synchronize()?;
            let elapsed=stop.elapsed_ms_since(&start)?;
            p.update_ms+=(elapsed-p.total_ms).max(0.0); p.total_ms=elapsed;
            return Ok(p);
        }
        if self.bn_qat.is_some() {
            // Outer timing includes proxy refresh, STE pullback and optimizer.
            let start=Event::new(ctx)?; let stop=Event::new(ctx)?; start.record(ctx)?;
            let mut p=bn_qat::step(self,ctx,params,lr_multipliers,update_weights,dirty_buckets,|r|
                r.step_profiled_no_readback_with_update_lr_multipliers_and_dirty_buckets(
                    ctx,params,loss_kind,output_inv_scale,batch,false,lr_multipliers,dirty_buckets))?;
            stop.record(ctx)?; stop.synchronize()?;
            let elapsed=stop.elapsed_ms_since(&start)?;
            p.update_ms += (elapsed-p.total_ms).max(0.0); p.total_ms=elapsed;
            return Ok(p);
        }
        self.validate()?;
        lr_multipliers.validate()?;
        self.prepare_l1_qat(ctx, lr_multipliers.qat_l1)?;
        let _bn = self.bind_training_bn(ctx,lr_multipliers)?;
        batch.validate()?;
        if batch.batch_size != self.batch_size || batch.max_active != self.max_active {
            return Err(CudaCppError::message(format!(
                "SFNN train-step batch layout mismatch: got batch_size={} max_active={}, expected batch_size={} max_active={}",
                batch.batch_size, batch.max_active, self.batch_size, self.max_active
            )));
        }

        let start = Event::new(ctx)?;
        let after_upload = Event::new(ctx)?;
        let after_forward = Event::new(ctx)?;
        let after_loss = Event::new(ctx)?;
        let after_backward = Event::new(ctx)?;
        let stop = Event::new(ctx)?;

        start.record(ctx)?;
        self.device_batch.stm_indices.upload(ctx, batch.stm_indices)?;
        self.device_batch.nstm_indices.upload(ctx, batch.nstm_indices)?;
        self.device_batch.buckets.upload(ctx, batch.buckets)?;
        self.targets.upload(ctx, batch.targets)?;
        self.entry_weights.upload(ctx, batch.entry_weights)?;
        after_upload.record(ctx)?;

        sfnn_forward_train_device_with_factorizer(
            ctx,
            &self.device_batch,
            &self.weights,
            &self.forward_workspace,
            self.factorizer,
            self.factorizer_alpha,
            (self.pending_gradient_batches == 0 && (update_weights || std::env::var_os("BULLETOU_FT_PREFOLD_REFERENCE").is_none())).then_some(&self.backward_workspace.l0w_gradients),
            self.residual_count_gates(),
            self.factorizer_axis_confidences(),
        )?;
        after_forward.record(ctx)?;
        scalar_loss_device_from_buffers(
            ctx,
            loss_kind,
            output_inv_scale,
            self.batch_size,
            &self.forward_workspace.output,
            &self.targets,
            &self.entry_weights,
            &self.loss_workspace,
        )?;
        after_loss.record(ctx)?;
        let ft_guard = ft_saturation_guard::prepare(self, ctx, lr_multipliers, None)?;
        let backward_stages = sfnn_backward_train_profile_device_with_factorizer_alpha_impl(
            ctx,
            &self.device_batch,
            &self.weights,
            &self.forward_workspace,
            &self.loss_workspace,
            &self.backward_workspace,
            self.factorizer,
            self.factorizer_alpha,
            self.residual_count_gates(),
            self.factorizer_axis_confidences(),
            false,
        )?;
        ft_guard.finish(self, lr_multipliers, None)?;
        after_backward.record(ctx)?;
        experimental_output_center::accumulate(self, ctx, lr_multipliers.l2_l3_center)?;
        l1_center::accumulate(self, ctx, lr_multipliers.l1_center)?;
        self.pending_gradient_batches += 1;
        if update_weights {
            self.update_weights_with_lr_multipliers_and_dirty_buckets(ctx, params, lr_multipliers, dirty_buckets)?;
        }
        stop.record(ctx)?;
        stop.synchronize()?;

        Ok(SfnnTrainStepProfile {
            upload_ms: after_upload.elapsed_ms_since(&start)?,
            forward_ms: after_forward.elapsed_ms_since(&after_upload)?,
            loss_ms: after_loss.elapsed_ms_since(&after_forward)?,
            backward_ms: after_backward.elapsed_ms_since(&after_loss)?,
            update_ms: stop.elapsed_ms_since(&after_backward)?,
            total_ms: stop.elapsed_ms_since(&start)?,
            backward_stages,
        })
    }

    pub fn read_loss(&self, ctx: &Context) -> Result<ScalarLossReadback> {
        self.loss_workspace.download(ctx)
    }

    pub fn forward_current_weights(
        &self,
        ctx: &Context,
        batch: &SfnnForwardDeviceBatch,
        workspace: &SfnnForwardWorkspace,
    ) -> Result<()> {
        let _bn = self.batch_norm.as_ref().map(|b|b.bind(ctx,batch.batch_size,false)).transpose()?;
        self.weights.validate()?;
        self.factorizer.validate_for_shape(self.shape)?;
        self.factorizer_alpha.validate()?;
        sfnn_forward_device_with_factorizer_impl(
            ctx,
            batch,
            &self.weights,
            workspace,
            self.factorizer,
            self.factorizer_alpha,
            None,
            self.residual_count_gates(),
            self.factorizer_axis_confidences(),
            false,
        )
    }

    pub fn read_weights(&self, ctx: &Context) -> Result<SfnnTrainWeightsReadback> {
        Ok(SfnnTrainWeightsReadback {
            l1_revival_flags: self.l1_revival_flags,
            l1_last_reset_epoch: self.l1_last_reset_epoch,
            l1_suppress_until: self.l1_suppress_until,
            l2_revival_flags: self.l2_revival_flags,
            revival_rng: self.revival_rng,
            batch_norm: self.read_batch_norm_state(ctx)?,
            l0w: self.weights.l0w.download(ctx)?,
            l0b: self.weights.l0b.download(ctx)?,
            l1w: self.weights.l1w.download(ctx)?,
            l1b: self.weights.l1b.download(ctx)?,
            l1fw: self.weights.l1fw.as_ref().map(|weights| weights.download(ctx)).transpose()?,
            l1fb: self.weights.l1fb.as_ref().map(|weights| weights.download(ctx)).transpose()?,
            l1axw: self.weights.l1axw.as_ref().map(|weights| weights.download(ctx)).transpose()?,
            l1axb: self.weights.l1axb.as_ref().map(|weights| weights.download(ctx)).transpose()?,
            l2w: self.weights.l2w.download(ctx)?,
            l2b: self.weights.l2b.download(ctx)?,
            l2fw: self.weights.l2fw.as_ref().map(|weights| weights.download(ctx)).transpose()?,
            l2fb: self.weights.l2fb.as_ref().map(|weights| weights.download(ctx)).transpose()?,
            l2axw: self.weights.l2axw.as_ref().map(|weights| weights.download(ctx)).transpose()?,
            l2axb: self.weights.l2axb.as_ref().map(|weights| weights.download(ctx)).transpose()?,
            l3w: self.weights.l3w.download(ctx)?,
            l3b: self.weights.l3b.download(ctx)?,
            l3fw: self.weights.l3fw.as_ref().map(|weights| weights.download(ctx)).transpose()?,
            l3fb: self.weights.l3fb.as_ref().map(|weights| weights.download(ctx)).transpose()?,
            l3axw: self.weights.l3axw.as_ref().map(|weights| weights.download(ctx)).transpose()?,
            l3axb: self.weights.l3axb.as_ref().map(|weights| weights.download(ctx)).transpose()?,
        })
    }

    pub fn read_optimizer_states(&self, ctx: &Context) -> Result<SfnnRangerOptimizerStatesReadback> {
        self.sync_ft_half_moments(ctx)?;
        self.optimizer_states.download(ctx)
    }

    fn validate(&self) -> Result<()> {
        validate_sfnn_shape(self.shape)?;
        self.device_batch.validate()?;
        self.weights.validate()?;
        self.factorizer.validate_for_shape(self.shape)?;
        self.factorizer_alpha.validate()?;
        self.optimizer_states.validate(self.shape)?;
        self.validate_optional_factorized_state_matches_weights()?;
        self.forward_workspace.validate()?;
        self.loss_workspace.validate()?;
        self.backward_workspace.validate()?;
        expect_len("sfnn train targets", self.batch_size, self.targets.len())?;
        expect_len("sfnn train entry_weights", self.batch_size, self.entry_weights.len())?;
        expect_len("sfnn train dirty_buckets", self.shape.num_stacks, self.dirty_buckets.len())?;
        expect_len("sfnn residual count gates", self.shape.num_stacks, self.residual_count_gates_by_stack.len())?;
        expect_len(
            "sfnn factorizer axis confidences",
            self.shape.factorizer_axis_count(),
            self.factorizer_axis_confidences.len(),
        )?;
        if self.next_upload_slot >= self.upload_slots.len() {
            return Err(CudaCppError::message(format!(
                "SFNN next upload slot {} is out of range for {} slots",
                self.next_upload_slot,
                self.upload_slots.len()
            )));
        }
        for slot in &self.upload_slots {
            slot.validate(self.batch_size, self.max_active)?;
        }
        Ok(())
    }

    fn validate_optional_factorized_state_matches_weights(&self) -> Result<()> {
        for (name, weight_w, weight_b, state_w, state_b) in [
            (
                "l1fw/l1fb",
                self.weights.l1fw.is_some(),
                self.weights.l1fb.is_some(),
                self.optimizer_states.l1fw.is_some(),
                self.optimizer_states.l1fb.is_some(),
            ),
            (
                "l1axw/l1axb",
                self.weights.l1axw.is_some(),
                self.weights.l1axb.is_some(),
                self.optimizer_states.l1axw.is_some(),
                self.optimizer_states.l1axb.is_some(),
            ),
            (
                "l2fw/l2fb",
                self.weights.l2fw.is_some(),
                self.weights.l2fb.is_some(),
                self.optimizer_states.l2fw.is_some(),
                self.optimizer_states.l2fb.is_some(),
            ),
            (
                "l2axw/l2axb",
                self.weights.l2axw.is_some(),
                self.weights.l2axb.is_some(),
                self.optimizer_states.l2axw.is_some(),
                self.optimizer_states.l2axb.is_some(),
            ),
            (
                "l3fw/l3fb",
                self.weights.l3fw.is_some(),
                self.weights.l3fb.is_some(),
                self.optimizer_states.l3fw.is_some(),
                self.optimizer_states.l3fb.is_some(),
            ),
            (
                "l3axw/l3axb",
                self.weights.l3axw.is_some(),
                self.weights.l3axb.is_some(),
                self.optimizer_states.l3axw.is_some(),
                self.optimizer_states.l3axb.is_some(),
            ),
        ] {
            match (weight_w, weight_b, state_w, state_b) {
                (true, true, true, true) | (false, false, false, false) => {}
                _ => {
                    return Err(CudaCppError::message(format!("SFNN weight/state {name} optional groups mismatch")));
                }
            }
        }
        Ok(())
    }

    fn layer_has_active_factorizer_for(&self, layer: SfnnUpdateLayer, factorizer: SfnnFactorizerActive) -> bool {
        match layer {
            SfnnUpdateLayer::L0 => false,
            SfnnUpdateLayer::L1 => {
                (factorizer.shared && self.weights.l1fw.is_some())
                    || (factorizer.any_axis() && self.weights.l1axw.is_some())
            }
            SfnnUpdateLayer::L2 => {
                (factorizer.shared && self.weights.l2fw.is_some())
                    || (factorizer.any_axis() && self.weights.l2axw.is_some())
            }
            SfnnUpdateLayer::L3 => {
                (factorizer.shared && self.weights.l3fw.is_some())
                    || (factorizer.any_axis() && self.weights.l3axw.is_some())
            }
        }
    }

    fn layer_has_active_factorizer(&self, layer: SfnnUpdateLayer) -> bool {
        self.layer_has_active_factorizer_for(layer, self.factorizer)
    }

    fn params_with_residual_decay(
        &self,
        params: RangerUpdateParams,
        lr_multipliers: SfnnLayerLrMultipliers,
        layer: SfnnUpdateLayer,
    ) -> Result<RangerUpdateParams> {
        if lr_multipliers.factorizer_residual_decay == 0.0 || !self.layer_has_active_factorizer(layer) {
            return Ok(params);
        }
        let mut params = params;
        params.radam.decay += lr_multipliers.factorizer_residual_decay;
        if !params.radam.decay.is_finite() {
            return Err(CudaCppError::message("SFNN factorizer residual decay overflowed Ranger decay"));
        }
        Ok(params)
    }

    fn add_saturation_penalty_gradients(
        &self,
        ctx: &Context,
        lr_multipliers: SfnnLayerLrMultipliers,
        dirty_update: Option<(&I32Buffer, usize)>,
    ) -> Result<()> {
        if lr_multipliers.saturation_penalty == 0.0 {
            return Ok(());
        }
        if self.shape.has_compact_l1()
            && lr_multipliers.param_multiplier(SfnnUpdateLayer::L1, SfnnUpdateParamKind::Weight) != 0.0
        {
            return Err(CudaCppError::message(
                "SFNN saturation penalty does not support compact/grouped L1; refusing to silently skip L1",
            ));
        }

        let dirty_buckets = dirty_update.map(|(buckets, _)| buckets);
        let dirty_count = dirty_update.map(|(_, count)| count).unwrap_or(0);
        let weight_scale = 64.0f32;
        let penalty = lr_multipliers.saturation_penalty;
        let threshold = lr_multipliers.saturation_threshold;

        if !self.shape.has_compact_l1()
            && lr_multipliers.param_multiplier(SfnnUpdateLayer::L1, SfnnUpdateParamKind::Weight) != 0.0
        {
            sfnn_add_saturation_penalty_gradients_device(
                ctx,
                &self.weights.l1w,
                self.weights.l1fw.as_ref().filter(|_| self.factorizer.shared),
                self.weights.l1axw.as_ref().filter(|_| self.factorizer.any_axis()),
                &self.backward_workspace.l1w_gradients,
                if self.factorizer.shared { Some(&self.backward_workspace.l1fw_gradients) } else { None },
                if self.factorizer.any_axis() { Some(&self.backward_workspace.l1axw_gradients) } else { None },
                self.shape.ft_size,
                self.shape.l1_out(),
                self.shape.num_stacks,
                self.shape.factorizer_king_axis_dim,
                self.shape.factorizer_hand_axis_dim,
                self.factorizer,
                self.factorizer_alpha,
                self.residual_count_gates(),
                self.factorizer_axis_confidences(),
                true,
                weight_scale,
                threshold,
                penalty,
                dirty_buckets,
                dirty_count,
            )?;
        }

        if lr_multipliers.param_multiplier(SfnnUpdateLayer::L2, SfnnUpdateParamKind::Weight) != 0.0 {
            sfnn_add_saturation_penalty_gradients_device(
                ctx,
                &self.weights.l2w,
                self.weights.l2fw.as_ref().filter(|_| self.factorizer.shared),
                self.weights.l2axw.as_ref().filter(|_| self.factorizer.any_axis()),
                &self.backward_workspace.l2w_gradients,
                self.weights
                    .l2fw
                    .as_ref()
                    .filter(|_| self.factorizer.shared)
                    .map(|_| &self.backward_workspace.l2fw_gradients),
                self.weights
                    .l2axw
                    .as_ref()
                    .filter(|_| self.factorizer.any_axis())
                    .map(|_| &self.backward_workspace.l2axw_gradients),
                self.shape.l2_in(),
                self.shape.l2_size,
                self.shape.num_stacks,
                self.shape.factorizer_king_axis_dim,
                self.shape.factorizer_hand_axis_dim,
                self.factorizer,
                self.factorizer_alpha,
                self.residual_count_gates(),
                self.factorizer_axis_confidences(),
                false,
                weight_scale,
                threshold,
                penalty,
                dirty_buckets,
                dirty_count,
            )?;
        }

        if lr_multipliers.param_multiplier(SfnnUpdateLayer::L3, SfnnUpdateParamKind::Weight) != 0.0 {
            sfnn_add_saturation_penalty_gradients_device(
                ctx,
                &self.weights.l3w,
                self.weights.l3fw.as_ref().filter(|_| self.factorizer.shared),
                self.weights.l3axw.as_ref().filter(|_| self.factorizer.any_axis()),
                &self.backward_workspace.l3w_gradients,
                self.weights
                    .l3fw
                    .as_ref()
                    .filter(|_| self.factorizer.shared)
                    .map(|_| &self.backward_workspace.l3fw_gradients),
                self.weights
                    .l3axw
                    .as_ref()
                    .filter(|_| self.factorizer.any_axis())
                    .map(|_| &self.backward_workspace.l3axw_gradients),
                self.shape.l2_size,
                1,
                self.shape.num_stacks,
                self.shape.factorizer_king_axis_dim,
                self.shape.factorizer_hand_axis_dim,
                self.factorizer,
                self.factorizer_alpha,
                self.residual_count_gates(),
                self.factorizer_axis_confidences(),
                false,
                weight_scale,
                threshold,
                penalty,
                dirty_buckets,
                dirty_count,
            )?;
        }

        Ok(())
    }

    fn add_residual_count_decay_gradients(
        &self,
        ctx: &Context,
        lr_multipliers: SfnnLayerLrMultipliers,
        dirty_update: Option<(&I32Buffer, usize)>,
    ) -> Result<()> {
        if !self.residual_count_decay_enabled {
            return Ok(());
        }
        let dirty_buckets = dirty_update.map(|(buckets, _)| buckets);
        let dirty_count = dirty_update.map(|(_, count)| count).unwrap_or(0);

        if self.layer_has_active_factorizer(SfnnUpdateLayer::L1)
            && lr_multipliers.param_multiplier(SfnnUpdateLayer::L1, SfnnUpdateParamKind::Weight) != 0.0
        {
            sfnn_add_residual_count_decay_gradients_device(
                ctx,
                &self.weights.l1w,
                &self.backward_workspace.l1w_gradients,
                &self.residual_count_decay_by_stack,
                self.shape.l1w_len()? / self.shape.num_stacks,
                self.shape.num_stacks,
                dirty_buckets,
                dirty_count,
            )?;
        }
        if self.layer_has_active_factorizer(SfnnUpdateLayer::L1)
            && lr_multipliers.param_multiplier(SfnnUpdateLayer::L1, SfnnUpdateParamKind::Bias) != 0.0
        {
            sfnn_add_residual_count_decay_gradients_device(
                ctx,
                &self.weights.l1b,
                &self.backward_workspace.l1b_gradients,
                &self.residual_count_decay_by_stack,
                self.shape.l1_out(),
                self.shape.num_stacks,
                dirty_buckets,
                dirty_count,
            )?;
        }
        if self.layer_has_active_factorizer(SfnnUpdateLayer::L2)
            && lr_multipliers.param_multiplier(SfnnUpdateLayer::L2, SfnnUpdateParamKind::Weight) != 0.0
        {
            sfnn_add_residual_count_decay_gradients_device(
                ctx,
                &self.weights.l2w,
                &self.backward_workspace.l2w_gradients,
                &self.residual_count_decay_by_stack,
                self.shape.l2_in() * self.shape.l2_size,
                self.shape.num_stacks,
                dirty_buckets,
                dirty_count,
            )?;
        }
        if self.layer_has_active_factorizer(SfnnUpdateLayer::L2)
            && lr_multipliers.param_multiplier(SfnnUpdateLayer::L2, SfnnUpdateParamKind::Bias) != 0.0
        {
            sfnn_add_residual_count_decay_gradients_device(
                ctx,
                &self.weights.l2b,
                &self.backward_workspace.l2b_gradients,
                &self.residual_count_decay_by_stack,
                self.shape.l2_size,
                self.shape.num_stacks,
                dirty_buckets,
                dirty_count,
            )?;
        }
        if self.layer_has_active_factorizer(SfnnUpdateLayer::L3)
            && lr_multipliers.param_multiplier(SfnnUpdateLayer::L3, SfnnUpdateParamKind::Weight) != 0.0
        {
            sfnn_add_residual_count_decay_gradients_device(
                ctx,
                &self.weights.l3w,
                &self.backward_workspace.l3w_gradients,
                &self.residual_count_decay_by_stack,
                self.shape.l2_size,
                self.shape.num_stacks,
                dirty_buckets,
                dirty_count,
            )?;
        }
        if self.layer_has_active_factorizer(SfnnUpdateLayer::L3)
            && lr_multipliers.param_multiplier(SfnnUpdateLayer::L3, SfnnUpdateParamKind::Bias) != 0.0
        {
            sfnn_add_residual_count_decay_gradients_device(
                ctx,
                &self.weights.l3b,
                &self.backward_workspace.l3b_gradients,
                &self.residual_count_decay_by_stack,
                1,
                self.shape.num_stacks,
                dirty_buckets,
                dirty_count,
            )?;
        }

        Ok(())
    }

    fn apply_residual_count_gates_to_gradients(
        &self,
        ctx: &Context,
        lr_multipliers: SfnnLayerLrMultipliers,
        dirty_update: Option<(&I32Buffer, usize)>,
    ) -> Result<()> {
        let Some(gates) = self.residual_count_gates() else {
            return Ok(());
        };
        let dirty_buckets = dirty_update.map(|(buckets, _)| buckets);
        let dirty_count = dirty_update.map(|(_, count)| count).unwrap_or(0);

        if self.layer_has_active_factorizer(SfnnUpdateLayer::L1)
            && lr_multipliers.param_multiplier(SfnnUpdateLayer::L1, SfnnUpdateParamKind::Weight) != 0.0
        {
            sfnn_apply_residual_count_gates_to_gradients_device(
                ctx,
                &self.backward_workspace.l1w_gradients,
                gates,
                self.shape.l1w_len()? / self.shape.num_stacks,
                self.shape.num_stacks,
                dirty_buckets,
                dirty_count,
            )?;
        }
        if self.layer_has_active_factorizer(SfnnUpdateLayer::L1)
            && lr_multipliers.param_multiplier(SfnnUpdateLayer::L1, SfnnUpdateParamKind::Bias) != 0.0
        {
            sfnn_apply_residual_count_gates_to_gradients_device(
                ctx,
                &self.backward_workspace.l1b_gradients,
                gates,
                self.shape.l1_out(),
                self.shape.num_stacks,
                dirty_buckets,
                dirty_count,
            )?;
        }
        if self.layer_has_active_factorizer(SfnnUpdateLayer::L2)
            && lr_multipliers.param_multiplier(SfnnUpdateLayer::L2, SfnnUpdateParamKind::Weight) != 0.0
        {
            sfnn_apply_residual_count_gates_to_gradients_device(
                ctx,
                &self.backward_workspace.l2w_gradients,
                gates,
                self.shape.l2_in() * self.shape.l2_size,
                self.shape.num_stacks,
                dirty_buckets,
                dirty_count,
            )?;
        }
        if self.layer_has_active_factorizer(SfnnUpdateLayer::L2)
            && lr_multipliers.param_multiplier(SfnnUpdateLayer::L2, SfnnUpdateParamKind::Bias) != 0.0
        {
            sfnn_apply_residual_count_gates_to_gradients_device(
                ctx,
                &self.backward_workspace.l2b_gradients,
                gates,
                self.shape.l2_size,
                self.shape.num_stacks,
                dirty_buckets,
                dirty_count,
            )?;
        }
        if self.layer_has_active_factorizer(SfnnUpdateLayer::L3)
            && lr_multipliers.param_multiplier(SfnnUpdateLayer::L3, SfnnUpdateParamKind::Weight) != 0.0
        {
            sfnn_apply_residual_count_gates_to_gradients_device(
                ctx,
                &self.backward_workspace.l3w_gradients,
                gates,
                self.shape.l2_size,
                self.shape.num_stacks,
                dirty_buckets,
                dirty_count,
            )?;
        }
        if self.layer_has_active_factorizer(SfnnUpdateLayer::L3)
            && lr_multipliers.param_multiplier(SfnnUpdateLayer::L3, SfnnUpdateParamKind::Bias) != 0.0
        {
            sfnn_apply_residual_count_gates_to_gradients_device(
                ctx,
                &self.backward_workspace.l3b_gradients,
                gates,
                1,
                self.shape.num_stacks,
                dirty_buckets,
                dirty_count,
            )?;
        }
        Ok(())
    }

    fn prepare_dirty_buckets<'a>(
        &'a self,
        ctx: &Context,
        dirty_buckets: Option<&[i32]>,
    ) -> Result<Option<(&'a I32Buffer, usize)>> {
        let Some(dirty_buckets) = dirty_buckets else {
            return Ok(None);
        };
        if self.shape.num_stacks <= 1 {
            return Ok(None);
        }
        if dirty_buckets.len() > self.shape.num_stacks {
            return Err(CudaCppError::message(format!(
                "SFNN dirty bucket count {} exceeds stack count {}",
                dirty_buckets.len(),
                self.shape.num_stacks
            )));
        }
        for &bucket in dirty_buckets {
            if bucket < 0 || bucket as usize >= self.shape.num_stacks {
                return Err(CudaCppError::message(format!(
                    "SFNN dirty bucket index {bucket} is out of range for {} stacks",
                    self.shape.num_stacks
                )));
            }
        }
        self.dirty_buckets.upload(ctx, dirty_buckets)?;
        Ok(Some((&self.dirty_buckets, dirty_buckets.len())))
    }

    fn update_weights_with_lr_multipliers_and_dirty_buckets(
        &mut self,
        ctx: &Context,
        params: RangerUpdateParams,
        lr_multipliers: SfnnLayerLrMultipliers,
        dirty_buckets: Option<&[i32]>,
    ) -> Result<()> {
        if lr_multipliers.l2_l3_center && self.experimental_output_centers.is_none() {
            self.experimental_output_centers = Some((
                F32Buffer::new(ctx, 32 * self.shape.l2_in())?,
                F32Buffer::new(ctx, 32 * self.shape.l2_size)?,
            ));
        }
        self.forward_workspace.invalidate_l1_qat();
        lr_multipliers.validate()?;
        if lr_multipliers.l1_effective_weight_clip {
            l1_center::validate_effective_clip(self, lr_multipliers)?;
        }
        if self.ft_half_moments_enabled && !self.ft_half_moments_defer_once && self.ft_half_moments.is_none() &&
            lr_multipliers.param_multiplier(SfnnUpdateLayer::L0, SfnnUpdateParamKind::Weight) > 0.0 {
            self.ft_half_moments = Some(FtHalfMoments::new(ctx, &self.optimizer_states.l0w, params.sgd_momentum.is_some() && !params.tatara_sgd)?);
        }
        let dirty_update = self.prepare_dirty_buckets(ctx, dirty_buckets)?;
        self.add_saturation_penalty_gradients(ctx, lr_multipliers, dirty_update)?;
        self.apply_residual_count_gates_to_gradients(ctx, lr_multipliers, dirty_update)?;
        self.add_residual_count_decay_gradients(ctx, lr_multipliers, dirty_update)?;
        let l0w_lr = lr_multipliers.param_multiplier(SfnnUpdateLayer::L0, SfnnUpdateParamKind::Weight);
        let l0b_lr = lr_multipliers.param_multiplier(SfnnUpdateLayer::L0, SfnnUpdateParamKind::Bias);
        let l1w_lr = lr_multipliers.param_multiplier(SfnnUpdateLayer::L1, SfnnUpdateParamKind::Weight);
        let l1b_lr = lr_multipliers.param_multiplier(SfnnUpdateLayer::L1, SfnnUpdateParamKind::Bias);
        let l2w_lr = lr_multipliers.param_multiplier(SfnnUpdateLayer::L2, SfnnUpdateParamKind::Weight);
        let l2b_lr = lr_multipliers.param_multiplier(SfnnUpdateLayer::L2, SfnnUpdateParamKind::Bias);
        let l3w_lr = lr_multipliers.param_multiplier(SfnnUpdateLayer::L3, SfnnUpdateParamKind::Weight);
        let l3b_lr = lr_multipliers.param_multiplier(SfnnUpdateLayer::L3, SfnnUpdateParamKind::Bias);
        let l1_residual_params = self.params_with_residual_decay(params, lr_multipliers, SfnnUpdateLayer::L1)?;
        let l2_residual_params = self.params_with_residual_decay(params, lr_multipliers, SfnnUpdateLayer::L2)?;
        let l3_residual_params = self.params_with_residual_decay(params, lr_multipliers, SfnnUpdateLayer::L3)?;
        let experiment_projection = experimental_l1_project::capture(self, ctx)?;
        l1_center::prepare(self, ctx, params, lr_multipliers)?;
        let experiment_output_center = experimental_output_center::capture(self, ctx, params, lr_multipliers)?;
        if let Some(c) = &experiment_output_center {
            experimental_output_center::transform(self, ctx, c, true)?;
        }
        let experiment_center = experimental_l1_center::center(self, ctx)?;
        if lr_multipliers.l1_center { l1_center::transform(self, ctx, true)?; }
        if let Some(c) = &experiment_center {
            if lr_multipliers.tatara_weight_clip || params.radam.decay != 0.0 || lr_multipliers.norm_loss_strength != 0.0
                || lr_multipliers.factorizer_residual_decay != 0.0 || lr_multipliers.saturation_penalty != 0.0
                || params.radam.min_weight > -1e20 || params.radam.max_weight < 1e20 {
                return Err(CudaCppError::message("centering experiment requires optimizer clipping/decay/norm loss disabled"));
            }
            experimental_l1_center::transform(self, ctx, c, true)?;
        }
        let l0w_params = lr_multipliers.clip_params(params, SfnnUpdateLayer::L0, SfnnUpdateParamKind::Weight);
        let split_ft = l0w_lr > 0.0 && ((lr_multipliers.ft_bucket_rows > 0 && lr_multipliers.ft_bucket_lr_mult != 1.0)
            || (lr_multipliers.threat_rows > 0 && lr_multipliers.threat_lr_mult != 1.0)
            || lr_multipliers.weight_decays.is_some());
        if split_ft {
            let bucket_end = lr_multipliers.ft_bucket_rows;
            let threat_end = bucket_end.checked_add(lr_multipliers.threat_rows)
                .ok_or_else(|| CudaCppError::message("FT learning-rate row boundary overflow"))?;
            if threat_end > self.shape.input_size { return Err(CudaCppError::message("FT learning-rate rows exceed input shape")); }
            let physical_end = if lr_multipliers.weight_decays.is_some() { lr_multipliers.ft_physical_rows.min(self.shape.input_size) } else { self.shape.input_size };
            if physical_end < threat_end { return Err(CudaCppError::message("FT physical boundary precedes feature ranges")); }
            let decays = lr_multipliers.weight_decays;
            let ranges = [(0, bucket_end, lr_multipliers.ft_bucket_lr_mult, decays.map(|d| d.ft)),
                (bucket_end, threat_end, lr_multipliers.threat_lr_mult, decays.map(|d| d.ft)),
                (threat_end, physical_end, 1.0, decays.map(|d| d.ft)),
                (physical_end, self.shape.input_size, 1.0, decays.map(|d| d.virtual_ft))];
            let half = self.ft_half_moments.as_ref();
            for (start, end, multiplier, decay) in ranges {
                if start == end { continue; }
                let offset = start*self.shape.ft_size; let count = (end-start)*self.shape.ft_size;
                if (count % 4 == 0 && offset % 4 != 0) ||
                    (half.is_some() && (params.sgd_momentum.is_none() || params.tatara_sgd) && (offset % 4 != 0 || count % 4 != 0)) {
                    return Err(CudaCppError::message("unaligned SFNN FT optimizer ranges"));
                }
                let mut p = l0w_params; p.radam.learning_rate *= l0w_lr * multiplier; if let Some(d) = decay { p.radam.decay = grouped_decay_for_kernel(p, d, false); } p.validate()?;
            }
            for (start, end, multiplier, decay) in ranges {
                if start == end { continue; }
                let mut p = l0w_params; p.radam.learning_rate *= l0w_lr * multiplier; if let Some(d) = decay { p.radam.decay = grouped_decay_for_kernel(p, d, false); }
                ranger_update_device_range(ctx, p, RangerDeviceStateMut {
                    gradients: &self.backward_workspace.l0w_gradients, weights: &self.weights.l0w,
                    momentum: &self.optimizer_states.l0w.momentum, velocity: &self.optimizer_states.l0w.velocity,
                    slow_params: &self.optimizer_states.l0w.slow_params,
                }, half, false, start*self.shape.ft_size, (end-start)*self.shape.ft_size)?;
            }
        } else if self.ft_half_moments_enabled && l0w_lr > 0.0 {
            if !l0w_lr.is_finite() { return Err(CudaCppError::message("invalid FT learning-rate multiplier")); }
            let mut adjusted = l0w_params;
            adjusted.radam.learning_rate *= l0w_lr;
            ranger_update_device_with_half_moments(ctx, adjusted, RangerDeviceStateMut {
                gradients: &self.backward_workspace.l0w_gradients,
                weights: &self.weights.l0w,
                momentum: &self.optimizer_states.l0w.momentum,
                velocity: &self.optimizer_states.l0w.velocity,
                slow_params: &self.optimizer_states.l0w.slow_params,
            }, self.ft_half_moments.as_ref())?;
        } else {
            update_param_group_with_lr_multiplier(ctx, l0w_params, &self.backward_workspace.l0w_gradients,
                &self.weights.l0w, &self.optimizer_states.l0w, l0w_lr)?;
        }
        update_param_group_with_lr_multiplier(
            ctx,
            lr_multipliers.clip_params(params, SfnnUpdateLayer::L0, SfnnUpdateParamKind::Bias),
            &self.backward_workspace.l0b_gradients,
            &self.weights.l0b,
            &self.optimizer_states.l0b,
            l0b_lr,
        )?;
        // Effective projection owns the L1 residual constraint. Clipping that
        // residual independently first would undo cancellation of shared/axis
        // terms on every optimizer step and change the quantized forward.
        let mut l1_weight_params = lr_multipliers.clip_params(l1_residual_params, SfnnUpdateLayer::L1, SfnnUpdateParamKind::Weight);
        if lr_multipliers.l1_effective_weight_clip {
            l1_weight_params.radam.min_weight = -f32::MAX;
            l1_weight_params.radam.max_weight = f32::MAX;
        }
        update_stacked_param_group_with_lr_multiplier(
            ctx,
            l1_weight_params,
            &self.backward_workspace.l1w_gradients,
            &self.weights.l1w,
            &self.optimizer_states.l1w,
            l1w_lr,
            dirty_update,
            self.shape.l1w_len()? / self.shape.num_stacks,
        )?;
        update_stacked_param_group_with_lr_multiplier(
            ctx,
            lr_multipliers.clip_params(l1_residual_params, SfnnUpdateLayer::L1, SfnnUpdateParamKind::Bias),
            &self.backward_workspace.l1b_gradients,
            &self.weights.l1b,
            &self.optimizer_states.l1b,
            l1b_lr,
            dirty_update,
            self.shape.l1_out(),
        )?;
        match (&self.weights.l1fw, &self.weights.l1fb, &self.optimizer_states.l1fw, &self.optimizer_states.l1fb) {
            (Some(l1fw), Some(l1fb), Some(l1fw_state), Some(l1fb_state)) if self.factorizer.shared => {
                update_param_group_with_lr_multiplier(
                    ctx,
                    factor_contribution_clip(lr_multipliers.factorizer_clip_params(params, SfnnUpdateLayer::L1, SfnnUpdateParamKind::Weight), self.factorizer_alpha.shared),
                    &self.backward_workspace.l1fw_gradients,
                    l1fw,
                    l1fw_state,
                    l1w_lr,
                )?;
                update_param_group_with_lr_multiplier(
                    ctx,
                    factor_contribution_clip(lr_multipliers.clip_params(params, SfnnUpdateLayer::L1, SfnnUpdateParamKind::Bias), self.factorizer_alpha.shared),
                    &self.backward_workspace.l1fb_gradients,
                    l1fb,
                    l1fb_state,
                    l1b_lr,
                )?;
            }
            (Some(_), Some(_), Some(_), Some(_)) => {}
            (None, None, None, None) => {}
            _ => return Err(CudaCppError::message("SFNN weight/state l1fw/l1fb optional groups mismatch")),
        }
        match (&self.weights.l1axw, &self.weights.l1axb, &self.optimizer_states.l1axw, &self.optimizer_states.l1axb) {
            (Some(l1axw), Some(l1axb), Some(l1axw_state), Some(l1axb_state)) if self.factorizer.any_axis() => {
                update_axis_group_with_lr_multiplier(
                    ctx,
                    lr_multipliers.factorizer_clip_params(params, SfnnUpdateLayer::L1, SfnnUpdateParamKind::Weight),
                    &self.backward_workspace.l1axw_gradients,
                    l1axw,
                    l1axw_state,
                    l1w_lr,
                    self.shape, self.factorizer_alpha, self.factorizer_axis_confidences(),
                )?;
                update_axis_group_with_lr_multiplier(
                    ctx,
                    lr_multipliers.clip_params(params, SfnnUpdateLayer::L1, SfnnUpdateParamKind::Bias),
                    &self.backward_workspace.l1axb_gradients,
                    l1axb,
                    l1axb_state,
                    l1b_lr,
                    self.shape, self.factorizer_alpha, self.factorizer_axis_confidences(),
                )?;
            }
            (Some(_), Some(_), Some(_), Some(_)) => {}
            (None, None, None, None) => {}
            _ => return Err(CudaCppError::message("SFNN weight/state l1axw/l1axb optional groups mismatch")),
        }
        if let Some(c) = &experiment_center {
            experimental_l1_center::transform(self, ctx, c, false)?;
        }
        if lr_multipliers.l1_center { l1_center::transform(self, ctx, false)?; }
        if let Some(s) = &experiment_projection {
            experimental_l1_project::apply(self, ctx, s)?;
        }
        update_stacked_param_group_with_lr_multiplier(
            ctx,
            lr_multipliers.clip_params(l2_residual_params, SfnnUpdateLayer::L2, SfnnUpdateParamKind::Weight),
            &self.backward_workspace.l2w_gradients,
            &self.weights.l2w,
            &self.optimizer_states.l2w,
            l2w_lr,
            dirty_update,
            self.shape.l2_size * self.shape.l2_in(),
        )?;
        update_stacked_param_group_with_lr_multiplier(
            ctx,
            lr_multipliers.clip_params(l2_residual_params, SfnnUpdateLayer::L2, SfnnUpdateParamKind::Bias),
            &self.backward_workspace.l2b_gradients,
            &self.weights.l2b,
            &self.optimizer_states.l2b,
            l2b_lr,
            dirty_update,
            self.shape.l2_size,
        )?;
        match (&self.weights.l2fw, &self.weights.l2fb, &self.optimizer_states.l2fw, &self.optimizer_states.l2fb) {
            (Some(l2fw), Some(l2fb), Some(l2fw_state), Some(l2fb_state)) if self.factorizer.shared => {
                update_param_group_with_lr_multiplier(
                    ctx,
                    lr_multipliers.factorizer_clip_params(params, SfnnUpdateLayer::L2, SfnnUpdateParamKind::Weight),
                    &self.backward_workspace.l2fw_gradients,
                    l2fw,
                    l2fw_state,
                    l2w_lr,
                )?;
                update_param_group_with_lr_multiplier(
                    ctx,
                    lr_multipliers.clip_params(params, SfnnUpdateLayer::L2, SfnnUpdateParamKind::Bias),
                    &self.backward_workspace.l2fb_gradients,
                    l2fb,
                    l2fb_state,
                    l2b_lr,
                )?;
            }
            (Some(_), Some(_), Some(_), Some(_)) => {}
            (None, None, None, None) => {}
            _ => return Err(CudaCppError::message("SFNN weight/state l2fw/l2fb optional groups mismatch")),
        }
        match (&self.weights.l2axw, &self.weights.l2axb, &self.optimizer_states.l2axw, &self.optimizer_states.l2axb) {
            (Some(l2axw), Some(l2axb), Some(l2axw_state), Some(l2axb_state)) if self.factorizer.any_axis() => {
                update_param_group_with_lr_multiplier(
                    ctx,
                    lr_multipliers.factorizer_clip_params(params, SfnnUpdateLayer::L2, SfnnUpdateParamKind::Weight),
                    &self.backward_workspace.l2axw_gradients,
                    l2axw,
                    l2axw_state,
                    l2w_lr,
                )?;
                update_param_group_with_lr_multiplier(
                    ctx,
                    lr_multipliers.clip_params(params, SfnnUpdateLayer::L2, SfnnUpdateParamKind::Bias),
                    &self.backward_workspace.l2axb_gradients,
                    l2axb,
                    l2axb_state,
                    l2b_lr,
                )?;
            }
            (Some(_), Some(_), Some(_), Some(_)) => {}
            (None, None, None, None) => {}
            _ => return Err(CudaCppError::message("SFNN weight/state l2axw/l2axb optional groups mismatch")),
        }
        update_stacked_param_group_with_lr_multiplier(
            ctx,
            lr_multipliers.clip_params(l3_residual_params, SfnnUpdateLayer::L3, SfnnUpdateParamKind::Weight),
            &self.backward_workspace.l3w_gradients,
            &self.weights.l3w,
            &self.optimizer_states.l3w,
            l3w_lr,
            dirty_update,
            self.shape.l2_size,
        )?;
        update_stacked_param_group_with_lr_multiplier(
            ctx,
            lr_multipliers.clip_params(l3_residual_params, SfnnUpdateLayer::L3, SfnnUpdateParamKind::Bias),
            &self.backward_workspace.l3b_gradients,
            &self.weights.l3b,
            &self.optimizer_states.l3b,
            l3b_lr,
            dirty_update,
            1,
        )?;
        match (&self.weights.l3fw, &self.weights.l3fb, &self.optimizer_states.l3fw, &self.optimizer_states.l3fb) {
            (Some(l3fw), Some(l3fb), Some(l3fw_state), Some(l3fb_state)) if self.factorizer.shared => {
                update_param_group_with_lr_multiplier(
                    ctx,
                    lr_multipliers.factorizer_clip_params(params, SfnnUpdateLayer::L3, SfnnUpdateParamKind::Weight),
                    &self.backward_workspace.l3fw_gradients,
                    l3fw,
                    l3fw_state,
                    l3w_lr,
                )?;
                update_param_group_with_lr_multiplier(
                    ctx,
                    lr_multipliers.clip_params(params, SfnnUpdateLayer::L3, SfnnUpdateParamKind::Bias),
                    &self.backward_workspace.l3fb_gradients,
                    l3fb,
                    l3fb_state,
                    l3b_lr,
                )?;
            }
            (Some(_), Some(_), Some(_), Some(_)) => {}
            (None, None, None, None) => {}
            _ => return Err(CudaCppError::message("SFNN weight/state l3fw/l3fb optional groups mismatch")),
        }
        match (&self.weights.l3axw, &self.weights.l3axb, &self.optimizer_states.l3axw, &self.optimizer_states.l3axb) {
            (Some(l3axw), Some(l3axb), Some(l3axw_state), Some(l3axb_state)) if self.factorizer.any_axis() => {
                update_param_group_with_lr_multiplier(
                    ctx,
                    lr_multipliers.factorizer_clip_params(params, SfnnUpdateLayer::L3, SfnnUpdateParamKind::Weight),
                    &self.backward_workspace.l3axw_gradients,
                    l3axw,
                    l3axw_state,
                    l3w_lr,
                )?;
                update_param_group_with_lr_multiplier(
                    ctx,
                    lr_multipliers.clip_params(params, SfnnUpdateLayer::L3, SfnnUpdateParamKind::Bias),
                    &self.backward_workspace.l3axb_gradients,
                    l3axb,
                    l3axb_state,
                    l3b_lr,
                )?;
            }
            (Some(_), Some(_), Some(_), Some(_)) => {}
            (None, None, None, None) => {}
            _ => return Err(CudaCppError::message("SFNN weight/state l3axw/l3axb optional groups mismatch")),
        }
        if let Some(c) = &experiment_output_center {
            experimental_output_center::transform(self, ctx, c, false)?;
        }
        self.output_center_batches = 0;
        self.l1_center_batches = 0;
        if lr_multipliers.l1_effective_weight_clip && lr_multipliers.l1 > 0.0 {
            l1_center::clip_effective_weights(self, ctx, params.sgd_momentum.is_some() && !params.tatara_sgd)?;
        }
        if let Some(bn)=&self.batch_norm {bn.update_with_lr_multiplier(ctx,params,lr_multipliers.bn_affine)?;}
        if l0w_lr > 0.0 { self.ft_half_moments_defer_once = false; }
        self.pending_gradient_batches = 0;
        Ok(())
    }
}

impl SfnnTrainStepRunner {
    pub fn configure_batch_norm(&mut self,ctx:&Context,enabled:[bool;3],config:batch_norm::Config,saved:&batch_norm::NetworkState)->Result<()> {
        if enabled.iter().any(|x|*x) {
            if self.shape.has_compact_l1() || self.factorizer.any_axis() || self.residual_count_gates_enabled {
                return Err(CudaCppError::message("BN currently requires dense L1, none/shared factorizer and no residual count gates"));
            }
            self.batch_norm=Some(batch_norm::Network::new(ctx,self.shape,self.batch_size,enabled,config,saved)?);
        } else {
            if saved.0.iter().any(Option::is_some) {return Err(CudaCppError::message("checkpoint contains BN; enable the saved BN layers to resume"));}
            self.batch_norm=None;
        } Ok(())
    }
    pub fn read_batch_norm_state(&self,ctx:&Context)->Result<batch_norm::NetworkState> {
        self.batch_norm.as_ref().map(|b|b.read_state(ctx)).transpose().map(|s|s.unwrap_or_default())
    }
    pub fn restore_batch_norm(&mut self,ctx:&Context,s:&batch_norm::NetworkState)->Result<()> {
        let enabled=std::array::from_fn(|i|s.0[i].is_some());
        let config=s.0.iter().flatten().next().map(|x|x.config).unwrap_or_default();
        self.configure_batch_norm(ctx,enabled,config,s)
    }
    fn bind_training_bn<'a>(&self,ctx:&'a Context,lr:SfnnLayerLrMultipliers)->Result<Option<batch_norm::Binding<'a>>> {
        if self.batch_norm.is_some() && (lr.qat_l1 || lr.ft_saturation_penalty>0.0 || lr.saturation_penalty>0.0 ||
            lr.l1_effective_weight_clip || lr.update_scope!=SfnnUpdateScope::All
            || lr.l0!=1.0 || lr.l1!=1.0 || lr.l2!=1.0 || lr.l3!=1.0) {
            return Err(CudaCppError::message("BN does not yet support QAT, saturation penalties, L1 effective clipping or layer freezing/LR multipliers"));
        }
        self.batch_norm.as_ref().map(|b|b.bind(ctx,self.batch_size,true)).transpose()
    }
}

fn update_param_group(
    ctx: &Context,
    params: RangerUpdateParams,
    gradients: &F32Buffer,
    weights: &F32Buffer,
    state: &RangerParamState,
) -> Result<()> {
    update_param_group_with_lr_multiplier(ctx, params, gradients, weights, state, 1.0)
}

// Bounds refer to the factor's contribution after multiplying by alpha.
fn factor_contribution_clip(mut params: RangerUpdateParams, alpha: f32) -> RangerUpdateParams {
    if alpha == 0.0 {
        params.radam.min_weight = f32::MIN;
        params.radam.max_weight = f32::MAX;
        return params;
    }
    let scale = |bound: f32| {
        if bound == f32::MIN || bound == f32::MAX {
            if bound.is_sign_negative() { f32::MIN } else { f32::MAX }
        } else {
            (bound as f64 / alpha as f64).clamp(f32::MIN as f64, f32::MAX as f64) as f32
        }
    };
    params.radam.min_weight = scale(params.radam.min_weight);
    params.radam.max_weight = scale(params.radam.max_weight);
    params
}

fn update_axis_group_with_lr_multiplier(
    ctx: &Context, params: RangerUpdateParams, gradients: &F32Buffer, weights: &F32Buffer,
    state: &RangerParamState, lr_multiplier: f32, shape: SfnnForwardShape,
    alpha: SfnnFactorizerAlpha, confidence: Option<&F32Buffer>,
) -> Result<()> {
    let bounded = params.radam.min_weight != f32::MIN || params.radam.max_weight != f32::MAX;
    let unit = alpha.king_axis == 1.0 && alpha.hand_axis == 1.0 && alpha.pair == 1.0
        && alpha.progress_axis == 1.0 && confidence.is_none();
    if !bounded || unit || lr_multiplier == 0.0 {
        return update_param_group_with_lr_multiplier(ctx, params, gradients, weights, state, lr_multiplier);
    }
    if !(lr_multiplier.is_finite() && lr_multiplier >= 0.0) {
        return Err(CudaCppError::message("SFNN learning-rate multiplier must be finite and non-negative"));
    }
    let mut p = params;
    p.radam.learning_rate *= lr_multiplier;
    p.validate()?;
    let len = weights.len();
    let axis_count = shape.factorizer_axis_count();
    if axis_count == 0 || len % axis_count != 0 || gradients.len() != len || state.momentum.len() != len
        || state.velocity.len() != len || state.slow_params.len() != len {
        return Err(CudaCppError::message("invalid factorizer axis optimizer state"));
    }
    let scale = if p.sgd_momentum.is_some() && !p.tatara_sgd { RAdamStepScale { step_size: 0.0, use_denom: false } }
        else { p.update_scale()? };
    let king_end = shape.factorizer_king_axis_dim * 2;
    let hand_end = king_end + shape.factorizer_hand_axis_dim * 2;
    let pair_end = axis_count - shape.factorizer_progress_axis_count();
    check(unsafe { ffi::bulletou_factor_axis_update_device(ctx.as_ptr(), len, len / axis_count,
        king_end, hand_end, pair_end, alpha.king_axis, alpha.hand_axis, alpha.pair, alpha.progress_axis,
        confidence.map_or(std::ptr::null_mut(), F32Buffer::as_ptr), p.radam.gradient_factor,
        p.radam.learning_rate, p.kernel_decay(), if p.tatara_sgd { p.kernel_beta1() } else { p.sgd_momentum.unwrap_or(p.radam.beta1) }, p.kernel_beta2(),
        p.radam.epsilon, scale.step_size, i32::from(scale.use_denom), i32::from(p.sgd_momentum.is_some() && !p.tatara_sgd),
        p.radam.min_weight, p.radam.max_weight, p.norm_loss_rate(), i32::from(p.norm_loss_before),
        i32::from(p.sgd_momentum.is_none() && p.should_lookahead()?), p.lookahead_alpha,
        i32::from(p.clip_after_lookahead), gradients.as_ptr(), weights.as_ptr(), state.momentum.as_ptr(),
        state.velocity.as_ptr(), state.slow_params.as_ptr()) })
}

fn update_param_group_with_lr_multiplier(
    ctx: &Context,
    params: RangerUpdateParams,
    gradients: &F32Buffer,
    weights: &F32Buffer,
    state: &RangerParamState,
    lr_multiplier: f32,
) -> Result<()> {
    if !(lr_multiplier.is_finite() && lr_multiplier >= 0.0) {
        return Err(CudaCppError::message("SFNN learning-rate multiplier must be finite and non-negative"));
    }
    if lr_multiplier == 0.0 {
        return gradients.fill(ctx, 0.0);
    }
    let mut params = params;
    params.radam.learning_rate *= lr_multiplier;
    ranger_update_device(
        ctx,
        params,
        RangerDeviceStateMut {
            gradients,
            weights,
            momentum: &state.momentum,
            velocity: &state.velocity,
            slow_params: &state.slow_params,
        },
    )
}

fn update_stacked_param_group_with_lr_multiplier(
    ctx: &Context,
    params: RangerUpdateParams,
    gradients: &F32Buffer,
    weights: &F32Buffer,
    state: &RangerParamState,
    lr_multiplier: f32,
    dirty_update: Option<(&I32Buffer, usize)>,
    stride: usize,
) -> Result<()> {
    if !(lr_multiplier.is_finite() && lr_multiplier >= 0.0) {
        return Err(CudaCppError::message("SFNN learning-rate multiplier must be finite and non-negative"));
    }
    let Some((dirty_buckets, dirty_count)) = dirty_update else {
        return update_param_group_with_lr_multiplier(ctx, params, gradients, weights, state, lr_multiplier);
    };
    if dirty_count == 0 {
        return Ok(());
    }
    let mut params = params;
    params.radam.learning_rate *= lr_multiplier;
    ranger_update_stacked_dirty_device(
        ctx,
        params,
        RangerStackedDirtyDeviceStateMut {
            gradients,
            weights,
            momentum: &state.momentum,
            velocity: &state.velocity,
            slow_params: &state.slow_params,
            dirty_buckets,
            dirty_count,
            stride,
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn sfnn_add_saturation_penalty_gradients_device(
    ctx: &Context,
    weights: &F32Buffer,
    shared_weights: Option<&F32Buffer>,
    axis_weights: Option<&F32Buffer>,
    gradients: &F32Buffer,
    shared_gradients: Option<&F32Buffer>,
    axis_gradients: Option<&F32Buffer>,
    input_dim: usize,
    output_dim: usize,
    num_stacks: usize,
    factorizer_king_axis_dim: usize,
    factorizer_hand_axis_dim: usize,
    factorizer: SfnnFactorizerActive,
    factorizer_alpha: SfnnFactorizerAlpha,
    residual_count_gates: Option<&F32Buffer>,
    factorizer_axis_confidences: Option<&F32Buffer>,
    shared_weight_input_major: bool,
    weight_scale: f32,
    threshold: f32,
    penalty: f32,
    dirty_buckets: Option<&I32Buffer>,
    dirty_count: usize,
) -> Result<()> {
    if penalty == 0.0 {
        return Ok(());
    }
    if input_dim == 0 || output_dim == 0 || num_stacks == 0 {
        return Err(CudaCppError::message("SFNN saturation penalty layer dimensions must be non-zero"));
    }
    if !(weight_scale.is_finite() && weight_scale > 0.0) {
        return Err(CudaCppError::message("SFNN saturation penalty weight scale must be finite and positive"));
    }
    if !(threshold.is_finite() && threshold > 0.0 && threshold <= 128.0) {
        return Err(CudaCppError::message("SFNN saturation penalty threshold must be finite and in (0, 128]"));
    }
    if !(penalty.is_finite() && penalty >= 0.0) {
        return Err(CudaCppError::message("SFNN saturation penalty must be finite and non-negative"));
    }
    let weight_cell_count = input_dim
        .checked_mul(output_dim)
        .ok_or_else(|| CudaCppError::message("SFNN saturation penalty weight cell count overflow"))?;
    let weight_total = num_stacks
        .checked_mul(weight_cell_count)
        .ok_or_else(|| CudaCppError::message("SFNN saturation penalty weight length overflow"))?;
    expect_len("sfnn saturation weights", weight_total, weights.len())?;
    expect_len("sfnn saturation gradients", weight_total, gradients.len())?;
    let (shared_weights, shared_gradients, has_shared) = match (shared_weights, shared_gradients) {
        (Some(weights), Some(gradients)) if factorizer.shared => {
            expect_len("sfnn saturation shared weights", weight_cell_count, weights.len())?;
            expect_len("sfnn saturation shared gradients", weight_cell_count, gradients.len())?;
            (weights.as_ptr(), gradients.as_ptr(), 1)
        }
        (None, None) | (Some(_), Some(_)) => (std::ptr::null_mut(), std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN saturation shared weight/gradient optional groups mismatch")),
    };
    let axis_count = SfnnForwardShape {
        input_size: 1,
        ft_size: 1,
        l1_hidden: 1,
        l1_skip: false,
        l2_size: 1,
        num_stacks,
        l1_group_count: 1,
        l1_common_size: 0,
        l1_shard_size: 0,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        factorizer_progress_axis: factorizer.progress_axis,
        factorizer_king_hand_pair: factorizer.king_hand_pair,
        factorizer_king_progress_pair: factorizer.king_progress_pair,
        factorizer_hand_progress_pair: factorizer.hand_progress_pair,
    }
    .factorizer_axis_count();
    let (axis_weights, axis_gradients, has_axis) = match (axis_weights, axis_gradients) {
        (Some(weights), Some(gradients)) if factorizer.any_axis() => {
            let expected = axis_count
                .checked_mul(weight_cell_count)
                .ok_or_else(|| CudaCppError::message("SFNN saturation axis weight length overflow"))?;
            expect_len("sfnn saturation axis weights", expected, weights.len())?;
            expect_len("sfnn saturation axis gradients", expected, gradients.len())?;
            (weights.as_ptr(), gradients.as_ptr(), 1)
        }
        (None, None) | (Some(_), Some(_)) => (std::ptr::null_mut(), std::ptr::null_mut(), 0),
        _ => return Err(CudaCppError::message("SFNN saturation axis weight/gradient optional groups mismatch")),
    };
    let factorizer_axis_confidences =
        if let Some(confidences) = factorizer_axis_confidences.filter(|_| factorizer.any_axis()) {
            expect_len("sfnn saturation factorizer axis confidences", axis_count, confidences.len())?;
            confidences.as_ptr()
        } else {
            std::ptr::null_mut()
        };
    let residual_count_gates = if let Some(gates) = residual_count_gates.filter(|_| factorizer.any()) {
        expect_len("sfnn saturation residual count gates", num_stacks, gates.len())?;
        gates.as_ptr()
    } else {
        std::ptr::null_mut()
    };
    let (dirty_buckets, dirty_count) = match dirty_buckets {
        Some(buckets) if dirty_count > 0 => {
            if dirty_count > buckets.len() {
                return Err(CudaCppError::message("SFNN saturation dirty_count exceeds dirty bucket buffer length"));
            }
            (buckets.as_ptr(), dirty_count)
        }
        _ => (std::ptr::null_mut(), 0),
    };
    // SAFETY: all device buffers are length-checked here; backend validates device ownership.
    check(unsafe {
        ffi::bulletou_cuda_cpp_sfnn_add_saturation_penalty_gradients_device(
            ctx.as_ptr(),
            weights.as_ptr(),
            shared_weights,
            has_shared,
            axis_weights,
            has_axis,
            gradients.as_ptr(),
            shared_gradients,
            axis_gradients,
            dirty_buckets,
            dirty_count,
            input_dim,
            output_dim,
            num_stacks,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            i32::from(factorizer.king_axis),
            i32::from(factorizer.hand_axis),
            i32::from(factorizer.progress_axis),
            i32::from(factorizer.king_hand_pair),
            i32::from(factorizer.king_progress_pair),
            i32::from(factorizer.hand_progress_pair),
            factorizer_alpha.ft,
            factorizer_alpha.shared,
            factorizer_alpha.king_axis,
            factorizer_alpha.hand_axis,
            factorizer_alpha.progress_axis,
            factorizer_alpha.pair,
            residual_count_gates,
            factorizer_axis_confidences,
            i32::from(shared_weight_input_major),
            weight_scale,
            threshold,
            penalty,
        )
    })
}

fn sfnn_add_residual_count_decay_gradients_device(
    ctx: &Context,
    weights: &F32Buffer,
    gradients: &F32Buffer,
    decay_by_stack: &F32Buffer,
    stride: usize,
    num_stacks: usize,
    dirty_buckets: Option<&I32Buffer>,
    dirty_count: usize,
) -> Result<()> {
    if stride == 0 || num_stacks == 0 {
        return Err(CudaCppError::message("SFNN residual count decay dimensions must be non-zero"));
    }
    let total = num_stacks
        .checked_mul(stride)
        .ok_or_else(|| CudaCppError::message("SFNN residual count decay weight length overflow"))?;
    expect_len("sfnn residual count decay weights", total, weights.len())?;
    expect_len("sfnn residual count decay gradients", total, gradients.len())?;
    expect_len("sfnn residual count decay by-stack coefficients", num_stacks, decay_by_stack.len())?;
    let (dirty_buckets, dirty_count) = match dirty_buckets {
        Some(buckets) if dirty_count > 0 => {
            if dirty_count > buckets.len() {
                return Err(CudaCppError::message(
                    "SFNN residual count decay dirty_count exceeds dirty bucket buffer length",
                ));
            }
            (buckets.as_ptr(), dirty_count)
        }
        _ => (std::ptr::null_mut(), 0),
    };
    // SAFETY: all device buffers are length-checked here; backend validates device ownership.
    check(unsafe {
        ffi::bulletou_cuda_cpp_sfnn_add_residual_count_decay_gradients_device(
            ctx.as_ptr(),
            weights.as_ptr(),
            gradients.as_ptr(),
            decay_by_stack.as_ptr(),
            dirty_buckets,
            dirty_count,
            stride,
            num_stacks,
        )
    })
}

fn sfnn_apply_residual_count_gates_to_gradients_device(
    ctx: &Context,
    gradients: &F32Buffer,
    gates: &F32Buffer,
    stride: usize,
    num_stacks: usize,
    dirty_buckets: Option<&I32Buffer>,
    dirty_count: usize,
) -> Result<()> {
    if stride == 0 || num_stacks == 0 {
        return Err(CudaCppError::message("SFNN residual count gate dimensions must be non-zero"));
    }
    let total = num_stacks
        .checked_mul(stride)
        .ok_or_else(|| CudaCppError::message("SFNN residual count gate gradient length overflow"))?;
    expect_len("sfnn residual count gate gradients", total, gradients.len())?;
    expect_len("sfnn residual count gates", num_stacks, gates.len())?;
    let (dirty_buckets, dirty_count) = match dirty_buckets {
        Some(buckets) if dirty_count > 0 => {
            if dirty_count > buckets.len() {
                return Err(CudaCppError::message(
                    "SFNN residual count gate dirty_count exceeds dirty bucket buffer length",
                ));
            }
            (buckets.as_ptr(), dirty_count)
        }
        _ => (std::ptr::null_mut(), 0),
    };
    // SAFETY: all device buffers are length-checked here; backend validates device ownership.
    check(unsafe {
        ffi::bulletou_cuda_cpp_sfnn_apply_residual_count_gates_to_gradients_device(
            ctx.as_ptr(),
            gradients.as_ptr(),
            gates.as_ptr(),
            dirty_buckets,
            dirty_count,
            stride,
            num_stacks,
        )
    })
}

fn validate_nnue_shape(shape: NnueForwardShape) -> Result<()> {
    if shape.input_size == 0 || shape.l1 == 0 || shape.l2 == 0 || shape.l3 == 0 {
        Err(CudaCppError::message(format!("NNUE shape dimensions must be non-zero: {shape:?}")))
    } else {
        Ok(())
    }
}

fn validate_sfnn_shape(shape: SfnnForwardShape) -> Result<()> {
    let has_common_shard_marker = shape.l1_common_size != 0 || shape.l1_shard_size != 0;
    let expected_axis_stacks =
        shape
            .factorizer_king_bucket_count()
            .checked_mul(shape.factorizer_hand_bucket_count())
            .ok_or_else(|| CudaCppError::message(format!("SFNN factorizer bucket count overflow: {shape:?}")))?;
    if shape.input_size == 0
        || shape.ft_size == 0
        || shape.l1_hidden == 0
        || shape.l2_size == 0
        || shape.num_stacks == 0
        || shape.l1_group_count == 0
        || shape.ft_size % 2 != 0
    {
        Err(CudaCppError::message(format!("SFNN shape dimensions are invalid: {shape:?}")))
    } else if has_common_shard_marker
        && (shape.l1_shard_size == 0
            || shape.l1_group_count <= 1
            || shape.l1_common_size + shape.l1_shard_size * shape.l1_group_count != shape.ft_size
            || shape.l1_out() % shape.l1_group_count != 0
            || shape.l1_common_size % 64 != 0
            || shape.l1_shard_size % 64 != 0)
    {
        Err(CudaCppError::message(format!("SFNN common+shard-L1 shape dimensions are invalid: {shape:?}")))
    } else if shape.has_grouped_l1()
        && (shape.ft_size % shape.l1_group_count != 0 || shape.l1_out() % shape.l1_group_count != 0)
    {
        Err(CudaCppError::message(format!("SFNN grouped-L1 shape dimensions are invalid: {shape:?}")))
    } else if (shape.factorizer_king_axis_dim != 0 || shape.factorizer_hand_axis_dim != 0)
        && shape.num_stacks % expected_axis_stacks != 0
    {
        Err(CudaCppError::message(format!(
            "SFNN factorizer axis dimensions do not divide num_stacks: factorizer stacks {expected_axis_stacks}, got {} ({shape:?})",
            shape.num_stacks
        )))
    } else {
        Ok(())
    }
}

fn validate_kppt_table_shape(shape: KpptTableShape) -> Result<()> {
    if shape.input_size == 0 {
        Err(CudaCppError::message(format!("KPPT table shape dimensions must be non-zero: {shape:?}")))
    } else {
        Ok(())
    }
}

fn checked_product(name: &'static str, values: &[usize]) -> Result<usize> {
    let mut out = 1usize;
    for &value in values {
        out = out.checked_mul(value).ok_or_else(|| CudaCppError::message(format!("NNUE {name} length overflow")))?;
    }
    Ok(out)
}

fn expect_len(name: &'static str, expected: usize, actual: usize) -> Result<()> {
    if expected == actual {
        Ok(())
    } else {
        Err(CudaCppError::message(format!("{name} length mismatch: expected {expected}, got {actual}")))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RAdamUpdateParams {
    pub step: u64,
    pub gradient_factor: f32,
    pub learning_rate: f32,
    pub decay: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub n_sma_threshold: f32,
    pub epsilon: f32,
    /// Use f32::MIN and f32::MAX together to disable weight clipping.
    pub min_weight: f32,
    pub max_weight: f32,
}

impl Default for RAdamUpdateParams {
    fn default() -> Self {
        Self {
            step: 1,
            gradient_factor: 1.0,
            learning_rate: 0.001,
            decay: 0.0,
            beta1: 0.9,
            beta2: 0.999,
            n_sma_threshold: 5.0,
            epsilon: 0.00000001,
            min_weight: f32::MIN,
            max_weight: f32::MAX,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RAdamStepScale {
    pub step_size: f32,
    pub use_denom: bool,
}

impl RAdamUpdateParams {
    pub fn validate(self) -> Result<()> {
        if self.step == 0 {
            Err(CudaCppError::message("RAdam step must be greater than zero"))
        } else if !self.gradient_factor.is_finite() {
            Err(CudaCppError::message("RAdam gradient_factor must be finite"))
        } else if !(self.learning_rate.is_finite() && self.learning_rate >= 0.0) {
            Err(CudaCppError::message("RAdam learning_rate must be finite and non-negative"))
        } else if !self.decay.is_finite() {
            Err(CudaCppError::message("RAdam decay must be finite"))
        } else if !(self.beta1.is_finite() && (0.0..1.0).contains(&self.beta1)) {
            Err(CudaCppError::message("RAdam beta1 must be finite and in [0, 1)"))
        } else if !(self.beta2.is_finite() && (0.0..1.0).contains(&self.beta2)) {
            Err(CudaCppError::message("RAdam beta2 must be finite and in [0, 1)"))
        } else if !(self.n_sma_threshold.is_finite() && self.n_sma_threshold >= 4.0) {
            Err(CudaCppError::message("RAdam n_sma_threshold must be finite and at least 4"))
        } else if !(self.epsilon.is_finite() && self.epsilon > 0.0) {
            Err(CudaCppError::message("RAdam epsilon must be finite and positive"))
        } else if !(self.min_weight.is_finite() && self.max_weight.is_finite() && self.min_weight <= self.max_weight) {
            Err(CudaCppError::message("RAdam clamp range must be finite and ordered"))
        } else {
            Ok(())
        }
    }

    pub fn step_scale(self) -> Result<RAdamStepScale> {
        self.validate()?;
        let step = self.step as f32;
        let beta2_t = self.beta2.powf(step);
        let n_sma_max = 2.0 / (1.0 - self.beta2) - 1.0;
        let n_sma = n_sma_max - 2.0 * step * beta2_t / (1.0 - beta2_t);
        let bias_correction1 = 1.0 - self.beta1.powf(step);

        let use_denom = n_sma > self.n_sma_threshold;
        let step_size = if use_denom {
            let p1 = (n_sma - 4.0) / (n_sma_max - 4.0);
            let p2 = (n_sma - 2.0) / n_sma;
            let p3 = n_sma_max / (n_sma_max - 2.0);
            ((1.0 - beta2_t) * p1 * p2 * p3).sqrt() / bias_correction1
        } else {
            1.0 / bias_correction1
        };
        if !step_size.is_finite() {
            return Err(CudaCppError::message("RAdam step scale is non-finite"));
        }
        Ok(RAdamStepScale { step_size, use_denom })
    }

    /// Express bias-corrected AdamW using the existing uncorrected-moment kernel.
    /// The returned epsilon and decay account for that kernel's scaled step.
    fn adamw_kernel_params(self) -> Result<(RAdamStepScale, f32, f32)> {
        self.validate()?;
        let t = self.step as f64;
        let correction1 = 1.0 - (self.beta1 as f64).powf(t);
        let correction2_sqrt = (1.0 - (self.beta2 as f64).powf(t)).sqrt();
        let scale = correction2_sqrt / correction1;
        let epsilon = self.epsilon as f64 * correction2_sqrt;
        let decay = self.decay as f64 / scale;
        if !scale.is_finite() || scale <= 0.0 || !epsilon.is_finite() || epsilon <= 0.0
            || !decay.is_finite() || scale > f32::MAX as f64 || decay.abs() > f32::MAX as f64
            || (epsilon as f32) == 0.0 {
            return Err(CudaCppError::message("AdamW kernel parameters are out of range"));
        }
        Ok((RAdamStepScale { step_size: scale as f32, use_denom: true }, epsilon as f32, decay as f32))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RangerUpdateParams {
    /// SGD momentum coefficient; None selects the existing Ranger update.
    pub sgd_momentum: Option<f32>,
    /// Tatara SGD stores the gradient EMA and uses the RAdam update kernel.
    pub tatara_sgd: bool,
    pub norm_loss_strength: f32,
    pub norm_loss_before: bool,
    pub radam: RAdamUpdateParams,
    pub lookahead_alpha: f32,
    pub lookahead_period: u64,
    /// Also apply radam's weight bounds after the slow-weight interpolation.
    pub clip_after_lookahead: bool,
}

impl Default for RangerUpdateParams {
    fn default() -> Self {
        Self {
            sgd_momentum: None,
            tatara_sgd: false,
            norm_loss_strength: 0.0,
            norm_loss_before: false,
            radam: RAdamUpdateParams { decay: 0.0, ..RAdamUpdateParams::default() },
            lookahead_alpha: 0.5,
            lookahead_period: 6,
            clip_after_lookahead: true,
        }
    }
}

impl RangerUpdateParams {
    // bullet-shogi Ranger21's NormLoss LR convention; the optimizer stays RAdam.
    fn norm_loss_rate(self) -> f32 {
        if self.norm_loss_strength == 0.0 { return 0.0; }
        let p = self.radam;
        let lr = if self.norm_loss_before { p.learning_rate } else {
            let t = p.step as f32;
            p.learning_rate * (1.0 - p.beta2.powf(t)).sqrt()
                / ((1.0 - p.beta1.powf(t)) * ((1.0 + p.beta2).powi(2) + p.beta2.powi(2)).sqrt())
        };
        2.0 * self.norm_loss_strength * lr
    }
    pub fn validate(self) -> Result<()> {
        if self.tatara_sgd && self.sgd_momentum.is_none() {
            return Err(CudaCppError::message("tatara SGD requires a momentum coefficient"));
        }
        if self.sgd_momentum.is_some_and(|v| !v.is_finite() || !(0.0..1.0).contains(&v)) {
            return Err(CudaCppError::message("SGD momentum must be finite and in [0, 1)"));
        }
        if !self.norm_loss_strength.is_finite() || self.norm_loss_strength < 0.0 {
            return Err(CudaCppError::message("norm loss strength must be finite and non-negative"));
        }
        self.radam.validate()?;
        if !(self.lookahead_alpha.is_finite() && (0.0..=1.0).contains(&self.lookahead_alpha)) {
            Err(CudaCppError::message("Ranger lookahead_alpha must be finite and in [0, 1]"))
        } else if self.lookahead_period == 0 {
            Err(CudaCppError::message("Ranger lookahead_period must be greater than zero"))
        } else {
            Ok(())
        }
    }

    pub fn should_lookahead(self) -> Result<bool> {
        self.validate()?;
        Ok(!self.tatara_sgd && self.radam.step.is_multiple_of(self.lookahead_period))
    }

    fn update_scale(self) -> Result<RAdamStepScale> {
        if self.tatara_sgd {
            self.validate()?;
            Ok(RAdamStepScale { step_size: 1.0 / (1.0 - self.sgd_momentum.unwrap()), use_denom: false })
        } else {
            self.radam.step_scale()
        }
    }

    fn kernel_beta1(self) -> f32 { if self.tatara_sgd { self.sgd_momentum.unwrap() } else { self.radam.beta1 } }
    fn kernel_beta2(self) -> f32 { if self.tatara_sgd { 1.0 } else { self.radam.beta2 } }
    fn kernel_decay(self) -> f32 {
        if self.tatara_sgd { self.radam.decay * (1.0 - self.sgd_momentum.unwrap()) } else { self.radam.decay }
    }
}

pub struct RangerStateMut<'a> {
    pub gradients: &'a mut [f32],
    pub weights: &'a mut [f32],
    pub momentum: &'a mut [f32],
    pub velocity: &'a mut [f32],
    pub slow_params: &'a mut [f32],
}

impl RangerStateMut<'_> {
    fn validate(&self) -> Result<usize> {
        let len = self.gradients.len();
        for (name, actual) in [
            ("weights", self.weights.len()),
            ("momentum", self.momentum.len()),
            ("velocity", self.velocity.len()),
            ("slow_params", self.slow_params.len()),
        ] {
            if actual != len {
                return Err(CudaCppError::message(format!("Ranger length mismatch: gradients={len}, {name}={actual}")));
            }
        }
        Ok(len)
    }
}

pub struct RangerDeviceStateMut<'a> {
    pub gradients: &'a F32Buffer,
    pub weights: &'a F32Buffer,
    pub momentum: &'a F32Buffer,
    /// RAdam second moment; for SGD, the FP32 weight-update remainder.
    pub velocity: &'a F32Buffer,
    pub slow_params: &'a F32Buffer,
}

impl RangerDeviceStateMut<'_> {
    fn validate(&self) -> Result<usize> {
        let len = self.gradients.len();
        for (name, actual) in [
            ("weights", self.weights.len()),
            ("momentum", self.momentum.len()),
            ("velocity", self.velocity.len()),
            ("slow_params", self.slow_params.len()),
        ] {
            if actual != len {
                return Err(CudaCppError::message(format!(
                    "Ranger device length mismatch: gradients={len}, {name}={actual}"
                )));
            }
        }
        Ok(len)
    }
}

pub struct RangerStackedDirtyDeviceStateMut<'a> {
    pub gradients: &'a F32Buffer,
    pub weights: &'a F32Buffer,
    pub momentum: &'a F32Buffer,
    pub velocity: &'a F32Buffer,
    pub slow_params: &'a F32Buffer,
    pub dirty_buckets: &'a I32Buffer,
    pub dirty_count: usize,
    pub stride: usize,
}

impl RangerStackedDirtyDeviceStateMut<'_> {
    fn validate(&self) -> Result<usize> {
        if self.stride == 0 {
            return Err(CudaCppError::message("Ranger dirty stacked update stride must be > 0"));
        }
        let len = self.gradients.len();
        for (name, actual) in [
            ("weights", self.weights.len()),
            ("momentum", self.momentum.len()),
            ("velocity", self.velocity.len()),
            ("slow_params", self.slow_params.len()),
        ] {
            if actual != len {
                return Err(CudaCppError::message(format!(
                    "Ranger dirty stacked device length mismatch: gradients={len}, {name}={actual}"
                )));
            }
        }
        if len % self.stride != 0 {
            return Err(CudaCppError::message(format!(
                "Ranger dirty stacked length {len} is not divisible by stride {}",
                self.stride
            )));
        }
        let stack_count = len / self.stride;
        if self.dirty_count > stack_count {
            return Err(CudaCppError::message(format!(
                "Ranger dirty stacked dirty_count {} exceeds stack count {stack_count}",
                self.dirty_count
            )));
        }
        if self.dirty_count > self.dirty_buckets.len() {
            return Err(CudaCppError::message(format!(
                "Ranger dirty stacked dirty_count {} exceeds dirty bucket buffer length {}",
                self.dirty_count,
                self.dirty_buckets.len()
            )));
        }
        Ok(len)
    }
}

pub fn ranger_update_host(device: i32, params: RangerUpdateParams, state: RangerStateMut<'_>) -> Result<()> {
    if params.sgd_momentum.is_some() {
        return Err(CudaCppError::message("SGD is not supported by the Ranger host update"));
    }
    if params.norm_loss_strength != 0.0 {
        return Err(CudaCppError::message("Norm loss is supported by device SFNN updates only"));
    }
    params.validate()?;
    let len = state.validate()?;
    let scale = params.radam.step_scale()?;
    let do_lookahead = params.should_lookahead()?;

    // SAFETY: all mutable slices are validated to have `len` elements and valid pointers.
    check(unsafe {
        ffi::bulletou_cuda_cpp_ranger_update_host(
            device,
            len,
            params.radam.gradient_factor,
            params.radam.learning_rate,
            scale.step_size,
            i32::from(scale.use_denom),
            params.radam.decay,
            params.radam.beta1,
            params.radam.beta2,
            params.radam.epsilon,
            params.radam.min_weight,
            params.radam.max_weight,
            i32::from(do_lookahead),
            params.lookahead_alpha,
            i32::from(params.clip_after_lookahead),
            state.gradients.as_mut_ptr(),
            state.weights.as_mut_ptr(),
            state.momentum.as_mut_ptr(),
            state.velocity.as_mut_ptr(),
            state.slow_params.as_mut_ptr(),
        )
    })
}

pub fn ranger_update_device(ctx: &Context, params: RangerUpdateParams, state: RangerDeviceStateMut<'_>) -> Result<()> {
    ranger_update_device_with_half_moments(ctx, params, state, None)
}

fn ranger_update_device_with_half_moments(ctx: &Context, params: RangerUpdateParams,
    state: RangerDeviceStateMut<'_>, half: Option<&FtHalfMoments>) -> Result<()> {
    ranger_update_device_with_half_moments_mode(ctx, params, state, half, false)
}

fn ranger_update_device_with_half_moments_mode(ctx: &Context, params: RangerUpdateParams,
    state: RangerDeviceStateMut<'_>, half: Option<&FtHalfMoments>, adamw: bool) -> Result<()> {
    ranger_update_with_gradient_policy(ctx, params, state, half, adamw, false, None)
}

fn ranger_update_with_gradient_policy(ctx: &Context, params: RangerUpdateParams,
    state: RangerDeviceStateMut<'_>, half: Option<&FtHalfMoments>, adamw: bool,
    overwrite_gradients: bool, row_norm: Option<(&F32Buffer, usize, f32)>) -> Result<()> {
    params.validate()?;
    if adamw && (params.sgd_momentum.is_some() || params.tatara_sgd || params.norm_loss_strength != 0.0) {
        return Err(CudaCppError::message("AdamW is incompatible with SGD and norm loss"));
    }
    let len = if half.is_some() && params.sgd_momentum.is_none() && !params.tatara_sgd {
        let len = state.gradients.len();
        expect_len("RAdam weights", len, state.weights.len())?;
        expect_len("RAdam slow params", len, state.slow_params.len())?;
        if !(state.momentum.is_empty() && state.velocity.is_empty()) {
            expect_len("RAdam momentum", len, state.momentum.len())?;
            expect_len("RAdam velocity", len, state.velocity.len())?;
        }
        len
    } else { state.validate()? };
    if let Some(momentum) = params.sgd_momentum.filter(|_| !params.tatara_sgd) {
        if params.norm_loss_strength != 0.0 {
            return Err(CudaCppError::message("SGD does not support norm loss"));
        }
        return check(unsafe { ffi::bulletou_cuda_cpp_sgd_momentum_update_device(ctx.as_ptr(), len,
            params.radam.gradient_factor, params.radam.learning_rate, params.radam.decay, momentum,
            params.radam.min_weight, params.radam.max_weight, state.gradients.as_ptr(),
            state.weights.as_ptr(), state.momentum.as_ptr(), state.velocity.as_ptr(),
            half.map_or(std::ptr::null_mut(), |h| h.raw.as_ptr())) });
    }
    let (scale, epsilon, decay) = if adamw {
        params.radam.adamw_kernel_params()?
    } else { (params.update_scale()?, params.radam.epsilon, params.kernel_decay()) };
    let do_lookahead = !adamw && params.should_lookahead()?;

    // SAFETY: backend validates device ownership and lengths.
    check(unsafe {
        ffi::bulletou_cuda_cpp_ranger_update_device(
            ctx.as_ptr(),
            params.norm_loss_rate(),
            i32::from(params.norm_loss_before),
            len,
            params.radam.gradient_factor,
            params.radam.learning_rate,
            scale.step_size,
            i32::from(scale.use_denom),
            decay,
            params.kernel_beta1(),
            params.kernel_beta2(),
            epsilon,
            params.radam.min_weight,
            params.radam.max_weight,
            i32::from(do_lookahead),
            params.lookahead_alpha,
            i32::from(params.clip_after_lookahead),
            state.gradients.as_ptr(),
            state.weights.as_ptr(),
            state.momentum.as_ptr(),
            state.velocity.as_ptr(),
            state.slow_params.as_ptr(),
            half.map_or(std::ptr::null_mut(), |s| s.raw.as_ptr()),
            i32::from(overwrite_gradients),
            row_norm.map_or(std::ptr::null_mut(), |(scratch,_,_)| scratch.as_ptr()),
            row_norm.map_or(0, |(_,width,_)| width),
            row_norm.map_or(0.0, |(_,_,rate)| rate),
        )
    })
}

fn ranger_update_device_range(ctx: &Context, params: RangerUpdateParams,
    state: RangerDeviceStateMut<'_>, half: Option<&FtHalfMoments>, adamw: bool,
    offset: usize, count: usize) -> Result<()> {
    ranger_update_device_range_norm(ctx, params, state, half, adamw, offset, count, 0, 0, None, None, None, false, None)
}

#[repr(C)]
pub(crate) struct FtWindowUpdate {
    keep1: f32, gain1: f32, keep2: f32, prior: f32, gradient: f32, rate: f32, decay: f32,
}

struct FtNextPack<'a> {
    cache: &'a F32Buffer,
    partial: &'a F32Buffer,
    float_bits: i32,
    partner_start: usize,
    shared_rows: usize,
}

fn ranger_update_device_range_norm(ctx: &Context, params: RangerUpdateParams,
    state: RangerDeviceStateMut<'_>, half: Option<&FtHalfMoments>, adamw: bool,
    offset: usize, count: usize, norm_stride: usize, norm_width: usize, live_moments: Option<&I32Buffer>,
    active: Option<(&I32Buffer, usize)>, window: Option<(&FtWindowUpdate, &F32Buffer)>, retain_grad: bool,
    pack: Option<FtNextPack<'_>>) -> Result<()> {
    params.validate()?;
    if params.norm_loss_strength != 0.0 {
        return Err(CudaCppError::message("per-range FT learning rates do not support norm loss"));
    }
    if adamw && (params.sgd_momentum.is_some() || params.tatara_sgd) {
        return Err(CudaCppError::message("AdamW is incompatible with SGD"));
    }
    let total = state.gradients.len();
    expect_len("range weights", total, state.weights.len())?;
    expect_len("range slow params", total, state.slow_params.len())?;
    if half.is_none() || params.sgd_momentum.is_some() && !params.tatara_sgd {
        expect_len("range momentum", total, state.momentum.len())?;
        expect_len("range velocity", total, state.velocity.len())?;
    }
    if offset > total || count > total - offset {
        return Err(CudaCppError::message("invalid FT optimizer range"));
    }
    let sgd = params.sgd_momentum.is_some() && !params.tatara_sgd;
    let (scale, epsilon, decay) = if adamw { params.radam.adamw_kernel_params()? }
        else { (params.update_scale()?, params.radam.epsilon, params.kernel_decay()) };
    check(unsafe { ffi::bulletou_cuda_cpp_ranger_update_range_device(ctx.as_ptr(), total, offset, count,
        0.0, i32::from(params.norm_loss_before), params.radam.gradient_factor, params.radam.learning_rate,
        scale.step_size, i32::from(scale.use_denom), decay,
        if sgd { params.sgd_momentum.unwrap() } else { params.kernel_beta1() }, params.kernel_beta2(), epsilon,
        params.radam.min_weight, params.radam.max_weight,
        i32::from(!adamw && !sgd && params.should_lookahead()?), params.lookahead_alpha,
        i32::from(params.clip_after_lookahead), i32::from(sgd), state.gradients.as_ptr(),
        state.weights.as_ptr(), state.momentum.as_ptr(), state.velocity.as_ptr(), state.slow_params.as_ptr(),
        half.map_or(std::ptr::null_mut(), |h| h.raw.as_ptr()), norm_stride, norm_width,
        live_moments.map_or(std::ptr::null_mut(), I32Buffer::as_ptr),
        active.map_or(std::ptr::null_mut(), |(rows, _)| rows.as_ptr()), active.map_or(0, |(_, start)| start),
        window.map_or(std::ptr::null(), |(w,_)| w),
        window.map_or(std::ptr::null_mut(), |(_,p)| p.as_ptr()), i32::from(retain_grad),
        pack.as_ref().map_or(std::ptr::null_mut(), |p| p.cache.as_ptr()),
        pack.as_ref().map_or(std::ptr::null_mut(), |p| p.partial.as_ptr()),
        pack.as_ref().map_or(0, |p| p.partner_start), pack.as_ref().map_or(0, |p| p.shared_rows),
        pack.as_ref().map_or(0, |p| p.float_bits)) })
}

pub fn ranger_update_stacked_dirty_device(
    ctx: &Context,
    params: RangerUpdateParams,
    state: RangerStackedDirtyDeviceStateMut<'_>,
) -> Result<()> {
    if params.sgd_momentum.is_some() {
        return Err(CudaCppError::message("SGD is not supported by dirty bucket updates"));
    }
    params.validate()?;
    let len = state.validate()?;
    if state.dirty_count == 0 || len == 0 {
        return Ok(());
    }
    let scale = params.radam.step_scale()?;
    let do_lookahead = params.should_lookahead()?;

    // SAFETY: backend validates device ownership, lengths, and dirty bucket buffer length.
    check(unsafe {
        ffi::bulletou_cuda_cpp_ranger_update_stacked_dirty_device(
            ctx.as_ptr(),
            params.norm_loss_rate(),
            i32::from(params.norm_loss_before),
            len,
            state.stride,
            state.dirty_count,
            params.radam.gradient_factor,
            params.radam.learning_rate,
            scale.step_size,
            i32::from(scale.use_denom),
            params.radam.decay,
            params.radam.beta1,
            params.radam.beta2,
            params.radam.epsilon,
            params.radam.min_weight,
            params.radam.max_weight,
            i32::from(do_lookahead),
            params.lookahead_alpha,
            i32::from(params.clip_after_lookahead),
            state.dirty_buckets.as_ptr(),
            state.gradients.as_ptr(),
            state.weights.as_ptr(),
            state.momentum.as_ptr(),
            state.velocity.as_ptr(),
            state.slow_params.as_ptr(),
        )
    })
}

fn check(code: i32) -> Result<()> {
    if code == 0 { Ok(()) } else { Err(CudaCppError::from_last_error(code)) }
}

mod experimental_l1_center;
mod l1_center;
mod ft_saturation_guard;
mod experimental_recycle;
mod experimental_l1_project;
mod experimental_output_center;
mod ffi {
    use super::c_char;

    #[repr(C)]
    pub struct BulletOuCudaCppContext {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct BulletOuCudaCppF32Buffer {
        _private: [u8; 0],
    }
    #[repr(C)]
    pub struct BulletOuCudaCppHalfMoments {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct BulletOuCudaCppI32Buffer {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct BulletOuCudaCppPinnedF32Buffer {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct BulletOuCudaCppPinnedI32Buffer {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct BulletOuCudaCppEvent {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct BulletOuCudaCppGraphExec {
        _private: [u8; 0],
    }

    unsafe extern "C" {
        pub fn bulletou_sfnn_ft8_exact_validation(ctx: *mut BulletOuCudaCppContext,
            stm: *mut BulletOuCudaCppI32Buffer, nstm: *mut BulletOuCudaCppI32Buffer, buckets: *mut BulletOuCudaCppI32Buffer,
            l0w: *mut BulletOuCudaCppI32Buffer, l0b: *mut BulletOuCudaCppI32Buffer,
            l1w: *mut BulletOuCudaCppI32Buffer, l1b: *mut BulletOuCudaCppI32Buffer,
            l2w: *mut BulletOuCudaCppI32Buffer, l2b: *mut BulletOuCudaCppI32Buffer,
            l3w: *mut BulletOuCudaCppI32Buffer, l3b: *mut BulletOuCudaCppI32Buffer,
            ft_out: *mut BulletOuCudaCppI32Buffer, l1_out: *mut BulletOuCudaCppI32Buffer,
            l2_out: *mut BulletOuCudaCppI32Buffer, raw_out: *mut BulletOuCudaCppI32Buffer,
            saturation: *mut BulletOuCudaCppI32Buffer, saturation_counts: *mut BulletOuCudaCppI32Buffer,
            dense_counts: *mut BulletOuCudaCppI32Buffer,
            batch: usize, active: usize, inputs: usize, ft: usize, hidden: usize, l2: usize,
            stacks: usize, l1pad: usize, l2pad: usize, l3pad: usize, skip: i32) -> i32;
        pub fn bulletou_cuda_cpp_sgd_momentum_update_device(ctx: *mut BulletOuCudaCppContext,
            len: usize, gradient_factor: f32, learning_rate: f32, decay: f32, beta: f32,
            min_weight: f32, max_weight: f32, gradients: *mut BulletOuCudaCppF32Buffer,
            weights: *mut BulletOuCudaCppF32Buffer, momentum: *mut BulletOuCudaCppF32Buffer,
            remainder: *mut BulletOuCudaCppF32Buffer,
            half_moments: *mut BulletOuCudaCppHalfMoments) -> i32;
        #[cfg(test)]
        #[cfg(test)]
        pub fn bulletou_test_sfnn_half_grad_gather(ctx: *mut BulletOuCudaCppContext,
            pre: *mut BulletOuCudaCppF32Buffer, positions: *mut BulletOuCudaCppI32Buffer,
            offsets: *mut BulletOuCudaCppI32Buffer, out: *mut BulletOuCudaCppF32Buffer,
            batch: usize, features: usize, ft: usize, occurrences: usize, vector_width: i32) -> i32;
        #[cfg(test)]
        pub fn bulletou_test_sfnn_half_grad(ctx: *mut BulletOuCudaCppContext,
            stm: *mut BulletOuCudaCppF32Buffer, nstm: *mut BulletOuCudaCppF32Buffer,
            combined: *mut BulletOuCudaCppF32Buffer, out_stm: *mut BulletOuCudaCppF32Buffer,
            out_nstm: *mut BulletOuCudaCppF32Buffer, bias: *mut BulletOuCudaCppF32Buffer,
            batch: usize, ft: usize, fused: i32) -> i32;
        pub fn bulletou_factor_axis_update_device(ctx: *mut BulletOuCudaCppContext, len: usize, stride: usize,
            king_end: usize, hand_end: usize, pair_end: usize, king_alpha: f32, hand_alpha: f32,
            pair_alpha: f32, progress_alpha: f32, confidence: *mut BulletOuCudaCppF32Buffer,
            gradient_factor: f32, lr: f32, decay: f32, beta1: f32, beta2: f32, epsilon: f32,
            step_size: f32, use_denom: i32, sgd: i32, min_weight: f32, max_weight: f32,
            norm_rate: f32, norm_before: i32, do_lookahead: i32, lookahead_alpha: f32, clip_after: i32,
            gradients: *mut BulletOuCudaCppF32Buffer, weights: *mut BulletOuCudaCppF32Buffer,
            momentum: *mut BulletOuCudaCppF32Buffer, velocity: *mut BulletOuCudaCppF32Buffer,
            slow: *mut BulletOuCudaCppF32Buffer) -> i32;
        pub fn bulletou_cuda_cpp_context_set_sfnn_ft_fp16(ctx: *mut BulletOuCudaCppContext, enabled: i32) -> i32;
        pub fn bulletou_cuda_cpp_context_set_sfnn_ft_fp16_grad(ctx: *mut BulletOuCudaCppContext, enabled: i32) -> i32;
        pub fn bulletou_cuda_cpp_context_set_sfnn_ft_fp16_act(ctx: *mut BulletOuCudaCppContext, enabled: i32) -> i32;
        pub fn bulletou_cuda_cpp_context_release_sfnn_ft_fp16_scratch(ctx: *mut BulletOuCudaCppContext,
            weights: i32, gradients: i32, activations: i32) -> i32;
        pub fn bulletou_cuda_cpp_context_take_ft_half_grad_counts(ctx: *mut BulletOuCudaCppContext, out: *mut u64) -> i32;
        #[cfg(test)]
        pub fn bulletou_test_qat_ft_lattice(ctx: *mut BulletOuCudaCppContext,
            values: *mut BulletOuCudaCppF32Buffer, n: usize, fast: i32) -> i32;
        #[cfg(test)]
        pub fn bulletou_test_dense_qat_exact_ft(ctx: *mut BulletOuCudaCppContext,
            stm: *mut BulletOuCudaCppI32Buffer, nstm: *mut BulletOuCudaCppI32Buffer,
            weights: *mut BulletOuCudaCppF32Buffer, bias: *mut BulletOuCudaCppF32Buffer,
            output: *mut BulletOuCudaCppF32Buffer, packed: *mut BulletOuCudaCppI32Buffer,
            batch: usize, active: usize, inputs: usize, width: usize) -> i32;
        #[cfg(test)]
        pub fn bulletou_test_qat_packed_l1(ctx: *mut BulletOuCudaCppContext,
            input: *mut BulletOuCudaCppF32Buffer, weights: *mut BulletOuCudaCppF32Buffer,
            bias: *mut BulletOuCudaCppI32Buffer, buckets: *mut BulletOuCudaCppI32Buffer,
            output: *mut BulletOuCudaCppF32Buffer, raw: *mut BulletOuCudaCppI32Buffer,
            batch: usize, inputs: usize, outputs: usize, stacks: usize, packed: i32) -> i32;
        #[cfg(test)]
        pub fn bulletou_test_l1_to_ft_half_gradient(ctx: *mut BulletOuCudaCppContext,
            dy: *mut BulletOuCudaCppF32Buffer, weights: *mut BulletOuCudaCppF32Buffer,
            buckets: *mut BulletOuCudaCppI32Buffer, activations: *mut BulletOuCudaCppF32Buffer,
            result: *mut BulletOuCudaCppF32Buffer, bias: *mut BulletOuCudaCppF32Buffer,
            batch: usize, width: usize, stacks: usize, fused: i32) -> i32;
        #[cfg(test)]
        pub fn bulletou_test_dense_l1_16(ctx: *mut BulletOuCudaCppContext,
            input: *mut BulletOuCudaCppF32Buffer, weights: *mut BulletOuCudaCppF32Buffer,
            bias: *mut BulletOuCudaCppF32Buffer, buckets: *mut BulletOuCudaCppI32Buffer,
            output: *mut BulletOuCudaCppF32Buffer, batch: usize, input_dim: usize, stacks: usize, optimized: i32) -> i32;
        #[cfg(test)]
        pub fn bulletou_test_sfnn_ft_sort(ctx: *mut BulletOuCudaCppContext,
            stm: *mut BulletOuCudaCppI32Buffer, nstm: *mut BulletOuCudaCppI32Buffer,
            weights: *mut BulletOuCudaCppF32Buffer, bias: *mut BulletOuCudaCppF32Buffer,
            a: *mut BulletOuCudaCppF32Buffer, b: *mut BulletOuCudaCppF32Buffer,
            combined: *mut BulletOuCudaCppF32Buffer, counts: *mut BulletOuCudaCppI32Buffer,
            order: *mut BulletOuCudaCppI32Buffer, batch: usize, active: usize,
            input: usize, ft: usize, sorted: i32) -> i32;
        #[cfg(test)]
        pub fn bulletou_test_sfnn_ft_gather(ctx: *mut BulletOuCudaCppContext,
            pre: *mut BulletOuCudaCppF32Buffer, positions: *mut BulletOuCudaCppI32Buffer,
            offsets: *mut BulletOuCudaCppI32Buffer, gradients: *mut BulletOuCudaCppF32Buffer,
            features: usize, ft: usize, tiled: i32, add: i32) -> i32;
        #[cfg(test)]
        pub fn bulletou_experiment_mean_penalty_test(ctx: *mut BulletOuCudaCppContext,
            z: *mut BulletOuCudaCppF32Buffer, buckets: *mut BulletOuCudaCppI32Buffer,
            weights: *mut BulletOuCudaCppF32Buffer,
            grad: *mut BulletOuCudaCppF32Buffer, batch: usize, hidden: usize, stride: usize,
            stacks: usize, strength: f32) -> i32;
        pub fn bulletou_experiment_center_affine(ctx: *mut BulletOuCudaCppContext,
            w: *mut BulletOuCudaCppF32Buffer, b: *mut BulletOuCudaCppF32Buffer,
            sw: *mut BulletOuCudaCppF32Buffer, sb: *mut BulletOuCudaCppF32Buffer,
            gw: *mut BulletOuCudaCppF32Buffer, gb: *mut BulletOuCudaCppF32Buffer,
            c: *mut BulletOuCudaCppF32Buffer, rows: usize, cols: usize, before: i32) -> i32;
        pub fn bulletou_experiment_column_mean(ctx: *mut BulletOuCudaCppContext,
            input: *mut BulletOuCudaCppF32Buffer, scratch: *mut BulletOuCudaCppF32Buffer,
            rows: usize, cols: usize) -> i32;
        #[cfg(test)]
        pub fn bulletou_center_mean_reference(ctx: *mut BulletOuCudaCppContext,
            input: *mut BulletOuCudaCppF32Buffer, scratch: *mut BulletOuCudaCppF32Buffer,
            rows: usize, cols: usize) -> i32;
        pub fn bulletou_center_scale(ctx:*mut BulletOuCudaCppContext,src:*mut BulletOuCudaCppF32Buffer,
            dst:*mut BulletOuCudaCppF32Buffer,n:usize,scale:f32)->i32;
        pub fn bulletou_bind_ft_saturation_guard(ctx: *mut BulletOuCudaCppContext,
            weights: *mut BulletOuCudaCppF32Buffer, counts: *mut BulletOuCudaCppI32Buffer,
            streaks: *mut BulletOuCudaCppI32Buffer,batch:usize,ft:usize,strength:f32,rate:f32,patience:i32)->i32;
        pub fn bulletou_ft_saturation_guard(ctx: *mut BulletOuCudaCppContext,
            a: *mut BulletOuCudaCppF32Buffer, b: *mut BulletOuCudaCppF32Buffer, weights: *mut BulletOuCudaCppF32Buffer,
            ai: *mut BulletOuCudaCppI32Buffer, bi: *mut BulletOuCudaCppI32Buffer,
            counts: *mut BulletOuCudaCppI32Buffer, streaks: *mut BulletOuCudaCppI32Buffer,
            gw: *mut BulletOuCudaCppF32Buffer, gb: *mut BulletOuCudaCppF32Buffer,
            batch: usize, ft: usize, active: usize, inputs: usize, ft_alpha: f32,
            strength: f32, rate: f32, patience: i32) -> i32;
        pub fn bulletou_clip_effective_l1_axis(ctx:*mut BulletOuCudaCppContext,
            w:*mut BulletOuCudaCppF32Buffer,slow:*mut BulletOuCudaCppF32Buffer,
            shared:*mut BulletOuCudaCppF32Buffer,shared_slow:*mut BulletOuCudaCppF32Buffer,
            axis:*mut BulletOuCudaCppF32Buffer,axis_slow:*mut BulletOuCudaCppF32Buffer,remainder:*mut BulletOuCudaCppF32Buffer,
            cols:usize,outputs:usize,stacks:usize,king_dim:usize,hand_dim:usize,
            king:i32,hand:i32,progress:i32,kh:i32,kp:i32,hp:i32,
            shared_alpha:f32,king_alpha:f32,hand_alpha:f32,progress_alpha:f32,pair_alpha:f32)->i32;
        pub fn bulletou_clip_effective_l1_axis_sgd(ctx:*mut BulletOuCudaCppContext,
            w:*mut BulletOuCudaCppF32Buffer,slow:*mut BulletOuCudaCppF32Buffer,rem:*mut BulletOuCudaCppF32Buffer,
            shared:*mut BulletOuCudaCppF32Buffer,shared_slow:*mut BulletOuCudaCppF32Buffer,shared_rem:*mut BulletOuCudaCppF32Buffer,
            axis:*mut BulletOuCudaCppF32Buffer,axis_slow:*mut BulletOuCudaCppF32Buffer,axis_rem:*mut BulletOuCudaCppF32Buffer,
            cols:usize,outputs:usize,stacks:usize,king_dim:usize,hand_dim:usize,
            king:i32,hand:i32,progress:i32,kh:i32,kp:i32,hp:i32,
            shared_alpha:f32,king_alpha:f32,hand_alpha:f32,progress_alpha:f32,pair_alpha:f32)->i32;
        pub fn bulletou_clip_effective_l1(ctx:*mut BulletOuCudaCppContext,
            w:*mut BulletOuCudaCppF32Buffer,slow:*mut BulletOuCudaCppF32Buffer,
            shared:*mut BulletOuCudaCppF32Buffer,shared_slow:*mut BulletOuCudaCppF32Buffer,remainder:*mut BulletOuCudaCppF32Buffer,
            cols:usize,outputs:usize,alpha:f32)->i32;
        #[cfg(test)]
        pub fn bulletou_center_affine_layout(ctx:*mut BulletOuCudaCppContext,
            w:*mut BulletOuCudaCppF32Buffer,b:*mut BulletOuCudaCppF32Buffer,
            sw:*mut BulletOuCudaCppF32Buffer,sb:*mut BulletOuCudaCppF32Buffer,
            gw:*mut BulletOuCudaCppF32Buffer,gb:*mut BulletOuCudaCppF32Buffer,
            c:*mut BulletOuCudaCppF32Buffer,rows:usize,cols:usize,before:i32,column_major:i32)->i32;
        pub fn bulletou_center_l1_groups(ctx:*mut BulletOuCudaCppContext,
            w:*mut BulletOuCudaCppF32Buffer,b:*mut BulletOuCudaCppF32Buffer,sw:*mut BulletOuCudaCppF32Buffer,sb:*mut BulletOuCudaCppF32Buffer,
            gw:*mut BulletOuCudaCppF32Buffer,gb:*mut BulletOuCudaCppF32Buffer,
            fw:*mut BulletOuCudaCppF32Buffer,fb:*mut BulletOuCudaCppF32Buffer,fsw:*mut BulletOuCudaCppF32Buffer,fsb:*mut BulletOuCudaCppF32Buffer,
            fgw:*mut BulletOuCudaCppF32Buffer,fgb:*mut BulletOuCudaCppF32Buffer,
            c:*mut BulletOuCudaCppF32Buffer,cols:usize,before:i32)->i32;
        pub fn bulletou_experiment_bucket_mean(ctx:*mut BulletOuCudaCppContext,input:*mut BulletOuCudaCppF32Buffer,buckets:*mut BulletOuCudaCppI32Buffer,scratch:*mut BulletOuCudaCppF32Buffer,n:usize,d:usize,stacks:usize)->i32;
        pub fn bulletou_experiment_bucket_centers(ctx:*mut BulletOuCudaCppContext,sums:*mut BulletOuCudaCppF32Buffer,centers:*mut BulletOuCudaCppF32Buffer,d:usize,stacks:usize)->i32;
        pub fn bulletou_experiment_center_affine_bucket(ctx:*mut BulletOuCudaCppContext,w:*mut BulletOuCudaCppF32Buffer,b:*mut BulletOuCudaCppF32Buffer,sw:*mut BulletOuCudaCppF32Buffer,sb:*mut BulletOuCudaCppF32Buffer,gw:*mut BulletOuCudaCppF32Buffer,gb:*mut BulletOuCudaCppF32Buffer,c:*mut BulletOuCudaCppF32Buffer,rows:usize,cols:usize,group_rows:usize,before:i32)->i32;
        pub fn bulletou_cuda_cpp_sfnn_validation_stats(
            ctx: *mut BulletOuCudaCppContext,
            stm: *mut BulletOuCudaCppF32Buffer, nstm: *mut BulletOuCudaCppF32Buffer,
            l2_input: *mut BulletOuCudaCppF32Buffer, l2: *mut BulletOuCudaCppF32Buffer,
            output: *mut BulletOuCudaCppF32Buffer, partials: *mut BulletOuCudaCppF32Buffer,
            batch: usize, ft: usize, hidden: usize, l2_size: usize,
        ) -> i32;
        pub fn bulletou_cuda_cpp_sfnn_unit_stats(
            ctx: *mut BulletOuCudaCppContext,
            stm: *mut BulletOuCudaCppF32Buffer, nstm: *mut BulletOuCudaCppF32Buffer,
            input: *mut BulletOuCudaCppF32Buffer, l2: *mut BulletOuCudaCppF32Buffer,
            buckets: *mut BulletOuCudaCppI32Buffer, counts: *mut BulletOuCudaCppI32Buffer,
            batch: usize, ft: usize, hidden: usize, width: usize, stacks: usize,
        ) -> i32;
        pub fn bulletou_cuda_cpp_last_error(out: *mut c_char, out_len: usize) -> i32;
        pub fn bulletou_cuda_cpp_device_name(device: i32, out: *mut c_char, out_len: usize) -> i32;
        pub fn bulletou_cuda_cpp_context_create(device: i32, out: *mut *mut BulletOuCudaCppContext) -> i32;
        pub fn bulletou_cuda_cpp_context_destroy(ctx: *mut BulletOuCudaCppContext) -> i32;
        pub fn bulletou_cuda_cpp_context_synchronize(ctx: *mut BulletOuCudaCppContext) -> i32;
        pub fn bulletou_cuda_cpp_event_create(
            ctx: *mut BulletOuCudaCppContext,
            out: *mut *mut BulletOuCudaCppEvent,
        ) -> i32;
        pub fn bulletou_cuda_cpp_event_destroy(event: *mut BulletOuCudaCppEvent) -> i32;
        pub fn bulletou_cuda_cpp_event_record(
            ctx: *mut BulletOuCudaCppContext,
            event: *mut BulletOuCudaCppEvent,
        ) -> i32;
        pub fn bulletou_cuda_cpp_event_wait(ctx: *mut BulletOuCudaCppContext, event: *mut BulletOuCudaCppEvent) -> i32;
        pub fn bulletou_cuda_cpp_event_synchronize(event: *mut BulletOuCudaCppEvent) -> i32;
        pub fn bulletou_cuda_cpp_event_elapsed_ms(
            start: *mut BulletOuCudaCppEvent,
            stop: *mut BulletOuCudaCppEvent,
            out_ms: *mut f32,
        ) -> i32;
        pub fn bulletou_cuda_cpp_graph_begin_capture(ctx: *mut BulletOuCudaCppContext) -> i32;
        pub fn bulletou_cuda_cpp_graph_end_capture(
            ctx: *mut BulletOuCudaCppContext,
            out: *mut *mut BulletOuCudaCppGraphExec,
        ) -> i32;
        pub fn bulletou_cuda_cpp_graph_destroy(graph: *mut BulletOuCudaCppGraphExec) -> i32;
        pub fn bulletou_cuda_cpp_graph_launch(
            ctx: *mut BulletOuCudaCppContext,
            graph: *mut BulletOuCudaCppGraphExec,
        ) -> i32;
        pub fn bulletou_cuda_cpp_f32_buffer_create(
            ctx: *mut BulletOuCudaCppContext,
            len: usize,
            out: *mut *mut BulletOuCudaCppF32Buffer,
        ) -> i32;
        pub fn bulletou_cuda_cpp_f32_buffer_destroy(buffer: *mut BulletOuCudaCppF32Buffer) -> i32;
        pub fn bulletou_cuda_cpp_i32_buffer_create(
            ctx: *mut BulletOuCudaCppContext,
            len: usize,
            out: *mut *mut BulletOuCudaCppI32Buffer,
        ) -> i32;
        pub fn bulletou_cuda_cpp_i32_buffer_destroy(buffer: *mut BulletOuCudaCppI32Buffer) -> i32;
        pub fn bulletou_cuda_cpp_pinned_f32_buffer_create(
            ctx: *mut BulletOuCudaCppContext,
            len: usize,
            out: *mut *mut BulletOuCudaCppPinnedF32Buffer,
        ) -> i32;
        pub fn bulletou_cuda_cpp_pinned_f32_buffer_destroy(buffer: *mut BulletOuCudaCppPinnedF32Buffer) -> i32;
        pub fn bulletou_cuda_cpp_pinned_i32_buffer_create(
            ctx: *mut BulletOuCudaCppContext,
            len: usize,
            out: *mut *mut BulletOuCudaCppPinnedI32Buffer,
        ) -> i32;
        pub fn bulletou_cuda_cpp_pinned_bytes(buffer: *mut BulletOuCudaCppPinnedI32Buffer) -> *mut u8;
        pub fn bulletou_cuda_cpp_pinned_i32_buffer_destroy(buffer: *mut BulletOuCudaCppPinnedI32Buffer) -> i32;
        pub fn bulletou_cuda_cpp_i32_upload(
            ctx: *mut BulletOuCudaCppContext,
            dst: *mut BulletOuCudaCppI32Buffer,
            src: *const i32,
            len: usize,
        ) -> i32;
        pub fn bulletou_cuda_cpp_i32_upload_staged(
            ctx: *mut BulletOuCudaCppContext,
            dst: *mut BulletOuCudaCppI32Buffer,
            staging: *mut BulletOuCudaCppPinnedI32Buffer,
            src: *const i32,
            len: usize,
        ) -> i32;
        pub fn bulletou_cuda_cpp_i32_download(
            ctx: *mut BulletOuCudaCppContext,
            src: *mut BulletOuCudaCppI32Buffer,
            dst: *mut i32,
            len: usize,
        ) -> i32;
        pub fn bulletou_cuda_cpp_i32_copy_device(
            ctx: *mut BulletOuCudaCppContext,
            dst: *mut BulletOuCudaCppI32Buffer,
            src: *mut BulletOuCudaCppI32Buffer,
            len: usize,
        ) -> i32;
        pub fn bulletou_cuda_cpp_f32_upload(
            ctx: *mut BulletOuCudaCppContext,
            dst: *mut BulletOuCudaCppF32Buffer,
            src: *const f32,
            len: usize,
        ) -> i32;
        pub fn bulletou_cuda_cpp_f32_upload_staged(
            ctx: *mut BulletOuCudaCppContext,
            dst: *mut BulletOuCudaCppF32Buffer,
            staging: *mut BulletOuCudaCppPinnedF32Buffer,
            src: *const f32,
            len: usize,
        ) -> i32;
        pub fn bulletou_cuda_cpp_f32_download(
            ctx: *mut BulletOuCudaCppContext,
            src: *mut BulletOuCudaCppF32Buffer,
            dst: *mut f32,
            len: usize,
        ) -> i32;
        pub fn bulletou_cuda_cpp_f32_copy_device(
            ctx: *mut BulletOuCudaCppContext,
            dst: *mut BulletOuCudaCppF32Buffer,
            src: *mut BulletOuCudaCppF32Buffer,
            len: usize,
        ) -> i32;
        pub fn bulletou_cuda_cpp_f32_fill(
            ctx: *mut BulletOuCudaCppContext,
            dst: *mut BulletOuCudaCppF32Buffer,
            value: f32,
            len: usize,
        ) -> i32;
        pub fn bulletou_cuda_cpp_rebase_shared_device(
            ctx: *mut BulletOuCudaCppContext,
            base: *mut BulletOuCudaCppF32Buffer,
            base_slow: *mut BulletOuCudaCppF32Buffer,
            base_m: *mut BulletOuCudaCppF32Buffer,
            base_v: *mut BulletOuCudaCppF32Buffer,
            shared: *mut BulletOuCudaCppF32Buffer,
            shared_slow: *mut BulletOuCudaCppF32Buffer,
            shared_m: *mut BulletOuCudaCppF32Buffer,
            shared_v: *mut BulletOuCudaCppF32Buffer,
            gates: *mut BulletOuCudaCppF32Buffer,
            base_count: usize,
            shared_count: usize,
            shared_offset: usize,
            input_dim: usize,
            output_dim: usize,
            old_alpha: f32,
            new_alpha: f32,
        ) -> i32;
        pub fn bulletou_cuda_cpp_scale_axis_rows_f32_device(
            ctx: *mut BulletOuCudaCppContext,
            values: *mut BulletOuCudaCppF32Buffer,
            value_len: usize,
            row_scales: *mut BulletOuCudaCppF32Buffer,
            row_count: usize,
            row_len: usize,
        ) -> i32;
        pub fn bulletou_cuda_cpp_axpy_device(
            ctx: *mut BulletOuCudaCppContext,
            len: usize,
            a: f32,
            x: *mut BulletOuCudaCppF32Buffer,
            y: *mut BulletOuCudaCppF32Buffer,
            out: *mut BulletOuCudaCppF32Buffer,
        ) -> i32;
        pub fn bulletou_cuda_cpp_nnue_forward_device(
            ctx: *mut BulletOuCudaCppContext,
            input_size: usize,
            l1: usize,
            l2: usize,
            l3: usize,
            batch: usize,
            max_active: usize,
            stm_indices: *mut BulletOuCudaCppI32Buffer,
            nstm_indices: *mut BulletOuCudaCppI32Buffer,
            l0w: *mut BulletOuCudaCppF32Buffer,
            l0b: *mut BulletOuCudaCppF32Buffer,
            l1w: *mut BulletOuCudaCppF32Buffer,
            l1b: *mut BulletOuCudaCppF32Buffer,
            l2w: *mut BulletOuCudaCppF32Buffer,
            l2b: *mut BulletOuCudaCppF32Buffer,
            outw: *mut BulletOuCudaCppF32Buffer,
            outb: *mut BulletOuCudaCppF32Buffer,
            stm_l0: *mut BulletOuCudaCppF32Buffer,
            nstm_l0: *mut BulletOuCudaCppF32Buffer,
            combined: *mut BulletOuCudaCppF32Buffer,
            hidden1: *mut BulletOuCudaCppF32Buffer,
            hidden2: *mut BulletOuCudaCppF32Buffer,
            output: *mut BulletOuCudaCppF32Buffer,
        ) -> i32;
        pub fn bulletou_cuda_cpp_nnue_forward_host(
            device: i32,
            input_size: usize,
            l1: usize,
            l2: usize,
            l3: usize,
            batch: usize,
            max_active: usize,
            stm_indices: *const i32,
            nstm_indices: *const i32,
            l0w: *const f32,
            l0b: *const f32,
            l1w: *const f32,
            l1b: *const f32,
            l2w: *const f32,
            l2b: *const f32,
            outw: *const f32,
            outb: *const f32,
            output: *mut f32,
        ) -> i32;
        pub fn bulletou_cuda_cpp_scalar_loss_device_with_finalize(
            ctx: *mut BulletOuCudaCppContext,
            kind: i32,
            output_inv_scale: f32,
            loss_pow_exp: f32,
            unused_loss_param: f32,
            batch: usize,
            outputs: *mut BulletOuCudaCppF32Buffer,
            targets: *mut BulletOuCudaCppF32Buffer,
            entry_weights: *mut BulletOuCudaCppF32Buffer,
            per_sample: *mut BulletOuCudaCppF32Buffer,
            mean_output_gradients: *mut BulletOuCudaCppF32Buffer,
            weighted_sum: *mut BulletOuCudaCppF32Buffer,
            mean: *mut BulletOuCudaCppF32Buffer,
            finalize_loss: i32,
        ) -> i32;
        pub fn bulletou_cuda_cpp_scalar_loss_host(
            device: i32,
            kind: i32,
            output_inv_scale: f32,
            loss_pow_exp: f32,
            unused_loss_param: f32,
            batch: usize,
            outputs: *const f32,
            targets: *const f32,
            entry_weights: *const f32,
            per_sample: *mut f32,
            mean_output_gradients: *mut f32,
            weighted_sum: *mut f32,
            mean: *mut f32,
        ) -> i32;
        pub fn bulletou_cuda_cpp_kppt_forward_device(
            ctx: *mut BulletOuCudaCppContext,
            input_size: usize,
            batch: usize,
            max_active: usize,
            stm_indices: *mut BulletOuCudaCppI32Buffer,
            nstm_indices: *mut BulletOuCudaCppI32Buffer,
            table_w: *mut BulletOuCudaCppF32Buffer,
            table_b: *mut BulletOuCudaCppF32Buffer,
            outw: *mut BulletOuCudaCppF32Buffer,
            outb: *mut BulletOuCudaCppF32Buffer,
            stm_eval: *mut BulletOuCudaCppF32Buffer,
            nstm_eval: *mut BulletOuCudaCppF32Buffer,
            outputs: *mut BulletOuCudaCppF32Buffer,
        ) -> i32;
        pub fn bulletou_cuda_cpp_kppt_backward_device(
            ctx: *mut BulletOuCudaCppContext,
            input_size: usize,
            batch: usize,
            max_active: usize,
            stm_indices: *mut BulletOuCudaCppI32Buffer,
            nstm_indices: *mut BulletOuCudaCppI32Buffer,
            stm_eval: *mut BulletOuCudaCppF32Buffer,
            nstm_eval: *mut BulletOuCudaCppF32Buffer,
            outw: *mut BulletOuCudaCppF32Buffer,
            mean_output_gradients: *mut BulletOuCudaCppF32Buffer,
            table_w_gradients: *mut BulletOuCudaCppF32Buffer,
            table_b_gradients: *mut BulletOuCudaCppF32Buffer,
            outw_gradients: *mut BulletOuCudaCppF32Buffer,
            outb_gradients: *mut BulletOuCudaCppF32Buffer,
        ) -> i32;
        pub fn bulletou_cuda_cpp_nnue_backward_device(
            ctx: *mut BulletOuCudaCppContext,
            input_size: usize,
            l1: usize,
            l2: usize,
            l3: usize,
            batch: usize,
            max_active: usize,
            stm_indices: *mut BulletOuCudaCppI32Buffer,
            nstm_indices: *mut BulletOuCudaCppI32Buffer,
            combined: *mut BulletOuCudaCppF32Buffer,
            hidden1: *mut BulletOuCudaCppF32Buffer,
            hidden2: *mut BulletOuCudaCppF32Buffer,
            stm_l0: *mut BulletOuCudaCppF32Buffer,
            nstm_l0: *mut BulletOuCudaCppF32Buffer,
            l1w: *mut BulletOuCudaCppF32Buffer,
            l2w: *mut BulletOuCudaCppF32Buffer,
            outw: *mut BulletOuCudaCppF32Buffer,
            mean_output_gradients: *mut BulletOuCudaCppF32Buffer,
            hidden2_gradients: *mut BulletOuCudaCppF32Buffer,
            hidden1_gradients: *mut BulletOuCudaCppF32Buffer,
            combined_gradients: *mut BulletOuCudaCppF32Buffer,
            stm_l0_gradients: *mut BulletOuCudaCppF32Buffer,
            nstm_l0_gradients: *mut BulletOuCudaCppF32Buffer,
            l0w_gradients: *mut BulletOuCudaCppF32Buffer,
            l0b_gradients: *mut BulletOuCudaCppF32Buffer,
            l1w_gradients: *mut BulletOuCudaCppF32Buffer,
            l1b_gradients: *mut BulletOuCudaCppF32Buffer,
            l2w_gradients: *mut BulletOuCudaCppF32Buffer,
            l2b_gradients: *mut BulletOuCudaCppF32Buffer,
            outw_gradients: *mut BulletOuCudaCppF32Buffer,
            outb_gradients: *mut BulletOuCudaCppF32Buffer,
            zero_l0_gradients: i32,
        ) -> i32;
        pub fn bulletou_cuda_cpp_nnue_train_warmup_device(
            ctx: *mut BulletOuCudaCppContext,
            input_size: usize,
            l1: usize,
            l2: usize,
            l3: usize,
            batch: usize,
            max_active: usize,
            combined: *mut BulletOuCudaCppF32Buffer,
            hidden1: *mut BulletOuCudaCppF32Buffer,
            hidden2: *mut BulletOuCudaCppF32Buffer,
            l1w: *mut BulletOuCudaCppF32Buffer,
            l2w: *mut BulletOuCudaCppF32Buffer,
            outw: *mut BulletOuCudaCppF32Buffer,
            mean_output_gradients: *mut BulletOuCudaCppF32Buffer,
            hidden2_gradients: *mut BulletOuCudaCppF32Buffer,
            hidden1_gradients: *mut BulletOuCudaCppF32Buffer,
            combined_gradients: *mut BulletOuCudaCppF32Buffer,
            l1w_gradients: *mut BulletOuCudaCppF32Buffer,
            l1b_gradients: *mut BulletOuCudaCppF32Buffer,
            l2w_gradients: *mut BulletOuCudaCppF32Buffer,
            l2b_gradients: *mut BulletOuCudaCppF32Buffer,
            outw_gradients: *mut BulletOuCudaCppF32Buffer,
            outb_gradients: *mut BulletOuCudaCppF32Buffer,
        ) -> i32;
        pub fn bulletou_cuda_cpp_sfnn_forward_device(
            ctx: *mut BulletOuCudaCppContext,
            input_size: usize,
            ft_size: usize,
            l1_hidden: usize,
            l1_skip: i32,
            l2_size: usize,
            num_stacks: usize,
            l1_group_count: usize,
            l1_common_size: usize,
            l1_shard_size: usize,
            factorizer_king_axis_dim: usize,
            factorizer_hand_axis_dim: usize,
            batch: usize,
            max_active: usize,
            stm_indices: *mut BulletOuCudaCppI32Buffer,
            nstm_indices: *mut BulletOuCudaCppI32Buffer,
            buckets: *mut BulletOuCudaCppI32Buffer,
            l0w: *mut BulletOuCudaCppF32Buffer,
            folded_l0w: *mut BulletOuCudaCppF32Buffer,
            l0b: *mut BulletOuCudaCppF32Buffer,
            l1w: *mut BulletOuCudaCppF32Buffer,
            l1b: *mut BulletOuCudaCppF32Buffer,
            l1fw: *mut BulletOuCudaCppF32Buffer,
            l1fb: *mut BulletOuCudaCppF32Buffer,
            has_l1f: i32,
            l1axw: *mut BulletOuCudaCppF32Buffer,
            l1axb: *mut BulletOuCudaCppF32Buffer,
            has_l1ax: i32,
            l2w: *mut BulletOuCudaCppF32Buffer,
            l2b: *mut BulletOuCudaCppF32Buffer,
            l2fw: *mut BulletOuCudaCppF32Buffer,
            l2fb: *mut BulletOuCudaCppF32Buffer,
            has_l2f: i32,
            l2axw: *mut BulletOuCudaCppF32Buffer,
            l2axb: *mut BulletOuCudaCppF32Buffer,
            has_l2ax: i32,
            l3w: *mut BulletOuCudaCppF32Buffer,
            l3b: *mut BulletOuCudaCppF32Buffer,
            l3fw: *mut BulletOuCudaCppF32Buffer,
            l3fb: *mut BulletOuCudaCppF32Buffer,
            has_l3f: i32,
            l3axw: *mut BulletOuCudaCppF32Buffer,
            l3axb: *mut BulletOuCudaCppF32Buffer,
            has_l3ax: i32,
            use_king_axis: i32,
            use_hand_axis: i32,
            use_progress_axis: i32,
            use_king_hand_pair: i32,
            use_king_progress_pair: i32,
            use_hand_progress_pair: i32,
            ft_factorizer_alpha: f32,
            factorizer_shared_alpha: f32,
            factorizer_king_axis_alpha: f32,
            factorizer_hand_axis_alpha: f32,
            factorizer_progress_axis_alpha: f32,
            factorizer_pair_alpha: f32,
            residual_count_gates: *mut BulletOuCudaCppF32Buffer,
            factorizer_axis_confidences: *mut BulletOuCudaCppF32Buffer,
            stm_l0: *mut BulletOuCudaCppF32Buffer,
            nstm_l0: *mut BulletOuCudaCppF32Buffer,
            combined: *mut BulletOuCudaCppF32Buffer,
            l1: *mut BulletOuCudaCppF32Buffer,
            l2_input: *mut BulletOuCudaCppF32Buffer,
            l2: *mut BulletOuCudaCppF32Buffer,
            output: *mut BulletOuCudaCppF32Buffer,
            qat_l1w: *mut BulletOuCudaCppF32Buffer,
            qat_l1b: *mut BulletOuCudaCppF32Buffer,
            refresh_qat_l1: i32,
        ) -> i32;
        pub fn bulletou_cuda_cpp_sfnn_build_quantized_proxy_device(
            ctx: *mut BulletOuCudaCppContext,
            src_input_size: usize,
            dst_input_size: usize,
            virtual_rows: usize,
            ft_size: usize,
            l1_hidden: usize,
            l1_skip: i32,
            l2_size: usize,
            num_stacks: usize,
            l1_group_count: usize,
            l1_common_size: usize,
            l1_shard_size: usize,
            factorizer_king_axis_dim: usize,
            factorizer_hand_axis_dim: usize,
            src_l0w: *mut BulletOuCudaCppF32Buffer,
            src_l0b: *mut BulletOuCudaCppF32Buffer,
            src_l1w: *mut BulletOuCudaCppF32Buffer,
            src_l1b: *mut BulletOuCudaCppF32Buffer,
            src_l1fw: *mut BulletOuCudaCppF32Buffer,
            src_l1fb: *mut BulletOuCudaCppF32Buffer,
            has_l1f: i32,
            src_l1axw: *mut BulletOuCudaCppF32Buffer,
            src_l1axb: *mut BulletOuCudaCppF32Buffer,
            has_l1ax: i32,
            src_l2w: *mut BulletOuCudaCppF32Buffer,
            src_l2b: *mut BulletOuCudaCppF32Buffer,
            src_l2fw: *mut BulletOuCudaCppF32Buffer,
            src_l2fb: *mut BulletOuCudaCppF32Buffer,
            has_l2f: i32,
            src_l2axw: *mut BulletOuCudaCppF32Buffer,
            src_l2axb: *mut BulletOuCudaCppF32Buffer,
            has_l2ax: i32,
            src_l3w: *mut BulletOuCudaCppF32Buffer,
            src_l3b: *mut BulletOuCudaCppF32Buffer,
            src_l3fw: *mut BulletOuCudaCppF32Buffer,
            src_l3fb: *mut BulletOuCudaCppF32Buffer,
            has_l3f: i32,
            src_l3axw: *mut BulletOuCudaCppF32Buffer,
            src_l3axb: *mut BulletOuCudaCppF32Buffer,
            has_l3ax: i32,
            use_king_axis: i32,
            use_hand_axis: i32,
            use_progress_axis: i32,
            use_king_hand_pair: i32,
            use_king_progress_pair: i32,
            use_hand_progress_pair: i32,
            ft_factorizer_alpha: f32,
            factorizer_shared_alpha: f32,
            factorizer_king_axis_alpha: f32,
            factorizer_hand_axis_alpha: f32,
            factorizer_progress_axis_alpha: f32,
            factorizer_pair_alpha: f32,
            residual_count_gates: *mut BulletOuCudaCppF32Buffer,
            factorizer_axis_confidences: *mut BulletOuCudaCppF32Buffer,
            dst_l0w: *mut BulletOuCudaCppF32Buffer,
            dst_l0b: *mut BulletOuCudaCppF32Buffer,
            dst_l1w: *mut BulletOuCudaCppF32Buffer,
            dst_l1b: *mut BulletOuCudaCppF32Buffer,
            dst_l2w: *mut BulletOuCudaCppF32Buffer,
            dst_l2b: *mut BulletOuCudaCppF32Buffer,
            dst_l3w: *mut BulletOuCudaCppF32Buffer,
            dst_l3b: *mut BulletOuCudaCppF32Buffer,
            skip_ft_weights: i32,
        ) -> i32;
        pub fn bulletou_cuda_cpp_sfnn_backward_device(
            ctx: *mut BulletOuCudaCppContext,
            input_size: usize,
            ft_size: usize,
            l1_hidden: usize,
            l1_skip: i32,
            l2_size: usize,
            num_stacks: usize,
            l1_group_count: usize,
            l1_common_size: usize,
            l1_shard_size: usize,
            factorizer_king_axis_dim: usize,
            factorizer_hand_axis_dim: usize,
            batch: usize,
            max_active: usize,
            stm_indices: *mut BulletOuCudaCppI32Buffer,
            nstm_indices: *mut BulletOuCudaCppI32Buffer,
            buckets: *mut BulletOuCudaCppI32Buffer,
            stm_l0: *mut BulletOuCudaCppF32Buffer,
            nstm_l0: *mut BulletOuCudaCppF32Buffer,
            combined: *mut BulletOuCudaCppF32Buffer,
            l1: *mut BulletOuCudaCppF32Buffer,
            l2_input: *mut BulletOuCudaCppF32Buffer,
            l2: *mut BulletOuCudaCppF32Buffer,
            l1w: *mut BulletOuCudaCppF32Buffer,
            qat_l1w: *mut BulletOuCudaCppF32Buffer,
            l1fw: *mut BulletOuCudaCppF32Buffer,
            has_l1f: i32,
            l1axw: *mut BulletOuCudaCppF32Buffer,
            has_l1ax: i32,
            l2w: *mut BulletOuCudaCppF32Buffer,
            l2fw: *mut BulletOuCudaCppF32Buffer,
            has_l2f: i32,
            l2axw: *mut BulletOuCudaCppF32Buffer,
            has_l2ax: i32,
            l3w: *mut BulletOuCudaCppF32Buffer,
            l3fw: *mut BulletOuCudaCppF32Buffer,
            has_l3f: i32,
            l3axw: *mut BulletOuCudaCppF32Buffer,
            has_l3ax: i32,
            use_king_axis: i32,
            use_hand_axis: i32,
            use_progress_axis: i32,
            use_king_hand_pair: i32,
            use_king_progress_pair: i32,
            use_hand_progress_pair: i32,
            ft_factorizer_alpha: f32,
            factorizer_shared_alpha: f32,
            factorizer_king_axis_alpha: f32,
            factorizer_hand_axis_alpha: f32,
            factorizer_progress_axis_alpha: f32,
            factorizer_pair_alpha: f32,
            residual_count_gates: *mut BulletOuCudaCppF32Buffer,
            factorizer_axis_confidences: *mut BulletOuCudaCppF32Buffer,
            mean_output_gradients: *mut BulletOuCudaCppF32Buffer,
            l2_gradients: *mut BulletOuCudaCppF32Buffer,
            l1_gradients: *mut BulletOuCudaCppF32Buffer,
            l2_input_gradients: *mut BulletOuCudaCppF32Buffer,
            combined_gradients: *mut BulletOuCudaCppF32Buffer,
            stm_l0_gradients: *mut BulletOuCudaCppF32Buffer,
            nstm_l0_gradients: *mut BulletOuCudaCppF32Buffer,
            stm_l0_pre_gradients: *mut BulletOuCudaCppF32Buffer,
            nstm_l0_pre_gradients: *mut BulletOuCudaCppF32Buffer,
            l0w_gradients: *mut BulletOuCudaCppF32Buffer,
            l0b_gradients: *mut BulletOuCudaCppF32Buffer,
            l1w_gradients: *mut BulletOuCudaCppF32Buffer,
            l1b_gradients: *mut BulletOuCudaCppF32Buffer,
            l1fw_gradients: *mut BulletOuCudaCppF32Buffer,
            l1fb_gradients: *mut BulletOuCudaCppF32Buffer,
            l1axw_gradients: *mut BulletOuCudaCppF32Buffer,
            l1axb_gradients: *mut BulletOuCudaCppF32Buffer,
            l2w_gradients: *mut BulletOuCudaCppF32Buffer,
            l2b_gradients: *mut BulletOuCudaCppF32Buffer,
            l2fw_gradients: *mut BulletOuCudaCppF32Buffer,
            l2fb_gradients: *mut BulletOuCudaCppF32Buffer,
            l2axw_gradients: *mut BulletOuCudaCppF32Buffer,
            l2axb_gradients: *mut BulletOuCudaCppF32Buffer,
            l3w_gradients: *mut BulletOuCudaCppF32Buffer,
            l3b_gradients: *mut BulletOuCudaCppF32Buffer,
            l3fw_gradients: *mut BulletOuCudaCppF32Buffer,
            l3fb_gradients: *mut BulletOuCudaCppF32Buffer,
            l3axw_gradients: *mut BulletOuCudaCppF32Buffer,
            l3axb_gradients: *mut BulletOuCudaCppF32Buffer,
        ) -> i32;
        pub fn bulletou_cuda_cpp_sfnn_backward_train_device(
            ctx: *mut BulletOuCudaCppContext,
            input_size: usize,
            ft_size: usize,
            l1_hidden: usize,
            l1_skip: i32,
            l2_size: usize,
            num_stacks: usize,
            l1_group_count: usize,
            l1_common_size: usize,
            l1_shard_size: usize,
            factorizer_king_axis_dim: usize,
            factorizer_hand_axis_dim: usize,
            batch: usize,
            max_active: usize,
            stm_indices: *mut BulletOuCudaCppI32Buffer,
            nstm_indices: *mut BulletOuCudaCppI32Buffer,
            buckets: *mut BulletOuCudaCppI32Buffer,
            stm_l0: *mut BulletOuCudaCppF32Buffer,
            nstm_l0: *mut BulletOuCudaCppF32Buffer,
            combined: *mut BulletOuCudaCppF32Buffer,
            l1: *mut BulletOuCudaCppF32Buffer,
            l2_input: *mut BulletOuCudaCppF32Buffer,
            l2: *mut BulletOuCudaCppF32Buffer,
            l1w: *mut BulletOuCudaCppF32Buffer,
            qat_l1w: *mut BulletOuCudaCppF32Buffer,
            l1fw: *mut BulletOuCudaCppF32Buffer,
            has_l1f: i32,
            l1axw: *mut BulletOuCudaCppF32Buffer,
            has_l1ax: i32,
            l2w: *mut BulletOuCudaCppF32Buffer,
            l2fw: *mut BulletOuCudaCppF32Buffer,
            has_l2f: i32,
            l2axw: *mut BulletOuCudaCppF32Buffer,
            has_l2ax: i32,
            l3w: *mut BulletOuCudaCppF32Buffer,
            l3fw: *mut BulletOuCudaCppF32Buffer,
            has_l3f: i32,
            l3axw: *mut BulletOuCudaCppF32Buffer,
            has_l3ax: i32,
            use_king_axis: i32,
            use_hand_axis: i32,
            use_progress_axis: i32,
            use_king_hand_pair: i32,
            use_king_progress_pair: i32,
            use_hand_progress_pair: i32,
            ft_factorizer_alpha: f32,
            factorizer_shared_alpha: f32,
            factorizer_king_axis_alpha: f32,
            factorizer_hand_axis_alpha: f32,
            factorizer_progress_axis_alpha: f32,
            factorizer_pair_alpha: f32,
            residual_count_gates: *mut BulletOuCudaCppF32Buffer,
            factorizer_axis_confidences: *mut BulletOuCudaCppF32Buffer,
            mean_output_gradients: *mut BulletOuCudaCppF32Buffer,
            l2_gradients: *mut BulletOuCudaCppF32Buffer,
            l1_gradients: *mut BulletOuCudaCppF32Buffer,
            l2_input_gradients: *mut BulletOuCudaCppF32Buffer,
            combined_gradients: *mut BulletOuCudaCppF32Buffer,
            stm_l0_gradients: *mut BulletOuCudaCppF32Buffer,
            nstm_l0_gradients: *mut BulletOuCudaCppF32Buffer,
            stm_l0_pre_gradients: *mut BulletOuCudaCppF32Buffer,
            nstm_l0_pre_gradients: *mut BulletOuCudaCppF32Buffer,
            l0w_gradients: *mut BulletOuCudaCppF32Buffer,
            l0b_gradients: *mut BulletOuCudaCppF32Buffer,
            l1w_gradients: *mut BulletOuCudaCppF32Buffer,
            l1b_gradients: *mut BulletOuCudaCppF32Buffer,
            l1fw_gradients: *mut BulletOuCudaCppF32Buffer,
            l1fb_gradients: *mut BulletOuCudaCppF32Buffer,
            l1axw_gradients: *mut BulletOuCudaCppF32Buffer,
            l1axb_gradients: *mut BulletOuCudaCppF32Buffer,
            l2w_gradients: *mut BulletOuCudaCppF32Buffer,
            l2b_gradients: *mut BulletOuCudaCppF32Buffer,
            l2fw_gradients: *mut BulletOuCudaCppF32Buffer,
            l2fb_gradients: *mut BulletOuCudaCppF32Buffer,
            l2axw_gradients: *mut BulletOuCudaCppF32Buffer,
            l2axb_gradients: *mut BulletOuCudaCppF32Buffer,
            l3w_gradients: *mut BulletOuCudaCppF32Buffer,
            l3b_gradients: *mut BulletOuCudaCppF32Buffer,
            l3fw_gradients: *mut BulletOuCudaCppF32Buffer,
            l3fb_gradients: *mut BulletOuCudaCppF32Buffer,
            l3axw_gradients: *mut BulletOuCudaCppF32Buffer,
            l3axb_gradients: *mut BulletOuCudaCppF32Buffer,
            zero_parameter_gradients: i32,
            entry_weights: *mut BulletOuCudaCppF32Buffer,
        ) -> i32;
        pub fn bulletou_cuda_cpp_sfnn_backward_train_profile_device(
            ctx: *mut BulletOuCudaCppContext,
            input_size: usize,
            ft_size: usize,
            l1_hidden: usize,
            l1_skip: i32,
            l2_size: usize,
            num_stacks: usize,
            l1_group_count: usize,
            l1_common_size: usize,
            l1_shard_size: usize,
            factorizer_king_axis_dim: usize,
            factorizer_hand_axis_dim: usize,
            batch: usize,
            max_active: usize,
            stm_indices: *mut BulletOuCudaCppI32Buffer,
            nstm_indices: *mut BulletOuCudaCppI32Buffer,
            buckets: *mut BulletOuCudaCppI32Buffer,
            stm_l0: *mut BulletOuCudaCppF32Buffer,
            nstm_l0: *mut BulletOuCudaCppF32Buffer,
            combined: *mut BulletOuCudaCppF32Buffer,
            l1: *mut BulletOuCudaCppF32Buffer,
            l2_input: *mut BulletOuCudaCppF32Buffer,
            l2: *mut BulletOuCudaCppF32Buffer,
            l1w: *mut BulletOuCudaCppF32Buffer,
            qat_l1w: *mut BulletOuCudaCppF32Buffer,
            l1fw: *mut BulletOuCudaCppF32Buffer,
            has_l1f: i32,
            l1axw: *mut BulletOuCudaCppF32Buffer,
            has_l1ax: i32,
            l2w: *mut BulletOuCudaCppF32Buffer,
            l2fw: *mut BulletOuCudaCppF32Buffer,
            has_l2f: i32,
            l2axw: *mut BulletOuCudaCppF32Buffer,
            has_l2ax: i32,
            l3w: *mut BulletOuCudaCppF32Buffer,
            l3fw: *mut BulletOuCudaCppF32Buffer,
            has_l3f: i32,
            l3axw: *mut BulletOuCudaCppF32Buffer,
            has_l3ax: i32,
            use_king_axis: i32,
            use_hand_axis: i32,
            use_progress_axis: i32,
            use_king_hand_pair: i32,
            use_king_progress_pair: i32,
            use_hand_progress_pair: i32,
            ft_factorizer_alpha: f32,
            factorizer_shared_alpha: f32,
            factorizer_king_axis_alpha: f32,
            factorizer_hand_axis_alpha: f32,
            factorizer_progress_axis_alpha: f32,
            factorizer_pair_alpha: f32,
            residual_count_gates: *mut BulletOuCudaCppF32Buffer,
            factorizer_axis_confidences: *mut BulletOuCudaCppF32Buffer,
            mean_output_gradients: *mut BulletOuCudaCppF32Buffer,
            l2_gradients: *mut BulletOuCudaCppF32Buffer,
            l1_gradients: *mut BulletOuCudaCppF32Buffer,
            l2_input_gradients: *mut BulletOuCudaCppF32Buffer,
            combined_gradients: *mut BulletOuCudaCppF32Buffer,
            stm_l0_gradients: *mut BulletOuCudaCppF32Buffer,
            nstm_l0_gradients: *mut BulletOuCudaCppF32Buffer,
            stm_l0_pre_gradients: *mut BulletOuCudaCppF32Buffer,
            nstm_l0_pre_gradients: *mut BulletOuCudaCppF32Buffer,
            l0w_gradients: *mut BulletOuCudaCppF32Buffer,
            l0b_gradients: *mut BulletOuCudaCppF32Buffer,
            l1w_gradients: *mut BulletOuCudaCppF32Buffer,
            l1b_gradients: *mut BulletOuCudaCppF32Buffer,
            l1fw_gradients: *mut BulletOuCudaCppF32Buffer,
            l1fb_gradients: *mut BulletOuCudaCppF32Buffer,
            l1axw_gradients: *mut BulletOuCudaCppF32Buffer,
            l1axb_gradients: *mut BulletOuCudaCppF32Buffer,
            l2w_gradients: *mut BulletOuCudaCppF32Buffer,
            l2b_gradients: *mut BulletOuCudaCppF32Buffer,
            l2fw_gradients: *mut BulletOuCudaCppF32Buffer,
            l2fb_gradients: *mut BulletOuCudaCppF32Buffer,
            l2axw_gradients: *mut BulletOuCudaCppF32Buffer,
            l2axb_gradients: *mut BulletOuCudaCppF32Buffer,
            l3w_gradients: *mut BulletOuCudaCppF32Buffer,
            l3b_gradients: *mut BulletOuCudaCppF32Buffer,
            l3fw_gradients: *mut BulletOuCudaCppF32Buffer,
            l3fb_gradients: *mut BulletOuCudaCppF32Buffer,
            l3axw_gradients: *mut BulletOuCudaCppF32Buffer,
            l3axb_gradients: *mut BulletOuCudaCppF32Buffer,
            zero_parameter_gradients: i32,
            profile_ms: *mut f32,
            profile_ms_len: usize,
        ) -> i32;
        pub fn bulletou_cuda_cpp_sfnn_add_saturation_penalty_gradients_device(
            ctx: *mut BulletOuCudaCppContext,
            weights: *mut BulletOuCudaCppF32Buffer,
            shared_weights: *mut BulletOuCudaCppF32Buffer,
            has_shared: i32,
            axis_weights: *mut BulletOuCudaCppF32Buffer,
            has_axis: i32,
            gradients: *mut BulletOuCudaCppF32Buffer,
            shared_gradients: *mut BulletOuCudaCppF32Buffer,
            axis_gradients: *mut BulletOuCudaCppF32Buffer,
            dirty_buckets: *mut BulletOuCudaCppI32Buffer,
            dirty_count: usize,
            input_dim: usize,
            output_dim: usize,
            num_stacks: usize,
            factorizer_king_axis_dim: usize,
            factorizer_hand_axis_dim: usize,
            use_king_axis: i32,
            use_hand_axis: i32,
            use_progress_axis: i32,
            use_king_hand_pair: i32,
            use_king_progress_pair: i32,
            use_hand_progress_pair: i32,
            ft_factorizer_alpha: f32,
            factorizer_shared_alpha: f32,
            factorizer_king_axis_alpha: f32,
            factorizer_hand_axis_alpha: f32,
            factorizer_progress_axis_alpha: f32,
            factorizer_pair_alpha: f32,
            residual_count_gates: *mut BulletOuCudaCppF32Buffer,
            factorizer_axis_confidences: *mut BulletOuCudaCppF32Buffer,
            shared_weight_input_major: i32,
            weight_scale: f32,
            threshold: f32,
            penalty: f32,
        ) -> i32;
        pub fn bulletou_cuda_cpp_sfnn_add_residual_count_decay_gradients_device(
            ctx: *mut BulletOuCudaCppContext,
            weights: *mut BulletOuCudaCppF32Buffer,
            gradients: *mut BulletOuCudaCppF32Buffer,
            decay_by_stack: *mut BulletOuCudaCppF32Buffer,
            dirty_buckets: *mut BulletOuCudaCppI32Buffer,
            dirty_count: usize,
            stride: usize,
            num_stacks: usize,
        ) -> i32;
        pub fn bulletou_cuda_cpp_sfnn_apply_residual_count_gates_to_gradients_device(
            ctx: *mut BulletOuCudaCppContext,
            gradients: *mut BulletOuCudaCppF32Buffer,
            gates: *mut BulletOuCudaCppF32Buffer,
            dirty_buckets: *mut BulletOuCudaCppI32Buffer,
            dirty_count: usize,
            stride: usize,
            num_stacks: usize,
        ) -> i32;
        pub fn bulletou_cuda_cpp_axpy_host(
            device: i32,
            len: usize,
            a: f32,
            x: *const f32,
            y: *const f32,
            out: *mut f32,
        ) -> i32;
        pub fn bulletou_cuda_cpp_ranger_update_host(
            device: i32,
            len: usize,
            gradient_factor: f32,
            learning_rate: f32,
            step_size: f32,
            use_denom: i32,
            decay: f32,
            beta1: f32,
            beta2: f32,
            epsilon: f32,
            min_weight: f32,
            max_weight: f32,
            do_lookahead: i32,
            lookahead_alpha: f32,
            clip_after_lookahead: i32,
            gradients: *mut f32,
            weights: *mut f32,
            momentum: *mut f32,
            velocity: *mut f32,
            slow_params: *mut f32,
        ) -> i32;
        pub fn bulletou_cuda_cpp_ranger_update_device(
            ctx: *mut BulletOuCudaCppContext,
            norm_loss_rate: f32,
            norm_loss_before: i32,
            len: usize,
            gradient_factor: f32,
            learning_rate: f32,
            step_size: f32,
            use_denom: i32,
            decay: f32,
            beta1: f32,
            beta2: f32,
            epsilon: f32,
            min_weight: f32,
            max_weight: f32,
            do_lookahead: i32,
            lookahead_alpha: f32,
            clip_after_lookahead: i32,
            gradients: *mut BulletOuCudaCppF32Buffer,
            weights: *mut BulletOuCudaCppF32Buffer,
            momentum: *mut BulletOuCudaCppF32Buffer,
            velocity: *mut BulletOuCudaCppF32Buffer,
            slow_params: *mut BulletOuCudaCppF32Buffer,
            half_moments: *mut BulletOuCudaCppHalfMoments,
            overwrite_gradients: i32,
            row_scales: *mut BulletOuCudaCppF32Buffer, row_width: usize, row_rate: f32,
        ) -> i32;
        pub fn bulletou_cuda_cpp_ranger_update_range_device(
            ctx: *mut BulletOuCudaCppContext, total: usize, offset: usize, count: usize,
            norm_loss_rate: f32, norm_loss_before: i32, gradient_factor: f32, learning_rate: f32,
            step_size: f32, use_denom: i32, decay: f32, beta1: f32, beta2: f32, epsilon: f32,
            min_weight: f32, max_weight: f32, do_lookahead: i32, lookahead_alpha: f32,
            clip_after_lookahead: i32, sgd: i32, gradients: *mut BulletOuCudaCppF32Buffer,
            weights: *mut BulletOuCudaCppF32Buffer, momentum: *mut BulletOuCudaCppF32Buffer,
            velocity: *mut BulletOuCudaCppF32Buffer, slow: *mut BulletOuCudaCppF32Buffer,
            half: *mut BulletOuCudaCppHalfMoments, norm_stride: usize, norm_width: usize,
            live_moments: *mut BulletOuCudaCppI32Buffer,
            active_rows: *mut BulletOuCudaCppI32Buffer, row_start: usize,
            window: *const super::FtWindowUpdate, products: *mut BulletOuCudaCppF32Buffer, retain_grad: i32,
            cache: *mut BulletOuCudaCppF32Buffer, partial: *mut BulletOuCudaCppF32Buffer,
            partner_start: usize, shared_rows: usize, float_bits: i32,
        ) -> i32;
        pub fn bulletou_cuda_cpp_ft_half_moments_create(ctx: *mut BulletOuCudaCppContext,
            momentum: *mut BulletOuCudaCppF32Buffer, velocity: *mut BulletOuCudaCppF32Buffer,
            len: usize, sgd: i32, out: *mut *mut BulletOuCudaCppHalfMoments) -> i32;
        pub fn bulletou_cuda_cpp_ft_half_moments_decode(ctx: *mut BulletOuCudaCppContext,
            state: *mut BulletOuCudaCppHalfMoments, momentum: *mut BulletOuCudaCppF32Buffer,
            velocity: *mut BulletOuCudaCppF32Buffer) -> i32;
        pub fn bulletou_cuda_cpp_ft_half_moments_decode_range(ctx: *mut BulletOuCudaCppContext,
            state: *mut BulletOuCudaCppHalfMoments, momentum: *mut BulletOuCudaCppF32Buffer,
            velocity: *mut BulletOuCudaCppF32Buffer, offset: usize, count: usize) -> i32;
        pub fn bulletou_cuda_cpp_ft_half_moments_take_counts(ctx: *mut BulletOuCudaCppContext,
            state: *mut BulletOuCudaCppHalfMoments, out: *mut u64) -> i32;
        pub fn bulletou_cuda_cpp_ft_half_moments_destroy(state: *mut BulletOuCudaCppHalfMoments) -> i32;
        pub fn bulletou_cuda_cpp_ranger_update_stacked_dirty_device(
            ctx: *mut BulletOuCudaCppContext,
            norm_loss_rate: f32,
            norm_loss_before: i32,
            len: usize,
            stride: usize,
            dirty_count: usize,
            gradient_factor: f32,
            learning_rate: f32,
            step_size: f32,
            use_denom: i32,
            decay: f32,
            beta1: f32,
            beta2: f32,
            epsilon: f32,
            min_weight: f32,
            max_weight: f32,
            do_lookahead: i32,
            lookahead_alpha: f32,
            clip_after_lookahead: i32,
            dirty_buckets: *mut BulletOuCudaCppI32Buffer,
            gradients: *mut BulletOuCudaCppF32Buffer,
            weights: *mut BulletOuCudaCppF32Buffer,
            momentum: *mut BulletOuCudaCppF32Buffer,
            velocity: *mut BulletOuCudaCppF32Buffer,
            slow_params: *mut BulletOuCudaCppF32Buffer,
        ) -> i32;
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "requires CUDA; verifies pure SGD and BCE on a single-bucket network without skip or factorizer"]
    fn sgd_single_bucket_bce_gradients_and_step_match_finite_difference() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let shape = SfnnForwardShape { input_size: 4, ft_size: 4, l1_hidden: 2, l1_skip: false,
            l2_size: 2, num_stacks: 1, l1_group_count: 1, l1_common_size: 0, l1_shard_size: 0,
            factorizer_king_axis_dim: 0, factorizer_hand_axis_dim: 0, factorizer_progress_axis: false,
            factorizer_king_hand_pair: false, factorizer_king_progress_pair: false, factorizer_hand_progress_pair: false };
        let w = SfnnForwardHostWeights { shape,
            l0w: &[0.2,0.3,0.4,0.5, 0.1,0.2,0.3,0.4, 0.3,0.1,0.2,0.4, 0.4,0.2,0.3,0.1],
            l0b: &[0.1,0.1,0.1,0.1], l1w: &[0.3,0.2,0.4,0.1, 0.2,0.4,0.1,0.3],
            l1b: &[0.05,0.08], l1fw: None, l1fb: None, l1axw: None, l1axb: None,
            l2w: &[0.2,0.3,0.4,0.1, 0.3,0.1,0.2,0.4], l2b: &[0.1,0.2],
            l2fw: None, l2fb: None, l2axw: None, l2axb: None,
            l3w: &[0.4,-0.2], l3b: &[0.03], l3fw: None, l3fb: None, l3axw: None, l3axb: None };
        let mut r = SfnnTrainStepRunner::new(&ctx, w, 4, 1).unwrap();
        let targets = [0.2f32,0.4,0.6,0.9];
        let batch = SfnnTrainStepHostBatch { stm_indices: &[0,1,2,3], nstm_indices: &[2,3,0,1],
            buckets: &[0;4], targets: &targets, entry_weights: &[1.0;4], batch_size: 4, max_active: 1 };
        let p = RangerUpdateParams { sgd_momentum: Some(0.0),
            radam: RAdamUpdateParams { learning_rate: 0.02, ..Default::default() }, ..Default::default() };
        let policy = SfnnLayerLrMultipliers::default();
        let scale = 600.0f32 / 340.0;
        r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx, p, ScalarLossKind::BceWithLogits,
            scale, batch, true, false, policy).unwrap();
        let eval = || {
            sfnn_forward_device_with_factorizer_and_alpha(&ctx, &r.device_batch, &r.weights,
                &r.forward_workspace, r.factorizer, r.factorizer_alpha).unwrap();
            let out = r.forward_workspace.download_output(&ctx).unwrap();
            out.iter().zip(targets).map(|(&x,t)| {
                let z = x as f64 * scale as f64;
                z.max(0.0) - z * t as f64 + (-z.abs()).exp().ln_1p()
            }).sum::<f64>() / targets.len() as f64
        };
        let before = eval();
        for (name, weights, gradients) in [
            ("ft", &r.weights.l0w, &r.backward_workspace.l0w_gradients),
            ("ft_bias", &r.weights.l0b, &r.backward_workspace.l0b_gradients),
            ("l1", &r.weights.l1w, &r.backward_workspace.l1w_gradients),
            ("l1_bias", &r.weights.l1b, &r.backward_workspace.l1b_gradients),
            ("l2", &r.weights.l2w, &r.backward_workspace.l2w_gradients),
            ("l2_bias", &r.weights.l2b, &r.backward_workspace.l2b_gradients),
            ("l3", &r.weights.l3w, &r.backward_workspace.l3w_gradients),
            ("l3_bias", &r.weights.l3b, &r.backward_workspace.l3b_gradients),
        ] {
            let mut values = weights.download(&ctx).unwrap();
            let grad = gradients.download(&ctx).unwrap();
            let i = (0..grad.len()).max_by(|&a,&b| grad[a].abs().total_cmp(&grad[b].abs())).unwrap();
            let h = 0.001f32; let original = values[i];
            values[i] = original+h; weights.upload(&ctx,&values).unwrap(); let plus = eval();
            values[i] = original-h; weights.upload(&ctx,&values).unwrap(); let minus = eval();
            values[i] = original; weights.upload(&ctx,&values).unwrap();
            let finite = (plus-minus)/(2.0*h as f64);
            eprintln!("{name}[{i}]: analytical={}, finite={finite}",grad[i]);
            assert!((grad[i] as f64-finite).abs() < 3e-6 + finite.abs()*0.003,
                "{name}[{i}]: analytical={}, finite={finite}",grad[i]);
        }
        r.update_weights_with_lr_multipliers_and_dirty_buckets(&ctx,p,policy,None).unwrap();
        sfnn_forward_device_with_factorizer_and_alpha(&ctx, &r.device_batch, &r.weights,
            &r.forward_workspace, r.factorizer, r.factorizer_alpha).unwrap();
        let after = r.forward_workspace.download_output(&ctx).unwrap().iter().zip(targets).map(|(&x,t)| {
            let z = x as f64 * scale as f64;
            z.max(0.0) - z * t as f64 + (-z.abs()).exp().ln_1p()
        }).sum::<f64>() / targets.len() as f64;
        assert!(after < before, "pure SGD BCE: before={before}, after={after}");
    }

    #[test]
    fn factorizer_shared_clip_scales_with_alpha() {
        use super::*;
        let mut p = RangerUpdateParams::default();
        p.radam.min_weight = -1.0;
        p.radam.max_weight = 1.0;
        let half = factor_contribution_clip(p, 0.5);
        assert_eq!((half.radam.min_weight, half.radam.max_weight), (-2.0, 2.0));
        let zero = factor_contribution_clip(p, 0.0);
        assert_eq!((zero.radam.min_weight, zero.radam.max_weight), (f32::MIN, f32::MAX));
        assert_eq!(factor_contribution_clip(RangerUpdateParams::default(), 2.0).radam.max_weight, f32::MAX);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn factorizer_axis_clip_uses_per_axis_alpha_for_sgd_and_ranger() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let mut shape = tiny_sfnn_shape();
        shape.factorizer_king_axis_dim = 1;
        shape.factorizer_hand_axis_dim = 0;
        shape.factorizer_progress_axis = false;
        shape.factorizer_king_hand_pair = false;
        shape.factorizer_king_progress_pair = false;
        shape.factorizer_hand_progress_pair = false;
        shape.num_stacks = 1;
        assert_eq!(shape.factorizer_axis_count(), 2);
        let alpha = SfnnFactorizerAlpha { king_axis: 0.5, ..SfnnFactorizerAlpha::ONE };
        let confidence = F32Buffer::from_host(&ctx, &[1.0, 0.5]).unwrap();
        for sgd in [false, true] {
            let values = [3.0, 5.0, 7.0, -9.0];
            let weights = F32Buffer::from_host(&ctx, &values).unwrap();
            let gradients = F32Buffer::from_host(&ctx, &[0.0; 4]).unwrap();
            let state = RangerParamState::from_host_weights(&ctx, &values).unwrap();
            let mut p = RangerUpdateParams { sgd_momentum: sgd.then_some(0.0), ..Default::default() };
            p.radam.min_weight = -1.0; p.radam.max_weight = 1.0;
            update_axis_group_with_lr_multiplier(&ctx, p, &gradients, &weights, &state, 1.0,
                shape, alpha, Some(&confidence)).unwrap();
            assert_eq!(weights.download(&ctx).unwrap(), vec![2.0, 2.0, 4.0, -4.0]);
            if sgd { assert_eq!(state.velocity.download(&ctx).unwrap(), vec![0.0; 4]); }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn factorizer_axis_clip_handles_zero_pair_progress_and_lookahead() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let mut shape = tiny_sfnn_shape();
        shape.factorizer_king_axis_dim = 1;
        shape.factorizer_hand_axis_dim = 0;
        shape.factorizer_progress_axis = true;
        shape.factorizer_king_hand_pair = false;
        shape.factorizer_king_progress_pair = true;
        shape.factorizer_hand_progress_pair = false;
        shape.num_stacks = 2;
        assert_eq!(shape.factorizer_axis_count(), 6);
        let alpha = SfnnFactorizerAlpha { king_axis: 0.0, pair: 2.0, progress_axis: 0.5, ..SfnnFactorizerAlpha::ONE };
        for clip_after in [false, true] {
            let weights = F32Buffer::from_host(&ctx, &[3.0; 6]).unwrap();
            let gradients = F32Buffer::from_host(&ctx, &[0.0; 6]).unwrap();
            let state = RangerParamState::from_host_weights(&ctx, &[3.0; 6]).unwrap();
            let mut p = RangerUpdateParams::default();
            p.radam.min_weight = -1.0; p.radam.max_weight = 1.0;
            p.radam.step = 6;
            p.clip_after_lookahead = clip_after;
            update_axis_group_with_lr_multiplier(&ctx, p, &gradients, &weights, &state, 1.0,
                shape, alpha, None).unwrap();
            let expected = if clip_after { vec![3.0, 3.0, 0.5, 0.5, 2.0, 2.0] }
                else { vec![3.0, 3.0, 1.75, 1.75, 2.5, 2.5] };
            assert_eq!(weights.download(&ctx).unwrap(), expected);
            assert_eq!(state.slow_params.download(&ctx).unwrap(), expected);
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn factorizer_axis_optimizer_matches_individual_updates() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let mut shape = tiny_sfnn_shape();
        shape.factorizer_king_axis_dim = 1; shape.factorizer_hand_axis_dim = 0;
        shape.factorizer_progress_axis = true; shape.factorizer_king_hand_pair = false;
        shape.factorizer_king_progress_pair = true; shape.factorizer_hand_progress_pair = false;
        shape.num_stacks = 2;
        let alpha = SfnnFactorizerAlpha { king_axis: 0.5, pair: 2.0, progress_axis: 0.25, ..SfnnFactorizerAlpha::ONE };
        let coefficients = [0.5, 0.25, 2.0, 1.0, 0.25, 0.125];
        let confidence = F32Buffer::from_host(&ctx, &[1.0, 0.5, 1.0, 0.5, 1.0, 0.5]).unwrap();
        let values = [1.0, -4.0, 0.4, 2.0, 3.0, -9.0];
        let grads = [0.2, -0.1, 0.3, -0.4, 0.01, 0.5];
        for (sgd, tatara) in [(false, false), (true, false), (true, true)] {
            let weights = F32Buffer::from_host(&ctx, &values).unwrap();
            let gradients = F32Buffer::from_host(&ctx, &grads).unwrap();
            let state = RangerParamState::from_host_weights(&ctx, &values).unwrap();
            state.momentum.fill(&ctx, 0.2).unwrap();
            if !sgd { state.velocity.fill(&ctx, 0.04).unwrap(); }
            let mut p = RangerUpdateParams { sgd_momentum: sgd.then_some(0.9), tatara_sgd: tatara, ..Default::default() };
            p.radam.step = 6; p.radam.min_weight = -1.0; p.radam.max_weight = 1.0;
            p.radam.learning_rate = 0.01; p.radam.decay = 0.001;
            update_axis_group_with_lr_multiplier(&ctx, p, &gradients, &weights, &state, 1.0,
                shape, alpha, Some(&confidence)).unwrap();
            let actual = weights.download(&ctx).unwrap();
            for i in 0..values.len() {
                let w = F32Buffer::from_host(&ctx, &[values[i]]).unwrap();
                let g = F32Buffer::from_host(&ctx, &[grads[i]]).unwrap();
                let s = RangerParamState::from_host_weights(&ctx, &[values[i]]).unwrap();
                s.momentum.fill(&ctx, 0.2).unwrap();
                if !sgd { s.velocity.fill(&ctx, 0.04).unwrap(); }
                update_param_group_with_lr_multiplier(&ctx, factor_contribution_clip(p, coefficients[i]),
                    &g, &w, &s, 1.0).unwrap();
                let expected = w.download(&ctx).unwrap()[0];
                assert!((actual[i] - expected).abs() < 1e-6, "sgd={sgd} axis={i}: {} != {expected}", actual[i]);
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn sgd_restart_rescales_all_momenta_preserving_remainders_and_half_state() {
        let ctx=Context::new(0).unwrap();
        let shape=tiny_sfnn_shape();
        let mut r=SfnnTrainStepRunner::new(&ctx,tiny_sfnn_weights(shape),1,1).unwrap();
        r.optimizer_states.l0w.momentum.fill(&ctx,0.125).unwrap();
        r.optimizer_states.l0w.velocity.fill(&ctx,0.01).unwrap();
        r.optimizer_states.l1w.momentum.fill(&ctx,0.4).unwrap();
        r.optimizer_states.l1fw.as_ref().unwrap().momentum.fill(&ctx,0.3).unwrap();
        r.optimizer_states.l2b.momentum.fill(&ctx,0.2).unwrap();
        r.optimizer_states.l3w.momentum.fill(&ctx,0.1).unwrap();
        // Force the FT cache to exist, then rebase it as at an epoch restart.
        r.ft_half_moments_enabled=true;
        r.ft_half_moments=Some(FtHalfMoments::new(&ctx,&r.optimizer_states.l0w,true).unwrap());
        r.rescale_sgd_momentum(&ctx,0.25).unwrap();
        for (state,expected) in [(&r.optimizer_states.l0w,0.03125),(&r.optimizer_states.l1w,0.1),
            (r.optimizer_states.l1fw.as_ref().unwrap(),0.075),(&r.optimizer_states.l2b,0.05),(&r.optimizer_states.l3w,0.025)] {
            assert!(state.momentum.download(&ctx).unwrap().iter().all(|v|(*v-expected).abs()<1e-6));
        }
        assert!(r.optimizer_states.l0w.velocity.download(&ctx).unwrap().iter().all(|v|*v==0.01));
        assert!(r.ft_half_moments.is_none());
        assert!(r.ft_half_moments_defer_once);
        let mut p=RangerUpdateParams::default(); p.sgd_momentum=Some(0.9);
        r.update_weights_with_lr_multipliers_and_dirty_buckets(&ctx,p,Default::default(),None).unwrap();
        assert!(r.ft_half_moments.is_none());
        assert!(!r.ft_half_moments_defer_once);
        assert!(r.optimizer_states.l0w.momentum.download(&ctx).unwrap().iter().all(|v|(*v-0.03125*0.9).abs()<1e-7));
        r.update_weights_with_lr_multipliers_and_dirty_buckets(&ctx,p,Default::default(),None).unwrap();
        assert!(r.ft_half_moments.is_some());
        r.pending_gradient_batches=1;
        assert!(r.rescale_sgd_momentum(&ctx,0.5).is_err());
    }

    #[test]
    fn sgd_momentum_references_survive_freeze_and_checkpoint() {
        let mut state = SgdMomentumReferences::new();
        let all = [true; 8];
        assert_eq!(state.update(0.001, all, false).unwrap(), [1.0; 8]);
        state.update(0.0005, all, false).unwrap();
        let mut frozen = all;
        frozen[2] = false;
        let ratios = state.update(0.004, frozen, true).unwrap();
        assert_eq!(ratios[2], 1.0);
        assert!((ratios[1] - 0.125).abs() < 1e-6);
        state.update(0.0005, frozen, false).unwrap();
        state.update(0.004, frozen, true).unwrap();
        let mut resumed = SgdMomentumReferences::decode(&state.encode()).unwrap();
        state.update(0.0005, frozen, false).unwrap();
        resumed.update(0.0005, frozen, false).unwrap();
        let continuous = state.update(0.004, all, true).unwrap();
        let restored = resumed.update(0.004, all, true).unwrap();
        assert_eq!(continuous, restored);
        assert!((continuous[2] - 0.125).abs() < 1e-6);
        assert!((continuous[1] - 0.125).abs() < 1e-6);
        assert_eq!(state, resumed);
        let mut bad = state.encode();
        bad[5] = 2;
        assert!(SgdMomentumReferences::decode(&bad).is_err());
        let before = state.clone();
        assert!(state.update(f32::NAN, all, false).is_err());
        assert_eq!(state, before);
    }

    #[test]
    fn sgd_momentum_references_follow_optimizer_update_scope() {
        let mut state = SgdMomentumReferences::new();
        let full = SfnnLayerLrMultipliers::default();
        state.update(0.0005, full.active_momentum_groups(), false).unwrap();
        let frozen = SfnnLayerLrMultipliers { l1: 0.0, l2_bias: 0.0, ..full };
        let ratios = state.update(0.004, frozen.active_momentum_groups(), true).unwrap();
        assert_eq!([ratios[2], ratios[3], ratios[5]], [1.0; 3]);
        state.update(0.0005, frozen.active_momentum_groups(), false).unwrap();
        let restored = SgdMomentumReferences::decode(&state.encode()).unwrap();
        let mut resumed = restored;
        let ratios = resumed.update(0.004, full.active_momentum_groups(), true).unwrap();
        for ratio in ratios { assert!((ratio - 0.125).abs() < 1e-6); }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn sgd_restart_scales_only_selected_momentum_groups() {
        let ctx = Context::new(0).unwrap();
        let shape = tiny_sfnn_shape();
        let mut runner = SfnnTrainStepRunner::new(&ctx, tiny_sfnn_weights(shape), 1, 1).unwrap();
        let states = &runner.optimizer_states;
        for state in [&states.l0w, &states.l0b, &states.l1w, &states.l1b,
            &states.l2w, &states.l2b, &states.l3w, &states.l3b] {
            state.momentum.fill(&ctx, 2.0).unwrap();
            state.velocity.fill(&ctx, 0.5).unwrap();
        }
        states.l1fw.as_ref().unwrap().momentum.fill(&ctx, 2.0).unwrap();
        states.l1fb.as_ref().unwrap().momentum.fill(&ctx, 2.0).unwrap();
        states.l0w.momentum.fill(&ctx, 0.125).unwrap();
        runner.ft_half_moments_enabled = true;
        runner.ft_half_moments = Some(FtHalfMoments::new(&ctx, &runner.optimizer_states.l0w, true).unwrap());
        let ratios = [1.0, 0.5, 1.0, 0.25, 2.0, 1.0, 0.0, 1.0];
        runner.rescale_sgd_momentum_by_group(&ctx, ratios).unwrap();
        assert!(runner.ft_half_moments.is_some());
        assert!(!runner.ft_half_moments_defer_once);
        let states = &runner.optimizer_states;
        for (index, (state, ratio)) in [&states.l0w, &states.l0b, &states.l1w, &states.l1b,
            &states.l2w, &states.l2b, &states.l3w, &states.l3b].into_iter().zip(ratios).enumerate() {
            let original = if index == 0 { 0.125 } else { 2.0 };
            assert!(state.momentum.download(&ctx).unwrap().iter().all(|v| (*v - original * ratio).abs() < 1e-6));
            assert!(state.velocity.download(&ctx).unwrap().iter().all(|v| *v == 0.5));
        }
        assert!(states.l1fw.as_ref().unwrap().momentum.download(&ctx).unwrap().iter().all(|v| *v == 2.0));
        assert!(states.l1fb.as_ref().unwrap().momentum.download(&ctx).unwrap().iter().all(|v| *v == 0.5));
        assert!(runner.rescale_sgd_momentum_by_group(&ctx, [f32::NAN; 8]).is_err());
    }

    #[test]
    fn grouped_decay_compensates_radam_step_scale() {
        for step in [1, 2, 10, 100, 10_000] {
            let mut p=RangerUpdateParams::default(); p.radam.step=step;
            let scale=p.update_scale().unwrap().step_size;
            let adjusted=grouped_decay_for_kernel(p, 0.02, false);
            assert!((scale*adjusted-0.02).abs() < 1e-7);
            assert_eq!(grouped_decay_for_kernel(p,0.02,true),0.02);
            p.sgd_momentum=Some(0.9);
            assert_eq!(grouped_decay_for_kernel(p,0.02,false),0.02);
            p.tatara_sgd=true;
            assert_eq!(grouped_decay_for_kernel(p,0.02,false),0.02);
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn legacy_grouped_decay_preserves_bias_and_targets_factorizers() {
        let ctx = Context::new(0).unwrap();
        let shape = tiny_sfnn_shape();
        for half in [false, true] {
            for mode in 0..3 {
                let mut base = SfnnTrainStepRunner::new(&ctx, tiny_sfnn_weights(shape), 1, 1).unwrap();
                let mut actual = SfnnTrainStepRunner::new(&ctx, tiny_sfnn_weights(shape), 1, 1).unwrap();
                for r in [&mut base, &mut actual] {
                    r.ft_half_moments_enabled = half;
                    r.backward_workspace.l0w_gradients.fill(&ctx, 0.25).unwrap();
                    r.backward_workspace.l0b_gradients.fill(&ctx, 0.25).unwrap();
                }
                let mut p = RangerUpdateParams::default(); p.radam.learning_rate = 0.01;
                if mode != 0 { p.sgd_momentum = Some(0.9); }
                p.tatara_sgd = mode == 2;
                let before_ft = base.weights.l0w.download(&ctx).unwrap();
                let before_l1 = base.weights.l1w.download(&ctx).unwrap();
                let before_shared = base.weights.l1fw.as_ref().unwrap().download(&ctx).unwrap();
                let d = WeightDecayGroups { ft: 0.02, virtual_ft: 0.04, dense: 0.06, factorized: 0.08 };
                let policy = SfnnLayerLrMultipliers { weight_decays: Some(d), ft_physical_rows: 2, ..Default::default() };
                base.update_weights_with_lr_multipliers_and_dirty_buckets(&ctx, p, Default::default(), None).unwrap();
                actual.update_weights_with_lr_multipliers_and_dirty_buckets(&ctx, p, policy, None).unwrap();
                let rate = p.radam.learning_rate;
                let pairs = [(base.weights.l0w.download(&ctx).unwrap(), actual.weights.l0w.download(&ctx).unwrap(), before_ft, 0usize),
                    (base.weights.l1w.download(&ctx).unwrap(), actual.weights.l1w.download(&ctx).unwrap(), before_l1, 1usize),
                    (base.weights.l1fw.as_ref().unwrap().download(&ctx).unwrap(), actual.weights.l1fw.as_ref().unwrap().download(&ctx).unwrap(), before_shared, 2usize)];
                for (a,b,before,group) in pairs {
                    for i in 0..a.len() {
                        let decay = if group == 0 { if i < 8 { d.ft } else { d.virtual_ft } } else if group == 1 { d.dense } else { d.factorized };
                        assert!((a[i]-b[i]-rate*decay*before[i]).abs() < 2e-6,
                            "half={half} mode={mode} group={group} index={i}");
                    }
                }
                assert_eq!(base.weights.l0b.download(&ctx).unwrap(), actual.weights.l0b.download(&ctx).unwrap());
                assert_eq!(base.weights.l1b.download(&ctx).unwrap(), actual.weights.l1b.download(&ctx).unwrap());
                assert_eq!(base.weights.l1fb.as_ref().unwrap().download(&ctx).unwrap(), actual.weights.l1fb.as_ref().unwrap().download(&ctx).unwrap());
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn legacy_ft_learning_rates_separate_bucket_threat_and_shared() {
        let ctx = Context::new(0).unwrap();
        let shape = tiny_sfnn_shape();
        for half in [false, true] {
            for sgd in [false, true] {
                let mut base = SfnnTrainStepRunner::new(&ctx, tiny_sfnn_weights(shape), 1, 1).unwrap();
                let mut split = SfnnTrainStepRunner::new(&ctx, tiny_sfnn_weights(shape), 1, 1).unwrap();
                for runner in [&mut base, &mut split] {
                    runner.ft_half_moments_enabled = half;
                    runner.backward_workspace.l0w_gradients.fill(&ctx, 0.25).unwrap();
                    runner.backward_workspace.l0b_gradients.fill(&ctx, 0.25).unwrap();
                }
                let before = base.weights.l0w.download(&ctx).unwrap();
                let mut p = RangerUpdateParams::default();
                p.radam.learning_rate = 0.01;
                if sgd { p.sgd_momentum = Some(0.9); }
                base.update_weights_with_lr_multipliers_and_dirty_buckets(&ctx, p, Default::default(), None).unwrap();
                let policy = SfnnLayerLrMultipliers { ft_bucket_lr_mult: 0.25, threat_lr_mult: 0.5,
                    ft_bucket_rows: 1, threat_rows: 1, ..Default::default() };
                split.update_weights_with_lr_multipliers_and_dirty_buckets(&ctx, p, policy, None).unwrap();
                let a = base.weights.l0w.download(&ctx).unwrap();
                let b = split.weights.l0w.download(&ctx).unwrap();
                for i in 0..before.len() {
                    let ratio = if i < 4 { 0.25 } else if i < 8 { 0.5 } else { 1.0 };
                    assert!(((before[i] - b[i]) - (before[i] - a[i])*ratio).abs() < 1e-6,
                        "half={half} sgd={sgd} index={i}");
                }
                assert_eq!(base.weights.l0b.download(&ctx).unwrap(), split.weights.l0b.download(&ctx).unwrap());
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn sgd_freeze_resume_matches_continuous_updates() {
        let ctx = Context::new(0).unwrap();
        let shape = tiny_sfnn_shape();
        let mut continuous = SfnnTrainStepRunner::new(&ctx, tiny_sfnn_weights(shape), 1, 1).unwrap();
        for state in [&continuous.optimizer_states.l1w, &continuous.optimizer_states.l2b,
            &continuous.optimizer_states.l3b] { state.momentum.fill(&ctx, 0.2).unwrap(); }
        let mut refs = SgdMomentumReferences::new();
        let full = SfnnLayerLrMultipliers::default();
        let frozen = SfnnLayerLrMultipliers { l1: 0.0, l2_bias: 0.0, ..full };
        let step = |runner: &mut SfnnTrainStepRunner, refs: &mut SgdMomentumReferences,
                    lr: f32, policy: SfnnLayerLrMultipliers, restart: bool| {
            let ratios = refs.update(lr, policy.active_momentum_groups(), restart).unwrap();
            runner.rescale_sgd_momentum_by_group(&ctx, ratios).unwrap();
            let mut p = RangerUpdateParams::default();
            p.sgd_momentum = Some(0.9);
            p.radam.learning_rate = lr;
            runner.update_weights_with_lr_multipliers_and_dirty_buckets(&ctx, p, policy, None).unwrap();
        };
        step(&mut continuous, &mut refs, 0.0005, full, false);
        step(&mut continuous, &mut refs, 0.004, frozen, true);
        step(&mut continuous, &mut refs, 0.0005, frozen, false);
        let snapshot = continuous.snapshot_device(&ctx).unwrap();
        let saved = refs.encode();
        let mut resumed = SfnnTrainStepRunner::new(&ctx, tiny_sfnn_weights(shape), 1, 1).unwrap();
        resumed.copy_state_from_device(&ctx, &snapshot).unwrap();
        let mut restored = SgdMomentumReferences::decode(&saved).unwrap();
        step(&mut continuous, &mut refs, 0.004, full, true);
        step(&mut resumed, &mut restored, 0.004, full, true);
        for state in [&continuous.optimizer_states.l1w, &continuous.optimizer_states.l2b] {
            assert!(state.momentum.download(&ctx).unwrap().iter()
                .all(|v| (*v - 0.2 * 0.9 * 0.125 * 0.9).abs() < 1e-6));
        }
        for (a, b) in [(&continuous.optimizer_states.l1w, &resumed.optimizer_states.l1w),
            (&continuous.optimizer_states.l2b, &resumed.optimizer_states.l2b),
            (&continuous.optimizer_states.l3b, &resumed.optimizer_states.l3b)] {
            assert_eq!(a.momentum.download(&ctx).unwrap(), b.momentum.download(&ctx).unwrap());
            assert_eq!(a.velocity.download(&ctx).unwrap(), b.velocity.download(&ctx).unwrap());
        }
        assert_eq!(continuous.weights.l1w.download(&ctx).unwrap(), resumed.weights.l1w.download(&ctx).unwrap());
        assert_eq!(refs, restored);
    }

    #[test]
    #[ignore = "requires CUDA; resumed runner enables FP16 after momentum rebase"]
    fn sgd_rebase_defers_newly_enabled_half_moments_and_restores_snapshot() {
        let ctx=Context::new(0).unwrap();
        let shape=tiny_sfnn_shape();
        let mut runner=SfnnTrainStepRunner::new(&ctx,tiny_sfnn_weights(shape),1,1).unwrap();
        runner.optimizer_states.l0w.momentum.fill(&ctx,0.000000000002).unwrap();
        runner.rescale_sgd_momentum(&ctx,0.25).unwrap();
        assert!(runner.ft_half_moments_defer_once);
        let snapshot=runner.snapshot_device(&ctx).unwrap();
        let mut restored=SfnnTrainStepRunner::new(&ctx,tiny_sfnn_weights(shape),1,1).unwrap();
        restored.copy_state_from_device(&ctx,&snapshot).unwrap();
        assert!(restored.ft_half_moments_defer_once);
        restored.set_ft_fp16_moments(&ctx,true).unwrap();
        let mut p=RangerUpdateParams::default(); p.sgd_momentum=Some(0.9);
        restored.update_weights_with_lr_multipliers_and_dirty_buckets(&ctx,p,Default::default(),None).unwrap();
        assert!(restored.ft_half_moments.is_none());
        assert!(!restored.ft_half_moments_defer_once);
        restored.update_weights_with_lr_multipliers_and_dirty_buckets(&ctx,p,Default::default(),None).unwrap();
        assert!(restored.ft_half_moments.is_some());
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn sgd_factorizer_remainder_clear_preserves_momentum_and_other_layers() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let shape = tiny_sfnn_shape();
        let mut runner = SfnnTrainStepRunner::new(&ctx, tiny_sfnn_weights(shape), 1, 1).unwrap();
        runner.optimizer_states.l0w.velocity.fill(&ctx, 0.01).unwrap();
        runner.optimizer_states.l0w.momentum.fill(&ctx, 0.5).unwrap();
        runner.optimizer_states.l1w.velocity.fill(&ctx, 0.02).unwrap();
        runner.optimizer_states.l1fw.as_ref().unwrap().velocity.fill(&ctx, 0.03).unwrap();
        runner.optimizer_states.l2w.velocity.fill(&ctx, 0.04).unwrap();
        runner.clear_sgd_factorizer_remainders(&ctx, false, true).unwrap();
        assert!(runner.optimizer_states.l1w.velocity.download(&ctx).unwrap().iter().all(|v| *v == 0.0));
        assert!(runner.optimizer_states.l1fw.as_ref().unwrap().velocity.download(&ctx).unwrap().iter().all(|v| *v == 0.03));
        assert!(runner.optimizer_states.l0w.velocity.download(&ctx).unwrap().iter().all(|v| *v == 0.01));
        assert!(runner.optimizer_states.l2w.velocity.download(&ctx).unwrap().iter().all(|v| *v == 0.04));
        runner.clear_sgd_factorizer_remainders(&ctx, true, false).unwrap();
        assert!(runner.optimizer_states.l0w.velocity.download(&ctx).unwrap().iter().all(|v| *v == 0.0));
        assert!(runner.optimizer_states.l0w.momentum.download(&ctx).unwrap().iter().all(|v| *v == 0.5));
        runner.pending_gradient_batches = 1;
        assert!(runner.clear_sgd_factorizer_remainders(&ctx, true, true).is_err());
    }
    #[test]
    fn l2_bias_lr_multiplier_affects_only_l2_bias() {
        use super::*;
        let m = SfnnLayerLrMultipliers { l2: 10_000.0, l2_bias: 0.1, ..Default::default() };
        m.validate().unwrap();
        assert_eq!(m.param_multiplier(SfnnUpdateLayer::L2, SfnnUpdateParamKind::Weight), 10_000.0);
        assert_eq!(m.param_multiplier(SfnnUpdateLayer::L2, SfnnUpdateParamKind::Bias), 1_000.0);
        assert_eq!(m.param_multiplier(SfnnUpdateLayer::L1, SfnnUpdateParamKind::Bias), 1.0);
        assert!(SfnnLayerLrMultipliers { l2: f32::MAX, l2_bias: 2.0, ..m }.validate().is_err());
    }
    #[test]
    fn ft_range_optimizer_matches_independent_groups() {
        let ctx = Context::new(0).unwrap();
        let weights: Vec<f32> = (0..12).map(|i| 0.1 + i as f32 * 0.01).collect();
        let gradients: Vec<f32> = (0..12).map(|i| (i as f32 - 5.0) * 0.003).collect();
        for mode in 0..4 {
            for use_half in [false, true] {
                let w = F32Buffer::from_host(&ctx, &weights).unwrap();
                let g = F32Buffer::from_host(&ctx, &gradients).unwrap();
                let state = RangerParamState::from_host_weights(&ctx, &weights).unwrap();
                let half = use_half.then(|| FtHalfMoments::new(&ctx, &state, mode == 2).unwrap());
                let mut refs = Vec::new();
                for i in 0..3 {
                    let part = &weights[i*4..i*4+4];
                    let rw = F32Buffer::from_host(&ctx, part).unwrap();
                    let rg = F32Buffer::from_host(&ctx, &gradients[i*4..i*4+4]).unwrap();
                    let rs = RangerParamState::from_host_weights(&ctx, part).unwrap();
                    let rh = use_half.then(|| FtHalfMoments::new(&ctx, &rs, mode == 2).unwrap());
                    refs.push((rw, rg, rs, rh));
                }
                for step in [1, 2, 7] {
                    g.upload(&ctx, &gradients).unwrap();
                    for i in 0..3 {
                        let (rw, rg, rs, rh) = &refs[i];
                        rg.upload(&ctx, &gradients[i*4..i*4+4]).unwrap();
                        let mut p = RangerUpdateParams { radam: RAdamUpdateParams { step,
                            learning_rate: 0.01 * [0.25, 0.5, 1.0][i], decay: 0.02,
                            ..Default::default() }, ..Default::default() };
                        if mode == 2 { p.sgd_momentum = Some(0.9); }
                        if mode == 3 { p.sgd_momentum = Some(0.9); p.tatara_sgd = true; }
                        let full = RangerDeviceStateMut { gradients: &g, weights: &w, momentum: &state.momentum,
                            velocity: &state.velocity, slow_params: &state.slow_params };
                        ranger_update_device_range(&ctx, p, full, half.as_ref(), mode == 1, i*4, 4).unwrap();
                        ranger_update_device_with_half_moments_mode(&ctx, p, RangerDeviceStateMut {
                            gradients: rg, weights: rw, momentum: &rs.momentum, velocity: &rs.velocity,
                            slow_params: &rs.slow_params }, rh.as_ref(), mode == 1).unwrap();
                    }
                }
                if let Some(h) = &half { h.decode(&ctx, &state).unwrap(); }
                let out = w.download(&ctx).unwrap();
                let m = state.momentum.download(&ctx).unwrap();
                let v = state.velocity.download(&ctx).unwrap();
                let slow = state.slow_params.download(&ctx).unwrap();
                for (i, (rw, _, rs, rh)) in refs.iter().enumerate() {
                    if let Some(h) = rh { h.decode(&ctx, rs).unwrap(); }
                    assert_eq!(&out[i*4..i*4+4], rw.download(&ctx).unwrap());
                    assert_eq!(&m[i*4..i*4+4], rs.momentum.download(&ctx).unwrap());
                    assert_eq!(&v[i*4..i*4+4], rs.velocity.download(&ctx).unwrap());
                    assert_eq!(&slow[i*4..i*4+4], rs.slow_params.download(&ctx).unwrap());
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sgd_preserves_two_sum_remainders_for_large_steps_and_prior_carry() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let initial = [1.790015744518314e-6f32, 1.0];
        let changes = [0.0015099904267117381f32, 0.25];
        let carry = [0.0f32, 2.0f32.powi(-27)];
        for half_mode in [false, true] {
            let w = F32Buffer::from_host(&ctx, &initial).unwrap();
            let g = F32Buffer::from_host(&ctx, &changes.map(|x| -x)).unwrap();
            let state = RangerParamState::from_host_weights(&ctx, &initial).unwrap();
            state.velocity.upload(&ctx, &carry).unwrap();
            let half = half_mode.then(|| FtHalfMoments::new(&ctx, &state, true).unwrap());
            let params = RangerUpdateParams { sgd_momentum: Some(0.0),
                radam: RAdamUpdateParams { learning_rate: 1.0, ..Default::default() }, ..Default::default() };
            ranger_update_device_with_half_moments(&ctx, params, RangerDeviceStateMut {
                gradients: &g, weights: &w, momentum: &state.momentum,
                velocity: &state.velocity, slow_params: &state.slow_params,
            }, half.as_ref()).unwrap();
            let weights = w.download(&ctx).unwrap();
            let remainder = state.velocity.download(&ctx).unwrap();
            for i in 0..2 {
                let expected = initial[i] as f64 + changes[i] as f64 + carry[i] as f64;
                assert_eq!(weights[i] as f64 + remainder[i] as f64, expected, "half={half_mode} i={i}");
            }
        }
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sgd_preserves_sub_ulp_updates_and_remainder_across_half_moment_restore() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        for half_mode in [false, true] {
            let start = -0.17503738f32;
            let w = F32Buffer::from_host(&ctx, &[start]).unwrap();
            let g = F32Buffer::new(&ctx, 1).unwrap();
            let state = RangerParamState::from_host_weights(&ctx, &[start]).unwrap();
            let mut half = half_mode.then(|| FtHalfMoments::new(&ctx, &state, true).unwrap());
            let params = RangerUpdateParams { sgd_momentum: Some(0.0),
                radam: RAdamUpdateParams { learning_rate: 0.0022483811, ..Default::default() },
                ..Default::default() };
            let grad = 1.0e-8f32;
            for step in 0..1000 {
                g.upload(&ctx, &[grad]).unwrap();
                ranger_update_device_with_half_moments(&ctx, params, RangerDeviceStateMut {
                    gradients: &g, weights: &w, momentum: &state.momentum,
                    velocity: &state.velocity, slow_params: &state.slow_params,
                }, half.as_ref()).unwrap();
                if step == 499 && half_mode {
                    half.as_ref().unwrap().decode(&ctx, &state).unwrap();
                    let saved = state.download(&ctx).unwrap();
                    assert_ne!(saved.velocity[0], 0.0);
                    half = Some(FtHalfMoments::new(&ctx, &state, true).unwrap());
                    half.as_ref().unwrap().decode(&ctx, &state).unwrap();
                    assert_eq!(state.download(&ctx).unwrap().velocity, saved.velocity);
                }
            }
            let expected = (start as f64 - 1000.0 * params.radam.learning_rate as f64 * grad as f64) as f32;
            let actual = w.download(&ctx).unwrap()[0];
            assert_eq!(actual, expected, "half={half_mode}");
            assert_ne!(actual, start);
        }
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn optimizer_weight_clip_does_not_turn_nan_into_finite_weight() {
        let ctx = Context::new(0).unwrap();
        for sgd in [false, true] {
            for half_mode in [false, true] {
                for step in [1, 6] {
                    let initial = [0.0, 2.0, -2.0, 0.0];
                    let weights = F32Buffer::from_host(&ctx, &initial).unwrap();
                    let gradients = F32Buffer::from_host(&ctx, &[f32::NAN, 0.0, 0.0, 0.0]).unwrap();
                    let state = RangerParamState::from_host_weights(&ctx, &initial).unwrap();
                    let half = if half_mode { Some(FtHalfMoments::new(&ctx, &state, sgd).unwrap()) } else { None };
                    let params = RangerUpdateParams { sgd_momentum: sgd.then_some(0.0),
                        radam: RAdamUpdateParams { step, learning_rate: 0.01, decay: 0.0,
                            min_weight: -1.0, max_weight: 1.0, ..Default::default() },
                        ..Default::default() };
                    ranger_update_device_with_half_moments(&ctx, params, RangerDeviceStateMut {
                        gradients: &gradients, weights: &weights, momentum: &state.momentum,
                        velocity: &state.velocity, slow_params: &state.slow_params,
                    }, half.as_ref()).unwrap();
                    let actual = weights.download(&ctx).unwrap();
                    assert!(actual[0].is_nan(), "sgd={sgd} half={half_mode} step={step}: {actual:?}");
                    assert_eq!(actual[1], 1.0);
                    assert_eq!(actual[2], -1.0);
                }
            }
        }
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sgd_preserves_small_weight_decay_and_discards_clipped_remainder() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let w = F32Buffer::from_host(&ctx, &[1.0, 1.0]).unwrap();
        let g = F32Buffer::new(&ctx, 2).unwrap();
        let state = RangerParamState::from_host_weights(&ctx, &[1.0, 1.0]).unwrap();
        let params = RangerUpdateParams { sgd_momentum: Some(0.0),
            radam: RAdamUpdateParams { learning_rate: 0.001, decay: 0.00001,
                min_weight: -1.0, max_weight: 1.0, ..Default::default() },
            ..Default::default() };
        for _ in 0..1000 {
            g.upload(&ctx, &[0.0, -0.00002]).unwrap();
            ranger_update_device(&ctx, params, RangerDeviceStateMut { gradients: &g, weights: &w,
                momentum: &state.momentum, velocity: &state.velocity, slow_params: &state.slow_params }).unwrap();
        }
        let actual = w.download(&ctx).unwrap();
        let expected = (1.0f64 - 0.001f32 as f64 * 0.00001f32 as f64).powi(1000) as f32;
        assert!((actual[0] - expected).abs() <= f32::EPSILON);
        assert_eq!(actual[1], 1.0);
        assert_eq!(state.velocity.download(&ctx).unwrap()[1], 0.0);
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn tatara_sgd_matches_ema_reference_with_fp32_and_fp16_state() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        for half_mode in [false, true] {
            let initial = [0.4f32, -0.8, 0.1, 0.0];
            let w = F32Buffer::from_host(&ctx, &initial).unwrap();
            let g = F32Buffer::new(&ctx, initial.len()).unwrap();
            let state = RangerParamState::from_host_weights(&ctx, &initial).unwrap();
            let half = half_mode.then(|| FtHalfMoments::new(&ctx, &state, false).unwrap());
            let mut expected = initial;
            let mut ema = [0.0f32; 4];
            for step in 1..=8 {
                let grad = [0.0001f32, -0.0002, step as f32 * 0.00001, -0.0003];
                g.upload(&ctx, &grad).unwrap();
                let p = RangerUpdateParams { sgd_momentum: Some(0.9), tatara_sgd: true,
                    radam: RAdamUpdateParams { step, gradient_factor: 0.5, learning_rate: 0.05,
                        decay: 0.01, min_weight: -1.0, max_weight: 1.0, ..Default::default() },
                    ..Default::default() };
                ranger_update_device_with_half_moments(&ctx, p, RangerDeviceStateMut {
                    gradients: &g, weights: &w, momentum: &state.momentum,
                    velocity: &state.velocity, slow_params: &state.slow_params,
                }, half.as_ref()).unwrap();
                for i in 0..4 {
                    ema[i] = 0.9 * ema[i] + (1.0 - 0.9) * (0.5 * grad[i]);
                    expected[i] = (expected[i] * (1.0 - 0.05 * 0.01) - 0.5 * ema[i]).clamp(-1.0, 1.0);
                }
                if let Some(half) = &half {
                    half.decode(&ctx, &state).unwrap();
                    ema.copy_from_slice(&state.momentum.download(&ctx).unwrap());
                }
            }
            for (a,b) in w.download(&ctx).unwrap().iter().zip(expected) { assert!((a-b).abs() < 1e-6, "half={half_mode}: {a} != {b}"); }
            assert!(state.velocity.download(&ctx).unwrap().iter().all(|&v| v == 0.0));
            assert!(g.download(&ctx).unwrap().iter().all(|&v| v == 0.0));
        }
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sgd_momentum_matches_reference_over_multiple_updates() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let mut weights = vec![0.4f32, -0.8, 0.1, 0.0];
        let mut moments = vec![0.0f32; weights.len()];
        let w = F32Buffer::from_host(&ctx, &weights).unwrap();
        let m = F32Buffer::from_host(&ctx, &moments).unwrap();
        let g = F32Buffer::new(&ctx, weights.len()).unwrap();
        let v = F32Buffer::from_host(&ctx, &vec![0.0; weights.len()]).unwrap();
        let slow = F32Buffer::from_host(&ctx, &weights).unwrap();
        for step in 1..=4 {
            let grad = vec![0.7f32, -0.1, step as f32 * 0.2, -0.3];
            g.upload(&ctx, &grad).unwrap();
            let params = RangerUpdateParams { sgd_momentum: Some(0.9),
                radam: RAdamUpdateParams { step, learning_rate: 0.05, gradient_factor: 0.5,
                    decay: 0.01, min_weight: -1.0, max_weight: 1.0, ..Default::default() },
                ..Default::default() };
            ranger_update_device(&ctx, params, RangerDeviceStateMut { gradients: &g, weights: &w,
                momentum: &m, velocity: &v, slow_params: &slow }).unwrap();
            for i in 0..weights.len() {
                moments[i] = 0.9 * moments[i] + 0.5 * grad[i];
                weights[i] = (weights[i] * (1.0 - 0.05 * 0.01) - 0.05 * moments[i]).clamp(-1.0, 1.0);
            }
        }
        for (a,b) in w.download(&ctx).unwrap().iter().zip(weights.iter()) { assert!((a-b).abs() < 1e-6); }
        for (a,b) in m.download(&ctx).unwrap().iter().zip(moments.iter()) { assert!((a-b).abs() < 1e-6); }
        assert!(g.download(&ctx).unwrap().iter().all(|&x| x == 0.0));
        let g = F32Buffer::from_host(&ctx, &[f32::NAN]).unwrap();
        let w = F32Buffer::from_host(&ctx, &[1.0]).unwrap();
        let m = F32Buffer::from_host(&ctx, &[0.0]).unwrap();
        let v = F32Buffer::from_host(&ctx, &[0.0]).unwrap();
        let slow = F32Buffer::from_host(&ctx, &[1.0]).unwrap();
        let params = RangerUpdateParams { sgd_momentum: Some(0.9),
            radam: RAdamUpdateParams { min_weight: -f32::MAX, max_weight: f32::MAX, ..Default::default() },
            ..Default::default() };
        ranger_update_device(&ctx, params, RangerDeviceStateMut { gradients: &g, weights: &w,
            momentum: &m, velocity: &v, slow_params: &slow }).unwrap();
        assert!(w.download(&ctx).unwrap()[0].is_nan());
    }
    #[test]
    #[ignore = "requires a CUDA GPU and the full HalfKA_hm2 FT allocation"]
    fn fp16_ft_activations_remain_correct_for_public_workspaces() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let shape = SfnnForwardShape {
            input_size: 73305, ft_size: 2304, l1_hidden: 15, l1_skip: true, l2_size: 64,
            num_stacks: 8, l1_group_count: 1, l1_common_size: 0, l1_shard_size: 0,
            factorizer_king_axis_dim: 0, factorizer_hand_axis_dim: 0, factorizer_progress_axis: false,
            factorizer_king_hand_pair: false, factorizer_king_progress_pair: false, factorizer_hand_progress_pair: false,
        };
        let weights = SfnnForwardDeviceWeights::new_dense(&ctx, shape).unwrap();
        weights.l0w.fill(&ctx, 0.0).unwrap(); weights.l0b.fill(&ctx, 0.2501).unwrap();
        weights.l1w.fill(&ctx, 0.001).unwrap(); weights.l1b.fill(&ctx, 0.1).unwrap();
        weights.l2w.fill(&ctx, 0.001).unwrap(); weights.l2b.fill(&ctx, 0.1).unwrap();
        weights.l3w.fill(&ctx, 0.001).unwrap(); weights.l3b.fill(&ctx, 0.0).unwrap();
        let indices = vec![0; 1024];
        let batch = SfnnForwardDeviceBatch::from_host(&ctx, SfnnForwardHostBatch {
            stm_indices: &indices, nstm_indices: &indices, buckets: &indices, batch_size: 1024, max_active: 1,
        }).unwrap();
        let a = SfnnForwardWorkspace::new(&ctx, SfnnForwardWorkspaceLayout::new(shape, 1024)).unwrap();
        let b = SfnnForwardWorkspace::new(&ctx, SfnnForwardWorkspaceLayout::new(shape, 1024)).unwrap();
        let backward = SfnnBackwardWorkspace::new(&ctx, SfnnBackwardWorkspaceLayout::new(shape, 1024, 1)).unwrap();
        let loss = ScalarLossWorkspace::new(&ctx, ScalarLossWorkspaceLayout::new(1024)).unwrap();
        loss.mean_output_gradients.fill(&ctx, 1.0 / 1024.0).unwrap();
        a.stm_l0.fill(&ctx, -99.0).unwrap(); a.nstm_l0.fill(&ctx, -99.0).unwrap();
        ctx.set_sfnn_ft_fp16(true).unwrap(); ctx.set_sfnn_ft_fp16_grad(true).unwrap();
        ctx.set_sfnn_ft_fp16_act(true).unwrap();
        sfnn_forward_device(&ctx, &batch, &weights, &a).unwrap();
        assert_eq!(a.stm_l0.download(&ctx).unwrap()[0], 0.25);
        assert_eq!(a.nstm_l0.download(&ctx).unwrap()[0], 0.25);
        sfnn_backward_device(&ctx, &batch, &weights, &a, &loss, &backward).unwrap();
        let generic = backward.l0b_gradients.download(&ctx).unwrap()[0];
        assert!(generic > 0.0, "generic FT backward used stale activations");
        backward.l0b_gradients.fill(&ctx, 0.0).unwrap();
        sfnn_backward_train_device(&ctx, &batch, &weights, &a, &loss, &backward).unwrap();
        let expected = backward.l0b_gradients.download(&ctx).unwrap()[0];
        assert!((expected - generic).abs() < 1e-6);
        backward.l0b_gradients.fill(&ctx, 0.0).unwrap();
        sfnn_forward_device(&ctx, &batch, &weights, &a).unwrap();
        weights.l0b.fill(&ctx, 0.7501).unwrap();
        sfnn_forward_device(&ctx, &batch, &weights, &b).unwrap();
        weights.l0b.fill(&ctx, 0.2501).unwrap();
        sfnn_backward_train_device(&ctx, &batch, &weights, &a, &loss, &backward).unwrap();
        let interleaved = backward.l0b_gradients.download(&ctx).unwrap()[0];
        assert!((interleaved - expected).abs() < 1e-6, "workspace A used workspace B's cached activations: {interleaved} vs {expected}");
        unsafe extern "C" {
            fn bulletou_test_sfnn_ft_fp16_scratch_sizes(ctx: *mut ffi::BulletOuCudaCppContext,
                weights: *mut usize, gradients: *mut usize, activations: *mut usize) -> i32;
        }
        let sizes = || {
            let (mut w, mut g, mut a) = (0, 0, 0);
            assert_eq!(unsafe { bulletou_test_sfnn_ft_fp16_scratch_sizes(ctx.as_ptr(), &mut w, &mut g, &mut a) }, 0);
            (w, g, a)
        };
        let allocated = sizes();
        assert!(allocated.0 > 0 && allocated.1 > 0 && allocated.2 > 0);
        assert!(ctx.release_sfnn_ft_fp16_scratch(true, true, true).is_err());
        assert_eq!(sizes(), allocated);
        ctx.set_sfnn_ft_fp16_act(false).unwrap();
        ctx.release_sfnn_ft_fp16_scratch(false, false, true).unwrap();
        assert_eq!(sizes(), (allocated.0, allocated.1, 0));
        ctx.set_sfnn_ft_fp16_grad(false).unwrap(); ctx.set_sfnn_ft_fp16(false).unwrap();
        ctx.release_sfnn_ft_fp16_scratch(true, true, true).unwrap();
        assert_eq!(sizes(), (0, 0, 0));
        ctx.set_sfnn_ft_fp16(true).unwrap(); ctx.set_sfnn_ft_fp16_grad(true).unwrap();
        ctx.set_sfnn_ft_fp16_act(true).unwrap();
        sfnn_forward_device(&ctx, &batch, &weights, &a).unwrap();
        sfnn_backward_train_device(&ctx, &batch, &weights, &a, &loss, &backward).unwrap();
        assert!(sizes().0 > 0 && sizes().1 > 0 && sizes().2 > 0);
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn l1_bucket_fold_matches_reference_at_full_width() {
        use super::*;
        unsafe extern "C" {
            fn bulletou_test_l1_bucket_fold(ctx: *mut ffi::BulletOuCudaCppContext,
                w: *mut ffi::BulletOuCudaCppF32Buffer, shared: *mut ffi::BulletOuCudaCppF32Buffer,
                axis: *mut ffi::BulletOuCudaCppF32Buffer, gates: *mut ffi::BulletOuCudaCppF32Buffer,
                confidence: *mut ffi::BulletOuCudaCppF32Buffer, out: *mut ffi::BulletOuCudaCppF32Buffer,
                packed: *mut ffi::BulletOuCudaCppI32Buffer, fast: i32) -> i32;
        }
        let ctx = Context::new(0).unwrap();
        let cells = 2304 * 16;
        let values = |n: usize, scale: f32| (0..n).map(|i| ((i*97%511) as f32 - 255.0)*scale).collect::<Vec<_>>();
        let mut raw_weights = values(36*cells, 0.0008);
        raw_weights[cells] = 100.0;
        raw_weights[cells + 1] = -100.0;
        let w = F32Buffer::from_host(&ctx, &raw_weights).unwrap();
        let shared = F32Buffer::from_host(&ctx, &values(cells, 0.0007)).unwrap();
        let axis = F32Buffer::from_host(&ctx, &values(46*cells, 0.0006)).unwrap();
        let gates = F32Buffer::from_host(&ctx, &(0..36).map(|i| (i%7) as f32/6.0).collect::<Vec<_>>()).unwrap();
        let confidence = F32Buffer::from_host(&ctx, &(0..46).map(|i| (i%9) as f32/8.0).collect::<Vec<_>>()).unwrap();
        let a = F32Buffer::new(&ctx, 36*cells).unwrap();
        let b = F32Buffer::new(&ctx, 36*cells).unwrap();
        let c = F32Buffer::new(&ctx, 36*cells).unwrap();
        let packed = I32Buffer::new(&ctx, 36*cells/4).unwrap();
        let packed_tiled = I32Buffer::new(&ctx, 36*cells/4).unwrap();
        for (out, fast) in [(&a, 0), (&b, 1), (&c, 2)] {
            check(unsafe { bulletou_test_l1_bucket_fold(ctx.as_ptr(),w.as_ptr(),shared.as_ptr(),axis.as_ptr(),
                gates.as_ptr(),confidence.as_ptr(),out.as_ptr(),
                if fast == 1 { packed.as_ptr() } else if fast == 2 { packed_tiled.as_ptr() } else { std::ptr::null_mut() },fast) }).unwrap();
        }
        let a = a.download(&ctx).unwrap();
        let b = b.download(&ctx).unwrap();
        let c = c.download(&ctx).unwrap();
        assert_eq!(packed.download(&ctx).unwrap(), packed_tiled.download(&ctx).unwrap());
        assert_eq!(a.iter().map(|v|v.to_bits()).collect::<Vec<_>>(), c.iter().map(|v|v.to_bits()).collect::<Vec<_>>());
        assert!(a.iter().any(|&v| v != 0.0));
        assert!(a.iter().any(|&v| v == 127.0 / 64.0));
        assert!(a.iter().any(|&v| v == -2.0));
        assert_eq!(a.iter().map(|v|v.to_bits()).collect::<Vec<_>>(), b.iter().map(|v|v.to_bits()).collect::<Vec<_>>());
        for (i, (&actual, chunk)) in packed.download(&ctx).unwrap().iter().zip(a.chunks_exact(4)).enumerate() {
            let mut expected = 0u32;
            for (j, &v) in chunk.iter().enumerate() {
                expected |= (((v * 64.0).round() as i32 as u32) & 255) << (8 * j);
            }
            assert_eq!(actual as u32, expected, "packed word {i}");
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn zero_radam_update_skip_matches_reference() {
        use super::*;
        struct Reset;
        impl Drop for Reset { fn drop(&mut self) { unsafe {
            std::env::remove_var("BULLETOU_ZERO_UPDATE_TEST");
            std::env::remove_var("BULLETOU_ZERO_UPDATE_REFERENCE");
        } } }
        let _reset = Reset;
        let ctx = Context::new(0).unwrap();
        let n = 128;
        let mut weights: Vec<f32> = (0..n).map(|i| 0.1 + i as f32 * 0.002).collect();
        weights[4] = 2.0; weights[8] = -0.0; weights[12] = f32::from_bits(1);
        let mut grad = vec![0.0; n]; grad[16] = -0.0; grad[20] = 0.1;
        let mut momentum = vec![0.0; n]; momentum[24] = 0.2;
        let mut velocity = vec![0.0; n]; velocity[28] = 0.3;
        for step in [1, 6, 12] {
            let mut results = Vec::new();
            for reference in [false, true] {
                unsafe { std::env::set_var("BULLETOU_ZERO_UPDATE_TEST", "1");
                    if reference { std::env::set_var("BULLETOU_ZERO_UPDATE_REFERENCE", "1"); }
                    else { std::env::remove_var("BULLETOU_ZERO_UPDATE_REFERENCE"); } }
                let w = F32Buffer::from_host(&ctx, &weights).unwrap();
                let g = F32Buffer::from_host(&ctx, &grad).unwrap();
                let state = RangerParamState::from_host_state(&ctx, n, RangerParamHostState {
                    momentum: &momentum, velocity: &velocity, slow_params: &weights }).unwrap();
                let params = RangerUpdateParams { radam: RAdamUpdateParams { step, min_weight: -1.0, max_weight: 1.0, ..Default::default() }, ..Default::default() };
                ranger_update_device(&ctx, params, RangerDeviceStateMut { gradients: &g, weights: &w,
                    momentum: &state.momentum, velocity: &state.velocity, slow_params: &state.slow_params }).unwrap();
                let data = state.download(&ctx).unwrap();
                results.push([w.download(&ctx).unwrap(), g.download(&ctx).unwrap(), data.momentum, data.velocity, data.slow_params]
                    .map(|v| v.into_iter().map(f32::to_bits).collect::<Vec<_>>()));
            }
            assert_eq!(results[0], results[1], "step {step}");
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn ft_half_moments_update_roundtrip_and_clip() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let n = 64usize;
        let initial: Vec<f32> = (0..n).map(|i| i as f32 * 0.001).collect();
        let state = RangerParamState::from_host_weights(&ctx, &initial).unwrap();
        let half = FtHalfMoments::new(&ctx, &state, false).unwrap();
        let actual_weights = F32Buffer::from_host(&ctx, &initial).unwrap();
        let reference_weights = F32Buffer::from_host(&ctx, &initial).unwrap();
        let actual_grad = F32Buffer::new(&ctx, n).unwrap();
        let reference_grad = F32Buffer::new(&ctx, n).unwrap();
        let reference_state = RangerParamState::from_host_weights(&ctx, &initial).unwrap();
        for step in 1..=12 {
            half.decode(&ctx, &state).unwrap();
            let decoded = state.download(&ctx).unwrap();
            reference_state.upload(&ctx, n, RangerParamHostState { momentum: &decoded.momentum,
                velocity: &decoded.velocity, slow_params: &decoded.slow_params }).unwrap();
            reference_weights.copy_from(&ctx, &actual_weights).unwrap();
            let grad: Vec<f32> = (0..n).map(|i| ((i * 23 % 29) as f32 - 14.0) * 1e-7).collect();
            actual_grad.upload(&ctx, &grad).unwrap(); reference_grad.upload(&ctx, &grad).unwrap();
            let params = RangerUpdateParams { radam: RAdamUpdateParams { step, ..Default::default() }, ..Default::default() };
            ranger_update_device_with_half_moments(&ctx, params, RangerDeviceStateMut { gradients: &actual_grad,
                weights: &actual_weights, momentum: &state.momentum, velocity: &state.velocity, slow_params: &state.slow_params }, Some(&half)).unwrap();
            ranger_update_device(&ctx, params, RangerDeviceStateMut { gradients: &reference_grad,
                weights: &reference_weights, momentum: &reference_state.momentum, velocity: &reference_state.velocity,
                slow_params: &reference_state.slow_params }).unwrap();
            assert_eq!(actual_weights.download(&ctx).unwrap(), reference_weights.download(&ctx).unwrap());
            assert_eq!(state.slow_params.download(&ctx).unwrap(), reference_state.slow_params.download(&ctx).unwrap());
            assert!(actual_grad.download(&ctx).unwrap().iter().all(|&g| g == 0.0));
        }
        assert_eq!(half.take_clipped(&ctx).unwrap(), 0);
        let big = vec![1.0; n];
        let state = RangerParamState::from_host_state(&ctx, n, RangerParamHostState {
            momentum: &big, velocity: &big, slow_params: &initial }).unwrap();
        let clipped = FtHalfMoments::new(&ctx, &state, false).unwrap();
        assert_eq!(clipped.take_clipped(&ctx).unwrap(), (2*n) as u64);
        assert_eq!(clipped.take_clipped(&ctx).unwrap(), 0);
        clipped.decode(&ctx, &state).unwrap();
        let data = state.download(&ctx).unwrap();
        assert!(data.momentum.iter().all(|&x| x == 65504.0 / 268435456.0));
        assert!(data.velocity.iter().all(|&x| x == 65504.0 / 1099511627776.0));
        let mut anomalies = vec![0.0; n];
        anomalies[0] = f32::NAN;
        anomalies[1] = f32::INFINITY;
        let state = RangerParamState::from_host_state(&ctx, n, RangerParamHostState {
            momentum: &anomalies, velocity: &vec![0.0; n], slow_params: &initial }).unwrap();
        let half = FtHalfMoments::new(&ctx, &state, false).unwrap();
        assert_eq!(half.take_counts(&ctx).unwrap(), [1, 1]);
        assert_eq!(half.take_counts(&ctx).unwrap(), [0, 0]);
        half.decode(&ctx, &state).unwrap();
        assert!(state.download(&ctx).unwrap().momentum[0].is_nan());
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn ft_half_moment_counter_shards_preserve_counts_and_reset() {
        let ctx = Context::new(0).unwrap();
        let n = 80_000;
        let mut m = vec![0.0; n];
        let mut v = vec![0.0; n];
        for i in 0..n {
            if i % 3 == 0 { m[i] = f32::INFINITY; }
            if i % 7 == 0 { v[i] = f32::NAN; }
        }
        let zeros = vec![0.0; n];
        let state = RangerParamState::from_host_state(&ctx, n, RangerParamHostState {
            momentum: &m, velocity: &v, slow_params: &zeros }).unwrap();
        let half = FtHalfMoments::new(&ctx, &state, false).unwrap();
        assert_eq!(half.take_counts(&ctx).unwrap(), [m.iter().filter(|x| x.is_infinite()).count() as u64,
            v.iter().filter(|x| x.is_nan()).count() as u64]);
        assert_eq!(half.take_counts(&ctx).unwrap(), [0, 0]);
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sgd_ft_half_moments_matches_fp32_step_and_checkpoint_roundtrip() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let n = 64;
        let initial: Vec<f32> = (0..n).map(|i| (i as f32 - 32.0) * 0.001).collect();
        let state = RangerParamState::from_host_weights(&ctx, &initial).unwrap();
        let half = FtHalfMoments::new(&ctx, &state, true).unwrap();
        let w = F32Buffer::from_host(&ctx, &initial).unwrap();
        let reference_w = F32Buffer::from_host(&ctx, &initial).unwrap();
        let g = F32Buffer::new(&ctx, n).unwrap();
        let reference_g = F32Buffer::new(&ctx, n).unwrap();
        let reference_state = RangerParamState::from_host_weights(&ctx, &initial).unwrap();
        for step in 1..=12 {
            half.decode(&ctx, &state).unwrap();
            let decoded = state.download(&ctx).unwrap();
            reference_state.upload(&ctx, n, RangerParamHostState { momentum: &decoded.momentum,
                velocity: &decoded.velocity, slow_params: &decoded.slow_params }).unwrap();
            reference_w.copy_from(&ctx, &w).unwrap();
            let grad: Vec<f32> = (0..n).map(|i| ((i * 23 % 29) as f32 - 14.0) * 1e-6).collect();
            g.upload(&ctx, &grad).unwrap();
            reference_g.upload(&ctx, &grad).unwrap();
            let params = RangerUpdateParams { sgd_momentum: Some(0.9),
                radam: RAdamUpdateParams { step, learning_rate: 0.01, gradient_factor: 0.5,
                    decay: 0.01, min_weight: -1.0, max_weight: 1.0, ..Default::default() },
                ..Default::default() };
            ranger_update_device_with_half_moments(&ctx, params, RangerDeviceStateMut { gradients: &g,
                weights: &w, momentum: &state.momentum, velocity: &state.velocity, slow_params: &state.slow_params }, Some(&half)).unwrap();
            ranger_update_device(&ctx, params, RangerDeviceStateMut { gradients: &reference_g,
                weights: &reference_w, momentum: &reference_state.momentum, velocity: &reference_state.velocity,
                slow_params: &reference_state.slow_params }).unwrap();
            for (actual, expected) in w.download(&ctx).unwrap().iter().zip(reference_w.download(&ctx).unwrap()) {
                assert!((actual - expected).abs() < 1e-7);
            }
            assert!(g.download(&ctx).unwrap().iter().all(|&x| x == 0.0));
        }
        assert_eq!(half.take_clipped(&ctx).unwrap(), 0);
        half.decode(&ctx, &state).unwrap();
        let saved = state.download(&ctx).unwrap();
        let restored = RangerParamState::from_host_state(&ctx, n, RangerParamHostState {
            momentum: &saved.momentum, velocity: &saved.velocity, slow_params: &saved.slow_params }).unwrap();
        let restored_half = FtHalfMoments::new(&ctx, &restored, true).unwrap();
        restored_half.decode(&ctx, &restored).unwrap();
        assert_eq!(saved.momentum, restored.download(&ctx).unwrap().momentum);
        let large = vec![1.0; n];
        let clipped_state = RangerParamState::from_host_state(&ctx, n, RangerParamHostState {
            momentum: &large, velocity: &vec![0.0; n], slow_params: &initial }).unwrap();
        let clipped = FtHalfMoments::new(&ctx, &clipped_state, true).unwrap();
        assert_eq!(clipped.take_clipped(&ctx).unwrap(), n as u64);
        clipped.decode(&ctx, &clipped_state).unwrap();
        assert!(clipped_state.download(&ctx).unwrap().momentum.iter().all(|&x| x == 65504.0 / 262144.0));
        let big_gradient = vec![1.0; n];
        g.upload(&ctx, &big_gradient).unwrap();
        let params = RangerUpdateParams { sgd_momentum: Some(0.9), ..Default::default() };
        ranger_update_device_with_half_moments(&ctx, params, RangerDeviceStateMut { gradients: &g,
            weights: &w, momentum: &state.momentum, velocity: &state.velocity, slow_params: &state.slow_params }, Some(&half)).unwrap();
        assert_eq!(half.take_clipped(&ctx).unwrap(), n as u64);
        assert_eq!(half.take_clipped(&ctx).unwrap(), 0);
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn half_ft_crelu_ste_uses_pre_round_boundary() {
        let ctx=Context::new(0).unwrap();
        let (batch,width,stacks)=(4usize,2usize,1usize);
        let mut dy_values=vec![0.0;batch*16];
        for i in 0..batch {dy_values[i*16]=1e-5;}
        let mut weight_values=vec![0.0;stacks*16*width]; weight_values[0]=1.0; weight_values[1]=1.0;
        let dy=F32Buffer::from_host(&ctx,&dy_values).unwrap();
        let weights=F32Buffer::from_host(&ctx,&weight_values).unwrap();
        // First sample rounds 0.9999 to half 1 but is inside CReLU; second
        // sample is genuinely saturated. Each perspective uses the same data.
        let activations=F32Buffer::from_host(&ctx,&[0.9999,0.5,1.0,0.5,1e-8,0.5,0.0,0.5,
            0.9999,0.5,1.0,0.5,1e-8,0.5,0.0,0.5]).unwrap();
        let buckets=I32Buffer::from_host(&ctx,&[0,0,0,0]).unwrap();
        for fused in [0,1,2] {
            let out=F32Buffer::new(&ctx,2*batch*width).unwrap();
            let bias=F32Buffer::new(&ctx,width).unwrap(); bias.fill(&ctx,0.0).unwrap();
            check(unsafe {ffi::bulletou_test_l1_to_ft_half_gradient(ctx.as_ptr(),dy.as_ptr(),weights.as_ptr(),
                buckets.as_ptr(),activations.as_ptr(),out.as_ptr(),bias.as_ptr(),batch,width,stacks,fused)}).unwrap();
            let actual=out.download(&ctx).unwrap();
            assert!(actual[0]>0.0 && actual[8]>0.0,"inside CReLU lost its gradient: {actual:?}");
            assert_eq!(actual[2],0.0,"saturated activation must have zero gradient");
            assert!(actual[4]>0.0 && actual[12]>0.0,"positive value rounded to zero lost its gradient: {actual:?}");
            assert_eq!(actual[6],0.0,"zero activation must have zero gradient");
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn fused_l1_ft_half_gradient_matches_separate_kernels() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let (batch, width, stacks) = (1027usize, 2304usize, 8usize);
        let dy: Vec<f32> = (0..batch*16).map(|i| if i / 16 == 2 { 1.0 } else { ((i * 73 % 101) as f32 - 50.0) * 0.000003 }).collect();
        let weights: Vec<f32> = (0..stacks*16*width).map(|i| ((i * 31 % 127) as f32 - 63.0) / 128.0).collect();
        let activations: Vec<f32> = (0..2*batch*width).map(|i| match i % 23 {
            0 => 0.0, 1 => 1.0, 2 => 0.9999, _ => (i % 997) as f32 / 997.0
        }).collect();
        let buckets: Vec<i32> = (0..batch).map(|i| match i { 0 => -1, 1 => stacks as i32, _ => (i % stacks) as i32 }).collect();
        let dy = F32Buffer::from_host(&ctx, &dy).unwrap();
        let weights = F32Buffer::from_host(&ctx, &weights).unwrap();
        let activations = F32Buffer::from_host(&ctx, &activations).unwrap();
        let buckets = I32Buffer::from_host(&ctx, &buckets).unwrap();
        let mut results = Vec::new();
        let mut biases = Vec::new();
        for fused in [0, 1, 2] {
            let result = F32Buffer::new(&ctx, 2*batch*width).unwrap();
            let bias = F32Buffer::new(&ctx, width).unwrap();
            bias.fill(&ctx, 0.0).unwrap();
            check(unsafe { ffi::bulletou_test_l1_to_ft_half_gradient(ctx.as_ptr(), dy.as_ptr(), weights.as_ptr(),
                buckets.as_ptr(), activations.as_ptr(), result.as_ptr(), bias.as_ptr(), batch, width, stacks, fused) }).unwrap();
            results.push(result.download(&ctx).unwrap());
            biases.push(bias.download(&ctx).unwrap());
        }
        assert_eq!(results[0], results[1]);
        assert_eq!(results[0], results[2]);
        for bias in &biases[1..] {
            for (old, new) in biases[0].iter().zip(bias) {
                assert!((old - new).abs() <= 1e-5, "bias {old} != {new}");
            }
        }
        unsafe extern "C" {
            fn bulletou_test_l1_to_ft_f32_gradient(ctx: *mut ffi::BulletOuCudaCppContext,
                dy: *mut ffi::BulletOuCudaCppF32Buffer, weights: *mut ffi::BulletOuCudaCppF32Buffer,
                buckets: *mut ffi::BulletOuCudaCppI32Buffer, activations: *mut ffi::BulletOuCudaCppF32Buffer,
                result: *mut ffi::BulletOuCudaCppF32Buffer, bias: *mut ffi::BulletOuCudaCppF32Buffer,
                batch: usize, width: usize, stacks: usize, fused: i32) -> i32;
        }
        let mut fp32_results = Vec::new(); let mut fp32_biases = Vec::new();
        for fused in [0, 1] {
            let result = F32Buffer::new(&ctx, 2 * batch * width).unwrap();
            let bias = F32Buffer::from_host(&ctx, &vec![0.1; width]).unwrap();
            for _ in 0..2 {
                assert_eq!(unsafe { bulletou_test_l1_to_ft_f32_gradient(ctx.as_ptr(), dy.as_ptr(), weights.as_ptr(),
                    buckets.as_ptr(), activations.as_ptr(), result.as_ptr(), bias.as_ptr(), batch, width, stacks, fused) }, 0);
            }
            fp32_results.push(result.download(&ctx).unwrap()); fp32_biases.push(bias.download(&ctx).unwrap());
        }
        for (old, new) in fp32_results[0].iter().zip(&fp32_results[1]) {
            assert!((old - new).abs() <= 1e-6, "FT gradient {old} != {new}");
        }
        for (old, new) in fp32_biases[0].iter().zip(&fp32_biases[1]) {
            assert!((old - new).abs() <= 1e-5, "FT bias {old} != {new}");
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn qat_packed_l1_matches_scalar_integer_reference() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let (batch, outputs, stacks) = (19usize, 16usize, 3usize);
        for inputs in [4usize, 12, 2304] {
            let values: Vec<f32> = (0..batch*inputs).map(|i| {
                let n = ((i*37) % 128) as f32;
                let base = n / 127.0;
                match i % 5 {
                    0 => f32::from_bits(base.to_bits().saturating_sub(1)),
                    1 => f32::from_bits(base.to_bits().saturating_add(1)),
                    2 => -0.25,
                    3 => 1.25,
                    _ => base,
                }
            }).collect();
            let weight_int: Vec<i32> = (0..stacks*outputs*inputs).map(|i| ((i*73 % 256) as i32) - 128).collect();
            let weights: Vec<f32> = weight_int.iter().map(|&v| v as f32 / 64.0).collect();
            let bias: Vec<i32> = (0..stacks*outputs).map(|i| match i % 3 { 0 => 2_147_483_000, 1 => -2_147_483_000, _ => (i as i32)*19 }).collect();
            let buckets: Vec<i32> = (0..batch).map(|i| if i == 0 { -1 } else if i == 1 { stacks as i32 } else { (i % stacks) as i32 }).collect();
            let weights_gpu = F32Buffer::from_host(&ctx, &weights).unwrap();
            let bias_gpu = I32Buffer::from_host(&ctx, &bias).unwrap();
            let buckets_gpu = I32Buffer::from_host(&ctx, &buckets).unwrap();
            let a = F32Buffer::from_host(&ctx, &values).unwrap();
            let b = F32Buffer::from_host(&ctx, &values).unwrap();
            let c = F32Buffer::from_host(&ctx, &values).unwrap();
            let scalar_out = F32Buffer::new(&ctx, batch*outputs).unwrap();
            let packed_out = F32Buffer::new(&ctx, batch*outputs).unwrap();
            let tiled_out = F32Buffer::new(&ctx, batch*outputs).unwrap();
            let scalar_raw = I32Buffer::new(&ctx, batch*outputs).unwrap();
            let packed_raw = I32Buffer::new(&ctx, batch*outputs).unwrap();
            let tiled_raw = I32Buffer::new(&ctx, batch*outputs).unwrap();
            for (x, out, raw, mode) in [(&a, &scalar_out, &scalar_raw, 0), (&b, &packed_out, &packed_raw, 1), (&c, &tiled_out, &tiled_raw, 2)] {
                check(unsafe { ffi::bulletou_test_qat_packed_l1(ctx.as_ptr(), x.as_ptr(), weights_gpu.as_ptr(),
                    bias_gpu.as_ptr(), buckets_gpu.as_ptr(), out.as_ptr(), raw.as_ptr(),
                    batch, inputs, outputs, stacks, mode) }).unwrap();
            }
            assert_eq!(a.download(&ctx).unwrap(), b.download(&ctx).unwrap());
            assert_eq!(a.download(&ctx).unwrap(), c.download(&ctx).unwrap());
            let scalar_raw = scalar_raw.download(&ctx).unwrap();
            let packed_raw = packed_raw.download(&ctx).unwrap();
            assert_eq!(scalar_raw, packed_raw);
            assert_eq!(scalar_raw, tiled_raw.download(&ctx).unwrap());
            assert_eq!(scalar_out.download(&ctx).unwrap(), packed_out.download(&ctx).unwrap());
            assert_eq!(scalar_out.download(&ctx).unwrap(), tiled_out.download(&ctx).unwrap());
            for sample in 0..batch {
                for unit in 0..outputs {
                    let bucket = buckets[sample];
                    let expected = if bucket < 0 || bucket as usize >= stacks { 0 } else {
                        let base = (bucket as usize*outputs+unit)*inputs;
                        let sum: i64 = (0..inputs).map(|j| {
                            let x = (f64::from(values[sample*inputs+j]) * 127.0).clamp(0.0,127.0).floor() as i64;
                            x * i64::from(weight_int[base+j])
                        }).sum();
                        (sum + i64::from(bias[bucket as usize*outputs+unit])) as i32
                    };
                    assert_eq!(packed_raw[sample*outputs+unit], expected);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn qat_bucket_tiled_l1_matches_packed_for_648_sparse_buckets() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let (batch, inputs, outputs, stacks) = (1093usize, 2304usize, 16usize, 648usize);
        let values: Vec<f32> = (0..batch * inputs).map(|i| ((i * 17 % 128) as f32) / 127.0).collect();
        let weights: Vec<f32> = (0..stacks * outputs * inputs)
            .map(|i| ((i * 73 % 256) as i32 - 128) as f32 / 64.0).collect();
        let bias: Vec<i32> = (0..stacks * outputs).map(|i| i as i32 * 17 - 500).collect();
        let buckets: Vec<i32> = (0..batch).map(|i| match i % 7 {
            0 => -1, 1 => stacks as i32, 2 | 3 | 4 => 42, _ => (i % stacks) as i32,
        }).collect();
        let weights_gpu = F32Buffer::from_host(&ctx, &weights).unwrap();
        let bias_gpu = I32Buffer::from_host(&ctx, &bias).unwrap();
        let buckets_gpu = I32Buffer::from_host(&ctx, &buckets).unwrap();
        let a = F32Buffer::from_host(&ctx, &values).unwrap();
        let b = F32Buffer::from_host(&ctx, &values).unwrap();
        let out_a = F32Buffer::new(&ctx, batch * outputs).unwrap();
        let out_b = F32Buffer::new(&ctx, batch * outputs).unwrap();
        let raw_a = I32Buffer::new(&ctx, batch * outputs).unwrap();
        let raw_b = I32Buffer::new(&ctx, batch * outputs).unwrap();
        for (x, out, raw, mode) in [(&a, &out_a, &raw_a, 1), (&b, &out_b, &raw_b, 2)] {
            check(unsafe { ffi::bulletou_test_qat_packed_l1(ctx.as_ptr(), x.as_ptr(), weights_gpu.as_ptr(),
                bias_gpu.as_ptr(), buckets_gpu.as_ptr(), out.as_ptr(), raw.as_ptr(), batch, inputs, outputs, stacks, mode) }).unwrap();
        }
        assert_eq!(raw_a.download(&ctx).unwrap(), raw_b.download(&ctx).unwrap());
        assert_eq!(out_a.download(&ctx).unwrap(), out_b.download(&ctx).unwrap());
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn qat_ft_integer_product_boundary_matches_engine() {
        let ctx=Context::new(0).unwrap();
        let (batch,ft,input,active)=(1usize,8usize,1usize,1usize);
        let stm=I32Buffer::from_host(&ctx,&[0]).unwrap();
        let nstm=I32Buffer::from_host(&ctx,&[0]).unwrap();
        let weights=F32Buffer::from_host(&ctx,&vec![0.0;input*ft]).unwrap();
        let bias=F32Buffer::from_host(&ctx,&vec![64.0/127.0;ft]).unwrap();
        let combined=F32Buffer::new(&ctx,batch*ft).unwrap();
        check(unsafe {ffi::bulletou_test_dense_qat_exact_ft(ctx.as_ptr(),stm.as_ptr(),nstm.as_ptr(),weights.as_ptr(),
            bias.as_ptr(),combined.as_ptr(),std::ptr::null_mut(),batch,active,input,ft)}).unwrap();
        let got=combined.download(&ctx).unwrap();
        assert!(got.iter().all(|x|(*x-32.0/127.0).abs()<1e-7),"engine lattice mismatch: {got:?}");
        // Exercise signed FT values, sparse features and i16 wrapping.
        let wq=[32767i32, -32000, 64, -80, 200, 64, 32767, 200];
        weights.upload(&ctx,&wq.map(|x|x as f32/127.0)).unwrap();
        bias.upload(&ctx,&[64.0/127.0;8]).unwrap();
        check(unsafe {ffi::bulletou_test_dense_qat_exact_ft(ctx.as_ptr(),stm.as_ptr(),nstm.as_ptr(),weights.as_ptr(),
            bias.as_ptr(),combined.as_ptr(),std::ptr::null_mut(),batch,active,input,ft)}).unwrap();
        let got=combined.download(&ctx).unwrap();
        for j in 0..ft/2 {
            let x=((2*(64+wq[j])) as i16 as i32).clamp(0,254);
            let y=((2*(64+wq[ft/2+j])) as i16 as i32).clamp(0,254);
            let expected=((x*y)>>9) as f32/127.0;
            assert!((got[j]-expected).abs()<1e-7 && (got[ft/2+j]-expected).abs()<1e-7,
                "unit {j}: {} / {} != {expected}",got[j],got[ft/2+j]);
        }
        let batch=16usize;
        let stm=I32Buffer::from_host(&ctx,&vec![0;batch]).unwrap();
        let nstm=I32Buffer::from_host(&ctx,&vec![0;batch]).unwrap();
        let out=F32Buffer::new(&ctx,batch*ft).unwrap(); let packed=I32Buffer::new(&ctx,batch*ft/4).unwrap();
        check(unsafe {ffi::bulletou_test_dense_qat_exact_ft(ctx.as_ptr(),stm.as_ptr(),nstm.as_ptr(),weights.as_ptr(),
            bias.as_ptr(),out.as_ptr(),packed.as_ptr(),batch,active,input,ft)}).unwrap();
        let values=out.download(&ctx).unwrap(); let words=packed.download(&ctx).unwrap();
        for (chunk,&word) in values.chunks_exact(4).zip(&words) {
            for (j,&v) in chunk.iter().enumerate() {
                assert_eq!(((word as u32 >> (8*j))&255) as i32,(v*127.0).round() as i32);
            }
        }
        let inputs=4usize; let active=3usize;
        let indices:Vec<i32>=(0..batch*active).map(|i| if i%7==0 {-1} else {(i%inputs) as i32}).collect();
        let reverse:Vec<i32>=indices.iter().map(|&x|if x<0 {-1}else{3-x}).collect();
        let wq:Vec<i32>=(0..inputs*ft).map(|i|((i*773)%801) as i32-400).collect();
        let bq:Vec<i32>=(0..ft).map(|i|i as i32*19-40).collect();
        let stm=I32Buffer::from_host(&ctx,&indices).unwrap(); let nstm=I32Buffer::from_host(&ctx,&reverse).unwrap();
        let weights=F32Buffer::from_host(&ctx,&wq.iter().map(|&x|x as f32/127.0).collect::<Vec<_>>()).unwrap();
        let bias=F32Buffer::from_host(&ctx,&bq.iter().map(|&x|x as f32/127.0).collect::<Vec<_>>()).unwrap();
        check(unsafe {ffi::bulletou_test_dense_qat_exact_ft(ctx.as_ptr(),stm.as_ptr(),nstm.as_ptr(),weights.as_ptr(),
            bias.as_ptr(),out.as_ptr(),packed.as_ptr(),batch,active,inputs,ft)}).unwrap();
        let values=out.download(&ctx).unwrap(); let words=packed.download(&ctx).unwrap();
        for sample in 0..batch {for (view,features) in [&indices,&reverse].into_iter().enumerate() {for j in 0..ft/2 {
            let mut x=2*bq[j];let mut y=2*bq[ft/2+j];
            for &f in &features[sample*active..(sample+1)*active] {if f>=0 {
                x+=2*wq[f as usize*ft+j];y+=2*wq[f as usize*ft+ft/2+j];
            }}
            let expected=(((x as i16 as i32).clamp(0,254)*(y as i16 as i32).clamp(0,254))>>9) as u32;
            let pos=sample*ft+view*ft/2+j;
            assert_eq!((values[pos]*127.0).round() as u32,expected);
            assert_eq!((words[pos/4] as u32 >> (8*(pos%4)))&255,expected);
        }}}
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn qat_ft_lattice_fast_matches_double_precision_at_boundaries() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let mut values = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0, 1.0];
        for n in 0..=127 {
            let center = (n as f32) / 127.0;
            for delta in -3i64..=3 {
                let bits = (center.to_bits() as i64 + delta).clamp(0, u32::MAX as i64) as u32;
                values.push(f32::from_bits(bits));
            }
        }
        let mut state = 0x1234_5678u32;
        for _ in 0..200_000 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            values.push(f32::from_bits(state));
            values.push((state >> 8) as f32 / 16_777_216.0);
        }
        let reference = F32Buffer::from_host(&ctx, &values).unwrap();
        let fast = F32Buffer::from_host(&ctx, &values).unwrap();
        for (buffer, flag) in [(&reference, 0), (&fast, 1)] {
            check(unsafe { ffi::bulletou_test_qat_ft_lattice(ctx.as_ptr(), buffer.as_ptr(), values.len(), flag) }).unwrap();
        }
        let expected = reference.download(&ctx).unwrap();
        let actual = fast.download(&ctx).unwrap();
        for (i, (&a, &b)) in expected.iter().zip(&actual).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "input={:?} bits={:08x}, index={i}", values[i], values[i].to_bits());
        }
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn dense_l1_16_reuses_input_without_changing_outputs() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let (batch, stacks) = (13usize, 8usize);
        for input_dim in [37usize, 2304usize] {
            let inputs: Vec<f32> = (0..batch*input_dim).map(|i| ((i*13 % 101) as f32 - 50.0) * 0.01).collect();
            let weights: Vec<f32> = (0..stacks*16*input_dim).map(|i| ((i*17 % 113) as f32 - 56.0) * 0.001).collect();
            let bias: Vec<f32> = (0..stacks*16).map(|i| ((i % 7) as f32 - 3.0) * 0.01).collect();
            let buckets: Vec<i32> = (0..batch).map(|i| if i == 0 { -1 } else if i == 1 { stacks as i32 } else { (i % stacks) as i32 }).collect();
            let input_gpu = F32Buffer::from_host(&ctx, &inputs).unwrap();
            let weights_gpu = F32Buffer::from_host(&ctx, &weights).unwrap();
            let bias_gpu = F32Buffer::from_host(&ctx, &bias).unwrap();
            let buckets_gpu = I32Buffer::from_host(&ctx, &buckets).unwrap();
            let reference = F32Buffer::new(&ctx, batch*16).unwrap();
            let optimized = F32Buffer::new(&ctx, batch*16).unwrap();
            for (out, flag) in [(&reference, 0), (&optimized, 1)] {
                check(unsafe { ffi::bulletou_test_dense_l1_16(ctx.as_ptr(), input_gpu.as_ptr(), weights_gpu.as_ptr(),
                    bias_gpu.as_ptr(), buckets_gpu.as_ptr(), out.as_ptr(), batch, input_dim, stacks, flag) }).unwrap();
            }
            let reference = reference.download(&ctx).unwrap();
            let optimized = optimized.download(&ctx).unwrap();
            assert_eq!(reference, optimized);
            for sample in 0..batch {
                for out in 0..16 {
                    let bucket = buckets[sample];
                    let expected = if bucket < 0 || bucket as usize >= stacks { 0.0 } else {
                        let base = (bucket as usize * 16 + out) * input_dim;
                        let dot: f64 = (0..input_dim).map(|i| inputs[sample*input_dim+i] as f64 * weights[base+i] as f64).sum();
                        dot + bias[bucket as usize*16+out] as f64
                    };
                    assert!((optimized[sample*16+out] as f64 - expected).abs() < 0.0001);
                }
            }
        }
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sfnn_fused_half_ft_pregrad_matches_scaled_rounding() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let (batch, ft) = (11usize, 2304usize);
        let n = batch * ft;
        let stm = F32Buffer::from_host(&ctx, &(0..n).map(|i| match i % 103 {
            0 => 0.999, 1 => 0.0001, 2 => -0.0001, _ => (i % 103) as f32 / 102.0,
        }).collect::<Vec<_>>()).unwrap();
        let nstm = F32Buffer::from_host(&ctx, &(0..n).map(|i| (i % 79) as f32 / 78.0).collect::<Vec<_>>()).unwrap();
        let grad = F32Buffer::from_host(&ctx, &(0..n).map(|i| ((i % 97) as f32 - 48.0) * 1e-9).collect::<Vec<_>>()).unwrap();
        let outputs = || (F32Buffer::new(&ctx, n).unwrap(), F32Buffer::new(&ctx, n).unwrap(), F32Buffer::from_host(&ctx, &vec![0.0; ft]).unwrap());
        let reference = outputs();
        let fused = outputs();
        for (o, mode) in [(&reference, 0), (&fused, 1)] {
            check(unsafe { ffi::bulletou_test_sfnn_half_grad(ctx.as_ptr(), stm.as_ptr(), nstm.as_ptr(), grad.as_ptr(),
                o.0.as_ptr(), o.1.as_ptr(), o.2.as_ptr(), batch, ft, mode) }).unwrap();
        }
        assert_eq!(reference.0.download(&ctx).unwrap(), fused.0.download(&ctx).unwrap());
        assert_eq!(reference.1.download(&ctx).unwrap(), fused.1.download(&ctx).unwrap());
        assert_close_slice("FT bias gradient", &reference.2.download(&ctx).unwrap(), &fused.2.download(&ctx).unwrap(), 1e-12);
        let half_activation = outputs();
        let rounded_activation = outputs();
        for (o, mode) in [(&half_activation, 2), (&rounded_activation, 3)] {
            check(unsafe { ffi::bulletou_test_sfnn_half_grad(ctx.as_ptr(), stm.as_ptr(), nstm.as_ptr(), grad.as_ptr(),
                o.0.as_ptr(), o.1.as_ptr(), o.2.as_ptr(), batch, ft, mode) }).unwrap();
        }
        assert_eq!(half_activation.0.download(&ctx).unwrap(), rounded_activation.0.download(&ctx).unwrap());
        assert_eq!(half_activation.1.download(&ctx).unwrap(), rounded_activation.1.download(&ctx).unwrap());
        assert_close_slice("FP16 FT activation bias gradient", &half_activation.2.download(&ctx).unwrap(), &rounded_activation.2.download(&ctx).unwrap(), 1e-12);
        assert_eq!(ctx.take_ft_half_grad_clipped().unwrap(), 0);
        let huge_grad = F32Buffer::from_host(&ctx, &vec![1.0; n]).unwrap();
        check(unsafe { ffi::bulletou_test_sfnn_half_grad(ctx.as_ptr(), stm.as_ptr(), nstm.as_ptr(), huge_grad.as_ptr(),
            fused.0.as_ptr(), fused.1.as_ptr(), fused.2.as_ptr(), batch, ft, 1) }).unwrap();
        assert!(ctx.take_ft_half_grad_clipped().unwrap() > 0);
        assert_eq!(ctx.take_ft_half_grad_clipped().unwrap(), 0);
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sfnn_half_activation_backward_uses_pre_rounding_clamp() {
        let ctx = Context::new(0).unwrap();
        let (batch, ft) = (1usize, 2usize);
        let stm = F32Buffer::from_host(&ctx, &[0.9999, 0.5]).unwrap();
        let nstm = F32Buffer::from_host(&ctx, &[0.5, 0.5]).unwrap();
        let grad = F32Buffer::from_host(&ctx, &[0.001, 0.001]).unwrap();
        let run = |mode| {
            let a = F32Buffer::new(&ctx, ft).unwrap();
            let b = F32Buffer::new(&ctx, ft).unwrap();
            let bias = F32Buffer::from_host(&ctx, &[0.0; 2]).unwrap();
            check(unsafe { ffi::bulletou_test_sfnn_half_grad(ctx.as_ptr(), stm.as_ptr(), nstm.as_ptr(), grad.as_ptr(),
                a.as_ptr(), b.as_ptr(), bias.as_ptr(), batch, ft, mode) }).unwrap();
            a.download(&ctx).unwrap()
        };
        // The cached FP16 value rounds to 1, while the master activation is
        // below 1. The derivative must use the master value for the clamp.
        let master_clamp = run(2);
        let rounded_clamp = run(3);
        assert!(master_clamp[0] > 0.0);
        assert_eq!(rounded_clamp[0], 0.0);
        assert_eq!(master_clamp[1], rounded_clamp[1]);
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sfnn_half_ft_gradient_counts_nan_separately() {
        let ctx = Context::new(0).unwrap();
        let (batch, ft) = (2usize, 64usize);
        let n = batch * ft;
        let stm = F32Buffer::from_host(&ctx, &vec![0.5; n]).unwrap();
        let nstm = F32Buffer::from_host(&ctx, &vec![0.5; n]).unwrap();
        let grad = F32Buffer::from_host(&ctx, &vec![f32::NAN; n]).unwrap();
        let out_stm = F32Buffer::new(&ctx, n).unwrap();
        let out_nstm = F32Buffer::new(&ctx, n).unwrap();
        let out_bias = F32Buffer::from_host(&ctx, &vec![0.0; ft]).unwrap();
        check(unsafe { ffi::bulletou_test_sfnn_half_grad(ctx.as_ptr(), stm.as_ptr(), nstm.as_ptr(), grad.as_ptr(),
            out_stm.as_ptr(), out_nstm.as_ptr(), out_bias.as_ptr(), batch, ft, 1) }).unwrap();
        let [clipped, nan] = ctx.take_ft_half_grad_counts().unwrap();
        assert_eq!(clipped, 0);
        assert_eq!(nan, (2 * n) as u64);
        assert_eq!(ctx.take_ft_half_grad_counts().unwrap(), [0, 0]);
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn factorized_ft_fp16_fused_fold_matches_two_pass() {
        unsafe extern "C" {
            fn bulletou_test_factorized_ft_half_fold(ctx: *mut ffi::BulletOuCudaCppContext,
                weights: *mut ffi::BulletOuCudaCppF32Buffer, output: *mut ffi::BulletOuCudaCppF32Buffer,
                base: usize, ft: usize, alpha: f32, fused: i32) -> i32;
        }
        let ctx = Context::new(0).unwrap();
        let (base, virtual_rows, ft) = (3258usize, 1629usize, 16usize);
        let mut weights: Vec<f32> = (0..(base + virtual_rows)*ft)
            .map(|i| ((i * 37 % 1009) as f32 - 504.0) * 0.0013).collect();
        weights[3] = 90000.0; weights[7] = -90000.0;
        let weights = F32Buffer::from_host(&ctx, &weights).unwrap();
        for alpha in [0.0, 0.37, 1.0, 1.75] {
            let reference = F32Buffer::new(&ctx, base*ft).unwrap();
            let actual = F32Buffer::new(&ctx, base*ft).unwrap();
            for (out, fused) in [(&reference, 0), (&actual, 1)] {
                assert_eq!(unsafe { bulletou_test_factorized_ft_half_fold(
                    ctx.as_ptr(), weights.as_ptr(), out.as_ptr(), base, ft, alpha, fused) }, 0);
            }
            assert_eq!(reference.download(&ctx).unwrap(), actual.download(&ctx).unwrap());
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn hm2_ft_sorted_forward_matches_original_order() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        for ft in [32usize, 1024, 1536, 2304] {
            let (batch, active, input) = (13usize, 3usize, 5000usize);
            let mut stm = vec![-1; batch * active];
            let mut nstm = vec![-1; batch * active];
            for i in 0..batch - 1 {
                stm[i * active] = ((i * 7 % 3) * 1629 + i % 7) as i32;
                stm[i * active + 1] = stm[i * active] + 8;
                nstm[i * active] = ((i * 5 % 3) * 1629 + i % 11) as i32;
            }
            let stm = I32Buffer::from_host(&ctx, &stm).unwrap();
            let nstm = I32Buffer::from_host(&ctx, &nstm).unwrap();
            let weights = F32Buffer::from_host(&ctx, &(0..input*ft).map(|i| (i % 29) as f32 / 128.0).collect::<Vec<_>>()).unwrap();
            let bias = F32Buffer::from_host(&ctx, &vec![0.05; ft]).unwrap();
            let counts = I32Buffer::new(&ctx, 46).unwrap();
            let order = I32Buffer::new(&ctx, batch).unwrap();
            let outputs = || (F32Buffer::new(&ctx, batch*ft).unwrap(), F32Buffer::new(&ctx, batch*ft).unwrap(), F32Buffer::new(&ctx, batch*ft).unwrap());
            let reference = outputs();
            let separate = outputs();
            let half = outputs();
            for (o, flag) in [(&reference, 0), (&separate, 2), (&half, 3)] {
                check(unsafe { ffi::bulletou_test_sfnn_ft_sort(ctx.as_ptr(), stm.as_ptr(), nstm.as_ptr(),
                    weights.as_ptr(), bias.as_ptr(), o.0.as_ptr(), o.1.as_ptr(), o.2.as_ptr(),
                    counts.as_ptr(), order.as_ptr(), batch, active, input, ft, flag) }).unwrap();
            }
            assert_eq!(reference.0.download(&ctx).unwrap(), separate.0.download(&ctx).unwrap());
            assert_eq!(reference.1.download(&ctx).unwrap(), separate.1.download(&ctx).unwrap());
            assert_eq!(reference.2.download(&ctx).unwrap(), separate.2.download(&ctx).unwrap());
            assert_eq!(reference.0.download(&ctx).unwrap(), half.0.download(&ctx).unwrap());
            assert_eq!(reference.1.download(&ctx).unwrap(), half.1.download(&ctx).unwrap());
            assert_eq!(reference.2.download(&ctx).unwrap(), half.2.download(&ctx).unwrap());
            let fused_pair = outputs();
            check(unsafe { ffi::bulletou_test_sfnn_ft_sort(ctx.as_ptr(), stm.as_ptr(), nstm.as_ptr(),
                weights.as_ptr(), bias.as_ptr(), fused_pair.0.as_ptr(), fused_pair.1.as_ptr(), fused_pair.2.as_ptr(),
                counts.as_ptr(), order.as_ptr(), batch, active, input, ft, 11) }).unwrap();
            check(unsafe { ffi::bulletou_test_qat_ft_lattice(ctx.as_ptr(), reference.2.as_ptr(), batch * ft, 1) }).unwrap();
            assert_eq!(reference.0.download(&ctx).unwrap(), fused_pair.0.download(&ctx).unwrap());
            assert_eq!(reference.1.download(&ctx).unwrap(), fused_pair.1.download(&ctx).unwrap());
            assert_eq!(reference.2.download(&ctx).unwrap(), fused_pair.2.download(&ctx).unwrap());
            let nonexact = F32Buffer::from_host(&ctx, &(0..input*ft).map(|i| (i % 29) as f32 * 0.01).collect::<Vec<_>>()).unwrap();
            let rounded = outputs();
            let half_nonexact = outputs();
            let half_vector = outputs();
            let activation_scalar = outputs();
            let activation_vector = outputs();
            for (o, flag) in [(&rounded, 4), (&half_nonexact, 3), (&half_vector, 5), (&activation_scalar, 6), (&activation_vector, 7)] {
                check(unsafe { ffi::bulletou_test_sfnn_ft_sort(ctx.as_ptr(), stm.as_ptr(), nstm.as_ptr(),
                    nonexact.as_ptr(), bias.as_ptr(), o.0.as_ptr(), o.1.as_ptr(), o.2.as_ptr(),
                    counts.as_ptr(), order.as_ptr(), batch, active, input, ft, flag) }).unwrap();
            }
            assert_eq!(rounded.0.download(&ctx).unwrap(), half_nonexact.0.download(&ctx).unwrap());
            assert_eq!(rounded.1.download(&ctx).unwrap(), half_nonexact.1.download(&ctx).unwrap());
            assert_eq!(rounded.2.download(&ctx).unwrap(), half_nonexact.2.download(&ctx).unwrap());
            assert_eq!(half_nonexact.0.download(&ctx).unwrap(), half_vector.0.download(&ctx).unwrap());
            assert_eq!(half_nonexact.1.download(&ctx).unwrap(), half_vector.1.download(&ctx).unwrap());
            assert_eq!(half_nonexact.2.download(&ctx).unwrap(), half_vector.2.download(&ctx).unwrap());
            assert_eq!(activation_scalar.0.download(&ctx).unwrap(), activation_vector.0.download(&ctx).unwrap());
            assert_eq!(activation_scalar.1.download(&ctx).unwrap(), activation_vector.1.download(&ctx).unwrap());
            assert_eq!(activation_scalar.2.download(&ctx).unwrap(), activation_vector.2.download(&ctx).unwrap());
            if ft == 1536 || ft == 2304 {
                let fused_f32 = outputs();
                let fused_half = outputs();
                let fused_half_activation = outputs();
                for (o, flag) in [(&fused_f32, 8), (&fused_half, 9), (&fused_half_activation, 10)] {
                    check(unsafe { ffi::bulletou_test_sfnn_ft_sort(ctx.as_ptr(), stm.as_ptr(), nstm.as_ptr(),
                        nonexact.as_ptr(), bias.as_ptr(), o.0.as_ptr(), o.1.as_ptr(), o.2.as_ptr(),
                        counts.as_ptr(), order.as_ptr(), batch, active, input, ft, flag) }).unwrap();
                }
                let plain = outputs();
                check(unsafe { ffi::bulletou_test_sfnn_ft_sort(ctx.as_ptr(), stm.as_ptr(), nstm.as_ptr(),
                    nonexact.as_ptr(), bias.as_ptr(), plain.0.as_ptr(), plain.1.as_ptr(), plain.2.as_ptr(),
                    counts.as_ptr(), order.as_ptr(), batch, active, input, ft, 2) }).unwrap();
                for buffer in [&plain.2, &half_vector.2, &activation_vector.2] {
                    check(unsafe { ffi::bulletou_test_qat_ft_lattice(ctx.as_ptr(), buffer.as_ptr(), batch * ft, 1) }).unwrap();
                }
                assert_eq!(plain.2.download(&ctx).unwrap(), fused_f32.2.download(&ctx).unwrap());
                assert_eq!(half_vector.2.download(&ctx).unwrap(), fused_half.2.download(&ctx).unwrap());
                assert_eq!(activation_vector.2.download(&ctx).unwrap(), fused_half_activation.2.download(&ctx).unwrap());
                assert_eq!(plain.0.download(&ctx).unwrap(), fused_f32.0.download(&ctx).unwrap());
                assert_eq!(half_vector.0.download(&ctx).unwrap(), fused_half.0.download(&ctx).unwrap());
                assert_eq!(half_vector.1.download(&ctx).unwrap(), fused_half.1.download(&ctx).unwrap());
                assert_eq!(activation_vector.0.download(&ctx).unwrap(), fused_half_activation.0.download(&ctx).unwrap());
                assert_eq!(activation_vector.1.download(&ctx).unwrap(), fused_half_activation.1.download(&ctx).unwrap());
            }
        }
    }
    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn l1_gather2_matches_cpu_with_empty_bucket_and_accumulation() {
        use super::*;
        unsafe extern "C" {
            fn bulletou_test_l1_gather2(ctx: *mut ffi::BulletOuCudaCppContext,
                inputs: *mut ffi::BulletOuCudaCppF32Buffer, dy: *mut ffi::BulletOuCudaCppF32Buffer,
                offsets: *mut ffi::BulletOuCudaCppI32Buffer, positions: *mut ffi::BulletOuCudaCppI32Buffer,
                dw: *mut ffi::BulletOuCudaCppF32Buffer, db: *mut ffi::BulletOuCudaCppF32Buffer,
                dfw: *mut ffi::BulletOuCudaCppF32Buffer, dfb: *mut ffi::BulletOuCudaCppF32Buffer,
                batch: usize, width: usize, outputs: usize, stacks: usize, alpha: f32) -> i32;
        }
        let ctx = Context::new(0).unwrap();
        let (batch, width, outputs, stacks, alpha) = (97usize, 64usize, 16usize, 8usize, 0.375f32);
        let inputs: Vec<f32> = (0..batch * width)
            .map(|i| (((i / width) * 7 + (i % width) * 11) % 31) as f32 * 0.01 - 0.15).collect();
        let dy: Vec<f32> = (0..batch * outputs)
            .map(|i| (((i / outputs) * 5 + (i % outputs) * 3) % 29) as f32 * 0.02 - 0.28).collect();
        let mut positions = Vec::new();
        let mut offsets = Vec::new();
        for stack in 0..stacks {
            offsets.push(positions.len() as i32);
            positions.extend((0..batch).filter(|row| row % 7 == stack).map(|row| row as i32));
        }
        offsets.push(positions.len() as i32);
        let input_gpu = F32Buffer::from_host(&ctx, &inputs).unwrap();
        let dy_gpu = F32Buffer::from_host(&ctx, &dy).unwrap();
        let offsets_gpu = I32Buffer::from_host(&ctx, &offsets).unwrap();
        let positions_gpu = I32Buffer::from_host(&ctx, &positions).unwrap();
        let mut dw = vec![0.125f32; stacks * outputs * width];
        let mut db = vec![0.125f32; stacks * outputs];
        let mut dfw = vec![0.125f32; width * outputs];
        let mut dfb = vec![0.125f32; outputs];
        let dw_gpu = F32Buffer::from_host(&ctx, &dw).unwrap();
        let db_gpu = F32Buffer::from_host(&ctx, &db).unwrap();
        let dfw_gpu = F32Buffer::from_host(&ctx, &dfw).unwrap();
        let dfb_gpu = F32Buffer::from_host(&ctx, &dfb).unwrap();
        for _ in 0..2 {
            check(unsafe { bulletou_test_l1_gather2(ctx.as_ptr(), input_gpu.as_ptr(), dy_gpu.as_ptr(),
                offsets_gpu.as_ptr(), positions_gpu.as_ptr(), dw_gpu.as_ptr(), db_gpu.as_ptr(),
                dfw_gpu.as_ptr(), dfb_gpu.as_ptr(), batch, width, outputs, stacks, alpha) }).unwrap();
            for row in 0..batch {
                let stack = row % 7;
                for out in 0..outputs {
                    let grad = dy[row * outputs + out];
                    db[stack * outputs + out] += grad;
                    dfb[out] += alpha * grad;
                    for col in 0..width {
                        let value = grad * inputs[row * width + col];
                        dw[(stack * outputs + out) * width + col] += value;
                        dfw[col * outputs + out] += alpha * value;
                    }
                }
            }
        }
        for (name, expected, actual) in [("weight", dw, dw_gpu.download(&ctx).unwrap()),
            ("bias", db, db_gpu.download(&ctx).unwrap()), ("shared weight", dfw, dfw_gpu.download(&ctx).unwrap()),
            ("shared bias", dfb, dfb_gpu.download(&ctx).unwrap())] {
            for (i, (expected, actual)) in expected.iter().zip(actual.iter()).enumerate() {
                assert!((expected - actual).abs() < 1.0e-4, "{name}[{i}]: {expected} != {actual}");
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn l1_gather2_king_progress_axes_match_cpu() {
        use super::*;
        unsafe extern "C" {
            fn bulletou_test_l1_gather2_king_progress(ctx: *mut ffi::BulletOuCudaCppContext,
                inputs: *mut ffi::BulletOuCudaCppF32Buffer, dy: *mut ffi::BulletOuCudaCppF32Buffer,
                offsets: *mut ffi::BulletOuCudaCppI32Buffer, positions: *mut ffi::BulletOuCudaCppI32Buffer,
                dw: *mut ffi::BulletOuCudaCppF32Buffer, db: *mut ffi::BulletOuCudaCppF32Buffer,
                dfw: *mut ffi::BulletOuCudaCppF32Buffer, dfb: *mut ffi::BulletOuCudaCppF32Buffer,
                daw: *mut ffi::BulletOuCudaCppF32Buffer, dab: *mut ffi::BulletOuCudaCppF32Buffer,
                confidence: *mut ffi::BulletOuCudaCppF32Buffer, batch: usize, width: usize,
                outputs: usize, stacks: usize, king_dim: usize, shared_alpha: f32,
                king_alpha: f32, progress_alpha: f32, pair_alpha: f32) -> i32;
        }
        let ctx = Context::new(0).unwrap();
        let (batch, width, outputs, stacks, axes) = (97usize, 64usize, 16usize, 21usize * 21 * 8, 42usize + 21 * 21 * 8 + 8);
        let (shared_alpha, king_alpha, progress_alpha, pair_alpha) = (0.375f32, 0.4f32, 0.6f32, 0.8f32);
        let inputs: Vec<f32> = (0..batch * width).map(|i| ((i * 11 % 31) as f32 - 15.0) * 0.01).collect();
        let dy: Vec<f32> = (0..batch * outputs).map(|i| ((i * 3 % 29) as f32 - 14.0) * 0.02).collect();
        let confidence: Vec<f32> = (0..axes).map(|i| 0.5 + i as f32 * 0.02).collect();
        let mut positions = Vec::new();
        let mut offsets = Vec::new();
        for stack in 0..stacks {
            offsets.push(positions.len() as i32);
            positions.extend((0..batch).filter(|row| (row * 281) % stacks == stack).map(|row| row as i32));
        }
        offsets.push(positions.len() as i32);
        let input_gpu = F32Buffer::from_host(&ctx, &inputs).unwrap();
        let dy_gpu = F32Buffer::from_host(&ctx, &dy).unwrap();
        let offsets_gpu = I32Buffer::from_host(&ctx, &offsets).unwrap();
        let positions_gpu = I32Buffer::from_host(&ctx, &positions).unwrap();
        let confidence_gpu = F32Buffer::from_host(&ctx, &confidence).unwrap();
        let mut dw = vec![0.125f32; stacks * outputs * width];
        let mut db = vec![0.125f32; stacks * outputs];
        let mut dfw = vec![0.125f32; width * outputs];
        let mut dfb = vec![0.125f32; outputs];
        let mut daw = vec![0.125f32; axes * width * outputs];
        let mut dab = vec![0.125f32; axes * outputs];
        let dw_gpu = F32Buffer::from_host(&ctx, &dw).unwrap();
        let db_gpu = F32Buffer::from_host(&ctx, &db).unwrap();
        let dfw_gpu = F32Buffer::from_host(&ctx, &dfw).unwrap();
        let dfb_gpu = F32Buffer::from_host(&ctx, &dfb).unwrap();
        let daw_gpu = F32Buffer::from_host(&ctx, &daw).unwrap();
        let dab_gpu = F32Buffer::from_host(&ctx, &dab).unwrap();
        for _ in 0..2 {
            check(unsafe { bulletou_test_l1_gather2_king_progress(ctx.as_ptr(), input_gpu.as_ptr(), dy_gpu.as_ptr(),
                offsets_gpu.as_ptr(), positions_gpu.as_ptr(), dw_gpu.as_ptr(), db_gpu.as_ptr(), dfw_gpu.as_ptr(),
                dfb_gpu.as_ptr(), daw_gpu.as_ptr(), dab_gpu.as_ptr(), confidence_gpu.as_ptr(),
                batch, width, outputs, stacks, 21, shared_alpha, king_alpha, progress_alpha, pair_alpha) }).unwrap();
            for row in 0..batch {
                let stack = row * 281 % stacks;
                let king = stack / 8;
                let progress = stack % 8;
                let ids = [king / 21, 21 + king % 21, 42 + progress * 441 + king, 42 + 441 * 8 + progress];
                let alphas = [king_alpha, king_alpha, pair_alpha, progress_alpha];
                for out in 0..outputs {
                    let grad = dy[row * outputs + out];
                    db[stack * outputs + out] += grad;
                    dfb[out] += shared_alpha * grad;
                    for j in 0..4 { dab[ids[j] * outputs + out] += alphas[j] * confidence[ids[j]] * grad; }
                    for col in 0..width {
                        let value = grad * inputs[row * width + col];
                        dw[(stack * outputs + out) * width + col] += value;
                        dfw[col * outputs + out] += shared_alpha * value;
                        for j in 0..4 { daw[ids[j] * width * outputs + col * outputs + out] += alphas[j] * confidence[ids[j]] * value; }
                    }
                }
            }
        }
        for (name, expected, actual) in [("weight", dw, dw_gpu.download(&ctx).unwrap()),
            ("bias", db, db_gpu.download(&ctx).unwrap()), ("shared weight", dfw, dfw_gpu.download(&ctx).unwrap()),
            ("shared bias", dfb, dfb_gpu.download(&ctx).unwrap()), ("axis weight", daw, daw_gpu.download(&ctx).unwrap()),
            ("axis bias", dab, dab_gpu.download(&ctx).unwrap())] {
            for (i, (expected, actual)) in expected.iter().zip(actual.iter()).enumerate() {
                assert!((expected - actual).abs() < 1.0e-4, "{name}[{i}]: {expected} != {actual}");
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn l1_gather2_full_width_with_pair_matches_cpu() {
        use super::*;
        unsafe extern "C" {
            fn bulletou_test_l1_gather2_king_progress(ctx: *mut ffi::BulletOuCudaCppContext,
                inputs: *mut ffi::BulletOuCudaCppF32Buffer, dy: *mut ffi::BulletOuCudaCppF32Buffer,
                offsets: *mut ffi::BulletOuCudaCppI32Buffer, positions: *mut ffi::BulletOuCudaCppI32Buffer,
                dw: *mut ffi::BulletOuCudaCppF32Buffer, db: *mut ffi::BulletOuCudaCppF32Buffer,
                dfw: *mut ffi::BulletOuCudaCppF32Buffer, dfb: *mut ffi::BulletOuCudaCppF32Buffer,
                daw: *mut ffi::BulletOuCudaCppF32Buffer, dab: *mut ffi::BulletOuCudaCppF32Buffer,
                confidence: *mut ffi::BulletOuCudaCppF32Buffer, batch: usize, width: usize,
                outputs: usize, stacks: usize, king_dim: usize, shared_alpha: f32,
                king_alpha: f32, progress_alpha: f32, pair_alpha: f32) -> i32;
        }
        let ctx = Context::new(0).unwrap();
        let (batch, width, outputs, stacks, axes) = (17usize, 2304usize, 16usize, 8usize, 18usize);
        let (shared_alpha, king_alpha, progress_alpha, pair_alpha) = (0.375f32, 0.4f32, 0.6f32, 0.8f32);
        let inputs: Vec<f32> = (0..batch * width).map(|i| ((i * 11 % 31) as f32 - 15.0) * 0.01).collect();
        let dy: Vec<f32> = (0..batch * outputs).map(|i| ((i * 3 % 29) as f32 - 14.0) * 0.02).collect();
        let confidence: Vec<f32> = (0..axes).map(|i| 0.5 + i as f32 * 0.02).collect();
        let mut positions = Vec::new();
        let mut offsets = Vec::new();
        for stack in 0..stacks {
            offsets.push(positions.len() as i32);
            positions.extend((0..batch).filter(|row| (row * 281) % stacks == stack).map(|row| row as i32));
        }
        offsets.push(positions.len() as i32);
        let input_gpu = F32Buffer::from_host(&ctx, &inputs).unwrap();
        let dy_gpu = F32Buffer::from_host(&ctx, &dy).unwrap();
        let offsets_gpu = I32Buffer::from_host(&ctx, &offsets).unwrap();
        let positions_gpu = I32Buffer::from_host(&ctx, &positions).unwrap();
        let confidence_gpu = F32Buffer::from_host(&ctx, &confidence).unwrap();
        let mut dw = vec![0.125f32; stacks * outputs * width];
        let mut db = vec![0.125f32; stacks * outputs];
        let mut dfw = vec![0.125f32; width * outputs];
        let mut dfb = vec![0.125f32; outputs];
        let mut daw = vec![0.125f32; axes * width * outputs];
        let mut dab = vec![0.125f32; axes * outputs];
        let dw_gpu = F32Buffer::from_host(&ctx, &dw).unwrap();
        let db_gpu = F32Buffer::from_host(&ctx, &db).unwrap();
        let dfw_gpu = F32Buffer::from_host(&ctx, &dfw).unwrap();
        let dfb_gpu = F32Buffer::from_host(&ctx, &dfb).unwrap();
        let daw_gpu = F32Buffer::from_host(&ctx, &daw).unwrap();
        let dab_gpu = F32Buffer::from_host(&ctx, &dab).unwrap();
        for _ in 0..2 {
            check(unsafe { bulletou_test_l1_gather2_king_progress(ctx.as_ptr(), input_gpu.as_ptr(), dy_gpu.as_ptr(),
                offsets_gpu.as_ptr(), positions_gpu.as_ptr(), dw_gpu.as_ptr(), db_gpu.as_ptr(), dfw_gpu.as_ptr(),
                dfb_gpu.as_ptr(), daw_gpu.as_ptr(), dab_gpu.as_ptr(), confidence_gpu.as_ptr(),
                batch, width, outputs, stacks, 1, shared_alpha, king_alpha, progress_alpha, pair_alpha) }).unwrap();
            for row in 0..batch {
                let stack = row * 281 % stacks;
                let king = stack / 8;
                let progress = stack % 8;
                let ids = [king, 1 + king, 2 + progress + king, 10 + progress];
                let alphas = [king_alpha, king_alpha, pair_alpha, progress_alpha];
                for out in 0..outputs {
                    let grad = dy[row * outputs + out];
                    db[stack * outputs + out] += grad;
                    dfb[out] += shared_alpha * grad;
                    for j in 0..4 { dab[ids[j] * outputs + out] += alphas[j] * confidence[ids[j]] * grad; }
                    for col in 0..width {
                        let value = grad * inputs[row * width + col];
                        dw[(stack * outputs + out) * width + col] += value;
                        dfw[col * outputs + out] += shared_alpha * value;
                        for j in 0..4 { daw[ids[j] * width * outputs + col * outputs + out] += alphas[j] * confidence[ids[j]] * value; }
                    }
                }
            }
        }
        for (name, expected, actual) in [("weight", dw, dw_gpu.download(&ctx).unwrap()),
            ("bias", db, db_gpu.download(&ctx).unwrap()), ("shared weight", dfw, dfw_gpu.download(&ctx).unwrap()),
            ("shared bias", dfb, dfb_gpu.download(&ctx).unwrap()), ("axis weight", daw, daw_gpu.download(&ctx).unwrap()),
            ("axis bias", dab, dab_gpu.download(&ctx).unwrap())] {
            for (i, (expected, actual)) in expected.iter().zip(actual.iter()).enumerate() {
                assert!((expected - actual).abs() < 1.0e-4, "{name}[{i}]: {expected} != {actual}");
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn hm2_half_grad_gather_handles_empty_rows_and_accumulation() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let (batch, features, ft) = (8usize, 7usize, 37usize);
        let pre: Vec<f32> = (0..batch*ft).map(|i| ((i % 37) as f32 - 18.0) / 32.0).collect();
        let positions = [0i32, 3, 7, 1, 4, 1, 2, 6, 5, 2];
        let offsets = [0i32, 5, 5, 7, 8, 8, 10, 10];
        let mut expected: Vec<f32> = (0..features*ft).map(|i| (i % 13) as f32 / 8.0).collect();
        let pre_gpu = F32Buffer::from_host(&ctx, &pre).unwrap();
        let positions_gpu = I32Buffer::from_host(&ctx, &positions).unwrap();
        let offsets_gpu = I32Buffer::from_host(&ctx, &offsets).unwrap();
        let out = F32Buffer::from_host(&ctx, &expected).unwrap();
        for _ in 0..2 {
            check(unsafe { ffi::bulletou_test_sfnn_half_grad_gather(ctx.as_ptr(), pre_gpu.as_ptr(),
                positions_gpu.as_ptr(), offsets_gpu.as_ptr(), out.as_ptr(), batch, features, ft, positions.len(), 1) }).unwrap();
            for feature in 0..features {
                for row in 0..ft {
                    for &pos in &positions[offsets[feature] as usize..offsets[feature+1] as usize] {
                        expected[feature*ft+row] += pre[pos as usize*ft+row];
                    }
                }
            }
        }
        assert_eq!(out.download(&ctx).unwrap(), expected);
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sfnn_pipelined_upload_does_not_overwrite_inflight_pinned_data() {
        use super::*;
        unsafe extern "C" {
            fn bulletou_test_stream_delay(ctx: *mut ffi::BulletOuCudaCppContext) -> i32;
        }
        let compute = Context::new(0).unwrap();
        let upload = Context::new(0).unwrap();
        let mut slot = SfnnTrainStepUploadSlot::new(&compute, 4, 1).unwrap();
        let first_targets = F32Buffer::new(&compute, 4).unwrap();
        let first_weights = F32Buffer::new(&compute, 4).unwrap();
        let first_stm = I32Buffer::new(&compute, 4).unwrap();
        let first_nstm = I32Buffer::new(&compute, 4).unwrap();
        let first_buckets = I32Buffer::new(&compute, 4).unwrap();
        let gate = Event::new(&compute).unwrap();
        let first = SfnnTrainStepHostBatch {
            stm_indices: &[1, 2, 3, 4], nstm_indices: &[5, 6, 7, 8],
            buckets: &[1, 0, 1, 0], targets: &[0.1, 0.2, 0.3, 0.4],
            entry_weights: &[1.0, 0.9, 0.8, 0.7], batch_size: 4, max_active: 1,
        };
        let second = SfnnTrainStepHostBatch {
            stm_indices: &[11, 12, 13, 14], nstm_indices: &[15, 16, 17, 18],
            buckets: &[0, 1, 0, 1], targets: &[0.9, 0.8, 0.7, 0.6],
            entry_weights: &[0.5, 0.4, 0.3, 0.2], batch_size: 4, max_active: 1,
        };
        check(unsafe { bulletou_test_stream_delay(compute.as_ptr()) }).unwrap();
        gate.record(&compute).unwrap();
        gate.wait(&upload).unwrap();
        slot.upload(&upload, first).unwrap();
        slot.wait_upload_on(&compute).unwrap();
        first_targets.copy_from(&compute, &slot.targets).unwrap();
        first_weights.copy_from(&compute, &slot.entry_weights).unwrap();
        first_stm.copy_from(&compute, &slot.device_batch.stm_indices).unwrap();
        first_nstm.copy_from(&compute, &slot.device_batch.nstm_indices).unwrap();
        first_buckets.copy_from(&compute, &slot.device_batch.buckets).unwrap();
        slot.record_compute_done(&compute).unwrap();
        slot.upload(&upload, second).unwrap();
        slot.wait_upload_on(&compute).unwrap();
        compute.synchronize().unwrap();
        assert_eq!(first_targets.download(&compute).unwrap(), first.targets);
        assert_eq!(first_weights.download(&compute).unwrap(), first.entry_weights);
        assert_eq!(first_stm.download(&compute).unwrap(), first.stm_indices);
        assert_eq!(first_nstm.download(&compute).unwrap(), first.nstm_indices);
        assert_eq!(first_buckets.download(&compute).unwrap(), first.buckets);
        assert_eq!(slot.targets.download(&compute).unwrap(), second.targets);
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn nnue_pipelined_upload_does_not_overwrite_inflight_pinned_data() {
        use super::*;
        unsafe extern "C" {
            fn bulletou_test_stream_delay(ctx: *mut ffi::BulletOuCudaCppContext) -> i32;
        }
        let compute = Context::new(0).unwrap();
        let upload = Context::new(0).unwrap();
        let mut slot = NnueTrainStepUploadSlot::new(&compute, 4, 1).unwrap();
        let first_targets = F32Buffer::new(&compute, 4).unwrap();
        let first_stm = I32Buffer::new(&compute, 4).unwrap();
        let gate = Event::new(&compute).unwrap();
        let first = NnueTrainStepHostBatch {
            stm_indices: &[1, 2, 3, 4], nstm_indices: &[5, 6, 7, 8],
            targets: &[0.1, 0.2, 0.3, 0.4], entry_weights: &[1.0, 0.9, 0.8, 0.7],
            batch_size: 4, max_active: 1,
        };
        let second = NnueTrainStepHostBatch {
            stm_indices: &[11, 12, 13, 14], nstm_indices: &[15, 16, 17, 18],
            targets: &[0.9, 0.8, 0.7, 0.6], entry_weights: &[0.5, 0.4, 0.3, 0.2],
            batch_size: 4, max_active: 1,
        };
        check(unsafe { bulletou_test_stream_delay(compute.as_ptr()) }).unwrap();
        gate.record(&compute).unwrap();
        gate.wait(&upload).unwrap();
        slot.upload(&upload, first).unwrap();
        slot.wait_upload_on(&compute).unwrap();
        first_targets.copy_from(&compute, &slot.targets).unwrap();
        first_stm.copy_from(&compute, &slot.device_batch.stm_indices).unwrap();
        slot.record_compute_done(&compute).unwrap();
        slot.upload(&upload, second).unwrap();
        slot.wait_upload_on(&compute).unwrap();
        compute.synchronize().unwrap();
        assert_eq!(first_targets.download(&compute).unwrap(), first.targets);
        assert_eq!(first_stm.download(&compute).unwrap(), first.stm_indices);
        assert_eq!(slot.targets.download(&compute).unwrap(), second.targets);
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn hm2_half_grad_gather_two_channels_matches_scalar() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let (batch, features, ft) = (9usize, 7usize, 36usize);
        let pre: Vec<f32> = (0..batch*ft).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.0031).collect();
        let positions = [0i32, 3, 7, 1, 4, 8, 1, 2, 6, 5, 2, 4, 0];
        let offsets = [0i32, 6, 6, 8, 9, 9, 13, 13];
        let initial: Vec<f32> = (0..features*ft).map(|i| (i % 13) as f32 * 0.1).collect();
        let pre = F32Buffer::from_host(&ctx, &pre).unwrap();
        let positions_gpu = I32Buffer::from_host(&ctx, &positions).unwrap();
        let offsets_gpu = I32Buffer::from_host(&ctx, &offsets).unwrap();
        let scalar = F32Buffer::from_host(&ctx, &initial).unwrap();
        let vector = F32Buffer::from_host(&ctx, &initial).unwrap();
        for _ in 0..2 {
            for (out, width) in [(&scalar, 1), (&vector, 2)] {
                check(unsafe { ffi::bulletou_test_sfnn_half_grad_gather(ctx.as_ptr(), pre.as_ptr(),
                    positions_gpu.as_ptr(), offsets_gpu.as_ptr(), out.as_ptr(), batch, features, ft, positions.len(), width) }).unwrap();
            }
        }
        assert_eq!(scalar.download(&ctx).unwrap(), vector.download(&ctx).unwrap());
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn hm2_ft_gather_matches_reference_with_empty_rows_and_accumulation() {
        use super::*;
        let ctx = Context::new(0).unwrap();
        let features = 7usize;
        for ft in [1024usize, 2304] {
            let pre: Vec<f32> = (0..8 * ft).map(|i| ((i % 37) as f32 - 18.0) * 0.003).collect();
            let positions = I32Buffer::from_host(&ctx, &[0, 3, 7, 1, 4, 1, 2, 6]).unwrap();
            let offsets = I32Buffer::from_host(&ctx, &[0, 3, 3, 5, 6, 6, 8, 8]).unwrap();
            let pre = F32Buffer::from_host(&ctx, &pre).unwrap();
            let initial: Vec<f32> = (0..features * ft).map(|i| (i % 13) as f32 * 0.1).collect();
            let reference = F32Buffer::from_host(&ctx, &initial).unwrap();
            let tiled = F32Buffer::from_host(&ctx, &initial).unwrap();
            for add in [0, 1, 1] {
                for (output, flag) in [(&reference, 0), (&tiled, 1)] {
                    check(unsafe { ffi::bulletou_test_sfnn_ft_gather(ctx.as_ptr(), pre.as_ptr(),
                        positions.as_ptr(), offsets.as_ptr(), output.as_ptr(), features, ft, flag, add) }).unwrap();
                }
                assert_eq!(reference.download(&ctx).unwrap(), tiled.download(&ctx).unwrap());
            }
        }
    }
    #[test]
    fn factorizer_rejects_pair_layout_mismatches() {
        let shape = super::SfnnForwardShape {
            num_stacks: 9 * 8,
            factorizer_king_axis_dim: 3,
            factorizer_progress_axis: true,
            factorizer_king_progress_pair: true,
            ..tiny_sfnn_shape()
        };
        let active = super::SfnnFactorizerActive {
            shared: true, king_axis: true, progress_axis: true,
            king_progress_pair: true, ..super::SfnnFactorizerActive::NONE
        };
        assert!(active.validate_for_shape(shape).is_ok());
        assert!(super::SfnnFactorizerActive { king_progress_pair: false, ..active }
            .validate_for_shape(shape).is_err());
        assert!(active.validate_for_shape(super::SfnnForwardShape {
            factorizer_king_progress_pair: false, ..shape
        }).is_err());
        assert!(super::SfnnFactorizerActive::SHARED.validate_for_shape(shape).is_ok());
    }
    mod norm_loss_tests;
    mod dense_qat_reference;
    mod validation_stats {
        include!("validation_stats_tests.rs");
    }
    mod qat {
        include!("qat_tests.rs");
    }
    mod ka2_backward {
        include!("ka2_backward_tests.rs");
    }
    use super::*;

    #[test]
    fn shared_rebase_ratios_validate_without_clamping() {
        assert_eq!(shared_rebase_ratio(1.0, 0.5).unwrap(), 2.0);
        assert_eq!(shared_rebase_ratio(0.0, 2.0).unwrap(), 0.0);
        assert_eq!(shared_rebase_ratio(2.0, 0.0).unwrap(), 0.0);
        for (old, new) in [(f32::NAN, 1.0), (1.0, -1.0), (101.0, 1.0), (1.0, f32::MIN_POSITIVE)] {
            assert!(shared_rebase_ratio(old, new).is_err());
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sfnn_ft_alpha_forward_gradients_and_quantization() {
        const BASE: usize = 131949;
        const VIRTUAL: usize = 1629;
        let ctx = Context::new(0).unwrap();
        let mut weights = tiny_sfnn_weights(tiny_sfnn_shape());
        weights.l2fw = None;
        weights.l2fb = None;
        weights.l3fw = None;
        weights.l3fb = None;
        weights.shape.input_size = BASE + VIRTUAL;
        let shape = weights.shape;
        let l0w: Vec<f32> =
            (0..shape.input_size * shape.ft_size)
                .map(|i| {
                    if i < BASE * shape.ft_size { 0.01 * ((i % 9) as f32 - 4.0) } else { 0.03 * ((i % 7) as f32 - 3.0) }
                })
                .collect();
        weights.l0w = &l0w;
        let batch = SfnnForwardHostBatch {
            stm_indices: &[0, 1629, 1, 1629, -1, -1],
            nstm_indices: &[2, -1, -1, 3, 1630, -1],
            buckets: &[0, 1],
            batch_size: 2,
            max_active: 3,
        };
        let device_batch = SfnnForwardDeviceBatch::from_host(&ctx, batch).unwrap();
        let device_weights = SfnnForwardDeviceWeights::from_host(&ctx, weights).unwrap();
        let active = SfnnFactorizerActive::from_available(&device_weights);
        let forward = SfnnForwardWorkspace::new(&ctx, SfnnForwardWorkspaceLayout::new(shape, 2)).unwrap();
        let backward = SfnnBackwardWorkspace::new(&ctx, SfnnBackwardWorkspaceLayout::new(shape, 2, 3)).unwrap();
        let loss = ScalarLossWorkspace::new(&ctx, ScalarLossWorkspaceLayout::new(2)).unwrap();
        let target = F32Buffer::from_host(&ctx, &[0.25, 0.75]).unwrap();
        let ew = F32Buffer::from_host(&ctx, &[1.0, 1.0]).unwrap();
        for alpha in [0.0, 0.5, 1.0, 2.0] {
            let a = SfnnFactorizerAlpha { ft: alpha, ..SfnnFactorizerAlpha::ONE };
            let folded: Vec<_> = (0..BASE * shape.ft_size)
                .map(|i| l0w[i] + alpha * l0w[BASE * shape.ft_size + i % (VIRTUAL * shape.ft_size)])
                .collect();
            let folded_host = SfnnForwardHostWeights {
                shape: SfnnForwardShape { input_size: BASE, ..shape },
                l0w: &folded,
                ..weights
            };
            sfnn_forward_device_with_factorizer_and_alpha(&ctx, &device_batch, &device_weights, &forward, active, a)
                .unwrap();
            assert_close_slice(
                "FT scaled forward",
                &forward.download_output(&ctx).unwrap(),
                &tiny_sfnn_forward_cpu(batch, folded_host),
                1e-6,
            );
            sfnn_forward_train_device_with_factorizer(
                &ctx,
                &device_batch,
                &device_weights,
                &forward,
                active,
                a,
                Some(&backward.l0w_gradients),
                None,
                None,
            )
            .unwrap();
            assert_close_slice(
                "FT pre-folded training forward",
                &forward.download_output(&ctx).unwrap(),
                &tiny_sfnn_forward_cpu(batch, folded_host),
                1e-6,
            );
            scalar_loss_device_from_buffers(
                &ctx,
                ScalarLossKind::SigmoidPow { pow_exp: 2.0 },
                1.0,
                2,
                &forward.output,
                &target,
                &ew,
                &loss,
            )
            .unwrap();
            // Both the diagnostic and the production backward paths must scale
            // only the virtual gradient, including repeated piece features.
            for train in [false, true] {
                if train {
                    sfnn_backward_train_device_with_factorizer_and_alpha(
                        &ctx,
                        &device_batch,
                        &device_weights,
                        &forward,
                        &loss,
                        &backward,
                        active,
                        a,
                    )
                    .unwrap();
                } else {
                    sfnn_backward_device_with_factorizer_and_alpha(
                        &ctx,
                        &device_batch,
                        &device_weights,
                        &forward,
                        &loss,
                        &backward,
                        active,
                        a,
                    )
                    .unwrap();
                }
                let grad = backward.download(&ctx).unwrap().l0w_gradients;
                let mut expected = vec![0.0; VIRTUAL * shape.ft_size];
                for (i, g) in grad[..BASE * shape.ft_size].iter().enumerate() {
                    expected[i % (VIRTUAL * shape.ft_size)] += alpha * g;
                }
                assert!(
                    grad[..BASE * shape.ft_size].iter().any(|x| x.abs() > 1e-10),
                    "must exercise a nonzero gradient"
                );
                assert_close_slice("FT shared gradient", &grad[BASE * shape.ft_size..], &expected, 1e-6);
            }
            let proxy_shape = SfnnForwardShape { input_size: BASE, ..shape };
            let proxy = SfnnForwardDeviceWeights::new_dense(&ctx, proxy_shape).unwrap();
            sfnn_build_quantized_proxy_device(&ctx, BASE, VIRTUAL, &device_weights, &proxy, active, a, None, None)
                .unwrap();
            let expected: Vec<_> =
                folded.iter().map(|x| (x * 127.0).round().clamp(-32768.0, 32767.0) / 127.0).collect();
            assert_close_slice("FT quantization", &proxy.l0w.download(&ctx).unwrap(), &expected, 1e-6);
        }
    }

    #[test]
    #[ignore = "requires CUDA; checks CYF forward and factorizer gradients"]
    fn cyf_factorizer_forward_and_gradients() {
        const BASE: usize = 291_321;
        const VR: usize = 1_629;
        const PIECE_END: usize = 73_305;
        let ctx = Context::new(0).unwrap();
        let mut weights = tiny_sfnn_weights(tiny_sfnn_shape());
        weights.l2fw = None; weights.l2fb = None; weights.l3fw = None; weights.l3fb = None;
        weights.shape.input_size = BASE + VR;
        let shape = weights.shape;
        let l0w: Vec<f32> = (0..shape.input_size * shape.ft_size)
            .map(|i| 0.01 * ((i % 11) as f32 - 4.0)).collect();
        weights.l0w = &l0w;
        let batch = SfnnForwardHostBatch {
            stm_indices: &[0, 73_305, 291_320, 1, 73_304, -1],
            nstm_indices: &[1, 73_306, -1, 0, 291_320, -1],
            buckets: &[0, 1], batch_size: 2, max_active: 3,
        };
        let device_batch = SfnnForwardDeviceBatch::from_host(&ctx, batch).unwrap();
        let device_weights = SfnnForwardDeviceWeights::from_host(&ctx, weights).unwrap();
        let active = SfnnFactorizerActive::from_available(&device_weights);
        let forward = SfnnForwardWorkspace::new(&ctx, SfnnForwardWorkspaceLayout::new(shape, 2)).unwrap();
        let backward = SfnnBackwardWorkspace::new(&ctx, SfnnBackwardWorkspaceLayout::new(shape, 2, 3)).unwrap();
        let loss = ScalarLossWorkspace::new(&ctx, ScalarLossWorkspaceLayout::new(2)).unwrap();
        let target = F32Buffer::from_host(&ctx, &[0.25, 0.75]).unwrap();
        let ew = F32Buffer::from_host(&ctx, &[1.0, 1.0]).unwrap();
        let alpha = 0.5;
        let a = SfnnFactorizerAlpha { ft: alpha, ..SfnnFactorizerAlpha::ONE };
        let folded: Vec<_> = (0..BASE * shape.ft_size).map(|i| {
            l0w[i] + if i / shape.ft_size < PIECE_END {
                alpha * l0w[BASE * shape.ft_size + i % (VR * shape.ft_size)]
            } else { 0.0 }
        }).collect();
        let folded_host = SfnnForwardHostWeights { shape: SfnnForwardShape { input_size: BASE, ..shape },
            l0w: &folded, ..weights };
        sfnn_forward_device_with_factorizer_and_alpha(&ctx, &device_batch, &device_weights, &forward, active, a).unwrap();
        assert_close_slice("CYF FT forward", &forward.download_output(&ctx).unwrap(), &tiny_sfnn_forward_cpu(batch, folded_host), 1e-6);
        sfnn_forward_train_device_with_factorizer(&ctx, &device_batch, &device_weights, &forward,
            active, a, Some(&backward.l0w_gradients), None, None).unwrap();
        assert_close_slice("CYF folded FT forward", &forward.download_output(&ctx).unwrap(), &tiny_sfnn_forward_cpu(batch, folded_host), 1e-6);
        assert!(backward.l0w_gradients.download(&ctx).unwrap().iter().all(|&v| v == 0.0),
            "temporary folded weights must not remain in the gradient buffer");
        scalar_loss_device_from_buffers(&ctx, ScalarLossKind::SigmoidPow { pow_exp: 2.0 }, 1.0,
            2, &forward.output, &target, &ew, &loss).unwrap();
        for train in [false, true] {
            backward.zero_parameter_gradients(&ctx).unwrap();
            if train { sfnn_backward_train_device_with_factorizer_and_alpha(&ctx, &device_batch, &device_weights, &forward, &loss, &backward, active, a).unwrap(); }
            else { sfnn_backward_device_with_factorizer_and_alpha(&ctx, &device_batch, &device_weights, &forward, &loss, &backward, active, a).unwrap(); }
            let grad = backward.download(&ctx).unwrap().l0w_gradients;
            let mut expected = vec![0.0; VR * shape.ft_size];
            for (i, g) in grad[..PIECE_END * shape.ft_size].iter().enumerate() { expected[i % (VR * shape.ft_size)] += alpha * g; }
            assert!(expected.iter().any(|v| v.abs() > 1e-10));
            assert_close_slice("CYF FT virtual gradient", &grad[BASE * shape.ft_size..], &expected, 1e-6);
            if train {
                let width = shape.ft_size;
                for rows in [&[0usize, 1, 73_304][..], &[73_305usize, 73_306, 291_320][..], &[BASE, BASE + 1][..]] {
                    let index = rows.iter().flat_map(|&row| row * width..(row + 1) * width)
                        .max_by(|&i, &j| grad[i].abs().total_cmp(&grad[j].abs())).unwrap();
                    let analytic = grad[index] as f64;
                    assert!(analytic.abs() > 1e-10, "finite-difference gradient is zero for {rows:?}");
                    let cpu_loss = |delta: f32| {
                        let mut changed = folded.clone();
                        if index < BASE * width { changed[index] += delta; }
                        else {
                            let offset = index - BASE * width;
                            for i in (offset..PIECE_END * width).step_by(VR * width) { changed[i] += alpha * delta; }
                        }
                        let values = tiny_sfnn_forward_cpu(batch, SfnnForwardHostWeights { l0w: &changed, ..folded_host });
                        values.iter().zip([0.25f64, 0.75]).map(|(&x, t)| {
                            let q = 1.0 / (1.0 + (-(x as f64)).exp()); (q - t).powi(2)
                        }).sum::<f64>() / 2.0
                    };
                    let eps = 0.002f32;
                    let numerical = (cpu_loss(eps) - cpu_loss(-eps)) / (2.0 * eps as f64);
                    assert!((analytic - numerical).abs() <= 1e-7 + analytic.abs() * 0.001,
                        "CYF gradient index={index}: analytic={analytic}, numerical={numerical}");
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA; checks EK-only and Threat-only factorizer gradients"]
    fn cyf_variant_piece_factorizer_forward_and_gradients() {
        const VR: usize = 1629; const PIECE_END: usize = 73305;
        let ctx = Context::new(0).unwrap();
        for base in [74_601usize, 290_025] {
            let mut weights = tiny_sfnn_weights(tiny_sfnn_shape());
            weights.l2fw=None; weights.l2fb=None; weights.l3fw=None; weights.l3fb=None;
            weights.shape.input_size=base+VR;
            let shape=weights.shape;
            let values: Vec<f32>=(0..shape.input_size*shape.ft_size).map(|i|0.01*((i%11) as f32-4.0)).collect();
            weights.l0w=&values;
            let stm=[0i32,73_305, (base-1) as i32, 1,73_304,-1];
            let nstm=[1i32,(base-1) as i32,-1,0,73_305,-1];
            let batch=SfnnForwardHostBatch { stm_indices:&stm,nstm_indices:&nstm,buckets:&[0,1],batch_size:2,max_active:3 };
            let device_batch=SfnnForwardDeviceBatch::from_host(&ctx,batch).unwrap();
            let device_weights=SfnnForwardDeviceWeights::from_host(&ctx,weights).unwrap();
            let active=SfnnFactorizerActive::from_available(&device_weights);
            let forward=SfnnForwardWorkspace::new(&ctx,SfnnForwardWorkspaceLayout::new(shape,2)).unwrap();
            let backward=SfnnBackwardWorkspace::new(&ctx,SfnnBackwardWorkspaceLayout::new(shape,2,3)).unwrap();
            let loss=ScalarLossWorkspace::new(&ctx,ScalarLossWorkspaceLayout::new(2)).unwrap();
            let target=F32Buffer::from_host(&ctx,&[0.25,0.75]).unwrap(); let ew=F32Buffer::from_host(&ctx,&[1.0,1.0]).unwrap();
            let alpha=0.5; let a=SfnnFactorizerAlpha {ft:alpha,..SfnnFactorizerAlpha::ONE};
            let folded:Vec<_>=(0..base*shape.ft_size).map(|i| values[i] + if i/shape.ft_size<PIECE_END {
                alpha*values[base*shape.ft_size+i%(VR*shape.ft_size)] } else {0.0}).collect();
            let host=SfnnForwardHostWeights {shape:SfnnForwardShape {input_size:base,..shape},l0w:&folded,..weights};
            sfnn_forward_train_device_with_factorizer(&ctx,&device_batch,&device_weights,&forward,active,a,
                Some(&backward.l0w_gradients),None,None).unwrap();
            assert_close_slice("CYF variant forward",&forward.download_output(&ctx).unwrap(),&tiny_sfnn_forward_cpu(batch,host),1e-6);
            assert!(backward.l0w_gradients.download(&ctx).unwrap().iter().all(|&v| v==0.0));
            scalar_loss_device_from_buffers(&ctx,ScalarLossKind::SigmoidPow {pow_exp:2.0},1.0,2,
                &forward.output,&target,&ew,&loss).unwrap();
            sfnn_backward_train_device_with_factorizer_and_alpha(&ctx,&device_batch,&device_weights,&forward,&loss,&backward,active,a).unwrap();
            let g=backward.l0w_gradients.download(&ctx).unwrap();
            let mut expected=vec![0.0;VR*shape.ft_size];
            for (i,x) in g[..PIECE_END*shape.ft_size].iter().enumerate() {expected[i%(VR*shape.ft_size)]+=alpha*x;}
            assert!(expected.iter().any(|v|v.abs()>1e-10));
            assert_close_slice("CYF variant virtual gradients",&g[base*shape.ft_size..],&expected,1e-6);
        }
    }

    #[test]
    #[ignore = "requires CUDA and approximately 5 GiB GPU memory; tests actual CYF FT dimensions"]
    fn cyf_fp16_forward_and_backward_match_fp32() {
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
        let weights = SfnnForwardDeviceWeights::new_dense(&ctx, shape).unwrap();
        weights.l0w.fill(&ctx, 0.001).unwrap(); weights.l0b.fill(&ctx, 0.2).unwrap();
        weights.l1w.fill(&ctx, 0.001).unwrap(); weights.l1b.fill(&ctx, 0.1).unwrap();
        weights.l2w.fill(&ctx, 0.001).unwrap(); weights.l2b.fill(&ctx, 0.1).unwrap();
        weights.l3w.fill(&ctx, 0.001).unwrap(); weights.l3b.fill(&ctx, 0.0).unwrap();
        let stm: Vec<i32> = [1, 73_305, 291_320].repeat(BATCH);
        let nstm: Vec<i32> = [1630, 73_305, 291_320].repeat(BATCH);
        let buckets = vec![0; BATCH];
        let batch = SfnnForwardDeviceBatch::from_host(&ctx, SfnnForwardHostBatch {
            stm_indices: &stm, nstm_indices: &nstm, buckets: &buckets, batch_size: BATCH, max_active: 3,
        }).unwrap();
        let forward = SfnnForwardWorkspace::new(&ctx, SfnnForwardWorkspaceLayout::new(shape, BATCH)).unwrap();
        let backward = SfnnBackwardWorkspace::new(&ctx, SfnnBackwardWorkspaceLayout::new(shape, BATCH, 3)).unwrap();
        let loss = ScalarLossWorkspace::new(&ctx, ScalarLossWorkspaceLayout::new(BATCH)).unwrap();
        loss.mean_output_gradients.fill(&ctx, 1.0 / BATCH as f32).unwrap();
        let active = SfnnFactorizerActive::NONE;
        let alpha = SfnnFactorizerAlpha { ft: 0.5, ..SfnnFactorizerAlpha::ONE };
        let mut expected_out = Vec::new();
        let mut expected_grad = Vec::new();
        for half in [false, true] {
            ctx.set_sfnn_ft_fp16(half).unwrap(); ctx.set_sfnn_ft_fp16_grad(half).unwrap();
            ctx.set_sfnn_ft_fp16_act(half).unwrap();
            sfnn_forward_device_with_factorizer_and_alpha(&ctx, &batch, &weights, &forward, active, alpha).unwrap();
            let out = forward.download_output(&ctx).unwrap();
            backward.zero_parameter_gradients(&ctx).unwrap();
            sfnn_backward_train_device_with_factorizer_and_alpha(&ctx, &batch, &weights, &forward, &loss,
                &backward, active, alpha).unwrap();
            let grad = backward.l0w_gradients.download(&ctx).unwrap();
            let selected: Vec<_> = [1, 1630, 73_305, 291_320, BASE + 1].into_iter().map(|row| grad[row * WIDTH]).collect();
            assert!(selected.iter().all(|v| v.abs() > 1e-10), "missing active gradient: {selected:?}");
            if !half { expected_out = out; expected_grad = selected; }
            else {
                assert_close_slice("CYF FP16 output", &out, &expected_out, 1e-4);
                assert_close_slice("CYF FP16 gradients", &selected, &expected_grad, 1e-5);
                assert!((selected[4] - 0.5 * (selected[0] + selected[1])).abs() < 1e-5);
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sfnn_halfkahm2_ft_alpha_forward_gradients_and_quantization() {
        const BASE: usize = 73305;
        const VIRTUAL: usize = 1629;
        let ctx = Context::new(0).unwrap();
        let mut weights = tiny_sfnn_weights(tiny_sfnn_shape());
        weights.l2fw = None;
        weights.l2fb = None;
        weights.l3fw = None;
        weights.l3fb = None;
        weights.shape.input_size = BASE + VIRTUAL;
        let shape = weights.shape;
        let l0w: Vec<f32> =
            (0..shape.input_size * shape.ft_size)
                .map(|i| {
                    if i < BASE * shape.ft_size { 0.01 * ((i % 9) as f32 - 4.0) } else { 0.03 * ((i % 7) as f32 - 3.0) }
                })
                .collect();
        weights.l0w = &l0w;
        let batch = SfnnForwardHostBatch {
            stm_indices: &[0, 1629, 1, 1629, -1, -1],
            nstm_indices: &[2, -1, -1, 3, 1630, -1],
            buckets: &[0, 1],
            batch_size: 2,
            max_active: 3,
        };
        let device_batch = SfnnForwardDeviceBatch::from_host(&ctx, batch).unwrap();
        let device_weights = SfnnForwardDeviceWeights::from_host(&ctx, weights).unwrap();
        let active = SfnnFactorizerActive::from_available(&device_weights);
        let forward = SfnnForwardWorkspace::new(&ctx, SfnnForwardWorkspaceLayout::new(shape, 2)).unwrap();
        let backward = SfnnBackwardWorkspace::new(&ctx, SfnnBackwardWorkspaceLayout::new(shape, 2, 3)).unwrap();
        let loss = ScalarLossWorkspace::new(&ctx, ScalarLossWorkspaceLayout::new(2)).unwrap();
        let target = F32Buffer::from_host(&ctx, &[0.25, 0.75]).unwrap();
        let ew = F32Buffer::from_host(&ctx, &[1.0, 1.0]).unwrap();
        for alpha in [0.0, 0.5, 1.0, 2.0] {
            let a = SfnnFactorizerAlpha { ft: alpha, ..SfnnFactorizerAlpha::ONE };
            let folded: Vec<_> = (0..BASE * shape.ft_size)
                .map(|i| l0w[i] + alpha * l0w[BASE * shape.ft_size + i % (VIRTUAL * shape.ft_size)])
                .collect();
            let folded_host = SfnnForwardHostWeights {
                shape: SfnnForwardShape { input_size: BASE, ..shape },
                l0w: &folded,
                ..weights
            };
            sfnn_forward_device_with_factorizer_and_alpha(&ctx, &device_batch, &device_weights, &forward, active, a)
                .unwrap();
            assert_close_slice(
                "FT scaled forward",
                &forward.download_output(&ctx).unwrap(),
                &tiny_sfnn_forward_cpu(batch, folded_host),
                1e-6,
            );
            scalar_loss_device_from_buffers(
                &ctx, ScalarLossKind::SigmoidPow { pow_exp: 2.0 }, 1.0, 2,
                &forward.output, &target, &ew, &loss,
            ).unwrap();
            backward.zero_parameter_gradients(&ctx).unwrap();
            sfnn_backward_train_device_with_factorizer_and_alpha(
                &ctx, &device_batch, &device_weights, &forward, &loss, &backward, active, a,
            ).unwrap();
            let direct_gradients = backward.l0w_gradients.download(&ctx).unwrap();
            // Independently check both physical and virtual FT weights against
            // numerical differences of the CPU forward/loss, away from QAT.
            if alpha == 1.0 {
                let physical_len = BASE * shape.ft_size;
                for (start, end) in [(0, physical_len), (physical_len, direct_gradients.len())] {
                    let index = (start..end).max_by(|&i, &j| direct_gradients[i].abs()
                        .total_cmp(&direct_gradients[j].abs())).unwrap();
                    let analytic = direct_gradients[index] as f64;
                    assert!(analytic.abs() > 1e-10, "finite difference needs nonzero FT gradient");
                    let cpu_loss = |delta: f32| {
                        let mut perturbed = folded.clone();
                        if index < physical_len {
                            perturbed[index] += delta;
                        } else {
                            let offset = index - physical_len;
                            for i in (offset..physical_len).step_by(VIRTUAL * shape.ft_size) {
                                perturbed[i] += alpha * delta;
                            }
                        }
                        let output = tiny_sfnn_forward_cpu(batch, SfnnForwardHostWeights {
                            l0w: &perturbed, ..folded_host
                        });
                        output.iter().zip([0.25f64, 0.75]).map(|(&x, t)| {
                            let q = 1.0 / (1.0 + (-(x as f64)).exp());
                            (q - t).powi(2)
                        }).sum::<f64>() / 2.0
                    };
                    let eps = 0.002f32;
                    let numerical = (cpu_loss(eps) - cpu_loss(-eps)) / (2.0 * eps as f64);
                    eprintln!("FT finite difference index={index}: analytic={analytic:.9e}, numerical={numerical:.9e}");
                    assert!((analytic - numerical).abs() <= 1e-7 + analytic.abs() * 0.001,
                        "FT gradient index={index}: analytic={analytic}, finite_difference={numerical}");
                }
            }
            sfnn_forward_train_device_with_factorizer(
                &ctx,
                &device_batch,
                &device_weights,
                &forward,
                active,
                a,
                Some(&backward.l0w_gradients),
                None,
                None,
            )
            .unwrap();
            assert_close_slice(
                "FT pre-folded training forward",
                &forward.download_output(&ctx).unwrap(),
                &tiny_sfnn_forward_cpu(batch, folded_host),
                1e-6,
            );
            scalar_loss_device_from_buffers(
                &ctx,
                ScalarLossKind::SigmoidPow { pow_exp: 2.0 },
                1.0,
                2,
                &forward.output,
                &target,
                &ew,
                &loss,
            )
            .unwrap();
            // Both the diagnostic and the production backward paths must scale
            // only the virtual gradient, including repeated piece features.
            for train in [false, true] {
                backward.zero_parameter_gradients(&ctx).unwrap();
                if train {
                    sfnn_backward_train_device_with_factorizer_and_alpha(
                        &ctx,
                        &device_batch,
                        &device_weights,
                        &forward,
                        &loss,
                        &backward,
                        active,
                        a,
                    )
                    .unwrap();
                } else {
                    sfnn_backward_device_with_factorizer_and_alpha(
                        &ctx,
                        &device_batch,
                        &device_weights,
                        &forward,
                        &loss,
                        &backward,
                        active,
                        a,
                    )
                    .unwrap();
                }
                let grad = backward.download(&ctx).unwrap().l0w_gradients;
                assert_close_slice("prefold versus direct FT gradients", &grad, &direct_gradients, 1e-6);
                if train {
                    for step in [1, 6] {
                        let params = RangerUpdateParams { radam: RAdamUpdateParams { step, learning_rate: 0.001,
                            ..Default::default() }, ..Default::default() };
                        let update = |gradient: &[f32]| {
                            let weights = F32Buffer::from_host(&ctx, &l0w).unwrap();
                            let gradients = F32Buffer::from_host(&ctx, gradient).unwrap();
                            let state = RangerParamState::from_host_weights(&ctx, &l0w).unwrap();
                            ranger_update_device(&ctx, params, RangerDeviceStateMut {
                                gradients: &gradients, weights: &weights, momentum: &state.momentum,
                                velocity: &state.velocity, slow_params: &state.slow_params,
                            }).unwrap();
                            (weights.download(&ctx).unwrap(), state.momentum.download(&ctx).unwrap(),
                                state.velocity.download(&ctx).unwrap(), state.slow_params.download(&ctx).unwrap())
                        };
                        let direct = update(&direct_gradients);
                        let prefold = update(&grad);
                        for (label, lhs, rhs) in [
                            ("weight", &direct.0, &prefold.0), ("momentum", &direct.1, &prefold.1),
                            ("velocity", &direct.2, &prefold.2), ("slow", &direct.3, &prefold.3),
                        ] { assert_close_slice(label, lhs, rhs, 1e-6); }
                    }
                }
                let mut expected = vec![0.0; VIRTUAL * shape.ft_size];
                for (i, g) in grad[..BASE * shape.ft_size].iter().enumerate() {
                    expected[i % (VIRTUAL * shape.ft_size)] += alpha * g;
                }
                assert!(
                    grad[..BASE * shape.ft_size].iter().any(|x| x.abs() > 1e-10),
                    "must exercise a nonzero gradient"
                );
                assert_close_slice("FT shared gradient", &grad[BASE * shape.ft_size..], &expected, 1e-6);
            }
            let proxy_shape = SfnnForwardShape { input_size: BASE, ..shape };
            let proxy = SfnnForwardDeviceWeights::new_dense(&ctx, proxy_shape).unwrap();
            sfnn_build_quantized_proxy_device(&ctx, BASE, VIRTUAL, &device_weights, &proxy, active, a, None, None)
                .unwrap();
            let expected: Vec<_> =
                folded.iter().map(|x| (x * 127.0).round().clamp(-32768.0, 32767.0) / 127.0).collect();
            assert_close_slice("FT quantization", &proxy.l0w.download(&ctx).unwrap(), &expected, 1e-6);
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sfnn_shared_rebase_preserves_forward_and_optimizer() {
        const BASE: usize = 131949;
        const VIRTUAL: usize = 1629;
        let ctx = Context::new(0).unwrap();
        let mut weights = tiny_sfnn_weights(tiny_sfnn_shape());
        weights.l2fw = None;
        weights.l2fb = None;
        weights.l3fw = None;
        weights.l3fb = None;
        weights.shape.input_size = BASE + VIRTUAL;
        let l0w = vec![0.01; weights.shape.input_size * weights.shape.ft_size];
        weights.l0w = &l0w;
        let shape = weights.shape;
        let mut runner = SfnnTrainStepRunner::new(&ctx, weights, 2, 3).unwrap();
        let active = runner.factorizer;
        let batch = SfnnForwardHostBatch {
            stm_indices: &[0, 1, -1, 2, -1, -1],
            nstm_indices: &[2, -1, -1, 0, 3, -1],
            buckets: &[0, 1],
            batch_size: 2,
            max_active: 3,
        };
        let device_batch = SfnnForwardDeviceBatch::from_host(&ctx, batch).unwrap();
        let forward = SfnnForwardWorkspace::new(&ctx, SfnnForwardWorkspaceLayout::new(shape, 2)).unwrap();
        runner.set_residual_count_gates_by_stack(&ctx, Some(&[0.5, 0.25])).unwrap();
        runner
            .optimizer_states
            .l1fw
            .as_ref()
            .unwrap()
            .momentum
            .upload(&ctx, &vec![2.0; shape.ft_size * shape.l1_out()])
            .unwrap();
        runner
            .optimizer_states
            .l1fw
            .as_ref()
            .unwrap()
            .velocity
            .upload(&ctx, &vec![4.0; shape.ft_size * shape.l1_out()])
            .unwrap();
        runner.forward_current_weights(&ctx, &device_batch, &forward).unwrap();
        let expected = forward.download_output(&ctx).unwrap();
        let old_l1_shared = runner.weights.l1fw.as_ref().unwrap().download(&ctx).unwrap();
        runner.rebase_shared_factorizer_terms(&ctx, 1.0, 2.0, 1.0, 0.5).unwrap();
        runner
            .set_factorizer_config(active, SfnnFactorizerAlpha { ft: 2.0, shared: 0.5, ..SfnnFactorizerAlpha::ONE })
            .unwrap();
        runner.forward_current_weights(&ctx, &device_batch, &forward).unwrap();
        assert_close_slice("positive rebase forward", &forward.download_output(&ctx).unwrap(), &expected, 1e-6);
        assert_close_slice(
            "shared weight ratio",
            &runner.weights.l1fw.as_ref().unwrap().download(&ctx).unwrap(),
            &old_l1_shared.iter().map(|x| x * 2.0).collect::<Vec<_>>(),
            1e-7,
        );
        let state = runner.read_optimizer_states(&ctx).unwrap();
        assert!(state.l1fw.as_ref().unwrap().momentum.iter().all(|x| *x == 1.0));
        assert!(state.l1fw.as_ref().unwrap().velocity.iter().all(|x| *x == 1.0));
        assert_close_slice(
            "shared slow ratio",
            &state.l1fw.as_ref().unwrap().slow_params,
            &old_l1_shared.iter().map(|x| x * 2.0).collect::<Vec<_>>(),
            1e-7,
        );
        let ft = runner.weights.l0w.download(&ctx).unwrap();
        assert!((ft[BASE * shape.ft_size] - 0.005).abs() < 1e-7);

        // Failure must leave FT as well as L1 unchanged.
        runner.set_residual_count_gates_by_stack(&ctx, Some(&[0.5, 0.0])).unwrap();
        assert!(runner.rebase_shared_factorizer_terms(&ctx, 2.0, 1.0, 0.5, 0.0).is_err());
        assert_eq!(ft, runner.weights.l0w.download(&ctx).unwrap());
        runner.set_residual_count_gates_by_stack(&ctx, Some(&[0.5, 0.25])).unwrap();
        runner.rebase_shared_factorizer_terms(&ctx, 2.0, 0.0, 0.5, 0.0).unwrap();
        runner
            .set_factorizer_config(active, SfnnFactorizerAlpha { ft: 0.0, shared: 0.0, ..SfnnFactorizerAlpha::ONE })
            .unwrap();
        runner.forward_current_weights(&ctx, &device_batch, &forward).unwrap();
        assert_close_slice("zero rebase forward", &forward.download_output(&ctx).unwrap(), &expected, 1e-6);
        let state = runner.read_optimizer_states(&ctx).unwrap();
        assert!(state.l1w.momentum.iter().all(|x| *x == 0.0));
        assert!(state.l1fw.as_ref().unwrap().slow_params.iter().all(|x| *x == 0.0));
        // Dormant shared momentum/slow weights must not reappear on reactivation.
        runner.weights.l1fw.as_ref().unwrap().upload(&ctx, &vec![99.0; shape.ft_size * shape.l1_out()]).unwrap();
        runner.rebase_shared_factorizer_terms(&ctx, 0.0, 1.0, 0.0, 1.0).unwrap();
        runner.set_factorizer_config(active, SfnnFactorizerAlpha::ONE).unwrap();
        runner.forward_current_weights(&ctx, &device_batch, &forward).unwrap();
        assert_close_slice("reactivated forward", &forward.download_output(&ctx).unwrap(), &expected, 1e-6);
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sfnn_halfkahm2_shared_rebase_preserves_forward_and_optimizer() {
        const BASE: usize = 73305;
        const VIRTUAL: usize = 1629;
        let ctx = Context::new(0).unwrap();
        let mut weights = tiny_sfnn_weights(tiny_sfnn_shape());
        weights.l2fw = None;
        weights.l2fb = None;
        weights.l3fw = None;
        weights.l3fb = None;
        weights.shape.input_size = BASE + VIRTUAL;
        let l0w = vec![0.01; weights.shape.input_size * weights.shape.ft_size];
        weights.l0w = &l0w;
        let shape = weights.shape;
        let mut runner = SfnnTrainStepRunner::new(&ctx, weights, 2, 3).unwrap();
        let active = runner.factorizer;
        let batch = SfnnForwardHostBatch {
            stm_indices: &[0, 1, -1, 2, -1, -1],
            nstm_indices: &[2, -1, -1, 0, 3, -1],
            buckets: &[0, 1],
            batch_size: 2,
            max_active: 3,
        };
        let device_batch = SfnnForwardDeviceBatch::from_host(&ctx, batch).unwrap();
        let forward = SfnnForwardWorkspace::new(&ctx, SfnnForwardWorkspaceLayout::new(shape, 2)).unwrap();
        runner.set_residual_count_gates_by_stack(&ctx, Some(&[0.5, 0.25])).unwrap();
        runner
            .optimizer_states
            .l1fw
            .as_ref()
            .unwrap()
            .momentum
            .upload(&ctx, &vec![2.0; shape.ft_size * shape.l1_out()])
            .unwrap();
        runner
            .optimizer_states
            .l1fw
            .as_ref()
            .unwrap()
            .velocity
            .upload(&ctx, &vec![4.0; shape.ft_size * shape.l1_out()])
            .unwrap();
        runner.forward_current_weights(&ctx, &device_batch, &forward).unwrap();
        let expected = forward.download_output(&ctx).unwrap();
        let old_l1_shared = runner.weights.l1fw.as_ref().unwrap().download(&ctx).unwrap();
        runner.rebase_shared_factorizer_terms(&ctx, 1.0, 2.0, 1.0, 0.5).unwrap();
        runner
            .set_factorizer_config(active, SfnnFactorizerAlpha { ft: 2.0, shared: 0.5, ..SfnnFactorizerAlpha::ONE })
            .unwrap();
        runner.forward_current_weights(&ctx, &device_batch, &forward).unwrap();
        assert_close_slice("positive rebase forward", &forward.download_output(&ctx).unwrap(), &expected, 1e-6);
        assert_close_slice(
            "shared weight ratio",
            &runner.weights.l1fw.as_ref().unwrap().download(&ctx).unwrap(),
            &old_l1_shared.iter().map(|x| x * 2.0).collect::<Vec<_>>(),
            1e-7,
        );
        let state = runner.read_optimizer_states(&ctx).unwrap();
        assert!(state.l1fw.as_ref().unwrap().momentum.iter().all(|x| *x == 1.0));
        assert!(state.l1fw.as_ref().unwrap().velocity.iter().all(|x| *x == 1.0));
        assert_close_slice(
            "shared slow ratio",
            &state.l1fw.as_ref().unwrap().slow_params,
            &old_l1_shared.iter().map(|x| x * 2.0).collect::<Vec<_>>(),
            1e-7,
        );
        let ft = runner.weights.l0w.download(&ctx).unwrap();
        assert!((ft[BASE * shape.ft_size] - 0.005).abs() < 1e-7);

        // Failure must leave FT as well as L1 unchanged.
        runner.set_residual_count_gates_by_stack(&ctx, Some(&[0.5, 0.0])).unwrap();
        assert!(runner.rebase_shared_factorizer_terms(&ctx, 2.0, 1.0, 0.5, 0.0).is_err());
        assert_eq!(ft, runner.weights.l0w.download(&ctx).unwrap());
        runner.set_residual_count_gates_by_stack(&ctx, Some(&[0.5, 0.25])).unwrap();
        runner.rebase_shared_factorizer_terms(&ctx, 2.0, 0.0, 0.5, 0.0).unwrap();
        runner
            .set_factorizer_config(active, SfnnFactorizerAlpha { ft: 0.0, shared: 0.0, ..SfnnFactorizerAlpha::ONE })
            .unwrap();
        runner.forward_current_weights(&ctx, &device_batch, &forward).unwrap();
        assert_close_slice("zero rebase forward", &forward.download_output(&ctx).unwrap(), &expected, 1e-6);
        let state = runner.read_optimizer_states(&ctx).unwrap();
        assert!(state.l1w.momentum.iter().all(|x| *x == 0.0));
        assert!(state.l1fw.as_ref().unwrap().slow_params.iter().all(|x| *x == 0.0));
        // Dormant shared momentum/slow weights must not reappear on reactivation.
        runner.weights.l1fw.as_ref().unwrap().upload(&ctx, &vec![99.0; shape.ft_size * shape.l1_out()]).unwrap();
        runner.rebase_shared_factorizer_terms(&ctx, 0.0, 1.0, 0.0, 1.0).unwrap();
        runner.set_factorizer_config(active, SfnnFactorizerAlpha::ONE).unwrap();
        runner.forward_current_weights(&ctx, &device_batch, &forward).unwrap();
        assert_close_slice("reactivated forward", &forward.download_output(&ctx).unwrap(), &expected, 1e-6);
    }

    #[test]
    fn ranger_default_disables_weight_clipping() {
        let params = RangerUpdateParams::default();
        params.validate().unwrap();
        assert_eq!((params.radam.min_weight, params.radam.max_weight), (f32::MIN, f32::MAX));
    }

    #[test]
    fn sfnn_tatara_clip_policy_matches_tensor_groups() {
        let policy = SfnnLayerLrMultipliers { tatara_weight_clip: true, ..Default::default() };
        for layer in [SfnnUpdateLayer::L0, SfnnUpdateLayer::L1, SfnnUpdateLayer::L2, SfnnUpdateLayer::L3] {
            for kind in [SfnnUpdateParamKind::Weight, SfnnUpdateParamKind::Bias] {
                let original = RangerUpdateParams::default();
                let p = policy.clip_params(original, layer, kind);
                let limit = match (layer, kind) {
                    (SfnnUpdateLayer::L0, _) | (SfnnUpdateLayer::L3, SfnnUpdateParamKind::Bias) => f32::MAX,
                    _ => 1.984375,
                };
                assert_eq!((p.radam.min_weight, p.radam.max_weight), (-limit, limit));
                assert!(!p.clip_after_lookahead);
                // A uniform override, including "off", must pass through untouched.
                for limit in [f32::MAX, 0.5] {
                    let custom = RangerUpdateParams {
                        radam: RAdamUpdateParams { min_weight: -limit, max_weight: limit, ..Default::default() },
                        ..original
                    };
                    assert_eq!(SfnnLayerLrMultipliers::default().clip_params(custom, layer, kind), custom);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sfnn_tatara_clipping_gpu_dispatch_and_disable() {
        // Keep this small enough to run alongside a real trainer. Check actual
        // tensor dispatch, not only the policy helper, including L1 shared/axis.
        fn groups(r: &SfnnTrainStepRunner) -> Vec<(&str, &F32Buffer, &F32Buffer, &RangerParamState, bool, bool, bool)> {
            macro_rules! group {
                ($w:ident, $g:ident, $bounded:expr, $l1:expr, $stacked:expr) => {
                    (
                        stringify!($w),
                        &r.weights.$w,
                        &r.backward_workspace.$g,
                        &r.optimizer_states.$w,
                        $bounded,
                        $l1,
                        $stacked,
                    )
                };
            }
            let mut out = vec![
                group!(l0w, l0w_gradients, false, false, false),
                group!(l0b, l0b_gradients, false, false, false),
                group!(l1w, l1w_gradients, true, true, true),
                group!(l1b, l1b_gradients, true, true, true),
                group!(l2w, l2w_gradients, true, false, true),
                group!(l2b, l2b_gradients, true, false, true),
                group!(l3w, l3w_gradients, true, false, true),
                group!(l3b, l3b_gradients, false, false, true),
            ];
            macro_rules! optional {
                ($w:ident, $g:ident) => {
                    out.push((
                        stringify!($w),
                        r.weights.$w.as_ref().unwrap(),
                        &r.backward_workspace.$g,
                        r.optimizer_states.$w.as_ref().unwrap(),
                        true,
                        true,
                        false,
                    ));
                };
            }
            optional!(l1fw, l1fw_gradients);
            optional!(l1fb, l1fb_gradients);
            optional!(l1axw, l1axw_gradients);
            optional!(l1axb, l1axb_gradients);
            out
        }
        let ctx = Context::new(0).unwrap();
        let mut host = tiny_sfnn_weights(tiny_sfnn_shape());
        host.shape.factorizer_king_axis_dim = 1;
        let axw = vec![0.0; host.shape.factorizer_axis_count() * host.shape.ft_size * host.shape.l1_out()];
        let axb = vec![0.0; host.shape.factorizer_axis_count() * host.shape.l1_out()];
        host.l1axw = Some(&axw);
        host.l1axb = Some(&axb);
        host.l2fw = None;
        host.l2fb = None;
        host.l3fw = None;
        host.l3fb = None;
        let mut runner = SfnnTrainStepRunner::new(&ctx, host, 2, 3).unwrap();
        for dirty in [false, true] {
            for freeze_l1 in [false, true] {
                // None: tatara defaults; 0: off; 0.5: explicit uniform override.
                for clip in [None, Some(0.0), Some(0.5)] {
                    for (_, w, g, state, _, _, _) in groups(&runner) {
                        let values: Vec<_> = (0..w.len()).map(|i| [-3.0, 3.0, 0.123][i % 3]).collect();
                        w.upload(&ctx, &values).unwrap();
                        g.fill(&ctx, 0.5).unwrap();
                        state.momentum.fill(&ctx, 0.0).unwrap();
                        state.velocity.fill(&ctx, 0.0).unwrap();
                        state.slow_params.upload(&ctx, &values).unwrap();
                    }
                    let limit = clip.filter(|x| *x > 0.0).unwrap_or(f32::MAX);
                    let params = RangerUpdateParams {
                        radam: RAdamUpdateParams {
                            step: 1,
                            learning_rate: 0.01,
                            min_weight: -limit,
                            max_weight: limit,
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                    let policy = SfnnLayerLrMultipliers {
                        l1: if freeze_l1 { 0.0 } else { 1.0 },
                        tatara_weight_clip: clip.is_none(),
                        ..Default::default()
                    };
                    runner
                        .update_weights_with_lr_multipliers_and_dirty_buckets(
                            &ctx,
                            params,
                            policy,
                            if dirty { Some(&[1]) } else { None },
                        )
                        .unwrap();
                    for (name, w, _, state, bounded, l1, stacked) in groups(&runner) {
                        let values = w.download(&ctx).unwrap();
                        let m = state.momentum.download(&ctx).unwrap();
                        let v = state.velocity.download(&ctx).unwrap();
                        let limit = if clip.is_none() && bounded { 1.984375 } else { limit };
                        for (i, actual) in values.iter().enumerate() {
                            let initial: f32 = [-3.0, 3.0, 0.123][i % 3];
                            let updated = !(freeze_l1 && l1 || dirty && stacked && i < w.len() / 2);
                            let expected = if updated { (initial - 0.005).clamp(-limit, limit) } else { initial };
                            assert!(
                                (actual - expected).abs() < 1e-6,
                                "{name}[{i}] dirty={dirty} freeze={freeze_l1} clip={clip:?}: {actual} != {expected}"
                            );
                            assert!((m[i] - if updated { 0.05 } else { 0.0 }).abs() < 1e-6);
                            assert!((v[i] - if updated { 0.00025 } else { 0.0 }).abs() < 1e-7);
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn ranger_tatara_lookahead_interpolates_without_second_clip() {
        let ctx = Context::new(0).unwrap();
        // Simulate resuming a state whose slow weights are outside the bounds.
        // tatara clamps the RAdam result, then interpolates without a second clamp.
        for stride in [3, 4] {
            for dirty in [false, true] {
                let len = stride * 2;
                let weights = F32Buffer::from_host(&ctx, &vec![3.0; len]).unwrap();
                let gradients = F32Buffer::from_host(&ctx, &vec![0.5; len]).unwrap();
                let state = RangerParamState::from_host_weights(&ctx, &vec![3.0; len]).unwrap();
                let params = SfnnLayerLrMultipliers { tatara_weight_clip: true, ..Default::default() }.clip_params(
                    RangerUpdateParams {
                        radam: RAdamUpdateParams { step: 6, learning_rate: 0.01, ..Default::default() },
                        ..Default::default()
                    },
                    SfnnUpdateLayer::L1,
                    SfnnUpdateParamKind::Weight,
                );
                let buckets = I32Buffer::from_host(&ctx, &[1]).unwrap();
                update_stacked_param_group_with_lr_multiplier(
                    &ctx,
                    params,
                    &gradients,
                    &weights,
                    &state,
                    1.0,
                    if dirty { Some((&buckets, 1)) } else { None },
                    stride,
                )
                .unwrap();
                let got = weights.download(&ctx).unwrap();
                let slow = state.slow_params.download(&ctx).unwrap();
                for i in 0..len {
                    let expected = if dirty && i < stride { 3.0 } else { (1.984375 + 3.0) * 0.5 };
                    assert_eq!(got[i], expected);
                    assert_eq!(slow[i], expected);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn ranger_optional_weight_clip_covers_lookahead_and_dirty_updates() {
        let ctx = Context::new(0).unwrap();
        // Stride 3 exercises scalar kernels; stride 4 exercises vector kernels.
        for stride in [3, 4] {
            let len = stride * 2;
            let weights: Vec<f32> = (0..len).map(|i| if i % 2 == 0 { -3.0 } else { 3.0 }).collect();
            let gradients: Vec<f32> = weights.iter().map(|w| -w.signum() * 0.5).collect();
            let slow: Vec<f32> = weights.iter().map(|w| w.signum() * 8.0).collect();
            for step in [1, 6] {
                for clip in [None, Some(0.5_f32), Some(1.98_f32)] {
                    let limit = clip.unwrap_or(f32::MAX);
                    let params = RangerUpdateParams {
                        radam: RAdamUpdateParams {
                            step,
                            learning_rate: 0.01,
                            min_weight: -limit,
                            max_weight: limit,
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                    let mut expected_w = weights.clone();
                    let mut expected_g = gradients.clone();
                    let mut expected_m = vec![0.0; len];
                    let mut expected_v = vec![0.0; len];
                    let mut expected_slow = slow.clone();
                    ranger_update_host(
                        0,
                        params,
                        RangerStateMut {
                            gradients: &mut expected_g,
                            weights: &mut expected_w,
                            momentum: &mut expected_m,
                            velocity: &mut expected_v,
                            slow_params: &mut expected_slow,
                        },
                    )
                    .unwrap();
                    for w in &expected_w {
                        if let Some(clip) = clip {
                            assert_eq!(w.abs(), clip, "step={step}, clip={clip}");
                        } else {
                            assert!(w.abs() > 3.0, "disabled clipping must preserve updates beyond 1.98");
                        }
                    }
                    if step == 6 {
                        assert_eq!(expected_slow, expected_w);
                    }
                    for dirty in [false, true] {
                        let w = F32Buffer::from_host(&ctx, &weights).unwrap();
                        let g = F32Buffer::from_host(&ctx, &gradients).unwrap();
                        let m = F32Buffer::from_host(&ctx, &vec![0.0; len]).unwrap();
                        let v = F32Buffer::from_host(&ctx, &vec![0.0; len]).unwrap();
                        let s = F32Buffer::from_host(&ctx, &slow).unwrap();
                        if dirty {
                            let buckets = I32Buffer::from_host(&ctx, &[1]).unwrap();
                            ranger_update_stacked_dirty_device(
                                &ctx,
                                params,
                                RangerStackedDirtyDeviceStateMut {
                                    weights: &w,
                                    gradients: &g,
                                    momentum: &m,
                                    velocity: &v,
                                    slow_params: &s,
                                    dirty_buckets: &buckets,
                                    dirty_count: 1,
                                    stride,
                                },
                            )
                            .unwrap();
                        } else {
                            ranger_update_device(
                                &ctx,
                                params,
                                RangerDeviceStateMut {
                                    weights: &w,
                                    gradients: &g,
                                    momentum: &m,
                                    velocity: &v,
                                    slow_params: &s,
                                },
                            )
                            .unwrap();
                        }
                        let actual_w = w.download(&ctx).unwrap();
                        let actual_s = s.download(&ctx).unwrap();
                        for i in 0..len {
                            let (expected, expected_s) = if dirty && i < stride {
                                (weights[i], slow[i])
                            } else {
                                (expected_w[i], expected_slow[i])
                            };
                            assert!((actual_w[i] - expected).abs() < 1e-6);
                            assert!((actual_s[i] - expected_s).abs() < 1e-6);
                        }
                        // Clipping weights must not discard the computed moments.
                        let actual_m = m.download(&ctx).unwrap();
                        let actual_v = v.download(&ctx).unwrap();
                        for i in (if dirty { stride } else { 0 })..len {
                            assert!((actual_m[i] - expected_m[i]).abs() < 1e-6);
                            assert!((actual_v[i] - expected_v[i]).abs() < 1e-6);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn radam_step_scale_matches_reference_points() {
        let step1 = RAdamUpdateParams { step: 1, ..Default::default() }.step_scale().unwrap();
        assert!(!step1.use_denom);
        assert!((step1.step_size - 10.0).abs() < 0.00001);

        let step6 = RAdamUpdateParams { step: 6, ..Default::default() }.step_scale().unwrap();
        assert!(step6.use_denom);
        let beta2 = 0.999f32;
        let t = 6.0f32;
        let b2t = beta2.powf(t);
        let max = 2.0 / (1.0 - beta2) - 1.0;
        let n = max - 2.0 * t * b2t / (1.0 - b2t);
        let expected = ((1.0 - b2t) * (n - 4.0) / (max - 4.0) * (n - 2.0) / n * max / (max - 2.0)).sqrt()
            / (1.0 - 0.9f32.powf(t));
        assert!((step6.step_size - expected).abs() < 1e-6);
        assert!(RAdamUpdateParams { n_sma_threshold: 0.0, ..Default::default() }.step_scale().is_err());
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn adamw_matches_bias_corrected_reference_with_fp32_and_fp16_moments() {
        let ctx = Context::new(0).unwrap();
        for half_mode in [false, true] {
            let mut expected = [0.4f32, -0.8, 0.1, 0.0];
            let w = F32Buffer::from_host(&ctx, &expected).unwrap();
            let g = F32Buffer::new(&ctx, expected.len()).unwrap();
            let state = RangerParamState::from_host_weights(&ctx, &expected).unwrap();
            let half = half_mode.then(|| FtHalfMoments::new(&ctx, &state, false).unwrap());
            let mut m = [0.0f32; 4];
            let mut v = [0.0f32; 4];
            for step in 1..=12 {
                let grad = [0.007f32, -0.001, step as f32 * 0.0002, -0.003];
                g.upload(&ctx, &grad).unwrap();
                let p = RangerUpdateParams { radam: RAdamUpdateParams { step, learning_rate: 0.005,
                    gradient_factor: 0.5, decay: 0.2, epsilon: 0.0001, ..Default::default() },
                    lookahead_period: 2, ..Default::default() };
                ranger_update_device_with_half_moments_mode(&ctx, p, RangerDeviceStateMut {
                    gradients: &g, weights: &w, momentum: &state.momentum,
                    velocity: &state.velocity, slow_params: &state.slow_params,
                }, half.as_ref(), true).unwrap();
                let b1 = p.radam.beta1;
                let b2 = p.radam.beta2;
                let c1 = 1.0 - b1.powf(step as f32);
                let c2 = 1.0 - b2.powf(step as f32);
                for i in 0..4 {
                    let grad = 0.5 * grad[i];
                    m[i] = b1 * m[i] + (1.0 - b1) * grad;
                    v[i] = b2 * v[i] + (1.0 - b2) * grad * grad;
                    expected[i] = expected[i] * (1.0 - 0.005 * 0.2)
                        - 0.005 * (m[i] / c1) / ((v[i] / c2).sqrt() + 0.0001);
                }
                if let Some(half) = &half {
                    half.decode(&ctx, &state).unwrap();
                    m.copy_from_slice(&state.momentum.download(&ctx).unwrap());
                    v.copy_from_slice(&state.velocity.download(&ctx).unwrap());
                }
            }
            for (actual, reference) in w.download(&ctx).unwrap().iter().zip(expected) {
                assert!((actual - reference).abs() < 2e-5, "half={half_mode}: {actual} != {reference}");
            }
            assert!(g.download(&ctx).unwrap().iter().all(|&x| x == 0.0));
        }
    }

    #[test]
    fn nnue_shape_validation_reports_weight_mismatch() {
        let shape = NnueForwardShape { input_size: 4, l1: 2, l2: 2, l3: 1 };
        let weights = NnueForwardHostWeights {
            shape,
            l0w: &[0.0; 7],
            l0b: &[0.0; 2],
            l1w: &[0.0; 8],
            l1b: &[0.0; 2],
            l2w: &[0.0; 2],
            l2b: &[0.0; 1],
            outw: &[0.0; 1],
            outb: &[0.0; 1],
        };

        let err = weights.validate().unwrap_err();

        assert!(err.to_string().contains("l0w length mismatch"));
    }

    #[test]
    fn nnue_workspace_layout_counts_forward_activations() {
        let shape = NnueForwardShape { input_size: 4, l1: 2, l2: 3, l3: 1 };
        let layout = NnueForwardWorkspaceLayout::new(shape, 5);

        assert_eq!(layout.l0_len(), 10);
        assert_eq!(layout.combined_len(), 20);
        assert_eq!(layout.hidden1_len(), 15);
        assert_eq!(layout.hidden2_len(), 5);
        assert_eq!(layout.output_len(), 5);
    }

    #[test]
    fn sfnn_workspace_layout_counts_forward_activations() {
        let shape = SfnnForwardShape {
            input_size: 4,
            ft_size: 4,
            l1_hidden: 2,
            l1_skip: true,
            l2_size: 3,
            num_stacks: 2,
            l1_group_count: 1,
            l1_common_size: 0,
            l1_shard_size: 0,
            factorizer_king_axis_dim: 0,
            factorizer_hand_axis_dim: 0,
            factorizer_progress_axis: false,
            factorizer_king_hand_pair: false,
            factorizer_king_progress_pair: false,
            factorizer_hand_progress_pair: false,
        };
        let layout = SfnnForwardWorkspaceLayout::new(shape, 5);

        assert_eq!(shape.l1_out(), 3);
        assert_eq!(shape.l2_in(), 4);
        assert_eq!(layout.l0_len(), 20);
        assert_eq!(layout.combined_len(), 20);
        assert_eq!(layout.l1_len(), 15);
        assert_eq!(layout.l2_input_len(), 20);
        assert_eq!(layout.l2_len(), 15);
        assert_eq!(layout.output_len(), 5);
    }

    #[test]
    fn sfnn_update_scope_selects_expected_parameter_groups() {
        let all = SfnnLayerLrMultipliers::default();
        assert_eq!(all.active_momentum_groups(), [true; 8]);
        assert_eq!(all.param_multiplier(SfnnUpdateLayer::L0, SfnnUpdateParamKind::Weight), 1.0);
        assert_eq!(all.param_multiplier(SfnnUpdateLayer::L3, SfnnUpdateParamKind::Bias), 1.0);

        let l3_bias_only = SfnnLayerLrMultipliers { update_scope: SfnnUpdateScope::L3BiasOnly, ..Default::default() };
        assert_eq!(l3_bias_only.active_momentum_groups(), [false, false, false, false, false, false, false, true]);
        assert_eq!(l3_bias_only.param_multiplier(SfnnUpdateLayer::L3, SfnnUpdateParamKind::Bias), 1.0);
        assert_eq!(l3_bias_only.param_multiplier(SfnnUpdateLayer::L3, SfnnUpdateParamKind::Weight), 0.0);
        assert_eq!(l3_bias_only.param_multiplier(SfnnUpdateLayer::L2, SfnnUpdateParamKind::Bias), 0.0);

        let bias_only = SfnnLayerLrMultipliers { update_scope: SfnnUpdateScope::BiasOnly, ..Default::default() };
        assert_eq!(bias_only.active_momentum_groups(), [false, true, false, true, false, true, false, true]);
        assert_eq!(bias_only.param_multiplier(SfnnUpdateLayer::L1, SfnnUpdateParamKind::Bias), 1.0);
        assert_eq!(bias_only.param_multiplier(SfnnUpdateLayer::L1, SfnnUpdateParamKind::Weight), 0.0);

        let l2_l3 = SfnnLayerLrMultipliers { update_scope: SfnnUpdateScope::L2L3, ..Default::default() };
        assert_eq!(l2_l3.active_momentum_groups(), [false, false, false, false, true, true, true, true]);
        assert_eq!(l2_l3.param_multiplier(SfnnUpdateLayer::L1, SfnnUpdateParamKind::Weight), 0.0);
        assert_eq!(l2_l3.param_multiplier(SfnnUpdateLayer::L2, SfnnUpdateParamKind::Weight), 1.0);
        assert_eq!(l2_l3.param_multiplier(SfnnUpdateLayer::L3, SfnnUpdateParamKind::Bias), 1.0);

        let frozen = SfnnLayerLrMultipliers { l1: 0.0, l2_bias: 0.0, ..Default::default() };
        assert_eq!(frozen.active_momentum_groups(), [true, true, false, false, true, false, true, true]);

        let residual_decay = SfnnLayerLrMultipliers { factorizer_residual_decay: 0.000001, ..Default::default() };
        assert!(residual_decay.validate().is_ok());

        let invalid_decay = SfnnLayerLrMultipliers { factorizer_residual_decay: f32::NAN, ..Default::default() };
        assert!(invalid_decay.validate().is_err());
    }

    #[test]
    fn sfnn_shape_validation_allows_progress_multiplier_for_axis_factorizer() {
        let shape = SfnnForwardShape {
            input_size: 4,
            ft_size: 4,
            l1_hidden: 2,
            l1_skip: true,
            l2_size: 3,
            num_stacks: 64 * 9 * 2,
            l1_group_count: 1,
            l1_common_size: 0,
            l1_shard_size: 0,
            factorizer_king_axis_dim: 3,
            factorizer_hand_axis_dim: 8,
            factorizer_progress_axis: false,
            factorizer_king_hand_pair: false,
            factorizer_king_progress_pair: false,
            factorizer_hand_progress_pair: false,
        };

        assert_eq!(shape.factorizer_stack_count(), 64 * 9);
        assert_eq!(shape.factorizer_progress_multiplier(), 2);
        assert!(validate_sfnn_shape(shape).is_ok());

        let invalid_shape = SfnnForwardShape { num_stacks: 64 * 9 * 2 + 1, ..shape };
        let err = validate_sfnn_shape(invalid_shape).unwrap_err();
        assert!(err.to_string().contains("do not divide num_stacks"), "{err}");
    }

    #[test]
    fn sfnn_backward_workspace_layout_counts_gradients() {
        let shape = SfnnForwardShape {
            input_size: 4,
            ft_size: 4,
            l1_hidden: 2,
            l1_skip: true,
            l2_size: 3,
            num_stacks: 2,
            l1_group_count: 1,
            l1_common_size: 0,
            l1_shard_size: 0,
            factorizer_king_axis_dim: 0,
            factorizer_hand_axis_dim: 0,
            factorizer_progress_axis: false,
            factorizer_king_hand_pair: false,
            factorizer_king_progress_pair: false,
            factorizer_hand_progress_pair: false,
        };
        let layout = SfnnBackwardWorkspaceLayout::new(shape, 5, 3);

        assert_eq!(layout.l2_gradients_len(), 15);
        assert_eq!(layout.l1_gradients_len(), 15);
        assert_eq!(layout.l2_input_gradients_len(), 20);
        assert_eq!(layout.combined_gradients_len(), 20);
        assert_eq!(layout.l0_gradients_len(), 20);
        assert_eq!(layout.l0w_gradients_len(), 16);
        assert_eq!(layout.l0b_gradients_len(), 4);
        assert_eq!(layout.l1w_gradients_len(), 24);
        assert_eq!(layout.l1b_gradients_len(), 6);
        assert_eq!(layout.l1fw_gradients_len(), 12);
        assert_eq!(layout.l1fb_gradients_len(), 3);
        assert_eq!(layout.l2w_gradients_len(), 24);
        assert_eq!(layout.l2b_gradients_len(), 6);
        assert_eq!(layout.l2fw_gradients_len(), 12);
        assert_eq!(layout.l2fb_gradients_len(), 3);
        assert_eq!(layout.l3w_gradients_len(), 6);
        assert_eq!(layout.l3b_gradients_len(), 2);
        assert_eq!(layout.l3fw_gradients_len(), 3);
        assert_eq!(layout.l3fb_gradients_len(), 1);
    }

    #[test]
    fn sfnn_grouped_l1w_layout_is_compact() {
        let shape = SfnnForwardShape {
            input_size: 133578,
            ft_size: 8192,
            l1_hidden: 15,
            l1_skip: true,
            l2_size: 64,
            num_stacks: 9,
            l1_group_count: 16,
            l1_common_size: 0,
            l1_shard_size: 0,
            factorizer_king_axis_dim: 0,
            factorizer_hand_axis_dim: 0,
            factorizer_progress_axis: false,
            factorizer_king_hand_pair: false,
            factorizer_king_progress_pair: false,
            factorizer_hand_progress_pair: false,
        };
        let layout = SfnnBackwardWorkspaceLayout::new(shape, 5, 40);

        assert!(shape.has_grouped_l1());
        assert_eq!(shape.l1_out(), 16);
        assert_eq!(shape.l1_group_input(), 512);
        assert_eq!(shape.l1_group_output(), 1);
        assert_eq!(shape.l1w_len().unwrap(), 9 * 16 * 1 * 512);
        assert_eq!(layout.l1w_gradients_len(), 9 * 16 * 1 * 512);
        assert!(shape.l1w_len().unwrap() < shape.num_stacks * shape.l1_out() * shape.ft_size);
    }

    #[test]
    fn sfnn_common_shard_l1w_layout_is_compact() {
        let shape = SfnnForwardShape {
            input_size: 1791,
            ft_size: 3072,
            l1_hidden: 7,
            l1_skip: true,
            l2_size: 64,
            num_stacks: 9,
            l1_group_count: 8,
            l1_common_size: 1024,
            l1_shard_size: 256,
            factorizer_king_axis_dim: 0,
            factorizer_hand_axis_dim: 0,
            factorizer_progress_axis: false,
            factorizer_king_hand_pair: false,
            factorizer_king_progress_pair: false,
            factorizer_hand_progress_pair: false,
        };
        let layout = SfnnBackwardWorkspaceLayout::new(shape, 5, 40);

        assert!(shape.has_common_shard_l1());
        assert_eq!(shape.l1_out(), 8);
        assert_eq!(shape.l1_common_shard_input(), 1280);
        assert_eq!(shape.l1_group_output(), 1);
        assert_eq!(shape.l1w_len().unwrap(), 9 * 8 * 1280);
        assert_eq!(layout.l1w_gradients_len(), 9 * 8 * 1280);
        assert!(shape.l1w_len().unwrap() < shape.num_stacks * shape.l1_out() * shape.ft_size);

        let c0_shape = SfnnForwardShape {
            input_size: 133578,
            ft_size: 8192,
            l1_hidden: 7,
            l1_skip: true,
            l2_size: 64,
            num_stacks: 9,
            l1_group_count: 8,
            l1_common_size: 0,
            l1_shard_size: 1024,
            factorizer_king_axis_dim: 0,
            factorizer_hand_axis_dim: 0,
            factorizer_progress_axis: false,
            factorizer_king_hand_pair: false,
            factorizer_king_progress_pair: false,
            factorizer_hand_progress_pair: false,
        };
        let c0_layout = SfnnBackwardWorkspaceLayout::new(c0_shape, 5, 40);

        assert!(c0_shape.has_common_shard_l1());
        assert!(!c0_shape.has_grouped_l1());
        assert_eq!(c0_shape.l1_out(), 8);
        assert_eq!(c0_shape.l1_common_shard_input(), 1024);
        assert_eq!(c0_shape.l1_group_output(), 1);
        assert_eq!(c0_shape.l1w_len().unwrap(), 9 * 8 * 1024);
        assert_eq!(c0_layout.l1w_gradients_len(), 9 * 8 * 1024);
        assert_eq!(c0_shape.l1w_len().unwrap(), c0_shape.num_stacks * c0_shape.l1_out() * 1024);
    }

    #[test]
    fn scalar_loss_validation_reports_length_mismatch() {
        let batch = ScalarLossHostBatch { outputs: &[0.0], targets: &[], entry_weights: &[1.0] };

        let err = batch.validate().unwrap_err();

        assert!(err.to_string().contains("loss targets length mismatch"));
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn axpy_gpu_smoke() {
        let out = axpy_host(0, 2.0, &[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]).unwrap();
        assert_eq!(out, vec![12.0, 24.0, 36.0]);
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn nnue_tiny_forward_gpu_smoke() {
        let shape = NnueForwardShape { input_size: 4, l1: 2, l2: 2, l3: 1 };
        let batch = NnueForwardHostBatch {
            stm_indices: &[0, 1, -1, 3, -1, -1],
            nstm_indices: &[2, -1, -1, 1, 2, -1],
            batch_size: 2,
            max_active: 3,
        };
        let weights = tiny_nnue_weights(shape);

        let out = nnue_forward_host(0, batch, weights).unwrap();

        assert_close_slice("nnue", &out, &[1.208, 1.1195], 1.0e-5);
    }

    #[test]
    fn stockfish_2026_gpu_matches_pytorch_loss_and_gradient() {
        let outputs = [-800.0_f32 / 600.0, 800.0 / 600.0, 0.0, 50.0 / 600.0];
        let scores = [100.0_f32, -100.0, 8000.0, 4000.0 + 4000.0 * 0.85_f32.powf(245.0)];
        let targets = scores.map(|s| {
            let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
            0.5 * (1.0 + sigmoid((s - 289.1258344152218_f32) / 379.98724077106635_f32)
                - sigmoid((-s - 289.1258344152218_f32) / 379.98724077106635_f32))
        });
        let weights = [1.0; 4];
        let batch = ScalarLossHostBatch { outputs: &outputs, targets: &targets, entry_weights: &weights };
        let kind = ScalarLossKind::Stockfish2026 { pow_exp: 2.4340402395048404_f32,
            in_offset_over_scaling: 285.2706341467852_f32 / 295.6539508488627_f32 };
        let result = scalar_loss_host(0, kind, 600.0 / 295.6539508488627_f32, batch).unwrap();
        let expected = [0.15910218453421757_f32, 0.19548391053740188, 0.18504650003540357, 0.15606890368604737];
        let expected_gradient = [-0.00021064562749636121_f32, 0.000258813737354672, -0.0006087056028258466, -0.0005490244540965719];
        for i in 0..4 {
            assert_close("Stockfish loss", result.per_sample[i], expected[i], 1e-6);
            assert_close("Stockfish gradient", result.mean_output_gradients[i], expected_gradient[i] * 600.0 / 4.0, 1e-6);
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn bce_with_logits_gpu_smoke() {
        let outputs: [f32; 7] = [-1000.0, -2.0, 0.0, 2.0, 1000.0, 1000.0, -1000.0];
        let targets = [0.0, 0.2, 0.5, 0.8, 1.0, 0.25, 0.25];
        let weights = [1.0, 0.5, 2.0, 1.0, 0.0, 1.0, 1.0];
        let scale = 600.0 / 340.0;
        let batch = ScalarLossHostBatch { outputs: &outputs, targets: &targets, entry_weights: &weights };
        let host = scalar_loss_host(0, ScalarLossKind::BceWithLogits, scale, batch).unwrap();
        let mut expected_sum = 0.0;
        for i in 0..outputs.len() {
            let z = outputs[i] * scale;
            let loss = (if z >= 0.0 { (1.0 - targets[i]) * z } else { -targets[i] * z })
                + (-z.abs()).exp().ln_1p();
            let grad = weights[i] * (1.0 / (1.0 + (-z).exp()) - targets[i]) * scale / outputs.len() as f32;
            assert_close("BCE loss", host.per_sample[i], weights[i] * loss, 1e-4);
            assert_close("BCE gradient", host.mean_output_gradients[i], grad, 1e-6);
            expected_sum += weights[i] * loss;
        }
        assert_close("BCE mean", host.mean, expected_sum / outputs.len() as f32, 1e-4);
        let ctx = Context::new(0).unwrap();
        let device_batch = ScalarLossDeviceBatch::from_host(&ctx, batch).unwrap();
        let workspace = ScalarLossWorkspace::new(&ctx, ScalarLossWorkspaceLayout::new(batch.batch_size())).unwrap();
        scalar_loss_device(&ctx, ScalarLossKind::BceWithLogits, scale, &device_batch, &workspace).unwrap();
        let device = workspace.download(&ctx).unwrap();
        assert_close_slice("BCE device loss", &device.per_sample, &host.per_sample, 1e-6);
        assert_close_slice("BCE device gradient", &device.mean_output_gradients, &host.mean_output_gradients, 1e-6);
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn bce_error_weight_gpu_smoke() {
        let ctx = Context::new(0).unwrap();
        for n in [1, 3, 257, 65536] {
            let outputs: Vec<f32> = (0..n).map(|i| [-100.0, -1.0, 0.0, 1.0, 100.0][i % 5]).collect();
            let targets: Vec<f32> = (0..n).map(|i| [0.9, 0.0, 0.5, 0.3, 1.0][i % 5]).collect();
            let weights: Vec<f32> = (0..n).map(|i| [1.0, 0.0, 0.5][i % 3]).collect();
            let batch = ScalarLossHostBatch { outputs: &outputs, targets: &targets, entry_weights: &weights };
            let plain = scalar_loss_host(0, ScalarLossKind::BceWithLogits, 1.0, batch).unwrap();
            let device_batch = ScalarLossDeviceBatch::from_host(&ctx, batch).unwrap();
            let workspace = ScalarLossWorkspace::new(&ctx, ScalarLossWorkspaceLayout::new(n)).unwrap();
            let errors: Vec<f64> = outputs.iter().zip(&targets).map(|(&z, &t)|
                (1.0 / (1.0 + (-f64::from(z)).exp()) - f64::from(t)).abs()).collect();
            let mean_error = errors.iter().zip(&weights).map(|(e, &w)| e * f64::from(w)).sum::<f64>()
                / weights.iter().map(|&w| f64::from(w)).sum::<f64>();
            for k in [0.0, 1.0, 2.0, f32::MAX] {
                for finalize in [true, false] {
                    scalar_loss_device_from_buffers_with_finalize(&ctx, ScalarLossKind::BceErrorWeighted { k },
                        1.0, n, &device_batch.outputs, &device_batch.targets, &device_batch.entry_weights,
                        &workspace, finalize).unwrap();
                    let actual = workspace.download(&ctx).unwrap();
                    for i in 0..n {
                        let w = ((1.0 + f64::from(k) * errors[i]) / (1.0 + f64::from(k) * mean_error)) as f32;
                        assert_close("weighted BCE loss", actual.per_sample[i], plain.per_sample[i] * w, 1e-4);
                        assert_close("detached BCE gradient", actual.mean_output_gradients[i], plain.mean_output_gradients[i] * w, 1e-6);
                    }
                    if k == 0.0 {
                        assert_eq!(actual.per_sample, plain.per_sample);
                        assert_eq!(actual.mean_output_gradients, plain.mean_output_gradients);
                    }
                }
            }
        }
        let zeros = [0.0; 3];
        let masked = ScalarLossHostBatch { outputs: &zeros, targets: &zeros, entry_weights: &zeros };
        let report = scalar_loss_host(0, ScalarLossKind::BceErrorWeighted { k: 2.0 }, 1.0, masked).unwrap();
        assert_eq!(report.mean, 0.0);
        assert_eq!(report.mean_output_gradients, zeros);
        for k in [-1.0, f32::NAN, f32::INFINITY] {
            assert!(scalar_loss_host(0, ScalarLossKind::BceErrorWeighted { k }, 1.0, masked).is_err());
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn scalar_loss_gpu_smoke() {
        let outputs = [-2.0, 0.0, 2.0];
        let targets = [0.0, 0.5, 1.0];
        let entry_weights = [1.0, 0.5, 2.0];
        let batch = ScalarLossHostBatch { outputs: &outputs, targets: &targets, entry_weights: &entry_weights };

        let host = scalar_loss_host(0, ScalarLossKind::SigmoidPow { pow_exp: 2.0 }, 1.0, batch).unwrap();

        assert_close_slice("per_sample", &host.per_sample, &[0.014209336, 0.0, 0.028418668], 1.0e-6);
        assert_close_slice(
            "mean_output_gradients",
            &host.mean_output_gradients,
            &[0.008343695, 0.0, -0.01668739],
            1.0e-6,
        );
        assert_close("weighted_sum", host.weighted_sum, 0.042628005, 1.0e-6);
        assert_close("mean", host.mean, 0.014209335, 1.0e-6);

        let ctx = Context::new(0).unwrap();
        let device_batch = ScalarLossDeviceBatch::from_host(&ctx, batch).unwrap();
        let workspace = ScalarLossWorkspace::new(&ctx, ScalarLossWorkspaceLayout::new(batch.batch_size())).unwrap();
        scalar_loss_device(&ctx, ScalarLossKind::SigmoidPow { pow_exp: 2.0 }, 1.0, &device_batch, &workspace).unwrap();
        let device = workspace.download(&ctx).unwrap();

        assert_close_slice("device per_sample", &device.per_sample, &host.per_sample, 1.0e-6);
        assert_close_slice(
            "device mean_output_gradients",
            &device.mean_output_gradients,
            &host.mean_output_gradients,
            1.0e-6,
        );
        assert_close("device weighted_sum", device.weighted_sum, host.weighted_sum, 1.0e-6);
        assert_close("device mean", device.mean, host.mean, 1.0e-6);
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sfnn_tiny_forward_gpu_smoke() {
        let shape = tiny_sfnn_shape();
        let batch = SfnnForwardHostBatch {
            stm_indices: &[0, 1, -1, 2, -1, -1],
            nstm_indices: &[2, -1, -1, 0, 3, -1],
            buckets: &[0, 1],
            batch_size: 2,
            max_active: 3,
        };
        let weights = tiny_sfnn_weights(shape);
        let expected = tiny_sfnn_forward_cpu(batch, weights);

        let ctx = Context::new(0).unwrap();
        let device_batch = SfnnForwardDeviceBatch::from_host(&ctx, batch).unwrap();
        let device_weights = SfnnForwardDeviceWeights::from_host(&ctx, weights).unwrap();
        let workspace =
            SfnnForwardWorkspace::new(&ctx, SfnnForwardWorkspaceLayout::new(shape, batch.batch_size)).unwrap();
        sfnn_forward_device(&ctx, &device_batch, &device_weights, &workspace).unwrap();
        let actual = workspace.download_output(&ctx).unwrap();

        assert_close_slice("sfnn", &actual, &expected, 1.0e-5);
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sfnn_quantized_proxy_preserves_non_finite_as_nan() {
        let ctx = Context::new(0).unwrap();
        let shape = SfnnForwardShape { input_size: 4, ft_size: 4, l1_hidden: 2, l1_skip: true,
            l2_size: 2, num_stacks: 1, l1_group_count: 1, l1_common_size: 0, l1_shard_size: 0,
            factorizer_king_axis_dim: 0, factorizer_hand_axis_dim: 0, factorizer_progress_axis: false,
            factorizer_king_hand_pair: false, factorizer_king_progress_pair: false, factorizer_hand_progress_pair: false };
        let weights = SfnnForwardDeviceWeights::new_dense(&ctx, shape).unwrap();
        for b in [&weights.l0w, &weights.l0b, &weights.l1w, &weights.l1b,
            &weights.l2w, &weights.l2b, &weights.l3w, &weights.l3b] { b.fill(&ctx, 0.0).unwrap(); }
        let mut values = vec![0.0; shape.input_size * shape.ft_size];
        values[..4].copy_from_slice(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.25]);
        weights.l0w.upload(&ctx, &values).unwrap();
        weights.l3b.upload(&ctx, &[f32::NAN]).unwrap();
        let proxy = SfnnForwardDeviceWeights::new_dense(&ctx, shape).unwrap();
        sfnn_build_quantized_proxy_device(&ctx, shape.input_size, 0, &weights, &proxy,
            SfnnFactorizerActive::NONE, SfnnFactorizerAlpha::ONE, None, None).unwrap();
        let actual = proxy.l0w.download(&ctx).unwrap();
        assert!(actual[..3].iter().all(|v| v.is_nan()));
        assert!((actual[3] - 32.0 / 127.0).abs() < 1e-7);
        assert!(proxy.l3b.download(&ctx).unwrap()[0].is_nan());
        // A non-finite FT weight used by a position must also reach the
        // output rather than being converted to zero by CReLU.
        proxy.l3b.fill(&ctx, 0.0).unwrap();
        let batch = SfnnForwardDeviceBatch::from_host(&ctx, SfnnForwardHostBatch {
            stm_indices: &[0], nstm_indices: &[0], buckets: &[0], batch_size: 1, max_active: 1,
        }).unwrap();
        let workspace = SfnnForwardWorkspace::new(&ctx, SfnnForwardWorkspaceLayout::new(shape, 1)).unwrap();
        sfnn_forward_device(&ctx, &batch, &proxy, &workspace).unwrap();
        assert!(workspace.download_output(&ctx).unwrap()[0].is_nan());
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sfnn_quantized_proxy_gpu_matches_cpu_fold() {
        fn seq(len: usize, scale: f32, offset: f32) -> Vec<f32> {
            (0..len).map(|i| ((i as f32 % 11.0) - 5.0) * scale + offset).collect()
        }
        fn qdq(value: f32, scale: f32, lo: f32, hi: f32) -> f32 {
            (value * scale).round().clamp(lo, hi) / scale
        }
        fn axis_ids(stack: usize) -> [usize; 2] {
            [stack / 2, 2 + (stack % 2)]
        }
        fn expected_weights(
            stacks: usize,
            input_dim: usize,
            output_dim: usize,
            base: &[f32],
            shared: &[f32],
            axis: &[f32],
            shared_input_major: bool,
            alpha: SfnnFactorizerAlpha,
        ) -> Vec<f32> {
            let cell_count = input_dim * output_dim;
            let mut out = vec![0.0; stacks * cell_count];
            for stack in 0..stacks {
                for cell in 0..cell_count {
                    let out_col = cell / input_dim;
                    let in_col = cell - out_col * input_dim;
                    let factorizer_cell = if shared_input_major { in_col * output_dim + out_col } else { cell };
                    let mut value = base[stack * cell_count + cell] + alpha.shared * shared[factorizer_cell];
                    for axis_id in axis_ids(stack) {
                        value += alpha.king_axis * axis[axis_id * cell_count + factorizer_cell];
                    }
                    out[stack * cell_count + cell] = qdq(value, 64.0, -128.0, 127.0);
                }
            }
            out
        }
        fn expected_biases(
            stacks: usize,
            output_dim: usize,
            base: &[f32],
            shared: &[f32],
            axis: &[f32],
            alpha: SfnnFactorizerAlpha,
        ) -> Vec<f32> {
            let mut out = vec![0.0; stacks * output_dim];
            for stack in 0..stacks {
                for out_col in 0..output_dim {
                    let mut value = base[stack * output_dim + out_col] + alpha.shared * shared[out_col];
                    for axis_id in axis_ids(stack) {
                        value += alpha.king_axis * axis[axis_id * output_dim + out_col];
                    }
                    out[stack * output_dim + out_col] = qdq(value, 127.0 * 64.0, -2147483648.0, 2147483647.0);
                }
            }
            out
        }

        let shape = SfnnForwardShape {
            input_size: 4,
            ft_size: 4,
            l1_hidden: 2,
            l1_skip: true,
            l2_size: 2,
            num_stacks: 4,
            l1_group_count: 1,
            l1_common_size: 0,
            l1_shard_size: 0,
            factorizer_king_axis_dim: 2,
            factorizer_hand_axis_dim: 0,
            factorizer_progress_axis: false,
            factorizer_king_hand_pair: false,
            factorizer_king_progress_pair: false,
            factorizer_hand_progress_pair: false,
        };
        let l1_out = shape.l1_out();
        let l2_in = shape.l2_in();
        let axis_count = shape.factorizer_axis_count();
        let l0w = seq(shape.input_size * shape.ft_size, 0.013, 0.001);
        let l0b = seq(shape.ft_size, 0.009, -0.002);
        let l1w = seq(shape.num_stacks * l1_out * shape.ft_size, 0.011, 0.003);
        let l1b = seq(shape.num_stacks * l1_out, 0.007, 0.001);
        let l1fw = seq(shape.ft_size * l1_out, 0.005, -0.001);
        let l1fb = seq(l1_out, 0.004, 0.002);
        let l1axw = seq(axis_count * shape.ft_size * l1_out, 0.003, 0.0005);
        let l1axb = seq(axis_count * l1_out, 0.002, -0.0005);
        let l2w = seq(shape.num_stacks * shape.l2_size * l2_in, 0.01, -0.002);
        let l2b = seq(shape.num_stacks * shape.l2_size, 0.006, 0.004);
        let l2fw = seq(shape.l2_size * l2_in, 0.004, -0.002);
        let l2fb = seq(shape.l2_size, 0.003, 0.001);
        let l2axw = seq(axis_count * shape.l2_size * l2_in, 0.002, 0.0015);
        let l2axb = seq(axis_count * shape.l2_size, 0.0025, -0.001);
        let l3w = seq(shape.num_stacks * shape.l2_size, 0.012, 0.002);
        let l3b = seq(shape.num_stacks, 0.005, -0.001);
        let l3fw = seq(shape.l2_size, 0.004, 0.001);
        let l3fb = vec![0.003];
        let l3axw = seq(axis_count * shape.l2_size, 0.002, -0.0005);
        let l3axb = seq(axis_count, 0.001, 0.00025);
        let weights = SfnnForwardHostWeights {
            shape,
            l0w: &l0w,
            l0b: &l0b,
            l1w: &l1w,
            l1b: &l1b,
            l1fw: Some(&l1fw),
            l1fb: Some(&l1fb),
            l1axw: Some(&l1axw),
            l1axb: Some(&l1axb),
            l2w: &l2w,
            l2b: &l2b,
            l2fw: Some(&l2fw),
            l2fb: Some(&l2fb),
            l2axw: Some(&l2axw),
            l2axb: Some(&l2axb),
            l3w: &l3w,
            l3b: &l3b,
            l3fw: Some(&l3fw),
            l3fb: Some(&l3fb),
            l3axw: Some(&l3axw),
            l3axb: Some(&l3axb),
        };
        let proxy_shape = SfnnForwardShape { factorizer_king_axis_dim: 0, ..shape };
        let factorizer = SfnnFactorizerActive { shared: true, king_axis: true, ..SfnnFactorizerActive::NONE };
        let alpha = SfnnFactorizerAlpha { shared: 0.75, king_axis: 1.25, ..SfnnFactorizerAlpha::ONE };

        let ctx = Context::new(0).unwrap();
        let device_weights = SfnnForwardDeviceWeights::from_host(&ctx, weights).unwrap();
        let proxy = SfnnForwardDeviceWeights::new_dense(&ctx, proxy_shape).unwrap();
        sfnn_build_quantized_proxy_device(
            &ctx,
            shape.input_size,
            0,
            &device_weights,
            &proxy,
            factorizer,
            alpha,
            None,
            None,
        )
        .unwrap();
        ctx.synchronize().unwrap();

        let expected_l0w = l0w.iter().map(|&v| qdq(v, 127.0, -32768.0, 32767.0)).collect::<Vec<_>>();
        let expected_l0b = l0b.iter().map(|&v| qdq(v, 127.0, -32768.0, 32767.0)).collect::<Vec<_>>();
        assert_close_slice("proxy l0w", &proxy.l0w.download(&ctx).unwrap(), &expected_l0w, 1.0e-6);
        assert_close_slice("proxy l0b", &proxy.l0b.download(&ctx).unwrap(), &expected_l0b, 1.0e-6);
        assert_close_slice(
            "proxy l1w",
            &proxy.l1w.download(&ctx).unwrap(),
            &expected_weights(shape.num_stacks, shape.ft_size, l1_out, &l1w, &l1fw, &l1axw, true, alpha),
            1.0e-6,
        );
        assert_close_slice(
            "proxy l1b",
            &proxy.l1b.download(&ctx).unwrap(),
            &expected_biases(shape.num_stacks, l1_out, &l1b, &l1fb, &l1axb, alpha),
            1.0e-6,
        );
        assert_close_slice(
            "proxy l2w",
            &proxy.l2w.download(&ctx).unwrap(),
            &expected_weights(shape.num_stacks, l2_in, shape.l2_size, &l2w, &l2fw, &l2axw, false, alpha),
            1.0e-6,
        );
        assert_close_slice(
            "proxy l2b",
            &proxy.l2b.download(&ctx).unwrap(),
            &expected_biases(shape.num_stacks, shape.l2_size, &l2b, &l2fb, &l2axb, alpha),
            1.0e-6,
        );
        assert_close_slice(
            "proxy l3w",
            &proxy.l3w.download(&ctx).unwrap(),
            &expected_weights(shape.num_stacks, shape.l2_size, 1, &l3w, &l3fw, &l3axw, false, alpha),
            1.0e-6,
        );
        assert_close_slice(
            "proxy l3b",
            &proxy.l3b.download(&ctx).unwrap(),
            &expected_biases(shape.num_stacks, 1, &l3b, &l3fb, &l3axb, alpha),
            1.0e-6,
        );
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sfnn_tiny_backward_gpu_smoke() {
        let shape = tiny_sfnn_shape();
        let batch = SfnnForwardHostBatch {
            stm_indices: &[0, 1, -1, 2, -1, -1, 1, 3, -1, 3, 2, -1],
            nstm_indices: &[2, -1, -1, 0, 3, -1, 0, -1, -1, 1, -1, -1],
            buckets: &[0, 1, 0, 1],
            batch_size: 4,
            max_active: 3,
        };
        let weights = tiny_sfnn_weights(shape);
        let targets = [0.25, 0.75, 0.6, 0.1];
        let entry_weights = [1.0, 0.5, 0.75, 1.25];
        let expected = tiny_sfnn_backward_cpu(batch, weights, &targets, &entry_weights);

        let ctx = Context::new(0).unwrap();
        let device_batch = SfnnForwardDeviceBatch::from_host(&ctx, batch).unwrap();
        let device_weights = SfnnForwardDeviceWeights::from_host(&ctx, weights).unwrap();
        let forward =
            SfnnForwardWorkspace::new(&ctx, SfnnForwardWorkspaceLayout::new(shape, batch.batch_size)).unwrap();
        sfnn_forward_device(&ctx, &device_batch, &device_weights, &forward).unwrap();

        let targets_dev = F32Buffer::from_host(&ctx, &targets).unwrap();
        let entry_weights_dev = F32Buffer::from_host(&ctx, &entry_weights).unwrap();
        let loss = ScalarLossWorkspace::new(&ctx, ScalarLossWorkspaceLayout::new(batch.batch_size)).unwrap();
        scalar_loss_device_from_buffers(
            &ctx,
            ScalarLossKind::SigmoidPow { pow_exp: 2.0 },
            1.0,
            batch.batch_size,
            &forward.output,
            &targets_dev,
            &entry_weights_dev,
            &loss,
        )
        .unwrap();

        let backward = SfnnBackwardWorkspace::new(
            &ctx,
            SfnnBackwardWorkspaceLayout::new(shape, batch.batch_size, batch.max_active),
        )
        .unwrap();
        sfnn_backward_device(&ctx, &device_batch, &device_weights, &forward, &loss, &backward).unwrap();
        let actual = backward.download(&ctx).unwrap();

        assert_close_slice("sfnn l2_grad", &actual.l2_gradients, &expected.l2_gradients, 1.0e-6);
        assert_close_slice("sfnn l1_grad", &actual.l1_gradients, &expected.l1_gradients, 1.0e-6);
        assert_close_slice("sfnn l2_input_grad", &actual.l2_input_gradients, &expected.l2_input_gradients, 1.0e-6);
        assert_close_slice("sfnn combined_grad", &actual.combined_gradients, &expected.combined_gradients, 1.0e-6);
        assert_close_slice("sfnn stm_l0_grad", &actual.stm_l0_gradients, &expected.stm_l0_gradients, 1.0e-6);
        assert_close_slice("sfnn nstm_l0_grad", &actual.nstm_l0_gradients, &expected.nstm_l0_gradients, 1.0e-6);
        assert_close_slice(
            "sfnn stm_l0_pre_grad",
            &actual.stm_l0_pre_gradients,
            &expected.stm_l0_pre_gradients,
            1.0e-6,
        );
        assert_close_slice(
            "sfnn nstm_l0_pre_grad",
            &actual.nstm_l0_pre_gradients,
            &expected.nstm_l0_pre_gradients,
            1.0e-6,
        );
        assert_close_slice("sfnn l0w_grad", &actual.l0w_gradients, &expected.l0w_gradients, 1.0e-6);
        assert_close_slice("sfnn l0b_grad", &actual.l0b_gradients, &expected.l0b_gradients, 1.0e-6);
        assert_close_slice("sfnn l1w_grad", &actual.l1w_gradients, &expected.l1w_gradients, 1.0e-6);
        assert_close_slice("sfnn l1b_grad", &actual.l1b_gradients, &expected.l1b_gradients, 1.0e-6);
        assert_close_slice("sfnn l1fw_grad", &actual.l1fw_gradients, &expected.l1fw_gradients, 1.0e-6);
        assert_close_slice("sfnn l1fb_grad", &actual.l1fb_gradients, &expected.l1fb_gradients, 1.0e-6);
        assert_close_slice("sfnn l2w_grad", &actual.l2w_gradients, &expected.l2w_gradients, 1.0e-6);
        assert_close_slice("sfnn l2b_grad", &actual.l2b_gradients, &expected.l2b_gradients, 1.0e-6);
        assert_close_slice("sfnn l2fw_grad", &actual.l2fw_gradients, &expected.l2fw_gradients, 1.0e-6);
        assert_close_slice("sfnn l2fb_grad", &actual.l2fb_gradients, &expected.l2fb_gradients, 1.0e-6);
        assert_close_slice("sfnn l3w_grad", &actual.l3w_gradients, &expected.l3w_gradients, 1.0e-6);
        assert_close_slice("sfnn l3b_grad", &actual.l3b_gradients, &expected.l3b_gradients, 1.0e-6);
        assert_close_slice("sfnn l3fw_grad", &actual.l3fw_gradients, &expected.l3fw_gradients, 1.0e-6);
        assert_close_slice("sfnn l3fb_grad", &actual.l3fb_gradients, &expected.l3fb_gradients, 1.0e-6);
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sfnn_folded_shared_l1_matches_reference() {
        let shape = SfnnForwardShape { input_size: 4, ft_size: 64, l1_hidden: 15,
            l1_skip: true, l2_size: 4, num_stacks: 8, ..tiny_sfnn_shape() };
        let seq = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|i| ((i * 17 % 101) as f32 - 50.0) * scale).collect()
        };
        let l0w = seq(4 * 64, 0.002); let l0b = seq(64, 0.001);
        let l1w = seq(8 * 16 * 64, 0.003); let l1b = seq(8 * 16, 0.002);
        let l1fw = seq(16 * 64, 0.004); let l1fb = seq(16, 0.005);
        let l2w = seq(8 * 4 * 30, 0.002); let l2b = seq(8 * 4, 0.002);
        let l3w = seq(8 * 4, 0.003); let l3b = seq(8, 0.003);
        let weights = SfnnForwardHostWeights { shape, l0w: &l0w, l0b: &l0b,
            l1w: &l1w, l1b: &l1b, l1fw: Some(&l1fw), l1fb: Some(&l1fb),
            l1axw: None, l1axb: None, l2w: &l2w, l2b: &l2b,
            l2fw: None, l2fb: None, l2axw: None, l2axb: None,
            l3w: &l3w, l3b: &l3b, l3fw: None, l3fb: None, l3axw: None, l3axb: None };
        let batch_size = 1031;
        let stm: Vec<i32> = (0..batch_size).map(|i| (i % 4) as i32).collect();
        let nstm: Vec<i32> = (0..batch_size).map(|i| ((i + 1) % 4) as i32).collect();
        let buckets: Vec<i32> = (0..batch_size).map(|i| match i {
            0 => -1, 1 => 8, _ if i % 3 == 0 => 0, _ => (i % 8) as i32,
        }).collect();
        let batch = SfnnForwardHostBatch { stm_indices: &stm, nstm_indices: &nstm,
            buckets: &buckets, batch_size, max_active: 1 };
        // A batch below the dispatch threshold exercises the original kernel.
        let reference_size = 1023;
        let reference_batch = SfnnForwardHostBatch { stm_indices: &stm[..reference_size],
            nstm_indices: &nstm[..reference_size], buckets: &buckets[..reference_size],
            batch_size: reference_size, max_active: 1 };
        let ctx = Context::new(0).unwrap();
        let batch = SfnnForwardDeviceBatch::from_host(&ctx, batch).unwrap();
        let reference_batch = SfnnForwardDeviceBatch::from_host(&ctx, reference_batch).unwrap();
        let weights = SfnnForwardDeviceWeights::from_host(&ctx, weights).unwrap();
        let workspace = SfnnForwardWorkspace::new(&ctx, SfnnForwardWorkspaceLayout::new(shape, batch_size)).unwrap();
        let reference = SfnnForwardWorkspace::new(&ctx, SfnnForwardWorkspaceLayout::new(shape, reference_size)).unwrap();
        let active = SfnnFactorizerActive::from_available(&weights);
        for alpha in [0.0, 0.37, 1.0, 1.75] {
            let alpha = SfnnFactorizerAlpha { shared: alpha, ..SfnnFactorizerAlpha::ONE };
            sfnn_forward_device_with_factorizer_and_alpha(&ctx, &reference_batch, &weights, &reference, active, alpha).unwrap();
            let expected = reference.l1.download(&ctx).unwrap();
            let expected_l2_input = reference.l2_input.download(&ctx).unwrap();
            sfnn_forward_device_with_factorizer_and_alpha(&ctx, &batch, &weights, &workspace, active, alpha).unwrap();
            let actual = workspace.l1.download(&ctx).unwrap();
            assert_close_slice("folded shared L1", &actual[..reference_size * 16], &expected, 1e-7);
            let actual_l2_input = workspace.l2_input.download(&ctx).unwrap();
            assert_close_slice("folded shared L2 input", &actual_l2_input[..reference_size * 30], &expected_l2_input, 1e-7);
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sfnn_l1_only_factorizer_training_and_quantization() {
        let ctx = Context::new(0).unwrap();
        let upload_ctx = Context::new(0).unwrap();
        let batch = SfnnForwardHostBatch {
            stm_indices: &[0, 1, -1, 2, -1, -1],
            nstm_indices: &[2, -1, -1, 0, 3, -1],
            buckets: &[0, 1],
            batch_size: 2,
            max_active: 3,
        };
        for with_axis in [false, true] {
            let mut weights = tiny_sfnn_weights(tiny_sfnn_shape());
            weights.l2fw = None;
            weights.l2fb = None;
            weights.l3fw = None;
            weights.l3fb = None;
            weights.shape.factorizer_progress_axis = with_axis;
            let shape = weights.shape;
            let axis_weights = vec![0.003; shape.factorizer_axis_count() * shape.ft_size * shape.l1_out()];
            let axis_biases = vec![0.002; shape.factorizer_axis_count() * shape.l1_out()];
            if with_axis {
                weights.l1axw = Some(&axis_weights);
                weights.l1axb = Some(&axis_biases);
            }
            let mut runner = SfnnTrainStepRunner::new(&ctx, weights, batch.batch_size, batch.max_active).unwrap();
            assert!(runner.layer_has_active_factorizer(SfnnUpdateLayer::L1));
            assert!(!runner.layer_has_active_factorizer(SfnnUpdateLayer::L2));
            assert!(!runner.layer_has_active_factorizer(SfnnUpdateLayer::L3));
            let device_batch = SfnnForwardDeviceBatch::from_host(&ctx, batch).unwrap();
            let workspace = SfnnForwardWorkspace::new(&ctx, SfnnForwardWorkspaceLayout::new(shape, 2)).unwrap();
            runner.forward_current_weights(&ctx, &device_batch, &workspace).unwrap();
            let output = workspace.download_output(&ctx).unwrap();
            if !with_axis {
                assert_close_slice("L1-only forward", &output, &tiny_sfnn_forward_cpu(batch, weights), 1e-6);
            }
            runner.set_residual_count_gates_by_stack(&ctx, Some(&[0.5, 0.25])).unwrap();
            let proxy_shape = SfnnForwardShape { factorizer_progress_axis: false, ..shape };
            let proxy = SfnnForwardDeviceWeights::new_dense(&ctx, proxy_shape).unwrap();
            sfnn_build_quantized_proxy_device(
                &ctx,
                shape.input_size,
                0,
                &runner.weights,
                &proxy,
                runner.factorizer,
                runner.factorizer_alpha,
                Some(&runner.residual_count_gates_by_stack),
                None,
            )
            .unwrap();
            let expected_l3w: Vec<_> = weights.l3w.iter().map(|&w| (w * 64.0).round() / 64.0).collect();
            assert_close_slice(
                "L3 quantization is not count-gated",
                &proxy.l3w.download(&ctx).unwrap(),
                &expected_l3w,
                1e-6,
            );
            runner
                .step_pipelined_no_readback_with_loss_finalize_update_and_lr_multipliers(
                    &ctx,
                    &upload_ctx,
                    RangerUpdateParams {
                        radam: RAdamUpdateParams { step: 1, learning_rate: 0.01, ..Default::default() },
                        lookahead_alpha: 0.5,
                        lookahead_period: 6,
                        clip_after_lookahead: true,
                        ..Default::default()
                    },
                    ScalarLossKind::SigmoidPow { pow_exp: 2.0 },
                    1.0,
                    SfnnTrainStepHostBatch {
                        stm_indices: batch.stm_indices,
                        nstm_indices: batch.nstm_indices,
                        buckets: batch.buckets,
                        targets: &[0.25, 0.75],
                        entry_weights: &[1.0, 1.0],
                        batch_size: 2,
                        max_active: 3,
                    },
                    true,
                    true,
                    SfnnLayerLrMultipliers {
                        saturation_penalty: 1e-7,
                        saturation_threshold: 1.0,
                        ..Default::default()
                    },
                )
                .unwrap();
            let trained = runner.read_weights(&ctx).unwrap();
            assert!(trained.l1fw.as_ref().unwrap().iter().all(|w| w.is_finite()));
            assert!(trained.l2w.iter().all(|w| w.is_finite()));
            assert!(trained.l3w.iter().all(|w| w.is_finite()));
            assert_ne!(trained.l1fw.as_deref().unwrap(), weights.l1fw.unwrap());
            assert!(trained.l2fw.is_none() && trained.l2axw.is_none());
            assert!(trained.l3fw.is_none() && trained.l3axw.is_none());
        }
    }

    #[test]
    #[ignore = "requires CUDA; verifies snapshot boundary with accumulated gradients"]
    fn sfnn_snapshot_rejects_pending_gradient_batches() {
        let ctx=Context::new(0).unwrap();
        let mut w=tiny_sfnn_weights(tiny_sfnn_shape());
        w.l2fw=None; w.l2fb=None; w.l3fw=None; w.l3fb=None;
        let mut runner=SfnnTrainStepRunner::new(&ctx,w,4,1).unwrap();
        let batch=|| SfnnTrainStepHostBatch {stm_indices:&[0,1,2,3],nstm_indices:&[2,3,0,1],
            buckets:&[0,1,0,1],targets:&[0.2,0.8,0.3,0.7],entry_weights:&[1.0;4],batch_size:4,max_active:1};
        let params=RangerUpdateParams {sgd_momentum:Some(0.9),..Default::default()};
        runner.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx,params,
            ScalarLossKind::BceWithLogits,1.0,batch(),true,false,Default::default()).unwrap();
        assert_eq!(runner.pending_gradient_batches,1);
        assert!(runner.snapshot_device(&ctx).is_err(), "snapshot must not discard accumulated gradients");
        runner.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx,params,
            ScalarLossKind::BceWithLogits,1.0,batch(),true,true,Default::default()).unwrap();
        assert!(runner.snapshot_device(&ctx).is_ok());
    }

    #[test]
    #[ignore = "requires CUDA; snapshot preserves model count gates"]
    fn sfnn_snapshot_restores_residual_count_gates() {
        let ctx=Context::new(0).unwrap();
        let mut w=tiny_sfnn_weights(tiny_sfnn_shape());
        w.shape.factorizer_king_axis_dim=1;
        w.shape.factorizer_progress_axis=true;
        let axes=w.shape.factorizer_axis_count();
        let aw=vec![0.01;axes*w.shape.ft_size*w.shape.l1_out()];
        let ab=vec![0.02;axes*w.shape.l1_out()];
        w.l1axw=Some(&aw); w.l1axb=Some(&ab);
        let mut r=SfnnTrainStepRunner::new(&ctx,w,4,1).unwrap();
        r.set_residual_count_gates_by_stack(&ctx,Some(&[0.25,0.75])).unwrap();
        r.set_residual_count_decay_by_stack(&ctx,Some(&[0.4,0.6])).unwrap();
        r.set_factorizer_axis_confidences(&ctx,Some(&vec![0.5;axes])).unwrap();
        let saved=r.snapshot_device(&ctx).unwrap();
        r.set_residual_count_gates_by_stack(&ctx,None).unwrap();
        r.set_residual_count_decay_by_stack(&ctx,None).unwrap();
        r.set_factorizer_axis_confidences(&ctx,None).unwrap();
        r.copy_state_from_device(&ctx,&saved).unwrap();
        assert!(r.residual_count_gates_enabled);
        assert_eq!(r.residual_count_gates_by_stack.download(&ctx).unwrap(),vec![0.25,0.75]);
        assert!(r.residual_count_decay_enabled);
        assert_eq!(r.residual_count_decay_by_stack.download(&ctx).unwrap(),vec![0.4,0.6]);
        assert!(r.factorizer_axis_confidences_enabled);
        assert_eq!(r.factorizer_axis_confidences.download(&ctx).unwrap(),vec![0.5;axes]);
    }

    #[test]
    #[ignore = "requires CUDA; SGD/QAT save and restore continuation"]
    fn sgd_qat_snapshot_continuation_matches_uninterrupted() {
        let ctx=Context::new(0).unwrap();
        for qat_ft in [false,true] {
        let mut w=tiny_sfnn_weights(tiny_sfnn_shape());
        w.l2fw=None; w.l2fb=None; w.l3fw=None; w.l3fb=None;
        let mut original=SfnnTrainStepRunner::new(&ctx,w,4,1).unwrap();
        original.set_ft_fp16_moments(&ctx,true).unwrap();
        let lr=SfnnLayerLrMultipliers {qat_ft,qat_l1:true,qat_l2:true,qat_l3:true,
            l1_effective_weight_clip:true,..Default::default()};
        let batch=|| SfnnTrainStepHostBatch {stm_indices:&[0,1,2,3],nstm_indices:&[2,3,0,1],
            buckets:&[0,1,0,1],targets:&[0.2,0.8,0.3,0.7],entry_weights:&[1.0;4],batch_size:4,max_active:1};
        let update=|r:&mut SfnnTrainStepRunner, step| {
            let p=RangerUpdateParams {sgd_momentum:Some(0.9),radam:RAdamUpdateParams {
                step,learning_rate:if step<5 {0.002}else{0.0176},..Default::default()},..Default::default()};
            r.step_no_readback_with_loss_finalize_update_and_lr_multipliers(&ctx,p,
                ScalarLossKind::BceWithLogits,1.0,batch(),true,true,lr).unwrap();
        };
        for step in 1..=4 {update(&mut original,step);}
        let snap=original.snapshot_device(&ctx).unwrap();
        let mut resumed=SfnnTrainStepRunner::new(&ctx,w,4,1).unwrap();
        resumed.set_ft_fp16_moments(&ctx,true).unwrap();
        resumed.copy_state_from_device(&ctx,&snap).unwrap();
        // Simulate epoch LR restart after saving: both the continuous runner
        // and the restored runner must rebase the same momentum exactly once.
        original.rescale_sgd_momentum(&ctx,0.002/0.0176).unwrap();
        resumed.rescale_sgd_momentum(&ctx,0.002/0.0176).unwrap();
        for step in 5..=8 {update(&mut original,step);update(&mut resumed,step);}
        let a=original.read_weights(&ctx).unwrap();let b=resumed.read_weights(&ctx).unwrap();
        for (name,x,y) in [("FT weights",&a.l0w,&b.l0w),("L1 weights",&a.l1w,&b.l1w),
            ("L1 bias",&a.l1b,&b.l1b),("L2 weights",&a.l2w,&b.l2w),("L3 weights",&a.l3w,&b.l3w)] {
            assert_close_slice(name,x,y,1e-6);
        }
        let a=original.read_optimizer_states(&ctx).unwrap();let b=resumed.read_optimizer_states(&ctx).unwrap();
        assert_close_slice("FT momentum",&a.l0w.momentum,&b.l0w.momentum,1e-7);
        assert_close_slice("FT SGD remainder",&a.l0w.velocity,&b.l0w.velocity,1e-7);
        assert_close_slice("L1 momentum",&a.l1w.momentum,&b.l1w.momentum,1e-7);
        assert_close_slice("L1 SGD remainder",&a.l1w.velocity,&b.l1w.velocity,1e-7);
        }
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sgd_runner_ft_half_moments_toggle_preserves_training_state() {
        let shape = tiny_sfnn_shape();
        let weights = tiny_sfnn_weights(shape);
        let ctx = Context::new(0).unwrap();
        let mut optimized = SfnnTrainStepRunner::new(&ctx, weights, 4, 3).unwrap();
        let mut reference = SfnnTrainStepRunner::new(&ctx, weights, 4, 3).unwrap();
        let batch = || SfnnTrainStepHostBatch {
            stm_indices: &[0, 1, -1, 2, -1, -1, 1, 3, -1, 3, 2, -1],
            nstm_indices: &[2, -1, -1, 0, 3, -1, 0, -1, -1, 1, -1, -1],
            buckets: &[0, 1, 0, 1], targets: &[0.25, 0.75, 0.6, 0.1],
            entry_weights: &[1.0, 0.5, 0.75, 1.25], batch_size: 4, max_active: 3,
        };
        for step in 1..=6 {
            optimized.set_ft_fp16_moments(&ctx, step <= 3 || step == 6).unwrap();
            let params = RangerUpdateParams { sgd_momentum: Some(0.9),
                radam: RAdamUpdateParams { step, learning_rate: 0.01, gradient_factor: 1e-5,
                    min_weight: -1.98, max_weight: 1.98, ..Default::default() }, ..Default::default() };
            for runner in [&mut optimized, &mut reference] {
                let loss = runner.step(&ctx, params, ScalarLossKind::SigmoidPow { pow_exp: 2.0 }, 1.0, batch()).unwrap();
                assert!(loss.mean.is_finite());
            }
        }
        let actual = optimized.read_weights(&ctx).unwrap();
        let expected = reference.read_weights(&ctx).unwrap();
        assert_close_slice("SGD FT half moments toggling", &actual.l0w, &expected.l0w, 1e-6);
        assert_eq!(optimized.take_ft_fp16_moments_clipped(&ctx).unwrap(), 0);
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn sfnn_tiny_train_step_runner_smoke() {
        let shape = tiny_sfnn_shape();
        let batch = SfnnForwardHostBatch {
            stm_indices: &[0, 1, -1, 2, -1, -1, 1, 3, -1, 3, 2, -1],
            nstm_indices: &[2, -1, -1, 0, 3, -1, 0, -1, -1, 1, -1, -1],
            buckets: &[0, 1, 0, 1],
            batch_size: 4,
            max_active: 3,
        };
        let weights = tiny_sfnn_weights(shape);
        let targets = [0.25, 0.75, 0.6, 0.1];
        let entry_weights = [1.0, 0.5, 0.75, 1.25];
        let params = RangerUpdateParams {
            radam: RAdamUpdateParams {
                step: 1,
                learning_rate: 0.01,
                beta1: 0.9,
                beta2: 0.999,
                min_weight: -1.98,
                max_weight: 1.98,
                ..RAdamUpdateParams::default()
            },
            lookahead_alpha: 0.5,
            lookahead_period: 6,
            clip_after_lookahead: true,
            ..Default::default()
        };
        let expected_gradients = tiny_sfnn_backward_cpu(batch, weights, &targets, &entry_weights);
        let expected = host_ranger_updated_tiny_sfnn_weights(0, weights, &expected_gradients, params);

        let ctx = Context::new(0).unwrap();
        let mut runner = SfnnTrainStepRunner::new(&ctx, weights, batch.batch_size, batch.max_active).unwrap();
        let loss = runner
            .step(
                &ctx,
                params,
                ScalarLossKind::SigmoidPow { pow_exp: 2.0 },
                1.0,
                SfnnTrainStepHostBatch {
                    stm_indices: batch.stm_indices,
                    nstm_indices: batch.nstm_indices,
                    buckets: batch.buckets,
                    targets: &targets,
                    entry_weights: &entry_weights,
                    batch_size: batch.batch_size,
                    max_active: batch.max_active,
                },
            )
            .unwrap();
        assert!(loss.mean.is_finite());
        let actual = runner.read_weights(&ctx).unwrap();

        assert_close_slice("train sfnn l0w", &actual.l0w, &expected.l0w, 1.0e-6);
        assert_close_slice("train sfnn l0b", &actual.l0b, &expected.l0b, 1.0e-6);
        assert_close_slice("train sfnn l1w", &actual.l1w, &expected.l1w, 1.0e-6);
        assert_close_slice("train sfnn l1b", &actual.l1b, &expected.l1b, 1.0e-6);
        assert_close_slice(
            "train sfnn l1fw",
            actual.l1fw.as_deref().unwrap(),
            expected.l1fw.as_deref().unwrap(),
            1.0e-6,
        );
        assert_close_slice(
            "train sfnn l1fb",
            actual.l1fb.as_deref().unwrap(),
            expected.l1fb.as_deref().unwrap(),
            1.0e-6,
        );
        assert_close_slice("train sfnn l2w", &actual.l2w, &expected.l2w, 1.0e-6);
        assert_close_slice("train sfnn l2b", &actual.l2b, &expected.l2b, 1.0e-6);
        assert_close_slice(
            "train sfnn l2fw",
            actual.l2fw.as_deref().unwrap(),
            expected.l2fw.as_deref().unwrap(),
            1.0e-6,
        );
        assert_close_slice(
            "train sfnn l2fb",
            actual.l2fb.as_deref().unwrap(),
            expected.l2fb.as_deref().unwrap(),
            1.0e-6,
        );
        assert_close_slice("train sfnn l3w", &actual.l3w, &expected.l3w, 1.0e-6);
        assert_close_slice("train sfnn l3b", &actual.l3b, &expected.l3b, 1.0e-6);
        assert_close_slice(
            "train sfnn l3fw",
            actual.l3fw.as_deref().unwrap(),
            expected.l3fw.as_deref().unwrap(),
            1.0e-6,
        );
        assert_close_slice(
            "train sfnn l3fb",
            actual.l3fb.as_deref().unwrap(),
            expected.l3fb.as_deref().unwrap(),
            1.0e-6,
        );

        let upload_ctx = Context::new(0).unwrap();
        let mut pipelined_runner = SfnnTrainStepRunner::new(&ctx, weights, batch.batch_size, batch.max_active).unwrap();
        pipelined_runner
            .step_pipelined_no_readback(
                &ctx,
                &upload_ctx,
                params,
                ScalarLossKind::SigmoidPow { pow_exp: 2.0 },
                1.0,
                SfnnTrainStepHostBatch {
                    stm_indices: batch.stm_indices,
                    nstm_indices: batch.nstm_indices,
                    buckets: batch.buckets,
                    targets: &targets,
                    entry_weights: &entry_weights,
                    batch_size: batch.batch_size,
                    max_active: batch.max_active,
                },
            )
            .unwrap();
        let pipelined_loss = pipelined_runner.read_loss(&ctx).unwrap();
        assert!(pipelined_loss.mean.is_finite());
        let pipelined = pipelined_runner.read_weights(&ctx).unwrap();
        assert_close_slice("pipelined train sfnn l0w", &pipelined.l0w, &expected.l0w, 1.0e-6);
        assert_close_slice("pipelined train sfnn l0b", &pipelined.l0b, &expected.l0b, 1.0e-6);
        assert_close_slice("pipelined train sfnn l1w", &pipelined.l1w, &expected.l1w, 1.0e-6);
        assert_close_slice("pipelined train sfnn l1b", &pipelined.l1b, &expected.l1b, 1.0e-6);
        assert_close_slice(
            "pipelined train sfnn l1fw",
            pipelined.l1fw.as_deref().unwrap(),
            expected.l1fw.as_deref().unwrap(),
            1.0e-6,
        );
        assert_close_slice(
            "pipelined train sfnn l1fb",
            pipelined.l1fb.as_deref().unwrap(),
            expected.l1fb.as_deref().unwrap(),
            1.0e-6,
        );
        assert_close_slice("pipelined train sfnn l2w", &pipelined.l2w, &expected.l2w, 1.0e-6);
        assert_close_slice("pipelined train sfnn l2b", &pipelined.l2b, &expected.l2b, 1.0e-6);
        assert_close_slice(
            "pipelined train sfnn l2fw",
            pipelined.l2fw.as_deref().unwrap(),
            expected.l2fw.as_deref().unwrap(),
            1.0e-6,
        );
        assert_close_slice(
            "pipelined train sfnn l2fb",
            pipelined.l2fb.as_deref().unwrap(),
            expected.l2fb.as_deref().unwrap(),
            1.0e-6,
        );
        assert_close_slice("pipelined train sfnn l3w", &pipelined.l3w, &expected.l3w, 1.0e-6);
        assert_close_slice("pipelined train sfnn l3b", &pipelined.l3b, &expected.l3b, 1.0e-6);
        assert_close_slice(
            "pipelined train sfnn l3fw",
            pipelined.l3fw.as_deref().unwrap(),
            expected.l3fw.as_deref().unwrap(),
            1.0e-6,
        );
        assert_close_slice(
            "pipelined train sfnn l3fb",
            pipelined.l3fb.as_deref().unwrap(),
            expected.l3fb.as_deref().unwrap(),
            1.0e-6,
        );
    }

    #[test]
    #[ignore = "requires a CUDA-capable NVIDIA GPU"]
    fn persistent_device_api_smoke() {
        let ctx = Context::new(0).unwrap();
        let x = F32Buffer::from_host(&ctx, &[1.0, 2.0, 3.0]).unwrap();
        let y = F32Buffer::from_host(&ctx, &[10.0, 20.0, 30.0]).unwrap();
        let out = F32Buffer::new(&ctx, 3).unwrap();
        let start = Event::new(&ctx).unwrap();
        let stop = Event::new(&ctx).unwrap();
        start.record(&ctx).unwrap();
        axpy_device(&ctx, 3, 2.0, &x, &y, &out).unwrap();
        stop.record(&ctx).unwrap();
        stop.synchronize().unwrap();
        assert!(stop.elapsed_ms_since(&start).unwrap() >= 0.0);
        assert_eq!(out.download(&ctx).unwrap(), vec![12.0, 24.0, 36.0]);

        let graph_out = F32Buffer::new(&ctx, 3).unwrap();
        ctx.begin_capture().unwrap();
        axpy_device(&ctx, 3, 2.0, &x, &y, &graph_out).unwrap();
        let graph = ctx.end_capture().unwrap();
        graph_out.fill(&ctx, 0.0).unwrap();
        graph.launch(&ctx).unwrap();
        graph.launch(&ctx).unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(graph_out.download(&ctx).unwrap(), vec![12.0, 24.0, 36.0]);

        let upload_ctx = Context::new(0).unwrap();
        let upload_x = F32UploadSlot::new(&upload_ctx, 3).unwrap();
        let upload_y = F32UploadSlot::new(&upload_ctx, 3).unwrap();
        upload_x.upload(&upload_ctx, &[1.0, 2.0, 3.0]).unwrap();
        upload_y.upload(&upload_ctx, &[10.0, 20.0, 30.0]).unwrap();
        let upload_out = F32Buffer::new(&ctx, 3).unwrap();
        axpy_device(&ctx, 3, 2.0, upload_x.wait_on(&ctx).unwrap(), upload_y.wait_on(&ctx).unwrap(), &upload_out)
            .unwrap();
        assert_eq!(upload_out.download(&ctx).unwrap(), vec![12.0, 24.0, 36.0]);

        let upload_i = I32UploadSlot::new(&upload_ctx, 3).unwrap();
        upload_i.upload(&upload_ctx, &[7, 8, 9]).unwrap();
        assert_eq!(upload_i.wait_on(&ctx).unwrap().download(&ctx).unwrap(), vec![7, 8, 9]);

        let staged_x = F32Buffer::new(&ctx, 3).unwrap();
        let staged_x_host = F32PinnedBuffer::new(&upload_ctx, 3).unwrap();
        staged_x_host.upload_to_device(&upload_ctx, &staged_x, &[3.0, 4.0, 5.0]).unwrap();
        let staged_ready = Event::new(&upload_ctx).unwrap();
        staged_ready.record(&upload_ctx).unwrap();
        staged_ready.wait(&ctx).unwrap();
        assert_eq!(staged_x.download(&ctx).unwrap(), vec![3.0, 4.0, 5.0]);

        let staged_i = I32Buffer::new(&ctx, 3).unwrap();
        let staged_i_host = I32PinnedBuffer::new(&upload_ctx, 3).unwrap();
        staged_i_host.upload_to_device(&upload_ctx, &staged_i, &[3, 4, 5]).unwrap();
        let staged_i_ready = Event::new(&upload_ctx).unwrap();
        staged_i_ready.record(&upload_ctx).unwrap();
        staged_i_ready.wait(&ctx).unwrap();
        assert_eq!(staged_i.download(&ctx).unwrap(), vec![3, 4, 5]);
    }

    pub(super) fn tiny_nnue_weights(shape: NnueForwardShape) -> NnueForwardHostWeights<'static> {
        assert_eq!(shape, NnueForwardShape { input_size: 4, l1: 2, l2: 2, l3: 1 });
        NnueForwardHostWeights {
            shape,
            l0w: &[
                0.2, 0.3, // feature 0
                0.4, -0.1, // feature 1
                -0.3, 0.5, // feature 2
                0.7, 0.9, // feature 3
            ],
            l0b: &[0.1, 0.2],
            l1w: &[
                0.5, -0.2, // combined 0
                0.1, 0.3, // combined 1
                -0.4, 0.2, // combined 2
                0.6, 0.1, // combined 3
            ],
            l1b: &[0.05, 0.1],
            l2w: &[
                0.7,  // hidden1 0
                -0.2, // hidden1 1
            ],
            l2b: &[0.2],
            outw: &[1.5],
            outb: &[0.05],
        }
    }

    pub(super) fn tiny_sfnn_shape() -> SfnnForwardShape {
        SfnnForwardShape {
            input_size: 4,
            ft_size: 4,
            l1_hidden: 2,
            l1_skip: true,
            l2_size: 2,
            num_stacks: 2,
            l1_group_count: 1,
            l1_common_size: 0,
            l1_shard_size: 0,
            factorizer_king_axis_dim: 0,
            factorizer_hand_axis_dim: 0,
            factorizer_progress_axis: false,
            factorizer_king_hand_pair: false,
            factorizer_king_progress_pair: false,
            factorizer_hand_progress_pair: false,
        }
    }

    pub(super) fn tiny_sfnn_weights(shape: SfnnForwardShape) -> SfnnForwardHostWeights<'static> {
        assert_eq!(shape, tiny_sfnn_shape());
        SfnnForwardHostWeights {
            shape,
            l0w: &[
                0.2, 0.3, 0.4, 0.5, // feature 0
                0.1, -0.2, 0.3, -0.4, // feature 1
                -0.3, 0.2, 0.6, 0.1, // feature 2
                0.7, 0.4, -0.5, 0.2, // feature 3
            ],
            l0b: &[0.05, 0.1, 0.15, 0.2],
            l1w: &[
                0.4, -0.1, 0.2, 0.3, // stack 0, row 0
                0.1, 0.5, -0.2, 0.4, // stack 0, row 1
                -0.3, 0.2, 0.6, -0.1, // stack 0, row 2 (PSQT)
                0.2, 0.3, -0.4, 0.1, // stack 1, row 0
                -0.2, 0.4, 0.1, 0.5, // stack 1, row 1
                0.3, -0.5, 0.2, 0.1, // stack 1, row 2 (PSQT)
            ],
            l1b: &[0.01, 0.02, 0.03, -0.01, 0.04, -0.02],
            l1fw: Some(&[
                0.01, -0.02, 0.03, // input 0
                -0.01, 0.02, -0.03, // input 1
                0.04, 0.01, -0.02, // input 2
                0.02, -0.04, 0.01, // input 3
            ]),
            l1fb: Some(&[0.005, -0.006, 0.007]),
            l1axw: None,
            l1axb: None,
            l2w: &[
                0.3, -0.1, 0.2, 0.4, // stack 0, row 0
                -0.2, 0.5, 0.1, -0.3, // stack 0, row 1
                0.1, 0.2, -0.4, 0.3, // stack 1, row 0
                0.4, -0.2, 0.3, 0.1, // stack 1, row 1
            ],
            l2b: &[0.02, -0.03, 0.01, 0.04],
            l2fw: Some(&[
                0.01, -0.02, 0.03, -0.04, // shared row 0
                -0.03, 0.02, -0.01, 0.04, // shared row 1
            ]),
            l2fb: Some(&[0.006, -0.008]),
            l2axw: None,
            l2axb: None,
            l3w: &[0.6, -0.4, 0.5, 0.2],
            l3b: &[0.05, -0.02],
            l3fw: Some(&[0.03, -0.02]),
            l3fb: Some(&[0.004]),
            l3axw: None,
            l3axb: None,
        }
    }

    fn tiny_sfnn_forward_cpu(batch: SfnnForwardHostBatch<'_>, weights: SfnnForwardHostWeights<'_>) -> Vec<f32> {
        let shape = weights.shape;
        let mut out = vec![0.0; batch.batch_size];
        for (sample, out_sample) in out.iter_mut().enumerate() {
            let stack = batch.buckets[sample] as usize;
            let mut stm_l0 = weights.l0b.to_vec();
            let mut nstm_l0 = weights.l0b.to_vec();
            add_sparse_l0(
                &mut stm_l0,
                weights.l0w,
                shape.ft_size,
                shape.input_size,
                &batch.stm_indices[sample * batch.max_active..(sample + 1) * batch.max_active],
            );
            add_sparse_l0(
                &mut nstm_l0,
                weights.l0w,
                shape.ft_size,
                shape.input_size,
                &batch.nstm_indices[sample * batch.max_active..(sample + 1) * batch.max_active],
            );
            stm_l0.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
            nstm_l0.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));

            let mut combined = vec![0.0; shape.ft_size];
            for pair in 0..shape.pairwise_size() {
                combined[pair] = stm_l0[pair] * stm_l0[shape.pairwise_size() + pair] * (127.0 / 128.0);
                combined[shape.pairwise_size() + pair] =
                    nstm_l0[pair] * nstm_l0[shape.pairwise_size() + pair] * (127.0 / 128.0);
            }

            let mut l1 = stacked_affine_cpu(
                &combined,
                weights.l1w,
                weights.l1b,
                shape.ft_size,
                shape.l1_out(),
                shape.num_stacks,
                stack,
            );
            if let (Some(l1fw), Some(l1fb)) = (weights.l1fw, weights.l1fb) {
                for row in 0..shape.l1_out() {
                    l1[row] += l1fb[row];
                    for input in 0..shape.ft_size {
                        l1[row] += combined[input] * l1fw[input * shape.l1_out() + row];
                    }
                }
            }
            let psqt = if shape.has_l1_skip() { l1[shape.l1_hidden] } else { 0.0 };
            let mut l2_input = vec![0.0; shape.l2_in()];
            for col in 0..shape.l2_in() {
                let value = l1[col % shape.l1_hidden];
                l2_input[col] = if col < shape.l1_hidden {
                    (value.abs() * value.abs() * (127.0 / 128.0)).clamp(0.0, 1.0)
                } else {
                    value.clamp(0.0, 1.0)
                };
            }

            let mut l2 = stacked_affine_cpu(
                &l2_input,
                weights.l2w,
                weights.l2b,
                shape.l2_in(),
                shape.l2_size,
                shape.num_stacks,
                stack,
            );
            if let (Some(l2fw), Some(l2fb)) = (weights.l2fw, weights.l2fb) {
                for row in 0..shape.l2_size {
                    l2[row] += l2fb[row];
                    for input in 0..shape.l2_in() {
                        l2[row] += l2_input[input] * l2fw[row * shape.l2_in() + input];
                    }
                }
            }
            l2.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
            let mut value = weights.l3b[stack] + psqt;
            if let Some(l3fb) = weights.l3fb {
                value += l3fb[0];
            }
            for input in 0..shape.l2_size {
                let mut weight = weights.l3w[stack * shape.l2_size + input];
                if let Some(l3fw) = weights.l3fw {
                    weight += l3fw[input];
                }
                value += l2[input] * weight;
            }
            *out_sample = value;
        }
        out
    }

    struct SfnnCpuTrace {
        stm_l0: Vec<f32>,
        nstm_l0: Vec<f32>,
        combined: Vec<f32>,
        l1: Vec<f32>,
        l2_input: Vec<f32>,
        l2: Vec<f32>,
        outputs: Vec<f32>,
    }

    struct SfnnCpuBackward {
        l2_gradients: Vec<f32>,
        l1_gradients: Vec<f32>,
        l2_input_gradients: Vec<f32>,
        combined_gradients: Vec<f32>,
        stm_l0_gradients: Vec<f32>,
        nstm_l0_gradients: Vec<f32>,
        stm_l0_pre_gradients: Vec<f32>,
        nstm_l0_pre_gradients: Vec<f32>,
        l0w_gradients: Vec<f32>,
        l0b_gradients: Vec<f32>,
        l1w_gradients: Vec<f32>,
        l1b_gradients: Vec<f32>,
        l1fw_gradients: Vec<f32>,
        l1fb_gradients: Vec<f32>,
        l2w_gradients: Vec<f32>,
        l2b_gradients: Vec<f32>,
        l2fw_gradients: Vec<f32>,
        l2fb_gradients: Vec<f32>,
        l3w_gradients: Vec<f32>,
        l3b_gradients: Vec<f32>,
        l3fw_gradients: Vec<f32>,
        l3fb_gradients: Vec<f32>,
    }

    struct SfnnTinyWeightsOwned {
        l0w: Vec<f32>,
        l0b: Vec<f32>,
        l1w: Vec<f32>,
        l1b: Vec<f32>,
        l1fw: Option<Vec<f32>>,
        l1fb: Option<Vec<f32>>,
        l2w: Vec<f32>,
        l2b: Vec<f32>,
        l2fw: Option<Vec<f32>>,
        l2fb: Option<Vec<f32>>,
        l3w: Vec<f32>,
        l3b: Vec<f32>,
        l3fw: Option<Vec<f32>>,
        l3fb: Option<Vec<f32>>,
    }

    fn tiny_sfnn_forward_trace_cpu(
        batch: SfnnForwardHostBatch<'_>,
        weights: SfnnForwardHostWeights<'_>,
    ) -> SfnnCpuTrace {
        let shape = weights.shape;
        let mut trace = SfnnCpuTrace {
            stm_l0: vec![0.0; batch.batch_size * shape.ft_size],
            nstm_l0: vec![0.0; batch.batch_size * shape.ft_size],
            combined: vec![0.0; batch.batch_size * shape.ft_size],
            l1: vec![0.0; batch.batch_size * shape.l1_out()],
            l2_input: vec![0.0; batch.batch_size * shape.l2_in()],
            l2: vec![0.0; batch.batch_size * shape.l2_size],
            outputs: vec![0.0; batch.batch_size],
        };

        for sample in 0..batch.batch_size {
            let stack = batch.buckets[sample] as usize;
            let sparse_base = sample * batch.max_active;
            let l0_base = sample * shape.ft_size;
            trace.stm_l0[l0_base..l0_base + shape.ft_size].copy_from_slice(weights.l0b);
            trace.nstm_l0[l0_base..l0_base + shape.ft_size].copy_from_slice(weights.l0b);
            add_sparse_l0(
                &mut trace.stm_l0[l0_base..l0_base + shape.ft_size],
                weights.l0w,
                shape.ft_size,
                shape.input_size,
                &batch.stm_indices[sparse_base..sparse_base + batch.max_active],
            );
            add_sparse_l0(
                &mut trace.nstm_l0[l0_base..l0_base + shape.ft_size],
                weights.l0w,
                shape.ft_size,
                shape.input_size,
                &batch.nstm_indices[sparse_base..sparse_base + batch.max_active],
            );
            trace.stm_l0[l0_base..l0_base + shape.ft_size].iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
            trace.nstm_l0[l0_base..l0_base + shape.ft_size].iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));

            let combined_base = sample * shape.ft_size;
            for pair in 0..shape.pairwise_size() {
                trace.combined[combined_base + pair] = trace.stm_l0[l0_base + pair]
                    * trace.stm_l0[l0_base + shape.pairwise_size() + pair]
                    * (127.0 / 128.0);
                trace.combined[combined_base + shape.pairwise_size() + pair] = trace.nstm_l0[l0_base + pair]
                    * trace.nstm_l0[l0_base + shape.pairwise_size() + pair]
                    * (127.0 / 128.0);
            }

            let l1 = stacked_affine_cpu(
                &trace.combined[combined_base..combined_base + shape.ft_size],
                weights.l1w,
                weights.l1b,
                shape.ft_size,
                shape.l1_out(),
                shape.num_stacks,
                stack,
            );
            let l1_base = sample * shape.l1_out();
            trace.l1[l1_base..l1_base + shape.l1_out()].copy_from_slice(&l1);
            if let (Some(l1fw), Some(l1fb)) = (weights.l1fw, weights.l1fb) {
                for row in 0..shape.l1_out() {
                    trace.l1[l1_base + row] += l1fb[row];
                    for input in 0..shape.ft_size {
                        trace.l1[l1_base + row] +=
                            trace.combined[combined_base + input] * l1fw[input * shape.l1_out() + row];
                    }
                }
            }

            let l2_input_base = sample * shape.l2_in();
            for col in 0..shape.l2_in() {
                let value = trace.l1[l1_base + col % shape.l1_hidden];
                trace.l2_input[l2_input_base + col] = if col < shape.l1_hidden {
                    (value.abs() * value.abs() * (127.0 / 128.0)).clamp(0.0, 1.0)
                } else {
                    value.clamp(0.0, 1.0)
                };
            }

            let mut l2 = stacked_affine_cpu(
                &trace.l2_input[l2_input_base..l2_input_base + shape.l2_in()],
                weights.l2w,
                weights.l2b,
                shape.l2_in(),
                shape.l2_size,
                shape.num_stacks,
                stack,
            );
            if let (Some(l2fw), Some(l2fb)) = (weights.l2fw, weights.l2fb) {
                for row in 0..shape.l2_size {
                    l2[row] += l2fb[row];
                    for input in 0..shape.l2_in() {
                        l2[row] += trace.l2_input[l2_input_base + input] * l2fw[row * shape.l2_in() + input];
                    }
                }
            }
            l2.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
            let l2_base = sample * shape.l2_size;
            trace.l2[l2_base..l2_base + shape.l2_size].copy_from_slice(&l2);
            let mut value = weights.l3b[stack];
            if shape.has_l1_skip() {
                value += trace.l1[l1_base + shape.l1_hidden];
            }
            if let Some(l3fb) = weights.l3fb {
                value += l3fb[0];
            }
            for input in 0..shape.l2_size {
                let mut weight = weights.l3w[stack * shape.l2_size + input];
                if let Some(l3fw) = weights.l3fw {
                    weight += l3fw[input];
                }
                value += trace.l2[l2_base + input] * weight;
            }
            trace.outputs[sample] = value;
        }

        trace
    }

    fn tiny_sfnn_backward_cpu(
        batch: SfnnForwardHostBatch<'_>,
        weights: SfnnForwardHostWeights<'_>,
        targets: &[f32],
        entry_weights: &[f32],
    ) -> SfnnCpuBackward {
        let shape = weights.shape;
        let trace = tiny_sfnn_forward_trace_cpu(batch, weights);
        let mut output_gradients = vec![0.0; batch.batch_size];
        for sample in 0..batch.batch_size {
            let prediction = sigmoid_cpu(trace.outputs[sample]);
            let error = prediction - targets[sample];
            output_gradients[sample] =
                entry_weights[sample] * 2.0 * error * prediction * (1.0 - prediction) / batch.batch_size as f32;
        }

        let mut l2_gradients = vec![0.0; batch.batch_size * shape.l2_size];
        let mut l1_gradients = vec![0.0; batch.batch_size * shape.l1_out()];
        let mut l3w_gradients = vec![0.0; shape.num_stacks * shape.l2_size];
        let mut l3b_gradients = vec![0.0; shape.num_stacks];
        let mut l3fw_gradients = vec![0.0; shape.l2_size];
        let mut l3fb_gradients = vec![0.0; 1];
        for sample in 0..batch.batch_size {
            let stack = batch.buckets[sample] as usize;
            let output_gradient = output_gradients[sample];
            l3b_gradients[stack] += output_gradient;
            if weights.l3fb.is_some() {
                l3fb_gradients[0] += output_gradient;
            }
            if shape.has_l1_skip() {
                l1_gradients[sample * shape.l1_out() + shape.l1_hidden] = output_gradient;
            }
            for row in 0..shape.l2_size {
                let mut weight = weights.l3w[stack * shape.l2_size + row];
                if let Some(l3fw) = weights.l3fw {
                    weight += l3fw[row];
                    l3fw_gradients[row] += output_gradient * trace.l2[sample * shape.l2_size + row];
                }
                l2_gradients[sample * shape.l2_size + row] = output_gradient * weight;
                l3w_gradients[stack * shape.l2_size + row] += output_gradient * trace.l2[sample * shape.l2_size + row];
            }
        }

        let mut l2_input_gradients = vec![0.0; batch.batch_size * shape.l2_in()];
        let mut l2w_gradients = vec![0.0; shape.num_stacks * shape.l2_size * shape.l2_in()];
        let mut l2b_gradients = vec![0.0; shape.num_stacks * shape.l2_size];
        let mut l2fw_gradients = vec![0.0; shape.l2_size * shape.l2_in()];
        let mut l2fb_gradients = vec![0.0; shape.l2_size];
        for sample in 0..batch.batch_size {
            let stack = batch.buckets[sample] as usize;
            for out_col in 0..shape.l2_size {
                let out_idx = sample * shape.l2_size + out_col;
                let grad = crelu_pre_gradient_cpu(trace.l2[out_idx], l2_gradients[out_idx]);
                l2b_gradients[stack * shape.l2_size + out_col] += grad;
                if weights.l2fb.is_some() {
                    l2fb_gradients[out_col] += grad;
                }
                for in_col in 0..shape.l2_in() {
                    let input_idx = sample * shape.l2_in() + in_col;
                    let weight_idx = stack * shape.l2_size * shape.l2_in() + out_col * shape.l2_in() + in_col;
                    let mut weight = weights.l2w[weight_idx];
                    if let Some(l2fw) = weights.l2fw {
                        let shared_idx = out_col * shape.l2_in() + in_col;
                        weight += l2fw[shared_idx];
                        l2fw_gradients[shared_idx] += grad * trace.l2_input[input_idx];
                    }
                    l2_input_gradients[input_idx] += grad * weight;
                    l2w_gradients[weight_idx] += grad * trace.l2_input[input_idx];
                }
            }
        }

        for sample in 0..batch.batch_size {
            for col in 0..shape.l1_hidden {
                let l1_idx = sample * shape.l1_out() + col;
                let l2_input_base = sample * shape.l2_in();
                let square_idx = l2_input_base + col;
                let linear_idx = l2_input_base + shape.l1_hidden + col;
                let value = trace.l1[l1_idx];
                let square_grad = crelu_pre_gradient_cpu(trace.l2_input[square_idx], l2_input_gradients[square_idx])
                    * (2.0 * value * (127.0 / 128.0));
                let linear_grad = crelu_pre_gradient_cpu(trace.l2_input[linear_idx], l2_input_gradients[linear_idx]);
                l1_gradients[l1_idx] += square_grad + linear_grad;
            }
        }

        let mut combined_gradients = vec![0.0; batch.batch_size * shape.ft_size];
        let mut l1w_gradients = vec![0.0; shape.num_stacks * shape.l1_out() * shape.ft_size];
        let mut l1b_gradients = vec![0.0; shape.num_stacks * shape.l1_out()];
        let mut l1fw_gradients = vec![0.0; shape.ft_size * shape.l1_out()];
        let mut l1fb_gradients = vec![0.0; shape.l1_out()];
        for sample in 0..batch.batch_size {
            let stack = batch.buckets[sample] as usize;
            for out_col in 0..shape.l1_out() {
                let grad = l1_gradients[sample * shape.l1_out() + out_col];
                l1b_gradients[stack * shape.l1_out() + out_col] += grad;
                if weights.l1fb.is_some() {
                    l1fb_gradients[out_col] += grad;
                }
                for in_col in 0..shape.ft_size {
                    let input_idx = sample * shape.ft_size + in_col;
                    let weight_idx = stack * shape.l1_out() * shape.ft_size + out_col * shape.ft_size + in_col;
                    let input = trace.combined[input_idx];
                    let mut weight = weights.l1w[weight_idx];
                    l1w_gradients[weight_idx] += grad * input;
                    if let Some(l1fw) = weights.l1fw {
                        let shared_idx = in_col * shape.l1_out() + out_col;
                        weight += l1fw[shared_idx];
                        l1fw_gradients[shared_idx] += grad * input;
                    }
                    combined_gradients[input_idx] += grad * weight;
                }
            }
        }

        let mut stm_l0_gradients = vec![0.0; batch.batch_size * shape.ft_size];
        let mut nstm_l0_gradients = vec![0.0; batch.batch_size * shape.ft_size];
        for sample in 0..batch.batch_size {
            let l0_base = sample * shape.ft_size;
            for col in 0..shape.ft_size {
                let pair = col % shape.pairwise_size();
                let mate_col = if col < shape.pairwise_size() { shape.pairwise_size() + pair } else { pair };
                stm_l0_gradients[l0_base + col] =
                    combined_gradients[l0_base + pair] * trace.stm_l0[l0_base + mate_col] * (127.0 / 128.0);
                nstm_l0_gradients[l0_base + col] = combined_gradients[l0_base + shape.pairwise_size() + pair]
                    * trace.nstm_l0[l0_base + mate_col]
                    * (127.0 / 128.0);
            }
        }

        let mut stm_l0_pre_gradients = vec![0.0; batch.batch_size * shape.ft_size];
        let mut nstm_l0_pre_gradients = vec![0.0; batch.batch_size * shape.ft_size];
        let mut l0w_gradients = vec![0.0; shape.input_size * shape.ft_size];
        let mut l0b_gradients = vec![0.0; shape.ft_size];
        for sample in 0..batch.batch_size {
            let sparse_base = sample * batch.max_active;
            for row in 0..shape.ft_size {
                let idx = sample * shape.ft_size + row;
                let stm_grad = crelu_pre_gradient_cpu(trace.stm_l0[idx], stm_l0_gradients[idx]);
                let nstm_grad = crelu_pre_gradient_cpu(trace.nstm_l0[idx], nstm_l0_gradients[idx]);
                stm_l0_pre_gradients[idx] = stm_grad;
                nstm_l0_pre_gradients[idx] = nstm_grad;
                l0b_gradients[row] += stm_grad + nstm_grad;
                for slot in 0..batch.max_active {
                    let stm_feature = batch.stm_indices[sparse_base + slot];
                    if stm_feature >= 0 && (stm_feature as usize) < shape.input_size {
                        add_sfnn_l0w_gradient(
                            &mut l0w_gradients,
                            stm_feature as usize,
                            shape.input_size,
                            shape.ft_size,
                            row,
                            stm_grad,
                        );
                    }
                    let nstm_feature = batch.nstm_indices[sparse_base + slot];
                    if nstm_feature >= 0 && (nstm_feature as usize) < shape.input_size {
                        add_sfnn_l0w_gradient(
                            &mut l0w_gradients,
                            nstm_feature as usize,
                            shape.input_size,
                            shape.ft_size,
                            row,
                            nstm_grad,
                        );
                    }
                }
            }
        }

        SfnnCpuBackward {
            l2_gradients,
            l1_gradients,
            l2_input_gradients,
            combined_gradients,
            stm_l0_gradients,
            nstm_l0_gradients,
            stm_l0_pre_gradients,
            nstm_l0_pre_gradients,
            l0w_gradients,
            l0b_gradients,
            l1w_gradients,
            l1b_gradients,
            l1fw_gradients,
            l1fb_gradients,
            l2w_gradients,
            l2b_gradients,
            l2fw_gradients,
            l2fb_gradients,
            l3w_gradients,
            l3b_gradients,
            l3fw_gradients,
            l3fb_gradients,
        }
    }

    fn host_ranger_updated_tiny_sfnn_weights(
        device: i32,
        weights: SfnnForwardHostWeights<'_>,
        gradients: &SfnnCpuBackward,
        params: RangerUpdateParams,
    ) -> SfnnTinyWeightsOwned {
        let mut out = SfnnTinyWeightsOwned {
            l0w: weights.l0w.to_vec(),
            l0b: weights.l0b.to_vec(),
            l1w: weights.l1w.to_vec(),
            l1b: weights.l1b.to_vec(),
            l1fw: weights.l1fw.map(|values| values.to_vec()),
            l1fb: weights.l1fb.map(|values| values.to_vec()),
            l2w: weights.l2w.to_vec(),
            l2b: weights.l2b.to_vec(),
            l2fw: weights.l2fw.map(|values| values.to_vec()),
            l2fb: weights.l2fb.map(|values| values.to_vec()),
            l3w: weights.l3w.to_vec(),
            l3b: weights.l3b.to_vec(),
            l3fw: weights.l3fw.map(|values| values.to_vec()),
            l3fb: weights.l3fb.map(|values| values.to_vec()),
        };
        apply_host_ranger_to_group(device, params, &gradients.l0w_gradients, &mut out.l0w);
        apply_host_ranger_to_group(device, params, &gradients.l0b_gradients, &mut out.l0b);
        apply_host_ranger_to_group(device, params, &gradients.l1w_gradients, &mut out.l1w);
        apply_host_ranger_to_group(device, params, &gradients.l1b_gradients, &mut out.l1b);
        if let Some(l1fw) = &mut out.l1fw {
            apply_host_ranger_to_group(device, params, &gradients.l1fw_gradients, l1fw);
        }
        if let Some(l1fb) = &mut out.l1fb {
            apply_host_ranger_to_group(device, params, &gradients.l1fb_gradients, l1fb);
        }
        apply_host_ranger_to_group(device, params, &gradients.l2w_gradients, &mut out.l2w);
        apply_host_ranger_to_group(device, params, &gradients.l2b_gradients, &mut out.l2b);
        if let Some(l2fw) = &mut out.l2fw {
            apply_host_ranger_to_group(device, params, &gradients.l2fw_gradients, l2fw);
        }
        if let Some(l2fb) = &mut out.l2fb {
            apply_host_ranger_to_group(device, params, &gradients.l2fb_gradients, l2fb);
        }
        apply_host_ranger_to_group(device, params, &gradients.l3w_gradients, &mut out.l3w);
        apply_host_ranger_to_group(device, params, &gradients.l3b_gradients, &mut out.l3b);
        if let Some(l3fw) = &mut out.l3fw {
            apply_host_ranger_to_group(device, params, &gradients.l3fw_gradients, l3fw);
        }
        if let Some(l3fb) = &mut out.l3fb {
            apply_host_ranger_to_group(device, params, &gradients.l3fb_gradients, l3fb);
        }
        out
    }

    fn apply_host_ranger_to_group(device: i32, params: RangerUpdateParams, gradients: &[f32], weights: &mut [f32]) {
        let mut gradients = gradients.to_vec();
        let mut momentum = vec![0.0; gradients.len()];
        let mut velocity = vec![0.0; gradients.len()];
        let mut slow_params = weights.to_vec();
        ranger_update_host(
            device,
            params,
            RangerStateMut {
                gradients: &mut gradients,
                weights,
                momentum: &mut momentum,
                velocity: &mut velocity,
                slow_params: &mut slow_params,
            },
        )
        .unwrap();
    }

    fn add_sfnn_l0w_gradient(
        gradients: &mut [f32],
        feature: usize,
        input_size: usize,
        rows: usize,
        row: usize,
        value: f32,
    ) {
        gradients[feature * rows + row] += value;
        if let Some(virtual_feature) = sfnn_factorized_virtual_feature_cpu(feature, input_size) {
            gradients[virtual_feature * rows + row] += value;
        }
    }

    fn sfnn_factorized_virtual_feature_cpu(feature: usize, input_size: usize) -> Option<usize> {
        const PIECE_INPUTS: usize = 1_629;
        let base = match input_size { 133_578 => 131_949, 74_934 => 73_305, _ => return None };
        if feature < base {
            Some(base + feature % PIECE_INPUTS)
        } else {
            None
        }
    }

    fn crelu_pre_gradient_cpu(activation: f32, output_gradient: f32) -> f32 {
        if activation > 0.0 && activation < 1.0 { output_gradient } else { 0.0 }
    }

    fn sigmoid_cpu(value: f32) -> f32 {
        1.0 / (1.0 + (-value).exp())
    }

    fn add_sparse_l0(out: &mut [f32], weights: &[f32], rows: usize, input_size: usize, indices: &[i32]) {
        for &feature in indices {
            if feature >= 0 && (feature as usize) < input_size {
                let base = feature as usize * rows;
                for row in 0..rows {
                    out[row] += weights[base + row];
                }
            }
        }
    }

    fn stacked_affine_cpu(
        input: &[f32],
        weights: &[f32],
        bias: &[f32],
        input_dim: usize,
        output_dim: usize,
        _num_stacks: usize,
        stack: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0; output_dim];
        let stack_base = stack * output_dim * input_dim;
        for row in 0..output_dim {
            out[row] = bias[stack * output_dim + row];
            for col in 0..input_dim {
                out[row] += input[col] * weights[stack_base + row * input_dim + col];
            }
        }
        out
    }

    fn assert_close_slice(name: &str, actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len(), "{name} length mismatch");
        for (idx, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            let abs_diff = (actual - expected).abs();
            assert!(
                abs_diff <= tolerance,
                "{name}[{idx}] mismatch: expected {expected}, got {actual}, abs_diff={abs_diff}"
            );
        }
    }

    fn assert_close(name: &str, actual: f32, expected: f32, tolerance: f32) {
        let abs_diff = (actual - expected).abs();
        assert!(abs_diff <= tolerance, "{name}: expected {expected}, got {actual}, abs_diff={abs_diff}");
    }
}

#[cfg(test)]
mod compact_revive_tests;
