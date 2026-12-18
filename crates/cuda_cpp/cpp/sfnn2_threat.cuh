// Reference CUDA operations for compact SFNNv20 Threat rows.
// These are deliberately separate from the production FT kernels until the
// packed optimizer and checkpoint paths are connected and verified.
#pragma once

__device__ __forceinline__ size_t sfnn2_threat_pair(size_t row) {
    const size_t side = row / 108360;
    size_t remaining = row % 108360;
    const int counts[9] = {72, 324, 112, 328, 416, 816, 1296, 1104, 1552};
    #pragma unroll
    for (int c = 0; c < 9; ++c) {
        const size_t size = static_cast<size_t>(counts[c]) * 18;
        if (remaining < size) return side * 162 + c * 18 + remaining / counts[c];
        remaining -= size;
    }
    return 324; // caller validates row < 216720
}

__global__ void sfnn2_threat_expand_kernel(const float* physical, const float* shared,
    float* output, size_t first_row, size_t rows, size_t width, size_t threat_width) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const size_t row = i / width, col = i % width;
    const size_t half = width / 2, threat_half = threat_width / 2;
    const size_t within = col % half;
    if (within >= threat_half) { output[i] = 0.0f; return; }
    const size_t compact = within + (col >= half ? threat_half : 0);
    float value = physical[row * threat_width + compact];
    if (shared) value += shared[sfnn2_threat_pair(first_row + row) * threat_width + compact];
    output[i] = value;
}

// Physical rows are disjoint; atomic addition is required for shared rows.
// Both gradient buffers are accumulated into, not cleared by the kernel.
__global__ void sfnn2_threat_gradient_kernel(const float* upstream, float* physical,
    float* shared, size_t first_row, size_t rows, size_t width, size_t threat_width) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * threat_width) return;
    const size_t row = i / threat_width, col = i % threat_width;
    const size_t half = threat_width / 2;
    const size_t full_col = col < half ? col : width / 2 + col - half;
    const float grad = upstream[row * width + full_col];
    physical[i] += grad;
    if (shared) atomicAdd(shared + sfnn2_threat_pair(first_row + row) * threat_width + col, grad);
}

// Project the effective weight while retaining the shared factorizer value.
__global__ void sfnn2_threat_clip_kernel(float* physical, const float* shared,
    size_t first_row, size_t rows, size_t threat_width) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * threat_width) return;
    const size_t row = i / threat_width, col = i % threat_width;
    const float factor = shared ? shared[sfnn2_threat_pair(first_row + row) * threat_width + col] : 0.0f;
    const float effective = __fadd_rn(physical[i], factor);
    const float limit = 127.0f / 256.0f;
    physical[i] = __fsub_rn(fminf(limit, fmaxf(-limit, effective)), factor);
}

static int sfnn2_threat_validate(BulletOuCudaCppContext* ctx, size_t first, size_t rows,
    size_t width, size_t threat_width) {
    if (!ctx || !rows || first >= 216720 || rows > 216720 - first || !width || width > 4096 ||
        width % 2 || !threat_width || threat_width > width || threat_width % 2 || set_context_device(ctx))
        return fail_message("invalid SFNN2 partial Threat shape");
    return 0;
}

extern "C" int bulletou_sfnn2_threat_expand(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* physical, BulletOuCudaCppF32Buffer* shared, BulletOuCudaCppF32Buffer* output,
    size_t first, size_t rows, size_t width, size_t threat_width) {
    if (physical == output || (shared && shared == output)) return fail_message("overlapping SFNN2 Threat buffers");
    if (sfnn2_threat_validate(ctx,first,rows,width,threat_width) ||
        validate_buffer(ctx,physical,rows*threat_width,"Threat physical") ||
        (shared && validate_buffer(ctx,shared,324*threat_width,"Threat shared")) ||
        validate_buffer(ctx,output,rows*width,"Threat output")) return -1;
    int blocks = 0;
    if (block_count_1d(rows*width,256,&blocks,"SFNN2 Threat expansion")) return -1;
    sfnn2_threat_expand_kernel<<<blocks,256,0,ctx->stream>>>(physical->ptr,shared ? shared->ptr : nullptr,
        output->ptr,first,rows,width,threat_width);
    return check_kernel_launch("SFNN2 Threat expansion");
}

extern "C" int bulletou_sfnn2_threat_accumulate(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* upstream, BulletOuCudaCppF32Buffer* physical, BulletOuCudaCppF32Buffer* shared,
    size_t first, size_t rows, size_t width, size_t threat_width) {
    if (upstream == physical || (shared && (shared == upstream || shared == physical)))
        return fail_message("overlapping SFNN2 Threat gradient buffers");
    if (sfnn2_threat_validate(ctx,first,rows,width,threat_width) ||
        validate_buffer(ctx,upstream,rows*width,"Threat upstream") ||
        validate_buffer(ctx,physical,rows*threat_width,"Threat physical gradient") ||
        (shared && validate_buffer(ctx,shared,324*threat_width,"Threat shared gradient"))) return -1;
    int blocks = 0;
    if (block_count_1d(rows*threat_width,256,&blocks,"SFNN2 Threat gradient")) return -1;
    sfnn2_threat_gradient_kernel<<<blocks,256,0,ctx->stream>>>(upstream->ptr,physical->ptr,
        shared ? shared->ptr : nullptr,first,rows,width,threat_width);
    return check_kernel_launch("SFNN2 Threat gradient");
}

extern "C" int bulletou_sfnn2_threat_clip(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* physical, BulletOuCudaCppF32Buffer* shared,
    size_t first, size_t rows, size_t width, size_t threat_width) {
    if (shared && shared == physical) return fail_message("overlapping SFNN2 Threat clip buffers");
    if (sfnn2_threat_validate(ctx,first,rows,width,threat_width) ||
        validate_buffer(ctx,physical,rows*threat_width,"Threat clip physical") ||
        (shared && validate_buffer(ctx,shared,324*threat_width,"Threat clip shared"))) return -1;
    int blocks = 0;
    if (block_count_1d(rows*threat_width,256,&blocks,"SFNN2 Threat clip")) return -1;
    sfnn2_threat_clip_kernel<<<blocks,256,0,ctx->stream>>>(physical->ptr,
        shared ? shared->ptr : nullptr,first,rows,threat_width);
    return check_kernel_launch("SFNN2 Threat clip");
}

// The trainer stores physical and shared rows in one packed parameter buffer.
// Check both ranges, including overflow and overlap, before taking device offsets.
static int sfnn2_threat_validate_packed(BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* packed,
    size_t first, size_t rows, size_t width, size_t threat_width, size_t physical_offset,
    size_t shared_offset, int has_shared) {
    if (sfnn2_threat_validate(ctx, first, rows, width, threat_width)) return -1;
    const size_t physical_count = rows * threat_width, shared_count = 324 * threat_width;
    if ((has_shared != 0 && has_shared != 1) || physical_offset > SIZE_MAX - physical_count ||
        (has_shared && shared_offset > SIZE_MAX - shared_count))
        return fail_message("invalid SFNN2 packed Threat offsets");
    const size_t physical_end = physical_offset + physical_count;
    const size_t shared_end = has_shared ? shared_offset + shared_count : 0;
    if (has_shared && physical_offset < shared_end && shared_offset < physical_end)
        return fail_message("overlapping SFNN2 packed Threat ranges");
    return validate_buffer(ctx, packed, physical_end > shared_end ? physical_end : shared_end, "packed Threat");
}

extern "C" int bulletou_sfnn2_threat_expand_packed(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* packed, BulletOuCudaCppF32Buffer* output, size_t first, size_t rows,
    size_t width, size_t threat_width, size_t physical_offset, size_t shared_offset, int has_shared) {
    if (packed == output) return fail_message("overlapping SFNN2 packed Threat output");
    if (sfnn2_threat_validate_packed(ctx,packed,first,rows,width,threat_width,physical_offset,shared_offset,has_shared) ||
        validate_buffer(ctx,output,rows*width,"Threat output")) return -1;
    int blocks = 0;
    if (block_count_1d(rows*width,256,&blocks,"SFNN2 packed Threat expansion")) return -1;
    sfnn2_threat_expand_kernel<<<blocks,256,0,ctx->stream>>>(packed->ptr + physical_offset,
        has_shared ? packed->ptr + shared_offset : nullptr,output->ptr,first,rows,width,threat_width);
    return check_kernel_launch("SFNN2 packed Threat expansion");
}

extern "C" int bulletou_sfnn2_threat_accumulate_packed(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* upstream, BulletOuCudaCppF32Buffer* packed, size_t first, size_t rows,
    size_t width, size_t threat_width, size_t physical_offset, size_t shared_offset, int has_shared) {
    if (packed == upstream) return fail_message("overlapping SFNN2 packed Threat upstream");
    if (sfnn2_threat_validate_packed(ctx,packed,first,rows,width,threat_width,physical_offset,shared_offset,has_shared) ||
        validate_buffer(ctx,upstream,rows*width,"Threat upstream")) return -1;
    int blocks = 0;
    if (block_count_1d(rows*threat_width,256,&blocks,"SFNN2 packed Threat gradient")) return -1;
    sfnn2_threat_gradient_kernel<<<blocks,256,0,ctx->stream>>>(upstream->ptr,packed->ptr + physical_offset,
        has_shared ? packed->ptr + shared_offset : nullptr,first,rows,width,threat_width);
    return check_kernel_launch("SFNN2 packed Threat gradient");
}

extern "C" int bulletou_sfnn2_threat_clip_packed(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* packed, size_t first, size_t rows, size_t width, size_t threat_width,
    size_t physical_offset, size_t shared_offset, int has_shared) {
    if (sfnn2_threat_validate_packed(ctx,packed,first,rows,width,threat_width,physical_offset,shared_offset,has_shared)) return -1;
    int blocks = 0;
    if (block_count_1d(rows*threat_width,256,&blocks,"SFNN2 packed Threat clip")) return -1;
    sfnn2_threat_clip_kernel<<<blocks,256,0,ctx->stream>>>(packed->ptr + physical_offset,
        has_shared ? packed->ptr + shared_offset : nullptr,first,rows,threat_width);
    return check_kernel_launch("SFNN2 packed Threat clip");
}
