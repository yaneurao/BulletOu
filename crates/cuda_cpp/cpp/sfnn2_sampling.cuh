/* Sampling kernels adapted from tatara.
MIT License

Copyright (c) 2026 SH11235

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

*/
namespace ft_sampling {
__device__ float warp_sum(float x) {
    for (int d = 16; d; d /= 2) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}

template<class T>
__device__ void norm(const T* stm, const T* nstm, float* norms, unsigned batch, unsigned rows) {
    const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= batch) return;
    float sum = 0;
    for (unsigned c = threadIdx.x % 32; c < rows; c += 32) {
        const auto j = static_cast<size_t>(i) * rows + c;
        float a = stm[j], b = nstm[j];
        sum += a * a + b * b;
    }
    sum = warp_sum(sum);
    if (threadIdx.x % 32 == 0) norms[i] = sqrtf(sum);
}

__device__ unsigned long long mix(unsigned long long x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ float probability(float norm, float scale) {
    return fminf(1.f, fmaxf(.05f, norm * scale));
}
}

extern "C" __global__ void ft_sampling_norm(
    const void* stm, unsigned long long, const void* nstm, unsigned long long,
    float* norms, unsigned long long, unsigned batch, unsigned rows, unsigned fp16) {
    ft_sampling::norm(static_cast<const float*>(stm), static_cast<const float*>(nstm), norms, batch, rows);
}

// The search bisects the bit pattern of the scale, `LEVELS` halvings per launch: block `n - 1`
// evaluates node `n` of the binary tree of candidate midpoints. Record `pass` of `state` holds the
// interval the launch started from and the expected count at each node.
namespace ft_sampling {
constexpr unsigned LEVELS = 7;
constexpr unsigned NODES = 1U << LEVELS;
constexpr unsigned RECORD = NODES + 2;

// Positive float bit patterns are ordered, including across widely separated exponents.
__device__ void interval(const unsigned* state, unsigned pass, float target, unsigned& lo, unsigned& hi) {
    lo = 0;
    hi = 0x7f7fffff;
    if (pass == 0) return;
    const unsigned* record = state + (pass - 1) * RECORD;
    lo = record[0];
    hi = record[1];
    for (unsigned node = 1; node < NODES;) {
        const unsigned mid = lo + (hi - lo) / 2;
        const bool below = __uint_as_float(record[2 + node]) < target;
        if (below) lo = mid; else hi = mid;
        node = 2 * node + below;
    }
}
}

extern "C" __global__ void ft_sampling_search(
    const float* norms, unsigned long long, unsigned* state, unsigned long long,
    unsigned batch, float ratio, unsigned pass) {
    __shared__ float sums[32];
    const unsigned node = blockIdx.x + 1;
    if (node >= ft_sampling::NODES) return;
    unsigned lo, hi;
    ft_sampling::interval(state, pass, ratio * batch, lo, hi);
    unsigned* record = state + pass * ft_sampling::RECORD;
    const unsigned t = threadIdx.x;
    if (node == 1 && t == 0) {
        record[0] = lo;
        record[1] = hi;
    }
    for (int bit = 30 - __clz(node); bit >= 0; --bit) {
        const unsigned mid = lo + (hi - lo) / 2;
        if (node >> bit & 1U) lo = mid; else hi = mid;
    }
    const float scale = __uint_as_float(lo + (hi - lo) / 2);
    float sum = 0;
    // Expose independent loads without a bounds check between terms.
    // Preserve each thread's sum order: rounding here can change the draw.
    constexpr unsigned chunk = 16;
    unsigned i = t;
    for (; i < batch && batch - i > (chunk - 1) * blockDim.x; i += chunk * blockDim.x) {
        #pragma unroll
        for (unsigned j = 0; j < chunk; ++j)
            sum += ft_sampling::probability(norms[i + j * blockDim.x], scale);
    }
    for (; i < batch; i += blockDim.x)
        sum += ft_sampling::probability(norms[i], scale);
    sum = ft_sampling::warp_sum(sum);
    if (t % 32 == 0) sums[t / 32] = sum;
    __syncthreads();
    if (t < 32) {
        sum = ft_sampling::warp_sum(t < blockDim.x / 32 ? sums[t] : 0.f);
        if (!t) record[2 + node] = __float_as_uint(sum);
    }
}

extern "C" __global__ void ft_sampling_draw(
    float* norms, unsigned long long, const int* counts, unsigned long long,
    int* selected, unsigned long long, const unsigned* state, unsigned long long,
    unsigned batch, float ratio, unsigned long long seed, unsigned long long step, unsigned passes) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch) return;
    unsigned lo, hi;
    ft_sampling::interval(state, passes, ratio * batch, lo, hi);
    const auto key = ft_sampling::mix(seed ^ ft_sampling::mix(step));
    const float p = ft_sampling::probability(norms[i], __uint_as_float(hi));
    const auto bits = ft_sampling::mix(key + i + 0x9e3779b97f4a7c15ULL);
    // The draw has 24 bits, so the correction uses the probability it actually realizes.
    const auto threshold = static_cast<unsigned>(ceilf(p * 0x1p24f));
    const bool keep = static_cast<unsigned>(bits >> 40) < threshold;
    if (selected) selected[i] = keep ? counts[i] : 0;
    norms[i] = keep ? 0x1p24f / threshold : 0.f;
}


// Preserve the full bias gradient before quantization and sampling.  The weight
// gradients use the same scaled-half rounding as the normal all_optim path.
// One warp per position, with the same lane order as ft_sampling::norm.
// The bias always uses both original gradients, even on dropped positions.
__global__ void bulletou_sample_norm_bias(const float* a, const float* b, float* bias,
    float* norms, unsigned batch, unsigned width) {
    const unsigned sample = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (sample >= batch) return;
    float sum = 0.0f;
    for (unsigned c = threadIdx.x % 32; c < width; c += 32) {
        const unsigned i = sample * width + c;
        const float x = a[i], y = b[i];
        sum += x * x + y * y;
        atomicAdd(bias + c, x);
        atomicAdd(bias + c, y);
    }
    sum = ft_sampling::warp_sum(sum);
    if (threadIdx.x % 32 == 0) norms[sample] = sqrtf(sum);
}


__device__ __forceinline__ float ft_pre_value(const float* storage, size_t i, bool bytes) {
    return bytes ? reinterpret_cast<const unsigned char*>(storage)[i] / 256.f : storage[i];
}

// Share the derivative between norm, retained-row and full-batch passes.
__device__ __forceinline__ float2 ft_pre_derivative(const float* src, unsigned i, unsigned half, float g, bool bytes) {
    constexpr float cap = 255.f/256.f;
    const float x = ft_pre_value(src,i,bytes), y = ft_pre_value(src,i+half,bytes);
    // Bytes decode exactly into [0, cap]. Only the differentiated input
    // needs the strict interior test; its partner is already clamped.
    if (bytes) return make_float2(x > 0.f && x < cap ? g*y : 0.f,
                                  y > 0.f && y < cap ? g*x : 0.f);
    if (!isfinite(x) || !isfinite(y)) return make_float2(NAN,NAN);
    return make_float2((x > 0.f && x < cap) ? g*fminf(cap,fmaxf(0.f,y)) : 0.f,
                       (y > 0.f && y < cap) ? g*fminf(cap,fmaxf(0.f,x)) : 0.f);
}

// Each warp processes one position. Defer the second half of each lane's sum
// so the norm uses the same addition order as ft_sampling::norm.
template<unsigned Width, bool HalfGrad, bool SkipFp32, bool Bytes, bool DeferHalf = false, bool InlineGx = false>
__global__ void sampled_activation_norm(const float* first, const float* second, const float* upstream,
    float* a, float* b, float* bias, float* norms, unsigned batch, unsigned long long* counts, bool split_bias, bool paired = false, unsigned stacks = 0, bool scatter = false) {
    const unsigned sample = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (sample >= batch) return;
    constexpr unsigned Half = Width/2;
    const unsigned lane = threadIdx.x % 32;
    if (split_bias) bias += (sample % 32) * Width;
    // Each thread keeps its own second-half terms until the first-half
    // reduction is complete. Interleaving by lane avoids bank conflicts and
    // limits register pressure without changing the norm's summation order.
    constexpr bool Shared = HalfGrad && SkipFp32 && !DeferHalf;
    __shared__ float partial[Shared ? Half/32 : 1][Shared ? 128 : 1];
    float tail[Shared ? 1 : Half/32];
    float sum = 0.f;
    float delta[InlineGx ? 16 : 1];
    unsigned bucket = 0;
    if constexpr (InlineGx) {
        bucket = static_cast<unsigned>(upstream[sample]) - 1;
        #pragma unroll
        for (unsigned j=0; j<16; ++j) delta[j] = upstream[batch+16*sample+j];
    }
    #pragma unroll (InlineGx ? 2 : Shared ? 4 : Half/32)
    for (unsigned k=0;k<Half/32;++k) {
        const unsigned c = k*32+lane;
        const unsigned i = sample*Width+c;
        float dx[2], dy[2];
        #pragma unroll
        for (unsigned p=0;p<2;++p) {
            const float* src = p ? second : first;
            float* dst = p ? b : a;
            float g = 0.f;
            if constexpr (InlineGx) {
                // Same order and FMA contraction as sfnn2_l1_input_grad_tiled.
                if (bucket < stacks) {
                    #pragma unroll
                    for (unsigned j=0; j<16; ++j)
                        g += delta[j]*upstream[17*batch+(bucket*16+j)*Width+c+p*Half];
                }
            } else g = upstream[i+p*Half];
            const float2 d = ft_pre_derivative(src,i,Half,g,Bytes);
            dx[p] = d.x;
            dy[p] = d.y;
            atomicAdd(bias+c,dx[p]);
            atomicAdd(bias+c+Half,dy[p]);
            if constexpr (HalfGrad) {
                const float scale = 16384.f * batch;
                const __half hx = sfnn_scaled_half_gradient(dx[p],scale,counts);
                const __half hy = sfnn_scaled_half_gradient(dy[p],scale,counts);
                dx[p] = __half2float(hx) / scale;
                dy[p] = __half2float(hy) / scale;
                if constexpr (SkipFp32 && !DeferHalf) {
                    if constexpr (InlineGx) {
                        if (scatter) {
                            dst[i] = dx[p];
                            dst[i+Half] = dy[p];
                            continue;
                        }
                    }
                    // Two half rows fit in one float row. Group 64 columns across
                    // both views so the inverse gather reuses a narrow cache slice.
                    const unsigned j = paired ? ((c/64)*(2*batch)+2*sample+p)*64+c%64 : i;
                    auto* row = reinterpret_cast<__half*>(paired ? a : dst);
                    row[j] = hx;
                    row[j+ (paired ? 2*batch*Half : Half)] = hy;
                }
            }
            if constexpr (!SkipFp32) {
                dst[i]=dx[p];
                dst[i+Half]=dy[p];
            }
        }
        sum += dx[0]*dx[0]+dx[1]*dx[1];
        const float term = dy[0]*dy[0]+dy[1]*dy[1];
        if constexpr (Shared) partial[k][threadIdx.x] = term;
        else tail[k] = term;
    }
    #pragma unroll
    for (unsigned k=0;k<Half/32;++k) {
        if constexpr (Shared) sum += partial[k][threadIdx.x];
        else sum += tail[k];
    }
    sum = ft_sampling::warp_sum(sum);
    if (!lane) norms[sample] = sqrtf(sum);
}
__global__ void sampled_merge_bias(float* bias, const float* partial, unsigned width) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    float sum = 0.f;
    #pragma unroll
    for (unsigned i=0; i<32; ++i) sum += partial[i*width+c];
    bias[c] += sum;
}

__global__ void bulletou_sample_prepare(float* a, float* b, float* bias, size_t batch,
    size_t width, int half_grad, unsigned long long* counts) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= batch * width) return;
    float x = a[i], y = b[i];
    atomicAdd(bias + i % width, x);
    atomicAdd(bias + i % width, y);
    if (half_grad) {
        float scale = 16384.0f * static_cast<float>(batch);
        a[i] = __half2float(sfnn_scaled_half_gradient(x, scale, counts)) / scale;
        b[i] = __half2float(sfnn_scaled_half_gradient(y, scale, counts)) / scale;
    }
}
// One block per position avoids per-element divisions and lets a whole
// block skip gradient traffic when the draw requires no rescaling.
__global__ void sampled_apply_rows(float4* a, float4* b, int* ia, int* ib,
    const float* factors, unsigned active, unsigned width4) {
    const unsigned sample = blockIdx.x;
    const float factor = factors[sample];
    if (factor == 1.f) return;
    if (factor == 0.f) {
        for (unsigned j = threadIdx.x; j < active; j += blockDim.x) {
            ia[sample * active + j] = -1;
            ib[sample * active + j] = -1;
        }
    }
    for (unsigned j = threadIdx.x; j < width4; j += blockDim.x) {
        const unsigned i = sample * width4 + j;
        if (factor == 0.f) {
            a[i] = b[i] = make_float4(0.f,0.f,0.f,0.f);
        } else {
            const float4 x = a[i], y = b[i];
            a[i] = make_float4(x.x*factor,x.y*factor,x.z*factor,x.w*factor);
            b[i] = make_float4(y.x*factor,y.y*factor,y.z*factor,y.w*factor);
        }
    }
}

__global__ void bulletou_sample_apply(float* a, float* b, int* ia, int* ib,
    const float* factors, size_t batch, size_t width, size_t active) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < batch * width) {
        float factor = factors[i / width];
        a[i] = factor == 0.0f ? 0.0f : a[i] * factor;
        b[i] = factor == 0.0f ? 0.0f : b[i] * factor;
    }
    if (i < batch * active && factors[i / active] == 0.0f) { ia[i] = -1; ib[i] = -1; }
}
// For low keep ratios, recompute only retained rows from the byte cache.
// Drop rejected positions before building either inverse index.
template<bool HalfGrad, bool Tiled = false>
__global__ void sampled_retained_rows(int* ia, int* ib, const float* factors, unsigned active,
    const float* first, const float* second, const float* upstream, float* a, float* b, unsigned width) {
    const unsigned sample = blockIdx.x;
    const float factor = factors[sample];
    if (factor == 0.f) {
        for (unsigned j=threadIdx.x; j<active; j+=blockDim.x)
            ia[sample*active+j] = ib[sample*active+j] = -1;
        return;
    }
    const unsigned half = width/2;
    for (unsigned c=threadIdx.x; c<half; c+=blockDim.x) {
        const unsigned i = sample*width+c;
        #pragma unroll
        for (unsigned p=0; p<2; ++p) {
            const float* src = p ? second : first;
            float* dst = p ? b : a;
            const float2 d = ft_pre_derivative(src,i,half,upstream[i+p*half],true);
            if constexpr (HalfGrad) {
                // Count clipping only in the norm pass. As in the direct packed
                // path, apply the sampling factor after unpacking in gather.
                const float scale = 16384.f * gridDim.x;
                auto* packed = reinterpret_cast<__half*>(dst);
                packed[i] = sfnn_scaled_half_gradient(d.x,scale);
                packed[i+half] = sfnn_scaled_half_gradient(d.y,scale);
            } else {
                // Keep consecutive columns of the same tile near each other
                // across positions. Each half contains complete tiles.
                const unsigned j = Tiled ? ((c/64)*gridDim.x + sample)*64 + c%64 : i;
                dst[j] = __fmul_rn(d.x,factor);
                dst[j+(Tiled ? half*gridDim.x : half)] = __fmul_rn(d.y,factor);
            }
        }
    }
}

__global__ void sample_mask_indices(int* a, int* b, const float* factors, unsigned active) {
    const unsigned sample = blockIdx.x;
    if (factors[sample] != 0.f) return;
    for (unsigned j=threadIdx.x; j<active; j+=blockDim.x)
        a[sample*active+j] = b[sample*active+j] = -1;
}

__global__ void sample_pair_indices(const int* a, const int* b, const float* factors,
    int* indices, float* paired_factors, unsigned active) {
    const unsigned sample = blockIdx.x;
    const float factor = factors[sample];
    if (threadIdx.x < 2) paired_factors[2*sample+threadIdx.x] = factor;
    for (unsigned i = threadIdx.x; i < active; i += blockDim.x) {
        indices[2*sample*active+i] = factor ? a[sample*active+i] : -1;
        indices[(2*sample+1)*active+i] = factor ? b[sample*active+i] : -1;
    }
}

// The dense backward pass has already materialized W^T g for each position.
// Use its norm directly, before applying the FT activation derivative.
__global__ void sampled_l1_norm(const float* gx, float* norms, unsigned width) {
    const unsigned sample = blockIdx.x;
    const unsigned lane = threadIdx.x % 32;
    float sum = 0.f;
    for (unsigned i=threadIdx.x; i<width; i+=blockDim.x) {
        const float x = gx[sample*width+i];
        sum += x*x;
    }
    __shared__ float partial[8];
    sum = ft_sampling::warp_sum(sum);
    if (!lane) partial[threadIdx.x/32] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        sum = ft_sampling::warp_sum(lane < 8 ? partial[lane] : 0.f);
        if (!lane) norms[sample] = sqrtf(sum);
    }
}

// Tiled FP32 rows include the importance correction before gather.
// Other layouts defer it to gather/apply. Bias is always corrected here.
template<bool Packed, bool Paired, bool Tiled = false>
__global__ void sampled_l1_retained(const float* first, const float* second, const float* gx,
    float* a, float* b, float* bias, const float* factors, unsigned width, bool bytes,
    bool split_bias, bool half_grad, unsigned long long* counts) {
    const unsigned sample = blockIdx.x, half_width = width/2;
    const float factor = factors[sample];
    if (factor == 0.f) return;
    if (split_bias) bias += (sample % 32)*width;
    const float scale = 16384.f*gridDim.x;
    for (unsigned c=threadIdx.x; c<half_width; c+=blockDim.x) {
        const unsigned i = sample*width+c;
        float2 db = {};
        #pragma unroll
        for (unsigned side=0;side<2;++side) {
            const float* src = side ? second : first;
            float* dst = side ? b : a;
            float2 d = ft_pre_derivative(src,i,half_width,gx[i+side*half_width],bytes);
            db.x += d.x;
            db.y += d.y;
            if (half_grad) {
                const __half x = sfnn_scaled_half_gradient(d.x,scale,counts);
                const __half y = sfnn_scaled_half_gradient(d.y,scale,counts);
                if constexpr (Packed) {
                    const unsigned j = Paired ? ((c/64)*(2*gridDim.x)+2*sample+side)*64+c%64 : i;
                    auto* row = reinterpret_cast<__half*>(Paired ? a : dst);
                    row[j] = x;
                    row[j+(Paired ? 2*gridDim.x*half_width : half_width)] = y;
                } else d = make_float2(__half2float(x)/scale,__half2float(y)/scale);
            }
            if constexpr (Tiled) {
                // Match sampled_retained_rows: contiguous rows of 64 columns.
                // Preserve FP32 rounding before the existing reduction.
                const unsigned j = ((c/64)*gridDim.x + sample)*64 + c%64;
                dst[j] = __fmul_rn(d.x,factor);
                dst[j+half_width*gridDim.x] = __fmul_rn(d.y,factor);
            } else if constexpr (!Packed) {
                dst[i] = d.x;
                dst[i+half_width] = d.y;
            }
        }
        atomicAdd(bias+c,db.x*factor);
        atomicAdd(bias+c+half_width,db.y*factor);
    }
}

// When an open update window switches to scatter or public gradients,
// materialize only missing physical rows. Earlier batches must survive.
__global__ void sfnn2_prepare_second_view(float4*, int*, const int*, unsigned, unsigned, unsigned, unsigned);
extern "C" int bulletou_sfnn2_materialize_window(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* gradients, BulletOuCudaCppI32Buffer* active_rows,
    size_t pieces, size_t ek, size_t width, size_t tw) {
    const size_t rows = pieces + 216720 + ek;
    if (!ctx || !pieces || pieces > 783280 || ek > 783280-pieces || !tw || tw > width ||
        width > 4096 || width%4 || tw%4 || set_context_device(ctx) ||
        validate_i32_buffer(ctx,active_rows,rows,"window active rows") ||
        validate_buffer(ctx,gradients,(pieces+ek)*width+216720*tw,"window gradients")) return -1;
    sfnn2_prepare_second_view<<<(rows+7)/8,256,0,ctx->stream>>>(
        reinterpret_cast<float4*>(gradients->ptr),active_rows->ptr,nullptr,rows,pieces,width/4,tw/4);
    return check_kernel_launch("materialize FT window");
}

int gather_sampled_ft(BulletOuCudaCppContext*, const int*, float*, float*, const float*,
    size_t, size_t, size_t, size_t, size_t, size_t, bool, bool, int*, bool, int2* = nullptr, bool merge_active = false);

int sfnn2_draw_ft(BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* factors,
    BulletOuCudaCppI32Buffer* state, size_t batch, float ratio, unsigned long long seed,
    unsigned long long step) {
    for (unsigned pass=0; pass<4; ++pass) {
        ft_sampling_search<<<127,256,0,ctx->stream>>>(factors->ptr,0,reinterpret_cast<unsigned*>(state->ptr),0,batch,ratio,pass);
        if (check_kernel_launch("sampling search")) return -1;
    }
    ft_sampling_draw<<<(batch+255)/256,256,0,ctx->stream>>>(factors->ptr,0,nullptr,0,nullptr,0,
        reinterpret_cast<unsigned*>(state->ptr),0,batch,ratio,seed,step,4);
    return check_kernel_launch("sampling draw");
}

extern "C" int bulletou_sfnn2_sample_ft_gradients(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* a, BulletOuCudaCppF32Buffer* b, BulletOuCudaCppF32Buffer* bias,
    BulletOuCudaCppF32Buffer* factors, BulletOuCudaCppI32Buffer* state,
    BulletOuCudaCppI32Buffer* ia, BulletOuCudaCppI32Buffer* ib,
    size_t batch, size_t width, size_t active, float ratio, unsigned long long seed,
    unsigned long long step, int half_grad, BulletOuCudaCppF32Buffer* first,
    BulletOuCudaCppF32Buffer* second, BulletOuCudaCppF32Buffer* upstream,
    BulletOuCudaCppF32Buffer* gradients, size_t pieces, size_t tw, size_t ek, int* gathered, int bytes,
    BulletOuCudaCppI32Buffer* active_rows, int accumulate, int from_l1, int reuse_dirty, int deferred_stacks) {
    if (!ctx || !batch || !width || !active || ratio < .05f || ratio >= 1.0f ||
        (half_grad != 0 && half_grad != 1) || set_context_device(ctx))
        return fail_message("invalid FT sampling parameters");
    if (validate_buffer(ctx,a,batch*width,"sampling first gradient") ||
        validate_buffer(ctx,b,batch*width,"sampling second gradient") ||
        validate_buffer(ctx,bias,width,"sampling bias") || validate_buffer(ctx,factors,batch,"sampling factors") ||
        validate_i32_buffer(ctx,state,4*130,"sampling search state") ||
        validate_i32_buffer(ctx,ia,batch*active,"sampling first indices") ||
        validate_i32_buffer(ctx,ib,batch*active,"sampling second indices")) return -1;
    if (gathered) *gathered = 0;
    const size_t rows = pieces+216720+ek;
    bool gather = gradients && gathered && pieces && pieces<=783280 && ek<=783280-pieces &&
        width<=4096 && width%4==0 && tw && tw<=width && tw%4==0 && active<=256 && batch<=65536;
    const bool pack_half = half_grad && first && (batch & (batch-1))==0;
    bool paired = gather && pack_half && batch >= 32768 && active*4+2 <= width &&
        width%128 == 0 && !(bytes && ratio <= 0.25f) &&
        !std::getenv("BULLETOU_FT_GATHER_REFERENCE") && !std::getenv("BULLETOU_FT_SEPARATE_VIEWS");
    if (gather) {
        if (validate_buffer(ctx,gradients,(pieces+ek)*width+216720*tw,"sampled FT gradients")) return -1;
        if (ctx->sfnn_inverse_positions_len < (paired ? 2 : 1)*batch*active || ctx->sfnn_inverse_counts_len < rows) {
            size_t available=0,total=0;
            const auto status = cudaMemGetInfo(&available,&total);
            if (status != cudaSuccess) return fail("sampled FT workspace memory query",status);
            if (available < (2*batch*active+4*rows)*sizeof(int)+512ULL*1024*1024) paired=false;
            if (available < (batch*active+4*rows)*sizeof(int)+512ULL*1024*1024) gather=false;
        }
        if (gather && ensure_sfnn_inverse_index_scratch(ctx,rows,(paired ? 2 : 1)*batch*active,(rows+1023)/1024)) return -1;
    }
    // Both gather layouts overwrite active rows. Scatter needs a full
    // clear if the memory check above disabled gather.
    if (reuse_dirty && (!active_rows || !gradients ||
        validate_buffer(ctx,gradients,1,"FT gradient fallback")))
        return fail_message("invalid FT gradient fallback");
    if (reuse_dirty && !gather && accumulate) {
        if (bulletou_sfnn2_materialize_window(ctx,gradients,active_rows,pieces,ek,width,tw)) return -1;
    } else if (reuse_dirty && !gather) {
        const auto err = cudaMemsetAsync(gradients->ptr, 0, gradients->len*sizeof(float), ctx->stream);
        if (err != cudaSuccess) return fail("clear FT gradients before scatter fallback",err);
    }
    if (deferred_stacks && (deferred_stacks < 0 || deferred_stacks > 64 || !pack_half ||
        from_l1 || !bytes || ratio <= .25f || 17*batch+16*deferred_stacks*width > batch*width))
        return fail_message("invalid packed L1 gradient factors");
    const bool defer_half = !from_l1 && gather && pack_half && bytes && ratio <= 0.25f;
    const bool defer_fp32 = !from_l1 && gather && first && bytes && !half_grad && ratio <= 0.5f;
    if (half_grad && prepare_sfnn_ft_half_gradients(ctx, 0)) return -1;
    int blocks = 0;
    if (block_count_1d(batch*width,256,&blocks,"sampling prepare")) return -1;
    if (from_l1 && (!first || width%4)) return fail_message("L1 sampling requires FT activations");
    if (first) {
        if (batch > 65536 ||
            validate_buffer(ctx,first,batch*width,"sampling activation first") ||
            validate_buffer(ctx,second,batch*width,"sampling activation second") ||
            validate_buffer(ctx,upstream,batch*width,"sampling upstream")) return -1;
        // The inverse index is rebuilt by gather after the bias reduction on this stream.
        const bool split_bias = gather && batch >= 4096 && ctx->sfnn_inverse_positions_len >= 32*width;
        float* partial = split_bias ? reinterpret_cast<float*>(ctx->sfnn_inverse_positions) : bias->ptr;
        if (split_bias) {
            const auto status = cudaMemsetAsync(partial, 0, 32*width*sizeof(float), ctx->stream);
            if (status != cudaSuccess) return fail("clear sampled bias", status);
        }
        const auto run = [&](auto size, auto format) {
            constexpr unsigned W = decltype(size)::value;
            constexpr bool Bytes = decltype(format)::value;
            if (deferred_stacks)
                sampled_activation_norm<W,true,true,true,false,true><<<(batch+3)/4,128,0,ctx->stream>>>(first->ptr,second->ptr,
                    upstream->ptr,a->ptr,b->ptr,partial,factors->ptr,batch,ctx->sfnn_ft_half_grad_clipped,split_bias,paired,deferred_stacks,!gather);
            else if (defer_half)
                sampled_activation_norm<W,true,true,true,true><<<(batch+3)/4,128,0,ctx->stream>>>(first->ptr,second->ptr,
                    upstream->ptr,a->ptr,b->ptr,partial,factors->ptr,static_cast<unsigned>(batch),ctx->sfnn_ft_half_grad_clipped,split_bias);
            else if (pack_half && gather)
                sampled_activation_norm<W,true,true,Bytes><<<(batch+3)/4,128,0,ctx->stream>>>(first->ptr,second->ptr,
                    upstream->ptr,a->ptr,b->ptr,partial,factors->ptr,static_cast<unsigned>(batch),ctx->sfnn_ft_half_grad_clipped,split_bias,paired);
            else if (half_grad)
                sampled_activation_norm<W,true,false,Bytes><<<(batch+3)/4,128,0,ctx->stream>>>(first->ptr,second->ptr,
                    upstream->ptr,a->ptr,b->ptr,partial,factors->ptr,static_cast<unsigned>(batch),ctx->sfnn_ft_half_grad_clipped,split_bias);
            else if (defer_fp32)
                sampled_activation_norm<W,false,true,true><<<(batch+3)/4,128,0,ctx->stream>>>(first->ptr,second->ptr,
                    upstream->ptr,a->ptr,b->ptr,partial,factors->ptr,static_cast<unsigned>(batch),nullptr,split_bias);
            else
                sampled_activation_norm<W,false,false,Bytes><<<(batch+3)/4,128,0,ctx->stream>>>(first->ptr,second->ptr,
                    upstream->ptr,a->ptr,b->ptr,partial,factors->ptr,static_cast<unsigned>(batch),nullptr,split_bias);
        };
        const auto launch = [&](auto size) {
            if (bytes) run(size, std::true_type{}); else run(size, std::false_type{});
        };
        if (from_l1) {
            // Mode 2 already drew factors before materializing retained L1 gradients.
            if (from_l1 == 1) sampled_l1_norm<<<batch,256,0,ctx->stream>>>(upstream->ptr,factors->ptr,width);
        }
        else switch (width) {
            case 1024: launch(std::integral_constant<unsigned,1024>{}); break;
            case 1536: launch(std::integral_constant<unsigned,1536>{}); break;
            case 2048: launch(std::integral_constant<unsigned,2048>{}); break;
            case 2304: launch(std::integral_constant<unsigned,2304>{}); break;
            default: return fail_message("unsupported fused sampling width");
        }
        if (split_bias && !from_l1) {
            if (check_kernel_launch("sampling partial bias")) return -1;
            sampled_merge_bias<<<(width+127)/128,128,0,ctx->stream>>>(bias->ptr,partial,static_cast<unsigned>(width));
        }
    } else if (!half_grad && width <= 4096 && batch <= 65536 && !std::getenv("BULLETOU_SAMPLE_NORM_REFERENCE")) {
        bulletou_sample_norm_bias<<<(batch+7)/8,256,0,ctx->stream>>>(a->ptr,b->ptr,bias->ptr,
            factors->ptr,static_cast<unsigned>(batch),static_cast<unsigned>(width));
    } else {
        bulletou_sample_prepare<<<blocks,256,0,ctx->stream>>>(a->ptr,b->ptr,bias->ptr,batch,width,half_grad,
            half_grad ? ctx->sfnn_ft_half_grad_clipped : nullptr);
        if (check_kernel_launch("sampling prepare")) return -1;
        ft_sampling_norm<<<(batch+7)/8,256,0,ctx->stream>>>(a->ptr,0,b->ptr,0,factors->ptr,0,batch,width,0);
    }
    if (check_kernel_launch("sampling norm")) return -1;
    if (from_l1 != 2 && sfnn2_draw_ft(ctx,factors,state,batch,ratio,seed,step)) return -1;
    const bool tiled = (defer_fp32 || (from_l1 && gather && !half_grad)) &&
        batch >= 32768 && width%128 == 0 && !std::getenv("BULLETOU_FT_ROW_MAJOR");
    if (from_l1) {
        const bool split = gather && batch >= 4096 && ctx->sfnn_inverse_positions_len >= 32*width;
        float* partial = split ? reinterpret_cast<float*>(ctx->sfnn_inverse_positions) : bias->ptr;
        // Each lane differentiates a pair of FT columns. Use a wider block
        // on large tiled batches, without adding idle lanes on narrow FTs.
        const unsigned threads = (paired || tiled) && width >= 1024 ? 512 : 256;
        const auto launch = [&](auto packed, auto both, auto tile) {
            sampled_l1_retained<decltype(packed)::value,decltype(both)::value,decltype(tile)::value><<<batch,threads,0,ctx->stream>>>(
                first->ptr,second->ptr,upstream->ptr,a->ptr,b->ptr,partial,factors->ptr,width,bytes,split,half_grad,
                ctx->sfnn_ft_half_grad_clipped);
        };
        if (paired) launch(std::true_type{},std::true_type{},std::false_type{});
        else if (gather && pack_half) launch(std::true_type{},std::false_type{},std::false_type{});
        else if (tiled) launch(std::false_type{},std::false_type{},std::true_type{});
        else launch(std::false_type{},std::false_type{},std::false_type{});
        if (check_kernel_launch("L1 sampled FT backward")) return -1;
        if (split) sampled_merge_bias<<<(width+127)/128,128,0,ctx->stream>>>(bias->ptr,partial,width);
    }
    if (gather) {
        if (active_rows && validate_i32_buffer(ctx,active_rows,pieces+216720+ek,"sampled FT active rows")) return -1;
        int* rows = active_rows ? active_rows->ptr : nullptr;
        if (paired) {
            // b is free until the next batch. Reuse its indices as int2
            // (half2 offset, scaled factor) entries after building the inverse index.
            auto* indices = reinterpret_cast<int*>(b->ptr);
            float* paired_factors = b->ptr+4*batch*active;
            sample_pair_indices<<<batch,128,0,ctx->stream>>>(ia->ptr,ib->ptr,factors->ptr,
                indices,paired_factors,active);
            if (check_kernel_launch("pair sampled FT indices") ||
                gather_sampled_ft(ctx,indices,a->ptr,gradients->ptr,paired_factors,batch,active,width,tw,pieces,ek,
                    true,!accumulate,rows,true,reinterpret_cast<int2*>(indices),reuse_dirty && accumulate)) return -1;
            *gathered = 2; // Paired: all active rows were written in one pass.
            return ok();
        }
        if (defer_half)
            sampled_retained_rows<true><<<batch,256,0,ctx->stream>>>(ia->ptr,ib->ptr,factors->ptr,active,
                first->ptr,second->ptr,upstream->ptr,a->ptr,b->ptr,width);
        else if (defer_fp32 && tiled)
            sampled_retained_rows<false,true><<<batch,256,0,ctx->stream>>>(ia->ptr,ib->ptr,factors->ptr,active,
                first->ptr,second->ptr,upstream->ptr,a->ptr,b->ptr,width);
        else if (defer_fp32)
            sampled_retained_rows<false><<<batch,256,0,ctx->stream>>>(ia->ptr,ib->ptr,factors->ptr,active,
                first->ptr,second->ptr,upstream->ptr,a->ptr,b->ptr,width);
        else
            sample_mask_indices<<<batch,128,0,ctx->stream>>>(ia->ptr,ib->ptr,factors->ptr,active);
        const float* scale = (defer_fp32 || tiled) ? nullptr : factors->ptr;
        if (check_kernel_launch("mask sampled rows")) return -1;
        if (gather_sampled_ft(ctx,ia->ptr,a->ptr,gradients->ptr,scale,batch,active,width,tw,pieces,ek,pack_half,!accumulate,rows,tiled,nullptr,reuse_dirty && accumulate) ||
            gather_sampled_ft(ctx,ib->ptr,b->ptr,gradients->ptr,scale,batch,active,width,tw,pieces,ek,pack_half,false,rows,tiled,nullptr,reuse_dirty)) return -1;
        *gathered = 1;
        return ok();
    }
    if (first && active <= 4096) {
        sampled_apply_rows<<<static_cast<unsigned>(batch),128,0,ctx->stream>>>(
            reinterpret_cast<float4*>(a->ptr),reinterpret_cast<float4*>(b->ptr),
            ia->ptr,ib->ptr,factors->ptr,static_cast<unsigned>(active),static_cast<unsigned>(width/4));
        return check_kernel_launch("sampling row apply");
    }
    if (block_count_1d(batch*std::max(width,active),256,&blocks,"sampling apply")) return -1;
    bulletou_sample_apply<<<blocks,256,0,ctx->stream>>>(a->ptr,b->ptr,ia->ptr,ib->ptr,factors->ptr,batch,width,active);
    return check_kernel_launch("sampling apply");
}
