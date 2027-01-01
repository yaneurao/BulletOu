// Correctness-first SFNN2 dense forward/backward for one input batch.
// This is not connected to the production trainer.
#pragma once

// SFNN2 training only needs this scalar for reporting; gradients are already
// computed per sample. Reduce in parallel rather than serializing a batch.
__global__ void sfnn2_loss_sum_kernel(const float* samples, float* sum_out, float* mean_out, size_t batch) {
    __shared__ float partial[256];
    float sum = 0.0f;
    for (size_t i = threadIdx.x; i < batch; i += blockDim.x) sum += samples[i];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned offset = 128; offset; offset >>= 1) {
        if (threadIdx.x < offset) partial[threadIdx.x] += partial[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) { sum_out[0] = partial[0]; mean_out[0] = partial[0] / static_cast<float>(batch); }
}

extern "C" int bulletou_sfnn2_loss_sum(BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* samples,
    BulletOuCudaCppF32Buffer* sum, BulletOuCudaCppF32Buffer* mean, size_t batch) {
    if (!ctx || !batch || validate_buffer(ctx,samples,batch,"SFNNv20 loss samples") ||
        validate_buffer(ctx,sum,1,"SFNNv20 loss sum") || validate_buffer(ctx,mean,1,"SFNNv20 loss mean") ||
        set_context_device(ctx)) return -1;
    sfnn2_loss_sum_kernel<<<1,256,0,ctx->stream>>>(samples->ptr,sum->ptr,mean->ptr,batch);
    return check_kernel_launch("SFNNv20 loss sum");
}

__device__ __forceinline__ float sfnn2_c(float x) { return fminf(127.0f/128.0f, fmaxf(0.0f, x)); }
__device__ __forceinline__ float sfnn2_s(float x) { return fminf(127.0f/128.0f, x*x); }
__device__ __forceinline__ int sfnn2_qweight(float x, float scale) {
    return __float2int_rn(fminf(127.0f,fmaxf(-127.0f,x*scale)));
}
__device__ __forceinline__ float sfnn2_weight(float x, float scale, int qat) {
    return qat == 2 ? nearbyintf(x*scale)/scale : qat ? static_cast<float>(sfnn2_qweight(x,scale))/scale : x;
}
__device__ __forceinline__ float sfnn2_fake_act(float x) { return floorf(x*128.0f + 1e-5f)/128.0f; }
__device__ __forceinline__ float sfnn2_fake_clip(float x) { return fminf(127.0f/128.0f, fmaxf(0.0f, sfnn2_fake_act(x))); }
__device__ __forceinline__ int sfnn2_qbias(float x, double scale) {
    const double q=fmin(2147483647.0,fmax(-2147483647.0,static_cast<double>(x)*scale));
    return static_cast<int>(__double2ll_rn(q));
}

// Every lane updates the same shared-L1 parameter at each loop iteration.
// Reduce a complete warp before its atomic update. Partial/divergent warps
// retain the original per-lane path so no inactive lane participates.
__device__ __forceinline__ void sfnn2_shared_atomic_add(float* address, float value) {
    const unsigned mask = __activemask();
    if (mask == 0xffffffffu) {
        for (int offset = 16; offset > 0; offset >>= 1)
            value += __shfl_down_sync(mask, value, offset);
        if ((threadIdx.x & 31) == 0) atomicAdd(address, value);
    } else {
        atomicAdd(address, value);
    }
}

// Lanes with the same bucket update the same residual-L1 parameter. Group
// only those lanes; distinct buckets must never share a reduction. On older
// architectures retain the original per-lane atomic path.
__device__ __forceinline__ void sfnn2_bucket_atomic_add(float* address, float value, unsigned peers) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if ((peers & (peers - 1u)) != 0) {
        float sum = 0.0f;
        for (unsigned remaining = peers; remaining; remaining &= remaining - 1u)
            sum += __shfl_sync(peers, value, __ffs(remaining) - 1);
        if ((threadIdx.x & 31) == __ffs(peers) - 1) atomicAdd(address, sum);
        return;
    }
#endif
    atomicAdd(address, value);
}

// The packed training buffer stores exact multiples of 1/128. Preserve
// invalid inputs in the FP32 fallback and the tiled gradient path.
__device__ __forceinline__ float sfnn2_input_value(const float* x, size_t i, bool byte_rows) {
    if (!byte_rows) return x[i];
    const unsigned v = reinterpret_cast<const unsigned char*>(x)[i];
    return v <= 127 ? v/128.f : NAN;
}

// Accumulate QAT L1 products in groups of four. The integer result is
// identical to sequential FP32 if every partial sum fits in 24 significant
// bits. Otherwise leave a sentinel for the ordinary floating point path.
__global__ void sfnn2_l1_dot_rows(const float* x, const int* buckets, const int* weights,
    const float* bias, float* cache, unsigned batch, unsigned inputs, unsigned stacks, unsigned stride, bool byte_rows) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned sample = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (sample >= batch) return;
    const unsigned b = buckets[sample];
    if (b >= stacks) return;
    float* out = cache + sample * stride;
    int accum[16] = {};
    unsigned bad = 0, total = 0;
    for (unsigned j = lane; j < inputs/4; j += 32) {
        unsigned packed = 0;
        if (byte_rows) {
            packed = reinterpret_cast<const unsigned*>(x)[sample*(inputs/4)+j];
            bad |= packed & 0x80808080u;
            total += dense_qat_dp4a(static_cast<int>(packed),0x01010101,0);
        } else {
            const float4 v = reinterpret_cast<const float4*>(x + sample * inputs)[j];
            const float vals[4] = {v.x,v.y,v.z,v.w};
            #pragma unroll
            for (int k=0;k<4;++k) {
                const int a = __float2int_rn(vals[k]*128.f);
                bad |= static_cast<unsigned>(a)>127 || vals[k] != a/128.f;
                total += static_cast<unsigned>(a);
                packed |= static_cast<unsigned>(a) << (8*k);
            }
        }
        #pragma unroll
        for (unsigned u=0;u<16;++u) {
            const int w = weights[(b*16+u)*(inputs/4)+j];
            bad |= __vcmpeq4(w,0x80808080u);
            accum[u] = dense_qat_dp4a(w,static_cast<int>(packed),accum[u]);
        }
    }
    for (int d=16;d;d>>=1) total += __shfl_down_sync(0xffffffff,total,d);
    const float qbias = nearbyintf(bias[b*16+(lane%16)]*16384.f);
    const unsigned bound = __shfl_sync(0xffffffff,total,0)*127u;
    if (__any_sync(0xffffffff, bad || !(fabsf(qbias) <= 16777216.f - static_cast<float>(bound)))) {
        if (!lane) out[0] = NAN;
        return;
    }
    #pragma unroll
    for (unsigned u=0;u<16;++u) {
        int sum = accum[u];
        #pragma unroll
        for (int d=16;d;d>>=1) sum += __shfl_down_sync(0xffffffff,sum,d);
        if (!lane) out[u] = (sum + nearbyintf(bias[b*16+u]*16384.f))/16384.f;
    }
}

// Transpose each group of 32 L2 units once per batch, rounding exactly
// as in the fake-quantized reference (no int8 clamp).
__global__ void sfnn2_prepare_l2_columns(const float* w2, float* columns) {
    __shared__ float tile[32][33];
    const unsigned x = threadIdx.x % 32, y = threadIdx.x / 32;
    const unsigned offset = blockIdx.x * 1024;
    #pragma unroll
    for (unsigned i=y; i<32; i+=8)
        tile[i][x] = sfnn2_weight(w2[offset+i*32+x],64.f,2);
    __syncthreads();
    #pragma unroll
    for (unsigned i=y; i<32; i+=8)
        columns[offset+i*32+x] = tile[x][i];
}

// Each warp consumes one cached QAT L1 row. Keep the FP32 L2 accumulation
// order. The head can use a parallel sum only when every partial sum is
// exact at scale 16384. A nonfinite cache marker requests the serial path.
template<int H2>
__global__ void sfnn2_qat_forward_columns(const int* buckets, const float* w2, const float* b2,
    const float* w3, const float* b3, float* output, float* cache, unsigned batch, unsigned stacks) {
    constexpr unsigned mask = 0xffffffffu, stride = 49 + 3*H2;
    const unsigned lane = threadIdx.x & 31;
    const unsigned sample = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (sample >= batch) return;
    const unsigned b = buckets[sample];
    float* c = cache + sample*stride;
    if (!lane) c[stride-1] = NAN;
    if (b >= stacks || !isfinite(c[0])) return;
    const float h = c[lane%16];
    const float a = sfnn2_fake_clip(lane < 16 ? h*h : h);
    c[16+lane] = a;
    const float* head = w3 + b*(32+2*H2);
    // At most 160 products, each bounded by 512*127 in integer units.
    const auto product = [&](unsigned j, float activation) {
        const float q = nearbyintf(head[j]*128.f);
        return fabsf(q) <= 512.f ? (q/128.f)*activation : NAN;
    };
    float sum = product(lane,a);
    #pragma unroll
    for (unsigned base=0; base<H2; base+=32) {
        const unsigned i = base+lane;
        float v = nearbyintf(b2[b*H2+i]*8192.f)/8192.f;
        const float* weights = w2 + (b*H2+base)*32;
        #pragma unroll
        for (unsigned j=0; j<32; ++j)
            v += weights[j*32+lane]*__shfl_sync(mask,a,j);
        if (__any_sync(mask,!isfinite(v))) return;
        const float square = sfnn2_fake_clip(v*v), linear = sfnn2_fake_clip(v);
        c[48+i] = v;
        c[48+H2+i] = square;
        c[48+2*H2+i] = linear;
        sum += product(32+i,square);
        sum += product(32+H2+i,linear);
    }
    #pragma unroll
    for (int d=16; d; d>>=1) sum += __shfl_down_sync(mask,sum,d);
    if (!lane) {
        const float bias = nearbyintf(b3[b]*16384.f);
        if (!(fabsf(bias) <= 16777216.f - (32+2*H2)*512*127) || !isfinite(sum)) return;
        float y = bias/16384.f + sum;
        y += c[14] - c[15];
        const double raw = nearbyint(static_cast<double>(y)*32768.0);
        y = static_cast<float>(trunc(raw*9600.0/32768.0)/9600.0);
        output[sample] = c[stride-1] = y;
    }
}

// Tiled weight and input gradients only need the cached d1 and d2.
// Each lane owns one of the 32 L1 activation columns, and broadcasts
// its L2 derivative in unit order to preserve the serial FP32 dot product.
template<int H2>
__global__ void sfnn2_backward_columns(const int* buckets, const float* w2, const float* w3,
    const float* upstream, float* output, float* gx, float* gb1, float* gb2, float* gb3,
    float* cache, size_t batch, size_t inputs, size_t stacks, int qat) {
    constexpr unsigned mask = 0xffffffffu;
    const unsigned lane = threadIdx.x & 31;
    const size_t sample = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (sample >= batch) return;
    const size_t b = static_cast<size_t>(buckets[sample]);
    constexpr size_t stride = 49 + 3*H2;
    float* c = cache + sample*stride;
    const float y = b < stacks ? c[stride-1] : NAN;
    if (!lane) output[sample] = y;
    if (!isfinite(y)) {
        for (size_t j = lane; j < inputs; j += 32) gx[sample*inputs+j] = 0.f;
        return;
    }
    const float g = upstream[sample];
    if (!lane) atomicAdd(gb3+b,g);
    const float* head = w3 + b*(32+2*H2);
    float da = g*sfnn2_weight(head[lane],128.f,qat);
    #pragma unroll
    for (unsigned base=0; base<H2; base+=32) {
        const unsigned i = base+lane;
        const float v = c[48+i];
        const float d = g * (((qat == 2 ? sfnn2_fake_act(v*v)<=127.f/128.f : v*v<127.f/128.f)
            ? 2.f*v*sfnn2_weight(head[32+i],128.f,qat) : 0.f)
            + ((qat == 2 ? sfnn2_fake_act(v)>=0.f && sfnn2_fake_act(v)<=127.f/128.f : v>0.f && v<127.f/128.f)
            ? sfnn2_weight(head[32+H2+i],128.f,qat) : 0.f));
        c[48+i] = d;
        atomicAdd(gb2+b*H2+i,d);
        #pragma unroll
        for (unsigned j=0; j<32; ++j) {
            const float weight = sfnn2_weight(w2[(b*H2+base+j)*32+lane],64.f,qat);
            da += __shfl_sync(mask,d,j)*weight;
        }
    }
    const float linear = __shfl_down_sync(mask,da,16);
    if (lane < 16) {
        const float v = c[lane];
        const float d = ((qat == 2 ? sfnn2_fake_act(v*v)<=127.f/128.f : v*v<127.f/128.f) ? 2.f*v*da : 0.f)
            + ((qat == 2 ? sfnn2_fake_act(v)>=0.f && sfnn2_fake_act(v)<=127.f/128.f : v>0.f && v<127.f/128.f) ? linear : 0.f)
            + (lane==14 ? g : lane==15 ? -g : 0.f);
        c[lane] = d;
        atomicAdd(gb1+b*16+lane,d);
    }
}

template<int H2>
__global__ void sfnn2_dense_reference_kernel(
    const float* x, const int* buckets, const float* w1, const float* b1,
    const float* w2, const float* b2, const float* w3, const float* b3,
    const float* upstream, float* output, float* gx, float* gw1, float* gb1,
    float* gw2, float* gb2, float* gw3, float* gb3,
    size_t batch, size_t inputs, size_t stacks, int qat,
    const float* shared_w, const float* shared_b, float* gshared_w, float* gshared_b, float* cache, const signed char* quant_w1, int transposed, bool tiled_l1, bool tiled_gx, bool reuse_input, bool tiled_l2, bool tiled_l3, bool dot_rows, bool byte_rows) {
    const size_t sample = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (sample >= batch) return;
    constexpr size_t cache_stride = 49 + 3*H2;
    if (qat == 2 && dot_rows && isfinite(cache[sample*cache_stride+cache_stride-1])) return;
    if (cache && !upstream) cache[sample*cache_stride+cache_stride-1] = NAN;
    const int bucket = buckets[sample];
    if (bucket < 0 || static_cast<size_t>(bucket) >= stacks) {
        output[sample] = NAN;
        if (gx) for (size_t j = 0; j < inputs; ++j) gx[sample*inputs+j] = 0.0f;
        return;
    }
    const size_t b = static_cast<size_t>(bucket);
    float h1[16], a1[32], h2[H2], a2[2*H2], d1[16], da1[32], d2[H2];
    int q1[16], q2[H2], qa1[32], qa2[2*H2];
    if (cache && upstream) {
        const float* c = cache + sample*cache_stride;
        output[sample] = c[cache_stride-1];
        if (!isfinite(c[cache_stride-1])) {
            for (size_t j = 0; j < inputs; ++j) gx[sample*inputs+j] = 0.0f;
            return;
        }
        for (size_t i = 0; i < 16; ++i) h1[i] = c[i];
        for (size_t i = 0; i < 32; ++i) a1[i] = c[16+i];
        for (size_t i = 0; i < H2; ++i) h2[i] = c[48+i];
        for (size_t i = 0; i < 2*H2; ++i) a2[i] = c[48+H2+i];
    } else {
        if (dot_rows && (qat == 0 || isfinite(cache[sample*cache_stride]))) {
            #pragma unroll
            for (unsigned u=0;u<16;++u) {
                const float v = cache[sample*cache_stride+u];
                h1[u] = v;
                if (qat == 0) {
                    if (!isfinite(v)) { output[sample]=NAN; return; }
                    a1[u] = sfnn2_s(v);
                    a1[16+u] = sfnn2_c(v);
                } else if (qat == 1) {
                    // dot_rows rejects sums beyond exact FP32 integer range.
                    // Recover the exact fixed-point value before either shift.
                    const int64_t sum = __float2int_rn(v * 16384.f);
                    q1[u] = static_cast<int>(sum);
                    qa1[u] = static_cast<int>(min(int64_t{127}, (sum * sum) >> 21));
                    qa1[16+u] = min(127, max(0, q1[u] >> 7));
                    a1[u] = qa1[u] / 128.f;
                    a1[16+u] = qa1[16+u] / 128.f;
                } else {
                    a1[u] = sfnn2_fake_clip(v*v);
                    a1[16+u] = sfnn2_fake_clip(v);
                }
            }
        } else if ((qat == 0 || qat == 2) && reuse_input) {
            #pragma unroll
            for (size_t i = 0; i < 16; ++i)
                h1[i] = qat == 2 ? nearbyintf((b1[b*16+i] + (shared_b ? shared_b[i] : 0.0f))*16384.0f)/16384.0f : b1[b*16+i] + (shared_b ? shared_b[i] : 0.0f);
            for (size_t j = 0; j < inputs; ++j) {
                const float input = sfnn2_input_value(x,transposed ? j*batch+sample : sample*inputs+j,byte_rows);
                #pragma unroll
                for (size_t i = 0; i < 16; ++i) {
                    const size_t index=(b*16+i)*inputs+j;
                    const int q = quant_w1 ? quant_w1[index] : -128;
                    const float w = qat == 0 ? w1[index] + (shared_w ? shared_w[i*inputs+j] : 0.0f) : q == -128 ? sfnn2_weight(w1[index] + (shared_w ? shared_w[i*inputs+j] : 0.0f),128.0f,2) : q/128.0f;
                    h1[i] += w * input;
                }
            }
            #pragma unroll
            for (size_t i = 0; i < 16; ++i) {
                const float v = h1[i];
                if (!isfinite(v)) { output[sample]=NAN; return; }
                a1[i] = qat == 2 ? sfnn2_fake_clip(v*v) : sfnn2_s(v); a1[16+i] = qat == 2 ? sfnn2_fake_clip(v) : sfnn2_c(v);
            }
        } else for (size_t i = 0; i < 16; ++i) {
            float v = b1[b*16+i] + (shared_b ? shared_b[i] : 0.0f);
            if (qat == 2) {
                v = nearbyintf(v*16384.0f)/16384.0f;
                for (size_t j=0;j<inputs;++j) {
                    const size_t index=(b*16+i)*inputs+j;
                    const int q = quant_w1 ? quant_w1[index] : -128;
                    const float w = q == -128 ? sfnn2_weight(w1[index] + (shared_w ? shared_w[i*inputs+j] : 0.0f),128.0f,2) : q/128.0f;
                    v += w*sfnn2_input_value(x,transposed ? j*batch+sample : sample*inputs+j,byte_rows);
                }
                if (!isfinite(v)) { output[sample]=NAN; return; }
                a1[i] = sfnn2_fake_clip(v*v); a1[16+i] = sfnn2_fake_clip(v);
            } else if (qat) {
                int64_t sum=sfnn2_qbias(v,16384.0);
                for (size_t j=0;j<inputs;++j) sum += (quant_w1 ? static_cast<int>(quant_w1[(b*16+i)*inputs+j]) : sfnn2_qweight(w1[(b*16+i)*inputs+j] + (shared_w ? shared_w[i*inputs+j] : 0.0f),128.0f)) * __float2int_rn(sfnn2_input_value(x,transposed ? j*batch+sample : sample*inputs+j,byte_rows)*128.0f);
                if (sum<INT_MIN || sum>INT_MAX) {output[sample]=NAN;return;}
                q1[i]=static_cast<int>(sum); v=static_cast<float>(sum)/16384.0f;
                qa1[i]=static_cast<int>(min(int64_t{127},(sum*sum)>>21)); qa1[16+i]=min(127,max(0,q1[i]>>7));
                a1[i]=qa1[i]/128.0f; a1[16+i]=qa1[16+i]/128.0f;
            } else {
                for (size_t j = 0; j < inputs; ++j) v += (w1[(b*16+i)*inputs+j] + (shared_w ? shared_w[i*inputs+j] : 0.0f)) * sfnn2_input_value(x,transposed ? j*batch+sample : sample*inputs+j,byte_rows);
                if (!isfinite(v)) { output[sample]=NAN; return; }
                a1[i] = sfnn2_s(v); a1[16+i] = sfnn2_c(v);
            }
            h1[i] = v;
        }
        for (size_t i = 0; i < H2; ++i) {
            float v = b2[b*H2+i];
            if (qat == 2) {
                v = nearbyintf(v*8192.0f)/8192.0f;
                for (size_t j=0;j<32;++j) v += sfnn2_weight(w2[(b*H2+i)*32+j],64.0f,2)*a1[j];
                if (!isfinite(v)) { output[sample]=NAN; return; }
                a2[i] = sfnn2_fake_clip(v*v); a2[H2+i] = sfnn2_fake_clip(v);
            } else if (qat) {
                int64_t sum=sfnn2_qbias(v,8192.0);
                for (size_t j=0;j<32;++j) sum += sfnn2_qweight(w2[(b*H2+i)*32+j],64.0f)*qa1[j];
                if (sum<INT_MIN || sum>INT_MAX) {output[sample]=NAN;return;}
                q2[i]=static_cast<int>(sum); v=static_cast<float>(sum)/8192.0f;
                qa2[i]=static_cast<int>(min(int64_t{127},(sum*sum)>>19)); qa2[H2+i]=min(127,max(0,q2[i]>>6));
                a2[i]=qa2[i]/128.0f; a2[H2+i]=qa2[H2+i]/128.0f;
            } else {
                for (size_t j = 0; j < 32; ++j) v += w2[(b*H2+i)*32+j] * a1[j];
                a2[i] = sfnn2_s(v); a2[H2+i] = sfnn2_c(v);
            }
            h2[i] = v;
        }
        float y;
        if (qat == 2) {
            y = nearbyintf(b3[b]*16384.0f)/16384.0f;
            for (size_t j=0;j<32;++j) y += sfnn2_weight(w3[b*(32+2*H2)+j],128.0f,2)*a1[j];
            for (size_t j=0;j<2*H2;++j) y += sfnn2_weight(w3[b*(32+2*H2)+32+j],128.0f,2)*a2[j];
            y += h1[14] - h1[15];
            if (!isfinite(y)) { output[sample]=NAN; return; }
            const double raw = nearbyint(static_cast<double>(y) * 32768.0);
            y = static_cast<float>(trunc(raw * 9600.0 / 32768.0) / 9600.0);
        } else if (qat) {
            int64_t sum=static_cast<int64_t>(sfnn2_qbias(b3[b],16384.0))+q1[14]-q1[15];
            for (size_t j=0;j<32;++j) sum += sfnn2_qweight(w3[b*(32+2*H2)+j],128.0f)*qa1[j];
            for (size_t j=0;j<2*H2;++j) sum += sfnn2_qweight(w3[b*(32+2*H2)+32+j],128.0f)*qa2[j];
            if (sum<INT_MIN || sum>INT_MAX) {output[sample]=NAN;return;}
            y=static_cast<float>(sum)/16384.0f;
        } else {
            y = b3[b] + h1[14] - h1[15];
            for (size_t j = 0; j < 32; ++j) y += w3[b*(32+2*H2)+j] * a1[j];
            for (size_t j = 0; j < 2*H2; ++j) y += w3[b*(32+2*H2)+32+j] * a2[j];
        }
        output[sample] = y;
        if (cache && !upstream) {
            float* c = cache + sample*cache_stride;
            for (size_t i = 0; i < 16; ++i) c[i] = h1[i];
            for (size_t i = 0; i < 32; ++i) c[16+i] = a1[i];
            for (size_t i = 0; i < H2; ++i) c[48+i] = h2[i];
            for (size_t i = 0; i < 2*H2; ++i) c[48+H2+i] = a2[i];
            c[cache_stride-1] = y;
        }
    }
    if (!upstream) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned bucket_peers = __match_any_sync(__activemask(), bucket);
#else
    const unsigned bucket_peers = 0;
#endif
    const float g = upstream[sample];
    sfnn2_bucket_atomic_add(gb3+b, g, bucket_peers);
    for (size_t j = 0; j < 32; ++j) { if (!tiled_l3) sfnn2_bucket_atomic_add(gw3+b*(32+2*H2)+j, g*a1[j], bucket_peers); da1[j] = g*sfnn2_weight(w3[b*(32+2*H2)+j],128.0f,qat); }
    if (!tiled_l3) for (size_t j = 0; j < 2*H2; ++j) sfnn2_bucket_atomic_add(gw3+b*(32+2*H2)+32+j, g*a2[j], bucket_peers);
    for (size_t i = 0; i < H2; ++i) {
        const float v = h2[i];
        d2[i] = g * (((qat == 2 ? sfnn2_fake_act(v*v)<=127.0f/128.0f : v*v<127.0f/128.0f) ? 2.0f*v*sfnn2_weight(w3[b*(32+2*H2)+32+i],128.0f,qat) : 0.0f)
                    + ((qat == 2 ? sfnn2_fake_act(v)>=0.0f && sfnn2_fake_act(v)<=127.0f/128.0f : v>0.0f && v<127.0f/128.0f) ? sfnn2_weight(w3[b*(32+2*H2)+32+H2+i],128.0f,qat) : 0.0f));
        // h2 has already been copied into thread-local storage; the cached
        // preactivations are no longer needed after backward starts.
        if (tiled_l2) cache[sample*cache_stride+48+i] = d2[i];
        sfnn2_bucket_atomic_add(gb2+b*H2+i, d2[i], bucket_peers);
        for (size_t j = 0; j < 32; ++j) {
            if (!tiled_l2) sfnn2_bucket_atomic_add(gw2+(b*H2+i)*32+j, d2[i]*a1[j], bucket_peers);
            da1[j] += d2[i]*sfnn2_weight(w2[(b*H2+i)*32+j],64.0f,qat);
        }
    }
    for (size_t i = 0; i < 16; ++i) {
        const float v = h1[i];
        d1[i] = ((qat == 2 ? sfnn2_fake_act(v*v)<=127.0f/128.0f : v*v<127.0f/128.0f) ? 2.0f*v*da1[i] : 0.0f)
              + ((qat == 2 ? sfnn2_fake_act(v)>=0.0f && sfnn2_fake_act(v)<=127.0f/128.0f : v>0.0f && v<127.0f/128.0f) ? da1[16+i] : 0.0f)
              + (i==14 ? g : i==15 ? -g : 0.0f);
        sfnn2_bucket_atomic_add(gb1+b*16+i, d1[i], bucket_peers);
        if (gshared_b) sfnn2_shared_atomic_add(gshared_b+i, d1[i]);
        if (tiled_l1) cache[sample*cache_stride+i] = d1[i];
        else for (size_t j = 0; j < inputs; ++j) {
            const float grad=d1[i]*sfnn2_input_value(x,transposed ? j*batch+sample : sample*inputs+j,byte_rows);
            sfnn2_bucket_atomic_add(gw1+(b*16+i)*inputs+j, grad, bucket_peers);
            if (gshared_w) sfnn2_shared_atomic_add(gshared_w+i*inputs+j, grad);
        }
    }
    if (!tiled_gx) for (size_t j = 0; j < inputs; ++j) {
        float v = 0.0f;
        for (size_t i = 0; i < 16; ++i) {
            const size_t index=(b*16+i)*inputs+j;
            const int q = quant_w1 ? quant_w1[index] : -128;
            v += d1[i]*((quant_w1 && (qat != 2 || q != -128)) ? q/128.0f : sfnn2_weight(w1[index] + (shared_w ? shared_w[i*inputs+j] : 0.0f),128.0f,qat));
        }
        gx[sample*inputs+j] = v;
    }
}

// Bucket-local reduction of d2 * a1. The preceding backward kernel reuses
// the h2 cache slots for d2; the a1 slots and validity marker remain intact.
// Reduce L3 weight gradients by bucket using cached activations. The L1
// and L2 activation slots are not overwritten by the dense backward pass.
template<int PARTS>
__global__ void sfnn2_l3_grad_tiled(const float* cache, const float* upstream,
    const int* offsets, const int* positions, float* gw, size_t h2, size_t cache_stride) {
    const size_t bucket = blockIdx.y, col = static_cast<size_t>(blockIdx.x)*128+threadIdx.x;
    const size_t columns = 32+2*h2;
    if (col >= columns) return;
    int start = offsets[bucket], end = offsets[bucket+1];
    const int chunk = ((end-start+PARTS*32-1)/(PARTS*32))*32;
    start += static_cast<int>(blockIdx.z)*chunk;
    if (start >= end) return;
    end = min(end,start+chunk);
    float sum = 0.0f;
    for (int p = start; p < end; ++p) {
        const size_t sample = static_cast<size_t>(positions[p]);
        const float* c = cache + sample*cache_stride;
        if (isfinite(c[cache_stride-1])) {
            const float activation = col < 32 ? c[16+col] : c[48+h2+col-32];
            sum += upstream[sample]*activation;
        }
    }
    atomicAdd(gw+bucket*columns+col,sum);
}

template<int PARTS>
__global__ void sfnn2_l2_grad_tiled(const float* cache, const int* offsets, const int* positions,
    float* gw, size_t h2, size_t cache_stride) {
    __shared__ float xs[32][33], ds[32][17];
    __shared__ int samples[32];
    const unsigned tid = threadIdx.x, unit = tid / 32, col = tid % 32;
    const size_t bucket = blockIdx.y, output = static_cast<size_t>(blockIdx.x) * 16 + unit;
    int start = offsets[bucket], end = offsets[bucket+1];
    const int chunk = ((end - start + PARTS*32 - 1) / (PARTS*32)) * 32;
    start += static_cast<int>(blockIdx.z) * chunk;
    if (start >= end) return;
    end = min(end, start + chunk);
    float sum = 0.0f;
    for (int p = start; p < end; p += 32) {
        if (tid < 32) samples[tid] = p + static_cast<int>(tid) < end ? positions[p+tid] : -1;
        __syncthreads();
        #pragma unroll
        for (unsigned k = tid; k < 1024; k += 512) {
            const unsigned column = k / 32, slot = k % 32;
            const int sample = samples[slot];
            xs[slot][column] = sample >= 0 && isfinite(cache[static_cast<size_t>(sample)*cache_stride+cache_stride-1])
                ? cache[static_cast<size_t>(sample)*cache_stride+16+column] : 0.0f;
        }
        const unsigned slot = tid / 16, u = tid % 16;
        const int sample = samples[slot];
        const size_t idx = static_cast<size_t>(blockIdx.x)*16 + u;
        ds[slot][u] = sample >= 0 && idx < h2 && isfinite(cache[static_cast<size_t>(sample)*cache_stride+cache_stride-1])
            ? cache[static_cast<size_t>(sample)*cache_stride+48+idx] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (unsigned s = 0; s < 32; ++s) sum += ds[s][unit] * xs[s][col];
        __syncthreads();
    }
    if (output < h2) atomicAdd(gw + (bucket*h2+output)*32+col, sum);
}


// FP32 L1: reuse each tile of weights across 16 positions from the same
// bucket. Each lane owns four sums and walks the original input order.
__global__ void sfnn2_l1_float_rows(const float* x, const float* weights, const float* bias,
    const int* offsets, const int* positions, const int* tiles, float* cache, unsigned width, unsigned stride) {
    const int bucket = tiles[2*blockIdx.x];
    if (bucket < 0) return;
    const unsigned start = tiles[2*blockIdx.x+1], end = offsets[bucket+1];
    const unsigned t = threadIdx.x, unit = t%16, row = t/16;
    __shared__ float xs[16][33], ws[16][33];
    float sum[4];
    #pragma unroll
    for (int i=0;i<4;++i) sum[i] = bias[bucket*16+unit]+0.f;
    const unsigned col = t%32;
    for (unsigned base=0; base<width; base+=32) {
        #pragma unroll
        for (unsigned r=t/32; r<16; r+=2) {
            const unsigned j = base+col;
            xs[r][col] = start+r < end ? x[positions[start+r]*width+j] : 0.f;
            ws[r][col] = weights[(bucket*16+r)*width+j]+0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int j=0;j<32;++j) {
            #pragma unroll
            for (int i=0;i<4;++i) sum[i] += ws[unit][j]*xs[row+4*i][j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i=0;i<4;++i) {
        const unsigned pos = start+row+4*i;
        if (pos < end) cache[positions[pos]*stride+unit] = sum[i];
    }
}

// Each block computes 16 positions x 128 input channels. Each thread
// reuses its 16 L1 weights across eight positions in the same bucket.
// Dense and FT backward share a single draw. Its factors live in the
// packed runner, never in context scratch reused by the next inverse index.
struct Sfnn2L1Draw {
    BulletOuCudaCppF32Buffer* factors;
    BulletOuCudaCppI32Buffer* state;
    BulletOuCudaCppF32Buffer* scratch;
    unsigned long long seed, step;
    float keep;
    int selected;
    int defer_gx, deferred_stacks;
};
int sfnn2_draw_ft(BulletOuCudaCppContext*, BulletOuCudaCppF32Buffer*, BulletOuCudaCppI32Buffer*,
    size_t, float, unsigned long long, unsigned long long);

__device__ __forceinline__ float sfnn2_gx_weight(const float* w, const signed char* q, unsigned i) {
    if (!q) return w[i];
    return q[i] == -128 ? sfnn2_weight(w[i],128.f,2) : q[i]/128.f;
}

// Pass the compact factors of W^T g to the activation kernel in the
// existing gx allocation. Each sample keeps its original position.
// Layout: batch bucket tags, batch x 16 deltas, stacks x 16 x inputs.
__global__ void sfnn2_pack_gx(const float* weights, const signed char* quant,
    const float* cache, const int* buckets, float* gx, unsigned batch,
    unsigned inputs, unsigned stacks, unsigned cache_stride) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 16 * batch) {
        const unsigned sample = i / 16;
        const float* row = cache + sample * cache_stride;
        if (!(i % 16)) {
            const unsigned bucket = buckets[sample];
            gx[sample] = bucket < stacks && isfinite(row[cache_stride-1]) ? float(bucket+1) : 0.f;
        }
        gx[batch+i] = row[i%16];
    }
    if (i < stacks * 16 * inputs)
        gx[17*batch+i] = sfnn2_gx_weight(weights,quant,i);
}

// The squared input gradient norm is g^T (W W^T) g. Only the upper triangle
// is read, so double the off-diagonal entries here once per bucket.
__global__ void sfnn2_l1_gram(const float* w, const signed char* q, float* gram, unsigned width,
    const int* offsets) {
    const unsigned bucket = blockIdx.y;
    // Scores only read buckets present in this batch. Pair upper-triangle
    // rows r and 15-r: their lengths sum to 17, with no idle blocks.
    if (offsets[bucket] == offsets[bucket+1]) return;
    const unsigned r = blockIdx.x / 17, i0 = blockIdx.x % 17;
    const unsigned row = r + i0 < 16 ? r : 15-r;
    const unsigned col = r + i0 < 16 ? r+i0 : i0-1;
    const unsigned k = bucket*256 + row*16 + col;
    const unsigned a = (bucket*16+row)*width, b = (bucket*16+col)*width;
    float sum = 0.f;
    for (unsigned i=threadIdx.x; i<width; i+=128)
        sum += sfnn2_gx_weight(w,q,a+i)*sfnn2_gx_weight(w,q,b+i);
    for (int d=16; d; d/=2) sum += __shfl_down_sync(0xffffffffu,sum,d);
    __shared__ float partial[4];
    if (!(threadIdx.x%32)) partial[threadIdx.x/32] = sum;
    __syncthreads();
    if (!threadIdx.x) gram[k] = ((partial[0]+partial[1])+(partial[2]+partial[3]))*(row==col ? 1.f : 2.f);
}

// A warp computes one upper-triangle entry. With no escape bytes and
// sum(abs(x*y)) <= 2^24, every intermediate of the float tree is exact
// in units of 1/16384. Otherwise reproduce its four warps in order.
__global__ void sfnn2_l1_gram_i8(const float* w, const signed char* q, float* gram,
    unsigned width, const int* offsets) {
    const unsigned bucket = blockIdx.y;
    if (offsets[bucket] == offsets[bucket+1]) return;
    const unsigned lane = threadIdx.x % 32;
    const unsigned pair = blockIdx.x * 8 + threadIdx.x / 32;
    const unsigned r = pair / 17, i0 = pair % 17;
    const unsigned row = r + i0 < 16 ? r : 15-r;
    const unsigned col = r + i0 < 16 ? r+i0 : i0-1;
    const unsigned a = (bucket*16+row)*width, b = (bucket*16+col)*width;
    int dot = 0, bound = 0;
    unsigned bad = 0;
    const int* x = reinterpret_cast<const int*>(q+a);
    const int* y = reinterpret_cast<const int*>(q+b);
    for (unsigned i=lane; i<width/4; i+=32) {
        const int u = x[i], v = y[i];
        const unsigned au = __vabs4(u), av = __vabs4(v);
        bad |= (au | av) & 0x80808080u;
        dot = dense_qat_dp4a(u,v,dot);
        bound = dense_qat_dp4a(au,av,bound);
    }
    for (int d=16; d; d/=2) {
        dot += __shfl_down_sync(0xffffffffu,dot,d);
        bound += __shfl_down_sync(0xffffffffu,bound,d);
    }
    float sum = dot / 16384.f;
    if (__any_sync(0xffffffffu,bad || (!lane && bound > (1 << 24)))) {
        float part[4] = {};
        #pragma unroll
        for (unsigned j=0; j<4; ++j) {
            for (unsigned i=lane+32*j; i<width; i+=128)
                part[j] += sfnn2_gx_weight(w,q,a+i)*sfnn2_gx_weight(w,q,b+i);
            for (int d=16; d; d/=2) part[j] += __shfl_down_sync(0xffffffffu,part[j],d);
        }
        sum = (part[0]+part[1])+(part[2]+part[3]);
    }
    if (!lane) gram[bucket*256+row*16+col] = sum*(row==col ? 1.f : 2.f);
}

__global__ void sfnn2_l1_scores(const float* cache, unsigned stride, const float* gram,
    const int* buckets, float* norms, unsigned batch, unsigned stacks) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= batch) return;
    const unsigned bucket = buckets[i];
    const float* g = cache+i*stride;
    if (bucket >= stacks || !isfinite(g[stride-1])) { norms[i] = 0.f; return; }
    const float* m = gram+bucket*256;
    float sum = 0.f;
    #pragma unroll
    for (unsigned u=0; u<16; ++u) {
        float dot = 0.f;
        #pragma unroll
        for (unsigned v=u; v<16; ++v) dot += m[u*16+v]*g[v];
        sum += dot*g[u];
    }
    norms[i] = sqrtf(fmaxf(sum,0.f));
}

// After all dense reductions have consumed the original list, compact each
// bucket in place. A full block reads its chunk before any lane writes back.
// Extra space of one tile per bucket makes the output intervals disjoint.
__global__ void sfnn2_kept_gx_tiles(const int* offsets, int* positions, int* tiles, const float* factors) {
    const unsigned b = blockIdx.x, first = offsets[b], end = offsets[b+1];
    const unsigned tid = threadIdx.x, warp = tid/32, lane = tid%32;
    __shared__ unsigned counts[9];
    unsigned out = first;
    for (unsigned start=first; start<end; start+=256) {
        const int id = start+tid < end ? positions[start+tid] : -1;
        const bool keep = id >= 0 && factors[id] != 0.f;
        const unsigned mask = __ballot_sync(0xffffffffu,keep);
        if (!lane) counts[warp+1] = __popc(mask);
        __syncthreads();
        if (!tid) {
            counts[0]=0;
            #pragma unroll
            for (unsigned w=1;w<=8;++w) counts[w] += counts[w-1];
        }
        __syncthreads();
        if (keep) positions[out+counts[warp]+__popc(mask & ((1u<<lane)-1))] = id;
        out += counts[8];
        __syncthreads();
    }
    if (out+tid < end && tid < 15) positions[out+tid] = -1;
    for (unsigned t=tid; first+16*t<out; t+=256) {
        const unsigned j = first/16+b+t;
        tiles[2*j] = b;
        tiles[2*j+1] = first+16*t;
    }
}

__global__ void sfnn2_l1_input_grad_tiled(const float* weights, const signed char* quant,
    const float* cache, const int* offsets, const int* positions, const int* tiles,
    float* gx, size_t inputs, size_t cache_stride) {
    __shared__ float ds[16][16];
    __shared__ int samples[16], valid[16];
    const int bucket = tiles[2*blockIdx.y];
    if (bucket < 0) return;
    const int start = tiles[2*blockIdx.y+1];
    const unsigned tid = threadIdx.x, slot = tid / 16, unit = tid % 16;
    const int sample = start + static_cast<int>(slot) < offsets[bucket+1] ? positions[start+slot] : -1;
    const bool ok = sample >= 0 && isfinite(cache[static_cast<size_t>(sample)*cache_stride+cache_stride-1]);
    if (!unit) { samples[slot] = sample; valid[slot] = ok; }
    ds[slot][unit] = ok ? cache[static_cast<size_t>(sample)*cache_stride+unit] : 0.0f;
    __syncthreads();
    const unsigned first = (tid / 128)*8;
    const size_t j = static_cast<size_t>(blockIdx.x)*128 + tid%128;
    if (j >= inputs || samples[first] < 0) return;
    float sums[8] = {};
    #pragma unroll
    for (unsigned i=0; i<16; ++i) {
        const size_t wi = (static_cast<size_t>(bucket)*16+i)*inputs+j;
        const float w = sfnn2_gx_weight(weights,quant,wi);
        #pragma unroll
        for (unsigned r=0; r<8; ++r) sums[r] += ds[first+r][i]*w;
    }
    #pragma unroll
    for (unsigned r=0; r<8; ++r) {
        const int dest = samples[first+r];
        if (dest >= 0) gx[static_cast<size_t>(dest)*inputs+j] = valid[first+r] ? sums[r] : 0.f;
    }
}

// The tiled kernel stores every cell (including zero for empty buckets)
// unless the bucket is split. Only split buckets need an atomic-add baseline.
constexpr int Sfnn2SplitThreshold = 64;
__global__ void sfnn2_clear_split_l1(float* gw, const int* offsets, unsigned stride4) {
    const unsigned b = blockIdx.y;
    if (offsets[b+1] - offsets[b] <= Sfnn2SplitThreshold) return;
    float4* row = reinterpret_cast<float4*>(gw) + b*stride4;
    for (unsigned i = blockIdx.x*blockDim.x + threadIdx.x; i < stride4; i += blockDim.x*gridDim.x)
        row[i] = make_float4(0.f,0.f,0.f,0.f);
}

// Matrix product for one bucket: all 16 units reuse a tile of inputs
// and positions. Four accumulators per thread reuse each input load.
// Read the position index directly to avoid a third barrier per tile.
// With Parts > 1, large buckets use multiple blocks and atomic-add their
// partial sums to the gradient buffer, which the caller has already cleared.
template<int Parts, bool SparseRows = false>
__global__ void sfnn2_l1_grad_tiled(const float* x, const float* cache,
    const int* offsets, const int* positions, float* gw, size_t batch, size_t inputs, size_t cache_stride, const float* rows, bool byte_rows) {
    constexpr int Units = 4, Tile = SparseRows ? 16 : 32, Cols = SparseRows ? 64 : 32;
    constexpr int Threads = 16*Cols/Units;
    static_assert(!SparseRows || Parts == 1);
    __shared__ float xs[Tile][Cols+1], ds[Tile][17];
    const unsigned tid = threadIdx.x, unit = tid / Cols, col = tid % Cols;
    const size_t bucket = blockIdx.y, j = static_cast<size_t>(blockIdx.x)*Cols + col;
    int start = offsets[bucket], end = offsets[bucket+1];
    if constexpr (SparseRows) {
        // Empty buckets need only a contiguous clear. Each block owns
        // 16*Cols elements, with no tail since inputs is a multiple of Cols.
        if (start == end) {
            auto* out = reinterpret_cast<float4*>(gw + bucket*16*inputs + blockIdx.x*16*Cols);
            out[tid] = make_float4(0.f,0.f,0.f,0.f);
            return;
        }
    }
    const bool split = Parts > 1 && end - start > Sfnn2SplitThreshold;
    if (split) {
        if (Parts == 2) {
            const int middle = start + ((end - start + 63) / 64) * 32;
            if (blockIdx.z == 0) end = middle; else start = middle;
        } else {
            const int chunk = ((end - start + Parts*32 - 1) / (Parts*32)) * 32;
            start += static_cast<int>(blockIdx.z) * chunk;
            if (start >= end) return;
            end = min(end, start + chunk);
        }
    } else if (Parts > 1 && blockIdx.z != 0) return;
    float sum[Units] = {};
    for (int p=start; p<end; p+=Tile) {
        #pragma unroll
        for (int k=tid; k<Tile*16; k+=Threads) {
            const int slot = k/16, u = k%16;
            const int sample = p+slot < end ? positions[p+slot] : -1;
            const size_t base = sample >= 0 ? static_cast<size_t>(sample)*cache_stride : 0;
            const bool valid = sample >= 0 && isfinite(cache[base+cache_stride-1]);
            ds[slot][u] = valid ? cache[base+u] : 0.f;
            #pragma unroll
            for (unsigned h=0; h<Cols/16; ++h) if (SparseRows || rows) {
                const unsigned c = u+16*h;
                const size_t input = blockIdx.x*Cols+c;
                xs[slot][c] = valid && (SparseRows || input < inputs) ? sfnn2_input_value(rows,static_cast<size_t>(sample)*inputs+input,byte_rows) : 0.f;
            }
        }
        // For transposed inputs, keep a warp on one feature across positions.
        if (!SparseRows && !rows) {
            #pragma unroll
            for (int k=tid; k<Tile*32; k+=Threads) {
                const int slot = k%Tile;
                const int sample = p+slot < end ? positions[p+slot] : -1;
                const size_t input = blockIdx.x*32+k/Tile;
                xs[slot][k/Tile] = sample >= 0 && input < inputs
                    && isfinite(cache[static_cast<size_t>(sample)*cache_stride+cache_stride-1])
                    ? x[input*batch+sample] : 0.f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (unsigned s=0; s<Tile; ++s) {
            const float v = xs[s][col];
            #pragma unroll
            for (unsigned h=0; h<Units; ++h) sum[h] += ds[s][unit+h*(16/Units)]*v;
        }
        __syncthreads();
    }
    if (SparseRows || j < inputs) {
        #pragma unroll
        for (unsigned h=0; h<Units; ++h) {
            float* target = gw + (bucket*16+unit+h*(16/Units))*inputs+j;
            if (split) atomicAdd(target, sum[h]); else *target = sum[h];
        }
    }
}

extern "C" int bulletou_sfnn2_dense_reference(
    BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* x, BulletOuCudaCppI32Buffer* buckets,
    BulletOuCudaCppF32Buffer* w1, BulletOuCudaCppF32Buffer* b1, BulletOuCudaCppF32Buffer* w2,
    BulletOuCudaCppF32Buffer* b2, BulletOuCudaCppF32Buffer* w3, BulletOuCudaCppF32Buffer* b3,
    BulletOuCudaCppF32Buffer* upstream, BulletOuCudaCppF32Buffer* output, BulletOuCudaCppF32Buffer* gx,
    BulletOuCudaCppF32Buffer* gw1, BulletOuCudaCppF32Buffer* gb1, BulletOuCudaCppF32Buffer* gw2,
    BulletOuCudaCppF32Buffer* gb2, BulletOuCudaCppF32Buffer* gw3, BulletOuCudaCppF32Buffer* gb3,
    size_t batch, size_t inputs, size_t stacks, int qat,
    BulletOuCudaCppF32Buffer* shared_w, BulletOuCudaCppF32Buffer* shared_b,
    BulletOuCudaCppF32Buffer* gshared_w, BulletOuCudaCppF32Buffer* gshared_b, BulletOuCudaCppF32Buffer* cache, BulletOuCudaCppF32Buffer* quant_w1, int transposed,
    BulletOuCudaCppF32Buffer* rows, int byte_rows, Sfnn2L1Draw* draw) {
    if (byte_rows && (!rows || rows != x || transposed || qat != 2))
        return fail_message("invalid packed QAT row layout");
    if (!ctx || !batch || batch > 16777216 || !inputs || inputs > 4096 || !stacks || stacks > 4096)
        return fail_message("invalid SFNNv20 reference shape");
    if (rows && validate_buffer(ctx,rows,batch*inputs,"SFNNv20 FT rows")) return -1;
    if (!b2 || (b2->len != stacks*32 && b2->len != stacks*64)) return fail_message("invalid SFNNv20 L2 width");
    const size_t h2 = b2->len / stacks;
    const size_t cache_stride = 49 + 3*h2;
    if (validate_buffer(ctx,x,batch*inputs,"SFNNv20 x") || validate_i32_buffer(ctx,buckets,batch,"SFNNv20 buckets") ||
        validate_buffer(ctx,w1,stacks*16*inputs,"SFNNv20 w1") || validate_buffer(ctx,b1,stacks*16,"SFNNv20 b1") ||
        validate_buffer(ctx,w2,stacks*32*h2,"SFNNv20 w2") || validate_buffer(ctx,b2,stacks*h2,"SFNNv20 b2") ||
        validate_buffer(ctx,w3,stacks*(32+2*h2),"SFNNv20 w3") || validate_buffer(ctx,b3,stacks,"SFNNv20 b3") ||
        validate_buffer(ctx,output,batch,"SFNNv20 output") || set_context_device(ctx)) return -1;
    if (cache && validate_buffer(ctx,cache,batch*cache_stride,"SFNNv20 dense cache")) return -1;
    if (quant_w1 && (!qat || validate_buffer(ctx,quant_w1,(stacks*16*inputs+3)/4,"SFNNv20 quantized L1"))) return -1;
    if (!!shared_w != !!shared_b || (shared_w && (validate_buffer(ctx,shared_w,16*inputs,"SFNNv20 shared w1") || validate_buffer(ctx,shared_b,16,"SFNNv20 shared b1")))) return -1;
    const bool tiled_l1 = upstream && cache && (qat == 0 || qat == 2) && (transposed || rows) && !shared_w && !gshared_w &&
        inputs >= 128 && batch >= 1024 && std::getenv("BULLETOU_SFNN2_L1_REFERENCE") == nullptr;
    const bool sparse_reset = tiled_l1 && batch < 128*stacks && gw1 && gw1->len == stacks*16*inputs;
    if (upstream) {
        if (validate_buffer(ctx,upstream,batch,"SFNNv20 upstream") || validate_buffer(ctx,gx,batch*inputs,"SFNNv20 gx") ||
            validate_buffer(ctx,gw1,stacks*16*inputs,"SFNNv20 gw1") || validate_buffer(ctx,gb1,stacks*16,"SFNNv20 gb1") ||
            validate_buffer(ctx,gw2,stacks*32*h2,"SFNNv20 gw2") || validate_buffer(ctx,gb2,stacks*h2,"SFNNv20 gb2") ||
            validate_buffer(ctx,gw3,stacks*(32+2*h2),"SFNNv20 gw3") || validate_buffer(ctx,gb3,stacks,"SFNNv20 gb3")) return -1;
        if (!sparse_reset && cudaMemsetAsync(gw1->ptr,0,gw1->len*sizeof(float),ctx->stream)!=cudaSuccess)
            return fail_message("SFNNv20 L1 gradient reset failed");
        for (auto* p : {gb1,gw2,gb2,gw3,gb3})
            if (cudaMemsetAsync(p->ptr,0,p->len*sizeof(float),ctx->stream)!=cudaSuccess) return fail_message("SFNNv20 gradient reset failed");
        if (shared_w && (validate_buffer(ctx,gshared_w,16*inputs,"SFNNv20 shared gw1") || validate_buffer(ctx,gshared_b,16,"SFNNv20 shared gb1") || cudaMemsetAsync(gshared_w->ptr,0,gshared_w->len*sizeof(float),ctx->stream)!=cudaSuccess || cudaMemsetAsync(gshared_b->ptr,0,gshared_b->len*sizeof(float),ctx->stream)!=cudaSuccess)) return -1;
    }
    int blocks=0;
    if (block_count_1d(batch,128,&blocks,"SFNNv20 dense reference")) return -1;
    const bool tiled_gx = tiled_l1 && (qat == 0 || quant_w1) && (batch+15)/16+stacks <= 65535 &&
        std::getenv("BULLETOU_SFNN2_GX_REFERENCE") == nullptr;
    const bool tiled_l2 = tiled_l1 && batch >= 16 * stacks &&
        std::getenv("BULLETOU_SFNN2_L2_REFERENCE") == nullptr;
    const bool tiled_l3 = tiled_l2 && std::getenv("BULLETOU_SFNN2_L3_REFERENCE") == nullptr;
    const bool float_rows = !upstream && !qat && rows && rows == x && !transposed && cache &&
        !shared_w && !shared_b && inputs%32 == 0 && batch <= 65536 && batch >= 1024;
    if (float_rows) {
        if (launch_sfnn_build_inverse_index(ctx,buckets->ptr,batch,1,stacks)) return -1;
        const size_t count = (batch+15)/16 + stacks;
        if (ensure_i32_scratch(&ctx->dense_qat_bucket_tiles,&ctx->dense_qat_bucket_tiles_len,2*count,"SFNNv20 FP32 tiles")) return -1;
        if (cudaMemsetAsync(ctx->dense_qat_bucket_tiles,0xff,2*count*sizeof(int),ctx->stream)!=cudaSuccess)
            return fail_message("SFNNv20 FP32 tile reset failed");
        dense_qat_make_bucket_tiles<<<1,1,0,ctx->stream>>>(ctx->sfnn_inverse_offsets,ctx->dense_qat_bucket_tiles,stacks);
        sfnn2_l1_float_rows<<<count,64,0,ctx->stream>>>(x->ptr,w1->ptr,b1->ptr,ctx->sfnn_inverse_offsets,
            ctx->sfnn_inverse_positions,ctx->dense_qat_bucket_tiles,cache->ptr,inputs,cache_stride);
        if (check_kernel_launch("SFNNv20 FP32 L1 rows")) return -1;
    }
    const bool dot_rows = !upstream && rows && cache && (qat == 2 || (qat == 1 && !transposed && rows == x)) && quant_w1 && !shared_w &&
        inputs % 128 == 0 && batch <= 65536 && stacks <= 4096;
    if (dot_rows) {
        sfnn2_l1_dot_rows<<<(batch+7)/8,256,0,ctx->stream>>>(rows->ptr,buckets->ptr,
            reinterpret_cast<const int*>(quant_w1->ptr),b1->ptr,cache->ptr,batch,inputs,stacks,cache_stride,byte_rows);
        if (check_kernel_launch("SFNNv20 QAT dot rows")) return -1;
    }
    if (dot_rows && qat == 2) {
        if (ensure_f32_scratch(&ctx->sfnn2_l2_columns,&ctx->sfnn2_l2_columns_len,
            stacks*h2*32,"SFNNv20 QAT L2 columns")) return -1;
        sfnn2_prepare_l2_columns<<<stacks*h2/32,256,0,ctx->stream>>>(w2->ptr,ctx->sfnn2_l2_columns);
        if (check_kernel_launch("SFNNv20 prepare QAT L2 columns")) return -1;
        const auto launch = [&](auto units) {
            sfnn2_qat_forward_columns<decltype(units)::value><<<(batch+3)/4,128,0,ctx->stream>>>(
                buckets->ptr,ctx->sfnn2_l2_columns,b2->ptr,w3->ptr,b3->ptr,output->ptr,cache->ptr,batch,stacks);
        };
        if (h2 == 64) launch(std::integral_constant<int,64>{});
        else launch(std::integral_constant<int,32>{});
        if (check_kernel_launch("SFNNv20 QAT forward columns")) return -1;
    }
#define LAUNCH_SFNN2_DENSE(H) sfnn2_dense_reference_kernel<H><<<blocks,128,0,ctx->stream>>>(x->ptr,buckets->ptr,w1->ptr,b1->ptr,w2->ptr,b2->ptr, \
        w3->ptr,b3->ptr,upstream?upstream->ptr:nullptr,output->ptr,gx?gx->ptr:nullptr,gw1?gw1->ptr:nullptr, \
        gb1?gb1->ptr:nullptr,gw2?gw2->ptr:nullptr,gb2?gb2->ptr:nullptr,gw3?gw3->ptr:nullptr,gb3?gb3->ptr:nullptr, \
        batch,inputs,stacks,qat,shared_w?shared_w->ptr:nullptr,shared_b?shared_b->ptr:nullptr, \
        upstream && gshared_w?gshared_w->ptr:nullptr,upstream && gshared_b?gshared_b->ptr:nullptr,cache?cache->ptr:nullptr,quant_w1?reinterpret_cast<const signed char*>(quant_w1->ptr):nullptr,transposed,tiled_l1,tiled_gx, \
        std::getenv("BULLETOU_SFNN2_L1_REUSE_INPUT") != nullptr || \
        ((qat == 2 || (qat == 0 && batch >= 65536)) && transposed && \
         inputs >= 128 && \
         std::getenv("BULLETOU_SFNN2_L1_REUSE_REFERENCE") == nullptr),tiled_l2,tiled_l3,dot_rows || float_rows,byte_rows)
    if (tiled_gx && tiled_l3 && !gshared_b && !std::getenv("BULLETOU_SFNN2_BACKWARD_REFERENCE")) {
        const auto launch = [&](auto units) {
            sfnn2_backward_columns<decltype(units)::value><<<(batch+3)/4,128,0,ctx->stream>>>(
                buckets->ptr,w2->ptr,w3->ptr,upstream->ptr,output->ptr,gx->ptr,gb1->ptr,gb2->ptr,gb3->ptr,
                cache->ptr,batch,inputs,stacks,qat);
        };
        if (h2 == 64) launch(std::integral_constant<int,64>{});
        else launch(std::integral_constant<int,32>{});
    } else if (h2 == 64) { LAUNCH_SFNN2_DENSE(64); } else { LAUNCH_SFNN2_DENSE(32); }
#undef LAUNCH_SFNN2_DENSE
    if (check_kernel_launch("SFNNv20 dense reference")) return -1;
    if (tiled_l1) {
        if (launch_sfnn_build_inverse_index(ctx,buckets->ptr,batch,1,stacks)) return -1;
        // Avoid launching 32 partitions per bucket when most are empty.
        // Keep some parallelism for the heavily populated king pairs.
        const auto tail_grads = [&](auto split) {
            constexpr unsigned parts = decltype(split)::value;
            if (tiled_l2) {
                const dim3 l2_grid((h2+15)/16, stacks, parts);
                sfnn2_l2_grad_tiled<parts><<<l2_grid,512,0,ctx->stream>>>(cache->ptr,ctx->sfnn_inverse_offsets,
                    ctx->sfnn_inverse_positions,gw2->ptr,h2,cache_stride);
                if (check_kernel_launch("SFNNv20 tiled L2 gradients")) return -1;
            }
            if (tiled_l3) {
                const dim3 l3_grid((32+2*h2+127)/128, stacks, parts);
                sfnn2_l3_grad_tiled<parts><<<l3_grid,128,0,ctx->stream>>>(cache->ptr,upstream->ptr,ctx->sfnn_inverse_offsets,
                    ctx->sfnn_inverse_positions,gw3->ptr,h2,cache_stride);
                if (check_kernel_launch("SFNNv20 tiled L3 gradients")) return -1;
            }
            return 0;
        };
        if (batch < 128*stacks) {
            if (tail_grads(std::integral_constant<unsigned,8>{})) return -1;
        } else if (tail_grads(std::integral_constant<unsigned,32>{})) return -1;
        // Divide long reductions by average rows per bucket, independently
        // of the FT width, L2 width and the bucket scheme.
        unsigned parts = batch >= 1024*stacks ? 32 : batch >= 256*stacks ? 8 :
                         batch >= 128*stacks ? 4 : batch >= 64*stacks ? 2 : 1;
        if (std::getenv("BULLETOU_SFNN2_L1_SPLIT_THIRTYTWO")) parts = 32;
        else if (std::getenv("BULLETOU_SFNN2_L1_SPLIT_EIGHT")) parts = 8;
        else if (std::getenv("BULLETOU_SFNN2_L1_SPLIT_FOUR")) parts = 4;
        else if (std::getenv("BULLETOU_SFNN2_L1_SPLIT")) parts = 2;
        else if (std::getenv("BULLETOU_SFNN2_L1_SPLIT_REFERENCE")) parts = 1;
        if (sparse_reset && parts > 1) {
            const unsigned stride4 = 4*inputs;
            sfnn2_clear_split_l1<<<dim3((stride4+1023)/1024,stacks),256,0,ctx->stream>>>(
                gw1->ptr,ctx->sfnn_inverse_offsets,stride4);
            if (check_kernel_launch("SFNNv20 split L1 reset")) return -1;
        }
        const dim3 grid(static_cast<unsigned>((inputs+31)/32),static_cast<unsigned>(stacks),parts);
        if (parts == 32)
            sfnn2_l1_grad_tiled<32><<<grid,128,0,ctx->stream>>>(x->ptr,cache->ptr,ctx->sfnn_inverse_offsets,
                ctx->sfnn_inverse_positions,gw1->ptr,batch,inputs,cache_stride,rows ? rows->ptr : nullptr,byte_rows);
        else if (parts == 8)
            sfnn2_l1_grad_tiled<8><<<grid,128,0,ctx->stream>>>(x->ptr,cache->ptr,ctx->sfnn_inverse_offsets,
                ctx->sfnn_inverse_positions,gw1->ptr,batch,inputs,cache_stride,rows ? rows->ptr : nullptr,byte_rows);
        else if (parts == 4)
            sfnn2_l1_grad_tiled<4><<<grid,128,0,ctx->stream>>>(x->ptr,cache->ptr,ctx->sfnn_inverse_offsets,
                ctx->sfnn_inverse_positions,gw1->ptr,batch,inputs,cache_stride,rows ? rows->ptr : nullptr,byte_rows);
        else if (parts == 2)
            sfnn2_l1_grad_tiled<2><<<grid,128,0,ctx->stream>>>(x->ptr,cache->ptr,ctx->sfnn_inverse_offsets,
                ctx->sfnn_inverse_positions,gw1->ptr,batch,inputs,cache_stride,rows ? rows->ptr : nullptr,byte_rows);
        else if (rows && inputs % 64 == 0 && batch < 64*stacks)
            sfnn2_l1_grad_tiled<1,true><<<dim3(inputs/64,stacks),256,0,ctx->stream>>>(x->ptr,cache->ptr,
                ctx->sfnn_inverse_offsets,ctx->sfnn_inverse_positions,gw1->ptr,batch,inputs,cache_stride,rows->ptr,byte_rows);
        else
            sfnn2_l1_grad_tiled<1><<<grid,128,0,ctx->stream>>>(x->ptr,cache->ptr,ctx->sfnn_inverse_offsets,
                ctx->sfnn_inverse_positions,gw1->ptr,batch,inputs,cache_stride,rows ? rows->ptr : nullptr,byte_rows);
        if (check_kernel_launch("SFNNv20 tiled L1 gradients")) return -1;
        if (tiled_gx) {
            if (draw && draw->defer_gx && batch <= 65536 && inputs <= 4096 &&
                stacks <= 64 && 17*batch + 16*stacks*inputs <= batch*inputs) {
                const size_t count = 16*std::max(batch, stacks*inputs);
                sfnn2_pack_gx<<<(count+255)/256,256,0,ctx->stream>>>(w1->ptr,
                    quant_w1 ? reinterpret_cast<const signed char*>(quant_w1->ptr) : nullptr,
                    cache->ptr,buckets->ptr,gx->ptr,batch,inputs,stacks,cache_stride);
                draw->deferred_stacks = static_cast<int>(stacks);
                return check_kernel_launch("pack L1 input gradient factors");
            }
            const size_t max_tiles = (batch+15)/16 + stacks;
            if (ensure_i32_scratch(&ctx->dense_qat_bucket_tiles,&ctx->dense_qat_bucket_tiles_len,2*max_tiles,"SFNNv20 gx bucket tiles")) return -1;
            if (cudaMemsetAsync(ctx->dense_qat_bucket_tiles,0xff,2*max_tiles*sizeof(int),ctx->stream) != cudaSuccess)
                return fail_message("SFNNv20 gx bucket tiles reset failed");
            // An unsupported deferred product must materialize all rows.
            // Only an explicit L1 draw may change which samples are kept.
            if (draw && !draw->defer_gx && batch <= 65536 && batch >= 16*stacks &&
                !std::getenv("BULLETOU_L1_NORM_REFERENCE")) {
                if (!(draw->keep >= .05f && draw->keep < 1.f) ||
                    validate_buffer(ctx,draw->factors,batch,"L1 draw factors") ||
                    validate_i32_buffer(ctx,draw->state,4*130,"L1 draw state") ||
                    validate_buffer(ctx,draw->scratch,256*stacks,"L1 Gram matrix")) return -1;
                const auto* q = quant_w1 ? reinterpret_cast<const signed char*>(quant_w1->ptr) : nullptr;
                if (q && inputs % 4 == 0 && inputs <= 4096) {
                    sfnn2_l1_gram_i8<<<dim3(17,stacks),256,0,ctx->stream>>>(w1->ptr,q,
                        draw->scratch->ptr,inputs,ctx->sfnn_inverse_offsets);
                } else {
                    sfnn2_l1_gram<<<dim3(8*17,stacks),128,0,ctx->stream>>>(w1->ptr,q,
                        draw->scratch->ptr,inputs,ctx->sfnn_inverse_offsets);
                }
                sfnn2_l1_scores<<<(batch+127)/128,128,0,ctx->stream>>>(cache->ptr,cache_stride,
                    draw->scratch->ptr,buckets->ptr,draw->factors->ptr,batch,stacks);
                if (check_kernel_launch("L1 Gram scores") ||
                    sfnn2_draw_ft(ctx,draw->factors,draw->state,batch,draw->keep,draw->seed,draw->step)) return -1;
                sfnn2_kept_gx_tiles<<<stacks,256,0,ctx->stream>>>(ctx->sfnn_inverse_offsets,
                    ctx->sfnn_inverse_positions,ctx->dense_qat_bucket_tiles,draw->factors->ptr);
                if (check_kernel_launch("compact selected L1 gradients")) return -1;
                draw->selected = 1;
            } else dense_qat_make_bucket_tiles<<<1,1,0,ctx->stream>>>(ctx->sfnn_inverse_offsets,ctx->dense_qat_bucket_tiles,stacks);
            const dim3 gx_grid(static_cast<unsigned>((inputs+127)/128),static_cast<unsigned>(max_tiles));
            sfnn2_l1_input_grad_tiled<<<gx_grid,256,0,ctx->stream>>>(w1->ptr,quant_w1 ? reinterpret_cast<const signed char*>(quant_w1->ptr) : nullptr,
                cache->ptr,ctx->sfnn_inverse_offsets,ctx->sfnn_inverse_positions,ctx->dense_qat_bucket_tiles,gx->ptr,inputs,cache_stride);
            return check_kernel_launch("SFNNv20 tiled L1 input gradients");
        }
        return 0;
    }
    return 0;
}

__global__ void sfnn2_transpose_ft_kernel(const float* in, float* out, size_t batch, size_t width) {
    __shared__ float tile[32][33];
    const size_t tile_x = blockIdx.x % ((width + 31) / 32), tile_y = blockIdx.x / ((width + 31) / 32);
    const size_t x = tile_x * 32 + threadIdx.x;
    const size_t y = tile_y * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8)
        if (x < width && y+j < batch) tile[threadIdx.y+j][threadIdx.x] = in[(y+j)*width+x];
    __syncthreads();
    const size_t ox = tile_y * 32 + threadIdx.x;
    const size_t oy = tile_x * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8)
        if (ox < batch && oy+j < width) out[(oy+j)*batch+ox] = tile[threadIdx.x][threadIdx.y+j];
}

extern "C" int bulletou_sfnn2_transpose_ft(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* in, BulletOuCudaCppF32Buffer* out, size_t batch, size_t width) {
    if (!ctx || !batch || batch > 16777216 || !width || width > 4096)
        return fail_message("invalid SFNNv20 FT transpose shape");
    if (validate_buffer(ctx,in,batch*width,"SFNNv20 FT transpose input") ||
        validate_buffer(ctx,out,batch*width,"SFNNv20 FT transpose output") || set_context_device(ctx)) return -1;
    const dim3 block(32,8), grid(((width+31)/32)*((batch+31)/32));
    sfnn2_transpose_ft_kernel<<<grid,block,0,ctx->stream>>>(in->ptr,out->ptr,batch,width);
    return check_kernel_launch("SFNNv20 FT transpose");
}

__device__ __forceinline__ signed char sfnn2_l1_byte(float v, bool fake) {
    const float q=nearbyintf(v*128.0f);
    return fake && (!isfinite(q) || q < -127.0f || q > 127.0f) ? static_cast<signed char>(-128)
        : static_cast<signed char>(sfnn2_qweight(v,128.0f));
}

// Prepare the effective QAT weights once per update rather than once per position.
__global__ void sfnn2_prepare_l1_kernel(const float* w, const float* shared, signed char* out, size_t count, size_t shared_count, int fake) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float v=w[i] + (shared ? shared[i % shared_count] : 0.0f);
        out[i]=sfnn2_l1_byte(v,fake);
    }
}

extern "C" int bulletou_sfnn2_prepare_l1(BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* w,
    BulletOuCudaCppF32Buffer* shared, BulletOuCudaCppF32Buffer* out, size_t inputs, size_t stacks, int fake) {
    if (!ctx || !inputs || inputs > 4096 || !stacks || stacks > 4096) return fail_message("invalid SFNNv20 quantized L1 shape");
    const size_t count = stacks * 16 * inputs, shared_count = 16 * inputs;
    if (validate_buffer(ctx,w,count,"SFNNv20 L1 weights") || validate_buffer(ctx,out,(count+3)/4,"SFNNv20 quantized L1") ||
        (shared && validate_buffer(ctx,shared,shared_count,"SFNNv20 shared L1")) || set_context_device(ctx)) return -1;
    int blocks=0;
    if (block_count_1d(count,256,&blocks,"SFNNv20 prepare L1")) return -1;
    sfnn2_prepare_l1_kernel<<<blocks,256,0,ctx->stream>>>(w->ptr,shared?shared->ptr:nullptr,reinterpret_cast<signed char*>(out->ptr),count,shared_count,fake);
    return check_kernel_launch("SFNNv20 prepare L1");
}

__global__ void sfnn2_l1_clip_shared_kernel(float* residual, const float* shared, size_t size, size_t shared_size) {
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=size) return;
    const float v=shared[i%shared_size];
    const float limit=127.0f/128.0f;
    residual[i]=fminf(__fsub_rn(limit,v), fmaxf(__fsub_rn(-limit,v), residual[i]));
}

extern "C" int bulletou_sfnn2_l1_clip_shared(BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* residual,
    BulletOuCudaCppF32Buffer* shared, size_t inputs, size_t stacks) {
    if (!ctx || !inputs || inputs>4096 || !stacks || stacks>4096 ||
        validate_buffer(ctx,residual,stacks*16*inputs,"SFNNv20 l1 residual") ||
        validate_buffer(ctx,shared,16*inputs,"SFNNv20 l1 shared") || set_context_device(ctx)) return -1;
    int blocks=0;
    if (block_count_1d(stacks*16*inputs,256,&blocks,"SFNNv20 l1 clip")) return -1;
    sfnn2_l1_clip_shared_kernel<<<blocks,256,0,ctx->stream>>>(residual->ptr,shared->ptr,stacks*16*inputs,16*inputs);
    return check_kernel_launch("SFNNv20 l1 clip");
}

// `pair` uses the ordinary SFNN layout: king axes, king/progress pairs,
// then progress axis. Progress-only architectures have only the latter.
__device__ __forceinline__ int sfnn2_pair_term(size_t bucket, size_t stacks, int term) {
    if (stacks == 16) return term == 0 ? static_cast<int>(bucket / 4)
        : term == 1 ? 4 + static_cast<int>(bucket % 4) : -1;
    const int progress = static_cast<int>(bucket % 8);
    if (stacks == 8) return term == 0 ? progress : -1;
    if (stacks == 2048) {
        const int king = static_cast<int>((bucket / 8) % 64);
        const int hand = static_cast<int>(bucket / 512);
        switch (term) {
            case 0: return king / 8;
            case 1: return 8 + king % 8;
            case 2: return 16 + hand / 2;
            case 3: return 18 + hand % 2;
            case 4: return 20 + hand * 64 + king;
            case 5: return 276 + progress * 64 + king;
            case 6: return 788 + progress * 4 + hand;
            case 7: return 820 + progress;
            default: return -1;
        }
    }
    const int king = static_cast<int>(bucket / 8);
    const int n = stacks == 512 ? 8 : stacks == 200 ? 5 : 3;
    switch (term) {
        case 0: return king / n;
        case 1: return n + king % n;
        case 2: return 2*n + progress * n*n + king;
        case 3: return 2*n + 8*n*n + progress;
        default: return -1;
    }
}

// Mode 3 clips the residual and prepares the next training step in one pass.
// QAT reads FP32 only at the -128 escape code. Validation always folds afresh.
__device__ __forceinline__ void sfnn2_pair_store(float* residual, float* out, signed char* qat,
    size_t i, float factor, int mode) {
    float r = residual[i];
    // Mode 4 folds individually bounded components without changing optimizer weights.
    if (mode == 2 || mode == 3) {
        constexpr float limit = 127.f / 128.f;
        r = fminf(__fsub_rn(limit, factor), fmaxf(__fsub_rn(-limit, factor), r));
        // A clipped residual usually already lies within the bounds.
        // Compare bits so signed zero and subnormals follow the original store.
        if (__float_as_uint(residual[i]) != __float_as_uint(r)) residual[i] = r;
        if (mode == 2) return;
    }
    const float v = r + factor;
    if (qat) {
        const signed char q = sfnn2_l1_byte(v, mode != 4);
        qat[i] = q;
        if ((mode == 3 || mode == 4) && q != -128) return;
    }
    out[i] = v;
}

__global__ void sfnn2_pair_fold_kernel(float* residual, const float* shared,
    const float* axis, float* out, size_t stride, size_t stacks, int mode, signed char* qat) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= stacks * stride) return;
    const size_t b = i / stride, cell = i % stride;
    float factor = shared[cell];
    for (int t = 0; t < (stacks == 2048 ? 8 : 4); ++t) {
        const int a = sfnn2_pair_term(b, stacks, t);
        if (a >= 0) factor += axis[static_cast<size_t>(a) * stride + cell];
    }
    sfnn2_pair_store(residual, out, qat, i, factor, mode);
}

__global__ void sfnn2_pair_grad_kernel(const float* bucket_grad, float* shared_grad,
    float* axis_grad, size_t stride, size_t stacks, size_t axes) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= (axes + 1) * stride) return;
    const size_t a = i / stride, cell = i % stride;
    float sum = 0.0f;
    if (a == 0) {
        if (stacks == 2048) {
            float s0=0.0f, s1=0.0f, s2=0.0f, s3=0.0f;
            for (size_t b=0; b<2048; b+=4) {
                s0 += bucket_grad[(b+0)*stride+cell];
                s1 += bucket_grad[(b+1)*stride+cell];
                s2 += bucket_grad[(b+2)*stride+cell];
                s3 += bucket_grad[(b+3)*stride+cell];
            }
            sum = (s0+s1)+(s2+s3);
        } else {
            for (size_t b = 0; b < stacks; ++b) sum += bucket_grad[b * stride + cell];
        }
    } else if (stacks == 16) {
        const size_t id = a - 1;
        for (size_t k = 0; k < 4; ++k) {
            const size_t bucket = id < 4 ? id * 4 + k : k * 4 + id - 4;
            sum += bucket_grad[bucket * stride + cell];
        }
    } else if (stacks == 8) {
        sum = bucket_grad[(a - 1) * stride + cell];
    } else if (stacks == 2048) {
        const size_t id = a - 1;
        if (id < 16) {
            for (size_t h=0; h<4; ++h) for (size_t k=0; k<8; ++k) for (size_t p=0; p<8; ++p) {
                const size_t king = id < 8 ? id*8+k : k*8+id-8;
                sum += bucket_grad[((h*64+king)*8+p)*stride+cell];
            }
        } else if (id < 20) {
            const size_t haxis = id - 16;
            for (size_t h=0; h<4; ++h) if ((haxis < 2 ? h/2 : h%2) == haxis%2)
                for (size_t k=0; k<64; ++k) for (size_t p=0; p<8; ++p)
                    sum += bucket_grad[((h*64+k)*8+p)*stride+cell];
        } else if (id < 276) {
            const size_t hk = id - 20;
            for (size_t p=0; p<8; ++p) sum += bucket_grad[(hk*8+p)*stride+cell];
        } else if (id < 788) {
            const size_t pk = id - 276, p=pk/64, k=pk%64;
            for (size_t h=0; h<4; ++h) sum += bucket_grad[((h*64+k)*8+p)*stride+cell];
        } else if (id < 820) {
            const size_t ph=id-788, p=ph/4, h=ph%4;
            for (size_t k=0; k<64; ++k) sum += bucket_grad[((h*64+k)*8+p)*stride+cell];
        } else {
            const size_t p=id-820;
            for (size_t hk=0; hk<256; ++hk) sum += bucket_grad[(hk*8+p)*stride+cell];
        }
    } else {
        const size_t id = a - 1;
        const size_t n = stacks == 512 ? 8 : stacks == 200 ? 5 : 3;
        if (id < 2*n) {
            for (size_t k = 0; k < n; ++k) {
                const size_t king = id < n ? id*n+k : k*n+id-n;
                for (size_t p = 0; p < 8; ++p) sum += bucket_grad[(king*8+p)*stride+cell];
            }
        } else if (id < 2*n + 8*n*n) {
            const size_t p=(id-2*n)/(n*n), king=(id-2*n)%(n*n);
            sum = bucket_grad[(king*8+p)*stride+cell];
        } else {
            const size_t p=id-(2*n+8*n*n);
            for (size_t king=0; king<n*n; ++king) sum += bucket_grad[(king*8+p)*stride+cell];
        }
    }
    if (a == 0) shared_grad[cell] = sum;
    else axis_grad[(a - 1) * stride + cell] = sum;
}

// Pure king pairs: grid.y selects the bucket, grid.x spans contiguous
// weights. No per-weight division by stride or composite axis lookup.
__global__ void sfnn2_king_fold(float* residual, const float* shared,
    const float* axis, float* out, size_t stride, unsigned n, int mode, signed char* qat) {
    const size_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= stride) return;
    const unsigned b = blockIdx.y;
    const size_t i = b * stride + cell;
    const float f = shared[cell] + axis[(b/n)*stride+cell] + axis[(n+b%n)*stride+cell];
    sfnn2_pair_store(residual, out, qat, i, f, mode);
}

// Reduce both axes independently. The shared gradient then needs only
// the n row sums, instead of another pass over n*n buckets.
__global__ void sfnn2_king_sum(const float* src, float* dst, size_t stride, unsigned n) {
    const size_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= stride) return;
    const unsigned a = blockIdx.y;
    const size_t delta = a < n ? stride : n*stride;
    const size_t base = (a < n ? a*n : a-n)*stride + cell;
    float sum = 0.0f;
    #pragma unroll 4
    for (unsigned k=0; k<n; ++k) sum += src[base + k*delta];
    dst[a*stride+cell] = sum;
}

// No progress axis: share each king pair across hands, plus four
// single-side axes. A separate hand x king tensor would duplicate residual.
__global__ void sfnn2_hand_king_fold(float* residual, const float* shared,
    const float* axis, float* out, unsigned stride, unsigned n, unsigned h, int mode, signed char* qat) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= stride) return;
    // Adjacent hand slices reuse the same king-pair rows in L2.
    const unsigned k = blockIdx.z, hand = blockIdx.y;
    const unsigned i = (hand*n*n + k)*stride + c;
    const float f = shared[c] + axis[(k/n)*stride+c] + axis[(n+k%n)*stride+c]
        + axis[(2*n+hand/h)*stride+c] + axis[(2*n+h+hand%h)*stride+c]
        + axis[(2*n+2*h+k)*stride+c];
    sfnn2_pair_store(residual, out, qat, i, f, mode);
}

// When the column dimension provides enough parallelism, keep the hand
// totals in registers while accumulating each king pair. Both reductions
// visit each of their inputs in exactly the original order.
template<unsigned Hands>
__global__ void sfnn2_hand_king_sum_once(const float* src, float* kings, float* hands,
    unsigned stride, unsigned nk) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= stride) return;
    float totals[Hands] = {};
    #pragma unroll 2
    for (unsigned k=0; k<nk; ++k) {
        float sum = 0.f;
        #pragma unroll
        for (unsigned h=0; h<Hands; ++h) {
            const float g = src[(h*nk+k)*stride+c];
            sum += g;
            totals[h] += g;
        }
        kings[k*stride+c] = sum;
    }
    #pragma unroll
    for (unsigned h=0; h<Hands; ++h) hands[h*stride+c] = totals[h];
}

// Reduce over hands for each king pair, and over king pairs for each
// hand. Reuse the existing per-side reducer on these much smaller arrays.
__global__ void sfnn2_hand_king_sum(const float* src, float* kings, float* hands,
    unsigned stride, unsigned nk, unsigned nh) {
    const unsigned c = blockIdx.x*blockDim.x+threadIdx.x;
    if (c >= stride) return;
    const unsigned b = blockIdx.y;
    const bool king = b < nk;
    const unsigned row = king ? b : b-nk;
    const unsigned step = king ? nk : 1;
    const unsigned count = king ? nh : nk;
    const float* p = src + (king ? row : row*nk)*stride + c;
    float sum = 0.f;
    #pragma unroll 8
    for (unsigned j=0;j<count;++j) sum += p[j*step*stride];
    (king ? kings : hands)[row*stride+c] = sum;
}

extern "C" int bulletou_sfnn2_pair_l1(BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* residual,
    BulletOuCudaCppF32Buffer* shared, BulletOuCudaCppF32Buffer* axis, BulletOuCudaCppF32Buffer* out,
    size_t stride, size_t stacks, int mode, BulletOuCudaCppF32Buffer* quant) {
    const unsigned n = stacks == 9 ? 3 : stacks == 16 ? 4 : stacks == 25 ? 5 : stacks == 64 ? 8 :
        stacks == 81 ? 9 : stacks == 169 ? 13 : stacks == 441 ? 21 : stacks == 841 ? 29 : 0;
    // Identify the factorization by both dimensions. E.g. 64 stacks
    // can be k8k8 or k4k4_hand4.
    if (!ctx || !stride || !axis || !stacks || stacks > 4096 || stride > 16*4096) return fail_message("invalid SFNNv20 pair shape");
    unsigned hand_dim = 0, king_dim = 0;
    for (unsigned h=2; h<=32; h*=2) {
        const unsigned k = static_cast<unsigned>(sqrt(static_cast<double>(stacks))) / h;
        if (k >= 3 && k*k*h*h == stacks && axis->len == (2*k+2*h+k*k)*stride) {
            hand_dim=h;
            king_dim=k;
            break;
        }
    }
    if (!hand_dim && (!n && stacks != 8 && stacks != 72 && stacks != 200 && stacks != 512 && stacks != 2048)) return fail_message("invalid SFNNv20 pair layout");
    if (mode < 0 || mode > 4)
        return fail_message("invalid SFNNv20 pair layout");
    const size_t axes = hand_dim ? 2*king_dim+2*hand_dim+king_dim*king_dim : n ? 2*n : stacks == 72 ? 86 : stacks == 200 ? 218 : stacks == 512 ? 536 : stacks == 2048 ? 828 : 8;
    if (validate_buffer(ctx,residual,stacks*stride,"SFNNv20 pair residual") ||
        validate_buffer(ctx,shared,stride,"SFNNv20 pair shared") ||
        validate_buffer(ctx,axis,axes*stride,"SFNNv20 pair axes") ||
        ((mode == 0 || mode >= 3) && validate_buffer(ctx,out,stacks*stride,"SFNNv20 pair output")) || set_context_device(ctx)) return -1;
    if (quant && ((mode != 0 && mode != 3 && mode != 4) || validate_buffer(ctx,quant,(stacks*stride+3)/4,"SFNNv20 pair QAT"))) return -1;
    auto* qat = quant ? reinterpret_cast<signed char*>(quant->ptr) : nullptr;
    if (hand_dim) {
        const unsigned k=king_dim, h=hand_dim, tiles=(stride+127)/128;
        if (mode == 1) {
            // The forward effective weights are dead after dense backward.
            if (validate_buffer(ctx,out,h*h*stride,"SFNNv20 hand reduction scratch")) return -1;
            float* kings = axis->ptr+(2*k+2*h)*stride;
            // Bias and narrow tensors need row parallelism. For larger
            // hand axes the one-pass kernel would require too many registers.
            if (stride >= 16384 && h*h == 4) {
                sfnn2_hand_king_sum_once<4><<<tiles,128,0,ctx->stream>>>(
                    residual->ptr,kings,out->ptr,stride,k*k);
            } else if (stride >= 16384 && h*h == 16) {
                sfnn2_hand_king_sum_once<16><<<tiles,128,0,ctx->stream>>>(
                    residual->ptr,kings,out->ptr,stride,k*k);
            } else {
                sfnn2_hand_king_sum<<<dim3(tiles,k*k+h*h),128,0,ctx->stream>>>(
                    residual->ptr,kings,out->ptr,stride,k*k,h*h);
            }
            if (check_kernel_launch("SFNNv20 pair reductions")) return -1;
            sfnn2_king_sum<<<dim3(tiles,2*k),128,0,ctx->stream>>>(kings,axis->ptr,stride,k);
            sfnn2_king_sum<<<dim3(tiles,2*h),128,0,ctx->stream>>>(out->ptr,axis->ptr+2*k*stride,stride,h);
            sfnn2_king_sum<<<tiles,128,0,ctx->stream>>>(axis->ptr,shared->ptr,stride,k);
        } else {
            sfnn2_hand_king_fold<<<dim3(tiles,h*h,k*k),128,0,ctx->stream>>>(
                residual->ptr,shared->ptr,axis->ptr,mode == 2 ? residual->ptr : out->ptr,stride,k,h,mode,qat);
        }
        return check_kernel_launch("SFNNv20 hand and king L1");
    }
    // Preserve existing k4 reduction order. Never alias input and output
    // across buckets: only the pointwise residual clip runs in place.
    if (n && n != 4) {
        int tiles = 0;
        if (block_count_1d(stride,128,&tiles,"SFNNv20 king L1")) return -1;
        if (mode == 1) {
            sfnn2_king_sum<<<dim3(tiles,2*n),128,0,ctx->stream>>>(residual->ptr,axis->ptr,stride,n);
            if (check_kernel_launch("SFNNv20 king axes")) return -1;
            sfnn2_king_sum<<<tiles,128,0,ctx->stream>>>(axis->ptr,shared->ptr,stride,n);
        } else {
            sfnn2_king_fold<<<dim3(tiles,static_cast<unsigned>(stacks)),128,0,ctx->stream>>>(
                residual->ptr,shared->ptr,axis->ptr,mode == 2 ? residual->ptr : out->ptr,stride,n,mode,qat);
        }
        return check_kernel_launch("SFNNv20 king L1");
    }
    const size_t count = mode == 1 ? (axes+1)*stride : stacks*stride;
    int blocks=0;
    if (block_count_1d(count,256,&blocks,"SFNNv20 pair L1")) return -1;
    if (mode == 1) sfnn2_pair_grad_kernel<<<blocks,256,0,ctx->stream>>>(residual->ptr,shared->ptr,axis->ptr,stride,stacks,axes);
    else sfnn2_pair_fold_kernel<<<blocks,256,0,ctx->stream>>>(residual->ptr,shared->ptr,axis->ptr,
        mode == 2 ? residual->ptr : out->ptr,stride,stacks,mode,qat);
    return check_kernel_launch("SFNNv20 pair L1");
}

// The FT cache packs four unsigned activations per 32-bit word. Dense cache
// contains the quantized activation arrays in sample-major order.
__global__ void sfnn2_saturation_counts_kernel(const unsigned* ft, const float* dense,
    unsigned long long* out, size_t positions, size_t width, size_t h2) {
    __shared__ unsigned long long partial[5][256];
    unsigned long long counts[5] = {};
    const size_t lane = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = lane; i < positions * width / 2; i += stride) {
        const unsigned v = ft[i];
        counts[0] += ((v & 255u) == 255u) + (((v >> 8) & 255u) == 255u)
                   + (((v >> 16) & 255u) == 255u) + ((v >> 24) == 255u);
    }
    constexpr float cap = 127.0f / 128.0f;
    for (size_t i = lane; i < positions; i += stride) {
        const float* c = dense + i * (49 + 3*h2);
        for (int j = 0; j < 16; ++j) {
            counts[1] += c[32+j] >= cap;
            counts[2] += c[16+j] >= cap;
        }
        for (size_t j = 0; j < h2; ++j) {
            counts[3] += c[48+2*h2+j] >= cap;
            counts[4] += c[48+h2+j] >= cap;
        }
    }
    for (int k = 0; k < 5; ++k) partial[k][threadIdx.x] = counts[k];
    __syncthreads();
    for (int offset = 128; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset)
            for (int k = 0; k < 5; ++k) partial[k][threadIdx.x] += partial[k][threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        for (int k = 0; k < 5; ++k) atomicAdd(out + k, partial[k][0]);
}

extern "C" int bulletou_sfnn2_saturation_counts(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* ft, BulletOuCudaCppF32Buffer* dense,
    BulletOuCudaCppF32Buffer* out, size_t positions, size_t width, size_t h2) {
    if (!ctx || !positions || !width || width > 4096 || (width & 1) || positions > 16777216 || (h2 != 32 && h2 != 64))
        return fail_message("invalid SFNNv20 saturation shape");
    if (validate_buffer(ctx, ft, positions * width / 2, "SFNNv20 saturation FT") ||
        validate_buffer(ctx, dense, positions * (49+3*h2), "SFNNv20 saturation dense") ||
        validate_buffer(ctx, out, 10, "SFNNv20 saturation output") || set_context_device(ctx)) return -1;
    cudaError_t status = cudaMemsetAsync(out->ptr, 0, 5 * sizeof(unsigned long long), ctx->stream);
    if (status != cudaSuccess) return fail("SFNNv20 saturation clear", status);
    sfnn2_saturation_counts_kernel<<<256,256,0,ctx->stream>>>(reinterpret_cast<const unsigned*>(ft->ptr), dense->ptr,
        reinterpret_cast<unsigned long long*>(out->ptr), positions, width, h2);
    return check_kernel_launch("SFNNv20 saturation counts");
}
