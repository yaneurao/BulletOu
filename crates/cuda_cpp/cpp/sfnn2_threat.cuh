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

// Correctness-first preactivation for one perspective. Sparse indices address
// piece, Threat, EK in that order. Mode 1 is unclipped fake quantization;
// mode 2 matches the engine's clipped int8 rows and wrapping int16 accumulator.
__device__ __forceinline__ float sfnn2_packed_weight(float value, int mode) {
    // Mode 3 keeps the merged weight in the export range without rounding it.
    if (mode == 3) return isfinite(value) ? fminf(127.f/256.f, fmaxf(-127.f/256.f, value)) : value;
    if (mode == 2) return nearbyintf(fminf(127.0f, fmaxf(-127.0f, value * 256.0f)));
    if (mode == 1) return nearbyintf(value * 256.0f) / 256.0f;
    return value;
}

// Build a per-update clipped copy after adding the shared rows. The optimizer
// continues to own the original FP32 weights and gradients.
// Widths are multiples of eight. Use four weights per thread and
// compute the shared-row address only once per vector.


// Only the in-memory forward cache uses offset binary. Flip all four
// sign bits when packing, instead of on every active-feature fetch.
__device__ __forceinline__ char4 sfnn2_flip_signs(char4 value) {
    unsigned bits;
    static_assert(sizeof(bits) == sizeof(value));
    memcpy(&bits, &value, sizeof(bits));
    bits ^= 0x80808080u;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

template<typename Output>
__device__ __forceinline__ Output sfnn2_forward_copy(float4 x) {
    if constexpr (std::is_same_v<Output,char4>) {
        const auto q = [](float v) { return static_cast<signed char>(sfnn2_packed_weight(v,2)); };
        return sfnn2_flip_signs(make_char4(q(x.x), q(x.y), q(x.z), q(x.w)));
    } else {
        const auto clip = [](float v) { return sfnn2_packed_weight(v,3); };
        if constexpr (std::is_same_v<Output,float4>)
            return make_float4(clip(x.x),clip(x.y),clip(x.z),clip(x.w));
        else return Sfnn2ForwardHalf4{__floats2half2_rn(clip(x.x),clip(x.y)),__floats2half2_rn(clip(x.z),clip(x.w))};
    }
}

template<typename Output>
__global__ void sfnn2_pack_forward(const float4* weights, Output* cache,
    size_t pieces, size_t threats, size_t ek, size_t shared, size_t tw, bool factor) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t physical = pieces + threats + ek;
    if (i >= physical) return;
    float4 x = weights[i];
    if ((i < pieces && shared) || (i >= pieces && i < pieces + threats && factor)) {
        const size_t j = i < pieces ? i % shared
            : shared + sfnn2_threat_pair((i - pieces) / tw) * tw + (i - pieces) % tw;
        const float4 y = weights[physical + j];
        x.x += y.x; x.y += y.y; x.z += y.z; x.w += y.w;
    }
    cache[i] = sfnn2_forward_copy<Output>(x);
}

// Group samples by HalfKA king for the FP32 gather only. The order is
// scratch: write all activations at the original sample address, leaving
// the feature order, targets and backward pass untouched.
template<bool Scatter>
__global__ void sfnn2_group_pieces(const int* rows, unsigned batch, unsigned active,
    unsigned* counts, unsigned* order) {
    const unsigned sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= batch) return;
    const unsigned first = rows[sample * active];
    // Non-piece and padding indices use a separate bin.
    const unsigned key = min(first / 1629u, 45u);
    const unsigned slot = atomicAdd(counts + key, 1u);
    if constexpr (Scatter) order[slot] = sample;
}

__global__ void sfnn2_group_offsets(unsigned* counts) {
    unsigned offset = 0;
    for (unsigned i = 0; i < 46; ++i) {
        const unsigned count = counts[i];
        counts[i] = offset;
        offset += count;
    }
}

// Each warp visits the same pair of 64-column stripes across the batch.
// Keep both FP32 sums in feature order and emit the activation directly.
template<unsigned Warps = 8, typename Pair, typename Vec = float2>
__global__ void __launch_bounds__(Warps * 32) sfnn2_sum_clipped_pairs(const int* __restrict__ indices, const Pair* __restrict__ cache,
    const Vec* bias, Vec* pre, Vec* out, unsigned side, unsigned batch, unsigned active,
    unsigned w, unsigned tw, unsigned pieces, unsigned ek, const unsigned* order = nullptr) {
    const unsigned idx = blockIdx.x * Warps + threadIdx.x / 32;
    if (idx >= batch) return;
    constexpr bool wide = std::is_same_v<Vec,float4>;
    const unsigned sample = wide ? order[idx] : idx;
    const unsigned lane = threadIdx.x % 32, col = blockIdx.y * 32 + lane;
    const unsigned half = w/2, th = tw/2;
    Vec x = bias[col], y = bias[col+half];
    const int* rows = indices + sample * active;
    // Decode 32 feature offsets in parallel. Every lane visits the same
    // mask in feature order, including warps straddling the Threat width.
    for (unsigned j = 0; j < active; j += 32) {
        const int id = j + lane < active ? rows[j + lane] : -1;
        const unsigned row = id;
        const unsigned ends = __ballot_sync(0xffffffffu, id < 0);
        const unsigned live = ends ? (ends & -ends) - 1u : ~0u;
        const unsigned invalid = __ballot_sync(0xffffffffu, row >= pieces + 216720 + ek);
        if (invalid & live) {
            if constexpr (wide) x = y = make_float4(NAN,NAN,NAN,NAN);
            else x = y = make_float2(NAN,NAN);
            break;
        }
        const bool threat = row >= pieces && row < pieces + 216720;
        const unsigned offset = row < pieces ? row * w : threat ? pieces * w + (row - pieces) * tw :
            pieces * w + 216720 * tw + (row - pieces - 216720) * w;
        const unsigned other = offset + (threat ? th : half);
        const unsigned mask = __ballot_sync(0xffffffffu, threat);
        const unsigned keep = blockIdx.y * 32 >= th ? live & ~mask : live;
        for (unsigned bits = keep; bits; bits &= bits - 1) {
            const unsigned k = __ffs(bits) - 1;
            const unsigned a0 = __shfl_sync(0xffffffffu, offset, k) + col;
            const unsigned b0 = __shfl_sync(0xffffffffu, other, k) + col;
            if (col >= th && (mask & (1u << k))) continue;
            const auto load = [&](unsigned i) {
                if constexpr (std::is_same_v<Pair,Vec>) return cache[i];
                else return __half22float2(cache[i]);
            };
            const Vec a = load(a0), b = load(b0);
            x.x += a.x; x.y += a.y; y.x += b.x; y.y += b.y;
            if constexpr (wide) { x.z += a.z; x.w += a.w; y.z += b.z; y.w += b.w; }
        }
        if (ends) break;
    }
    pre[sample*w+col] = x;
    pre[sample*w+col+half] = y;
    const auto act = [](float a, float b) {
        return isfinite(a) && isfinite(b) ? fminf(255.f/256.f,fmaxf(0.f,a))*fminf(255.f/256.f,fmaxf(0.f,b)) : NAN;
    };
    if constexpr (wide)
        out[sample*w+side*half+col] = make_float4(act(x.x,y.x),act(x.y,y.y),act(x.z,y.z),act(x.w,y.w));
    else out[sample*w+side*half+col] = make_float2(act(x.x,y.x),act(x.y,y.y));
}

namespace sfnn2_norm {
constexpr unsigned Parts = Sfnn2NormParts;

// Follow Layout::partial's row order exactly. Norms use the original FP32
// parameters; only the training cache includes the shared row.
template<typename Output, bool Finish = false>
__global__ void pack_reduce(const float4* w, Output* cache, float4* partial,
    unsigned width, unsigned tw, unsigned pieces, unsigned ek, unsigned shared, bool factor) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const unsigned part = blockIdx.y;
    const unsigned within = col % (width/2);
    const unsigned c = within + (col >= width/2 ? tw/2 : 0);
    const size_t threat = size_t(pieces)*width, extra = threat + 216720*tw;
    const float4* base = w + extra + size_t(ek)*width;
    float4 sum = {};
    const auto add = [&](float4 x) {
        sum.x += x.x*x.x; sum.y += x.y*x.y;
        sum.z += x.z*x.z; sum.w += x.w*x.w;
    };
    const auto store = [&](size_t i, float4 x, float4 y) {
        cache[i] = sfnn2_forward_copy<Output>(make_float4(x.x+y.x,x.y+y.y,x.z+y.z,x.w+y.w));
    };
    if constexpr (Finish) {
        sum = partial[part*width+col];
    } else {
        #pragma unroll 4
        for (unsigned r=part; r<pieces; r+=Parts) {
            const size_t i = size_t(r)*width+col;
            float4 x = w[i]; add(x);
            store(i,x,shared ? base[(r%shared)*width+col] : float4{});
        }
        if (within < tw/2) {
            #pragma unroll 4
            for (unsigned r=part; r<216720; r+=Parts) {
                const size_t i = threat + r*tw+c;
                float4 x = w[i]; add(x);
                store(i,x,factor ? base[size_t(shared)*width+sfnn2_threat_pair(r)*tw+c] : float4{});
            }
        }
    }
    for (unsigned r=part; r<ek+shared; r+=Parts) {
        const size_t i = extra + size_t(r)*width+col;
        float4 x = w[i]; add(x);
        if (r<ek) store(i,x,float4{});
    }
    if (factor && within < tw/2)
        for (unsigned r=part; r<324; r+=Parts)
            add(base[size_t(shared)*width+r*tw+c]);
    partial[part*width+col] = sum;
}
}

__global__ void sfnn2_sum_i8(const int* indices, const char4* cache, const float* bias, float4* output,
    int batch, int active, int w, int tw, int pieces, int ek) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch * w) return;
    const int col = i % w, base = (i / w) * active;
    const int local = col % (w / 2);
    const int compact = local + (col >= w / 2 ? tw / 2 : 0);
    int4 sum = make_int4(0,0,0,0);
    for (int j = 0; j < active; ++j) {
        const int row = indices[base + j];
        if (row < 0) break;
        int offset;
        if (row < pieces) offset = row * w + col;
        else if (row < pieces + 216720) {
            if (local >= tw / 2) continue;
            offset = pieces * w + (row - pieces) * tw + compact;
        } else if (row < pieces + 216720 + ek)
            offset = pieces * w + 216720 * tw + (row - pieces - 216720) * w + col;
        else { output[i] = make_float4(NAN,NAN,NAN,NAN); return; }
        // Above 257 features use separate signed accumulators.
        const char4 v = sfnn2_flip_signs(cache[offset]);
        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
    float4 result;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int b = __float2int_rn(fminf(32767.f, fmaxf(-32767.f, bias[4*col + k] * 256.f)));
        const int v = k == 0 ? sum.x : k == 1 ? sum.y : k == 2 ? sum.z : sum.w;
        const float value = static_cast<int16_t>(v + b) / 256.f;
        if (k == 0) result.x = value;
        if (k == 1) result.y = value;
        if (k == 2) result.z = value;
        if (k == 3) result.w = value;
    }
    output[i] = result;
}

// Each cached byte already includes 128. Two unsigned sums therefore
// fit in one word without carries for up to 257 features (257 * 255 = 65535).
__device__ __forceinline__ void add_i8x4(unsigned v, unsigned& even, unsigned& odd) {
    even += v & 0x00ff00ffu;
    // Select bytes 1 and 3, zero-extending both with a single PRMT.
    odd += __byte_perm(v, 0u, 0x4341);
}

template<bool Tiled>
__global__ void sfnn2_sum_i8_pairs(const int* indices, const unsigned* cache,
    const float* bias, float4* pre, float4* out, int side, int batch, int active, int ek, int w, int tw, int pieces, bool bytes, bool byte_rows, const unsigned* order) {
    const int half = w / 2, th = tw / 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Each tiled warp visits one sample. Sweep the batch for the same
    // column strip so nearby warps can reuse cached weight rows.
    if (i >= batch * (Tiled ? 32 : half)) return;
    const int sample = Tiled ? (order ? static_cast<int>(order[i / 32]) : i / 32) : i / half;
    const int col = Tiled ? blockIdx.y * 32 + i % 32 : i % half;
    unsigned xe = 0, xo = 0, ye = 0, yo = 0;
    int shift = 0;
    int index = 0;
    // Only skip per-feature dispatch if every lane supplies a valid piece.
    // Mixed, short and padded lists retain the general scan from index zero.
    int start = 0;
    if constexpr (Tiled) {
        if (active >= 32) {
            index = indices[sample * active + threadIdx.x % 32];
            if (__all_sync(0xffffffffu, static_cast<unsigned>(index) < static_cast<unsigned>(pieces))) {
                #pragma unroll 32
                for (int j = 0; j < 32; ++j) {
                    const int offset = __shfl_sync(0xffffffffu, index, j) * w + col;
                    add_i8x4(cache[offset], xe, xo);
                    add_i8x4(cache[offset + half], ye, yo);
                }
                start = 32;
                shift = start * 128;
            }
        }
    }
    if constexpr (Tiled) {
        // A warp wholly inside the Threat prefix uses every live row.
        // Outside it, only piece and EK rows contribute. A straddling
        // warp still needs the per-column scan below.
        const bool inside = (blockIdx.y + 1) * 32 <= th;
        if (inside || blockIdx.y * 32 >= th) {
            for (; start < active; start += 32) {
                const int j = start + threadIdx.x % 32;
                const int v = j < active ? indices[sample * active + j] : -1;
                const unsigned ends = __ballot_sync(0xffffffffu, v < 0);
                const unsigned live = ends ? (ends & -ends) - 1u : ~0u;
                // Restart the group in the general scan for invalid rows.
                if (__ballot_sync(0xffffffffu, v >= pieces + 216720 + ek) & live) break;
                const unsigned row = static_cast<unsigned>(v);
                const bool threat = v >= pieces && v < pieces + 216720;
                const unsigned x = v < pieces ? row*w : threat ?
                    pieces*w + (row-pieces)*tw :
                    pieces*w + 216720*tw + (row-pieces-216720u)*w;
                if (inside) {
                    const unsigned y = x + (threat ? th : half);
                    const int n = __popc(live);
                    #pragma unroll 8
                    for (int a = 0; a < n; ++a) {
                        add_i8x4(cache[__shfl_sync(0xffffffffu,x,a)+col], xe, xo);
                        add_i8x4(cache[__shfl_sync(0xffffffffu,y,a)+col], ye, yo);
                    }
                    shift += n*128;
                } else {
                    unsigned keep = __ballot_sync(0xffffffffu, !threat) & live;
                    // Load a contiguous prefix in parallel only when every
                    // row contributes. Scan remaining set bits in list order.
                    if ((keep & 255u) == 255u) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const unsigned base = __shfl_sync(0xffffffffu, x, j) + col;
                            add_i8x4(cache[base], xe, xo);
                            add_i8x4(cache[base + half], ye, yo);
                        }
                        shift += 8 * 128;
                        keep &= ~255u;
                    }
                    for (unsigned bits = keep; bits; bits &= bits - 1) {
                        const unsigned base = __shfl_sync(0xffffffffu, x, __ffs(bits) - 1) + col;
                        add_i8x4(cache[base], xe, xo);
                        add_i8x4(cache[base + half], ye, yo);
                    }
                    shift += __popc(keep) * 128;
                }
                if (ends) { start = active; break; }
            }
        }
    }
    // With full-width Threat, piece, Threat and EK rows are contiguous
    // and use one stride. Still reject indices past the final row.
    const int full_rows = w == tw ? pieces + 216720 + ek : pieces;
    constexpr int unroll_count = Tiled ? 2 : 1;
    #pragma unroll unroll_count
    for (int a = start; a < active; ++a) {
        int row;
        if constexpr (Tiled) {
            // All lanes see the same terminator, including in the final
            // partial group. Do not read into the next sample.
            if (a % 32 == 0) {
                const int j = a + threadIdx.x % 32;
                index = j < active ? indices[sample * active + j] : -1;
            }
            row = __shfl_sync(0xffffffffu, index, a % 32);
        } else {
            row = indices[sample * active + a];
        }
        if (row < 0) break;
        int x, y;
        if (row < full_rows) { x = row * w + col; y = x + half; }
        else if (row < pieces + 216720) {
            if (col >= th) continue;
            x = pieces * w + (row - pieces) * tw + col; y = x + th;
        } else if (row < pieces + 216720 + ek) {
            x = pieces * w + 216720 * tw + (row - pieces - 216720) * w + col; y = x + half;
        } else {
            const float4 nan = make_float4(NAN,NAN,NAN,NAN);
            if (byte_rows) reinterpret_cast<uchar4*>(out)[sample*w+side*half+col] = make_uchar4(255,255,255,255);
            else out[sample*w+side*half+col] = nan;
            if (bytes) {
                auto* dst = reinterpret_cast<uchar4*>(pre);
                dst[sample*w+col] = dst[sample*w+col+half] = make_uchar4(0,0,0,0);
            } else pre[sample*w+col] = pre[sample*w+col+half] = nan;
            return;
        }
        add_i8x4(cache[x], xe, xo);
        add_i8x4(cache[y], ye, yo);
        shift += 128;
    }
    int xs[4], ys[4], result[4];
    #pragma unroll
    for (int k=0;k<4;++k) {
        const int j = 4*col+k;
        const int bx = __float2int_rn(fminf(32767.f,fmaxf(-32767.f,bias[j]*256.f)));
        const int by = __float2int_rn(fminf(32767.f,fmaxf(-32767.f,bias[j+4*half]*256.f)));
        const int x = static_cast<int16_t>((((k&1)?xo:xe) >> ((k/2)*16)) + bx - shift);
        const int y = static_cast<int16_t>((((k&1)?yo:ye) >> ((k/2)*16)) + by - shift);
        xs[k] = x;
        ys[k] = y;
        result[k] = ((min(255,max(0,x))*min(255,max(0,y))) >> 9);
    }
    if (bytes) {
        // Derivatives need only clamp(x, 0, 255) and the strict interior
        // predicate, both exact after clamping the wrapped integer.
        auto* dst = reinterpret_cast<uchar4*>(pre);
        const auto clip = [](int v) { return static_cast<unsigned char>(min(255,max(0,v))); };
        dst[sample*w+col] = make_uchar4(clip(xs[0]),clip(xs[1]),clip(xs[2]),clip(xs[3]));
        dst[sample*w+col+half] = make_uchar4(clip(ys[0]),clip(ys[1]),clip(ys[2]),clip(ys[3]));
    } else {
        pre[sample*w+col] = make_float4(xs[0]/256.f,xs[1]/256.f,xs[2]/256.f,xs[3]/256.f);
        pre[sample*w+col+half] = make_float4(ys[0]/256.f,ys[1]/256.f,ys[2]/256.f,ys[3]/256.f);
    }
    // QAT products are exactly 0..127 in units of 1/128. Reserve 255 for invalid rows.
    if (byte_rows) reinterpret_cast<uchar4*>(out)[sample*w+side*half+col] =
        make_uchar4(result[0],result[1],result[2],result[3]);
    else out[sample*w+side*half+col] = make_float4(result[0]/128.f,result[1]/128.f,result[2]/128.f,result[3]/128.f);
}

extern "C" int bulletou_sfnn2_clipped_forward(BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* weights,
    BulletOuCudaCppF32Buffer* bias, BulletOuCudaCppF32Buffer* output, BulletOuCudaCppF32Buffer* cache,
    BulletOuCudaCppI32Buffer* first, BulletOuCudaCppI32Buffer* second,
    BulletOuCudaCppF32Buffer* a, BulletOuCudaCppF32Buffer* b,
    size_t batch, size_t active, size_t width, size_t tw, size_t pieces, size_t ek, size_t shared, int factor, int bytes,
    BulletOuCudaCppF32Buffer* norm, int byte_rows, int float_bits, int reuse) {
    if ((float_bits != 0 && float_bits != 16 && float_bits != 32) || (float_bits && (byte_rows || bytes || width%128)) || (byte_rows && active > 257) || !ctx || !batch || batch > 65536 || !active || active > 4096 || !width || width > 4096 ||
        width % 8 || !tw || tw > width || tw % 8 || !pieces || pieces > 783280 || ek > 783280 - pieces ||
        shared > 1000000 || (factor != 0 && factor != 1) || set_context_device(ctx)) return fail_message("invalid int8 FT shape");
    const size_t n = (pieces + ek) * width + 216720 * tw;
    if (validate_buffer(ctx, weights, n + shared * width + (factor ? 324 * tw : 0), "int8 FT weights") ||
        validate_buffer(ctx, bias, width, "int8 FT bias") || validate_buffer(ctx, cache, float_bits ? n*float_bits/32 : n/4, "clipped FT cache") ||
        validate_i32_buffer(ctx, first, batch*active, "int8 FT first") ||
        validate_i32_buffer(ctx, second, batch*active, "int8 FT second") ||
        validate_buffer(ctx, a, batch*width, "int8 FT output") || validate_buffer(ctx, b, batch*width, "int8 FT output")) return -1;
    if (validate_buffer(ctx, output, batch*width, "int8 FT activation")) return -1;
    if (norm) {
        if (validate_buffer(ctx,norm,width*sfnn2_norm::Parts,"FT pack norm partials")) return -1;
    }
    const auto pack = [&](auto* dst) {
        if (norm) {
            sfnn2_norm::pack_reduce<<<dim3((width/4+63)/64,sfnn2_norm::Parts),64,0,ctx->stream>>>(
                reinterpret_cast<const float4*>(weights->ptr),dst,
                reinterpret_cast<float4*>(norm->ptr),width/4,tw/4,pieces,ek,shared,factor);
        } else {
            sfnn2_pack_forward<<<(n/4+255)/256,256,0,ctx->stream>>>(
                reinterpret_cast<const float4*>(weights->ptr),dst,
                pieces*width/4,216720*tw/4,ek*width/4,shared*width/4,tw/4,factor);
        }
    };
    if (reuse == 2) {
        // Optimizer wrote physical columns. Complete EK and shared terms
        // only after the previous step and all shared updates have finished.
        if (!norm) return fail_message("missing updated FT cache");
        const auto finish = [&](auto* dst) {
            using Output = std::remove_pointer_t<decltype(dst)>;
            sfnn2_norm::pack_reduce<Output,true><<<dim3((width/4+63)/64,sfnn2_norm::Parts),64,0,ctx->stream>>>(
                reinterpret_cast<const float4*>(weights->ptr),dst,
                reinterpret_cast<float4*>(norm->ptr),width/4,tw/4,pieces,ek,shared,factor);
        };
        if (float_bits == 16) finish(reinterpret_cast<Sfnn2ForwardHalf4*>(cache->ptr));
        else if (float_bits) finish(reinterpret_cast<float4*>(cache->ptr));
        else finish(reinterpret_cast<char4*>(cache->ptr));
    } else if (reuse) { /* The window holds FT weights fixed. Bias is read separately below. */ }
    else if (float_bits == 16) pack(reinterpret_cast<Sfnn2ForwardHalf4*>(cache->ptr));
    else if (float_bits) pack(reinterpret_cast<float4*>(cache->ptr));
    else pack(reinterpret_cast<char4*>(cache->ptr));
    if (check_kernel_launch("clipped FT pack")) return -1;
    // The permutation follows the packed weights and is reused by both views.
    const size_t cache_words = float_bits ? n * float_bits / 32 : n / 4;
    const bool grouped = pieces == 73305 && width % 256 == 0 &&
        (float_bits == 32 || (!float_bits && active <= 257 && batch >= 8192)) &&
        cache->len >= cache_words + batch + 46 && !std::getenv("BULLETOU_FT_GROUP_REFERENCE");
    for (int side = 0; side < 2; ++side) {
        const auto* rows = (side ? second : first)->ptr;
        unsigned* order = nullptr;
        if (grouped) {
            auto* counts = reinterpret_cast<unsigned*>(cache->ptr + cache_words);
            order = counts + 46;
            const auto status = cudaMemsetAsync(counts, 0, 46 * sizeof(unsigned), ctx->stream);
            if (status != cudaSuccess) return fail("clear FT group counts", status);
            sfnn2_group_pieces<false><<<(batch+255)/256,256,0,ctx->stream>>>(rows,batch,active,counts,order);
            sfnn2_group_offsets<<<1,1,0,ctx->stream>>>(counts);
            sfnn2_group_pieces<true><<<(batch+255)/256,256,0,ctx->stream>>>(rows,batch,active,counts,order);
        }
        if (float_bits == 32 && grouped) {
            // Consecutive positions in the permutation share a king bin.
            // Keep more of their piece weight reads on the same SM.
            constexpr unsigned warps = 32;
            sfnn2_sum_clipped_pairs<warps><<<dim3((batch+warps-1)/warps,width/256),warps*32,0,ctx->stream>>>(
                rows,reinterpret_cast<const float4*>(cache->ptr),reinterpret_cast<const float4*>(bias->ptr),
                reinterpret_cast<float4*>((side ? b : a)->ptr),reinterpret_cast<float4*>(output->ptr),
                side,batch,active,width/4,tw/4,pieces,ek,order);
        } else if (float_bits) {
            const auto launch = [&](auto* source) {
                sfnn2_sum_clipped_pairs<<<dim3((batch+7)/8,width/128),256,0,ctx->stream>>>(
                    (side ? second : first)->ptr,source,
                    reinterpret_cast<const float2*>(bias->ptr),reinterpret_cast<float2*>((side ? b : a)->ptr),
                    reinterpret_cast<float2*>(output->ptr),side,batch,active,width/2,tw/2,pieces,ek);
            };
            if (float_bits == 16) launch(reinterpret_cast<const __half2*>(cache->ptr));
            else launch(reinterpret_cast<const float2*>(cache->ptr));
        } else if (active <= 257) {
            const auto launch = [&](auto tiled, dim3 grid, int threads) {
                sfnn2_sum_i8_pairs<decltype(tiled)::value><<<grid,threads,0,ctx->stream>>>(
                    (side ? second : first)->ptr, reinterpret_cast<const unsigned*>(cache->ptr), bias->ptr,
                    reinterpret_cast<float4*>((side ? b : a)->ptr), reinterpret_cast<float4*>(output->ptr),
                    side, batch, active, ek, width/4, tw/4, pieces, bytes, byte_rows, order);
            };
            // A warp covers 32 pairs of four columns. Only use full warps.
            if (width % 256 == 0) launch(std::true_type{}, dim3((batch+15)/16,width/256), 512);
            else launch(std::false_type{}, dim3((batch*(width/8)+127)/128), 128);
        } else sfnn2_sum_i8<<<(batch*width/4+255)/256,256,0,ctx->stream>>>((side ? second : first)->ptr,
            reinterpret_cast<const char4*>(cache->ptr), bias->ptr, reinterpret_cast<float4*>((side ? b : a)->ptr),
            batch, active, width/4, tw/4, pieces, ek);
        if (check_kernel_launch("clipped FT sum")) return -1;
    }
    return 0;
}

__global__ void sfnn2_unpack24(const unsigned char* packed, int* output, size_t count) {
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const size_t j=i*3;
    const unsigned v=static_cast<unsigned>(packed[j]) | (static_cast<unsigned>(packed[j+1])<<8) | (static_cast<unsigned>(packed[j+2])<<16);
    output[i]=(v & 0x800000u) ? static_cast<int>(v | 0xff000000u) : static_cast<int>(v);
}

extern "C" int bulletou_sfnn2_packed_upload24(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppI32Buffer* staging, BulletOuCudaCppI32Buffer* output, const unsigned char* host, size_t count) {
    // Host only stages bytes, output only decodes previously staged bytes.
    if (!ctx || (!host && !output) || !count || count > (SIZE_MAX-3)/3 || set_context_device(ctx) ||
        validate_i32_buffer(ctx,staging,(count*3+3)/4,"packed24 staging") ||
        (output && validate_i32_buffer(ctx,output,count,"packed24 output"))) return -1;
    if (host) {
        cudaError_t status=cudaMemcpyAsync(staging->ptr,host,count*3,cudaMemcpyHostToDevice,ctx->stream);
        if (status != cudaSuccess) return fail("packed24 upload",status);
    }
    if (!output) return 0;
    int blocks=0;
    if (block_count_1d(count,256,&blocks,"packed24 unpack")) return -1;
    sfnn2_unpack24<<<blocks,256,0,ctx->stream>>>(reinterpret_cast<const unsigned char*>(staging->ptr),output->ptr,count);
    return check_kernel_launch("packed24 unpack");
}
template<bool HALF_PIECE_CACHE, bool HALF_THREAT_CACHE>
__global__ void sfnn2_packed_ft_accumulate_kernel(const int* indices, const float* weights, const float* bias,
    float* output, size_t batch, size_t active, size_t width, size_t threat_width,
    size_t piece_rows, size_t ek_rows, size_t shared_piece_rows, int has_threat_shared, int fake_quant, int trailing_padding,
    const __half* piece_cache, const __half* threat_cache) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= batch * width) return;
    const size_t sample = i / width, col = i % width;
    const size_t threat_offset = piece_rows * width;
    const size_t ek_offset = threat_offset + 216720 * threat_width;
    const size_t shared_piece_offset = ek_offset + ek_rows * width;
    const size_t shared_threat_offset = shared_piece_offset + shared_piece_rows * width;
    float sum = fake_quant == 2 ? nearbyintf(fminf(32767.0f, fmaxf(-32767.0f, bias[col] * 256.0f)))
        : fake_quant == 1 ? nearbyintf(bias[col] * 256.0f) / 256.0f : bias[col];
    for (size_t a = 0; a < active; ++a) {
        const int index = indices[sample * active + a];
        if (index < 0) { if (trailing_padding) break; else continue; }
        const size_t row = static_cast<size_t>(index);
        if (row < piece_rows) {
            bool fallback = true;
            if constexpr (HALF_PIECE_CACHE) {
                const __half cached = piece_cache[row * width + col];
                if (__half_as_ushort(cached) != 0x7e00u) { sum += __half2float(cached); fallback = false; }
            }
            if (fallback) {
                float value = weights[row * width + col];
                if (shared_piece_rows) value += weights[shared_piece_offset + (row % shared_piece_rows) * width + col];
                sum += sfnn2_packed_weight(value, fake_quant);
            }
        } else if (row < piece_rows + 216720) {
            const size_t within = col % (width / 2), th = threat_width / 2;
            if (within >= th) continue;
            const size_t compact = within + (col >= width / 2 ? th : 0);
            const size_t threat_row = row - piece_rows;
            bool fallback = true;
            if constexpr (HALF_THREAT_CACHE) {
                const __half cached = threat_cache[threat_row * threat_width + compact];
                if (__half_as_ushort(cached) != 0x7e00u) { sum += __half2float(cached); fallback = false; }
            }
            if (fallback) {
                float value = weights[threat_offset + threat_row * threat_width + compact];
                if (has_threat_shared) value += weights[shared_threat_offset + sfnn2_threat_pair(threat_row) * threat_width + compact];
                sum += sfnn2_packed_weight(value, fake_quant);
            }
        } else if (row < piece_rows + 216720 + ek_rows) {
            const float value = weights[ek_offset + (row - piece_rows - 216720) * width + col];
            sum += sfnn2_packed_weight(value, fake_quant);
        } else { output[i] = NAN; return; }
    }
    output[i] = fake_quant == 2 ? static_cast<float>(static_cast<int16_t>(static_cast<int>(sum))) / 256.0f : sum;
}

// Cache the exact FP32 sum of a physical piece row and its shared factorizer.
__global__ void sfnn2_packed_f32_piece_cache_kernel(const float* weights, float* cache,
    size_t piece_rows, size_t width, size_t threat_width, size_t ek_rows, size_t shared_piece_rows) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= piece_rows * width) return;
    size_t row = i / width, col = i % width;
    size_t shared = piece_rows * width + 216720 * threat_width + ek_rows * width;
    float value = weights[i];
    if (shared_piece_rows) value += weights[shared + (row % shared_piece_rows) * width + col];
    cache[i] = value;
}

extern "C" int bulletou_sfnn2_packed_release_f32_piece_cache(BulletOuCudaCppContext* ctx) {
    if (!ctx || set_context_device(ctx)) return fail_message("invalid packed FP32 piece cache release");
    if (ctx->sfnn2_packed_f32_piece_cache) {
        cudaError_t status = cudaFree(ctx->sfnn2_packed_f32_piece_cache);
        if (status != cudaSuccess) return fail("release packed FP32 piece cache", status);
        ctx->sfnn2_packed_f32_piece_cache = nullptr;
        ctx->sfnn2_packed_f32_piece_cache_len = 0;
    }
    return 0;
}

extern "C" int bulletou_sfnn2_packed_prepare_f32_piece_cache(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* weights, size_t batch, size_t piece_rows, size_t width, size_t threat_width,
    size_t ek_rows, size_t shared_piece_rows, int has_threat_shared, int* enabled) {
    if (!ctx || !enabled || (has_threat_shared != 0 && has_threat_shared != 1) || set_context_device(ctx))
        return fail_message("invalid packed FP32 piece cache arguments");
    *enabled = 0;
    if (batch != 65536 || piece_rows != 73305 || width != 1536 || threat_width != 512 || !shared_piece_rows ||
        std::getenv("BULLETOU_PACKED_F32_PIECE_CACHE_REFERENCE") != nullptr ||
        std::getenv("BULLETOU_PACKED_FORWARD_REFERENCE") != nullptr) return 0;
    const size_t n = piece_rows * width;
    const size_t elements = n + 216720 * threat_width + ek_rows * width + shared_piece_rows * width +
        (has_threat_shared ? 324 * threat_width : 0);
    if (validate_buffer(ctx, weights, elements, "packed FP32 piece weights")) return -1;
    if (ctx->sfnn2_packed_f32_piece_cache_len < n) {
        if (ctx->sfnn2_packed_f32_piece_cache) {
            cudaError_t status = cudaFree(ctx->sfnn2_packed_f32_piece_cache);
            if (status != cudaSuccess) return fail("release packed FP32 piece cache", status);
            ctx->sfnn2_packed_f32_piece_cache = nullptr; ctx->sfnn2_packed_f32_piece_cache_len = 0;
        }
        size_t available = 0, total = 0;
        cudaError_t status = cudaMemGetInfo(&available, &total);
        if (status != cudaSuccess) return fail("packed FP32 piece cache memory query", status);
        const size_t bytes = n * sizeof(float);
        if ((available < bytes || available - bytes < 1024ULL * 1024 * 1024) &&
            (ctx->sfnn2_packed_piece_cache || ctx->sfnn2_packed_threat_cache)) {
            if (ctx->sfnn2_packed_piece_cache) {
                status = cudaFree(ctx->sfnn2_packed_piece_cache);
                if (status != cudaSuccess) return fail("release inactive packed piece cache", status);
                ctx->sfnn2_packed_piece_cache = nullptr; ctx->sfnn2_packed_piece_cache_len = 0;
            }
            if (ctx->sfnn2_packed_threat_cache) {
                status = cudaFree(ctx->sfnn2_packed_threat_cache);
                if (status != cudaSuccess) return fail("release inactive packed threat cache", status);
                ctx->sfnn2_packed_threat_cache = nullptr; ctx->sfnn2_packed_threat_cache_len = 0;
            }
            status = cudaMemGetInfo(&available, &total);
            if (status != cudaSuccess) return fail("packed FP32 piece cache memory recheck", status);
        }
        if (available < bytes || available - bytes < 1024ULL * 1024 * 1024) return 0;
        status = cudaMalloc(reinterpret_cast<void**>(&ctx->sfnn2_packed_f32_piece_cache), bytes);
        if (status == cudaErrorMemoryAllocation) { cudaGetLastError(); return 0; }
        if (status != cudaSuccess) return fail("allocate packed FP32 piece cache", status);
        ctx->sfnn2_packed_f32_piece_cache_len = n;
    }
    int blocks = 0;
    if (block_count_1d(n, 256, &blocks, "packed FP32 piece cache")) return -1;
    sfnn2_packed_f32_piece_cache_kernel<<<blocks,256,0,ctx->stream>>>(weights->ptr,ctx->sfnn2_packed_f32_piece_cache,
        piece_rows,width,threat_width,ek_rows,shared_piece_rows);
    if (check_kernel_launch("packed FP32 piece cache")) return -1;
    *enabled = 1;
    return 0;
}

// Adjacent output columns share each sparse feature-index load.
template<bool CACHED, bool CLIP = false>
__global__ void sfnn2_packed_ft_accumulate_eight_kernel(const int* indices, const float* weights, const float* bias,
    float* output, size_t batch, size_t active, size_t width, size_t threat_width,
    size_t piece_rows, size_t ek_rows, size_t shared_piece_rows, int has_threat_shared, int trailing_padding,
    const __half* piece_cache, const __half* threat_cache) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    constexpr size_t LANES = 8;
    const size_t groups = width / LANES;
    if (i >= batch * groups) return;
    const size_t sample = i / groups, col = (i % groups) * LANES;
    const size_t threat_offset = piece_rows * width;
    const size_t ek_offset = threat_offset + 216720 * threat_width;
    const size_t shared_piece_offset = ek_offset + ek_rows * width;
    const size_t shared_threat_offset = shared_piece_offset + shared_piece_rows * width;
    float sum[LANES];
    #pragma unroll
    for (int lane = 0; lane < LANES; ++lane) sum[lane] = sfnn2_packed_weight(bias[col + lane], CACHED ? 1 : 0);
    for (size_t a = 0; a < active; ++a) {
        const int index = indices[sample * active + a];
        if (index < 0) { if (trailing_padding) break; else continue; }
        const size_t row = static_cast<size_t>(index);
        if (row < piece_rows) {
            // Both cache strides and offsets are multiples of eight half values.
            uint4 packed{};
            if constexpr (CACHED)
                packed = *reinterpret_cast<const uint4*>(piece_cache + row * width + col);
            #pragma unroll
            for (int lane = 0; lane < LANES; ++lane) {
                const size_t c = col + lane;
                bool fallback = true;
                if constexpr (CACHED) {
                    const unsigned word = lane < 4 ? (lane < 2 ? packed.x : packed.y)
                                                   : (lane < 6 ? packed.z : packed.w);
                    const __half cached = __ushort_as_half(static_cast<unsigned short>(word >> ((lane & 1) * 16)));
                    if (__half_as_ushort(cached) != 0x7e00u) { sum[lane] += __half2float(cached); fallback = false; }
                }
                if (fallback) {
                    float value = weights[row * width + c];
                    if (shared_piece_rows) value += weights[shared_piece_offset + (row % shared_piece_rows) * width + c];
                    sum[lane] += sfnn2_packed_weight(value, CLIP ? 3 : CACHED ? 1 : 0);
                }
            }
        } else if (row < piece_rows + 216720) {
            const size_t within = col % (width / 2), th = threat_width / 2;
            if (within >= th) continue;
            const size_t compact = within + (col >= width / 2 ? th : 0);
            const size_t threat_row = row - piece_rows;
            // Both cache strides and offsets are multiples of eight half values.
            uint4 packed{};
            if constexpr (CACHED)
                packed = *reinterpret_cast<const uint4*>(threat_cache + threat_row * threat_width + compact);
            #pragma unroll
            for (int lane = 0; lane < LANES; ++lane) {
                const size_t c = compact + lane;
                bool fallback = true;
                if constexpr (CACHED) {
                    const unsigned word = lane < 4 ? (lane < 2 ? packed.x : packed.y)
                                                   : (lane < 6 ? packed.z : packed.w);
                    const __half cached = __ushort_as_half(static_cast<unsigned short>(word >> ((lane & 1) * 16)));
                    if (__half_as_ushort(cached) != 0x7e00u) { sum[lane] += __half2float(cached); fallback = false; }
                }
                if (fallback) {
                    float value = weights[threat_offset + threat_row * threat_width + c];
                    if (has_threat_shared) value += weights[shared_threat_offset + sfnn2_threat_pair(threat_row) * threat_width + c];
                    sum[lane] += sfnn2_packed_weight(value, CLIP ? 3 : CACHED ? 1 : 0);
                }
            }
        } else if (row < piece_rows + 216720 + ek_rows) {
            #pragma unroll
            for (int lane = 0; lane < LANES; ++lane)
                sum[lane] += sfnn2_packed_weight(weights[ek_offset + (row - piece_rows - 216720) * width + col + lane], CLIP ? 3 : CACHED ? 1 : 0);
        } else {
            #pragma unroll
            for (int lane = 0; lane < LANES; ++lane) output[sample * width + col + lane] = NAN;
            return;
        }
    }
    #pragma unroll
    for (int lane = 0; lane < LANES; ++lane) output[sample * width + col + lane] = sum[lane];
}

// Unquantized forward using an exact FP32 piece-factorizer cache.
__global__ void sfnn2_packed_ft_accumulate_eight_f32_kernel(const int* indices, const float* weights, const float* bias,
    float* output, size_t batch, size_t active, size_t width, size_t threat_width,
    size_t piece_rows, size_t ek_rows, size_t shared_piece_rows, int has_threat_shared, int trailing_padding,
    const float* float_piece_cache) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    constexpr size_t LANES = 8;
    const size_t groups = width / LANES;
    if (i >= batch * groups) return;
    const size_t sample = i / groups, col = (i % groups) * LANES;
    const size_t threat_offset = piece_rows * width;
    const size_t ek_offset = threat_offset + 216720 * threat_width;
    const size_t shared_piece_offset = ek_offset + ek_rows * width;
    const size_t shared_threat_offset = shared_piece_offset + shared_piece_rows * width;
    float sum[LANES];
    #pragma unroll
    for (int lane = 0; lane < LANES; ++lane) sum[lane] = bias[col + lane];
    for (size_t a = 0; a < active; ++a) {
        const int index = indices[sample * active + a];
        if (index < 0) { if (trailing_padding) break; else continue; }
        const size_t row = static_cast<size_t>(index);
        if (row < piece_rows) {
            #pragma unroll
            for (int lane = 0; lane < LANES; ++lane)
                sum[lane] += float_piece_cache[row * width + col + lane];
        } else if (row < piece_rows + 216720) {
            const size_t within = col % (width / 2), th = threat_width / 2;
            if (within >= th) continue;
            const size_t compact = within + (col >= width / 2 ? th : 0);
            const size_t threat_row = row - piece_rows;
            #pragma unroll
            for (int lane = 0; lane < LANES; ++lane) {
                const size_t c = compact + lane;
                float value = weights[threat_offset + threat_row * threat_width + c];
                if (has_threat_shared) value += weights[shared_threat_offset + sfnn2_threat_pair(threat_row) * threat_width + c];
                sum[lane] += value;
            }
        } else if (row < piece_rows + 216720 + ek_rows) {
            #pragma unroll
            for (int lane = 0; lane < LANES; ++lane)
                sum[lane] += weights[ek_offset + (row - piece_rows - 216720) * width + col + lane];
        } else {
            #pragma unroll
            for (int lane = 0; lane < LANES; ++lane) output[sample * width + col + lane] = NAN;
            return;
        }
    }
    #pragma unroll
    for (int lane = 0; lane < LANES; ++lane) output[sample * width + col + lane] = sum[lane];
}

extern "C" int bulletou_sfnn2_packed_ft_accumulate(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppI32Buffer* indices, BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppF32Buffer* bias,
    BulletOuCudaCppF32Buffer* output, size_t batch, size_t active, size_t width, size_t threat_width,
    size_t piece_rows, size_t ek_rows, size_t shared_piece_rows, int has_threat_shared, int fake_quant, int trailing_padding,
    int use_piece_cache, int use_threat_cache, int use_f32_piece_cache) {
    if (!ctx || !batch || batch > 65536 || !active || active > 4096 || !width || width > 4096 || width % 2 ||
        !threat_width || threat_width > width || threat_width % 2 || !piece_rows || piece_rows > 783280 ||
        ek_rows > 783280 - piece_rows || shared_piece_rows > 1000000 ||
        (has_threat_shared != 0 && has_threat_shared != 1) || (fake_quant < 0 || fake_quant > 3) ||
        (trailing_padding != 0 && trailing_padding != 1) || (use_piece_cache != 0 && use_piece_cache != 1) ||
        (use_f32_piece_cache != 0 && use_f32_piece_cache != 1) ||
        (use_f32_piece_cache && (fake_quant != 0 || use_piece_cache || use_threat_cache ||
            !ctx->sfnn2_packed_f32_piece_cache || ctx->sfnn2_packed_f32_piece_cache_len < piece_rows * width)) ||
        (use_threat_cache != 0 && use_threat_cache != 1) || (use_threat_cache && !use_piece_cache) ||
        (use_piece_cache && (fake_quant != 1 || !ctx->sfnn2_packed_piece_cache || ctx->sfnn2_packed_piece_cache_len < piece_rows * width)) ||
        (use_threat_cache && (!ctx->sfnn2_packed_threat_cache || ctx->sfnn2_packed_threat_cache_len < 216720 * threat_width)) ||
        weights == output || bias == output || set_context_device(ctx))
        return fail_message("invalid SFNNv20 packed FT dimensions");
    const size_t elements = piece_rows * width + 216720 * threat_width + ek_rows * width +
        shared_piece_rows * width + (has_threat_shared ? 324 * threat_width : 0);
    if (validate_i32_buffer(ctx,indices,batch*active,"packed FT indices") ||
        validate_buffer(ctx,weights,elements,"packed FT weights") || validate_buffer(ctx,bias,width,"packed FT bias") ||
        validate_buffer(ctx,output,batch*width,"packed FT output")) return -1;
    int blocks = 0;
    if (block_count_1d(batch*width,256,&blocks,"SFNNv20 packed FT accumulation")) return -1;
    const bool use_eight = width % 16 == 0 && threat_width % 16 == 0 &&
        ((width == 1536 && threat_width == 512) || std::getenv("BULLETOU_PACKED_FORWARD8") != nullptr) &&
        std::getenv("BULLETOU_PACKED_FORWARD_REFERENCE") == nullptr;
    if (fake_quant == 3 && width % 16 == 0 && threat_width % 16 == 0 &&
        std::getenv("BULLETOU_PACKED_FORWARD_REFERENCE") == nullptr) {
        if (block_count_1d(batch * (width / 8), 256, &blocks, "packed FT clipped accumulation")) return -1;
        sfnn2_packed_ft_accumulate_eight_kernel<false,true><<<blocks,256,0,ctx->stream>>>(indices->ptr,weights->ptr,bias->ptr,
            output->ptr,batch,active,width,threat_width,piece_rows,ek_rows,shared_piece_rows,has_threat_shared,trailing_padding,
            nullptr,nullptr);
    } else if (use_eight && !use_piece_cache && fake_quant == 0) {
        if (block_count_1d(batch * (width / 8), 256, &blocks, "packed FT eight-column accumulation")) return -1;
        if (use_f32_piece_cache)
            sfnn2_packed_ft_accumulate_eight_f32_kernel<<<blocks,256,0,ctx->stream>>>(indices->ptr,weights->ptr,bias->ptr,
                output->ptr,batch,active,width,threat_width,piece_rows,ek_rows,shared_piece_rows,has_threat_shared,trailing_padding,
                ctx->sfnn2_packed_f32_piece_cache);
        else sfnn2_packed_ft_accumulate_eight_kernel<false><<<blocks,256,0,ctx->stream>>>(indices->ptr,weights->ptr,bias->ptr,
                output->ptr,batch,active,width,threat_width,piece_rows,ek_rows,shared_piece_rows,has_threat_shared,trailing_padding,
                nullptr,nullptr);
    } else if (use_eight && use_piece_cache && use_threat_cache) {
        if (block_count_1d(batch * (width / 8), 256, &blocks, "packed FT eight-column accumulation")) return -1;
        sfnn2_packed_ft_accumulate_eight_kernel<true><<<blocks,256,0,ctx->stream>>>(indices->ptr,weights->ptr,bias->ptr,
            output->ptr,batch,active,width,threat_width,piece_rows,ek_rows,shared_piece_rows,has_threat_shared,trailing_padding,
            ctx->sfnn2_packed_piece_cache,ctx->sfnn2_packed_threat_cache);
    } else if (use_threat_cache) sfnn2_packed_ft_accumulate_kernel<true,true><<<blocks,256,0,ctx->stream>>>(indices->ptr,weights->ptr,bias->ptr,
        output->ptr,batch,active,width,threat_width,piece_rows,ek_rows,shared_piece_rows,has_threat_shared,fake_quant,trailing_padding,ctx->sfnn2_packed_piece_cache,ctx->sfnn2_packed_threat_cache);
    else if (use_piece_cache) sfnn2_packed_ft_accumulate_kernel<true,false><<<blocks,256,0,ctx->stream>>>(indices->ptr,weights->ptr,bias->ptr,
        output->ptr,batch,active,width,threat_width,piece_rows,ek_rows,shared_piece_rows,has_threat_shared,fake_quant,trailing_padding,ctx->sfnn2_packed_piece_cache,nullptr);
    else sfnn2_packed_ft_accumulate_kernel<false,false><<<blocks,256,0,ctx->stream>>>(indices->ptr,weights->ptr,bias->ptr,
        output->ptr,batch,active,width,threat_width,piece_rows,ek_rows,shared_piece_rows,has_threat_shared,fake_quant,trailing_padding,nullptr,nullptr);
    return check_kernel_launch("SFNNv20 packed FT accumulation");
}

__global__ void sfnn2_packed_half_piece_cache_kernel(const float* weights, __half* cache,
    size_t piece_rows, size_t width, size_t threat_width, size_t ek_rows, size_t shared_piece_rows) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= piece_rows * width) return;
    const size_t row = i / width, col = i % width;
    const size_t shared_offset = piece_rows * width + 216720 * threat_width + ek_rows * width;
    float value = weights[i];
    if (shared_piece_rows) value += weights[shared_offset + (row % shared_piece_rows) * width + col];
    const float quantized = sfnn2_packed_weight(value, 1);
    const __half packed = __float2half_rn(quantized);
    cache[i] = !isnan(quantized) && __float_as_uint(__half2float(packed)) == __float_as_uint(quantized)
        ? packed : __ushort_as_half(0x7e00u);
}

__global__ void sfnn2_packed_half_threat_cache_kernel(const float* weights, __half* cache,
    size_t piece_rows, size_t width, size_t threat_width, size_t ek_rows, size_t shared_piece_rows, int has_threat_shared);

extern "C" int bulletou_sfnn2_packed_prepare_piece_cache(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* weights, size_t batch, size_t piece_rows, size_t width,
    size_t threat_width, size_t ek_rows, size_t shared_piece_rows, int has_threat_shared, int* enabled) {
    if (!ctx || !enabled || (has_threat_shared != 0 && has_threat_shared != 1) || set_context_device(ctx))
        return fail_message("invalid packed piece cache arguments");
    *enabled = 0;
    const bool supported_width = width == 1024 || width == 1536 || width == 2048 || width == 2304;
    if (batch != 65536 || piece_rows != 73305 || !supported_width ||
        std::getenv("BULLETOU_PACKED_PIECE_CACHE_REFERENCE") != nullptr) return 0;
    const size_t n = piece_rows * width;
    const size_t needed_weights = n + 216720 * threat_width + ek_rows * width + shared_piece_rows * width
        + (has_threat_shared ? 324 * threat_width : 0);
    if (validate_buffer(ctx,weights,needed_weights,"packed FT weights")) return -1;
    if (ctx->sfnn2_packed_piece_cache_len < n) {
        if (ctx->sfnn2_packed_piece_cache) {
            const cudaError_t status = cudaFree(ctx->sfnn2_packed_piece_cache);
            if (status != cudaSuccess) return fail("release packed piece cache", status);
            ctx->sfnn2_packed_piece_cache = nullptr; ctx->sfnn2_packed_piece_cache_len = 0;
        }
        size_t available = 0, total = 0;
        cudaError_t status = cudaMemGetInfo(&available, &total);
        if (status != cudaSuccess) return fail("packed piece cache memory query", status);
        const size_t bytes = n * sizeof(__half);
        if ((available < bytes || available - bytes < 1024ULL * 1024 * 1024) && ctx->sfnn2_packed_f32_piece_cache) {
            if (bulletou_sfnn2_packed_release_f32_piece_cache(ctx)) return -1;
            status = cudaMemGetInfo(&available, &total);
            if (status != cudaSuccess) return fail("packed piece cache memory recheck", status);
        }
        if (available < bytes || available - bytes < 1024ULL * 1024 * 1024) return 0;
        status = cudaMalloc(reinterpret_cast<void**>(&ctx->sfnn2_packed_piece_cache), bytes);
        if (status == cudaErrorMemoryAllocation) { cudaGetLastError(); return 0; }
        if (status != cudaSuccess) return fail("allocate packed piece cache", status);
        ctx->sfnn2_packed_piece_cache_len = n;
    }
    int blocks = 0;
    if (block_count_1d(n, 256, &blocks, "packed piece cache")) return -1;
    sfnn2_packed_half_piece_cache_kernel<<<blocks,256,0,ctx->stream>>>(weights->ptr,ctx->sfnn2_packed_piece_cache,
        piece_rows,width,threat_width,ek_rows,shared_piece_rows);
    if (check_kernel_launch("packed piece cache")) return -1;
    *enabled = 1;
    if (threat_width != 512 || std::getenv("BULLETOU_PACKED_THREAT_CACHE_REFERENCE") != nullptr) return 0;
    const size_t threat_n = 216720 * threat_width;
    if (ctx->sfnn2_packed_threat_cache_len < threat_n) {
        if (ctx->sfnn2_packed_threat_cache) {
            const cudaError_t status = cudaFree(ctx->sfnn2_packed_threat_cache);
            if (status != cudaSuccess) return fail("release packed threat cache", status);
            ctx->sfnn2_packed_threat_cache = nullptr; ctx->sfnn2_packed_threat_cache_len = 0;
        }
        size_t available = 0, total = 0;
        cudaError_t status = cudaMemGetInfo(&available, &total);
        if (status != cudaSuccess) return fail("packed threat cache memory query", status);
        const size_t bytes = threat_n * sizeof(__half);
        if ((available < bytes || available - bytes < 1024ULL * 1024 * 1024) && ctx->sfnn2_packed_f32_piece_cache) {
            if (bulletou_sfnn2_packed_release_f32_piece_cache(ctx)) return -1;
            status = cudaMemGetInfo(&available, &total);
            if (status != cudaSuccess) return fail("packed threat cache memory recheck", status);
        }
        if (available < bytes || available - bytes < 1024ULL * 1024 * 1024) return 0;
        status = cudaMalloc(reinterpret_cast<void**>(&ctx->sfnn2_packed_threat_cache), bytes);
        if (status == cudaErrorMemoryAllocation) { cudaGetLastError(); return 0; }
        if (status != cudaSuccess) return fail("allocate packed threat cache", status);
        ctx->sfnn2_packed_threat_cache_len = threat_n;
    }
    if (block_count_1d(threat_n, 256, &blocks, "packed threat cache")) return -1;
    sfnn2_packed_half_threat_cache_kernel<<<blocks,256,0,ctx->stream>>>(weights->ptr,ctx->sfnn2_packed_threat_cache,
        piece_rows,width,threat_width,ek_rows,shared_piece_rows,has_threat_shared);
    if (check_kernel_launch("packed threat cache")) return -1;
    *enabled = 3;
    return 0;
}

extern "C" int bulletou_test_packed_half_piece_cache(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppF32Buffer* cache,
    size_t piece_rows, size_t width, size_t threat_width, size_t ek_rows, size_t shared_piece_rows) {
    if (!ctx || set_context_device(ctx)) return fail_message("invalid packed half piece cache test");
    const size_t weight_elements = piece_rows * width + 216720 * threat_width + ek_rows * width + shared_piece_rows * width;
    if (validate_buffer(ctx, weights, weight_elements, "packed FT weights") ||
        validate_buffer(ctx, cache, (piece_rows * width + 1)/2, "packed half piece cache")) return -1;
    int blocks = 0;
    if (block_count_1d(piece_rows * width, 256, &blocks, "packed half piece cache")) return -1;
    sfnn2_packed_half_piece_cache_kernel<<<blocks,256,0,ctx->stream>>>(weights->ptr,reinterpret_cast<__half*>(cache->ptr),
        piece_rows,width,threat_width,ek_rows,shared_piece_rows);
    return check_kernel_launch("packed half piece cache test");
}

extern "C" int bulletou_test_packed_ft_half_cached(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppI32Buffer* indices, BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppF32Buffer* bias,
    BulletOuCudaCppF32Buffer* cache, BulletOuCudaCppF32Buffer* output, size_t batch, size_t active,
    size_t width, size_t threat_width, size_t piece_rows, size_t ek_rows, size_t shared_piece_rows, int has_threat_shared) {
    const size_t weight_elements = piece_rows * width + 216720 * threat_width + ek_rows * width + shared_piece_rows * width
        + (has_threat_shared ? 324 * threat_width : 0);
    if (!ctx || set_context_device(ctx) || validate_i32_buffer(ctx,indices,batch*active,"packed FT indices") ||
        validate_buffer(ctx,weights,weight_elements,"packed FT weights") || validate_buffer(ctx,bias,width,"packed FT bias") ||
        validate_buffer(ctx,cache,(piece_rows*width+1)/2,"packed half piece cache") ||
        validate_buffer(ctx,output,batch*width,"packed FT output")) return -1;
    int blocks = 0;
    if (block_count_1d(batch*width,256,&blocks,"packed half cached FT")) return -1;
    sfnn2_packed_ft_accumulate_kernel<true,false><<<blocks,256,0,ctx->stream>>>(indices->ptr,weights->ptr,bias->ptr,
        output->ptr,batch,active,width,threat_width,piece_rows,ek_rows,shared_piece_rows,has_threat_shared,1,1,
        reinterpret_cast<const __half*>(cache->ptr),nullptr);
    return check_kernel_launch("packed half cached FT test");
}

__global__ void sfnn2_packed_half_threat_cache_kernel(const float* weights, __half* cache,
    size_t piece_rows, size_t width, size_t threat_width, size_t ek_rows, size_t shared_piece_rows, int has_threat_shared) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= 216720 * threat_width) return;
    const size_t row = i / threat_width, col = i % threat_width;
    const size_t threat_offset = piece_rows * width;
    const size_t shared_offset = threat_offset + 216720 * threat_width + ek_rows * width + shared_piece_rows * width;
    float value = weights[threat_offset + i];
    if (has_threat_shared) value += weights[shared_offset + sfnn2_threat_pair(row) * threat_width + col];
    const float quantized = sfnn2_packed_weight(value, 1);
    const __half packed = __float2half_rn(quantized);
    cache[i] = !isnan(quantized) && __float_as_uint(__half2float(packed)) == __float_as_uint(quantized)
        ? packed : __ushort_as_half(0x7e00u);
}

extern "C" int bulletou_test_packed_half_threat_cache(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppF32Buffer* cache,
    size_t piece_rows, size_t width, size_t threat_width, size_t ek_rows, size_t shared_piece_rows, int has_threat_shared) {
    const size_t elements = piece_rows * width + 216720 * threat_width + ek_rows * width + shared_piece_rows * width
        + (has_threat_shared ? 324 * threat_width : 0);
    if (!ctx || set_context_device(ctx) || validate_buffer(ctx, weights, elements, "packed FT weights") ||
        validate_buffer(ctx, cache, (216720 * threat_width + 1)/2, "packed half threat cache")) return -1;
    int blocks = 0;
    if (block_count_1d(216720 * threat_width, 256, &blocks, "packed half threat cache")) return -1;
    sfnn2_packed_half_threat_cache_kernel<<<blocks,256,0,ctx->stream>>>(weights->ptr,reinterpret_cast<__half*>(cache->ptr),
        piece_rows,width,threat_width,ek_rows,shared_piece_rows,has_threat_shared);
    return check_kernel_launch("packed half threat cache test");
}

extern "C" int bulletou_test_packed_ft_both_cached(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppI32Buffer* indices, BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppF32Buffer* bias,
    BulletOuCudaCppF32Buffer* piece_cache, BulletOuCudaCppF32Buffer* threat_cache, BulletOuCudaCppF32Buffer* output,
    size_t batch, size_t active, size_t width, size_t threat_width, size_t piece_rows, size_t ek_rows,
    size_t shared_piece_rows, int has_threat_shared) {
    const size_t elements = piece_rows * width + 216720 * threat_width + ek_rows * width + shared_piece_rows * width
        + (has_threat_shared ? 324 * threat_width : 0);
    if (!ctx || set_context_device(ctx) || validate_i32_buffer(ctx, indices, batch*active, "packed FT indices") ||
        validate_buffer(ctx, weights, elements, "packed FT weights") || validate_buffer(ctx, bias, width, "packed FT bias") ||
        validate_buffer(ctx, piece_cache, (piece_rows*width+1)/2, "packed half piece cache") ||
        validate_buffer(ctx, threat_cache, (216720*threat_width+1)/2, "packed half threat cache") ||
        validate_buffer(ctx, output, batch*width, "packed FT output")) return -1;
    int blocks = 0;
    if (block_count_1d(batch*width,256,&blocks,"packed both cached FT")) return -1;
    if (width % 16 == 0 && threat_width % 16 == 0 && std::getenv("BULLETOU_PACKED_FORWARD8") != nullptr) {
        if (block_count_1d(batch*(width/8),256,&blocks,"packed eight cached FT")) return -1;
        sfnn2_packed_ft_accumulate_eight_kernel<true><<<blocks,256,0,ctx->stream>>>(indices->ptr,weights->ptr,bias->ptr,
            output->ptr,batch,active,width,threat_width,piece_rows,ek_rows,shared_piece_rows,has_threat_shared,1,
            reinterpret_cast<const __half*>(piece_cache->ptr),reinterpret_cast<const __half*>(threat_cache->ptr));
    } else sfnn2_packed_ft_accumulate_kernel<true,true><<<blocks,256,0,ctx->stream>>>(indices->ptr,weights->ptr,bias->ptr,
        output->ptr,batch,active,width,threat_width,piece_rows,ek_rows,shared_piece_rows,has_threat_shared,1,1,
        reinterpret_cast<const __half*>(piece_cache->ptr),reinterpret_cast<const __half*>(threat_cache->ptr));
    return check_kernel_launch("packed both cached FT test");
}

extern "C" int bulletou_test_packed_ft_f32_cached(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppI32Buffer* indices, BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppF32Buffer* bias,
    BulletOuCudaCppF32Buffer* cache, BulletOuCudaCppF32Buffer* output,
    size_t batch, size_t active, size_t width, size_t threat_width, size_t piece_rows, size_t ek_rows,
    size_t shared_piece_rows, int has_threat_shared) {
    if (!ctx || width % 16 || threat_width % 16 || set_context_device(ctx)) return fail_message("invalid FP32 cache test");
    const size_t n = piece_rows * width;
    const size_t elements = n + 216720 * threat_width + ek_rows * width + shared_piece_rows * width +
        (has_threat_shared ? 324 * threat_width : 0);
    if (validate_i32_buffer(ctx,indices,batch*active,"FP32 cache test indices") ||
        validate_buffer(ctx,weights,elements,"FP32 cache test weights") ||
        validate_buffer(ctx,bias,width,"FP32 cache test bias") || validate_buffer(ctx,cache,n,"FP32 cache test cache") ||
        validate_buffer(ctx,output,batch*width,"FP32 cache test output")) return -1;
    int blocks = 0;
    if (block_count_1d(n,256,&blocks,"FP32 cache test prepare")) return -1;
    sfnn2_packed_f32_piece_cache_kernel<<<blocks,256,0,ctx->stream>>>(weights->ptr,cache->ptr,
        piece_rows,width,threat_width,ek_rows,shared_piece_rows);
    if (check_kernel_launch("FP32 cache test prepare")) return -1;
    if (block_count_1d(batch*(width/8),256,&blocks,"FP32 cache test forward")) return -1;
    sfnn2_packed_ft_accumulate_eight_f32_kernel<<<blocks,256,0,ctx->stream>>>(indices->ptr,weights->ptr,bias->ptr,
        output->ptr,batch,active,width,threat_width,piece_rows,ek_rows,shared_piece_rows,has_threat_shared,1,
        cache->ptr);
    return check_kernel_launch("FP32 cache test forward");
}

__global__ void sfnn2_prepare_gather(const float* upstream, float* bias, size_t batch, size_t width,
    int compute_bias, unsigned long long* half_counts, __half* half_values) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= batch * width) return;
    const float grad = upstream[i];
    if (compute_bias) atomicAdd(bias + i % width, grad);
    if (half_values)
        half_values[i] = sfnn_scaled_half_gradient(grad, 16384.f * batch, half_counts);
}

// Gradient of unquantized preactivation; caller clears gradient buffers first.
// Multiple positions and features can address the same row, hence atomics.
__global__ void sfnn2_packed_ft_backward_kernel(const int* indices, const float* upstream,
    float* gradients, float* bias_gradient, size_t batch, size_t active, size_t width,
    size_t threat_width, size_t piece_rows, size_t ek_rows, size_t shared_piece_rows, int has_threat_shared,
    int half_grad, unsigned long long* half_grad_counts, int trailing_padding, int defer_shared, int gather_piece,
    __half* gathered_half_grad, int compute_bias) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= batch * width) return;
    const size_t sample = i / width, col = i % width;
    const size_t threat_offset = piece_rows * width;
    const size_t ek_offset = threat_offset + 216720 * threat_width;
    const size_t shared_piece_offset = ek_offset + ek_rows * width;
    const size_t shared_threat_offset = shared_piece_offset + shared_piece_rows * width;
    const float bias_grad = upstream[i];
    if (compute_bias) atomicAdd(bias_gradient + col, bias_grad);
    const float scale = 16384.0f * static_cast<float>(batch);
    float grad = bias_grad;
    if (half_grad) {
        const __half rounded = sfnn_scaled_half_gradient(bias_grad, scale, half_grad_counts);
        if (gathered_half_grad) gathered_half_grad[i] = rounded;
        grad = __half2float(rounded) / scale;
    }
    for (size_t a = 0; a < active; ++a) {
        const int index = indices[sample * active + a];
        if (index < 0) { if (trailing_padding) break; else continue; }
        const size_t row = static_cast<size_t>(index);
        if (row < piece_rows) {
            if (gather_piece) continue;
            atomicAdd(gradients + row * width + col, grad);
            if (shared_piece_rows && !defer_shared) atomicAdd(gradients + shared_piece_offset + (row % shared_piece_rows) * width + col, grad);
        } else if (row < piece_rows + 216720) {
            const size_t within = col % (width / 2), th = threat_width / 2;
            if (within >= th) continue;
            const size_t compact = within + (col >= width / 2 ? th : 0);
            const size_t threat_row = row - piece_rows;
            atomicAdd(gradients + threat_offset + threat_row * threat_width + compact, grad);
            if (has_threat_shared && !defer_shared) atomicAdd(gradients + shared_threat_offset + sfnn2_threat_pair(threat_row) * threat_width + compact, grad);
        } else if (row < piece_rows + 216720 + ek_rows) {
            atomicAdd(gradients + ek_offset + (row - piece_rows - 216720) * width + col, grad);
        } else { atomicAdd(bias_gradient + col, NAN); return; }
    }
}

// Each warp covers 32 adjacent columns or pairs in one feature row.
// Heavy Threat rows can have tens of thousands of positions. Keep the
// four existing FP32 accumulation chains but give each its own warp.
// Group nearby feature rows by length so warps in the same block
// finish together. Only the row scheduling changes, never the order of
// positions summed within a row. The final bin is reserved for empty rows.
constexpr unsigned Sfnn2RowGroup = 1024;
__global__ void sfnn2_order_rows(const int* offsets, int* order, unsigned rows) {
    constexpr int N = Sfnn2RowGroup / 256;
    __shared__ unsigned bins[64];
    const unsigned tid = threadIdx.x;
    if (tid < 64) bins[tid] = 0;
    __syncthreads();
    unsigned ranks[N], keys[N];
    const unsigned base = blockIdx.x * (N*256);
    #pragma unroll
    for (int j=0;j<N;++j) {
        const unsigned r = base + j*256 + tid;
        if (r < rows) {
            // Subdivide each power-of-two range into quarters using the
            // two bits below the leading one. Saturate the longest rows.
            const unsigned count = offsets[r+1] - offsets[r];
            unsigned key = 63;
            if (count) {
                const unsigned zeros = __clz(count);
                const unsigned quarter = ((count << zeros) >> 29) & 3u;
                key = 62u - min(62u, 4u*(31u-zeros) + quarter);
            }
            keys[j] = key;
            ranks[j] = atomicAdd(bins+key,1u);
        }
    }
    __syncthreads();
    if (tid < 32) {
        unsigned prior = 0;
        #pragma unroll
        for (unsigned i=0; i<64; i+=32) {
            const unsigned count = bins[i+tid];
            unsigned sum = count;
            for (int d=1; d<32; d*=2) {
                const unsigned value = __shfl_up_sync(0xffffffffu, sum, d);
                if (tid >= d) sum += value;
            }
            bins[i+tid] = prior + sum - count;
            prior += __shfl_sync(0xffffffffu, sum, 31);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int j=0;j<N;++j) {
        const unsigned r = base + j*256 + tid;
        if (r < rows) order[base + bins[keys[j]] + ranks[j]] = r;
    }
}

// Threat lists contain at most 216720 rows. Carry the overwrite flag
// with the row index to avoid a dependent load in long reductions.
constexpr unsigned Sfnn2Overwrite = 1u << 30;
struct Sfnn2GatherView {
    bool first;
    const int* active;
    __device__ bool overwrite(unsigned row) const {
        return first || (active && active[row] == 2);
    }
    __device__ int encode(unsigned row) const {
        return row | (overwrite(row) ? Sfnn2Overwrite : 0u);
    }
};

constexpr unsigned Sfnn2LongRow = 128;
constexpr unsigned Sfnn2LongGrid = 1024;
template<bool Half, bool Sampled, bool Scalar, bool Long, bool Weighted = false, bool DenseTiled = false, bool WarpPositions = false>
__device__ __forceinline__ void sfnn2_gather_row(unsigned block, const float* input, const __half2* half_input,
    const int* positions, const int* offsets, float* output, unsigned width, unsigned tw, unsigned rows,
    float scale, const float* factors, Sfnn2GatherView view, unsigned tile_batch, int* long_rows, const int* order) {
    // Traverse a narrow slice of the batch across many feature rows. This
    // reuses activation gradients in L2 without changing the reduction order.
    const unsigned entry = Long ? long_rows[1 + block] : block * blockDim.y + threadIdx.y;
    unsigned row = Long ? entry & ~Sfnn2Overwrite : entry;
    const unsigned col = blockIdx.y * blockDim.x + threadIdx.x;
    static_assert(!Scalar || !Half);
    constexpr unsigned lanes = Scalar ? 1 : 2;
    if (row >= rows || col >= tw / lanes) return;
    if (!Long && order) row = order[row];
    const int begin = offsets[row], end = offsets[row+1];
    if (begin == end) return;
    if constexpr (!Long) {
        if (long_rows && end - begin >= Sfnn2LongRow) {
            if (!col) long_rows[1 + atomicAdd(long_rows, 1)] = view.encode(row);
            return;
        }
    }
    const unsigned src = col < tw/(2*lanes) ? col : col + (width-tw)/(2*lanes);
    // The activation producer always tiles 64 floats, independent of load width.
    constexpr unsigned tile = 64/lanes;
    const unsigned pitch = tile_batch ? tile : width/lanes;
    const unsigned origin = tile_batch ? (src/tile)*tile_batch*tile + src%tile : src;
    static_assert(!Weighted || (Sampled && Half));
    const auto load = [&](unsigned index) {
        unsigned pos;
        float factor;
        if constexpr (Weighted) {
            const int2 pair = reinterpret_cast<const int2*>(positions)[index];
            pos = pair.x;
            factor = __int_as_float(pair.y);
        } else {
            pos = positions[index];
            if constexpr (Sampled) factor = factors[pos];
        }
        const unsigned i = (Weighted ? pos : pos*pitch) + origin;
        float2 g;
        if constexpr (Scalar) g = make_float2(input[i],0.f);
        else if constexpr (Half) g = __half22float2(half_input[i]);
        else g = reinterpret_cast<const float2*>(input)[i];
        if constexpr (Weighted) {
            // The pair already includes the exact power-of-two loss scale.
            g.x = __fmul_rn(g.x, factor);
            g.y = __fmul_rn(g.y, factor);
        } else if constexpr (Sampled) {
            // Match the original FP32 scaling before accumulation, including
            // its rounding. The batch-size guard makes scale a power of two.
            const float f = factor;
            g.x = __fmul_rn(g.x*scale,f);
            g.y = __fmul_rn(g.y*scale,f);
        }
        return g;
    };
    // Each lane supplies one position for a complete 64-column FP32 tile.
    const auto broadcast_pair = [&](unsigned base, int lane) {
        const unsigned offset = __shfl_sync(0xffffffffu, base, lane) + origin;
        return reinterpret_cast<const float2*>(input)[offset];
    };
    float2 accum[4] = {};
    if constexpr (Long) {
        const unsigned chain = threadIdx.y;
        // One warp per original chain, including the sequential tail on chain zero.
        const int stop = end - (end - begin) % 4;
        float2 sum = {};
        int k = begin + chain;
        if constexpr (Weighted) {
            // A full warp supplies 32 position/scale pairs from its own
            // chain. Test the common span so all four chains stay in bounds.
            for (; stop - (k - static_cast<int>(chain)) >= 128; k += 128) {
                const int2 pair = reinterpret_cast<const int2*>(positions)[k + 4*threadIdx.x];
                #pragma unroll
                for (int j=0; j<32; ++j) {
                    const unsigned offset = __shfl_sync(0xffffffffu, pair.x, j);
                    const float factor = __int_as_float(__shfl_sync(0xffffffffu, pair.y, j));
                    const float2 g = __half22float2(half_input[offset + origin]);
                    sum.x += __fmul_rn(g.x, factor);
                    sum.y += __fmul_rn(g.y, factor);
                }
            }
        }
        if constexpr (!Half && !Sampled && !Scalar) {
            // Long rows launch four full warps, one per reduction chain.
            // Test the common span, not the lane index of the last element.
            for (; stop - (k - static_cast<int>(chain)) >= 128; k += 128) {
                const unsigned base = positions[k + 4*threadIdx.x] * pitch;
                #pragma unroll
                for (int j=0; j<32; ++j) {
                    const float2 g = broadcast_pair(base, j);
                    sum.x += g.x;
                    sum.y += g.y;
                }
            }
        }
        for (; k + 31 < stop; k += 32) {
            #pragma unroll
            for (int j = 0; j < 32; j += 4) {
                const float2 g = load(k+j);
                sum.x += g.x;
                sum.y += g.y;
            }
        }
        for (; k < stop; k += 4) {
            const float2 g = load(k);
            sum.x += g.x;
            sum.y += g.y;
        }
        if (!chain) for (int j = stop; j < end; ++j) {
            const float2 g = load(j);
            sum.x += g.x;
            sum.y += g.y;
        }
        __shared__ float2 partial[4][32];
        partial[chain][threadIdx.x] = sum;
        __syncthreads();
        if (chain) return;
        #pragma unroll
        for (int j=0; j<4; ++j) accum[j] = partial[j][threadIdx.x];
    } else {
        int k = begin;
        // Overlap indirect loads on long rows. Narrow loads allow a larger
        // group. Keep the same four accumulation chains and tail order.
        constexpr int chunk = DenseTiled ? 24 : (Scalar ? 32 : (Weighted ? 8 : (Half ? 16 : 12)));
        // A dense tile contains exactly one float2 per lane. Load 32
        // positions together, then broadcast their offsets in list order.
        // Keep the four FP32 accumulation chains and sequential tail.
        if constexpr (WarpPositions) {
            static_assert(DenseTiled && !Half && !Scalar && !Sampled);
            for (; k + 31 < end; k += 32) {
                const unsigned base = positions[k + threadIdx.x] * pitch;
                #pragma unroll 32
                for (int j = 0; j < 32; ++j) {
                    const float2 g = broadcast_pair(base, j);
                    accum[j%4].x += g.x;
                    accum[j%4].y += g.y;
                }
            }
            // Share the last 1..31 positions too. All lanes participate,
            // but only valid lanes read a position or act as a source.
            if (k < end) {
                const int lane = k + threadIdx.x;
                const unsigned base = lane < end ? positions[lane] * pitch : 0;
                const int count = (end - k) & ~3;
                #pragma unroll 2
                for (int j = 0; j < count; j += 4) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 g = broadcast_pair(base, j + q);
                        accum[q].x += g.x;
                        accum[q].y += g.y;
                    }
                }
                // As in the scalar scan, leftovers all go to chain zero.
                for (int j = count; j < end - k; ++j) {
                    const float2 g = broadcast_pair(base, j);
                    accum[0].x += g.x;
                    accum[0].y += g.y;
                }
                k = end;
            }
        }
        if constexpr (Weighted) {
            // In paired, tiled gradients each warp owns one 64-column slice.
            // Read 32 position/factor pairs together, then broadcast each pair
            // in list order. The ordinary loads below handle the tail and
            // layouts where a partial warp could have returned above.
            if (tile_batch && tw % 64 == 0) {
                for (; k + 31 < end; k += 32) {
                    const int2 pair = reinterpret_cast<const int2*>(positions)[k + threadIdx.x];
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const unsigned offset = __shfl_sync(0xffffffffu, pair.x, j);
                        const float factor = __int_as_float(__shfl_sync(0xffffffffu, pair.y, j));
                        const float2 g = __half22float2(half_input[offset + origin]);
                        accum[j%4].x += __fmul_rn(g.x, factor);
                        accum[j%4].y += __fmul_rn(g.y, factor);
                    }
                }
            }
        }
        for (; k + chunk - 1 < end; k += chunk) {
            #pragma unroll
            for (int j = 0; j < chunk; ++j) {
                const float2 g = load(k+j);
                accum[j%4].x += g.x;
                accum[j%4].y += g.y;
            }
        }
        for (; k + 3 < end; k += 4) {
            #pragma unroll
            for (int j=0; j<4; ++j) {
                const float2 g = load(k+j);
                accum[j].x += g.x;
                accum[j].y += g.y;
            }
        }
        for (; k < end; ++k) {
            const float2 g = load(k);
            accum[0].x += g.x;
            accum[0].y += g.y;
        }
    }
    const bool overwrite = Long ? (entry & Sfnn2Overwrite) != 0 : view.overwrite(row);
    if constexpr (Sampled) scale = 1.f;
    float* out = output + row*tw + col*lanes;
    // The runner clears the whole gradient buffer before the first
    // perspective. Preserve the FP32 add (including signed zero) while
    // avoiding an unnecessary global load. Empty rows were skipped above.
    if constexpr (Scalar) {
        const float prev = overwrite ? 0.f : *out;
        *out = prev + ((accum[0].x+accum[1].x)+(accum[2].x+accum[3].x))*scale;
    } else {
        float2& pair = *reinterpret_cast<float2*>(out);
        const float2 prev = overwrite ? make_float2(0.f, 0.f) : pair;
        pair.x = prev.x + ((accum[0].x+accum[1].x)+(accum[2].x+accum[3].x))*scale;
        pair.y = prev.y + ((accum[0].y+accum[1].y)+(accum[2].y+accum[3].y))*scale;
    }
}

template<bool Half, bool Sampled, bool Scalar, bool Long, bool Weighted = false>
__global__ void sfnn2_gather_rows(const float* input, const __half2* half_input,
    const int* positions, const int* offsets, float* output, unsigned width, unsigned tw, unsigned rows,
    float scale, const float* factors, Sfnn2GatherView view, unsigned tile_batch, int* long_rows, const int* order) {
    if constexpr (!Long) {
        // Keep the common path free of the grid-stride loop and its registers.
        sfnn2_gather_row<Half,Sampled,Scalar,false,Weighted>(blockIdx.x, input, half_input, positions, offsets, output,
            width, tw, rows, scale, factors, view, tile_batch, long_rows, order);
    } else {
        // The long-row list is immutable during this kernel. Each block
        // handles another row only when the list exceeds the grid limit.
        const unsigned count = static_cast<unsigned>(long_rows[0]);
        for (unsigned block = blockIdx.x; block < count; block += gridDim.x) {
            sfnn2_gather_row<Half,Sampled,Scalar,true,Weighted>(block, input, half_input, positions, offsets, output,
                width, tw, rows, scale, factors, view, tile_batch, long_rows, order);
            // All four warps must finish reading partial sums before reuse.
            if (block + gridDim.x < count) __syncthreads();
        }
    }
}


// A larger block reuses each 64-column gradient tile across nearby
// feature rows. The unroll is a multiple of the four reduction chains.
constexpr unsigned Sfnn2DenseWarps = 24;
template<bool WarpPositions>
__global__ __launch_bounds__(32 * Sfnn2DenseWarps)
void sfnn2_gather_tiled_pieces(const float* input, const int* positions, const int* offsets,
    float* output, unsigned width, unsigned rows, Sfnn2GatherView view, unsigned batch, const int* order) {
    sfnn2_gather_row<false,false,false,false,false,true,WarpPositions>(blockIdx.x,input,nullptr,positions,offsets,
        output,width,width,rows,1.f,nullptr,view,batch,nullptr,order);
}

// After scattering, the inverse counts are scratch. Two counters precede
// a single array: frequent rows grow from the front, short rows from the
// back. Each nonempty row occupies exactly one slot, regardless of width.
__global__ void sfnn2_partition_threat_rows(const int* offsets, int* lists, unsigned rows, Sfnn2GatherView view) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const unsigned n = offsets[row+1] - offsets[row];
    if (n >= Sfnn2LongRow) lists[2 + atomicAdd(lists+1,1)] = view.encode(row);
    else if (n) lists[rows+1 - atomicAdd(lists,1)] = row;
}

template<bool Half, bool Sampled>
__global__ void sfnn2_gather_short_rows(const float* input, const __half2* half_input,
    const int* positions, const int* offsets, float* output, unsigned width, unsigned tw,
    unsigned rows, float scale, const float* factors, Sfnn2GatherView view, unsigned tile_batch,
    const int* lists) {
    const unsigned count = lists[0];
    const int* order = lists + 2 + rows - count;
    for (unsigned block = blockIdx.x; block * blockDim.y < count; block += gridDim.x)
        sfnn2_gather_row<Half,Sampled,false,false>(block, input, half_input, positions, offsets,
            output, width, tw, count, scale, factors, view, tile_batch, nullptr, order);
}

// Preserve the inverse index order. A single aligned load now supplies the
// position and its exact FP32 sampling factor for every pair of columns.
__global__ void sfnn2_pair_sample_factors(const int* positions, const int* end, const float* factors,
    int2* pairs, unsigned pitch, float scale) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= *end) return;
    const int pos = positions[i];
    // Reuse the half2 offset and corrected scale for all FT columns.
    // Packed half gradients require a power-of-two batch. Scaling either
    // operand is exact here: retained factors are >= 1, and even the
    // smallest nonzero half remains normal in FP32 after unscaling.
    pairs[i] = make_int2(pos * pitch, __float_as_int(factors[pos] * scale));
}

// Input rows and weight offsets differ after the partial-width section.
// Use this same layout for either precision, with or without sampling.
template<bool Sampled>
int gather_ft_sections(BulletOuCudaCppContext* ctx, const float* input, const __half* rounded,
    float* gradients, const float* factors, size_t batch, size_t width, size_t tw, size_t pieces, size_t ek,
    bool first_view, bool tiled = false, bool prescaled = false, const int2* weighted = nullptr, size_t paired_rows = 0, const int* merged = nullptr) {
    const bool split_threat = batch >= 2048 && tw % 64 == 0 &&
        !std::getenv("BULLETOU_FT_GATHER_REFERENCE");
    const size_t tile_rows = paired_rows ? paired_rows : (tiled ? batch : 0);
    const auto launch = [&](auto mode, size_t start, size_t offset, size_t rows, size_t stride) {
        const Sfnn2GatherView view{first_view, merged ? merged+start : nullptr};
        if (!rows) return;
        // Amortize scheduling on large batches. Dense FP32 sections
        // benefit from more warps per block to reuse the same gradients.
        const int tile = batch < 32768 ? 4 : (!decltype(mode)::value && rows <= 2*batch ? 32 : 16);
        dim3 threads(32,tile);
        if constexpr (Sampled && decltype(mode)::value) {
            // Share each sampled row's indices and factors across more warps.
            // Use fewer columns per row for sparser sections.
            if (batch >= 32768 && stride >= 128)
                threads = rows <= 2*batch && stride >= 256 ? dim3(128,4) : dim3(64,8);
        }
        if constexpr (decltype(mode)::value) {
            // Sparse FP16 sections have uneven row lengths. Smaller blocks
            // retire sooner instead of waiting for the slowest of 16 warps.
            if (batch >= 32768 && rows > 2*batch)
                threads.y = 256 / threads.x;
        }
        // Reuse the consumed counts before building the Threat row lists.
        int* order = nullptr;
        if (start == 0 && batch >= 32768 && rows >= Sfnn2RowGroup && stride >= 128 &&
            ctx->sfnn_inverse_counts_len > rows && !std::getenv("BULLETOU_FT_GATHER_REFERENCE")) {
            order = ctx->sfnn_inverse_counts + 1;
            sfnn2_order_rows<<<(rows + Sfnn2RowGroup - 1) / Sfnn2RowGroup,256,0,ctx->stream>>>(
                ctx->sfnn_inverse_offsets, order, rows);
            threads = Sampled && decltype(mode)::value ? dim3(64,8) : dim3(32,16);
        }
        if constexpr (!Sampled && !decltype(mode)::value) {
            // Warp broadcasts require all 32 lanes to be active. Shorter
            // prescaled lists retain their original vector gather.
            if (order && tiled && rows <= 2*batch &&
                (prescaled || (width % 64 == 0 && !std::getenv("BULLETOU_FT_POSITION_REFERENCE")))) {
                const dim3 blocks((rows+Sfnn2DenseWarps-1)/Sfnn2DenseWarps, (width+63)/64);
                const auto gather = [&](auto broadcast) {
                    sfnn2_gather_tiled_pieces<decltype(broadcast)::value>
                        <<<blocks,dim3(32,Sfnn2DenseWarps),0,ctx->stream>>>(
                            input,ctx->sfnn_inverse_positions,ctx->sfnn_inverse_offsets,
                            gradients,width,rows,view,batch,order);
                };
                if (prescaled) gather(std::false_type{});
                else gather(std::true_type{});
                return;
            }
        }
        if constexpr (Sampled && decltype(mode)::value) {
            if (weighted && start == 0) {
                constexpr unsigned warps = 8;
                const dim3 blocks((rows+warps-1)/warps, (stride+63)/64);
                sfnn2_gather_rows<true,true,false,false,true><<<blocks,dim3(32,warps),0,ctx->stream>>>(
                    input,reinterpret_cast<const __half2*>(rounded),
                    reinterpret_cast<const int*>(weighted),ctx->sfnn_inverse_offsets,
                    gradients,width,stride,rows,1.f,nullptr,view,tile_rows,nullptr,order);
                return;
            }
        }
        const auto dispatch = [&](auto scalar) {
            constexpr bool single = decltype(scalar)::value;
            const size_t cols = single ? stride : stride/2;
            const dim3 blocks((rows + threads.y - 1) / threads.y, (cols + threads.x - 1) / threads.x);
            // Scatter has consumed the inverse counts. The next index build
            // clears them again. Each listed row owns >= Sfnn2LongRow slots.
            const size_t limit = std::min(rows, ctx->sfnn_inverse_positions_len / Sfnn2LongRow);
            const bool split = split_threat && start == pieces && limit && ctx->sfnn_inverse_counts_len > rows;
            int* list = split ? ctx->sfnn_inverse_counts : nullptr;
            const float scale = rounded ? 1.f/(16384.f*batch) : 1.f;
            if (split && !single && batch >= 8192 && stride >= 256 && ctx->sfnn_inverse_counts_len >= rows + 2) {
                sfnn2_partition_threat_rows<<<(rows+255)/256,256,0,ctx->stream>>>(
                    ctx->sfnn_inverse_offsets+start,list,rows,view);
                // One warp per 64-column tile for sampled half gradients.
                // Keep the narrow position list and avoid coupling two warps
                // on a short row. The long kernel uses its own geometry.
                dim3 short_threads = threads;
                if constexpr (Sampled && decltype(mode)::value) {
                    if (weighted) short_threads = dim3(32,12);
                }
                const dim3 groups(std::min(4096u,static_cast<unsigned>((rows+short_threads.y-1)/short_threads.y)),
                    (cols+short_threads.x-1)/short_threads.x);
                sfnn2_gather_short_rows<decltype(mode)::value,Sampled><<<groups,short_threads,0,ctx->stream>>>(
                    input,reinterpret_cast<const __half2*>(rounded),
                    ctx->sfnn_inverse_positions,ctx->sfnn_inverse_offsets+start,
                    gradients+offset,width,stride,rows,scale,factors,view,tile_rows,list);
                ++list;
            } else sfnn2_gather_rows<decltype(mode)::value,Sampled,single,false><<<blocks,threads,0,ctx->stream>>>(
                input,reinterpret_cast<const __half2*>(rounded),
                ctx->sfnn_inverse_positions,ctx->sfnn_inverse_offsets+start,
                gradients+offset,width,stride,rows,scale,factors,view,tile_rows,list,order);
            if (split) {
                const dim3 groups(std::min(Sfnn2LongGrid, static_cast<unsigned>(limit)), static_cast<unsigned>(cols/32));
                // Long rows reuse each factor across the full column tile.
                // Short rows keep the smaller, unpaired position stream.
                if constexpr (Sampled && decltype(mode)::value && !single) {
                    if (weighted) {
                        sfnn2_gather_rows<true,true,false,true,true><<<groups,dim3(32,4),0,ctx->stream>>>(
                            input,reinterpret_cast<const __half2*>(rounded),
                            reinterpret_cast<const int*>(weighted),ctx->sfnn_inverse_offsets+start,
                            gradients+offset,width,stride,rows,1.f,nullptr,view,tile_rows,list,nullptr);
                        return;
                    }
                }
                sfnn2_gather_rows<decltype(mode)::value,Sampled,single,true><<<groups,dim3(32,4),0,ctx->stream>>>(
                    input,reinterpret_cast<const __half2*>(rounded),
                    ctx->sfnn_inverse_positions,ctx->sfnn_inverse_offsets+start,
                    gradients+offset,width,stride,rows,scale,factors,view,tile_rows,list,nullptr);
            }
        };
        // For tiled FP32 gradients, narrow the working set on dense piece
        // rows. Both tiled and row-major Threat inputs split long rows;
        // use pairs to amortize index loads and smaller blocks for the tail.
        if constexpr (!Sampled && !decltype(mode)::value) {
            if (batch >= 32768 && stride >= 128) {
                // Prescaled samples have shorter rows. Keep paired loads
                // for those rows even when the input is tiled.
                if (tiled && !prescaled && start == 0) return dispatch(std::true_type{});
                if (split_threat && start == pieces) threads.y = 8;
                else if (rows > 2*batch) return dispatch(std::true_type{});
            }
        }
        dispatch(std::false_type{});
    };
    auto run = [&](auto mode) -> int {
        launch(mode,0,0,pieces,width);
        // The piece ordering scratch is now free for both list counters.
        if (split_threat && memset_i32_async(ctx, ctx->sfnn_inverse_counts, 2, 0, "clear FT row counts")) return -1;
        launch(mode,pieces,pieces*width,216720,tw);
        launch(mode,pieces+216720,pieces*width+216720*tw,ek,width);
        return check_kernel_launch("packed FT section gather");
    };
    return rounded ? run(std::true_type{}) : run(std::false_type{});
}

__global__ void sfnn2_prepare_second_view(float4*, int*, const int*, unsigned, unsigned, unsigned, unsigned);

int gather_sampled_ft(BulletOuCudaCppContext* ctx, const int* indices, float* input, float* gradients,
    const float* factors, size_t batch, size_t active, size_t width, size_t tw, size_t pieces, size_t ek, bool half, bool first_view, int* active_rows, bool tiled, int2* pairs, bool merge_active,
    const int* second, float* paired_factors, const float* keep) {
    const size_t index_rows = pairs ? 2*batch : batch;
    const size_t rows = pieces+216720+ek;
    if (launch_sfnn_build_inverse_index(ctx,indices,index_rows,active,rows,active_rows,!first_view,merge_active,
            second,second ? factors : keep,paired_factors)) return -1;
    if (second) factors = paired_factors;
    const int* merged = merge_active ? active_rows : nullptr;
    // A null factor array means the retained rows were already scaled.
    if (!factors)
        return gather_ft_sections<false>(ctx,input,nullptr,gradients,nullptr,batch,width,tw,pieces,ek,first_view,tiled,true,nullptr,0,merged);
    int2* weighted = nullptr;
    // Pack through the last Threat offset when long rows are split. Both
    // scratch layouts can hold index_rows*active pairs, including Threat.
    // The sampled gradient buffer holds batch*width floats. Packed halves
    // use only the first half, leaving room for batch*width/4 int2 entries.
    if (half && batch >= 32768 && active <= width/4 && !std::getenv("BULLETOU_FT_GATHER_REFERENCE")) {
        weighted = pairs ? pairs : reinterpret_cast<int2*>(input + batch*width/2);
        sfnn2_pair_sample_factors<<<(index_rows*active+255)/256,256,0,ctx->stream>>>(
            ctx->sfnn_inverse_positions,ctx->sfnn_inverse_offsets+pieces+(tw%64==0 ? 216720 : 0),factors,weighted,
            pairs ? 32 : width/2, 1.f/(16384.f*batch));
        if (check_kernel_launch("pair sampled FT factors")) return -1;
    }
    return gather_ft_sections<true>(ctx,input,half ? reinterpret_cast<const __half*>(input) : nullptr,
        gradients,factors,batch,width,tw,pieces,ek,first_view,false,false,weighted,pairs ? index_rows : 0,merged);
}

// For unsampled batches the inverse gather can consume the derivative
// directly in its target precision. Bias always uses the unrounded values.
constexpr unsigned FtBiasGroup = 16;
template<bool Half, bool InlineGx = false>
__global__ void sfnn2_activation_to_gather(const float* pre, const float* upstream, float* grad,
    __half* rounded, float* bias, unsigned long long* counts, unsigned batch, unsigned width, unsigned side, bool bytes, bool tiled, unsigned stacks) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned half = width/2, first = (i/half)*FtBiasGroup, col = i%half;
    if (first >= batch) return;
    // Sum a short run of positions in FP32 before the global atomic.
    // This reduces both contention and rounding when small terms are
    // accumulated after an outlier. Only the row gradients use FP16.
    float sx = 0.f, sy = 0.f;
    const unsigned end = min(batch,first+FtBiasGroup);
    #pragma unroll 4
    for (unsigned sample=first; sample<end; ++sample) {
        const unsigned j = sample*width+col;
        const float x=ft_pre_value(pre,j,bytes), y=ft_pre_value(pre,j+half,bytes);
        float g=0.f;
        if constexpr (InlineGx) {
            // Same layout and sum order as the sampled activation path.
            const unsigned bucket = static_cast<unsigned>(upstream[sample])-1;
            if (bucket < stacks) {
                #pragma unroll
                for (unsigned k=0; k<16; ++k)
                    g += upstream[batch+16*sample+k]*upstream[17*batch+(16*bucket+k)*width+col+side*half];
            }
        } else g=upstream[j+side*half];
        constexpr float cap = 255.f/256.f;
        const bool valid = isfinite(x) && isfinite(y);
        const float dx = !valid ? NAN : (x>0.f && x<cap) ? g*fminf(cap,fmaxf(0.f,y)) : 0.f;
        const float dy = !valid ? NAN : (y>0.f && y<cap) ? g*fminf(cap,fmaxf(0.f,x)) : 0.f;
        sx += dx;
        sy += dy;
        if constexpr (Half) {
            rounded[j] = sfnn_scaled_half_gradient(dx,16384.f*batch,counts);
            rounded[j+half] = sfnn_scaled_half_gradient(dy,16384.f*batch,counts);
        } else if (tiled) {
            const unsigned dest = ((col/64)*batch + sample)*64 + col%64;
            grad[dest] = dx;
            grad[dest+half*batch] = dy;
        } else {
            grad[j] = dx;
            grad[j+half] = dy;
        }
    }
    atomicAdd(bias+col,sx);
    atomicAdd(bias+col+half,sy);
}

// The first view overwrote its own rows. Before adding the second view,
// clear only newly active rows. Scatter has no offsets and can touch any row.
__global__ void sfnn2_prepare_second_view(float4* grad, int* active, const int* offsets,
    unsigned rows, unsigned pieces, unsigned w, unsigned tw) {
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x % 32;
    bool clear = false;
    if (!lane && !active[row] && (!offsets || offsets[row] != offsets[row+1])) {
        active[row] = 1;
        clear = true;
    }
    if (!__any_sync(0xffffffffu, clear)) return;
    const unsigned threat = row < pieces ? 0u : min(row - pieces, 216720u);
    const unsigned base = (row - threat) * w + threat * tw;
    const unsigned stride = row >= pieces && row < pieces + 216720 ? tw : w;
    for (unsigned col = lane; col < stride; col += 32)
        grad[base + col] = make_float4(0.f,0.f,0.f,0.f);
}

extern "C" int bulletou_sfnn2_packed_ft_backward(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppI32Buffer* indices, BulletOuCudaCppF32Buffer* upstream, BulletOuCudaCppF32Buffer* gradients,
    BulletOuCudaCppF32Buffer* bias_gradient, size_t batch, size_t active, size_t width, size_t threat_width,
    size_t piece_rows, size_t ek_rows, size_t shared_piece_rows, int has_threat_shared, int half_grad, int trailing_padding,
    int defer_shared, int compute_bias, BulletOuCudaCppF32Buffer* pre, BulletOuCudaCppF32Buffer* incoming, int side, int bytes,
    BulletOuCudaCppI32Buffer* active_rows, int reuse_gradients, int deferred_stacks) {
    if (!ctx || !batch || batch > 65536 || !active || active > 4096 || !width || width > 4096 || width % 2 ||
        !threat_width || threat_width > width || threat_width % 2 || !piece_rows || piece_rows > 783280 ||
        ek_rows > 783280 - piece_rows || shared_piece_rows > 1000000 ||
        (has_threat_shared != 0 && has_threat_shared != 1) || (half_grad != 0 && half_grad != 1) ||
        (trailing_padding != 0 && trailing_padding != 1) ||
        (defer_shared != 0 && defer_shared != 1) ||
        upstream == gradients || upstream == bias_gradient ||
        gradients == bias_gradient || set_context_device(ctx))
        return fail_message("invalid SFNNv20 packed FT gradient dimensions");
    const size_t elements = piece_rows * width + 216720 * threat_width + ek_rows * width +
        shared_piece_rows * width + (has_threat_shared ? 324 * threat_width : 0);
    if (validate_i32_buffer(ctx,indices,batch*active,"packed FT indices") ||
        validate_buffer(ctx,upstream,batch*width,"packed FT upstream") ||
        validate_buffer(ctx,gradients,elements,"packed FT gradients") ||
        validate_buffer(ctx,bias_gradient,width,"packed FT bias gradient")) return -1;
    int blocks = 0;
    if (block_count_1d(batch*width,256,&blocks,"SFNNv20 packed FT backward")) return -1;
    bool gather_piece = defer_shared && trailing_padding && batch >= 1024 && active <= 256 &&
        !std::getenv("BULLETOU_PACKED_PIECE_SCATTER");
    const bool compact = width % 4 == 0 && threat_width % 4 == 0 && !std::getenv("BULLETOU_THREAT_SCATTER");
    const size_t inverse_rows = piece_rows + (compact ? 216720 + ek_rows : 0);
    if (gather_piece) {
        const size_t prefix_blocks = (inverse_rows + 1023) / 1024;
        size_t requested = 0;
        const auto charge = [&](size_t capacity, size_t need, size_t size) {
            if (capacity < need) requested += need * size;
        };
        charge(ctx->sfnn_inverse_counts_len, inverse_rows, sizeof(int));
        charge(ctx->sfnn_inverse_offsets_len, inverse_rows + 1, sizeof(int));
        charge(ctx->sfnn_inverse_block_sums_len, prefix_blocks, sizeof(int));
        charge(ctx->sfnn_inverse_block_offsets_len, prefix_blocks + 1, sizeof(int));
        charge(ctx->sfnn_inverse_positions_len, batch * active, sizeof(int));
        if (half_grad) charge(ctx->sfnn_ft_half_grads_len, 2 * ((batch * width + 1) / 2), sizeof(__half));
        if (requested) {
            size_t available = 0, total = 0;
            const cudaError_t status = cudaMemGetInfo(&available, &total);
            if (status != cudaSuccess) return fail("packed FT workspace memory query", status);
            // Retain headroom for subsequent allocations. The original scatter
            // kernel remains available when the temporary workspace is too large.
            if (available < requested || available - requested < 512ULL * 1024 * 1024) gather_piece = false;
        }
        if (gather_piece && ensure_sfnn_inverse_index_scratch(ctx, inverse_rows, batch * active, prefix_blocks)) return -1;
    }
    if (half_grad) {
        const int status = prepare_sfnn_ft_half_gradients(ctx, gather_piece ? (batch * width + 1) / 2 : 0);
        if (status != 0) {
            if (!gather_piece || status != static_cast<int>(cudaErrorMemoryAllocation)) return status;
            cudaGetLastError();
            gather_piece = false;
            if (prepare_sfnn_ft_half_gradients(ctx, 0)) return -1;
        }
    }
    const bool gather_threat = gather_piece && compact;
    // Only the direct FP32 activation producer and its matching gather
    // share this layout. Each half must contain complete 64-column tiles.
    const bool tiled = pre && gather_threat && !half_grad && width%128 == 0 &&
        !std::getenv("BULLETOU_FT_ROW_MAJOR");
    if (reuse_gradients && (!active_rows || !defer_shared || width%4 || threat_width%4))
        return fail_message("invalid masked FT gradient reuse");
    const auto prepare_second = [&](const int* offsets) {
        const unsigned rows = piece_rows + 216720 + ek_rows;
        sfnn2_prepare_second_view<<<(rows+7)/8,256,0,ctx->stream>>>(
            reinterpret_cast<float4*>(gradients->ptr),active_rows->ptr,offsets,
            rows,piece_rows,width/4,threat_width/4);
        return check_kernel_launch("prepare second FT view");
    };
    if (active_rows) {
        const size_t rows = piece_rows + 216720 + ek_rows;
        if (!pre || validate_i32_buffer(ctx,active_rows,rows,"packed FT active rows"))
            return fail_message("invalid FT activity buffer");
        // Scatter cannot prove inactivity. Force a full read even if only one view falls back.
        if (!gather_threat) {
            if (reuse_gradients && side) {
                if (prepare_second(nullptr)) return -1;
            } else if (reuse_gradients) {
                const auto err = cudaMemsetAsync(gradients->ptr, 0, elements*sizeof(float), ctx->stream);
                if (err != cudaSuccess) return fail("clear FT gradients before scatter",err);
            }
            auto err = cudaMemsetAsync(active_rows->ptr, 1, rows * sizeof(int), ctx->stream);
            if (err != cudaSuccess) return fail("mark all FT rows active", err);
        }
    }
    if (deferred_stacks && (deferred_stacks < 0 || deferred_stacks > 64 || !pre ||
        17*batch+16*deferred_stacks*width > batch*width))
        return fail_message("invalid direct FT gradient factors");
    if (pre) {
        if (!compute_bias || side < 0 || side > 1 || pre == upstream || incoming == upstream ||
            validate_buffer(ctx,pre,batch*width,"packed FT preactivation") ||
            validate_buffer(ctx,incoming,batch*width,"packed FT incoming gradient"))
            return fail_message("invalid FT gather activation");
        const size_t groups = (batch + FtBiasGroup - 1) / FtBiasGroup;
        auto derive = [&](auto mode, auto deferred) {
            sfnn2_activation_to_gather<decltype(mode)::value,decltype(deferred)::value><<<(groups*(width/2)+255)/256,256,0,ctx->stream>>>(
                pre->ptr,incoming->ptr,upstream->ptr,ctx->sfnn_ft_half_grads,bias_gradient->ptr,
                ctx->sfnn_ft_half_grad_clipped,batch,width,side,bytes,tiled,deferred_stacks);
        };
        // On workspace fallback leave conversion to the original scatter kernel.
        const auto launch = [&](auto deferred) {
            if (gather_threat && half_grad) derive(std::true_type{},deferred);
            else derive(std::false_type{},deferred);
        };
        if (deferred_stacks) launch(std::true_type{}); else launch(std::false_type{});
        if (check_kernel_launch("packed FT activation to gather")) return -1;
        compute_bias = 0;
    }
    if (gather_threat) {
        if (!pre && (compute_bias || half_grad))
            sfnn2_prepare_gather<<<blocks,256,0,ctx->stream>>>(upstream->ptr,bias_gradient->ptr,
                batch,width,compute_bias,half_grad ? ctx->sfnn_ft_half_grad_clipped : nullptr,
                half_grad ? ctx->sfnn_ft_half_grads : nullptr);
    } else sfnn2_packed_ft_backward_kernel<<<blocks,256,0,ctx->stream>>>(indices->ptr,upstream->ptr,gradients->ptr,
        bias_gradient->ptr,batch,active,width,threat_width,piece_rows,ek_rows,shared_piece_rows,has_threat_shared,
        half_grad,half_grad ? ctx->sfnn_ft_half_grad_clipped : nullptr,trailing_padding,defer_shared,gather_piece,
        gather_piece && half_grad ? ctx->sfnn_ft_half_grads : nullptr,compute_bias);
    if (check_kernel_launch("SFNNv20 packed FT backward")) return -1;
    if (gather_piece) {
        const bool merge = gather_threat && reuse_gradients && side;
        if (launch_sfnn_build_inverse_index(ctx, indices->ptr, batch, active, inverse_rows,
            gather_threat && active_rows ? active_rows->ptr : nullptr, side != 0, merge)) return -1;
        if (gather_threat)
            return gather_ft_sections<false>(ctx,upstream->ptr,half_grad ? ctx->sfnn_ft_half_grads : nullptr,
                gradients->ptr,nullptr,batch,width,threat_width,piece_rows,ek_rows,pre && side == 0,tiled,false,nullptr,0,merge ? active_rows->ptr : nullptr);
        const dim3 gather_block(64,4);
        if (half_grad) {
            const dim3 gather_grid((piece_rows + 3) / 4, (width + 127) / 128);
            sfnn_half_grad_gather2<<<gather_grid,gather_block,0,ctx->stream>>>(ctx->sfnn_ft_half_grads,
                ctx->sfnn_inverse_positions,ctx->sfnn_inverse_offsets,gradients->ptr,piece_rows,width,
                1.0f/(16384.0f*static_cast<float>(batch)));
        } else {
            const dim3 gather_grid((piece_rows + 3) / 4, (width + 63) / 64);
            sfnn_inverse_gather_l0w_gradients_kernel<<<gather_grid,gather_block,0,ctx->stream>>>(upstream->ptr,
                ctx->sfnn_inverse_positions,ctx->sfnn_inverse_offsets,gradients->ptr,piece_rows,width,1,true);
        }
        return check_kernel_launch("packed FT inverse piece gather");
    }
    return 0;
}

// The shared gradient is the sum of the physical-row gradients. Reducing it
// once after both perspectives avoids an atomic update per active feature.
// Inactive physical rows are known zeros. Skip their loads in both sections
// without reordering any of the contributing FP32 terms.
__global__ void sfnn2_packed_shared_gradient_kernel(float* gradients, size_t width, size_t threat_width,
    size_t piece_rows, size_t ek_rows, size_t shared_piece_rows, int has_threat_shared, const int* active_rows) {
    // Schedule the longer Threat reductions before the short piece rows.
    // Only permute whole blocks, keeping the sum order within each row.
    const unsigned block = active_rows && has_threat_shared && shared_piece_rows
        ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
    const size_t i = static_cast<size_t>(block) * blockDim.x + threadIdx.x;
    const size_t piece_n = shared_piece_rows * width;
    const size_t threat_n = has_threat_shared ? 324 * threat_width : 0;
    if (i >= piece_n + threat_n) return;
    const size_t threat_offset = piece_rows * width;
    const size_t shared_piece_offset = threat_offset + 216720 * threat_width + ek_rows * width;
    if (i < piece_n) {
        const size_t shared_row = i / width, col = i % width;
        float sum = 0.0f;
        for (size_t row = shared_row; row < piece_rows; row += shared_piece_rows)
            if (!active_rows || active_rows[row]) sum += gradients[row * width + col];
        gradients[shared_piece_offset + i] = sum;
    } else {
        const size_t j = i - piece_n, pair = j / threat_width, col = j % threat_width;
        const size_t side = pair / 162, cls = (pair % 162) / 18, target = pair % 18;
        const int counts[9] = {72, 324, 112, 328, 416, 816, 1296, 1104, 1552};
        size_t row = side * 108360;
        for (size_t c = 0; c < cls; ++c) row += static_cast<size_t>(counts[c]) * 18;
        row += target * counts[cls];
        // Index relative to the Threat section: 216720 * 4096 fits in
        // 32 bits even if the entire packed buffer needs wider offsets.
        const float* threat = gradients + threat_offset;
        const unsigned stride = static_cast<unsigned>(threat_width);
        const unsigned first = static_cast<unsigned>(row * threat_width + col);
        const unsigned feature = static_cast<unsigned>(piece_rows + row);
        float sum = 0.0f;
        // Overlap independent row loads while preserving the FP32 sum order.
        #pragma unroll 16
        for (int k = 0; k < counts[cls]; ++k) {
            if (!active_rows || active_rows[feature + k])
                sum += threat[first + k * stride];
        }
        gradients[shared_piece_offset + piece_n + j] = sum;
    }
}

extern "C" int bulletou_sfnn2_packed_shared_gradient(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* gradients, size_t width, size_t threat_width, size_t piece_rows,
    size_t ek_rows, size_t shared_piece_rows, int has_threat_shared, BulletOuCudaCppI32Buffer* active_rows) {
    if (!ctx || !width || width > 4096 || width % 2 || !threat_width || threat_width > width || threat_width % 2 ||
        !piece_rows || piece_rows > 783280 || ek_rows > 783280-piece_rows || shared_piece_rows > 1000000 ||
        (has_threat_shared != 0 && has_threat_shared != 1) || set_context_device(ctx))
        return fail_message("invalid packed shared gradient shape");
    const size_t count = shared_piece_rows * width + (has_threat_shared ? 324 * threat_width : 0);
    const size_t total = piece_rows * width + 216720 * threat_width + ek_rows * width + count;
    if (validate_buffer(ctx,gradients,total,"packed shared gradients")) return -1;
    if (!count) return ok();
    if (active_rows && validate_i32_buffer(ctx,active_rows,piece_rows+216720+ek_rows,"shared FT active rows")) return -1;
    int blocks = 0;
    if (block_count_1d(count,256,&blocks,"packed shared gradient")) return -1;
    sfnn2_packed_shared_gradient_kernel<<<blocks,256,0,ctx->stream>>>(gradients->ptr,width,threat_width,
        piece_rows,ek_rows,shared_piece_rows,has_threat_shared,active_rows ? active_rows->ptr : nullptr);
    return check_kernel_launch("packed shared gradient");
}

__global__ void sfnn2_packed_ft_activation_kernel(const float* first, const float* second,
    const float* upstream, float* output, float* first_grad, float* second_grad,
    size_t batch, size_t width, int fake_quant, int bytes) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= batch * width) return;
    const size_t sample = i / width, col = i % width, half = width / 2;
    const bool other = col >= half;
    const size_t unit = col % half;
    const float* input = other ? second : first;
    const float x = ft_pre_value(input, sample * width + unit, bytes);
    const float y = ft_pre_value(input, sample * width + unit + half, bytes);
    if (!isfinite(x) || !isfinite(y)) {
        if (output) output[i] = NAN;
        else { float* grad = (other ? second_grad : first_grad) + sample * width; grad[unit] = NAN; grad[unit + half] = NAN; }
        return;
    }
    const float cap = 255.0f / 256.0f;
    const float cx = fminf(cap, fmaxf(0.0f, x)), cy = fminf(cap, fmaxf(0.0f, y));
    if (output) {
        const float value = cx * cy;
        output[i] = fake_quant ? floorf(value * 128.0f + 1e-5f) / 128.0f : value;
    } else {
        float* grad = (other ? second_grad : first_grad) + sample * width;
        const float g = upstream[i];
        grad[unit] = (x > 0.0f && x < cap) ? g * cy : 0.0f;
        grad[unit + half] = (y > 0.0f && y < cap) ? g * cx : 0.0f;
    }
}

extern "C" int bulletou_sfnn2_packed_ft_activation(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* first, BulletOuCudaCppF32Buffer* second, BulletOuCudaCppF32Buffer* upstream,
    BulletOuCudaCppF32Buffer* output, BulletOuCudaCppF32Buffer* first_grad, BulletOuCudaCppF32Buffer* second_grad,
    size_t batch, size_t width, int fake_quant, int bytes) {
    const bool forward = output != nullptr;
    if (!ctx || !batch || batch > 65536 || !width || width > 4096 || width % 2 ||
        (fake_quant != 0 && fake_quant != 1) ||
        (forward ? (upstream || first_grad || second_grad || output == first || output == second) :
            (!upstream || !first_grad || !second_grad || first_grad == second_grad ||
             first_grad == first || first_grad == second || first_grad == upstream ||
             second_grad == first || second_grad == second || second_grad == upstream)) || set_context_device(ctx))
        return fail_message("invalid SFNNv20 packed FT activation arguments");
    const size_t n = batch * width;
    if (validate_buffer(ctx,first,n,"packed FT first") || validate_buffer(ctx,second,n,"packed FT second") ||
        (forward ? validate_buffer(ctx,output,n,"packed FT activation") :
            (validate_buffer(ctx,upstream,n,"packed FT upstream") || validate_buffer(ctx,first_grad,n,"packed FT first gradient") ||
             validate_buffer(ctx,second_grad,n,"packed FT second gradient")))) return -1;
    int blocks = 0;
    if (block_count_1d(n,256,&blocks,"SFNNv20 packed FT activation")) return -1;
    sfnn2_packed_ft_activation_kernel<<<blocks,256,0,ctx->stream>>>(first->ptr,second->ptr,
        upstream ? upstream->ptr : nullptr,output ? output->ptr : nullptr,first_grad ? first_grad->ptr : nullptr,
        second_grad ? second_grad->ptr : nullptr,batch,width,fake_quant,bytes);
    return check_kernel_launch("SFNNv20 packed FT activation");
}

__global__ void sfnn2_packed_integer_cache_kernel(const float* first, const float* second,
    unsigned short* cache, size_t batch, size_t width) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= batch * width) return;
    const size_t sample = i / width, col = i % width, half = width / 2, unit = col % half;
    const float* values = (col >= half ? second : first) + sample * width;
    const int x = min(255, max(0, __float2int_rn(values[unit] * 256.0f)));
    const int y = min(255, max(0, __float2int_rn(values[unit + half] * 256.0f)));
    cache[i] = static_cast<unsigned short>(x | (y << 8));
}

extern "C" int bulletou_sfnn2_packed_integer_cache(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* first, BulletOuCudaCppF32Buffer* second,
    BulletOuCudaCppF32Buffer* cache, size_t batch, size_t width) {
    if (!ctx || !batch || batch > 65536 || !width || width > 4096 || width % 2 ||
        cache == first || cache == second || set_context_device(ctx))
        return fail_message("invalid packed Threat integer cache shape");
    const size_t n = batch * width;
    if (validate_buffer(ctx,first,n,"packed FT first") || validate_buffer(ctx,second,n,"packed FT second") ||
        validate_buffer(ctx,cache,(n+1)/2,"packed FT integer cache")) return -1;
    int blocks = 0;
    if (block_count_1d(n,256,&blocks,"packed FT integer cache")) return -1;
    sfnn2_packed_integer_cache_kernel<<<blocks,256,0,ctx->stream>>>(first->ptr,second->ptr,
        reinterpret_cast<unsigned short*>(cache->ptr),batch,width);
    return check_kernel_launch("packed FT integer cache");
}

static int sfnn2_threat_validate(BulletOuCudaCppContext* ctx, size_t first, size_t rows,
    size_t width, size_t threat_width) {
    if (!ctx || !rows || first >= 216720 || rows > 216720 - first || !width || width > 4096 ||
        width % 2 || !threat_width || threat_width > width || threat_width % 2 || set_context_device(ctx))
        return fail_message("invalid SFNNv20 partial Threat shape");
    return 0;
}

extern "C" int bulletou_sfnn2_threat_expand(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* physical, BulletOuCudaCppF32Buffer* shared, BulletOuCudaCppF32Buffer* output,
    size_t first, size_t rows, size_t width, size_t threat_width) {
    if (physical == output || (shared && shared == output)) return fail_message("overlapping SFNNv20 Threat buffers");
    if (sfnn2_threat_validate(ctx,first,rows,width,threat_width) ||
        validate_buffer(ctx,physical,rows*threat_width,"Threat physical") ||
        (shared && validate_buffer(ctx,shared,324*threat_width,"Threat shared")) ||
        validate_buffer(ctx,output,rows*width,"Threat output")) return -1;
    int blocks = 0;
    if (block_count_1d(rows*width,256,&blocks,"SFNNv20 Threat expansion")) return -1;
    sfnn2_threat_expand_kernel<<<blocks,256,0,ctx->stream>>>(physical->ptr,shared ? shared->ptr : nullptr,
        output->ptr,first,rows,width,threat_width);
    return check_kernel_launch("SFNNv20 Threat expansion");
}

extern "C" int bulletou_sfnn2_threat_accumulate(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* upstream, BulletOuCudaCppF32Buffer* physical, BulletOuCudaCppF32Buffer* shared,
    size_t first, size_t rows, size_t width, size_t threat_width) {
    if (upstream == physical || (shared && (shared == upstream || shared == physical)))
        return fail_message("overlapping SFNNv20 Threat gradient buffers");
    if (sfnn2_threat_validate(ctx,first,rows,width,threat_width) ||
        validate_buffer(ctx,upstream,rows*width,"Threat upstream") ||
        validate_buffer(ctx,physical,rows*threat_width,"Threat physical gradient") ||
        (shared && validate_buffer(ctx,shared,324*threat_width,"Threat shared gradient"))) return -1;
    int blocks = 0;
    if (block_count_1d(rows*threat_width,256,&blocks,"SFNNv20 Threat gradient")) return -1;
    sfnn2_threat_gradient_kernel<<<blocks,256,0,ctx->stream>>>(upstream->ptr,physical->ptr,
        shared ? shared->ptr : nullptr,first,rows,width,threat_width);
    return check_kernel_launch("SFNNv20 Threat gradient");
}

extern "C" int bulletou_sfnn2_threat_clip(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* physical, BulletOuCudaCppF32Buffer* shared,
    size_t first, size_t rows, size_t width, size_t threat_width) {
    if (shared && shared == physical) return fail_message("overlapping SFNNv20 Threat clip buffers");
    if (sfnn2_threat_validate(ctx,first,rows,width,threat_width) ||
        validate_buffer(ctx,physical,rows*threat_width,"Threat clip physical") ||
        (shared && validate_buffer(ctx,shared,324*threat_width,"Threat clip shared"))) return -1;
    int blocks = 0;
    if (block_count_1d(rows*threat_width,256,&blocks,"SFNNv20 Threat clip")) return -1;
    sfnn2_threat_clip_kernel<<<blocks,256,0,ctx->stream>>>(physical->ptr,
        shared ? shared->ptr : nullptr,first,rows,threat_width);
    return check_kernel_launch("SFNNv20 Threat clip");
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
        return fail_message("invalid SFNNv20 packed Threat offsets");
    const size_t physical_end = physical_offset + physical_count;
    const size_t shared_end = has_shared ? shared_offset + shared_count : 0;
    if (has_shared && physical_offset < shared_end && shared_offset < physical_end)
        return fail_message("overlapping SFNNv20 packed Threat ranges");
    return validate_buffer(ctx, packed, physical_end > shared_end ? physical_end : shared_end, "packed Threat");
}

extern "C" int bulletou_sfnn2_threat_expand_packed(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* packed, BulletOuCudaCppF32Buffer* output, size_t first, size_t rows,
    size_t width, size_t threat_width, size_t physical_offset, size_t shared_offset, int has_shared) {
    if (packed == output) return fail_message("overlapping SFNNv20 packed Threat output");
    if (sfnn2_threat_validate_packed(ctx,packed,first,rows,width,threat_width,physical_offset,shared_offset,has_shared) ||
        validate_buffer(ctx,output,rows*width,"Threat output")) return -1;
    int blocks = 0;
    if (block_count_1d(rows*width,256,&blocks,"SFNNv20 packed Threat expansion")) return -1;
    sfnn2_threat_expand_kernel<<<blocks,256,0,ctx->stream>>>(packed->ptr + physical_offset,
        has_shared ? packed->ptr + shared_offset : nullptr,output->ptr,first,rows,width,threat_width);
    return check_kernel_launch("SFNNv20 packed Threat expansion");
}

extern "C" int bulletou_sfnn2_threat_accumulate_packed(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* upstream, BulletOuCudaCppF32Buffer* packed, size_t first, size_t rows,
    size_t width, size_t threat_width, size_t physical_offset, size_t shared_offset, int has_shared) {
    if (packed == upstream) return fail_message("overlapping SFNNv20 packed Threat upstream");
    if (sfnn2_threat_validate_packed(ctx,packed,first,rows,width,threat_width,physical_offset,shared_offset,has_shared) ||
        validate_buffer(ctx,upstream,rows*width,"Threat upstream")) return -1;
    int blocks = 0;
    if (block_count_1d(rows*threat_width,256,&blocks,"SFNNv20 packed Threat gradient")) return -1;
    sfnn2_threat_gradient_kernel<<<blocks,256,0,ctx->stream>>>(upstream->ptr,packed->ptr + physical_offset,
        has_shared ? packed->ptr + shared_offset : nullptr,first,rows,width,threat_width);
    return check_kernel_launch("SFNNv20 packed Threat gradient");
}

extern "C" int bulletou_sfnn2_threat_clip_packed(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* packed, size_t first, size_t rows, size_t width, size_t threat_width,
    size_t physical_offset, size_t shared_offset, int has_shared) {
    if (sfnn2_threat_validate_packed(ctx,packed,first,rows,width,threat_width,physical_offset,shared_offset,has_shared)) return -1;
    int blocks = 0;
    if (block_count_1d(rows*threat_width,256,&blocks,"SFNNv20 packed Threat clip")) return -1;
    sfnn2_threat_clip_kernel<<<blocks,256,0,ctx->stream>>>(packed->ptr + physical_offset,
        has_shared ? packed->ptr + shared_offset : nullptr,first,rows,threat_width);
    return check_kernel_launch("SFNNv20 packed Threat clip");
}

__global__ void sfnn2_packed_piece_ek_clip_kernel(float* weights, size_t width, size_t threat_width,
    size_t piece_rows, size_t ek_rows, size_t shared_piece_rows) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= (piece_rows + ek_rows) * width) return;
    const size_t row = i / width, col = i % width;
    const size_t ek_offset = piece_rows * width + 216720 * threat_width;
    const size_t shared_piece_offset = ek_offset + ek_rows * width;
    const bool piece = row < piece_rows;
    const size_t physical = piece ? i : ek_offset + (row - piece_rows) * width + col;
    const float factor = piece && shared_piece_rows ? weights[shared_piece_offset + (row % shared_piece_rows) * width + col] : 0.0f;
    const float effective = __fadd_rn(weights[physical], factor);
    const float limit = 127.0f / 256.0f;
    weights[physical] = __fsub_rn(fminf(limit, fmaxf(-limit, effective)), factor);
}

// Full Threat: the map contains three ids per row followed by CSR
// offsets and members. The pair and square terms are added before rounding.
template<bool Clip>
__global__ void sfnn2_square_fold(float* weights, float* out, const int* map,
    size_t first, size_t pair_base, unsigned tw) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 216720u * tw) return;
    const unsigned row = i / tw, col = i % tw;
    const float* pair = weights + pair_base + col;
    float shared = pair[sfnn2_threat_pair(row)*tw];
    #pragma unroll
    for (unsigned k=0;k<3;++k)
        shared = __fadd_rn(shared, pair[(324u+map[3*row+k])*tw]);
    const float v = __fadd_rn(weights[first+i],shared);
    if constexpr (Clip) {
        constexpr float limit=127.f/256.f;
        if (fabsf(v)>limit) weights[first+i]=__fsub_rn(copysignf(limit,v),shared);
    } else out[first+i]=v;
}

__global__ void sfnn2_square_reduce(float* g, const int* offsets, const int* active,
    unsigned pieces, size_t first, size_t square_base, unsigned tw) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 55584u * tw) return;
    const unsigned group = i / tw, col = i % tw;
    const int* members = offsets + 55585;
    float sum = 0;
    for (int j=offsets[group];j<offsets[group+1];++j) {
        const unsigned row = members[j];
        if (!active || active[pieces+row]) sum += g[first+row*tw+col];
    }
    g[square_base+i]=sum;
}

extern "C" int bulletou_sfnn2_square(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* data, BulletOuCudaCppF32Buffer* out, BulletOuCudaCppI32Buffer* map,
    BulletOuCudaCppI32Buffer* active, size_t width, size_t tw, size_t pieces, size_t extra, int mode) {
    if (!ctx || !width || width>4096 || !tw || tw%8 || tw>width || !pieces || pieces>783280 ||
        extra>2000000 || mode<0 || mode>2 || set_context_device(ctx)) return fail_message("invalid Threat square shape");
    const size_t first=pieces*width, end=first+216720*tw, pair=end+extra*width;
    if (validate_buffer(ctx,data,pair+(324+55584)*tw,"Threat square data") ||
        validate_i32_buffer(ctx,map,216720*6+55585,"Threat square map") ||
        (active && validate_i32_buffer(ctx,active,pieces+216720,"Threat square mask"))) return -1;
    const unsigned blocks=(216720*tw+255)/256;
    if (mode==0) {
        if (validate_buffer(ctx,out,pair,"Threat square folded rows")) return -1;
        auto err=cudaMemcpyAsync(out->ptr,data->ptr,first*sizeof(float),cudaMemcpyDeviceToDevice,ctx->stream);
        if (err!=cudaSuccess) return fail("copy FT rows",err);
        if (extra) {
            err=cudaMemcpyAsync(out->ptr+end,data->ptr+end,extra*width*sizeof(float),cudaMemcpyDeviceToDevice,ctx->stream);
            if (err!=cudaSuccess) return fail("copy shared FT rows",err);
        }
        sfnn2_square_fold<false><<<blocks,256,0,ctx->stream>>>(data->ptr,out->ptr,map->ptr,first,pair,tw);
    } else if (mode==1) {
        sfnn2_square_fold<true><<<blocks,256,0,ctx->stream>>>(data->ptr,nullptr,map->ptr,first,pair,tw);
    } else {
        sfnn2_square_reduce<<<(55584*tw+255)/256,256,0,ctx->stream>>>(data->ptr,map->ptr+216720*3,
            active ? active->ptr : nullptr,pieces,first,pair+324*tw,tw);
    }
    return check_kernel_launch("Threat square factors");
}

extern "C" int bulletou_sfnn2_packed_ft_clip(BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* weights,
    size_t width, size_t threat_width, size_t piece_rows, size_t ek_rows, size_t shared_piece_rows, int has_threat_shared) {
    if (!ctx || !width || width > 4096 || width % 2 || !threat_width || threat_width > width || threat_width % 2 ||
        !piece_rows || piece_rows > 783280 || ek_rows > 783280 - piece_rows || shared_piece_rows > 1000000 ||
        (has_threat_shared != 0 && has_threat_shared != 1 && has_threat_shared != 2) || set_context_device(ctx))
        return fail_message("invalid SFNNv20 packed FT clip dimensions");
    const size_t threat_offset = piece_rows * width;
    const size_t shared_offset = threat_offset + 216720 * threat_width + ek_rows * width + shared_piece_rows * width;
    const size_t elements = shared_offset + (has_threat_shared ? 324 * threat_width : 0);
    if (validate_buffer(ctx,weights,elements,"packed FT clip weights")) return -1;
    int blocks = 0;
    if (block_count_1d((piece_rows+ek_rows)*width,256,&blocks,"SFNNv20 packed FT piece clip")) return -1;
    sfnn2_packed_piece_ek_clip_kernel<<<blocks,256,0,ctx->stream>>>(weights->ptr,width,threat_width,piece_rows,ek_rows,shared_piece_rows);
    if (check_kernel_launch("SFNNv20 packed FT piece clip")) return -1;
    if (has_threat_shared == 2) return ok();
    return bulletou_sfnn2_threat_clip_packed(ctx,weights,0,216720,width,threat_width,threat_offset,shared_offset,has_threat_shared);
}

__global__ void sfnn2_packed_ft_range_stats_kernel(const float* weights, unsigned long long* counts,
    unsigned* max_bits, size_t width, size_t threat_width, size_t piece_rows, size_t ek_rows,
    size_t shared_piece_rows, int has_threat_shared) {
    __shared__ unsigned raw[256], rounded[256], maximum[256];
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t threat_offset = piece_rows * width;
    const size_t ek_offset = threat_offset + 216720 * threat_width;
    const size_t shared_piece_offset = ek_offset + ek_rows * width;
    const size_t shared_threat_offset = shared_piece_offset + shared_piece_rows * width;
    unsigned r = 0, q = 0, m = 0;
    if (i < shared_piece_offset) {
        float value = weights[i];
        if (i < threat_offset && shared_piece_rows) {
            const size_t row = i / width, col = i % width;
            value = __fadd_rn(value, weights[shared_piece_offset + (row % shared_piece_rows) * width + col]);
        } else if (i >= threat_offset && i < ek_offset && has_threat_shared) {
            const size_t index = i - threat_offset, row = index / threat_width, col = index % threat_width;
            value = __fadd_rn(value, weights[shared_threat_offset + sfnn2_threat_pair(row) * threat_width + col]);
        }
        const float magnitude = fabsf(value);
        r = !isfinite(value) || magnitude > 127.0f / 256.0f;
        const float quant = nearbyintf(value * 256.0f);
        q = !isfinite(quant) || quant < -127.0f || quant > 127.0f;
        m = isfinite(magnitude) ? __float_as_uint(magnitude) : 0x7f800000u;
    }
    raw[threadIdx.x] = r; rounded[threadIdx.x] = q; maximum[threadIdx.x] = m;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) {
            raw[threadIdx.x] += raw[threadIdx.x+k]; rounded[threadIdx.x] += rounded[threadIdx.x+k];
            maximum[threadIdx.x] = max(maximum[threadIdx.x], maximum[threadIdx.x+k]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(counts, static_cast<unsigned long long>(raw[0]));
        atomicAdd(counts+1, static_cast<unsigned long long>(rounded[0]));
        atomicMax(max_bits, maximum[0]);
    }
}

extern "C" int bulletou_sfnn2_packed_ft_range_stats(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppF32Buffer* out, size_t width,
    size_t threat_width, size_t piece_rows, size_t ek_rows, size_t shared_piece_rows, int has_threat_shared) {
    if (!ctx || !width || width > 4096 || width % 2 || !threat_width || threat_width > width || threat_width % 2 ||
        !piece_rows || piece_rows > 783280 || ek_rows > 783280-piece_rows || shared_piece_rows > 1000000 ||
        (has_threat_shared != 0 && has_threat_shared != 1) || set_context_device(ctx))
        return fail_message("invalid packed Threat range statistics shape");
    const size_t physical = piece_rows*width + 216720*threat_width + ek_rows*width;
    const size_t elements = physical + shared_piece_rows*width + (has_threat_shared ? 324*threat_width : 0);
    if (validate_buffer(ctx,weights,elements,"packed FT weights") || validate_buffer(ctx,out,5,"packed FT range stats")) return -1;
    auto status = cudaMemsetAsync(out->ptr,0,5*sizeof(float),ctx->stream);
    if (status != cudaSuccess) return fail("clear packed FT range stats",status);
    int blocks = 0;
    if (block_count_1d(physical,256,&blocks,"packed FT range stats")) return -1;
    sfnn2_packed_ft_range_stats_kernel<<<blocks,256,0,ctx->stream>>>(weights->ptr,
        reinterpret_cast<unsigned long long*>(out->ptr),reinterpret_cast<unsigned*>(out->ptr)+4,
        width,threat_width,piece_rows,ek_rows,shared_piece_rows,has_threat_shared);
    return check_kernel_launch("packed FT range stats");
}

// One L2 norm per output, or one for a complete bias tensor. FT rows
// are input-major; a compact Threat row covers the prefix of each half.
namespace sfnn2_norm {

__device__ float scale(float sum, float rate) {
    return 1.f - rate * (1.f - 1.f / (sqrtf(sum) + 1.e-8f));
}

__device__ __forceinline__ void dense_row(float* row, unsigned length, float rate, float* scales = nullptr) {
    __shared__ float sums[128];
    const unsigned lane = threadIdx.x;
    float sum = 0.f;
    for (unsigned i = lane; i < length; i += 128) sum += row[i] * row[i];
    sums[lane] = sum;
    __syncthreads();
    for (unsigned stride = 64; stride; stride >>= 1) {
        if (lane < stride) sums[lane] += sums[lane + stride];
        __syncthreads();
    }
    const float multiplier = scale(sums[0], rate);
    if (scales) {
        if (!lane) scales[blockIdx.x] = multiplier;
    } else {
        for (unsigned i = lane; i < length; i += 128) row[i] *= multiplier;
    }
}

__global__ void dense(float* weights, unsigned length, float rate, float* scales) {
    dense_row(weights + static_cast<size_t>(blockIdx.x) * length, length, rate, scales);
}

// Pass the small descriptor list by value. Each block still reduces one
// complete output or bias tensor with the same 128-thread reduction tree.
struct DenseGroups {
    struct Group { float* weights; unsigned length, rows; };
    Group groups[10];
};

__global__ void dense_groups(DenseGroups batch, float rate) {
    unsigned row = blockIdx.x;
    #pragma unroll
    for (unsigned i=0; i<10; ++i) {
        const auto group = batch.groups[i];
        if (row < group.rows) {
            dense_row(group.weights + size_t(row)*group.length, group.length, rate);
            return;
        }
        row -= group.rows;
    }
}

// Each warp owns a full 32-input row. The first two stages of the
// 128-thread reduction would only add zero; keep the remaining tree.
__global__ void dense_short_rows(float* weights, unsigned rows, float rate) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i / 32 >= rows) return;
    const float w = weights[i];
    float sum = w*w;
    #pragma unroll
    for (int d=16; d; d/=2) sum += __shfl_down_sync(0xffffffff, sum, d);
    weights[i] = w * scale(__shfl_sync(0xffffffff, sum, 0), rate);
}

struct Layout {
    unsigned width, compact;
    size_t piece, threat, extra, shared;

    __device__ float partial(const float* w, unsigned col, unsigned part) const {
        float sum = 0.f;
        for (size_t i = part; i < piece; i += Parts) {
            float v = w[i * width + col]; sum += v * v;
        }
        w += piece * width;
        const unsigned within = col % (width / 2);
        const unsigned c = within + (col >= width / 2 ? compact / 2 : 0);
        if (within < compact / 2) {
            for (size_t i = part; i < threat; i += Parts) {
                float v = w[i * compact + c]; sum += v * v;
            }
        }
        w += threat * compact;
        for (size_t i = part; i < extra; i += Parts) {
            float v = w[i * width + col]; sum += v * v;
        }
        w += extra * width;
        if (within < compact / 2) {
            for (size_t i = part; i < shared; i += Parts) {
                float v = w[i * compact + c]; sum += v * v;
            }
        }
        return sum;
    }
};

__global__ void reduce(const float* w, Layout l, float* scratch) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < l.width)
        scratch[blockIdx.y * l.width + col] = l.partial(w, col, blockIdx.y);
}

__global__ void finish(const float* scratch, float* factors, unsigned width, float rate) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    float sum = 0.f;
    for (unsigned i = 0; i < Parts; ++i) sum += scratch[i * width + col];
    factors[col] = scale(sum, rate);
}

__global__ void apply(float* w, size_t n, unsigned stride, unsigned width, const float* factors) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned col = i % stride;
    if (col >= stride / 2) col += (width - stride) / 2;
    w[i] *= factors[col];
}
} // namespace sfnn2_norm

// Save the product per runner: context scratch is shared with other updates.
__global__ void sfnn2_accumulate_norm(float* product, const float* scales, unsigned width, bool first) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) product[i] = (first ? 1.f : product[i]) * (scales ? scales[i] : 1.f);
}

extern "C" int bulletou_sfnn2_window_norm(BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* product,
    size_t width, int first, int enabled) {
    if (!ctx || !width || width > 4096 || set_context_device(ctx) ||
        (enabled && !ctx->sfnn2_norm_partials) || validate_buffer(ctx,product,width,"FT window norm"))
        return fail_message("invalid FT window norm");
    sfnn2_accumulate_norm<<<(width+127)/128,128,0,ctx->stream>>>(
        product->ptr, enabled ? ctx->sfnn2_norm_partials : nullptr, width, first);
    return check_kernel_launch("FT window norm");
}

extern "C" int bulletou_sfnn2_dense_norm_groups(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* const* weights, const size_t* lengths, size_t count, float rate) {
    sfnn2_norm::DenseGroups batch{};
    if (!ctx || !weights || !lengths || !count || count > 10 || !std::isfinite(rate) || rate < 0.f ||
        set_context_device(ctx)) return fail_message("invalid SFNNv20 dense norm groups");
    unsigned blocks = 0;
    for (size_t i=0; i<count; ++i) {
        auto* w = weights[i];
        const size_t length = lengths[i];
        if (!w || !length || length > 16777216 || !w->len || w->len % length ||
            w->len / length > 2147483647u - blocks || validate_buffer(ctx,w,w->len,"dense norm weights"))
            return fail_message("invalid grouped dense norm shape");
        const unsigned rows = static_cast<unsigned>(w->len / length);
        batch.groups[i] = {w->ptr,static_cast<unsigned>(length),rows};
        blocks += rows;
    }
    for (auto& group : batch.groups) {
        if (group.length == 32 && group.rows >= 1024 && group.rows <= UINT_MAX/32) {
            sfnn2_norm::dense_short_rows<<<(group.rows+7)/8,256,0,ctx->stream>>>(group.weights,group.rows,rate);
            if (check_kernel_launch("short dense norm loss")) return -1;
            blocks -= group.rows;
            group.rows = 0;
        }
    }
    if (!blocks) return 0;
    sfnn2_norm::dense_groups<<<blocks,128,0,ctx->stream>>>(batch, rate);
    return check_kernel_launch("grouped dense norm loss");
}

extern "C" int bulletou_sfnn2_norm_loss(BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* w,
    size_t length, size_t width, size_t compact, size_t piece, size_t threat, size_t extra,
    size_t shared, float rate, int defer, BulletOuCudaCppF32Buffer* packed_sums) {
    if (!ctx || !w || set_context_device(ctx) || !std::isfinite(rate) || rate < 0.f)
        return fail_message("invalid SFNNv20 norm loss");
    if (length) {
        if (length > 16777216 || w->len % length || !w->len || w->len / length > 2147483647 ||
            validate_buffer(ctx,w,w->len,"dense norm weights")) return fail_message("invalid dense norm shape");
        sfnn2_norm::dense<<<static_cast<unsigned>(w->len / length),128,0,ctx->stream>>>(
            w->ptr,static_cast<unsigned>(length),rate,nullptr);
        return check_kernel_launch("dense norm loss");
    }
    if (!width || width > 4096 || width % 2 || compact > width || compact % 2 ||
        (!compact && (threat || shared)) || piece > 1000000 || extra > 2000000 ||
        threat > 216720 || shared > 324 + 55584 ||
        validate_buffer(ctx,w,(piece+extra)*width+(threat+shared)*compact,"FT norm weights"))
        return fail_message("invalid FT norm shape");
    if (!ctx->sfnn2_norm_partials) {
        auto err = cudaMalloc(reinterpret_cast<void**>(&ctx->sfnn2_norm_partials),
            4096 * sfnn2_norm::Parts * sizeof(float));
        if (err != cudaSuccess) return fail("allocate SFNNv20 norm scratch", err);
    }
    auto* sums = ctx->sfnn2_norm_partials;
    sfnn2_norm::Layout l{static_cast<unsigned>(width),static_cast<unsigned>(compact),piece,threat,extra,shared};
    const unsigned blocks = (width + 63) / 64;
    if (packed_sums) {
        if (validate_buffer(ctx,packed_sums,width*sfnn2_norm::Parts,"FT norm partials")) return -1;
    } else {
        sfnn2_norm::reduce<<<dim3(blocks,sfnn2_norm::Parts),64,0,ctx->stream>>>(w->ptr,l,sums);
        if (check_kernel_launch("FT norm reduction")) return -1;
    }
    sfnn2_norm::finish<<<blocks,64,0,ctx->stream>>>(packed_sums ? packed_sums->ptr : sums,sums,l.width,rate);
    if (check_kernel_launch("FT norm scale")) return -1;
    if (defer) return ok();
    size_t off = 0;
    auto apply = [&](size_t rows, unsigned stride) -> int {
        if (!rows) return 0;
        const size_t n = rows * stride;
        sfnn2_norm::apply<<<(n+255)/256,256,0,ctx->stream>>>(w->ptr+off,n,stride,l.width,sums);
        off += n;
        return check_kernel_launch("FT norm loss");
    };
    return apply(piece,l.width) || apply(threat,l.compact) || apply(extra,l.width) || apply(shared,l.compact) ? -1 : 0;
}
