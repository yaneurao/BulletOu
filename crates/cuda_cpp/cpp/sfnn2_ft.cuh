// Correctness-first sparse FT for SFNN2; not connected to the production trainer.
#pragma once

__global__ void sfnn2_ft_reference_kernel(
    const int* stm, const int* nstm, const float* weights, const float* bias,
    const float* upstream, float* output, float* gw, float* gb,
    size_t batch, size_t active, size_t rows, size_t width, int qat,
    size_t base, size_t virtual_rows, float alpha, unsigned short* cache, const signed char* quant_ft,
    unsigned long long* half_grad_counts, __half* first_half, __half* second_half, float* first_float, float* second_float) {
    const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t half = width / 2;
    if (t >= batch * width) return;
    const size_t sample = t / width;
    const size_t column = t % width;
    const bool other = column >= half;
    const size_t unit = column % half;
    const int* indices = (other ? nstm : stm) + sample * active;
    float cx, cy;
    bool x_active, y_active;
    if (cache && upstream && qat) {
        if (isnan(output[t])) return;
        const unsigned packed = cache[t];
        const int qx = packed & 255, qy = packed >> 8;
        cx = qx / 256.0f; cy = qy / 256.0f;
        x_active = qx > 0 && qx < 255; y_active = qy > 0 && qy < 255;
    } else {
        float x = bias[unit], y = bias[unit + half];
        int ix = qat == 1 ? __float2int_rn(fminf(32767.0f,fmaxf(-32767.0f,x*256.0f))) : 0;
        int iy = qat == 1 ? __float2int_rn(fminf(32767.0f,fmaxf(-32767.0f,y*256.0f))) : 0;
        if (qat == 2) { x = nearbyintf(x*256.0f)/256.0f; y = nearbyintf(y*256.0f)/256.0f; }
        for (size_t j = 0; j < active; ++j) {
            int row = indices[j];
            if (row < 0) continue;
            if (static_cast<size_t>(row) >= (virtual_rows ? base : rows)) { output[t] = NAN; return; }
            if (quant_ft && qat) {
                const int qx = quant_ft[static_cast<size_t>(row)*width+unit];
                const int qy = quant_ft[static_cast<size_t>(row)*width+unit+half];
                if (qat == 1) { ix += qx; iy += qy; continue; }
                if (qx != -128 && qy != -128) { x += qx/256.0f; y += qy/256.0f; continue; }
            }
            float wx=weights[static_cast<size_t>(row)*width+unit];
            float wy=weights[static_cast<size_t>(row)*width+unit+half];
            if (virtual_rows && (!sfnn_cyf_extra_base(base) || static_cast<size_t>(row) < SFNN_HALFKA_HM2_BASE_INPUT_SIZE)) {
                const size_t v = (base + static_cast<size_t>(row) % virtual_rows) * width;
                wx=__fadd_rn(wx,__fmul_rn(alpha,weights[v+unit]));
                wy=__fadd_rn(wy,__fmul_rn(alpha,weights[v+unit+half]));
            }
            if (qat == 1) {
                ix += __float2int_rn(fminf(127.0f,fmaxf(-127.0f,wx*256.0f)));
                iy += __float2int_rn(fminf(127.0f,fmaxf(-127.0f,wy*256.0f)));
            } else if (qat == 2) { x += nearbyintf(wx*256.0f)/256.0f; y += nearbyintf(wy*256.0f)/256.0f; }
            else { x += wx; y += wy; }
        }
        if (qat == 1) { ix=static_cast<int16_t>(ix); iy=static_cast<int16_t>(iy); x=ix/256.0f; y=iy/256.0f; }
        if (qat == 2 && (!isfinite(x) || !isfinite(y))) { output[t] = NAN; return; }
        constexpr float cap = 255.0f / 256.0f;
        cx = fminf(cap, fmaxf(0.0f, x)); cy = fminf(cap, fmaxf(0.0f, y));
        x_active = x > 0.0f && x < cap; y_active = y > 0.0f && y < cap;
        output[t] = qat == 1 ? static_cast<float>((min(255,max(0,ix))*min(255,max(0,iy))) >> 9)/128.0f
            : qat == 2 ? floorf(cx*cy*128.0f + 1e-5f)/128.0f : cx*cy;
        if (cache && qat && !upstream) {
            if (qat == 2) cache[t] = static_cast<unsigned short>(__float2int_rn(cx*256.0f) | (__float2int_rn(cy*256.0f) << 8));
            else cache[t] = static_cast<unsigned short>(min(255,max(0,ix)) | (min(255,max(0,iy)) << 8));
        }
    }
    if (!upstream) return;
    const float g = upstream[t];
    const float dx = x_active ? g*cy : 0.0f;
    const float dy = y_active ? g*cx : 0.0f;
    atomicAdd(gb+unit, dx);
    atomicAdd(gb+unit+half, dy);
    float weight_dx = dx, weight_dy = dy;
    if (half_grad_counts) {
        const float scale = 16384.0f * static_cast<float>(batch);
        weight_dx = __half2float(sfnn_scaled_half_gradient(dx, scale, half_grad_counts)) / scale;
        weight_dy = __half2float(sfnn_scaled_half_gradient(dy, scale, half_grad_counts)) / scale;
    }
    if (first_half || first_float) {
        const size_t offset = sample * width;
        if (first_half) {
            __half* pre = (other ? second_half : first_half) + offset;
            const float scale = 16384.0f * static_cast<float>(batch);
            pre[unit] = __float2half_rn(weight_dx * scale);
            pre[unit + half] = __float2half_rn(weight_dy * scale);
        } else {
            float* pre = (other ? second_float : first_float) + offset;
            pre[unit] = weight_dx; pre[unit + half] = weight_dy;
        }
        return;
    }
    for (size_t j = 0; j < active; ++j) {
        int row=indices[j];
        if (row < 0) continue;
        atomicAdd(gw+static_cast<size_t>(row)*width+unit, weight_dx);
        atomicAdd(gw+static_cast<size_t>(row)*width+unit+half, weight_dy);
        if (virtual_rows && (!sfnn_cyf_extra_base(base) || static_cast<size_t>(row) < SFNN_HALFKA_HM2_BASE_INPUT_SIZE)) {
            const size_t v=(base+static_cast<size_t>(row)%virtual_rows)*width;
            atomicAdd(gw+v+unit, alpha*weight_dx);
            atomicAdd(gw+v+unit+half, alpha*weight_dy);
        }
    }
}

// Unquantized FT forward: adjacent units share sparse index decoding.
template<int Units>
__global__ void sfnn2_ft_float_forward_pair(const int* stm, const int* nstm,
    const float* weights, const float* bias, float* output, float* float_cache, size_t batch, size_t active,
    size_t rows, size_t width, size_t base, size_t virtual_rows, float alpha) {
    const size_t t=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (t>=batch*(width/Units)) return;
    const size_t sample=t/(width/Units), column=(t%(width/Units))*Units, half=width/2, unit=column%half;
    const int* indices=(column>=half ? nstm : stm)+sample*active;
    float x[Units], y[Units];
    #pragma unroll
    for (int k=0;k<Units;++k) { x[k]=bias[unit+k]; y[k]=bias[unit+k+half]; }
    for (size_t j=0;j<active;++j) {
        const int row=indices[j];
        if (row<0) continue;
        if (static_cast<size_t>(row)>=(virtual_rows ? base : rows)) {
            for (int k=0;k<Units;++k) {
                const size_t out=sample*width+column+k; output[out]=NAN;
                if (float_cache) { float_cache[2*out]=NAN; float_cache[2*out+1]=NAN; }
            }
            return;
        }
        const size_t offset=static_cast<size_t>(row)*width+unit;
        const bool factor=virtual_rows && (!sfnn_cyf_extra_base(base) || static_cast<size_t>(row)<SFNN_HALFKA_HM2_BASE_INPUT_SIZE);
        const size_t v=factor ? (base+static_cast<size_t>(row)%virtual_rows)*width+unit : 0;
        #pragma unroll
        for (int k=0;k<Units;++k) {
            float wx=weights[offset+k], wy=weights[offset+k+half];
            if (factor) {
                wx=__fadd_rn(wx,__fmul_rn(alpha,weights[v+k]));
                wy=__fadd_rn(wy,__fmul_rn(alpha,weights[v+k+half]));
            }
            x[k]+=wx; y[k]+=wy;
        }
    }
    constexpr float cap=255.0f/256.0f;
    #pragma unroll
    for (int k=0;k<Units;++k) {
        const size_t out=sample*width+column+k;
        output[out]=fminf(cap,fmaxf(0.0f,x[k]))*fminf(cap,fmaxf(0.0f,y[k]));
        if (float_cache) { float_cache[2*out]=x[k]; float_cache[2*out+1]=y[k]; }
    }
}

// Adjacent channels share each sparse-feature lookup. Fake quantization
// still falls back to the unfused FP32 weight whenever either member of an
// individual pair is outside the int8 cache range.
template<int Units>
__global__ void sfnn2_ft_fake_forward_pair(const int* stm, const int* nstm,
    const float* weights, const float* bias, float* output, unsigned short* cache,
    const signed char* quant, size_t batch, size_t active, size_t rows, size_t width,
    size_t base, size_t virtual_rows, float alpha) {
    const size_t t=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (t>=batch*(width/Units)) return;
    const size_t sample=t/(width/Units), column=(t%(width/Units))*Units, half=width/2, unit=column%half;
    const int* indices=(column>=half ? nstm : stm)+sample*active;
    float x[Units],y[Units];
    #pragma unroll
    for (int k=0;k<Units;++k) {
        x[k]=nearbyintf(bias[unit+k]*256.0f)/256.0f;
        y[k]=nearbyintf(bias[unit+k+half]*256.0f)/256.0f;
    }
    for (size_t j=0;j<active;++j) {
        const int row=indices[j];
        if (row<0) continue;
        if (static_cast<size_t>(row)>=(virtual_rows ? base : rows)) {
            for (int k=0;k<Units;++k) output[sample*width+column+k]=NAN;
            return;
        }
        const size_t offset=static_cast<size_t>(row)*width+unit;
        const unsigned qx=Units == 4 ? *reinterpret_cast<const unsigned*>(quant+offset) : *reinterpret_cast<const unsigned short*>(quant+offset);
        const unsigned qy=Units == 4 ? *reinterpret_cast<const unsigned*>(quant+offset+half) : *reinterpret_cast<const unsigned short*>(quant+offset+half);
        #pragma unroll
        for (int k=0;k<Units;++k) {
            const int a=static_cast<signed char>(qx>>(8*k)), b=static_cast<signed char>(qy>>(8*k));
            if (a!=-128 && b!=-128) { x[k]+=a/256.0f; y[k]+=b/256.0f; }
            else {
                float wx=weights[offset+k], wy=weights[offset+k+half];
                if (virtual_rows && (!sfnn_cyf_extra_base(base) || static_cast<size_t>(row)<SFNN_HALFKA_HM2_BASE_INPUT_SIZE)) {
                    const size_t v=(base+static_cast<size_t>(row)%virtual_rows)*width+unit+k;
                    wx=__fadd_rn(wx,__fmul_rn(alpha,weights[v]));
                    wy=__fadd_rn(wy,__fmul_rn(alpha,weights[v+half]));
                }
                x[k]+=nearbyintf(wx*256.0f)/256.0f;
                y[k]+=nearbyintf(wy*256.0f)/256.0f;
            }
        }
    }
    constexpr float cap=255.0f/256.0f;
    #pragma unroll
    for (int k=0;k<Units;++k) {
        const size_t out=sample*width+column+k;
        if (!isfinite(x[k]) || !isfinite(y[k])) { output[out]=NAN; continue; }
        const float cx=fminf(cap,fmaxf(0.0f,x[k])), cy=fminf(cap,fmaxf(0.0f,y[k]));
        output[out]=floorf(cx*cy*128.0f+1e-5f)/128.0f;
        cache[out]=static_cast<unsigned short>(__float2int_rn(cx*256.0f) | (__float2int_rn(cy*256.0f)<<8));
    }
}

// Compute a 16-position by 64-channel tile, then transpose its output through
// shared memory. The activation cache remains in position-major order.
__global__ void sfnn2_ft_fake_forward_transposed(const int* stm, const int* nstm,
    const float* weights, const float* bias, float* output, unsigned short* cache,
    const signed char* quant, size_t batch, size_t active, size_t rows, size_t width,
    size_t base, size_t virtual_rows, float alpha) {
    __shared__ float tile[16][65];
    const size_t tiles=width/64, sample_base=(static_cast<size_t>(blockIdx.x)/tiles)*16;
    const size_t column_base=(static_cast<size_t>(blockIdx.x)%tiles)*64;
    const unsigned lane=threadIdx.x, slot=lane/16, quad=lane%16;
    const size_t sample=sample_base+slot, column=column_base+quad*4, half=width/2, unit=column%half;
    float x[4]={}, y[4]={};
    bool valid=sample<batch;
    if (valid) {
        #pragma unroll
        for (int k=0;k<4;++k) {
            x[k]=nearbyintf(bias[unit+k]*256.0f)/256.0f;
            y[k]=nearbyintf(bias[unit+k+half]*256.0f)/256.0f;
        }
        const int* indices=(column>=half ? nstm : stm)+sample*active;
        for (size_t j=0;j<active;++j) {
            const int row=indices[j];
            if (row<0) continue;
            if (static_cast<size_t>(row)>=(virtual_rows ? base : rows)) { valid=false; break; }
            const size_t offset=static_cast<size_t>(row)*width+unit;
            const unsigned qx=*reinterpret_cast<const unsigned*>(quant+offset);
            const unsigned qy=*reinterpret_cast<const unsigned*>(quant+offset+half);
            #pragma unroll
            for (int k=0;k<4;++k) {
                const int a=static_cast<signed char>(qx>>(8*k)), b=static_cast<signed char>(qy>>(8*k));
                if (a!=-128 && b!=-128) { x[k]+=a/256.0f; y[k]+=b/256.0f; }
                else {
                    float wx=weights[offset+k], wy=weights[offset+k+half];
                    if (virtual_rows && (!sfnn_cyf_extra_base(base) || static_cast<size_t>(row)<SFNN_HALFKA_HM2_BASE_INPUT_SIZE)) {
                        const size_t v=(base+static_cast<size_t>(row)%virtual_rows)*width+unit+k;
                        wx=__fadd_rn(wx,__fmul_rn(alpha,weights[v]));
                        wy=__fadd_rn(wy,__fmul_rn(alpha,weights[v+half]));
                    }
                    x[k]+=nearbyintf(wx*256.0f)/256.0f;
                    y[k]+=nearbyintf(wy*256.0f)/256.0f;
                }
            }
        }
    }
    constexpr float cap=255.0f/256.0f;
    #pragma unroll
    for (int k=0;k<4;++k) {
        float value=NAN;
        if (valid && isfinite(x[k]) && isfinite(y[k])) {
            const float cx=fminf(cap,fmaxf(0.0f,x[k])), cy=fminf(cap,fmaxf(0.0f,y[k]));
            value=floorf(cx*cy*128.0f+1e-5f)/128.0f;
            cache[sample*width+column+k]=static_cast<unsigned short>(__float2int_rn(cx*256.0f) | (__float2int_rn(cy*256.0f)<<8));
        }
        tile[slot][quad*4+k]=value;
    }
    __syncthreads();
    const unsigned out_slot=lane%16, out_quad=lane/16;
    if (sample_base+out_slot<batch) {
        #pragma unroll
        for (int k=0;k<4;++k)
            output[(column_base+out_quad*4+k)*batch+sample_base+out_slot]=tile[out_slot][out_quad*4+k];
    }
}

// Prepare one gradient vector per position and perspective. The existing
// feature-to-position inverse index then gathers each physical row once.
__global__ void sfnn2_ft_pregrad_kernel(const float* upstream, const float* output,
    const unsigned short* cache, __half* first, __half* second, float* gb,
    size_t batch, size_t width, unsigned long long* counts) {
    const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= batch * width) return;
    const size_t sample = t / width, column = t % width, half = width / 2, unit = column % half;
    const unsigned packed = cache[t];
    const int x = packed & 255, y = packed >> 8;
    const float g = upstream[t];
    const bool valid = !isnan(output[t]);
    const float dx = valid && x > 0 && x < 255 ? g * (y / 256.0f) : 0.0f;
    const float dy = valid && y > 0 && y < 255 ? g * (x / 256.0f) : 0.0f;
    atomicAdd(gb + unit, dx);
    atomicAdd(gb + unit + half, dy);
    __half* pre = (column < half ? first : second) + sample * width;
    const float scale = 16384.0f * static_cast<float>(batch);
    pre[unit] = sfnn_scaled_half_gradient(dx, scale, counts);
    pre[unit + half] = sfnn_scaled_half_gradient(dy, scale, counts);
}

// Unquantized FT backward: recompute the exact activations and combine
// four positions before updating the shared bias gradient.
__global__ void sfnn2_ft_float_pregrad_bias_tile(const int* stm, const int* nstm,
    const float* weights, const float* bias, const float* upstream, float* output,
    __half* first_half, __half* second_half, float* first_float, float* second_float,
    float* gb, size_t batch, size_t active, size_t rows, size_t width,
    size_t base, size_t virtual_rows, float alpha, unsigned long long* counts) {
    __shared__ float sx[4][64], sy[4][64];
    const unsigned slot=threadIdx.x/64, u=threadIdx.x%64;
    const size_t tiles=width/64, sample=(static_cast<size_t>(blockIdx.x)/tiles)*4+slot;
    const size_t column=(static_cast<size_t>(blockIdx.x)%tiles)*64+u;
    const size_t half=width/2, unit=column%half;
    float dx=0.0f, dy=0.0f;
    if (sample<batch) {
        const int* indices=(column>=half ? nstm : stm)+sample*active;
        float x=bias[unit], y=bias[unit+half]; bool valid=true;
        for (size_t j=0;j<active;++j) {
            const int row=indices[j];
            if (row<0) continue;
            if (static_cast<size_t>(row)>=(virtual_rows ? base : rows)) { valid=false; break; }
            const size_t offset=static_cast<size_t>(row)*width+unit;
            float wx=weights[offset], wy=weights[offset+half];
            if (virtual_rows && (!sfnn_cyf_extra_base(base) || static_cast<size_t>(row)<SFNN_HALFKA_HM2_BASE_INPUT_SIZE)) {
                const size_t v=(base+static_cast<size_t>(row)%virtual_rows)*width+unit;
                wx=__fadd_rn(wx,__fmul_rn(alpha,weights[v])); wy=__fadd_rn(wy,__fmul_rn(alpha,weights[v+half]));
            }
            x+=wx; y+=wy;
        }
        const size_t t=sample*width+column;
        constexpr float cap=255.0f/256.0f;
        const float cx=fminf(cap,fmaxf(0.0f,x)), cy=fminf(cap,fmaxf(0.0f,y));
        output[t]=valid ? cx*cy : NAN;
        const float g=upstream[t];
        dx=valid && x>0.0f && x<cap ? g*cy : 0.0f;
        dy=valid && y>0.0f && y<cap ? g*cx : 0.0f;
        if (first_half) {
            __half* pre=(column<half ? first_half : second_half)+sample*width;
            const float scale=16384.0f*static_cast<float>(batch);
            pre[unit]=sfnn_scaled_half_gradient(dx,scale,counts);
            pre[unit+half]=sfnn_scaled_half_gradient(dy,scale,counts);
        } else {
            float* pre=(column<half ? first_float : second_float)+sample*width;
            pre[unit]=dx; pre[unit+half]=dy;
        }
    }
    sx[slot][u]=dx; sy[slot][u]=dy; __syncthreads();
    if (slot==0) {
        atomicAdd(gb+unit,(sx[0][u]+sx[1][u])+(sx[2][u]+sx[3][u]));
        atomicAdd(gb+unit+half,(sy[0][u]+sy[1][u])+(sy[2][u]+sy[3][u]));
    }
}

// Use the exact, unquantized forward accumulators for the FT derivative.
__global__ void sfnn2_ft_float_cached_pregrad(const float* upstream, const float* cache,
    __half* first_half, __half* second_half, float* first_float, float* second_float,
    float* gb, size_t batch, size_t width, unsigned long long* counts) {
    __shared__ float sx[4][64], sy[4][64];
    const unsigned slot=threadIdx.x/64, u=threadIdx.x%64;
    const size_t tiles=width/64, sample=(static_cast<size_t>(blockIdx.x)/tiles)*4+slot;
    const size_t column=(static_cast<size_t>(blockIdx.x)%tiles)*64+u;
    const size_t half=width/2, unit=column%half;
    float dx=0.0f, dy=0.0f;
    if (sample<batch) {
        const size_t t=sample*width+column;
        const float x=cache[2*t], y=cache[2*t+1], g=upstream[t];
        constexpr float cap=255.0f/256.0f;
        const float cx=fminf(cap,fmaxf(0.0f,x)), cy=fminf(cap,fmaxf(0.0f,y));
        dx=x>0.0f && x<cap ? g*cy : 0.0f;
        dy=y>0.0f && y<cap ? g*cx : 0.0f;
        if (first_half) {
            __half* pre=(column<half ? first_half : second_half)+sample*width;
            const float scale=16384.0f*static_cast<float>(batch);
            pre[unit]=sfnn_scaled_half_gradient(dx,scale,counts);
            pre[unit+half]=sfnn_scaled_half_gradient(dy,scale,counts);
        } else {
            float* pre=(column<half ? first_float : second_float)+sample*width;
            pre[unit]=dx; pre[unit+half]=dy;
        }
    }
    sx[slot][u]=dx; sy[slot][u]=dy; __syncthreads();
    if (slot==0) {
        atomicAdd(gb+unit,(sx[0][u]+sx[1][u])+(sx[2][u]+sx[3][u]));
        atomicAdd(gb+unit+half,(sy[0][u]+sy[1][u])+(sy[2][u]+sy[3][u]));
    }
}

// Four positions share a tile of 64 channels. Reduce their bias gradients
// before updating global memory; weight gradients keep per-position rounding.
__global__ void sfnn2_ft_pregrad_bias_tile(const float* upstream, const float* output,
    const unsigned short* cache, __half* first, __half* second, float* gb,
    size_t batch, size_t width, unsigned long long* counts) {
    __shared__ float sx[4][64], sy[4][64];
    const unsigned slot = threadIdx.x / 64, u = threadIdx.x % 64;
    const size_t tiles = width / 64;
    const size_t sample = (static_cast<size_t>(blockIdx.x) / tiles) * 4 + slot;
    const size_t column = (static_cast<size_t>(blockIdx.x) % tiles) * 64 + u;
    const size_t half = width / 2, unit = column % half;
    float dx = 0.0f, dy = 0.0f;
    if (sample < batch) {
        const size_t t = sample * width + column;
        const unsigned packed = cache[t];
        const int x = packed & 255, y = packed >> 8;
        const float g = upstream[t];
        const bool valid = !isnan(output[t]);
        dx = valid && x > 0 && x < 255 ? g * (y / 256.0f) : 0.0f;
        dy = valid && y > 0 && y < 255 ? g * (x / 256.0f) : 0.0f;
        __half* pre = (column < half ? first : second) + sample * width;
        const float scale = 16384.0f * static_cast<float>(batch);
        pre[unit] = sfnn_scaled_half_gradient(dx, scale, counts);
        pre[unit + half] = sfnn_scaled_half_gradient(dy, scale, counts);
    }
    sx[slot][u] = dx; sy[slot][u] = dy;
    __syncthreads();
    if (slot == 0) {
        atomicAdd(gb + unit, (sx[0][u] + sx[1][u]) + (sx[2][u] + sx[3][u]));
        atomicAdd(gb + unit + half, (sy[0][u] + sy[1][u]) + (sy[2][u] + sy[3][u]));
    }
}

__global__ void sfnn2_ft_pregrad_f32_tile(const float* upstream, const float* output,
    const unsigned short* cache, float* first, float* second, float* gb, size_t batch, size_t width) {
    __shared__ float sx[4][64], sy[4][64];
    const unsigned slot = threadIdx.x / 64, u = threadIdx.x % 64;
    const size_t tiles = width / 64;
    const size_t sample = (static_cast<size_t>(blockIdx.x) / tiles) * 4 + slot;
    const size_t column = (static_cast<size_t>(blockIdx.x) % tiles) * 64 + u;
    const size_t half = width / 2, unit = column % half;
    float dx=0.0f,dy=0.0f;
    if (sample < batch) {
        const size_t t=sample*width+column;
        const unsigned packed=cache[t]; const int x=packed&255, y=packed>>8;
        const float g=upstream[t]; const bool valid=!isnan(output[t]);
        dx=valid && x>0 && x<255 ? g*(y/256.0f) : 0.0f;
        dy=valid && y>0 && y<255 ? g*(x/256.0f) : 0.0f;
        float* pre=(column<half ? first : second)+sample*width;
        pre[unit]=dx; pre[unit+half]=dy;
    }
    sx[slot][u]=dx; sy[slot][u]=dy;
    __syncthreads();
    if (slot==0) {
        atomicAdd(gb+unit,(sx[0][u]+sx[1][u])+(sx[2][u]+sx[3][u]));
        atomicAdd(gb+unit+half,(sy[0][u]+sy[1][u])+(sy[2][u]+sy[3][u]));
    }
}

__global__ void sfnn2_ft_virtual_grad_kernel(float* gradients, size_t base, size_t factorized_rows,
    size_t virtual_rows, size_t width, float alpha) {
    const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= virtual_rows * width) return;
    const size_t row = t / width, unit = t % width;
    float sum = 0.0f;
    for (size_t feature = row; feature < factorized_rows; feature += virtual_rows)
        sum += gradients[feature * width + unit];
    gradients[base * width + t] = alpha * sum;
}

// Leave space for the FT gradient scratch and later validation buffers.
extern "C" int bulletou_sfnn2_float_cache_fits(BulletOuCudaCppContext* ctx, size_t cache_bytes) {
    if (!ctx || set_context_device(ctx)) return 0;
    size_t free_bytes=0,total_bytes=0;
    if (cudaMemGetInfo(&free_bytes,&total_bytes)!=cudaSuccess) return 0;
    constexpr size_t reserve=static_cast<size_t>(3)*1024*1024*1024;
    return free_bytes>reserve && cache_bytes<=(free_bytes-reserve)/2;
}

extern "C" int bulletou_sfnn2_ft_reference(
    BulletOuCudaCppContext* ctx, BulletOuCudaCppI32Buffer* stm, BulletOuCudaCppI32Buffer* nstm,
    BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppF32Buffer* bias, BulletOuCudaCppF32Buffer* upstream,
    BulletOuCudaCppF32Buffer* output, BulletOuCudaCppF32Buffer* gw, BulletOuCudaCppF32Buffer* gb,
    size_t batch, size_t active, size_t rows, size_t width, int qat,
    size_t base, size_t virtual_rows, float alpha, BulletOuCudaCppF32Buffer* cache, BulletOuCudaCppF32Buffer* quant_ft, int half_grad, int output_transposed) {
    if (!ctx || !batch || batch > 16777216 || !active || active > 4096 || !rows || rows > 1000000 ||
        !width || width > 4096 || width % 2 || !isfinite(alpha) || alpha < 0.0f ||
        (virtual_rows && (!base || base > rows || virtual_rows != rows-base)) ||
        (!virtual_rows && base != 0)) return fail_message("invalid SFNNv20 FT reference shape");
    if (validate_i32_buffer(ctx,stm,batch*active,"SFNNv20 stm") || validate_i32_buffer(ctx,nstm,batch*active,"SFNNv20 nstm") ||
        validate_buffer(ctx,weights,rows*width,"SFNNv20 FT weights") || validate_buffer(ctx,bias,width,"SFNNv20 FT bias") ||
        validate_buffer(ctx,output,batch*width,"SFNNv20 FT output") || set_context_device(ctx)) return -1;
    if (cache && validate_buffer(ctx,cache,(batch*width+1)/2,"SFNNv20 FT cache")) return -1;
    if (quant_ft && (!qat || validate_buffer(ctx,quant_ft,((virtual_rows ? base : rows)*width+3)/4,"SFNNv20 quantized FT"))) return -1;
    if (upstream) {
        if (half_grad && prepare_sfnn_ft_half_gradients(ctx,0)) return -1;
        if (validate_buffer(ctx,upstream,batch*width,"SFNNv20 FT upstream") ||
            validate_buffer(ctx,gw,rows*width,"SFNNv20 FT gw") || validate_buffer(ctx,gb,width,"SFNNv20 FT gb")) return -1;
        if (cudaMemsetAsync(gw->ptr,0,gw->len*sizeof(float),ctx->stream)!=cudaSuccess ||
            cudaMemsetAsync(gb->ptr,0,gb->len*sizeof(float),ctx->stream)!=cudaSuccess)
            return fail_message("SFNNv20 FT gradient reset failed");
    }
    int blocks=0;
    if (block_count_1d(batch*width,256,&blocks,"SFNNv20 FT reference")) return -1;
    if (output_transposed) {
        if (upstream || !cache || !quant_ft || qat != 2 || width%128 != 0)
            return fail_message("invalid SFNNv20 transposed FT forward configuration");
        const size_t tile_blocks=((batch+15)/16)*(width/64);
        if (tile_blocks>static_cast<size_t>(INT_MAX)) return fail_message("SFNNv20 transposed FT grid too large");
        sfnn2_ft_fake_forward_transposed<<<static_cast<unsigned>(tile_blocks),256,0,ctx->stream>>>(stm->ptr,nstm->ptr,
            weights->ptr,bias->ptr,output->ptr,reinterpret_cast<unsigned short*>(cache->ptr),
            reinterpret_cast<const signed char*>(quant_ft->ptr),batch,active,rows,width,base,virtual_rows,alpha);
        return check_kernel_launch("SFNNv20 transposed FT forward");
    }
    const bool float_cache = qat == 0 && cache && cache->len >= 2*batch*width &&
        std::getenv("BULLETOU_SFNN2_FLOAT_FT_FORWARD_REFERENCE") == nullptr;
    if (!upstream && (!cache || float_cache) && qat == 0 && width % 4 == 0 &&
        std::getenv("BULLETOU_SFNN2_FLOAT_FT_FORWARD_REFERENCE") == nullptr) {
        const bool four = width % 8 == 0 && std::getenv("BULLETOU_SFNN2_FLOAT_FT_FORWARD_FOUR") != nullptr;
        int pair_blocks=0;
        if (block_count_1d(batch*(width/(four ? 4 : 2)),256,&pair_blocks,"SFNNv20 float FT pair forward")) return -1;
        if (four) sfnn2_ft_float_forward_pair<4><<<pair_blocks,256,0,ctx->stream>>>(stm->ptr,nstm->ptr,weights->ptr,bias->ptr,output->ptr,float_cache ? cache->ptr : nullptr,batch,active,rows,width,base,virtual_rows,alpha);
        else sfnn2_ft_float_forward_pair<2><<<pair_blocks,256,0,ctx->stream>>>(stm->ptr,nstm->ptr,weights->ptr,bias->ptr,output->ptr,float_cache ? cache->ptr : nullptr,batch,active,rows,width,base,virtual_rows,alpha);
        return check_kernel_launch("SFNNv20 float FT pair forward");
    }
    if (!upstream && cache && quant_ft && qat == 2 && width % 4 == 0 &&
        std::getenv("BULLETOU_SFNN2_FT_FORWARD_REFERENCE") == nullptr) {
        int pair_blocks=0;
        const bool four = width % 8 == 0 &&
            (std::getenv("BULLETOU_SFNN2_FT_FORWARD_FOUR") != nullptr ||
             ((width == 2048 || width == 2304) && std::getenv("BULLETOU_SFNN2_FT_FORWARD_FOUR_REFERENCE") == nullptr));
        if (block_count_1d(batch*(width/(four ? 4 : 2)),256,&pair_blocks,"SFNNv20 FT pair forward")) return -1;
        if (four)
            sfnn2_ft_fake_forward_pair<4><<<pair_blocks,256,0,ctx->stream>>>(stm->ptr,nstm->ptr,weights->ptr,bias->ptr,
                output->ptr,reinterpret_cast<unsigned short*>(cache->ptr),reinterpret_cast<const signed char*>(quant_ft->ptr),
                batch,active,rows,width,base,virtual_rows,alpha);
        else
            sfnn2_ft_fake_forward_pair<2><<<pair_blocks,256,0,ctx->stream>>>(stm->ptr,nstm->ptr,weights->ptr,bias->ptr,
                output->ptr,reinterpret_cast<unsigned short*>(cache->ptr),reinterpret_cast<const signed char*>(quant_ft->ptr),
                batch,active,rows,width,base,virtual_rows,alpha);
        return check_kernel_launch("SFNNv20 FT pair forward");
    }
    // A full-sized float cache stores exact unquantized accumulators; the smaller cache selects recomputation.
    if (upstream && cache && (qat == 0 || qat == 2) && sfnn_hm2_or_cyf_base(base) &&
        virtual_rows && (width == 1024 || width == 1536 || width == 2048 || width == 2304) && batch >= 1024 &&
        std::getenv("BULLETOU_SFNN2_FT_REFERENCE") == nullptr) {
        const size_t n = batch * width;
        __half* first = nullptr; __half* second = nullptr;
        float* first_f32 = nullptr; float* second_f32 = nullptr;
        if (half_grad) {
            if (ctx->sfnn2_ft_float_grads) {
                const cudaError_t status = cudaFree(ctx->sfnn2_ft_float_grads);
                if (status != cudaSuccess) return fail("release SFNNv20 FT float gradients",status);
                ctx->sfnn2_ft_float_grads=nullptr; ctx->sfnn2_ft_float_grads_len=0;
            }
            if (prepare_sfnn_ft_half_gradients(ctx, n)) return -1;
            first = ctx->sfnn_ft_half_grads; second = first+n;
        } else {
            if (ctx->sfnn_ft_half_grads) {
                const cudaError_t status = cudaFree(ctx->sfnn_ft_half_grads);
                if (status != cudaSuccess) return fail("release SFNNv20 FT half gradients",status);
                ctx->sfnn_ft_half_grads=nullptr; ctx->sfnn_ft_half_grads_len=0;
            }
            if (ensure_f32_scratch(&ctx->sfnn2_ft_float_grads,&ctx->sfnn2_ft_float_grads_len,2*n,"SFNNv20 FT float gradients")) return -1;
            first_f32=ctx->sfnn2_ft_float_grads; second_f32=first_f32+n;
        }
        if (qat == 0 && float_cache) {
            const size_t tile_blocks=((batch+3)/4)*(width/64);
            sfnn2_ft_float_cached_pregrad<<<static_cast<unsigned>(tile_blocks),256,0,ctx->stream>>>(upstream->ptr,cache->ptr,
                first,second,first_f32,second_f32,gb->ptr,batch,width,half_grad ? ctx->sfnn_ft_half_grad_clipped : nullptr);
        } else if (qat == 0 && std::getenv("BULLETOU_SFNN2_FLOAT_FT_BIAS_REFERENCE") != nullptr) {
            sfnn2_ft_reference_kernel<<<blocks,256,0,ctx->stream>>>(stm->ptr,nstm->ptr,weights->ptr,bias->ptr,
                upstream->ptr,output->ptr,gw->ptr,gb->ptr,batch,active,rows,width,qat,base,virtual_rows,alpha,nullptr,nullptr,
                half_grad ? ctx->sfnn_ft_half_grad_clipped : nullptr,first,second,first_f32,second_f32);
        } else if (qat == 0) {
            const size_t tile_blocks=((batch+3)/4)*(width/64);
            sfnn2_ft_float_pregrad_bias_tile<<<static_cast<unsigned>(tile_blocks),256,0,ctx->stream>>>(stm->ptr,nstm->ptr,
                weights->ptr,bias->ptr,upstream->ptr,output->ptr,first,second,first_f32,second_f32,gb->ptr,
                batch,active,rows,width,base,virtual_rows,alpha,half_grad ? ctx->sfnn_ft_half_grad_clipped : nullptr);
        } else if (!half_grad) {
            const size_t tile_blocks = ((batch + 3) / 4) * (width / 64);
            sfnn2_ft_pregrad_f32_tile<<<static_cast<unsigned>(tile_blocks),256,0,ctx->stream>>>(upstream->ptr,output->ptr,
                reinterpret_cast<unsigned short*>(cache->ptr),first_f32,second_f32,gb->ptr,batch,width);
        } else if (std::getenv("BULLETOU_SFNN2_FT_BIAS_REFERENCE") == nullptr) {
            const size_t tile_blocks = ((batch + 3) / 4) * (width / 64);
            sfnn2_ft_pregrad_bias_tile<<<static_cast<unsigned>(tile_blocks),256,0,ctx->stream>>>(upstream->ptr,output->ptr,
                reinterpret_cast<unsigned short*>(cache->ptr),first,second,gb->ptr,batch,width,ctx->sfnn_ft_half_grad_clipped);
        } else {
            sfnn2_ft_pregrad_kernel<<<blocks,256,0,ctx->stream>>>(upstream->ptr,output->ptr,
                reinterpret_cast<unsigned short*>(cache->ptr),first,second,gb->ptr,batch,width,ctx->sfnn_ft_half_grad_clipped);
        }
        if (check_kernel_launch("SFNNv20 FT pregrad")) return -1;
        const auto gather = [&](const int* indices, const __half* pre, const float* pre_f32) -> int {
            if (launch_sfnn_build_inverse_index(ctx,indices,batch,active,base)) return -1;
            const dim3 block(64,4);
            if (half_grad) {
                const dim3 grid(static_cast<unsigned>((base+3)/4),static_cast<unsigned>((width+127)/128));
                sfnn_half_grad_gather2<<<grid,block,0,ctx->stream>>>(pre,ctx->sfnn_inverse_positions,
                    ctx->sfnn_inverse_offsets,gw->ptr,base,width,1.0f/(16384.0f*batch));
            } else {
                const dim3 grid(static_cast<unsigned>((base+3)/4),static_cast<unsigned>((width+63)/64));
                sfnn_inverse_gather_l0w_gradients_kernel<<<grid,block,0,ctx->stream>>>(pre_f32,ctx->sfnn_inverse_positions,
                    ctx->sfnn_inverse_offsets,gw->ptr,base,width,1,true);
            }
            return check_kernel_launch("SFNNv20 FT gradient gather");
        };
        if (gather(stm->ptr,first,first_f32) || gather(nstm->ptr,second,second_f32)) return -1;
        int virtual_blocks = 0;
        if (block_count_1d(virtual_rows*width,256,&virtual_blocks,"SFNNv20 FT virtual gradients")) return -1;
        const size_t factorized_rows = sfnn_cyf_extra_base(base) ? SFNN_HALFKA_HM2_BASE_INPUT_SIZE : base;
        sfnn2_ft_virtual_grad_kernel<<<virtual_blocks,256,0,ctx->stream>>>(gw->ptr,base,factorized_rows,virtual_rows,width,alpha);
        return check_kernel_launch("SFNNv20 FT virtual gradients");
    }
    sfnn2_ft_reference_kernel<<<blocks,256,0,ctx->stream>>>(stm->ptr,nstm->ptr,weights->ptr,bias->ptr,
        upstream?upstream->ptr:nullptr,output->ptr,gw?gw->ptr:nullptr,gb?gb->ptr:nullptr,batch,active,rows,width,qat,base,virtual_rows,alpha,cache?reinterpret_cast<unsigned short*>(cache->ptr):nullptr,quant_ft?reinterpret_cast<const signed char*>(quant_ft->ptr):nullptr,
        upstream && half_grad ? ctx->sfnn_ft_half_grad_clipped : nullptr, nullptr, nullptr, nullptr, nullptr);
    return check_kernel_launch("SFNNv20 FT reference");
}

__global__ void sfnn2_prepare_ft_kernel(const float* weights, signed char* out, size_t physical, size_t width,
    size_t virtual_rows, float alpha, int fake) {
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= physical*width) return;
    const size_t row=i/width, unit=i%width;
    float value=weights[i];
    if (virtual_rows && (!sfnn_cyf_extra_base(physical) || row < SFNN_HALFKA_HM2_BASE_INPUT_SIZE))
        value=__fadd_rn(value,__fmul_rn(alpha,weights[(physical+row%virtual_rows)*width+unit]));
    const float q=nearbyintf(value*256.0f);
    out[i]=fake && (!isfinite(q) || q < -127.0f || q > 127.0f) ? static_cast<signed char>(-128)
        : static_cast<signed char>(__float2int_rn(fminf(127.0f,fmaxf(-127.0f,value*256.0f))));
}

extern "C" int bulletou_sfnn2_prepare_ft(BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* weights,
    BulletOuCudaCppF32Buffer* out, size_t physical, size_t virtual_rows, size_t width, float alpha, int fake) {
    if (!ctx || !physical || physical > 1000000 || virtual_rows > 1000000-physical || !width || width > 4096 ||
        !isfinite(alpha) || alpha < 0.0f || validate_buffer(ctx,weights,(physical+virtual_rows)*width,"SFNNv20 FT weights") ||
        validate_buffer(ctx,out,(physical*width+3)/4,"SFNNv20 quantized FT") || set_context_device(ctx))
        return fail_message("invalid SFNNv20 quantized FT shape");
    int blocks=0;
    if (block_count_1d(physical*width,256,&blocks,"SFNNv20 prepare FT")) return -1;
    sfnn2_prepare_ft_kernel<<<blocks,256,0,ctx->stream>>>(weights->ptr,reinterpret_cast<signed char*>(out->ptr),physical,width,virtual_rows,alpha,fake);
    return check_kernel_launch("SFNNv20 prepare FT");
}

__global__ void sfnn2_ft_clip_effective_kernel(float* weights, size_t base, size_t virtual_rows, size_t width, float alpha) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= base * width) return;
    const size_t row = i / width;
    const size_t col = i % width;
    const bool factorized = virtual_rows && (!sfnn_cyf_extra_base(base) || row < SFNN_HALFKA_HM2_BASE_INPUT_SIZE);
    const float shared = factorized ? __fmul_rn(alpha,weights[(base + row % virtual_rows) * width + col]) : 0.0f;
    const float effective = __fadd_rn(weights[i],shared);
    const float limit = 127.0f / 256.0f;
    weights[i] = __fsub_rn(fminf(limit,fmaxf(-limit,effective)),shared);
}

extern "C" int bulletou_sfnn2_ft_clip_effective(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* weights, size_t base, size_t virtual_rows, size_t width, float alpha) {
    if (!ctx || !base || base > 1000000 || virtual_rows > 1000000 - base ||
        !width || width > 4096 || !isfinite(alpha) || alpha < 0.0f ||
        validate_buffer(ctx,weights,(base+virtual_rows)*width,"SFNNv20 FT clip") || set_context_device(ctx))
        return fail_message("invalid SFNNv20 FT clip arguments");
    int blocks=0;
    if (block_count_1d(base*width,256,&blocks,"SFNNv20 FT clip")) return -1;
    sfnn2_ft_clip_effective_kernel<<<blocks,256,0,ctx->stream>>>(weights->ptr,base,virtual_rows,width,alpha);
    return check_kernel_launch("SFNNv20 FT clip");
}

// Five 32-bit words: raw-bound count (u64), unrepresentable-after-rounding
// count (u64), and maximum absolute effective weight (positive float bits).
__global__ void sfnn2_ft_range_stats_kernel(const float* weights, unsigned long long* counts,
    unsigned* max_bits, size_t base, size_t virtual_rows, size_t width, float alpha) {
    __shared__ unsigned raw[256], rounded[256], maximum[256];
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    unsigned r=0, q=0, m=0;
    if (i < base*width) {
        const size_t row=i/width, col=i%width;
        const bool factorized=virtual_rows && (!sfnn_cyf_extra_base(base) || row<SFNN_HALFKA_HM2_BASE_INPUT_SIZE);
        const float shared=factorized ? __fmul_rn(alpha,weights[(base+row%virtual_rows)*width+col]) : 0.0f;
        const float effective=__fadd_rn(weights[i],shared);
        const float magnitude=fabsf(effective);
        r = !isfinite(effective) || magnitude > 127.0f/256.0f;
        const float quant=nearbyintf(effective*256.0f);
        q = !isfinite(quant) || quant < -127.0f || quant > 127.0f;
        m = isfinite(magnitude) ? __float_as_uint(magnitude) : 0x7f800000u;
    }
    raw[threadIdx.x]=r; rounded[threadIdx.x]=q; maximum[threadIdx.x]=m;
    __syncthreads();
    for (int k=128; k>0; k>>=1) {
        if (threadIdx.x<k) { raw[threadIdx.x]+=raw[threadIdx.x+k];
            rounded[threadIdx.x]+=rounded[threadIdx.x+k]; maximum[threadIdx.x]=max(maximum[threadIdx.x],maximum[threadIdx.x+k]); }
        __syncthreads();
    }
    if (threadIdx.x==0) { atomicAdd(counts,static_cast<unsigned long long>(raw[0]));
        atomicAdd(counts+1,static_cast<unsigned long long>(rounded[0])); atomicMax(max_bits,maximum[0]); }
}

extern "C" int bulletou_sfnn2_ft_range_stats(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppF32Buffer* out,
    size_t base, size_t virtual_rows, size_t width, float alpha) {
    if (!ctx || !base || base>1000000 || virtual_rows>1000000-base || !width || width>4096 ||
        !isfinite(alpha) || alpha<0.0f || validate_buffer(ctx,weights,(base+virtual_rows)*width,"SFNNv20 FT weights") ||
        validate_buffer(ctx,out,5,"SFNNv20 FT range stats") || set_context_device(ctx))
        return fail_message("invalid SFNNv20 FT range stats arguments");
    if (cudaMemsetAsync(out->ptr,0,5*sizeof(float),ctx->stream)!=cudaSuccess) return fail_message("SFNNv20 FT range stats clear failed");
    int blocks=0; if (block_count_1d(base*width,256,&blocks,"SFNNv20 FT range stats")) return -1;
    sfnn2_ft_range_stats_kernel<<<blocks,256,0,ctx->stream>>>(weights->ptr,
        reinterpret_cast<unsigned long long*>(out->ptr),reinterpret_cast<unsigned*>(out->ptr)+4,base,virtual_rows,width,alpha);
    return check_kernel_launch("SFNNv20 FT range stats");
}

__global__ void sfnn2_probe_kernel(const float* weights, size_t weight_count, const int* indices, float* out, size_t n) {
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<n) out[i] = indices[i] < 0 || static_cast<size_t>(indices[i]) >= weight_count ? NAN : weights[indices[i]];
}

extern "C" int bulletou_sfnn2_probe(BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* weights,
    BulletOuCudaCppI32Buffer* indices, BulletOuCudaCppF32Buffer* output, size_t n) {
    if (!ctx || !weights || !n || validate_i32_buffer(ctx,indices,n,"SFNNv20 probe indices") ||
        validate_buffer(ctx,output,n,"SFNNv20 probe output") || set_context_device(ctx)) return -1;
    int blocks=0;
    if (block_count_1d(n,256,&blocks,"SFNNv20 probe")) return -1;
    sfnn2_probe_kernel<<<blocks,256,0,ctx->stream>>>(weights->ptr,weights->len,indices->ptr,output->ptr,n);
    return check_kernel_launch("SFNNv20 probe");
}
