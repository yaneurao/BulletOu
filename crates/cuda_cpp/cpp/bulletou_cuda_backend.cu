#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <cstdlib>

// Auxiliary loss: strength * sum_b(sum_weights_b/N) * mean_u relu(abs(weighted_mean_b z_u)-0.9)^2.
// Zero-weight records do not participate; normalization matches task loss (batch size N).
// It constrains a unit's population mean, NOT every individual activation.
__global__ void experiment_l1_mean_penalty(const float* z, const int* buckets, const float* entry_weights, float* grad,
    size_t batch, size_t hidden, size_t stride, float strength) {
    const size_t unit = blockIdx.x % hidden;
    const int bucket = static_cast<int>(blockIdx.x / hidden);
    __shared__ float sums[256];
    __shared__ float counts[256];
    float sum = 0.0f; float count = 0.0f;
    for (size_t i = threadIdx.x; i < batch; i += 256) {
        if (buckets[i] == bucket && entry_weights[i] > 0.0f) {
            sum += entry_weights[i] * z[i*stride+unit]; count += entry_weights[i];
        }
    }
    sums[threadIdx.x] = sum; counts[threadIdx.x] = count;
    __syncthreads();
    for (int d=128; d>0; d/=2) {
        if (threadIdx.x < d) { sums[threadIdx.x] += sums[threadIdx.x+d]; counts[threadIdx.x] += counts[threadIdx.x+d]; }
        __syncthreads();
    }
    float mean = counts[0] ? sums[0]/counts[0] : 0.0f;
    float g = 2.0f * strength * copysignf(fmaxf(fabsf(mean)-0.9f,0.0f),mean) / (batch*hidden);
    for (size_t i = threadIdx.x; i < batch; i += 256) {
        if (buckets[i] == bucket && entry_weights[i] > 0.0f) grad[i*stride+unit] += entry_weights[i] * g;
    }
}

// Experimental L1 centering reduction, never used by default training.
__global__ void experiment_mean_partial(const float* x, float* scratch, size_t rows, size_t cols) {
    size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    float sum = 0.0f;
    for (size_t row = blockIdx.y; row < rows; row += 32) sum += x[row * cols + col];
    scratch[blockIdx.y * cols + col] = sum;
}
__global__ void experiment_mean_finish(float* scratch, size_t rows, size_t cols) {
    size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    float sum = 0.0f;
    for (size_t p = 0; p < 32; ++p) sum += scratch[p * cols + col];
    scratch[col] = sum / static_cast<float>(rows);
}

// Keep 32 partials, but parallelize rows within each CTA as well as columns.
// Adjacent lanes read adjacent columns. More CTAs/independent accumulators
// avoid the long single-thread dependency chain of the reference reduction.
__global__ void center_mean_tiled(const float* x,float* scratch,size_t rows,size_t cols) {
    __shared__ float sums[8][32];
    const size_t col=static_cast<size_t>(blockIdx.x)*32+threadIdx.x;
    float sum=0.0f;
    if(col<cols) for(size_t row=blockIdx.y+32*threadIdx.y;row<rows;row+=256)
        sum+=x[row*cols+col];
    sums[threadIdx.y][threadIdx.x]=sum;
    __syncthreads();
    if(threadIdx.y==0 && col<cols) {
        float total=0.0f;
        for(int y=0;y<8;++y) total+=sums[y][threadIdx.x];
        scratch[blockIdx.y*cols+col]=total;
    }
}

namespace {

thread_local std::string g_last_error;

struct FtSaturationConfig {
    const float* weights = nullptr;
    int* counts = nullptr;
    int* streaks = nullptr;
    size_t batch = 0, ft = 0;
    float strength = 0, rate = 0;
    int patience = 1;
};

struct BnConfig {
    float *params=nullptr,*running=nullptr,*stats=nullptr,*grads=nullptr;
    float *xa=nullptr,*xb=nullptr;
    size_t width=0,groups=0;
    float epsilon=1e-5f,momentum=0.1f;
    bool training=false;
};

struct BulletOuCudaCppContext {
    BnConfig bn[3];
    FtSaturationConfig ft_guard;
    float* norm_loss_scratch = nullptr;
    float* sfnn2_norm_partials = nullptr;
    float* bn_qat_partials = nullptr; // double partial sums, allocated in float-sized units
    size_t bn_qat_partials_len = 0;
    int device = 0;
    int l1_gather8_supported = -1;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    int* sfnn_inverse_counts = nullptr;
    size_t sfnn_inverse_counts_len = 0;
    int* sfnn_inverse_offsets = nullptr;
    size_t sfnn_inverse_offsets_len = 0;
    int* sfnn_inverse_block_sums = nullptr;
    size_t sfnn_inverse_block_sums_len = 0;
    int* sfnn_inverse_block_offsets = nullptr;
    size_t sfnn_inverse_block_offsets_len = 0;
    int* sfnn_inverse_positions = nullptr;
    size_t sfnn_inverse_positions_len = 0;
    int* sfnn_ft_sort_counts = nullptr;
    size_t sfnn_ft_sort_counts_len = 0;
    int* sfnn_ft_sort_positions = nullptr;
    size_t sfnn_ft_sort_positions_len = 0;
    __half* sfnn_ft_half = nullptr;
    size_t sfnn_ft_half_len = 0;
    __half* sfnn_ft_half_grads = nullptr;
    __half* sfnn2_packed_piece_cache = nullptr;
    size_t sfnn2_packed_piece_cache_len = 0;
    float* sfnn2_packed_f32_piece_cache = nullptr;
    size_t sfnn2_packed_f32_piece_cache_len = 0;
    __half* sfnn2_packed_threat_cache = nullptr;
    size_t sfnn2_packed_threat_cache_len = 0;
    float* sfnn2_l2_columns = nullptr;
    size_t sfnn2_l2_columns_len = 0;
    float* sfnn2_ft_float_grads = nullptr;
    size_t sfnn2_ft_float_grads_len = 0;
    size_t sfnn_ft_half_grads_len = 0;
    unsigned long long* sfnn_ft_half_grad_clipped = nullptr;
    __half* sfnn_ft_half_activations = nullptr;
    size_t sfnn_ft_half_activations_len = 0;
    const float* sfnn_ft_half_activation_stm_owner = nullptr;
    const float* sfnn_ft_half_activation_nstm_owner = nullptr;
    size_t sfnn_ft_half_activation_batch = 0;
    bool sfnn_ft_fp16 = false;
    bool sfnn_ft_fp16_grad = false;
    bool sfnn_ft_fp16_act = false;
    bool dense_qat = false;
    bool dense_qat_integer_ft = false;
    const float* dense_qat_l2_bias = nullptr;
    const float* dense_qat_l3_bias = nullptr;
    int* dense_qat_l1_raw = nullptr;
    bool dense_qat_weights_prepacked = false;
    size_t dense_qat_l1_raw_len = 0;
    int* dense_qat_l2_raw = nullptr;
    size_t dense_qat_l2_raw_len = 0;
    int* dense_qat_l1_bias = nullptr;
    size_t dense_qat_l1_bias_len = 0;
    float* dense_qat_l1_master_bias = nullptr;
    size_t dense_qat_l1_master_bias_len = 0;
    int* dense_qat_packed_input = nullptr;
    size_t dense_qat_packed_input_len = 0;
    float* sfnn_fp16_folded_ft = nullptr;
    size_t sfnn_fp16_folded_ft_len = 0;
    float* sfnn_folded_l1_weights = nullptr;
    size_t sfnn_folded_l1_weights_len = 0;
    int* dense_qat_packed_weights = nullptr;
    size_t dense_qat_packed_weights_len = 0;
    int* dense_qat_bucket_tiles = nullptr;
    size_t dense_qat_bucket_tiles_len = 0;
    int dense_qat_dp4a_available = -1;
};

struct BulletOuCudaCppF32Buffer {
    int device = 0;
    size_t len = 0;
    float* ptr = nullptr;
};

struct BulletOuCudaCppHalfMoments {
    int device = 0;
    size_t len = 0;
    float momentum_scale = 0.0f;
    bool sgd = false;
    __half* momentum = nullptr;
    __half* velocity = nullptr;
    unsigned long long* clipped = nullptr;
};

struct BulletOuCudaCppI32Buffer {
    int device = 0;
    size_t len = 0;
    int* ptr = nullptr;
};

struct BulletOuCudaCppPinnedF32Buffer {
    int device = 0;
    size_t len = 0;
    float* ptr = nullptr;
};

struct BulletOuCudaCppPinnedI32Buffer {
    int device = 0;
    size_t len = 0;
    int* ptr = nullptr;
};

struct BulletOuCudaCppEvent {
    int device = 0;
    cudaEvent_t event = nullptr;
};

struct BulletOuCudaCppGraphExec {
    int device = 0;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
};

void set_error(const char* context, cudaError_t status) {
    char buffer[512];
    std::snprintf(
        buffer,
        sizeof(buffer),
        "%s: %s (%d)",
        context,
        cudaGetErrorString(status),
        static_cast<int>(status));
    g_last_error = buffer;
}

void set_error_message(const char* message) {
    g_last_error = message;
}

int ok() {
    g_last_error.clear();
    return 0;
}

int fail(const char* context, cudaError_t status) {
    set_error(context, status);
    return static_cast<int>(status) == 0 ? -1 : static_cast<int>(status);
}

const char* cublas_status_string(cublasStatus_t status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS:
            return "success";
        case CUBLAS_STATUS_NOT_INITIALIZED:
            return "not initialized";
        case CUBLAS_STATUS_ALLOC_FAILED:
            return "alloc failed";
        case CUBLAS_STATUS_INVALID_VALUE:
            return "invalid value";
        case CUBLAS_STATUS_ARCH_MISMATCH:
            return "arch mismatch";
        case CUBLAS_STATUS_MAPPING_ERROR:
            return "mapping error";
        case CUBLAS_STATUS_EXECUTION_FAILED:
            return "execution failed";
        case CUBLAS_STATUS_INTERNAL_ERROR:
            return "internal error";
        case CUBLAS_STATUS_NOT_SUPPORTED:
            return "not supported";
        case CUBLAS_STATUS_LICENSE_ERROR:
            return "license error";
        default:
            return "unknown";
    }
}

int fail_blas(const char* context, cublasStatus_t status) {
    char buffer[512];
    std::snprintf(buffer, sizeof(buffer), "%s: cuBLAS %s (%d)", context, cublas_status_string(status), static_cast<int>(status));
    set_error_message(buffer);
    return static_cast<int>(status) == 0 ? -1 : static_cast<int>(status);
}

int fail_message(const char* message) {
    set_error_message(message);
    return -1;
}

int check_kernel_launch(const char* launch_label);
int block_count_1d(size_t len, int threads, int* blocks, const char* label);

template <typename T>
int checked_malloc(T** ptr, size_t len, const char* label) {
    if (len == 0) {
        *ptr = nullptr;
        return 0;
    }
    cudaError_t status = cudaMalloc(reinterpret_cast<void**>(ptr), len * sizeof(T));
    if (status != cudaSuccess) {
        return fail(label, status);
    }
    return 0;
}

int ensure_i32_scratch(int** ptr, size_t* capacity, size_t len, const char* label) {
    if (len <= *capacity) {
        return 0;
    }
    if (*ptr != nullptr) {
        cudaError_t free_status = cudaFree(*ptr);
        if (free_status != cudaSuccess) {
            return fail(label, free_status);
        }
        *ptr = nullptr;
        *capacity = 0;
    }
    if (checked_malloc(ptr, len, label) != 0) {
        return -1;
    }
    *capacity = len;
    return 0;
}

int ensure_f32_scratch(float** ptr, size_t* capacity, size_t len, const char* label) {
    if (len <= *capacity) {
        return 0;
    }
    if (*ptr != nullptr) {
        cudaError_t free_status = cudaFree(*ptr);
        if (free_status != cudaSuccess) {
            return fail(label, free_status);
        }
        *ptr = nullptr;
        *capacity = 0;
    }
    if (checked_malloc(ptr, len, label) != 0) {
        return -1;
    }
    *capacity = len;
    return 0;
}

int free_i32_scratch(int*& ptr, size_t& capacity, const char* label) {
    if (ptr == nullptr) {
        capacity = 0;
        return 0;
    }
    cudaError_t status = cudaFree(ptr);
    ptr = nullptr;
    capacity = 0;
    if (status != cudaSuccess) {
        return fail(label, status);
    }
    return 0;
}

int free_f32_scratch(float*& ptr, size_t& capacity, const char* label) {
    if (ptr == nullptr) {
        capacity = 0;
        return 0;
    }
    cudaError_t status = cudaFree(ptr);
    ptr = nullptr;
    capacity = 0;
    if (status != cudaSuccess) {
        return fail(label, status);
    }
    return 0;
}

template <typename T>
int checked_host_malloc(T** ptr, size_t len, const char* label) {
    if (len == 0) {
        *ptr = nullptr;
        return 0;
    }
    cudaError_t status = cudaMallocHost(reinterpret_cast<void**>(ptr), len * sizeof(T));
    if (status != cudaSuccess) {
        return fail(label, status);
    }
    return 0;
}

template <typename T>
int copy_h2d(T* dst, const T* src, size_t len, const char* label) {
    if (len == 0) {
        return 0;
    }
    cudaError_t status = cudaMemcpy(dst, src, len * sizeof(T), cudaMemcpyHostToDevice);
    if (status != cudaSuccess) {
        return fail(label, status);
    }
    return 0;
}

template <typename T>
int copy_d2h(T* dst, const T* src, size_t len, const char* label) {
    if (len == 0) {
        return 0;
    }
    cudaError_t status = cudaMemcpy(dst, src, len * sizeof(T), cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) {
        return fail(label, status);
    }
    return 0;
}

struct DeviceFloats {
    float* ptr = nullptr;

    ~DeviceFloats() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }

    int allocate(size_t len, const char* label) {
        return checked_malloc(&ptr, len, label);
    }
};

int warmup_context(BulletOuCudaCppContext* ctx) {
    DeviceFloats a;
    DeviceFloats b;
    DeviceFloats c;
    if (a.allocate(1, "cudaMalloc warmup a") != 0 || b.allocate(1, "cudaMalloc warmup b") != 0 ||
        c.allocate(1, "cudaMalloc warmup c") != 0) {
        return -1;
    }

    cudaError_t status = cudaMemsetAsync(a.ptr, 0, sizeof(float), ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaMemsetAsync warmup a", status);
    }
    status = cudaMemsetAsync(b.ptr, 0, sizeof(float), ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaMemsetAsync warmup b", status);
    }
    status = cudaMemsetAsync(c.ptr, 0, sizeof(float), ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaMemsetAsync warmup c", status);
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t blas_status =
        cublasSgemm(ctx->blas, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 1, &alpha, a.ptr, 1, b.ptr, 1, &beta, c.ptr, 1);
    if (blas_status != CUBLAS_STATUS_SUCCESS) {
        return fail_blas("cublasSgemm warmup", blas_status);
    }

    status = cudaStreamSynchronize(ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaStreamSynchronize warmup", status);
    }
    return 0;
}

__global__ void axpy_kernel(size_t len, float a, const float* x, const float* y, float* out) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= len) {
        return;
    }
    out[idx] = a * x[idx] + y[idx];
}

__global__ void fill_f32_kernel(size_t len, float value, float* out) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= len) {
        return;
    }
    out[idx] = value;
}

__global__ void scale_axis_rows_f32_kernel(size_t len, size_t row_len, const float* row_scales, float* values) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= len) {
        return;
    }
    values[idx] *= row_scales[idx / row_len];
}

__device__ __forceinline__ float clip_updated_weight(float weight, float min_weight, float max_weight) {
    // Disabled means no clamp, including no fminf/fmaxf conversion of NaN/Inf.
    if (min_weight == -FLT_MAX && max_weight == FLT_MAX) {
        return weight;
    }
    // fmin/fmax otherwise turn NaN into the finite lower bound.
    if (isnan(weight)) return weight;
    return fminf(fmaxf(weight, min_weight), max_weight);
}

__device__ __forceinline__ void radam_update_one(
    float grad,
    float learning_rate,
    float step_size,
    int use_denom,
    float decay,
    float beta1,
    float beta2,
    float epsilon,
    float min_weight,
    float max_weight,
    float* weight,
    float* momentum,
    float* velocity, bool round_decay_first = false) {
    float rate = learning_rate * step_size;
    float w = *weight * (1.0f - decay * rate);
    float m = beta1 * *momentum + (1.0f - beta1) * grad;
    float v = beta2 * *velocity + (1.0f - beta2) * grad * grad;

    float update = m;
    if (use_denom != 0) {
        update /= sqrtf(v) + epsilon;
    }
    if (round_decay_first) {
        const float decayed = __fmul_rn(*weight, __fmaf_rn(-decay, rate, 1.f));
        w = __fmaf_rn(-rate, update, decayed);
    } else w -= rate * update;
    w = clip_updated_weight(w, min_weight, max_weight);

    *weight = w;
    *momentum = m;
    *velocity = v;
}

__global__ void radam_update_reset_gradients_kernel(
    float* gradients,
    float* weights,
    float* momentum,
    float* velocity,
    size_t len,
    float gradient_factor,
    float learning_rate,
    float step_size,
    int use_denom,
    float decay,
    float beta1,
    float beta2,
    float epsilon,
    float min_weight,
    float max_weight) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= len) {
        return;
    }

    float grad = gradient_factor * gradients[idx];
    float weight = weights[idx];
    float m = momentum[idx];
    float v = velocity[idx];
    radam_update_one(
        grad, learning_rate, step_size, use_denom, decay, beta1, beta2, epsilon, min_weight, max_weight, &weight, &m, &v);

    gradients[idx] = 0.0f;
    weights[idx] = weight;
    momentum[idx] = m;
    velocity[idx] = v;
}

constexpr float FT_MOMENTUM_SCALE = 268435456.0f;       // 2^28
constexpr float FT_SGD_MOMENTUM_SCALE = 262144.0f;      // 2^18; SGD momentum is not EMA-normalized
constexpr float FT_VELOCITY_SCALE = 1099511627776.0f;  // 2^40

// Distribute exceptional-value counters across blocks. A single global atomic
// can become contended as training increases the number of saturated moments.
constexpr size_t FT_MOMENT_COUNTER_SHARDS = 256;
__device__ __forceinline__ float ft_half_moment_scaled(float x, float scale, unsigned long long* clipped) {
    if (clipped) clipped += 2 * (blockIdx.x % FT_MOMENT_COUNTER_SHARDS);
    const float value = x * scale;
    if (isnan(value)) {
        if (clipped) atomicAdd(clipped + 1, 1ULL);
        return value;
    }
    if (value > 65504.0f || value < -65504.0f) {
        if (clipped) atomicAdd(clipped, 1ULL);
        return value > 0.0f ? 65504.0f : -65504.0f;
    }
    return value;
}

__global__ void ft_half_moments_encode(const float* momentum, const float* velocity,
    __half* hm, __half* hv, size_t len, float momentum_scale, unsigned long long* clipped, bool sgd) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= len) return;
    hm[i] = __float2half_rn(ft_half_moment_scaled(momentum[i], momentum_scale, clipped));
    hv[i] = sgd ? __float2half_rn(0.0f) : __float2half_rn(ft_half_moment_scaled(velocity[i], FT_VELOCITY_SCALE, clipped));
}

__global__ void ft_half_moments_decode(const __half* hm, const __half* hv, float* momentum,
    float* velocity, size_t len, float momentum_scale, bool sgd) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= len) return;
    momentum[i] = __half2float(hm[i]) / momentum_scale;
    if (!sgd) velocity[i] = __half2float(hv[i]) / FT_VELOCITY_SCALE;
}

__global__ void radam_update_reset_gradients_half_moments_kernel(
    float* gradients, float* weights, __half* momentum, __half* velocity, size_t len4,
    float gradient_factor, float learning_rate, float step_size, int use_denom, float decay,
    float beta1, float beta2, float epsilon, float min_weight, float max_weight, unsigned long long* clipped) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= len4) return;
    const float4 grad = reinterpret_cast<const float4*>(gradients)[i];
    float4 weight = reinterpret_cast<float4*>(weights)[i];
    const float2 m0 = __half22float2(reinterpret_cast<const __half2*>(momentum)[2*i]);
    const float2 m1 = __half22float2(reinterpret_cast<const __half2*>(momentum)[2*i+1]);
    const float2 v0 = __half22float2(reinterpret_cast<const __half2*>(velocity)[2*i]);
    const float2 v1 = __half22float2(reinterpret_cast<const __half2*>(velocity)[2*i+1]);
    float4 m = make_float4(m0.x / FT_MOMENTUM_SCALE, m0.y / FT_MOMENTUM_SCALE, m1.x / FT_MOMENTUM_SCALE, m1.y / FT_MOMENTUM_SCALE);
    float4 v = make_float4(v0.x / FT_VELOCITY_SCALE, v0.y / FT_VELOCITY_SCALE, v1.x / FT_VELOCITY_SCALE, v1.y / FT_VELOCITY_SCALE);
    radam_update_one(gradient_factor*grad.x, learning_rate, step_size, use_denom, decay, beta1, beta2, epsilon, min_weight, max_weight, &weight.x, &m.x, &v.x);
    radam_update_one(gradient_factor*grad.y, learning_rate, step_size, use_denom, decay, beta1, beta2, epsilon, min_weight, max_weight, &weight.y, &m.y, &v.y);
    radam_update_one(gradient_factor*grad.z, learning_rate, step_size, use_denom, decay, beta1, beta2, epsilon, min_weight, max_weight, &weight.z, &m.z, &v.z);
    radam_update_one(gradient_factor*grad.w, learning_rate, step_size, use_denom, decay, beta1, beta2, epsilon, min_weight, max_weight, &weight.w, &m.w, &v.w);
    reinterpret_cast<float4*>(weights)[i] = weight;
    reinterpret_cast<float4*>(gradients)[i] = make_float4(0,0,0,0);
    reinterpret_cast<__half2*>(momentum)[2*i] = __floats2half2_rn(ft_half_moment_scaled(m.x,FT_MOMENTUM_SCALE,clipped),ft_half_moment_scaled(m.y,FT_MOMENTUM_SCALE,clipped));
    reinterpret_cast<__half2*>(momentum)[2*i+1] = __floats2half2_rn(ft_half_moment_scaled(m.z,FT_MOMENTUM_SCALE,clipped),ft_half_moment_scaled(m.w,FT_MOMENTUM_SCALE,clipped));
    reinterpret_cast<__half2*>(velocity)[2*i] = __floats2half2_rn(ft_half_moment_scaled(v.x,FT_VELOCITY_SCALE,clipped),ft_half_moment_scaled(v.y,FT_VELOCITY_SCALE,clipped));
    reinterpret_cast<__half2*>(velocity)[2*i+1] = __floats2half2_rn(ft_half_moment_scaled(v.z,FT_VELOCITY_SCALE,clipped),ft_half_moment_scaled(v.w,FT_VELOCITY_SCALE,clipped));
}

__device__ __forceinline__ float4 ranger_interpolate4(float4 weight4, const float* slow_params,
    size_t idx, float alpha, float min_weight, float max_weight) {
    const float4 slow4 = reinterpret_cast<const float4*>(slow_params)[idx];
    weight4.x = clip_updated_weight(alpha * weight4.x + (1.0f - alpha) * slow4.x, min_weight, max_weight);
    weight4.y = clip_updated_weight(alpha * weight4.y + (1.0f - alpha) * slow4.y, min_weight, max_weight);
    weight4.z = clip_updated_weight(alpha * weight4.z + (1.0f - alpha) * slow4.z, min_weight, max_weight);
    weight4.w = clip_updated_weight(alpha * weight4.w + (1.0f - alpha) * slow4.w, min_weight, max_weight);
    return weight4;
}

template<bool Lookahead>
__global__ void radam_update_reset_gradients_vec4_kernel(
    float* gradients,
    float* weights,
    float* momentum,
    float* velocity,
    size_t len4,
    float gradient_factor,
    float learning_rate,
    float step_size,
    int use_denom,
    float decay,
    float beta1,
    float beta2,
    float epsilon,
    float min_weight,
    float max_weight,
    bool skip_unchanged_zero, bool reset_gradients, const float* row_scales, unsigned row4,
    float* slow_params, float alpha, float lookahead_min, float lookahead_max) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= len4) {
        return;
    }

    const float4 gradient4 = reinterpret_cast<const float4*>(gradients)[idx];
    float4 weight4 = reinterpret_cast<const float4*>(weights)[idx];
    float4 momentum4 = reinterpret_cast<const float4*>(momentum)[idx];
    float4 velocity4 = reinterpret_cast<const float4*>(velocity)[idx];

    if (row_scales) {
        const float mult = row_scales[static_cast<unsigned>(idx)/row4];
        weight4.x = __fmul_rn(weight4.x, mult);
        weight4.y = __fmul_rn(weight4.y, mult);
        weight4.z = __fmul_rn(weight4.z, mult);
        weight4.w = __fmul_rn(weight4.w, mult);
        // The fast return below must not discard a norm correction.
        skip_unchanged_zero = skip_unchanged_zero && mult == 1.f;
    }

    // All four values are strictly unchanged under the guarded zero-decay
    // RAdam update. Check bit patterns to preserve signed-zero behaviour.
    // Even unchanged fast weights may differ from the slow weights.
    if (skip_unchanged_zero &&
        (__float_as_uint(gradient4.x) | __float_as_uint(gradient4.y) | __float_as_uint(gradient4.z) | __float_as_uint(gradient4.w) |
         __float_as_uint(momentum4.x) | __float_as_uint(momentum4.y) | __float_as_uint(momentum4.z) | __float_as_uint(momentum4.w) |
         __float_as_uint(velocity4.x) | __float_as_uint(velocity4.y) | __float_as_uint(velocity4.z) | __float_as_uint(velocity4.w)) == 0 &&
        isfinite(weight4.x) && isfinite(weight4.y) && isfinite(weight4.z) && isfinite(weight4.w) &&
        fabsf(weight4.x) >= FLT_MIN && fabsf(weight4.y) >= FLT_MIN &&
        fabsf(weight4.z) >= FLT_MIN && fabsf(weight4.w) >= FLT_MIN &&
        weight4.x >= min_weight && weight4.x <= max_weight && weight4.y >= min_weight && weight4.y <= max_weight &&
        weight4.z >= min_weight && weight4.z <= max_weight && weight4.w >= min_weight && weight4.w <= max_weight) {
        if constexpr (Lookahead) {
            weight4 = ranger_interpolate4(weight4, slow_params, idx, alpha, lookahead_min, lookahead_max);
            reinterpret_cast<float4*>(weights)[idx] = weight4;
            reinterpret_cast<float4*>(slow_params)[idx] = weight4;
        }
        return;
    }

    radam_update_one(
        gradient_factor * gradient4.x,
        learning_rate,
        step_size,
        use_denom,
        decay,
        beta1,
        beta2,
        epsilon,
        min_weight,
        max_weight,
        &weight4.x,
        &momentum4.x,
        &velocity4.x);
    radam_update_one(
        gradient_factor * gradient4.y,
        learning_rate,
        step_size,
        use_denom,
        decay,
        beta1,
        beta2,
        epsilon,
        min_weight,
        max_weight,
        &weight4.y,
        &momentum4.y,
        &velocity4.y);
    radam_update_one(
        gradient_factor * gradient4.z,
        learning_rate,
        step_size,
        use_denom,
        decay,
        beta1,
        beta2,
        epsilon,
        min_weight,
        max_weight,
        &weight4.z,
        &momentum4.z,
        &velocity4.z);
    radam_update_one(
        gradient_factor * gradient4.w,
        learning_rate,
        step_size,
        use_denom,
        decay,
        beta1,
        beta2,
        epsilon,
        min_weight,
        max_weight,
        &weight4.w,
        &momentum4.w,
        &velocity4.w);

    if constexpr (Lookahead) {
        weight4 = ranger_interpolate4(weight4, slow_params, idx, alpha, lookahead_min, lookahead_max);
        reinterpret_cast<float4*>(slow_params)[idx] = weight4;
    }
    if (reset_gradients)
        reinterpret_cast<float4*>(gradients)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    reinterpret_cast<float4*>(weights)[idx] = weight4;
    reinterpret_cast<float4*>(momentum)[idx] = momentum4;
    reinterpret_cast<float4*>(velocity)[idx] = velocity4;
}

__global__ void ranger_lookahead_kernel(
    float* weights, float* slow_params, size_t len, float alpha, float min_weight, float max_weight) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= len) {
        return;
    }

    float next = clip_updated_weight(
        alpha * weights[idx] + (1.0f - alpha) * slow_params[idx], min_weight, max_weight);
    weights[idx] = next;
    slow_params[idx] = next;
}

__global__ void ranger_lookahead_vec4_kernel(
    float* weights, float* slow_params, size_t len4, float alpha, float min_weight, float max_weight) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= len4) {
        return;
    }

    float4 weight4 = reinterpret_cast<const float4*>(weights)[idx];
    weight4 = ranger_interpolate4(weight4, slow_params, idx, alpha, min_weight, max_weight);
    reinterpret_cast<float4*>(weights)[idx] = weight4;
    reinterpret_cast<float4*>(slow_params)[idx] = weight4;
}

__global__ void radam_update_reset_gradients_stacked_dirty_kernel(
    const int* dirty_buckets,
    size_t dirty_count,
    size_t stride,
    size_t len,
    float* gradients,
    float* weights,
    float* momentum,
    float* velocity,
    float gradient_factor,
    float learning_rate,
    float step_size,
    int use_denom,
    float decay,
    float beta1,
    float beta2,
    float epsilon,
    float min_weight,
    float max_weight) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = dirty_count * stride;
    if (tid >= total) {
        return;
    }

    size_t bucket_offset = tid / stride;
    size_t in_bucket = tid - bucket_offset * stride;
    int bucket = dirty_buckets[bucket_offset];
    if (bucket < 0) {
        return;
    }
    size_t idx = static_cast<size_t>(bucket) * stride + in_bucket;
    if (idx >= len) {
        return;
    }

    float grad = gradient_factor * gradients[idx];
    float weight = weights[idx];
    float m = momentum[idx];
    float v = velocity[idx];
    radam_update_one(
        grad, learning_rate, step_size, use_denom, decay, beta1, beta2, epsilon, min_weight, max_weight, &weight, &m, &v);

    gradients[idx] = 0.0f;
    weights[idx] = weight;
    momentum[idx] = m;
    velocity[idx] = v;
}

__global__ void radam_update_reset_gradients_stacked_dirty_vec4_kernel(
    const int* dirty_buckets,
    size_t dirty_count,
    size_t stride4,
    size_t len4,
    float* gradients,
    float* weights,
    float* momentum,
    float* velocity,
    float gradient_factor,
    float learning_rate,
    float step_size,
    int use_denom,
    float decay,
    float beta1,
    float beta2,
    float epsilon,
    float min_weight,
    float max_weight) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = dirty_count * stride4;
    if (tid >= total) {
        return;
    }

    size_t bucket_offset = tid / stride4;
    size_t in_bucket = tid - bucket_offset * stride4;
    int bucket = dirty_buckets[bucket_offset];
    if (bucket < 0) {
        return;
    }
    size_t idx = static_cast<size_t>(bucket) * stride4 + in_bucket;
    if (idx >= len4) {
        return;
    }

    const float4 gradient4 = reinterpret_cast<const float4*>(gradients)[idx];
    float4 weight4 = reinterpret_cast<const float4*>(weights)[idx];
    float4 momentum4 = reinterpret_cast<const float4*>(momentum)[idx];
    float4 velocity4 = reinterpret_cast<const float4*>(velocity)[idx];

    radam_update_one(
        gradient_factor * gradient4.x,
        learning_rate,
        step_size,
        use_denom,
        decay,
        beta1,
        beta2,
        epsilon,
        min_weight,
        max_weight,
        &weight4.x,
        &momentum4.x,
        &velocity4.x);
    radam_update_one(
        gradient_factor * gradient4.y,
        learning_rate,
        step_size,
        use_denom,
        decay,
        beta1,
        beta2,
        epsilon,
        min_weight,
        max_weight,
        &weight4.y,
        &momentum4.y,
        &velocity4.y);
    radam_update_one(
        gradient_factor * gradient4.z,
        learning_rate,
        step_size,
        use_denom,
        decay,
        beta1,
        beta2,
        epsilon,
        min_weight,
        max_weight,
        &weight4.z,
        &momentum4.z,
        &velocity4.z);
    radam_update_one(
        gradient_factor * gradient4.w,
        learning_rate,
        step_size,
        use_denom,
        decay,
        beta1,
        beta2,
        epsilon,
        min_weight,
        max_weight,
        &weight4.w,
        &momentum4.w,
        &velocity4.w);

    reinterpret_cast<float4*>(gradients)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    reinterpret_cast<float4*>(weights)[idx] = weight4;
    reinterpret_cast<float4*>(momentum)[idx] = momentum4;
    reinterpret_cast<float4*>(velocity)[idx] = velocity4;
}

__global__ void clear_gradients_stacked_dirty_kernel(
    const int* dirty_buckets,
    size_t dirty_count,
    size_t stride,
    size_t len,
    float* gradients) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = dirty_count * stride;
    if (tid >= total) {
        return;
    }

    size_t bucket_offset = tid / stride;
    size_t in_bucket = tid - bucket_offset * stride;
    int bucket = dirty_buckets[bucket_offset];
    if (bucket < 0) {
        return;
    }
    size_t idx = static_cast<size_t>(bucket) * stride + in_bucket;
    if (idx < len) {
        gradients[idx] = 0.0f;
    }
}

__global__ void clear_gradients_stacked_dirty_vec4_kernel(
    const int* dirty_buckets,
    size_t dirty_count,
    size_t stride4,
    size_t len4,
    float* gradients) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = dirty_count * stride4;
    if (tid >= total) {
        return;
    }

    size_t bucket_offset = tid / stride4;
    size_t in_bucket = tid - bucket_offset * stride4;
    int bucket = dirty_buckets[bucket_offset];
    if (bucket < 0) {
        return;
    }
    size_t idx = static_cast<size_t>(bucket) * stride4 + in_bucket;
    if (idx < len4) {
        reinterpret_cast<float4*>(gradients)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

__global__ void ranger_lookahead_stacked_dirty_kernel(
    const int* dirty_buckets,
    size_t dirty_count,
    size_t stride,
    size_t len,
    float* weights,
    float* slow_params,
    float alpha,
    float min_weight,
    float max_weight) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = dirty_count * stride;
    if (tid >= total) {
        return;
    }

    size_t bucket_offset = tid / stride;
    size_t in_bucket = tid - bucket_offset * stride;
    int bucket = dirty_buckets[bucket_offset];
    if (bucket < 0) {
        return;
    }
    size_t idx = static_cast<size_t>(bucket) * stride + in_bucket;
    if (idx >= len) {
        return;
    }

    float next = clip_updated_weight(
        alpha * weights[idx] + (1.0f - alpha) * slow_params[idx], min_weight, max_weight);
    weights[idx] = next;
    slow_params[idx] = next;
}

__global__ void ranger_lookahead_stacked_dirty_vec4_kernel(
    const int* dirty_buckets,
    size_t dirty_count,
    size_t stride4,
    size_t len4,
    float* weights,
    float* slow_params,
    float alpha,
    float min_weight,
    float max_weight) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = dirty_count * stride4;
    if (tid >= total) {
        return;
    }

    size_t bucket_offset = tid / stride4;
    size_t in_bucket = tid - bucket_offset * stride4;
    int bucket = dirty_buckets[bucket_offset];
    if (bucket < 0) {
        return;
    }
    size_t idx = static_cast<size_t>(bucket) * stride4 + in_bucket;
    if (idx >= len4) {
        return;
    }

    float4 weight4 = reinterpret_cast<const float4*>(weights)[idx];
    const float4 slow4 = reinterpret_cast<const float4*>(slow_params)[idx];
    weight4.x = clip_updated_weight(alpha * weight4.x + (1.0f - alpha) * slow4.x, min_weight, max_weight);
    weight4.y = clip_updated_weight(alpha * weight4.y + (1.0f - alpha) * slow4.y, min_weight, max_weight);
    weight4.z = clip_updated_weight(alpha * weight4.z + (1.0f - alpha) * slow4.z, min_weight, max_weight);
    weight4.w = clip_updated_weight(alpha * weight4.w + (1.0f - alpha) * slow4.w, min_weight, max_weight);
    reinterpret_cast<float4*>(weights)[idx] = weight4;
    reinterpret_cast<float4*>(slow_params)[idx] = weight4;
}

__device__ float crelu(float value) {
    // CUDA fmin/fmax otherwise turn NaN into a finite endpoint, hiding an
    // invalid activation from validation and subsequent layers.
    if (isnan(value)) return value;
    return fminf(fmaxf(value, 0.0f), 1.0f);
}

constexpr size_t NNUE_HALFKP_BASE_INPUT_SIZE = 125388;
constexpr size_t NNUE_HALFKP_PIECE_INPUTS = 1548;
constexpr size_t NNUE_HALFKP_FACTORIZED_INPUT_SIZE = NNUE_HALFKP_BASE_INPUT_SIZE + NNUE_HALFKP_PIECE_INPUTS;

__host__ __device__ size_t nnue_l0w_len_for_shape(size_t input_size, size_t rows) {
    return input_size * rows;
}

__device__ bool nnue_halfkp_factorized_feature(size_t feature, size_t input_size, size_t* out_base_feature, size_t* out_virtual_feature) {
    if (input_size == NNUE_HALFKP_FACTORIZED_INPUT_SIZE && feature < NNUE_HALFKP_BASE_INPUT_SIZE) {
        *out_base_feature = NNUE_HALFKP_PIECE_INPUTS + feature;
        *out_virtual_feature = feature % NNUE_HALFKP_PIECE_INPUTS;
        return true;
    }
    return false;
}

__global__ void nnue_sparse_l0_crelu_kernel(
    const int* indices,
    const float* weights,
    const float* bias,
    float* output,
    size_t batch,
    size_t max_active,
    size_t input_size,
    size_t rows, bool activate = true) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = batch * rows;
    if (tid >= total) {
        return;
    }

    size_t row = tid % rows;
    size_t sample = tid / rows;
    float sum = bias[row];
    size_t sparse_base = sample * max_active;
    for (size_t slot = 0; slot < max_active; ++slot) {
        int feature = indices[sparse_base + slot];
        if (feature >= 0 && static_cast<size_t>(feature) < input_size) {
            size_t base_feature = 0;
            size_t virtual_feature = 0;
            if (nnue_halfkp_factorized_feature(static_cast<size_t>(feature), input_size, &base_feature, &virtual_feature)) {
                sum += weights[base_feature * rows + row] + weights[virtual_feature * rows + row];
            } else {
                size_t weight_base = static_cast<size_t>(feature) * rows;
                sum += weights[weight_base + row];
            }
        }
    }
    output[tid] = activate ? crelu(sum) : sum;
}

__global__ void crelu_inplace_kernel(float* values, size_t len) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= len) {
        return;
    }
    values[tid] = crelu(values[tid]);
}

__global__ void nnue_concat_l0_kernel(
    const float* stm_l0,
    const float* nstm_l0,
    float* combined,
    size_t batch,
    size_t rows) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t combined_rows = rows * 2;
    size_t total = batch * combined_rows;
    if (tid >= total) {
        return;
    }

    size_t col = tid % combined_rows;
    size_t sample = tid / combined_rows;
    size_t src = sample * rows + (col % rows);
    combined[tid] = col < rows ? stm_l0[src] : nstm_l0[src];
}

__global__ void nnue_dense_crelu_kernel(
    const float* input,
    const float* weights,
    const float* bias,
    float* output,
    size_t batch,
    size_t input_dim,
    size_t output_dim, bool activate = true) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = batch * output_dim;
    if (tid >= total) {
        return;
    }

    size_t out_col = tid % output_dim;
    size_t sample = tid / output_dim;
    size_t input_base = sample * input_dim;
    float sum = bias[out_col];
    for (size_t in_col = 0; in_col < input_dim; ++in_col) {
        sum += input[input_base + in_col] * weights[in_col * output_dim + out_col];
    }
    output[tid] = activate ? crelu(sum) : sum;
}

__global__ void nnue_dense_output_kernel(
    const float* input,
    const float* weights,
    const float* bias,
    float* output,
    size_t batch,
    size_t input_dim) {
    size_t sample = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (sample >= batch) {
        return;
    }

    size_t input_base = sample * input_dim;
    float sum = bias[0];
    for (size_t idx = 0; idx < input_dim; ++idx) {
        sum += input[input_base + idx] * weights[idx];
    }
    output[sample] = sum;
}

__global__ void dense_add_bias_kernel(
    float* output,
    const float* bias,
    size_t batch,
    size_t output_dim,
    int apply_crelu) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = batch * output_dim;
    if (tid >= total) {
        return;
    }
    size_t out_col = tid % output_dim;
    float value = output[tid] + bias[out_col];
    output[tid] = apply_crelu != 0 ? crelu(value) : value;
}

constexpr size_t SFNN_HALFKA2_BASE_INPUT_SIZE = 131949;
constexpr size_t SFNN_HALFKA_HM2_BASE_INPUT_SIZE = 73305;
constexpr size_t SFNN_CYF_BASE_INPUT_SIZE = 291321;
constexpr size_t SFNN_KA2_INPUT_SIZE = 1791;
constexpr size_t SFNN_HALFKA2_PIECE_INPUTS = 1629;
constexpr size_t SFNN_HALFKA2_FACTORIZED_INPUT_SIZE = SFNN_HALFKA2_BASE_INPUT_SIZE + SFNN_HALFKA2_PIECE_INPUTS;
constexpr float SFNN_PAIRWISE_SCALE = 127.0f / 128.0f;

bool sfnn_is_grouped_l1_shape(size_t l1_group_count) {
    return l1_group_count > 1;
}

bool sfnn_is_common_shard_l1_shape(size_t l1_common_size, size_t l1_shard_size) {
    return l1_common_size != 0 || l1_shard_size != 0;
}

__host__ __device__ inline size_t sfnn_l1_out_for_shape(size_t l1_hidden, int l1_skip) {
    return l1_hidden + (l1_skip != 0 ? 1 : 0);
}

size_t sfnn_l1w_len_for_shape(
    size_t ft_size,
    size_t l1_hidden,
    int l1_skip,
    size_t num_stacks,
    size_t l1_group_count,
    size_t l1_common_size,
    size_t l1_shard_size) {
    const size_t l1_out = sfnn_l1_out_for_shape(l1_hidden, l1_skip);
    if (sfnn_is_common_shard_l1_shape(l1_common_size, l1_shard_size)) {
        (void)ft_size;
        return num_stacks * l1_out * (l1_common_size + l1_shard_size);
    }
    if (sfnn_is_grouped_l1_shape(l1_group_count)) {
        return num_stacks * l1_group_count * (l1_out / l1_group_count) * (ft_size / l1_group_count);
    }
    return num_stacks * l1_out * ft_size;
}

// CYF layouts share the first 73,305 piece rows; extra rows never use the piece factorizer.
__host__ __device__ __forceinline__ bool sfnn_cyf_extra_base(size_t n) {
    return n == 74601 || n == 290025 || n == SFNN_CYF_BASE_INPUT_SIZE;
}
__host__ __device__ __forceinline__ bool sfnn_hm2_or_cyf_base(size_t n) {
    return n == SFNN_HALFKA_HM2_BASE_INPUT_SIZE || sfnn_cyf_extra_base(n);
}
__host__ __device__ __forceinline__ size_t sfnn_ft_factorized_base(size_t input_size) {
    if (input_size == SFNN_HALFKA2_FACTORIZED_INPUT_SIZE) return SFNN_HALFKA2_BASE_INPUT_SIZE;
    if (input_size == SFNN_HALFKA_HM2_BASE_INPUT_SIZE + SFNN_HALFKA2_PIECE_INPUTS) return SFNN_HALFKA_HM2_BASE_INPUT_SIZE;
    if (input_size >= SFNN_HALFKA2_PIECE_INPUTS && sfnn_cyf_extra_base(input_size - SFNN_HALFKA2_PIECE_INPUTS)) return input_size - SFNN_HALFKA2_PIECE_INPUTS;
    return 0;
}

__device__ bool sfnn_factorized_virtual_feature(size_t feature, size_t input_size, size_t* out_feature) {
    const size_t base = sfnn_ft_factorized_base(input_size);
    if (base != 0 && feature < (sfnn_cyf_extra_base(base) ? SFNN_HALFKA_HM2_BASE_INPUT_SIZE : base)) {
        *out_feature = base + (feature % SFNN_HALFKA2_PIECE_INPUTS);
        return true;
    }
    return false;
}

__device__ __forceinline__ int sfnn_hm2_king_key(const int* indices, size_t sample, size_t max_active) {
    for (size_t slot = 0; slot < max_active; ++slot) {
        const int feature = indices[sample * max_active + slot];
        if (feature >= 0 && feature < static_cast<int>(SFNN_HALFKA_HM2_BASE_INPUT_SIZE))
            return feature / static_cast<int>(SFNN_HALFKA2_PIECE_INPUTS);
    }
    return 45;
}

__global__ void sfnn_hm2_sort_count(const int* indices, int* counts, size_t batch, size_t max_active) {
    const size_t sample = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (sample < batch) atomicAdd(&counts[sfnn_hm2_king_key(indices, sample, max_active)], 1);
}

__global__ void sfnn_hm2_sort_prefix(int* counts) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int sum = 0;
    for (int i = 0; i < 46; ++i) { const int n = counts[i]; counts[i] = sum; sum += n; }
}

__global__ void sfnn_hm2_sort_scatter(const int* indices, int* counts, int* positions,
    size_t batch, size_t max_active) {
    const size_t sample = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (sample < batch) {
        const int key = sfnn_hm2_king_key(indices, sample, max_active);
        positions[atomicAdd(&counts[key], 1)] = static_cast<int>(sample);
    }
}

__device__ __forceinline__ int dense_qat_lattice_integer(float value);

__global__ void sfnn_sparse_l0_pairwise_concat_kernel(
    const int* stm_indices,
    const int* nstm_indices,
    const float* weights,
    const float* bias,
    float* stm_l0,
    float* nstm_l0,
    float* combined,
    size_t batch,
    size_t max_active,
    size_t input_size,
    size_t ft_size, float ft_factorizer_alpha, bool bn_raw=false, int* qat_packed=nullptr) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t pairwise = ft_size / 2;
    size_t total = batch * pairwise;
    if (tid >= total) {
        return;
    }

    size_t pair = tid % pairwise;
    size_t sample = tid / pairwise;
    size_t row0 = pair;
    size_t row1 = pairwise + pair;
    size_t l0_base = sample * ft_size;
    size_t sparse_base = sample * max_active;
    float stm_sum0 = bias[row0];
    float stm_sum1 = bias[row1];
    float nstm_sum0 = bias[row0];
    float nstm_sum1 = bias[row1];

    for (size_t slot = 0; slot < max_active; ++slot) {
        int stm_feature_i32 = stm_indices[sparse_base + slot];
        if (stm_feature_i32 >= 0 && static_cast<size_t>(stm_feature_i32) < input_size) {
            size_t feature = static_cast<size_t>(stm_feature_i32);
            size_t weight_base = feature * ft_size;
            stm_sum0 += weights[weight_base + row0];
            stm_sum1 += weights[weight_base + row1];
            size_t virtual_feature = 0;
            if (sfnn_factorized_virtual_feature(feature, input_size, &virtual_feature)) {
                size_t virtual_weight_base = virtual_feature * ft_size;
                stm_sum0 += ft_factorizer_alpha * weights[virtual_weight_base + row0];
                stm_sum1 += ft_factorizer_alpha * weights[virtual_weight_base + row1];
            }
        }

        int nstm_feature_i32 = nstm_indices[sparse_base + slot];
        if (nstm_feature_i32 >= 0 && static_cast<size_t>(nstm_feature_i32) < input_size) {
            size_t feature = static_cast<size_t>(nstm_feature_i32);
            size_t weight_base = feature * ft_size;
            nstm_sum0 += weights[weight_base + row0];
            nstm_sum1 += weights[weight_base + row1];
            size_t virtual_feature = 0;
            if (sfnn_factorized_virtual_feature(feature, input_size, &virtual_feature)) {
                size_t virtual_weight_base = virtual_feature * ft_size;
                nstm_sum0 += ft_factorizer_alpha * weights[virtual_weight_base + row0];
                nstm_sum1 += ft_factorizer_alpha * weights[virtual_weight_base + row1];
            }
        }
    }

    float stm0 = bn_raw ? stm_sum0 : crelu(stm_sum0);
    float stm1 = bn_raw ? stm_sum1 : crelu(stm_sum1);
    float nstm0 = bn_raw ? nstm_sum0 : crelu(nstm_sum0);
    float nstm1 = bn_raw ? nstm_sum1 : crelu(nstm_sum1);
    stm_l0[l0_base + row0] = stm0;
    stm_l0[l0_base + row1] = stm1;
    nstm_l0[l0_base + row0] = nstm0;
    nstm_l0[l0_base + row1] = nstm1;
    const float stm_value = stm0 * stm1 * SFNN_PAIRWISE_SCALE;
    const float nstm_value = nstm0 * nstm1 * SFNN_PAIRWISE_SCALE;
    // The packed path only dispatches FT widths whose half-width is a
    // multiple of four, so each shuffle group belongs to one sample/view.
    if (qat_packed) {
        const unsigned a = static_cast<unsigned>(dense_qat_lattice_integer(stm_value));
        const unsigned b = static_cast<unsigned>(dense_qat_lattice_integer(nstm_value));
        combined[l0_base + pair] = static_cast<float>(a) / 127.0f;
        combined[l0_base + pairwise + pair] = static_cast<float>(b) / 127.0f;
        const unsigned a1 = __shfl_down_sync(0xffffffffu, a, 1, 4);
        const unsigned a2 = __shfl_down_sync(0xffffffffu, a, 2, 4);
        const unsigned a3 = __shfl_down_sync(0xffffffffu, a, 3, 4);
        const unsigned b1 = __shfl_down_sync(0xffffffffu, b, 1, 4);
        const unsigned b2 = __shfl_down_sync(0xffffffffu, b, 2, 4);
        const unsigned b3 = __shfl_down_sync(0xffffffffu, b, 3, 4);
        if ((pair & 3) == 0) {
            qat_packed[(l0_base + pair) / 4] = static_cast<int>(a | (a1 << 8) | (a2 << 16) | (a3 << 24));
            qat_packed[(l0_base + pairwise + pair) / 4] = static_cast<int>(b | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    } else {
        combined[l0_base + pair] = stm_value;
        combined[l0_base + pairwise + pair] = nstm_value;
    }
}

// Independent perspective pass, allowing both views to be sorted
// by their own king instead of forcing the opponent view into the STM order.
__global__ void sfnn_hm2_one_view_kernel(const int* indices, const float* weights, const float* bias,
    float* l0, float* combined, size_t batch, size_t active, size_t input_size, size_t ft_size,
    const int* order, size_t view, int* qat_packed = nullptr) {
    const size_t pairwise = ft_size / 2;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= batch * pairwise) return;
    const size_t pair = tid % pairwise;
    const size_t sample = static_cast<size_t>(order[tid / pairwise]);
    float sum0 = bias[pair], sum1 = bias[pairwise + pair];
    for (size_t slot = 0; slot < active; ++slot) {
        const int feature = indices[sample * active + slot];
        if (feature >= 0 && static_cast<size_t>(feature) < input_size) {
            const size_t base = static_cast<size_t>(feature) * ft_size;
            sum0 += weights[base + pair];
            sum1 += weights[base + pairwise + pair];
        }
    }
    const float x0 = crelu(sum0), x1 = crelu(sum1);
    l0[sample * ft_size + pair] = x0;
    l0[sample * ft_size + pairwise + pair] = x1;
    const size_t output_index = sample * ft_size + view * pairwise + pair;
    const float activation = x0 * x1 * SFNN_PAIRWISE_SCALE;
    if (qat_packed) {
        const unsigned value = static_cast<unsigned>(dense_qat_lattice_integer(activation));
        combined[output_index] = static_cast<float>(value) / 127.0f;
        const unsigned b = __shfl_down_sync(0xffffffffu, value, 1, 4);
        const unsigned c = __shfl_down_sync(0xffffffffu, value, 2, 4);
        const unsigned d = __shfl_down_sync(0xffffffffu, value, 3, 4);
        if ((pair & 3) == 0) qat_packed[output_index / 4] = static_cast<int>(value | (b << 8) | (c << 16) | (d << 24));
    } else combined[output_index] = activation;
}

__global__ void sfnn_ft_to_half(const float* weights, __half* out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float value = weights[i];
        if (value > 65504.0f) value = 65504.0f;
        if (value < -65504.0f) value = -65504.0f;
        out[i] = __float2half_rn(value);
    }
}

__global__ void sfnn_test_ft_from_half(const __half* weights, float* out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(weights[i]);
}

__global__ void sfnn_hm2_one_view_half_kernel(const int* indices, const __half* weights, const float* bias,
    float* l0, float* combined, size_t batch, size_t active, size_t input_size, size_t ft_size,
    const int* order, size_t view, __half* half_l0=nullptr) {
    const size_t pairwise = ft_size / 2;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= batch * pairwise) return;
    const size_t pair = tid % pairwise;
    const size_t sample = static_cast<size_t>(order[tid / pairwise]);
    float sum0 = bias[pair], sum1 = bias[pairwise + pair];
    for (size_t slot = 0; slot < active; ++slot) {
        const int feature = indices[sample * active + slot];
        if (feature >= 0 && static_cast<size_t>(feature) < input_size) {
            const size_t base = static_cast<size_t>(feature) * ft_size;
            sum0 += __half2float(weights[base + pair]);
            sum1 += __half2float(weights[base + pairwise + pair]);
        }
    }
    float x0 = crelu(sum0), x1 = crelu(sum1);
    if (half_l0) {
        const __half h0 = __float2half_rn(x0), h1 = __float2half_rn(x1);
        half_l0[sample * ft_size + pair] = h0;
        half_l0[sample * ft_size + pairwise + pair] = h1;
        x0 = __half2float(h0); x1 = __half2float(h1);
    } else {
        l0[sample * ft_size + pair] = x0;
        l0[sample * ft_size + pairwise + pair] = x1;
    }
    combined[sample * ft_size + view * pairwise + pair] = x0 * x1 * SFNN_PAIRWISE_SCALE;
}

// Adjacent channels share feature indices; half2 loads halve index traffic.
__global__ void sfnn_hm2_one_view_half2_kernel(const int* indices, const __half* weights, const float* bias,
    float* l0, float* combined, size_t batch, size_t active, size_t input_size, size_t ft_size,
    const int* order, size_t view, __half* half_l0, int* qat_packed = nullptr) {
    const size_t pairwise = ft_size / 2;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= batch * (pairwise / 2)) return;
    const size_t pair = (tid % (pairwise / 2)) * 2;
    const size_t sample = static_cast<size_t>(order[tid / (pairwise / 2)]);
    float2 sum0 = *reinterpret_cast<const float2*>(bias + pair);
    float2 sum1 = *reinterpret_cast<const float2*>(bias + pairwise + pair);
    for (size_t slot = 0; slot < active; ++slot) {
        const int feature = indices[sample * active + slot];
        if (feature >= 0 && static_cast<size_t>(feature) < input_size) {
            const size_t base = static_cast<size_t>(feature) * ft_size;
            const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(weights + base + pair));
            const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(weights + base + pairwise + pair));
            sum0.x += v0.x; sum0.y += v0.y;
            sum1.x += v1.x; sum1.y += v1.y;
        }
    }
    float2 x0 = make_float2(crelu(sum0.x), crelu(sum0.y));
    float2 x1 = make_float2(crelu(sum1.x), crelu(sum1.y));
    const size_t base = sample * ft_size + pair;
    // Preserve the pre-FP16 activation for the CReLU derivative.  The
    // FP16-rounded copy is still used by the forward product and its STE.
    *reinterpret_cast<float2*>(l0 + base) = x0;
    *reinterpret_cast<float2*>(l0 + base + pairwise) = x1;
    if (half_l0) {
        const __half2 h0 = __floats2half2_rn(x0.x, x0.y), h1 = __floats2half2_rn(x1.x, x1.y);
        *reinterpret_cast<__half2*>(half_l0 + base) = h0;
        *reinterpret_cast<__half2*>(half_l0 + base + pairwise) = h1;
        x0 = __half22float2(h0); x1 = __half22float2(h1);
    }
    const size_t output_index = base + view * pairwise;
    const float2 activation = make_float2(x0.x * x1.x * SFNN_PAIRWISE_SCALE, x0.y * x1.y * SFNN_PAIRWISE_SCALE);
    if (qat_packed) {
        const unsigned a = static_cast<unsigned>(dense_qat_lattice_integer(activation.x));
        const unsigned b = static_cast<unsigned>(dense_qat_lattice_integer(activation.y));
        *reinterpret_cast<float2*>(combined + output_index) = make_float2(static_cast<float>(a) / 127.0f, static_cast<float>(b) / 127.0f);
        const unsigned word = a | (b << 8);
        const unsigned next = __shfl_down_sync(0xffffffffu, word, 1, 2);
        if ((pair & 3) == 0) qat_packed[output_index / 4] = static_cast<int>(word | (next << 16));
    } else *reinterpret_cast<float2*>(combined + output_index) = activation;
}

__global__ void sfnn_fold_halfka2_l0w_kernel(
    const float* weights,
    float* folded_weights,
    size_t ft_size, float ft_factorizer_alpha, size_t base) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = base * ft_size;
    if (tid >= total) {
        return;
    }

    const size_t feature = tid / ft_size;
    const size_t row = tid - feature * ft_size;
    const size_t piece = feature % SFNN_HALFKA2_PIECE_INPUTS;
    const size_t virtual_feature = base + piece;
    folded_weights[tid] = sfnn_cyf_extra_base(base) && feature >= SFNN_HALFKA_HM2_BASE_INPUT_SIZE
        ? weights[tid] : weights[tid] + ft_factorizer_alpha * weights[virtual_feature * ft_size + row];
}

__global__ void sfnn_fold_ft_to_half(const float* weights, __half* folded,
    size_t ft_size, float alpha, size_t base) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= base * ft_size) return;
    const size_t feature = i / ft_size, row = i % ft_size;
    float value = sfnn_cyf_extra_base(base) && feature >= SFNN_HALFKA_HM2_BASE_INPUT_SIZE
        ? weights[i] : weights[i] + alpha * weights[(base + feature % SFNN_HALFKA2_PIECE_INPUTS) * ft_size + row];
    if (value > 65504.0f) value = 65504.0f;
    if (value < -65504.0f) value = -65504.0f;
    folded[i] = __float2half_rn(value);
}

__device__ __forceinline__ size_t sfnn_factorizer_axis_ids(
    size_t stack,
    size_t num_stacks,
    size_t king_axis_dim,
    size_t hand_axis_dim,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    size_t* out_ids) {
    size_t count = 0;
    size_t king_bucket_count = king_axis_dim == 0 ? 1 : king_axis_dim * king_axis_dim;
    size_t hand_bucket_count = hand_axis_dim == 0 ? 1 : hand_axis_dim * hand_axis_dim;
    size_t factorizer_stack_count = king_bucket_count * hand_bucket_count;
    size_t progress_bucket_count =
        (factorizer_stack_count != 0 && num_stacks % factorizer_stack_count == 0) ? num_stacks / factorizer_stack_count : 1;
    size_t axis_stack = stack / progress_bucket_count;
    size_t king_bucket = axis_stack % king_bucket_count;
    size_t hand_bucket = (axis_stack / king_bucket_count) % hand_bucket_count;
    size_t progress_bucket = stack % progress_bucket_count;

    if (use_king_axis != 0 && king_axis_dim != 0) {
        out_ids[count++] = king_bucket / king_axis_dim;
        out_ids[count++] = king_axis_dim + (king_bucket % king_axis_dim);
    }
    if (use_hand_axis != 0 && hand_axis_dim != 0) {
        size_t offset = 2 * king_axis_dim;
        out_ids[count++] = offset + hand_bucket / hand_axis_dim;
        out_ids[count++] = offset + hand_axis_dim + (hand_bucket % hand_axis_dim);
    }
    size_t offset = 2 * king_axis_dim + 2 * hand_axis_dim;
    if (use_king_hand_pair != 0 && king_axis_dim != 0 && hand_axis_dim != 0) {
        out_ids[count++] = offset + hand_bucket * king_bucket_count + king_bucket;
    }
    offset += (use_king_hand_pair != 0 && king_axis_dim != 0 && hand_axis_dim != 0)
        ? king_bucket_count * hand_bucket_count
        : 0;
    if (use_king_progress_pair != 0 && king_axis_dim != 0 && progress_bucket_count > 1) {
        out_ids[count++] = offset + progress_bucket * king_bucket_count + king_bucket;
    }
    offset += (use_king_progress_pair != 0 && king_axis_dim != 0 && progress_bucket_count > 1)
        ? king_bucket_count * progress_bucket_count
        : 0;
    if (use_hand_progress_pair != 0 && hand_axis_dim != 0 && progress_bucket_count > 1) {
        out_ids[count++] = offset + progress_bucket * hand_bucket_count + hand_bucket;
    }
    offset += (use_hand_progress_pair != 0 && hand_axis_dim != 0 && progress_bucket_count > 1)
        ? hand_bucket_count * progress_bucket_count
        : 0;
    if (use_progress_axis != 0 && progress_bucket_count > 1) {
        out_ids[count++] = offset + progress_bucket;
    }
    return count;
}

__device__ __forceinline__ float sfnn_factorizer_axis_alpha(
    size_t axis,
    size_t num_stacks,
    size_t king_axis_dim,
    size_t hand_axis_dim,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float king_axis_alpha,
    float hand_axis_alpha,
    float progress_axis_alpha,
    float pair_alpha,
    const float* factorizer_axis_confidences) {
    const size_t king_bucket_count = king_axis_dim == 0 ? 1 : king_axis_dim * king_axis_dim;
    const size_t hand_bucket_count = hand_axis_dim == 0 ? 1 : hand_axis_dim * hand_axis_dim;
    const size_t factorizer_stack_count = king_bucket_count * hand_bucket_count;
    const size_t progress_bucket_count =
        (factorizer_stack_count != 0 && num_stacks % factorizer_stack_count == 0) ? num_stacks / factorizer_stack_count : 1;
    const size_t king_axis_count = 2 * king_axis_dim;
    const size_t base_axis_count = king_axis_count + 2 * hand_axis_dim;
    size_t pair_axis_count = 0;
    if (use_king_hand_pair != 0 && king_axis_dim != 0 && hand_axis_dim != 0) {
        pair_axis_count += king_bucket_count * hand_bucket_count;
    }
    if (use_king_progress_pair != 0 && king_axis_dim != 0 && progress_bucket_count > 1) {
        pair_axis_count += king_bucket_count * progress_bucket_count;
    }
    if (use_hand_progress_pair != 0 && hand_axis_dim != 0 && progress_bucket_count > 1) {
        pair_axis_count += hand_bucket_count * progress_bucket_count;
    }
    float alpha = progress_axis_alpha;
    if (axis < king_axis_count) {
        alpha = king_axis_alpha;
    } else if (axis < base_axis_count) {
        alpha = hand_axis_alpha;
    } else if (axis < base_axis_count + pair_axis_count) {
        alpha = pair_alpha;
    }
    if (factorizer_axis_confidences != nullptr) {
        alpha *= factorizer_axis_confidences[axis];
    }
    return alpha;
}

__device__ __forceinline__ void sfnn_factorizer_axis_alphas(
    const size_t* axis_ids,
    size_t axis_count,
    size_t num_stacks,
    size_t king_axis_dim,
    size_t hand_axis_dim,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float king_axis_alpha,
    float hand_axis_alpha,
    float progress_axis_alpha,
    float pair_alpha,
    const float* factorizer_axis_confidences,
    float* out_alphas) {
    for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
        out_alphas[axis_idx] = sfnn_factorizer_axis_alpha(
            axis_ids[axis_idx],
            num_stacks,
            king_axis_dim,
            hand_axis_dim,
            use_king_hand_pair,
            use_king_progress_pair,
            use_hand_progress_pair,
            king_axis_alpha,
            hand_axis_alpha,
            progress_axis_alpha,
            pair_alpha,
            factorizer_axis_confidences);
    }
}

__device__ __forceinline__ float sfnn_residual_count_gate(
    const float* residual_count_gates,
    size_t stack,
    int has_shared,
    int has_axis) {
    return (residual_count_gates != nullptr && (has_shared != 0 || has_axis != 0))
        ? residual_count_gates[stack]
        : 1.0f;
}

__host__ __device__ __forceinline__ size_t sfnn_factorizer_axis_count(
    size_t num_stacks,
    size_t king_axis_dim,
    size_t hand_axis_dim,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair) {
    const size_t king_bucket_count = king_axis_dim == 0 ? 1 : king_axis_dim * king_axis_dim;
    const size_t hand_bucket_count = hand_axis_dim == 0 ? 1 : hand_axis_dim * hand_axis_dim;
    const size_t factorizer_stack_count = king_bucket_count * hand_bucket_count;
    const size_t progress_bucket_count =
        (factorizer_stack_count != 0 && num_stacks % factorizer_stack_count == 0) ? num_stacks / factorizer_stack_count : 1;
    size_t count = 2 * king_axis_dim + 2 * hand_axis_dim;
    if (use_king_hand_pair != 0 && king_axis_dim != 0 && hand_axis_dim != 0) {
        count += king_bucket_count * hand_bucket_count;
    }
    if (use_king_progress_pair != 0 && king_axis_dim != 0 && progress_bucket_count > 1) {
        count += king_bucket_count * progress_bucket_count;
    }
    if (use_hand_progress_pair != 0 && hand_axis_dim != 0 && progress_bucket_count > 1) {
        count += hand_bucket_count * progress_bucket_count;
    }
    if (use_progress_axis != 0 && progress_bucket_count > 1) {
        count += progress_bucket_count;
    }
    return count;
}

__device__ __forceinline__ float sfnn_quantize_dequant_clamped(
    float value,
    float scale,
    float qmin,
    float qmax, bool precise=false) {
    // fmin/fmax treat NaN as the other operand and would silently turn a
    // corrupted weight into a finite quantized value. Preserve the error for
    // both the QAT and GPU validation forward paths.
    if (!isfinite(value)) return __int_as_float(0x7fc00000);
    if(precise) {
        // CPU nn.bin export multiplies in f64 before rounding, then dequantizes in f32.
        double q=round(double(value)*double(scale));
        double hi=qmax==2147483648.0f?2147483647.0:double(qmax);
        q=fmin(fmax(q,double(qmin)),hi);
        return __fdiv_rn(float(q),scale);
    }
    const float scaled = value * scale;
    float q = roundf(scaled);
    // The FP32 product can round to a half-integer from either side.  Only
    // that case needs the FP64 product used by nn.bin export; avoiding FP64
    // for ordinary values keeps the training QAT path fast on consumer GPUs.
    if (fabsf(scaled) >= 4194304.0f || fabsf(scaled - truncf(scaled)) == 0.5f) {
        q = static_cast<float>(round(static_cast<double>(value) * static_cast<double>(scale)));
    }
    q = fminf(fmaxf(q, qmin), qmax);
    return __fdiv_rn(q, scale);
}

__device__ float bn_fold_weight(float value,BnConfig bn,size_t bucket,size_t unit) {
    if(!bn.params || unit>=bn.width)return value;
    size_t c=bn.width*bn.groups,ch=bucket*bn.width+unit;
    float r=__fdiv_rn(bn.params[ch],__fsqrt_rn(__fadd_rn(bn.running[c+ch],bn.epsilon)));
    return __fmul_rn(value,r);
}
__device__ float bn_fold_bias(float value,BnConfig bn,size_t bucket,size_t unit) {
    if(!bn.params || unit>=bn.width)return value;
    size_t c=bn.width*bn.groups,ch=bucket*bn.width+unit;
    float r=__fdiv_rn(bn.params[ch],__fsqrt_rn(__fadd_rn(bn.running[c+ch],bn.epsilon)));
    float shift=__fsub_rn(bn.params[c+ch],__fmul_rn(r,bn.running[ch]));
    return __fadd_rn(__fmul_rn(value,r),shift);
}
__global__ void sfnn_build_quantized_proxy_l0w_kernel(
    const float* src,
    float* dst,
    size_t src_input_size,
    size_t dst_input_size,
    size_t virtual_rows,
    size_t ft_size,
    float scale, float ft_factorizer_alpha, BnConfig bn={}, bool precise=false) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = dst_input_size * ft_size;
    if (tid >= total) {
        return;
    }

    const size_t feature = tid / ft_size;
    const size_t row = tid - feature * ft_size;
    float value = bn_fold_weight(src[tid],bn,0,row);
    if (src_input_size != dst_input_size && virtual_rows != 0) {
        const size_t virtual_feature = dst_input_size + (feature % virtual_rows);
        float virtual_value=bn_fold_weight(src[virtual_feature * ft_size + row],bn,0,row);
        value = __fadd_rn(value,__fmul_rn(ft_factorizer_alpha,virtual_value));
    }
    dst[tid] = sfnn_quantize_dequant_clamped(value, scale, -32768.0f, 32767.0f, precise);
}

__global__ void sfnn_build_quantized_proxy_vector_kernel(
    const float* src,
    float* dst,
    size_t len,
    float scale,
    float qmin,
    float qmax, BnConfig bn={}, bool precise=false) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= len) {
        return;
    }
    dst[tid] = sfnn_quantize_dequant_clamped(bn_fold_bias(src[tid],bn,0,tid), scale, qmin, qmax, precise);
}

// Return the compact base coordinate, or SIZE_MAX for a structural zero.
__device__ size_t sfnn_l1_coordinate(size_t stack, size_t out, size_t in,
    size_t inputs, size_t outputs, size_t groups, size_t common, size_t shard) {
    if (groups == 1 && common == 0 && shard == 0) return (stack*outputs+out)*inputs+in;
    const bool cs=common!=0 || shard!=0;
    const size_t width=cs?common+shard:inputs/groups;
    const size_t group=out/(outputs/groups);
    if (cs && in<common) return (stack*outputs+out)*width+in;
    const size_t start=cs?common+group*shard:group*width;
    const size_t count=cs?shard:width;
    if(in<start || in>=start+count) return SIZE_MAX;
    return (stack*outputs+out)*width+(cs?common:0)+in-start;
}

__global__ void sfnn_build_quantized_proxy_stacked_weights_kernel(
    const float* weights,
    const float* shared_weights,
    const float* axis_weights,
    float* dst,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    int has_shared,
    int shared_weight_input_major,
    int has_axis,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float shared_alpha,
    float king_axis_alpha,
    float hand_axis_alpha,
    float progress_axis_alpha,
    float pair_alpha,
    const float* residual_count_gates,
    const float* factorizer_axis_confidences,
    float scale, BnConfig bn={}, bool precise=false,
    size_t compact_groups=1, size_t common_size=0, size_t shard_size=0, bool compact_output=false,
    bool quantize=true) {
    const size_t weight_cell_count = input_dim * output_dim;
    const bool cs=common_size!=0 || shard_size!=0;
    const size_t row_width=compact_output ? (cs?common_size+shard_size:input_dim/compact_groups) : input_dim;
    const size_t total = num_stacks * output_dim * row_width;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) {
        return;
    }

    const size_t stack = tid / (output_dim*row_width);
    const size_t out_col = (tid / row_width) % output_dim;
    const size_t local = tid % row_width;
    const size_t group = out_col/(output_dim/compact_groups);
    const size_t in_col = compact_output
        ? (cs ? (local<common_size ? local : local+group*shard_size) : local+group*row_width)
        : local;
    const size_t cell=out_col*input_dim+in_col;
    const size_t source=sfnn_l1_coordinate(stack,out_col,in_col,input_dim,output_dim,compact_groups,common_size,shard_size);
    if(source==SIZE_MAX) {dst[tid]=0.0f; return;}
    const size_t factorizer_cell = shared_weight_input_major != 0
        ? in_col * output_dim + out_col
        : cell;

    const float residual_gate = sfnn_residual_count_gate(residual_count_gates, stack, has_shared, has_axis);
    float value = residual_gate * weights[source];
    if (has_shared != 0) {
        value = __fadd_rn(value,__fmul_rn(shared_alpha,shared_weights[factorizer_cell]));
    }

    size_t axis_ids[8];
    const size_t axis_count = sfnn_factorizer_axis_ids(
        stack,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        axis_ids);
    if (has_axis != 0) {
        float axis_alphas[8];
        sfnn_factorizer_axis_alphas(
            axis_ids,
            axis_count,
            num_stacks,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            use_king_hand_pair,
            use_king_progress_pair,
            use_hand_progress_pair,
            king_axis_alpha,
            hand_axis_alpha,
            progress_axis_alpha,
            pair_alpha,
            factorizer_axis_confidences,
            axis_alphas);
        for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
            value = __fadd_rn(value, __fmul_rn(axis_alphas[axis_idx], axis_weights[axis_ids[axis_idx] * weight_cell_count + factorizer_cell]));
        }
    }

    const float folded=bn_fold_weight(value,bn,stack,out_col);
    dst[tid] = quantize ? sfnn_quantize_dequant_clamped(folded, scale, -128.0f, 127.0f, precise) : folded;
}

// One block owns a bucket and output row. Reuse the bucket's factorizer
// coordinates across its input channels without changing the folding order.
__global__ void sfnn_fold_l1_by_bucket_kernel(
    const float* weights, const float* shared_weights, const float* axis_weights, float* dst,
    size_t input_dim, size_t output_dim, size_t num_stacks, size_t king_dim, size_t hand_dim,
    int has_shared, int has_axis, int king, int hand, int progress, int kh, int kp, int hp,
    float shared_alpha, float king_alpha, float hand_alpha, float progress_alpha, float pair_alpha,
    const float* gates, const float* confidences, bool quantize, int* packed_out) {
    const size_t stack = blockIdx.y;
    const size_t chunks = (input_dim + blockDim.x - 1) / blockDim.x;
    const size_t out = blockIdx.x / chunks;
    const size_t in = (blockIdx.x % chunks) * blockDim.x + threadIdx.x;
    __shared__ size_t axis_ids[8], axis_count;
    __shared__ float axis_alphas[8], gate;
    if (threadIdx.x == 0) {
        gate = sfnn_residual_count_gate(gates, stack, has_shared, has_axis);
        axis_count = has_axis ? sfnn_factorizer_axis_ids(stack, num_stacks, king_dim, hand_dim,
            king, hand, progress, kh, kp, hp, axis_ids) : 0;
        if (axis_count) sfnn_factorizer_axis_alphas(axis_ids, axis_count, num_stacks, king_dim, hand_dim,
            kh, kp, hp, king_alpha, hand_alpha, progress_alpha, pair_alpha, confidences, axis_alphas);
    }
    __syncthreads();
    if (in >= input_dim) return;
    const size_t index = (stack * output_dim + out) * input_dim + in;
    const size_t factor_index = in * output_dim + out;
    float value = gate * weights[index];
    if (has_shared) value = __fadd_rn(value, __fmul_rn(shared_alpha, shared_weights[factor_index]));
    for (size_t i = 0; i < axis_count; ++i) {
        value = __fadd_rn(value, __fmul_rn(axis_alphas[i], axis_weights[axis_ids[i] * input_dim * output_dim + factor_index]));
    }
    const float folded = quantize ? sfnn_quantize_dequant_clamped(value, 64.0f, -128.0f, 127.0f, false) : value;
    dst[index] = folded;
    if (packed_out) {
        const unsigned v = static_cast<unsigned>(__float2int_rn(folded * 64.0f)) & 255u;
        const unsigned b = __shfl_down_sync(0xffffffffu, v, 1, 4);
        const unsigned c = __shfl_down_sync(0xffffffffu, v, 2, 4);
        const unsigned d = __shfl_down_sync(0xffffffffu, v, 3, 4);
        if ((threadIdx.x & 3u) == 0)
            packed_out[index / 4] = static_cast<int>(v | (b << 8) | (c << 16) | (d << 24));
    }
}

// Transpose tile: coalesce factorizer reads while keeping residual
// reads and output writes contiguous. Padding avoids shared-memory bank conflicts.
__global__ void sfnn_fold_l1_tiled_kernel(
    const float* weights, const float* shared_weights, const float* axis_weights, float* dst,
    size_t input_dim, size_t output_dim, size_t num_stacks, size_t king_dim, size_t hand_dim,
    int has_shared, int has_axis, int king, int hand, int progress, int kh, int kp, int hp,
    float shared_alpha, float king_alpha, float hand_alpha, float progress_alpha, float pair_alpha,
    const float* gates, const float* confidences, bool quantize, int* packed_out) {
    __shared__ size_t ids[8], count;
    __shared__ float alphas[8], gate;
    __shared__ float tile[9][32 * 9];
    const size_t stack = blockIdx.y;
    const size_t input_base = (blockIdx.x % (input_dim / 32)) * 32;
    const size_t output_base = (blockIdx.x / (input_dim / 32)) * 8;
    if (threadIdx.x == 0) {
        gate = sfnn_residual_count_gate(gates, stack, has_shared, has_axis);
        count = has_axis ? sfnn_factorizer_axis_ids(stack, num_stacks, king_dim, hand_dim,
            king, hand, progress, kh, kp, hp, ids) : 0;
        if (count) sfnn_factorizer_axis_alphas(ids, count, num_stacks, king_dim, hand_dim,
            kh, kp, hp, king_alpha, hand_alpha, progress_alpha, pair_alpha, confidences, alphas);
    }
    __syncthreads();
    const size_t fi = threadIdx.x / 8, fo = threadIdx.x % 8;
    const size_t factor_index = (input_base + fi) * output_dim + output_base + fo;
    const size_t t = fi * 9 + fo;
    if (has_shared) tile[0][t] = __fmul_rn(shared_alpha, shared_weights[factor_index]);
    for (size_t j = 0; j < count; ++j)
        tile[j + 1][t] = __fmul_rn(alphas[j], axis_weights[ids[j] * input_dim * output_dim + factor_index]);
    __syncthreads();
    const size_t in = input_base + threadIdx.x % 32, out = output_base + threadIdx.x / 32;
    const size_t index = (stack * output_dim + out) * input_dim + in;
    const size_t transposed = (threadIdx.x % 32) * 9 + threadIdx.x / 32;
    float value = gate * weights[index];
    if (has_shared) value = __fadd_rn(value, tile[0][transposed]);
    for (size_t j = 0; j < count; ++j) value = __fadd_rn(value, tile[j + 1][transposed]);
    const float folded = quantize ? sfnn_quantize_dequant_clamped(value, 64.0f, -128.0f, 127.0f, false) : value;
    dst[index] = folded;
    if (packed_out) {
        const unsigned v = static_cast<unsigned>(__float2int_rn(folded * 64.0f)) & 255u;
        const unsigned b = __shfl_down_sync(0xffffffffu, v, 1, 4);
        const unsigned c = __shfl_down_sync(0xffffffffu, v, 2, 4);
        const unsigned d = __shfl_down_sync(0xffffffffu, v, 3, 4);
        if ((threadIdx.x & 3u) == 0)
            packed_out[index / 4] = static_cast<int>(v | (b << 8) | (c << 16) | (d << 24));
    }
}

__global__ void sfnn_build_quantized_proxy_stacked_bias_kernel(
    const float* bias,
    const float* shared_bias,
    const float* axis_bias,
    float* dst,
    size_t output_dim,
    size_t num_stacks,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    int has_shared,
    int has_axis,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float shared_alpha,
    float king_axis_alpha,
    float hand_axis_alpha,
    float progress_axis_alpha,
    float pair_alpha,
    const float* residual_count_gates,
    const float* factorizer_axis_confidences,
    float scale, BnConfig bn={}, bool precise=false, int* integer_bias=nullptr, bool quantize=true,
    float* master_bias_out=nullptr) {
    const size_t total = num_stacks * output_dim;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) {
        return;
    }

    const size_t stack = tid / output_dim;
    const size_t out_col = tid - stack * output_dim;
    const float residual_gate = sfnn_residual_count_gate(residual_count_gates, stack, has_shared, has_axis);
    float value = residual_gate * bias[tid];
    if (has_shared != 0) {
        value = __fadd_rn(value,__fmul_rn(shared_alpha,shared_bias[out_col]));
    }

    size_t axis_ids[8];
    const size_t axis_count = sfnn_factorizer_axis_ids(
        stack,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        axis_ids);
    if (has_axis != 0) {
        float axis_alphas[8];
        sfnn_factorizer_axis_alphas(
            axis_ids,
            axis_count,
            num_stacks,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            use_king_hand_pair,
            use_king_progress_pair,
            use_hand_progress_pair,
            king_axis_alpha,
            hand_axis_alpha,
            progress_axis_alpha,
            pair_alpha,
            factorizer_axis_confidences,
            axis_alphas);
        for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
            value = __fadd_rn(value, __fmul_rn(axis_alphas[axis_idx], axis_bias[axis_ids[axis_idx] * output_dim + out_col]));
        }
    }

    const float folded = bn_fold_bias(value,bn,stack,out_col);
    if (master_bias_out) master_bias_out[tid] = folded;
    if (integer_bias) {
        const double q=fmin(2147483647.0,fmax(-2147483648.0,round(static_cast<double>(folded)*static_cast<double>(scale))));
        integer_bias[tid]=static_cast<int>(q);
    }
    dst[tid] = quantize ? sfnn_quantize_dequant_clamped(folded, scale, -2147483648.0f, 2147483647.0f, precise) : folded;
}

__global__ void sfnn_stacked_l1_kernel(
    const float* input,
    const float* weights,
    const float* bias,
    const float* shared_weights,
    const float* shared_bias,
    const float* axis_weights,
    const float* axis_bias,
    const int* buckets,
    float* output,
    size_t batch,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    int has_shared,
    int has_axis,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float shared_alpha,
    float king_axis_alpha,
    float hand_axis_alpha,
    float progress_axis_alpha,
    float pair_alpha,
    const float* residual_count_gates,
    const float* factorizer_axis_confidences) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = batch * output_dim;
    if (tid >= total) {
        return;
    }

    size_t out_col = tid % output_dim;
    size_t sample = tid / output_dim;
    int stack_i32 = buckets[sample];
    if (stack_i32 < 0 || static_cast<size_t>(stack_i32) >= num_stacks) {
        output[tid] = 0.0f;
        return;
    }

    size_t stack = static_cast<size_t>(stack_i32);
    size_t input_base = sample * input_dim;
    size_t stack_base = stack * output_dim * input_dim;
    const float residual_gate = sfnn_residual_count_gate(residual_count_gates, stack, has_shared, has_axis);
    float sum = residual_gate * bias[stack * output_dim + out_col];
    if (has_shared != 0) {
        sum += shared_alpha * shared_bias[out_col];
    }
    size_t axis_ids[8];
    size_t axis_count = sfnn_factorizer_axis_ids(
        stack,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        axis_ids);
    float axis_alphas[8];
    if (has_axis != 0) {
        sfnn_factorizer_axis_alphas(
            axis_ids,
            axis_count,
            num_stacks,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            use_king_hand_pair,
            use_king_progress_pair,
            use_hand_progress_pair,
            king_axis_alpha,
            hand_axis_alpha,
            progress_axis_alpha,
            pair_alpha,
            factorizer_axis_confidences,
            axis_alphas);
        for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
            const float axis_alpha = axis_alphas[axis_idx];
            sum += axis_alpha * axis_bias[axis_ids[axis_idx] * output_dim + out_col];
        }
    }
    for (size_t in_col = 0; in_col < input_dim; ++in_col) {
        float input_value = input[input_base + in_col];
        sum += input_value * residual_gate * weights[stack_base + out_col * input_dim + in_col];
        if (has_shared != 0) {
            sum += input_value * shared_alpha * shared_weights[in_col * output_dim + out_col];
        }
        if (has_axis != 0) {
            for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
                const float axis_alpha = axis_alphas[axis_idx];
                sum += input_value * axis_alpha *
                    axis_weights[axis_ids[axis_idx] * input_dim * output_dim + in_col * output_dim + out_col];
            }
        }
    }
    output[tid] = sum;
}

// QAT has already folded L1 factorizer weights and biases. Avoid computing
// axis IDs, residual gates and compact coordinates for this common dense path.
__global__ void sfnn_dense_l1_plain_warp_kernel(
    const float* input, const float* weights, const float* bias, const int* buckets,
    float* output, size_t batch, size_t input_dim, size_t output_dim, size_t num_stacks) {
    constexpr unsigned int WARP = 32;
    constexpr unsigned int WARPS_PER_BLOCK = 8;
    const unsigned int lane = threadIdx.x & (WARP - 1U);
    const size_t warp_id = static_cast<size_t>(blockIdx.x) * WARPS_PER_BLOCK + (threadIdx.x >> 5);
    if (warp_id >= batch * output_dim) return;
    const size_t out_col = warp_id % output_dim;
    const size_t sample = warp_id / output_dim;
    const int bucket = buckets[sample];
    if (bucket < 0 || static_cast<size_t>(bucket) >= num_stacks) {
        if (lane == 0) output[warp_id] = 0.0f;
        return;
    }
    const size_t stack = static_cast<size_t>(bucket);
    const size_t input_base = sample * input_dim;
    const size_t weight_base = (stack * output_dim + out_col) * input_dim;
    float sum = 0.0f;
    for (size_t in_col = lane; in_col < input_dim; in_col += WARP) {
        sum += input[input_base + in_col] * weights[weight_base + in_col];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffU, sum, offset);
    }
    if (lane == 0) output[warp_id] = sum + bias[stack * output_dim + out_col];
}

// Each warp reuses one input value across all 16 outputs. Each output retains
// the same per-lane accumulation and warp reduction order as the scalar path.
__global__ void sfnn_dense_l1_16_warp(const float* input, const float* weights, const float* bias,
    const int* buckets, float* output, size_t batch, size_t input_dim, size_t num_stacks) {
    constexpr unsigned WARP = 32, WARPS = 8;
    const unsigned lane = threadIdx.x & 31U;
    const size_t sample = static_cast<size_t>(blockIdx.x) * WARPS + (threadIdx.x >> 5);
    if (sample >= batch) return;
    const int bucket = buckets[sample];
    if (bucket < 0 || static_cast<size_t>(bucket) >= num_stacks) {
        if (lane == 0) for (int o=0; o<16; ++o) output[sample*16+o] = 0.0f;
        return;
    }
    const size_t input_base = sample * input_dim;
    const size_t weight_base = static_cast<size_t>(bucket) * 16 * input_dim;
    float sums[16] = {};
    for (size_t col=lane; col<input_dim; col+=WARP) {
        const float x = input[input_base+col];
        #pragma unroll
        for (int o=0; o<16; ++o) sums[o] += x * weights[weight_base + static_cast<size_t>(o)*input_dim + col];
    }
    #pragma unroll
    for (int o=0; o<16; ++o) {
        float sum = sums[o];
        for (int offset=16; offset>0; offset>>=1) sum += __shfl_down_sync(0xffffffffU, sum, offset);
        if (lane == 0) output[sample*16+o] = sum + bias[static_cast<size_t>(bucket)*16+o];
    }
}

// Fold the shared L1 factorizer once per forward pass. The residual weights
// are output-major; shared weights are input-major.
__global__ void sfnn_fold_shared_l1_kernel(const float* weights, const float* shared,
    float* folded, size_t inputs, size_t stacks, float alpha) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = stacks * 16 * inputs;
    if (i < n) {
        const size_t unit = (i / inputs) % 16, col = i % inputs;
        folded[i] = weights[i] + alpha * shared[col * 16 + unit];
    }
}

// Preserve the original warp reduction and the two separate bias additions.
__global__ void sfnn_folded_shared_l1_warp_kernel(const float* input, const float* weights,
    const float* bias, const float* shared_bias, const int* buckets, float* output,
    size_t batch, size_t inputs, size_t stacks, float alpha) {
    const unsigned lane = threadIdx.x & 31U;
    const size_t i = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (i >= batch * 16) return;
    const size_t unit = i % 16, sample = i / 16;
    const int bucket = buckets[sample];
    if (bucket < 0 || static_cast<size_t>(bucket) >= stacks) {
        if (lane == 0) output[i] = 0.0f;
        return;
    }
    const size_t base = (static_cast<size_t>(bucket) * 16 + unit) * inputs;
    float sum = 0.0f;
    for (size_t col = lane; col < inputs; col += 32)
        sum += input[sample * inputs + col] * weights[base + col];
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffffU, sum, offset);
    if (lane == 0) {
        sum += bias[static_cast<size_t>(bucket) * 16 + unit];
        sum += alpha * shared_bias[unit];
        output[i] = sum;
    }
}

__global__ void sfnn_stacked_l1_warp_kernel(
    const float* input,
    const float* weights,
    const float* bias,
    const float* shared_weights,
    const float* shared_bias,
    const float* axis_weights,
    const float* axis_bias,
    const int* buckets,
    float* output,
    size_t batch,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    int has_shared,
    int has_axis,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float shared_alpha,
    float king_axis_alpha,
    float hand_axis_alpha,
    float progress_axis_alpha,
    float pair_alpha,
    const float* residual_count_gates,
    const float* factorizer_axis_confidences,
    size_t groups=1, size_t common=0, size_t shard=0) {
    constexpr unsigned int WARP = 32;
    constexpr unsigned int WARPS_PER_BLOCK = 8;
    const unsigned int lane = threadIdx.x & (WARP - 1U);
    const unsigned int warp_in_block = threadIdx.x >> 5;
    const size_t warp_id = static_cast<size_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_in_block;
    const size_t total = batch * output_dim;
    if (warp_id >= total) {
        return;
    }

    const size_t out_col = warp_id % output_dim;
    const size_t sample = warp_id / output_dim;
    const int stack_i32 = buckets[sample];
    if (stack_i32 < 0 || static_cast<size_t>(stack_i32) >= num_stacks) {
        if (lane == 0) {
            output[warp_id] = 0.0f;
        }
        return;
    }

    const size_t stack = static_cast<size_t>(stack_i32);
    const size_t input_base = sample * input_dim;
    const size_t stack_base = stack * output_dim * input_dim + out_col * input_dim;
    const float residual_gate = sfnn_residual_count_gate(residual_count_gates, stack, has_shared, has_axis);
    size_t axis_ids[8];
    const size_t axis_count = sfnn_factorizer_axis_ids(
        stack,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        axis_ids);
    float axis_alphas[8];
    if (has_axis != 0) {
        sfnn_factorizer_axis_alphas(
            axis_ids,
            axis_count,
            num_stacks,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            use_king_hand_pair,
            use_king_progress_pair,
            use_hand_progress_pair,
            king_axis_alpha,
            hand_axis_alpha,
            progress_axis_alpha,
            pair_alpha,
            factorizer_axis_confidences,
            axis_alphas);
    }

    float sum = 0.0f;
    for (size_t in_col = lane; in_col < input_dim; in_col += WARP) {
        const float input_value = input[input_base + in_col];
        const size_t coordinate=sfnn_l1_coordinate(stack,out_col,in_col,input_dim,output_dim,groups,common,shard);
        if(coordinate==SIZE_MAX) continue;
        float weight = residual_gate * weights[coordinate];
        if (has_shared != 0) {
            weight += shared_alpha * shared_weights[in_col * output_dim + out_col];
        }
        if (has_axis != 0) {
            for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
                const float axis_alpha = axis_alphas[axis_idx];
                weight += axis_alpha *
                    axis_weights[axis_ids[axis_idx] * input_dim * output_dim + in_col * output_dim + out_col];
            }
        }
        sum += input_value * weight;
    }

    unsigned int mask = 0xffffffffU;
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(mask, sum, offset);
    }
    if (lane == 0) {
        sum += residual_gate * bias[stack * output_dim + out_col];
        if (has_shared != 0) {
            sum += shared_alpha * shared_bias[out_col];
        }
        if (has_axis != 0) {
            for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
                const float axis_alpha = axis_alphas[axis_idx];
                sum += axis_alpha * axis_bias[axis_ids[axis_idx] * output_dim + out_col];
            }
        }
        output[warp_id] = sum;
    }
}

__global__ void sfnn_grouped_l1_kernel(
    const float* input,
    const float* weights,
    const float* bias,
    const int* buckets,
    float* output,
    size_t batch,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    size_t group_count,
    size_t group_input,
    size_t group_output) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = batch * output_dim;
    if (tid >= total) {
        return;
    }

    size_t out_col = tid % output_dim;
    size_t sample = tid / output_dim;
    int stack_i32 = buckets[sample];
    if (stack_i32 < 0 || static_cast<size_t>(stack_i32) >= num_stacks ||
        out_col >= group_count * group_output ||
        input_dim != group_count * group_input) {
        output[tid] = 0.0f;
        return;
    }

    size_t stack = static_cast<size_t>(stack_i32);
    size_t group = out_col / group_output;
    size_t local_out = out_col - group * group_output;
    size_t input_base = sample * input_dim + group * group_input;
    size_t stack_stride = group_count * group_output * group_input;
    size_t weight_base = stack * stack_stride +
        group * group_output * group_input +
        local_out * group_input;
    float sum = bias[stack * output_dim + out_col];
    for (size_t local_in = 0; local_in < group_input; ++local_in) {
        sum += input[input_base + local_in] * weights[weight_base + local_in];
    }
    output[tid] = sum;
}

__global__ void sfnn_common_shard_l1_kernel(
    const float* input,
    const float* weights,
    const float* bias,
    const int* buckets,
    float* output,
    size_t batch,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    size_t group_count,
    size_t common_input,
    size_t shard_input,
    size_t group_output) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = batch * output_dim;
    if (tid >= total) {
        return;
    }

    size_t out_col = tid % output_dim;
    size_t sample = tid / output_dim;
    int stack_i32 = buckets[sample];
    if (stack_i32 < 0 || static_cast<size_t>(stack_i32) >= num_stacks ||
        out_col >= group_count * group_output ||
        input_dim != common_input + group_count * shard_input) {
        output[tid] = 0.0f;
        return;
    }

    size_t stack = static_cast<size_t>(stack_i32);
    size_t group = out_col / group_output;
    size_t local_out = out_col - group * group_output;
    size_t row_input = common_input + shard_input;
    size_t stack_stride = group_count * group_output * row_input;
    size_t weight_base = stack * stack_stride +
        group * group_output * row_input +
        local_out * row_input;
    size_t input_base = sample * input_dim;
    float sum = bias[stack * output_dim + out_col];
    for (size_t local_in = 0; local_in < common_input; ++local_in) {
        sum += input[input_base + local_in] * weights[weight_base + local_in];
    }
    size_t shard_base = common_input + group * shard_input;
    size_t shard_weight_base = weight_base + common_input;
    for (size_t local_in = 0; local_in < shard_input; ++local_in) {
        sum += input[input_base + shard_base + local_in] * weights[shard_weight_base + local_in];
    }
    output[tid] = sum;
}

__global__ void sfnn_l2_input_kernel(const float* l1, float* output, size_t batch, size_t l1_hidden, int l1_skip) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t l2_input_dim = l1_hidden * 2;
    size_t total = batch * l2_input_dim;
    if (tid >= total) {
        return;
    }

    size_t col = tid % l2_input_dim;
    size_t sample = tid / l2_input_dim;
    size_t source_col = col % l1_hidden;
    size_t l1_out = sfnn_l1_out_for_shape(l1_hidden, l1_skip);
    float value = l1[sample * l1_out + source_col];
    if (col < l1_hidden) {
        float abs_value = fabsf(value);
        output[tid] = crelu(abs_value * abs_value * SFNN_PAIRWISE_SCALE);
    } else {
        output[tid] = crelu(value);
    }
}

__global__ void sfnn_stacked_l2_crelu_kernel(
    const float* input,
    const float* weights,
    const float* bias,
    const float* shared_weights,
    const float* shared_bias,
    const float* axis_weights,
    const float* axis_bias,
    const int* buckets,
    float* output,
    size_t batch,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    int has_shared,
    int has_axis,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float shared_alpha,
    float king_axis_alpha,
    float hand_axis_alpha,
    float progress_axis_alpha,
    float pair_alpha,
    const float* residual_count_gates,
    const float* factorizer_axis_confidences, bool bn_raw=false) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = batch * output_dim;
    if (tid >= total) {
        return;
    }

    size_t out_col = tid % output_dim;
    size_t sample = tid / output_dim;
    int stack_i32 = buckets[sample];
    if (stack_i32 < 0 || static_cast<size_t>(stack_i32) >= num_stacks) {
        output[tid] = 0.0f;
        return;
    }

    size_t stack = static_cast<size_t>(stack_i32);
    size_t input_base = sample * input_dim;
    size_t stack_base = stack * output_dim * input_dim;
    const float residual_gate = sfnn_residual_count_gate(residual_count_gates, stack, has_shared, has_axis);
    float sum = residual_gate * bias[stack * output_dim + out_col];
    if (has_shared != 0) {
        sum += shared_alpha * shared_bias[out_col];
    }
    size_t axis_ids[8];
    size_t axis_count = sfnn_factorizer_axis_ids(
        stack,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        axis_ids);
    float axis_alphas[8];
    if (has_axis != 0) {
        sfnn_factorizer_axis_alphas(
            axis_ids,
            axis_count,
            num_stacks,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            use_king_hand_pair,
            use_king_progress_pair,
            use_hand_progress_pair,
            king_axis_alpha,
            hand_axis_alpha,
            progress_axis_alpha,
            pair_alpha,
            factorizer_axis_confidences,
            axis_alphas);
        for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
            const float axis_alpha = axis_alphas[axis_idx];
            sum += axis_alpha * axis_bias[axis_ids[axis_idx] * output_dim + out_col];
        }
    }
    for (size_t in_col = 0; in_col < input_dim; ++in_col) {
        float weight = residual_gate * weights[stack_base + out_col * input_dim + in_col];
        if (has_shared != 0) {
            weight += shared_alpha * shared_weights[out_col * input_dim + in_col];
        }
        if (has_axis != 0) {
            for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
                const float axis_alpha = axis_alphas[axis_idx];
                weight += axis_alpha *
                    axis_weights[axis_ids[axis_idx] * output_dim * input_dim + out_col * input_dim + in_col];
            }
        }
        sum += input[input_base + in_col] * weight;
    }
    output[tid] = bn_raw ? sum : crelu(sum);
}

__global__ void sfnn_stacked_l3_output_kernel(
    const float* input,
    const float* l1,
    const float* weights,
    const float* bias,
    const float* shared_weights,
    const float* shared_bias,
    const float* axis_weights,
    const float* axis_bias,
    const int* buckets,
    float* output,
    size_t batch,
    size_t input_dim,
    size_t l1_hidden,
    int l1_skip,
    size_t num_stacks,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    int has_shared,
    int has_axis,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float shared_alpha,
    float king_axis_alpha,
    float hand_axis_alpha,
    float progress_axis_alpha,
    float pair_alpha,
    const float* residual_count_gates,
    const float* factorizer_axis_confidences) {
    size_t sample = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (sample >= batch) {
        return;
    }

    int stack_i32 = buckets[sample];
    if (stack_i32 < 0 || static_cast<size_t>(stack_i32) >= num_stacks) {
        output[sample] = 0.0f;
        return;
    }

    size_t stack = static_cast<size_t>(stack_i32);
    size_t input_base = sample * input_dim;
    const float residual_gate = sfnn_residual_count_gate(residual_count_gates, stack, has_shared, has_axis);
    float sum = residual_gate * bias[stack];
    if (has_shared != 0) {
        sum += shared_alpha * shared_bias[0];
    }
    size_t axis_ids[8];
    size_t axis_count = sfnn_factorizer_axis_ids(
        stack,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        axis_ids);
    float axis_alphas[8];
    if (has_axis != 0) {
        sfnn_factorizer_axis_alphas(
            axis_ids,
            axis_count,
            num_stacks,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            use_king_hand_pair,
            use_king_progress_pair,
            use_hand_progress_pair,
            king_axis_alpha,
            hand_axis_alpha,
            progress_axis_alpha,
            pair_alpha,
            factorizer_axis_confidences,
            axis_alphas);
        for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
            const float axis_alpha = axis_alphas[axis_idx];
            sum += axis_alpha * axis_bias[axis_ids[axis_idx]];
        }
    }
    for (size_t in_col = 0; in_col < input_dim; ++in_col) {
        float weight = residual_gate * weights[stack * input_dim + in_col];
        if (has_shared != 0) {
            weight += shared_alpha * shared_weights[in_col];
        }
        if (has_axis != 0) {
            for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
                const float axis_alpha = axis_alphas[axis_idx];
                weight += axis_alpha * axis_weights[axis_ids[axis_idx] * input_dim + in_col];
            }
        }
        sum += input[input_base + in_col] * weight;
    }
    if (l1_skip != 0) {
        sum += l1[sample * sfnn_l1_out_for_shape(l1_hidden, l1_skip) + l1_hidden];
    }
    output[sample] = sum;
}

// Read existing forward buffers only. One row per diagnostic, 256 partials
// per row; no full activation readback and no per-element global atomics.
__global__ void sfnn_validation_stats_kernel(
    const float* stm, const float* nstm, const float* l2_input,
    const float* l2, const float* output, float* partials,
    size_t batch, size_t ft, size_t hidden, size_t l2_size) {
    const int metric = blockIdx.y;
    const size_t n = metric == 0 ? batch * ft :
        (metric == 1 || metric == 2) ? batch * hidden :
        metric == 3 ? batch * l2_size : batch;
    float sum = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        if (metric == 0) sum += float(stm[i] >= 1.0f) + float(nstm[i] >= 1.0f);
        else if (metric == 1 || metric == 2) {
            // Square branch first, normal branch second. Skip is excluded.
            size_t j = (i / hidden) * (2 * hidden) + i % hidden + (metric == 1 ? hidden : 0);
            sum += float(l2_input[j] >= 1.0f);
        } else if (metric == 3) sum += float(l2[i] >= 1.0f);
        else sum += output[i] * output[i];
    }
    __shared__ float scratch[256];
    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) partials[metric * 256 + blockIdx.x] = scratch[0];
}

// Per-chunk integer counts. FT is shared; later units are bucket-specific.
// Tile FT over positions to avoid an atomic for every activation.
__global__ void sfnn_unit_ft_stats_kernel(const float* stm, const float* nstm,
    int* counts, size_t batch, size_t ft) {
    size_t unit = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (unit >= ft) return;
    int count = 0;
    size_t end = min(batch, (size_t(blockIdx.y) + 1) * 256);
    for (size_t p = size_t(blockIdx.y) * 256; p < end; ++p)
        count += int(stm[p * ft + unit] >= 1.0f) + int(nstm[p * ft + unit] >= 1.0f);
    if (count) atomicAdd(counts + unit, count);
}

__global__ void sfnn_unit_dense_stats_kernel(const float* input, const float* l2,
    const int* buckets, int* counts, size_t batch, size_t ft, size_t hidden,
    size_t width, size_t stacks) {
    size_t p = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= batch) return;
    int b = buckets[p];
    if (b < 0 || size_t(b) >= stacks) return;
    int* row = counts + ft + size_t(b) * (1 + 2 * hidden + width);
    atomicAdd(row, 1);
    for (size_t u = 0; u < hidden; ++u) {
        if (input[p * 2 * hidden + hidden + u] >= 1.0f) atomicAdd(row + 1 + u, 1);
        if (input[p * 2 * hidden + u] >= 1.0f) atomicAdd(row + 1 + hidden + u, 1);
    }
    for (size_t u = 0; u < width; ++u)
        if (l2[p * width + u] >= 1.0f) atomicAdd(row + 1 + 2 * hidden + u, 1);
}

__device__ float loss_sigmoid(float value) {
    float exp_neg = expf(-value);
    return 1.0f / (1.0f + exp_neg);
}

__device__ float sign_f32(float value) {
    if (value > 0.0f) {
        return 1.0f;
    }
    if (value < 0.0f) {
        return -1.0f;
    }
    return 0.0f;
}

__global__ void loss_bce_with_logits_reduce_kernel(
    const float* outputs, const float* targets, const float* entry_weights,
    float* per_sample, float* mean_output_gradients, float output_inv_scale, size_t batch) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= batch) return;
    float z = outputs[idx] * output_inv_scale;
    float t = targets[idx];
    float loss = (z >= 0.0f ? (1.0f - t) * z : -t * z) + log1pf(expf(-fabsf(z)));
    per_sample[idx] = entry_weights[idx] * loss;
    mean_output_gradients[idx] = entry_weights[idx] * (loss_sigmoid(z) - t)
        * output_inv_scale / static_cast<float>(batch);
}

// Reuse the loss workspace scalar before loss finalization. Entry weights
// exclude masked samples from normalization; no CPU readback or allocation.
__global__ void bce_mean_error_kernel(
    const float* outputs, const float* targets, const float* entry_weights,
    float scale, size_t batch, float* mean_error) {
    __shared__ double errors[256];
    __shared__ double weights[256];
    const int lane = threadIdx.x;
    double e = 0.0, w = 0.0;
    for (size_t i = lane; i < batch; i += blockDim.x) {
        if (entry_weights[i] > 0.0f) {
            e += static_cast<double>(entry_weights[i]) * fabsf(loss_sigmoid(outputs[i] * scale) - targets[i]);
            w += entry_weights[i];
        }
    }
    errors[lane] = e;
    weights[lane] = w;
    __syncthreads();
    for (int stride = 128; stride > 0; stride /= 2) {
        if (lane < stride) {
            errors[lane] += errors[lane + stride];
            weights[lane] += weights[lane + stride];
        }
        __syncthreads();
    }
    if (lane == 0) *mean_error = weights[0] > 0.0 ? static_cast<float>(errors[0] / weights[0]) : 0.0f;
}

__global__ void bce_apply_error_weight_kernel(
    const float* outputs, const float* targets, const float* entry_weights,
    float* per_sample, float* gradients, const float* mean_error,
    float scale, float k, size_t batch) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= batch || entry_weights[i] == 0.0f) return;
    const float error = fabsf(loss_sigmoid(outputs[i] * scale) - targets[i]);
    // Double intermediates avoid overflow for large finite k. Both numerator
    // and denominator are detached: do not differentiate through the weight.
    const float weight = static_cast<float>((1.0 + static_cast<double>(k) * error)
        / (1.0 + static_cast<double>(k) * *mean_error));
    per_sample[i] *= weight;
    gradients[i] *= weight;
}

__global__ void loss_sigmoid_pow_reduce_kernel(
    const float* outputs,
    const float* targets,
    const float* entry_weights,
    float* per_sample,
    float* mean_output_gradients,
    float output_inv_scale,
    float loss_pow_exp,
    size_t batch) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= batch) {
        return;
    }

    float prediction = loss_sigmoid(outputs[idx] * output_inv_scale);
    float error = prediction - targets[idx];
    float abs_error = fabsf(error);
    float loss = powf(abs_error, loss_pow_exp);
    float loss_gradient = abs_error == 0.0f ? 0.0f : loss_pow_exp * sign_f32(error) * powf(abs_error, loss_pow_exp - 1.0f);
    float gradient = loss_gradient * prediction * (1.0f - prediction) * output_inv_scale;
    float weighted = entry_weights[idx] * loss;
    per_sample[idx] = weighted;
    mean_output_gradients[idx] = entry_weights[idx] * gradient / static_cast<float>(batch);
}

__global__ void loss_win_rate_model_reduce_kernel(
    const float* outputs,
    const float* targets,
    const float* entry_weights,
    float* per_sample,
    float* mean_output_gradients,
    float loss_pow_exp,
    float wrm_output_scale,
    float wrm_in_offset_over_scaling,
    float qp_asymmetry,
    size_t batch) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= batch) {
        return;
    }

    float score_scaled = outputs[idx] * wrm_output_scale;
    float q = loss_sigmoid(score_scaled - wrm_in_offset_over_scaling);
    float qm = loss_sigmoid(-score_scaled - wrm_in_offset_over_scaling);
    float prediction = (1.0f + q - qm) * 0.5f;
    float error = prediction - targets[idx];
    float abs_error = fabsf(error);
    float loss = powf(abs_error, loss_pow_exp);
    float q_prime = q * (1.0f - q);
    float qm_prime = qm * (1.0f - qm);
    float prediction_gradient = 0.5f * wrm_output_scale * (q_prime + qm_prime);
    float loss_gradient = abs_error == 0.0f ? 0.0f : loss_pow_exp * sign_f32(error) * powf(abs_error, loss_pow_exp - 1.0f);
    const float asym = error > 0.0f ? 1.0f + qp_asymmetry : 1.0f;
    loss *= asym;
    loss_gradient *= asym;
    per_sample[idx] = entry_weights[idx] * loss;
    mean_output_gradients[idx] = entry_weights[idx] * loss_gradient * prediction_gradient / static_cast<float>(batch);
}

__global__ void loss_finalize_from_per_sample_kernel(
    const float* per_sample,
    float* weighted_sum,
    float* mean,
    size_t batch) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    float sum = 0.0f;
    for (size_t idx = 0; idx < batch; ++idx) {
        sum += per_sample[idx];
    }
    weighted_sum[0] = sum;
    mean[0] = sum / static_cast<float>(batch);
}

__device__ float crelu_pre_gradient_from_value(float activation, float output_gradient) {
    return activation > 0.0f && activation < 1.0f ? output_gradient : 0.0f;
}

constexpr unsigned int SFNN_DENSE_REDUCE_TILE = 16;
constexpr unsigned int SFNN_DENSE_REDUCE_THREADS = SFNN_DENSE_REDUCE_TILE * SFNN_DENSE_REDUCE_TILE;
constexpr size_t SFNN_DENSE_REDUCE_MAX_FAST_STACKS = 128;
constexpr size_t SFNN_DENSE_REDUCE_ACCUM_MAX_STACKS = 16;

__device__ __forceinline__ float sfnn_dense_param_reduce_output_gradient(
    const float* activations,
    const float* output_gradients,
    size_t index,
    int use_crelu_gradient) {
    float grad = output_gradients[index];
    if (use_crelu_gradient != 0) {
        grad = crelu_pre_gradient_from_value(activations[index], grad);
    }
    return grad;
}

__global__ void sfnn_dense_param_reduce_tiled_kernel(
    const float* inputs,
    const float* activations,
    const float* output_gradients,
    const int* buckets,
    float* weight_gradients,
    float* bias_gradients,
    float* shared_weight_gradients,
    float* shared_bias_gradients,
    size_t batch,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    int has_shared,
    int shared_weight_input_major,
    float shared_alpha,
    int use_crelu_gradient) {
    const unsigned int input_tiles =
        static_cast<unsigned int>((input_dim + SFNN_DENSE_REDUCE_TILE - 1U) / SFNN_DENSE_REDUCE_TILE);
    const unsigned int tile = blockIdx.x;
    const unsigned int input_tile = tile % input_tiles;
    const unsigned int output_tile = tile / input_tiles;
    const unsigned int input_lane = threadIdx.x >> 4;
    const unsigned int output_lane = threadIdx.x & 15U;
    const size_t in_col = static_cast<size_t>(input_tile) * SFNN_DENSE_REDUCE_TILE + input_lane;
    const size_t out_col = static_cast<size_t>(output_tile) * SFNN_DENSE_REDUCE_TILE + output_lane;
    const size_t stack = blockIdx.z;
    if (stack >= num_stacks) {
        return;
    }

    const size_t split_count = gridDim.y;
    const size_t rows_per_split = (batch + split_count - 1) / split_count;
    const size_t row_begin = blockIdx.y * rows_per_split;
    const size_t row_end = min(row_begin + rows_per_split, batch);
    float weight_sum = 0.0f;
    float bias_sum = 0.0f;

    const bool valid_weight_cell = in_col < input_dim && out_col < output_dim;
    const bool valid_bias_cell = input_lane == 0 && input_tile == 0 && out_col < output_dim;
    for (size_t sample = row_begin; sample < row_end; ++sample) {
        int stack_i32 = buckets[sample];
        if (stack_i32 < 0 || static_cast<size_t>(stack_i32) != stack) {
            continue;
        }
        const size_t out_idx = sample * output_dim + out_col;
        float grad = 0.0f;
        if (out_col < output_dim) {
            grad = sfnn_dense_param_reduce_output_gradient(activations, output_gradients, out_idx, use_crelu_gradient);
        }
        if (valid_weight_cell && grad != 0.0f) {
            float input_value = inputs[sample * input_dim + in_col];
            if (input_value != 0.0f) {
                weight_sum += grad * input_value;
            }
        }
        if (valid_bias_cell) {
            bias_sum += grad;
        }
    }

    if (valid_weight_cell && weight_sum != 0.0f) {
        const size_t weight_idx = stack * output_dim * input_dim + out_col * input_dim + in_col;
        atomicAdd(&weight_gradients[weight_idx], weight_sum);
        if (has_shared != 0) {
            const size_t shared_idx = shared_weight_input_major != 0
                ? in_col * output_dim + out_col
                : out_col * input_dim + in_col;
            atomicAdd(&shared_weight_gradients[shared_idx], shared_alpha * weight_sum);
        }
    }
    if (valid_bias_cell && bias_sum != 0.0f) {
        atomicAdd(&bias_gradients[stack * output_dim + out_col], bias_sum);
        if (has_shared != 0) {
            atomicAdd(&shared_bias_gradients[out_col], shared_alpha * bias_sum);
        }
    }
}

__global__ void sfnn_dense_param_reduce_accum_stacks_kernel(
    const float* inputs,
    const float* activations,
    const float* output_gradients,
    const int* buckets,
    float* weight_gradients,
    float* bias_gradients,
    float* shared_weight_gradients,
    float* shared_bias_gradients,
    float* axis_weight_gradients,
    float* axis_bias_gradients,
    size_t batch,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    int has_shared,
    int shared_weight_input_major,
    int has_axis,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float shared_alpha,
    float king_axis_alpha,
    float hand_axis_alpha,
    float progress_axis_alpha,
    float pair_alpha,
    const float* factorizer_axis_confidences,
    int use_crelu_gradient) {
    const unsigned int input_tiles =
        static_cast<unsigned int>((input_dim + SFNN_DENSE_REDUCE_TILE - 1U) / SFNN_DENSE_REDUCE_TILE);
    const unsigned int tile = blockIdx.x;
    const unsigned int input_tile = tile % input_tiles;
    const unsigned int output_tile = tile / input_tiles;
    const unsigned int input_lane = threadIdx.x >> 4;
    const unsigned int output_lane = threadIdx.x & 15U;
    const size_t in_col = static_cast<size_t>(input_tile) * SFNN_DENSE_REDUCE_TILE + input_lane;
    const size_t out_col = static_cast<size_t>(output_tile) * SFNN_DENSE_REDUCE_TILE + output_lane;

    if (num_stacks > SFNN_DENSE_REDUCE_ACCUM_MAX_STACKS) {
        return;
    }

    float weight_sums[SFNN_DENSE_REDUCE_ACCUM_MAX_STACKS];
    float bias_sums[SFNN_DENSE_REDUCE_ACCUM_MAX_STACKS];
#pragma unroll
    for (size_t stack = 0; stack < SFNN_DENSE_REDUCE_ACCUM_MAX_STACKS; ++stack) {
        weight_sums[stack] = 0.0f;
        bias_sums[stack] = 0.0f;
    }

    const size_t split_count = gridDim.y;
    const size_t rows_per_split = (batch + split_count - 1) / split_count;
    const size_t row_begin = blockIdx.y * rows_per_split;
    const size_t row_end = min(row_begin + rows_per_split, batch);
    const bool valid_weight_cell = in_col < input_dim && out_col < output_dim;
    const bool valid_bias_cell = input_lane == 0 && input_tile == 0 && out_col < output_dim;

    for (size_t sample = row_begin; sample < row_end; ++sample) {
        int stack_i32 = buckets[sample];
        if (stack_i32 < 0 || static_cast<size_t>(stack_i32) >= num_stacks) {
            continue;
        }
        const size_t stack = static_cast<size_t>(stack_i32);
        const size_t out_idx = sample * output_dim + out_col;
        float grad = 0.0f;
        if (out_col < output_dim) {
            grad = sfnn_dense_param_reduce_output_gradient(activations, output_gradients, out_idx, use_crelu_gradient);
        }
        if (valid_weight_cell && grad != 0.0f) {
            float input_value = inputs[sample * input_dim + in_col];
            if (input_value != 0.0f) {
                weight_sums[stack] += grad * input_value;
            }
        }
        if (valid_bias_cell) {
            bias_sums[stack] += grad;
        }
    }

    float shared_weight_sum = 0.0f;
    float shared_bias_sum = 0.0f;
    const size_t shared_idx = shared_weight_input_major != 0
        ? in_col * output_dim + out_col
        : out_col * input_dim + in_col;
    const size_t axis_cell_count = input_dim * output_dim;
    const size_t axis_weight_cell = shared_weight_input_major != 0
        ? in_col * output_dim + out_col
        : out_col * input_dim + in_col;

    for (size_t stack = 0; stack < num_stacks; ++stack) {
        const float weight_sum = weight_sums[stack];
        if (valid_weight_cell && weight_sum != 0.0f) {
            const size_t weight_idx = stack * output_dim * input_dim + out_col * input_dim + in_col;
            atomicAdd(&weight_gradients[weight_idx], weight_sum);
            shared_weight_sum += weight_sum;
            if (has_axis != 0) {
                size_t axis_ids[8];
                size_t axis_count = sfnn_factorizer_axis_ids(
                    stack,
                    num_stacks,
                    factorizer_king_axis_dim,
                    factorizer_hand_axis_dim,
                    use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        axis_ids);
                float axis_alphas[8];
                sfnn_factorizer_axis_alphas(
                    axis_ids,
                    axis_count,
                    num_stacks,
                    factorizer_king_axis_dim,
                    factorizer_hand_axis_dim,
                    use_king_hand_pair,
                    use_king_progress_pair,
                    use_hand_progress_pair,
                    king_axis_alpha,
                    hand_axis_alpha,
                    progress_axis_alpha,
                    pair_alpha,
                    factorizer_axis_confidences,
            axis_alphas);
                for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
                    const float axis_alpha = axis_alphas[axis_idx];
                    atomicAdd(
                        &axis_weight_gradients[axis_ids[axis_idx] * axis_cell_count + axis_weight_cell],
                        axis_alpha * weight_sum);
                }
            }
        }

        const float bias_sum = bias_sums[stack];
        if (valid_bias_cell && bias_sum != 0.0f) {
            atomicAdd(&bias_gradients[stack * output_dim + out_col], bias_sum);
            shared_bias_sum += bias_sum;
            if (has_axis != 0) {
                size_t axis_ids[8];
                size_t axis_count = sfnn_factorizer_axis_ids(
                    stack,
                    num_stacks,
                    factorizer_king_axis_dim,
                    factorizer_hand_axis_dim,
                    use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        axis_ids);
                float axis_alphas[8];
                sfnn_factorizer_axis_alphas(
                    axis_ids,
                    axis_count,
                    num_stacks,
                    factorizer_king_axis_dim,
                    factorizer_hand_axis_dim,
                    use_king_hand_pair,
                    use_king_progress_pair,
                    use_hand_progress_pair,
                    king_axis_alpha,
                    hand_axis_alpha,
                    progress_axis_alpha,
                    pair_alpha,
                    factorizer_axis_confidences,
            axis_alphas);
                for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
                    const float axis_alpha = axis_alphas[axis_idx];
                    atomicAdd(&axis_bias_gradients[axis_ids[axis_idx] * output_dim + out_col], axis_alpha * bias_sum);
                }
            }
        }
    }

    if (has_shared != 0 && valid_weight_cell && shared_weight_sum != 0.0f) {
        atomicAdd(&shared_weight_gradients[shared_idx], shared_alpha * shared_weight_sum);
    }
    if (has_shared != 0 && valid_bias_cell && shared_bias_sum != 0.0f) {
        atomicAdd(&shared_bias_gradients[out_col], shared_alpha * shared_bias_sum);
    }
}

__global__ void sfnn_add_saturation_penalty_gradients_kernel(
    const float* weights,
    const float* shared_weights,
    const float* axis_weights,
    float* weight_gradients,
    float* shared_weight_gradients,
    float* axis_weight_gradients,
    const int* dirty_buckets,
    size_t dirty_count,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    int has_shared,
    int shared_weight_input_major,
    int has_axis,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float shared_alpha,
    float king_axis_alpha,
    float hand_axis_alpha,
    float progress_axis_alpha,
    float pair_alpha,
    const float* residual_count_gates,
    const float* factorizer_axis_confidences,
    float weight_scale,
    float threshold,
    float penalty) {
    const size_t weight_cell_count = input_dim * output_dim;
    const size_t stack_count = dirty_count == 0 ? num_stacks : dirty_count;
    const size_t total = stack_count * weight_cell_count;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) {
        return;
    }

    const size_t selected_stack = tid / weight_cell_count;
    const size_t stack = dirty_count == 0 ? selected_stack : static_cast<size_t>(dirty_buckets[selected_stack]);
    if (stack >= num_stacks) {
        return;
    }
    const size_t cell = tid - selected_stack * weight_cell_count;
    const size_t out_col = cell / input_dim;
    const size_t in_col = cell - out_col * input_dim;
    const size_t stacked_idx = stack * weight_cell_count + cell;
    const size_t factorizer_cell = shared_weight_input_major != 0
        ? in_col * output_dim + out_col
        : cell;

    const float residual_gate = sfnn_residual_count_gate(residual_count_gates, stack, has_shared, has_axis);
    float value = residual_gate * weights[stacked_idx];
    if (has_shared != 0) {
        value += shared_alpha * shared_weights[factorizer_cell];
    }

    size_t axis_ids[8];
    const size_t axis_count = sfnn_factorizer_axis_ids(
        stack,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        axis_ids);
    float axis_alphas[8];
    if (has_axis != 0) {
        sfnn_factorizer_axis_alphas(
            axis_ids,
            axis_count,
            num_stacks,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            use_king_hand_pair,
            use_king_progress_pair,
            use_hand_progress_pair,
            king_axis_alpha,
            hand_axis_alpha,
            progress_axis_alpha,
            pair_alpha,
            factorizer_axis_confidences,
            axis_alphas);
        for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
            value += axis_alphas[axis_idx] * axis_weights[axis_ids[axis_idx] * weight_cell_count + factorizer_cell];
        }
    }

    const float q = value * weight_scale;
    const float excess = fabsf(q) - threshold;
    if (excess <= 0.0f) {
        return;
    }

    const float sign = q < 0.0f ? -1.0f : 1.0f;
    const float grad = penalty * 2.0f * excess * sign * weight_scale;
    atomicAdd(&weight_gradients[stacked_idx], grad);
    if (has_shared != 0) {
        atomicAdd(&shared_weight_gradients[factorizer_cell], shared_alpha * grad);
    }
    if (has_axis != 0) {
        for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
            atomicAdd(
                &axis_weight_gradients[axis_ids[axis_idx] * weight_cell_count + factorizer_cell],
                axis_alphas[axis_idx] * grad);
        }
    }
}

__global__ void sfnn_add_residual_count_decay_gradients_kernel(
    const float* weights,
    float* gradients,
    const float* decay_by_stack,
    const int* dirty_buckets,
    size_t dirty_count,
    size_t stride,
    size_t num_stacks) {
    const size_t stack_count = dirty_count == 0 ? num_stacks : dirty_count;
    const size_t total = stack_count * stride;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) {
        return;
    }

    const size_t selected_stack = tid / stride;
    const size_t stack = dirty_count == 0 ? selected_stack : static_cast<size_t>(dirty_buckets[selected_stack]);
    if (stack >= num_stacks) {
        return;
    }
    const float decay = decay_by_stack[stack];
    if (decay == 0.0f) {
        return;
    }
    const size_t cell = tid - selected_stack * stride;
    const size_t idx = stack * stride + cell;
    atomicAdd(&gradients[idx], 2.0f * decay * weights[idx]);
}

__global__ void sfnn_apply_residual_count_gates_to_gradients_kernel(
    float* gradients,
    const float* gates,
    const int* dirty_buckets,
    size_t dirty_count,
    size_t stride,
    size_t num_stacks) {
    const size_t stack_count = dirty_count == 0 ? num_stacks : dirty_count;
    const size_t total = stack_count * stride;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) {
        return;
    }

    const size_t selected_stack = tid / stride;
    const size_t stack = dirty_count == 0 ? selected_stack : static_cast<size_t>(dirty_buckets[selected_stack]);
    if (stack >= num_stacks) {
        return;
    }
    const float gate = gates[stack];
    if (gate == 1.0f) {
        return;
    }
    const size_t cell = tid - selected_stack * stride;
    const size_t idx = stack * stride + cell;
    gradients[idx] *= gate;
}

__global__ void sfnn_stacked_l3_backward_kernel(
    const float* inputs,
    const float* output_gradients,
    const float* weights,
    const float* shared_weights,
    const float* axis_weights,
    const int* buckets,
    float* input_gradients,
    float* l1_gradients,
    float* weight_gradients,
    float* bias_gradients,
    float* shared_weight_gradients,
    float* shared_bias_gradients,
    float* axis_weight_gradients,
    float* axis_bias_gradients,
    size_t batch,
    size_t input_dim,
    size_t l1_out,
    int l1_skip,
    size_t num_stacks,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    int has_shared,
    int has_axis,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float shared_alpha,
    float king_axis_alpha,
    float hand_axis_alpha,
    float progress_axis_alpha,
    float pair_alpha,
    const float* residual_count_gates,
    const float* factorizer_axis_confidences,
    int compute_parameter_gradients,
    int accumulate_factorizer_gradients) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t input_gradient_len = batch * input_dim;
    size_t l1_gradient_len = batch * l1_out;

    if (tid < input_gradient_len) {
        size_t sample = tid / input_dim;
        size_t row = tid - sample * input_dim;
        int stack_i32 = buckets[sample];
        float value = 0.0f;
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks) {
            size_t stack = static_cast<size_t>(stack_i32);
            float output_gradient = output_gradients[sample];
            const float residual_gate = sfnn_residual_count_gate(residual_count_gates, stack, has_shared, has_axis);
            float weight = residual_gate * weights[stack * input_dim + row];
            if (has_shared != 0) {
                weight += shared_alpha * shared_weights[row];
            }
            size_t axis_ids[8];
            size_t axis_count = sfnn_factorizer_axis_ids(
                stack,
                num_stacks,
                factorizer_king_axis_dim,
                factorizer_hand_axis_dim,
                use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        axis_ids);
            float axis_alphas[8];
            if (has_axis != 0) {
                sfnn_factorizer_axis_alphas(
                    axis_ids,
                    axis_count,
                    num_stacks,
                    factorizer_king_axis_dim,
                    factorizer_hand_axis_dim,
                    use_king_hand_pair,
                    use_king_progress_pair,
                    use_hand_progress_pair,
                    king_axis_alpha,
                    hand_axis_alpha,
                    progress_axis_alpha,
                    pair_alpha,
                    factorizer_axis_confidences,
            axis_alphas);
                for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
                    const float axis_alpha = axis_alphas[axis_idx];
                    weight += axis_alpha * axis_weights[axis_ids[axis_idx] * input_dim + row];
                }
            }
            value = output_gradient * weight;
            float input_value = inputs[tid];
            if (compute_parameter_gradients != 0 && output_gradient != 0.0f && input_value != 0.0f) {
                float weight_gradient = output_gradient * input_value;
                atomicAdd(&weight_gradients[stack * input_dim + row], weight_gradient);
                if (accumulate_factorizer_gradients != 0 && has_shared != 0) {
                    atomicAdd(&shared_weight_gradients[row], shared_alpha * weight_gradient);
                }
                if (accumulate_factorizer_gradients != 0 && has_axis != 0) {
                    for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
                        const float axis_alpha = axis_alphas[axis_idx];
                        atomicAdd(&axis_weight_gradients[axis_ids[axis_idx] * input_dim + row], axis_alpha * weight_gradient);
                    }
                }
            }
        }
        input_gradients[tid] = value;
    }

    if (tid < l1_gradient_len) {
        size_t sample = tid / l1_out;
        size_t col = tid - sample * l1_out;
        l1_gradients[tid] = (l1_skip != 0 && col + 1 == l1_out) ? output_gradients[sample] : 0.0f;
    }

    if (compute_parameter_gradients != 0 && tid < batch) {
        int stack_i32 = buckets[tid];
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks) {
            float grad = output_gradients[tid];
            if (grad != 0.0f) {
                atomicAdd(&bias_gradients[static_cast<size_t>(stack_i32)], grad);
                if (accumulate_factorizer_gradients != 0 && has_shared != 0) {
                    atomicAdd(&shared_bias_gradients[0], shared_alpha * grad);
                }
                if (accumulate_factorizer_gradients != 0 && has_axis != 0) {
                    size_t axis_ids[8];
                    size_t axis_count = sfnn_factorizer_axis_ids(
                        static_cast<size_t>(stack_i32),
                        num_stacks,
                        factorizer_king_axis_dim,
                        factorizer_hand_axis_dim,
                        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        axis_ids);
                    float axis_alphas[8];
                    sfnn_factorizer_axis_alphas(
                        axis_ids,
                        axis_count,
                        num_stacks,
                        factorizer_king_axis_dim,
                        factorizer_hand_axis_dim,
                        use_king_hand_pair,
                        use_king_progress_pair,
                        use_hand_progress_pair,
                        king_axis_alpha,
                        hand_axis_alpha,
                        progress_axis_alpha,
                        pair_alpha,
                        factorizer_axis_confidences,
            axis_alphas);
                    for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
                        const float axis_alpha = axis_alphas[axis_idx];
                        atomicAdd(&axis_bias_gradients[axis_ids[axis_idx]], axis_alpha * grad);
                    }
                }
            }
        }
    }
}

__global__ void sfnn_stacked_crelu_backward_kernel(
    const float* inputs,
    const float* activations,
    const float* output_gradients,
    const float* weights,
    const float* shared_weights,
    const float* axis_weights,
    const int* buckets,
    float* input_gradients,
    float* weight_gradients,
    float* bias_gradients,
    float* shared_weight_gradients,
    float* shared_bias_gradients,
    float* axis_weight_gradients,
    float* axis_bias_gradients,
    size_t batch,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    int has_shared,
    int has_axis,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float shared_alpha,
    float king_axis_alpha,
    float hand_axis_alpha,
    float progress_axis_alpha,
    float pair_alpha,
    const float* residual_count_gates,
    const float* factorizer_axis_confidences,
    int compute_parameter_gradients,
    int accumulate_factorizer_gradients, bool bn_pregradient=false) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t input_gradient_len = batch * input_dim;
    size_t weight_scatter_len = batch * input_dim * output_dim;
    size_t bias_scatter_len = batch * output_dim;

    if (tid < input_gradient_len) {
        size_t sample = tid / input_dim;
        size_t in_col = tid - sample * input_dim;
        int stack_i32 = buckets[sample];
        float sum = 0.0f;
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks) {
            size_t stack = static_cast<size_t>(stack_i32);
            size_t stack_base = stack * output_dim * input_dim;
            const float residual_gate = sfnn_residual_count_gate(residual_count_gates, stack, has_shared, has_axis);
            size_t axis_ids[8];
            size_t axis_count = sfnn_factorizer_axis_ids(
                stack,
                num_stacks,
                factorizer_king_axis_dim,
                factorizer_hand_axis_dim,
                use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        axis_ids);
            float axis_alphas[8];
            if (has_axis != 0) {
                sfnn_factorizer_axis_alphas(
                    axis_ids,
                    axis_count,
                    num_stacks,
                    factorizer_king_axis_dim,
                    factorizer_hand_axis_dim,
                    use_king_hand_pair,
                    use_king_progress_pair,
                    use_hand_progress_pair,
                    king_axis_alpha,
                    hand_axis_alpha,
                    progress_axis_alpha,
                    pair_alpha,
                    factorizer_axis_confidences,
            axis_alphas);
            }
            for (size_t out_col = 0; out_col < output_dim; ++out_col) {
                size_t out_idx = sample * output_dim + out_col;
                float grad = (bn_pregradient ? output_gradients[out_idx] : crelu_pre_gradient_from_value(activations[out_idx], output_gradients[out_idx]));
                if (grad != 0.0f) {
                    float weight = residual_gate * weights[stack_base + out_col * input_dim + in_col];
                    if (has_shared != 0) {
                        weight += shared_alpha * shared_weights[out_col * input_dim + in_col];
                    }
                    if (has_axis != 0) {
                        for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
                            const float axis_alpha = axis_alphas[axis_idx];
                            weight += axis_alpha *
                                axis_weights[axis_ids[axis_idx] * output_dim * input_dim + out_col * input_dim + in_col];
                        }
                    }
                    sum += grad * weight;
                }
            }
        }
        input_gradients[tid] = sum;
    }

    if (compute_parameter_gradients != 0 && tid < weight_scatter_len) {
        size_t out_col = tid % output_dim;
        size_t input_entry = tid / output_dim;
        size_t in_col = input_entry % input_dim;
        size_t sample = input_entry / input_dim;
        int stack_i32 = buckets[sample];
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks) {
            size_t stack = static_cast<size_t>(stack_i32);
            size_t axis_ids[8];
            size_t axis_count = 0;
            float axis_alphas[8];
            if (accumulate_factorizer_gradients != 0 && has_axis != 0) {
                axis_count = sfnn_factorizer_axis_ids(
                    stack,
                    num_stacks,
                    factorizer_king_axis_dim,
                    factorizer_hand_axis_dim,
                    use_king_axis,
                    use_hand_axis,
                    use_progress_axis,
                    use_king_hand_pair,
                    use_king_progress_pair,
                    use_hand_progress_pair,
                    axis_ids);
                sfnn_factorizer_axis_alphas(
                    axis_ids,
                    axis_count,
                    num_stacks,
                    factorizer_king_axis_dim,
                    factorizer_hand_axis_dim,
                    use_king_hand_pair,
                    use_king_progress_pair,
                    use_hand_progress_pair,
                    king_axis_alpha,
                    hand_axis_alpha,
                    progress_axis_alpha,
                    pair_alpha,
                    factorizer_axis_confidences,
            axis_alphas);
            }
            size_t out_idx = sample * output_dim + out_col;
            float grad = (bn_pregradient ? output_gradients[out_idx] : crelu_pre_gradient_from_value(activations[out_idx], output_gradients[out_idx]));
            float input_value = inputs[sample * input_dim + in_col];
            if (grad != 0.0f && input_value != 0.0f) {
                size_t weight_idx = stack * output_dim * input_dim + out_col * input_dim + in_col;
                float weight_gradient = grad * input_value;
                atomicAdd(&weight_gradients[weight_idx], weight_gradient);
                if (accumulate_factorizer_gradients != 0 && has_shared != 0) {
                    atomicAdd(&shared_weight_gradients[out_col * input_dim + in_col], shared_alpha * weight_gradient);
                }
                if (accumulate_factorizer_gradients != 0 && has_axis != 0) {
                    for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
                        const float axis_alpha = axis_alphas[axis_idx];
                        atomicAdd(
                            &axis_weight_gradients[axis_ids[axis_idx] * output_dim * input_dim + out_col * input_dim + in_col],
                            axis_alpha * weight_gradient);
                    }
                }
            }
        }
    }

    if (compute_parameter_gradients != 0 && tid < bias_scatter_len) {
        size_t out_col = tid % output_dim;
        size_t sample = tid / output_dim;
        int stack_i32 = buckets[sample];
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks) {
            size_t stack = static_cast<size_t>(stack_i32);
            size_t out_idx = sample * output_dim + out_col;
            float grad = (bn_pregradient ? output_gradients[out_idx] : crelu_pre_gradient_from_value(activations[out_idx], output_gradients[out_idx]));
            if (grad != 0.0f) {
                atomicAdd(&bias_gradients[stack * output_dim + out_col], grad);
                if (accumulate_factorizer_gradients != 0 && has_shared != 0) {
                    atomicAdd(&shared_bias_gradients[out_col], shared_alpha * grad);
                }
                if (accumulate_factorizer_gradients != 0 && has_axis != 0) {
                    size_t axis_ids[8];
                    size_t axis_count = sfnn_factorizer_axis_ids(
                        stack,
                        num_stacks,
                        factorizer_king_axis_dim,
                        factorizer_hand_axis_dim,
                        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        axis_ids);
                    float axis_alphas[8];
                    sfnn_factorizer_axis_alphas(
                        axis_ids,
                        axis_count,
                        num_stacks,
                        factorizer_king_axis_dim,
                        factorizer_hand_axis_dim,
                        use_king_hand_pair,
                        use_king_progress_pair,
                        use_hand_progress_pair,
                        king_axis_alpha,
                        hand_axis_alpha,
                        progress_axis_alpha,
                        pair_alpha,
                        factorizer_axis_confidences,
            axis_alphas);
                    for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
                        const float axis_alpha = axis_alphas[axis_idx];
                        atomicAdd(&axis_bias_gradients[axis_ids[axis_idx] * output_dim + out_col], axis_alpha * grad);
                    }
                }
            }
        }
    }
}

__global__ void sfnn_l2_input_backward_kernel(
    const float* l1,
    const float* l2_input,
    const float* l2_input_gradients,
    float* l1_gradients,
    size_t batch,
    size_t l1_hidden,
    int l1_skip, const int* buckets = nullptr, const int* qat_raw = nullptr,
    const float* qat_master_bias = nullptr, const int* qat_integer_bias = nullptr, size_t stacks = 0) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t l1_out = sfnn_l1_out_for_shape(l1_hidden, l1_skip);
    size_t total = batch * l1_out;
    if (tid >= total) {
        return;
    }

    size_t sample = tid / l1_out;
    size_t col = tid - sample * l1_out;
    if (col >= l1_hidden) {
        return;
    }

    size_t l2_input_dim = l1_hidden * 2;
    size_t l2_base = sample * l2_input_dim;
    size_t square_idx = l2_base + col;
    size_t linear_idx = l2_base + l1_hidden + col;
    float value = l1[tid];
    // The activation buffers may be rounded to the integer lattice by dense
    // QAT.  Rounding is an identity STE: the clamp derivative must therefore
    // be evaluated from the pre-rounding L1 value, not the rounded output.
    float ste_value = value;
    float bias_fraction = 0.0f;
    if (qat_raw && qat_master_bias && qat_integer_bias) {
        const int bucket = buckets[sample];
        if (bucket >= 0 && static_cast<size_t>(bucket) < stacks) {
            const size_t index=static_cast<size_t>(bucket)*l1_out+col;
            const float master=qat_master_bias[index];
            const int quantized=qat_integer_bias[index];
            if (quantized >= -16777216 && quantized <= 16777216) {
                // Exact product residual even when an FP32 multiply would
                // round to an integer; integer bias is exactly representable.
                bias_fraction=__fmaf_rn(master,8128.0f,-static_cast<float>(quantized));
            } else {
                const double scaled=fmin(2147483647.0,fmax(-2147483648.0,static_cast<double>(master)*8128.0));
                bias_fraction=static_cast<float>(scaled-static_cast<double>(quantized));
            }
            ste_value = __fmaf_rn(bias_fraction, 1.0f/8128.0f, value);
        }
    }
    const float continuous_square = fabsf(ste_value) * fabsf(ste_value) * SFNN_PAIRWISE_SCALE;
    bool square_active=continuous_square > 0.0f && continuous_square < 1.0f;
    bool linear_active=ste_value > 0.0f && ste_value < 1.0f;
    if (qat_raw && qat_master_bias && qat_integer_bias) {
        const int raw=qat_raw[tid];
        // Avoid FP32 rounding at the two linear boundaries. The square
        // boundary is +/-8159.937..., so only +/-8160 needs FP64 here.
        if (raw==0) linear_active=bias_fraction>0.0f;
        else if(raw==8128) linear_active=bias_fraction<0.0f;
        if(raw==8160 || raw==-8160) {
            const double x=static_cast<double>(raw)+static_cast<double>(bias_fraction);
            square_active=x*x*127.0 < 128.0*8128.0*8128.0;
        }
    }
    const float square_grad = square_active ? l2_input_gradients[square_idx] *
        (2.0f * ste_value * SFNN_PAIRWISE_SCALE) : 0.0f;
    const float linear_grad = linear_active ? l2_input_gradients[linear_idx] : 0.0f;
    l1_gradients[tid] += square_grad + linear_grad;
}

__global__ void sfnn_stacked_affine_backward_kernel(
    const float* inputs,
    const float* output_gradients,
    const float* weights,
    const int* buckets,
    float* input_gradients,
    float* weight_gradients,
    float* bias_gradients,
    size_t batch,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    int compute_parameter_gradients) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t input_gradient_len = batch * input_dim;
    size_t weight_scatter_len = batch * input_dim * output_dim;
    size_t bias_scatter_len = batch * output_dim;

    if (tid < input_gradient_len) {
        size_t sample = tid / input_dim;
        size_t in_col = tid - sample * input_dim;
        int stack_i32 = buckets[sample];
        float sum = 0.0f;
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks) {
            size_t stack = static_cast<size_t>(stack_i32);
            size_t stack_base = stack * output_dim * input_dim;
            for (size_t out_col = 0; out_col < output_dim; ++out_col) {
                float grad = output_gradients[sample * output_dim + out_col];
                if (grad != 0.0f) {
                    sum += grad * weights[stack_base + out_col * input_dim + in_col];
                }
            }
        }
        input_gradients[tid] = sum;
    }

    if (compute_parameter_gradients != 0 && tid < weight_scatter_len) {
        size_t out_col = tid % output_dim;
        size_t input_entry = tid / output_dim;
        size_t in_col = input_entry % input_dim;
        size_t sample = input_entry / input_dim;
        int stack_i32 = buckets[sample];
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks) {
            size_t stack = static_cast<size_t>(stack_i32);
            float output_gradient = output_gradients[sample * output_dim + out_col];
            float input_value = inputs[sample * input_dim + in_col];
            if (output_gradient != 0.0f && input_value != 0.0f) {
                size_t weight_idx = stack * output_dim * input_dim + out_col * input_dim + in_col;
                atomicAdd(&weight_gradients[weight_idx], output_gradient * input_value);
            }
        }
    }

    if (compute_parameter_gradients != 0 && tid < bias_scatter_len) {
        size_t out_col = tid % output_dim;
        size_t sample = tid / output_dim;
        int stack_i32 = buckets[sample];
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks) {
            size_t stack = static_cast<size_t>(stack_i32);
            float grad = output_gradients[tid];
            if (grad != 0.0f) {
                atomicAdd(&bias_gradients[stack * output_dim + out_col], grad);
            }
        }
    }
}

__global__ void sfnn_grouped_l1_backward_kernel(
    const float* inputs,
    const float* output_gradients,
    const float* weights,
    const int* buckets,
    float* input_gradients,
    float* weight_gradients,
    float* bias_gradients,
    size_t batch,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    size_t group_count,
    size_t group_input,
    size_t group_output) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t input_gradient_len = batch * input_dim;
    size_t weight_scatter_len = batch * input_dim * group_output;
    size_t bias_scatter_len = batch * output_dim;
    size_t stack_stride = group_count * group_output * group_input;

    if (tid < input_gradient_len) {
        size_t sample = tid / input_dim;
        size_t in_col = tid - sample * input_dim;
        int stack_i32 = buckets[sample];
        float sum = 0.0f;
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks &&
            in_col < group_count * group_input) {
            size_t stack = static_cast<size_t>(stack_i32);
            size_t group = in_col / group_input;
            size_t local_in = in_col - group * group_input;
            size_t group_weight_base = stack * stack_stride + group * group_output * group_input;
            for (size_t local_out = 0; local_out < group_output; ++local_out) {
                size_t out_col = group * group_output + local_out;
                float grad = output_gradients[sample * output_dim + out_col];
                if (grad != 0.0f) {
                    sum += grad * weights[group_weight_base + local_out * group_input + local_in];
                }
            }
        }
        input_gradients[tid] = sum;
    }

    if (tid < weight_scatter_len) {
        size_t local_out = tid % group_output;
        size_t input_entry = tid / group_output;
        size_t in_col = input_entry % input_dim;
        size_t sample = input_entry / input_dim;
        int stack_i32 = buckets[sample];
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks &&
            in_col < group_count * group_input) {
            size_t stack = static_cast<size_t>(stack_i32);
            size_t group = in_col / group_input;
            size_t local_in = in_col - group * group_input;
            size_t out_col = group * group_output + local_out;
            float output_gradient = output_gradients[sample * output_dim + out_col];
            float input_value = inputs[sample * input_dim + in_col];
            if (output_gradient != 0.0f && input_value != 0.0f) {
                size_t weight_idx = stack * stack_stride +
                    group * group_output * group_input +
                    local_out * group_input +
                    local_in;
                atomicAdd(&weight_gradients[weight_idx], output_gradient * input_value);
            }
        }
    }

    if (tid < bias_scatter_len) {
        size_t out_col = tid % output_dim;
        size_t sample = tid / output_dim;
        int stack_i32 = buckets[sample];
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks) {
            size_t stack = static_cast<size_t>(stack_i32);
            float grad = output_gradients[tid];
            if (grad != 0.0f) {
                atomicAdd(&bias_gradients[stack * output_dim + out_col], grad);
            }
        }
    }
}

__global__ void sfnn_common_shard_l1_backward_kernel(
    const float* inputs,
    const float* output_gradients,
    const float* weights,
    const int* buckets,
    float* input_gradients,
    float* weight_gradients,
    float* bias_gradients,
    size_t batch,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    size_t group_count,
    size_t common_input,
    size_t shard_input,
    size_t group_output) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t row_input = common_input + shard_input;
    size_t input_gradient_len = batch * input_dim;
    size_t weight_scatter_len = batch * output_dim * row_input;
    size_t bias_scatter_len = batch * output_dim;
    size_t stack_stride = group_count * group_output * row_input;

    if (tid < input_gradient_len) {
        size_t sample = tid / input_dim;
        size_t in_col = tid - sample * input_dim;
        int stack_i32 = buckets[sample];
        float sum = 0.0f;
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks &&
            input_dim == common_input + group_count * shard_input) {
            size_t stack = static_cast<size_t>(stack_i32);
            if (in_col < common_input) {
                for (size_t group = 0; group < group_count; ++group) {
                    size_t group_weight_base = stack * stack_stride + group * group_output * row_input;
                    for (size_t local_out = 0; local_out < group_output; ++local_out) {
                        size_t out_col = group * group_output + local_out;
                        float grad = output_gradients[sample * output_dim + out_col];
                        if (grad != 0.0f) {
                            sum += grad * weights[group_weight_base + local_out * row_input + in_col];
                        }
                    }
                }
            } else {
                size_t shard_relative = in_col - common_input;
                size_t group = shard_relative / shard_input;
                size_t local_in = shard_relative - group * shard_input;
                if (group < group_count) {
                    size_t group_weight_base = stack * stack_stride + group * group_output * row_input;
                    for (size_t local_out = 0; local_out < group_output; ++local_out) {
                        size_t out_col = group * group_output + local_out;
                        float grad = output_gradients[sample * output_dim + out_col];
                        if (grad != 0.0f) {
                            sum += grad * weights[group_weight_base + local_out * row_input + common_input + local_in];
                        }
                    }
                }
            }
        }
        input_gradients[tid] = sum;
    }

    if (tid < weight_scatter_len) {
        size_t local_in = tid % row_input;
        size_t output_entry = tid / row_input;
        size_t out_col = output_entry % output_dim;
        size_t sample = output_entry / output_dim;
        int stack_i32 = buckets[sample];
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks &&
            out_col < group_count * group_output &&
            input_dim == common_input + group_count * shard_input) {
            size_t stack = static_cast<size_t>(stack_i32);
            size_t group = out_col / group_output;
            size_t local_out = out_col - group * group_output;
            size_t input_col = local_in < common_input
                ? local_in
                : common_input + group * shard_input + (local_in - common_input);
            float output_gradient = output_gradients[sample * output_dim + out_col];
            float input_value = inputs[sample * input_dim + input_col];
            if (output_gradient != 0.0f && input_value != 0.0f) {
                size_t weight_idx = stack * stack_stride +
                    group * group_output * row_input +
                    local_out * row_input +
                    local_in;
                atomicAdd(&weight_gradients[weight_idx], output_gradient * input_value);
            }
        }
    }

    if (tid < bias_scatter_len) {
        size_t out_col = tid % output_dim;
        size_t sample = tid / output_dim;
        int stack_i32 = buckets[sample];
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks) {
            size_t stack = static_cast<size_t>(stack_i32);
            float grad = output_gradients[tid];
            if (grad != 0.0f) {
                atomicAdd(&bias_gradients[stack * output_dim + out_col], grad);
            }
        }
    }
}

template<bool Compact>
__global__ void sfnn_factorized_l1_backward_kernel(
    const float* inputs,
    const float* output_gradients,
    const float* weights,
    const float* qat_weights,
    const float* shared_weights,
    const float* axis_weights,
    const int* buckets,
    float* input_gradients,
    float* weight_gradients,
    float* bias_gradients,
    float* shared_weight_gradients,
    float* shared_bias_gradients,
    float* axis_weight_gradients,
    float* axis_bias_gradients,
    size_t batch,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    int has_shared,
    int has_axis,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float shared_alpha,
    float king_axis_alpha,
    float hand_axis_alpha,
    float progress_axis_alpha,
    float pair_alpha,
    const float* residual_count_gates,
    const float* factorizer_axis_confidences,
    int compute_parameter_gradients,
    int accumulate_factorizer_gradients,
    size_t groups=1, size_t common=0, size_t shard=0) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t input_gradient_len = batch * input_dim;
    size_t weight_scatter_len = batch * input_dim * output_dim;
    size_t bias_scatter_len = batch * output_dim;

    if (tid < input_gradient_len) {
        size_t sample = tid / input_dim;
        size_t in_col = tid - sample * input_dim;
        int stack_i32 = buckets[sample];
        float sum = 0.0f;
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks) {
            size_t stack = static_cast<size_t>(stack_i32);
            size_t stack_base = stack * output_dim * input_dim;
            const float residual_gate = sfnn_residual_count_gate(residual_count_gates, stack, has_shared, has_axis);
            size_t axis_ids[8];
            size_t axis_count = sfnn_factorizer_axis_ids(
                stack,
                num_stacks,
                factorizer_king_axis_dim,
                factorizer_hand_axis_dim,
                use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        axis_ids);
            float axis_alphas[8];
            if (has_axis != 0) {
                sfnn_factorizer_axis_alphas(
                    axis_ids,
                    axis_count,
                    num_stacks,
                    factorizer_king_axis_dim,
                    factorizer_hand_axis_dim,
                    use_king_hand_pair,
                    use_king_progress_pair,
                    use_hand_progress_pair,
                    king_axis_alpha,
                    hand_axis_alpha,
                    progress_axis_alpha,
                    pair_alpha,
                    factorizer_axis_confidences,
            axis_alphas);
            }
            for (size_t out_col = 0; out_col < output_dim; ++out_col) {
                float grad = output_gradients[sample * output_dim + out_col];
                if (grad != 0.0f) {
                    size_t weight_idx;
                    if constexpr (Compact) {
                        weight_idx = sfnn_l1_coordinate(stack,out_col,in_col,input_dim,output_dim,groups,common,shard);
                        if (weight_idx == SIZE_MAX) continue;
                    } else {
                        weight_idx = stack_base + out_col * input_dim + in_col;
                    }
                    float weight = qat_weights != nullptr ? qat_weights[weight_idx] : residual_gate * weights[weight_idx];
                    if (qat_weights == nullptr && has_shared != 0) {
                        weight += shared_alpha * shared_weights[in_col * output_dim + out_col];
                    }
                    if (qat_weights == nullptr && has_axis != 0) {
                        for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
                            const float axis_alpha = axis_alphas[axis_idx];
                            weight += axis_alpha *
                                axis_weights[axis_ids[axis_idx] * input_dim * output_dim + in_col * output_dim + out_col];
                        }
                    }
                    sum += grad * weight;
                }
            }
        }
        input_gradients[tid] = sum;
    }

    if (compute_parameter_gradients != 0 && tid < weight_scatter_len) {
        size_t out_col = tid % output_dim;
        size_t input_entry = tid / output_dim;
        size_t in_col = input_entry % input_dim;
        size_t sample = input_entry / input_dim;
        int stack_i32 = buckets[sample];
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks) {
            size_t stack = static_cast<size_t>(stack_i32);
            size_t axis_ids[8];
            size_t axis_count = 0;
            float axis_alphas[8];
            if (accumulate_factorizer_gradients != 0 && has_axis != 0) {
                axis_count = sfnn_factorizer_axis_ids(
                    stack,
                    num_stacks,
                    factorizer_king_axis_dim,
                    factorizer_hand_axis_dim,
                    use_king_axis,
                    use_hand_axis,
                    use_progress_axis,
                    use_king_hand_pair,
                    use_king_progress_pair,
                    use_hand_progress_pair,
                    axis_ids);
                sfnn_factorizer_axis_alphas(
                    axis_ids,
                    axis_count,
                    num_stacks,
                    factorizer_king_axis_dim,
                    factorizer_hand_axis_dim,
                    use_king_hand_pair,
                    use_king_progress_pair,
                    use_hand_progress_pair,
                    king_axis_alpha,
                    hand_axis_alpha,
                    progress_axis_alpha,
                    pair_alpha,
                    factorizer_axis_confidences,
            axis_alphas);
            }
            float output_gradient = output_gradients[sample * output_dim + out_col];
            float input_value = inputs[sample * input_dim + in_col];
            size_t weight_idx;
            if constexpr (Compact) {
                weight_idx = sfnn_l1_coordinate(stack,out_col,in_col,input_dim,output_dim,groups,common,shard);
            } else {
                weight_idx = (stack * output_dim + out_col) * input_dim + in_col;
            }
            if (output_gradient != 0.0f && input_value != 0.0f && weight_idx != SIZE_MAX) {
                float grad = output_gradient * input_value;
                atomicAdd(&weight_gradients[weight_idx], grad);
                if (accumulate_factorizer_gradients != 0 && has_shared != 0) {
                    size_t shared_weight_idx = in_col * output_dim + out_col;
                    atomicAdd(&shared_weight_gradients[shared_weight_idx], shared_alpha * grad);
                }
                if (accumulate_factorizer_gradients != 0 && has_axis != 0) {
                    for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
                        const float axis_alpha = axis_alphas[axis_idx];
                        atomicAdd(
                            &axis_weight_gradients[axis_ids[axis_idx] * input_dim * output_dim + in_col * output_dim + out_col],
                            axis_alpha * grad);
                    }
                }
            }
        }
    }
    if (compute_parameter_gradients != 0 && tid < bias_scatter_len) {
        size_t out_col = tid % output_dim;
        size_t sample = tid / output_dim;
        int stack_i32 = buckets[sample];
        if (stack_i32 >= 0 && static_cast<size_t>(stack_i32) < num_stacks) {
            size_t stack = static_cast<size_t>(stack_i32);
            float grad = output_gradients[tid];
            if (grad != 0.0f) {
                atomicAdd(&bias_gradients[stack * output_dim + out_col], grad);
                if (accumulate_factorizer_gradients != 0 && has_shared != 0) {
                    atomicAdd(&shared_bias_gradients[out_col], shared_alpha * grad);
                }
                if (accumulate_factorizer_gradients != 0 && has_axis != 0) {
                    size_t axis_ids[8];
                    size_t axis_count = sfnn_factorizer_axis_ids(
                        stack,
                        num_stacks,
                        factorizer_king_axis_dim,
                        factorizer_hand_axis_dim,
                        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        axis_ids);
                    float axis_alphas[8];
                    sfnn_factorizer_axis_alphas(
                        axis_ids,
                        axis_count,
                        num_stacks,
                        factorizer_king_axis_dim,
                        factorizer_hand_axis_dim,
                        use_king_hand_pair,
                        use_king_progress_pair,
                        use_hand_progress_pair,
                        king_axis_alpha,
                        hand_axis_alpha,
                        progress_axis_alpha,
                        pair_alpha,
                        factorizer_axis_confidences,
            axis_alphas);
                    for (size_t axis_idx = 0; axis_idx < axis_count; ++axis_idx) {
                        const float axis_alpha = axis_alphas[axis_idx];
                        atomicAdd(&axis_bias_gradients[axis_ids[axis_idx] * output_dim + out_col], axis_alpha * grad);
                    }
                }
            }
        }
    }
}

__global__ void sfnn_pairwise_backward_kernel(
    const float* stm_l0,
    const float* nstm_l0,
    const float* combined_gradients,
    float* stm_gradients,
    float* nstm_gradients,
    size_t batch,
    size_t ft_size) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = batch * ft_size;
    if (tid >= total) {
        return;
    }

    size_t pairwise = ft_size / 2;
    size_t sample = tid / ft_size;
    size_t col = tid - sample * ft_size;
    size_t pair = col % pairwise;
    size_t mate_col = col < pairwise ? pairwise + pair : pair;
    size_t l0_base = sample * ft_size;
    size_t combined_base = sample * ft_size;
    stm_gradients[tid] = combined_gradients[combined_base + pair] * stm_l0[l0_base + mate_col] * SFNN_PAIRWISE_SCALE;
    nstm_gradients[tid] =
        combined_gradients[combined_base + pairwise + pair] * nstm_l0[l0_base + mate_col] * SFNN_PAIRWISE_SCALE;
}

__device__ void sfnn_atomic_add_l0w_gradient(
    float* gradients,
    size_t feature,
    size_t input_size,
    size_t rows,
    size_t row,
    float value, float ft_factorizer_alpha);

__global__ void sfnn_pairwise_l0_sparse_backward_kernel(
    const int* stm_indices,
    const int* nstm_indices,
    const float* stm_activations,
    const float* nstm_activations,
    const float* combined_gradients,
    float* l0w_gradients,
    float* l0b_gradients,
    size_t batch,
    size_t max_active,
    size_t input_size,
    size_t ft_size, float ft_factorizer_alpha) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t pairwise = ft_size / 2;
    size_t total = batch * pairwise;
    if (tid >= total) {
        return;
    }

    size_t pair = tid % pairwise;
    size_t sample = tid / pairwise;
    size_t row0 = pair;
    size_t row1 = pairwise + pair;
    size_t l0_base = sample * ft_size;
    size_t sparse_base = sample * max_active;

    float stm0 = stm_activations[l0_base + row0];
    float stm1 = stm_activations[l0_base + row1];
    float nstm0 = nstm_activations[l0_base + row0];
    float nstm1 = nstm_activations[l0_base + row1];
    float stm_pair_grad = combined_gradients[l0_base + pair] * SFNN_PAIRWISE_SCALE;
    float nstm_pair_grad = combined_gradients[l0_base + pairwise + pair] * SFNN_PAIRWISE_SCALE;
    float stm_grad0 = crelu_pre_gradient_from_value(stm0, stm_pair_grad * stm1);
    float stm_grad1 = crelu_pre_gradient_from_value(stm1, stm_pair_grad * stm0);
    float nstm_grad0 = crelu_pre_gradient_from_value(nstm0, nstm_pair_grad * nstm1);
    float nstm_grad1 = crelu_pre_gradient_from_value(nstm1, nstm_pair_grad * nstm0);
    float bias_grad0 = stm_grad0 + nstm_grad0;
    float bias_grad1 = stm_grad1 + nstm_grad1;

    // Opposite-view gradients may cancel for the shared bias while still
    // updating different sparse features. Skip only if every view is zero.
    if (stm_grad0 == 0.0f && stm_grad1 == 0.0f && nstm_grad0 == 0.0f && nstm_grad1 == 0.0f) {
        return;
    }
    if (bias_grad0 != 0.0f) {
        atomicAdd(&l0b_gradients[row0], bias_grad0);
    }
    if (bias_grad1 != 0.0f) {
        atomicAdd(&l0b_gradients[row1], bias_grad1);
    }

    for (size_t slot = 0; slot < max_active; ++slot) {
        int stm_feature = stm_indices[sparse_base + slot];
        if (stm_feature >= 0 && static_cast<size_t>(stm_feature) < input_size) {
            size_t feature = static_cast<size_t>(stm_feature);
            if (stm_grad0 != 0.0f) {
                sfnn_atomic_add_l0w_gradient(l0w_gradients, feature, input_size, ft_size, row0, stm_grad0, ft_factorizer_alpha);
            }
            if (stm_grad1 != 0.0f) {
                sfnn_atomic_add_l0w_gradient(l0w_gradients, feature, input_size, ft_size, row1, stm_grad1, ft_factorizer_alpha);
            }
        }

        int nstm_feature = nstm_indices[sparse_base + slot];
        if (nstm_feature >= 0 && static_cast<size_t>(nstm_feature) < input_size) {
            size_t feature = static_cast<size_t>(nstm_feature);
            if (nstm_grad0 != 0.0f) {
                sfnn_atomic_add_l0w_gradient(l0w_gradients, feature, input_size, ft_size, row0, nstm_grad0, ft_factorizer_alpha);
            }
            if (nstm_grad1 != 0.0f) {
                sfnn_atomic_add_l0w_gradient(l0w_gradients, feature, input_size, ft_size, row1, nstm_grad1, ft_factorizer_alpha);
            }
        }
    }
}

__device__ __forceinline__ __half sfnn_scaled_half_gradient(float value, float scale, unsigned long long* clipped=nullptr) {
    value *= scale;
    if (isnan(value)) {
        if (clipped) atomicAdd(clipped + 1, 1ULL);
        return __float2half_rn(value);
    }
    if (value > 65504.0f || value < -65504.0f) {
        if (clipped) atomicAdd(clipped, 1ULL);
        value = value > 0.0f ? 65504.0f : -65504.0f;
    }
    return __float2half_rn(value);
}

__global__ void sfnn_pairwise_l0_pregrad_kernel(
    const float* stm_activations,
    const float* nstm_activations,
    const float* combined_gradients,
    float* stm_pre_gradients,
    float* nstm_pre_gradients,
    float* l0b_gradients,
    size_t batch,
    size_t ft_size, FtSaturationConfig guard, bool bn_no_bias=false,
    __half* stm_half=nullptr, __half* nstm_half=nullptr, float half_scale=1.0f,
    unsigned long long* clipped=nullptr, const __half* stm_act_half=nullptr, const __half* nstm_act_half=nullptr) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t pairwise = ft_size / 2;
    size_t total = batch * pairwise;
    if (tid >= total) {
        return;
    }

    size_t pair = tid % pairwise;
    size_t sample = tid / pairwise;
    size_t row0 = pair;
    size_t row1 = pairwise + pair;
    size_t l0_base = sample * ft_size;

    float stm0 = stm_act_half ? __half2float(stm_act_half[l0_base + row0]) : stm_activations[l0_base + row0];
    float stm1 = stm_act_half ? __half2float(stm_act_half[l0_base + row1]) : stm_activations[l0_base + row1];
    float nstm0 = nstm_act_half ? __half2float(nstm_act_half[l0_base + row0]) : nstm_activations[l0_base + row0];
    float nstm1 = nstm_act_half ? __half2float(nstm_act_half[l0_base + row1]) : nstm_activations[l0_base + row1];
    float stm_pair_grad = combined_gradients[l0_base + pair] * SFNN_PAIRWISE_SCALE;
    float nstm_pair_grad = combined_gradients[l0_base + pairwise + pair] * SFNN_PAIRWISE_SCALE;
    float stm_grad0 = crelu_pre_gradient_from_value(stm_activations[l0_base + row0], stm_pair_grad * stm1);
    float stm_grad1 = crelu_pre_gradient_from_value(stm_activations[l0_base + row1], stm_pair_grad * stm0);
    float nstm_grad0 = crelu_pre_gradient_from_value(nstm_activations[l0_base + row0], nstm_pair_grad * nstm1);
    float nstm_grad1 = crelu_pre_gradient_from_value(nstm_activations[l0_base + row1], nstm_pair_grad * nstm0);

    // Hinge bypasses clamp backward, but is still included in the ONE ordinary
    // sparse weight-gradient gather. Bias penalty was reduced separately to
    // avoid a contended atomic for every saturated view.
    float p0=0.0f,p1=0.0f;
    if(guard.weights && guard.weights[sample]>0.0f) {
        const float delta=guard.strength*guard.weights[sample]/(2.0f*float(batch)*float(ft_size));
        if(guard.streaks[row0]>=guard.patience) p0=delta;
        if(guard.streaks[row1]>=guard.patience) p1=delta;
    }
    if (stm_half != nullptr) {
        stm_half[l0_base + row0] = sfnn_scaled_half_gradient(stm_grad0, half_scale, clipped);
        stm_half[l0_base + row1] = sfnn_scaled_half_gradient(stm_grad1, half_scale, clipped);
        nstm_half[l0_base + row0] = sfnn_scaled_half_gradient(nstm_grad0, half_scale, clipped);
        nstm_half[l0_base + row1] = sfnn_scaled_half_gradient(nstm_grad1, half_scale, clipped);
    } else {
        stm_pre_gradients[l0_base + row0] = stm_grad0 + (stm0>=1.0f?p0:0.0f);
        stm_pre_gradients[l0_base + row1] = stm_grad1 + (stm1>=1.0f?p1:0.0f);
        nstm_pre_gradients[l0_base + row0] = nstm_grad0 + (nstm0>=1.0f?p0:0.0f);
        nstm_pre_gradients[l0_base + row1] = nstm_grad1 + (nstm1>=1.0f?p1:0.0f);
    }

    float bias_grad0 = stm_grad0 + nstm_grad0;
    float bias_grad1 = stm_grad1 + nstm_grad1;
    if (!bn_no_bias && bias_grad0 != 0.0f) {
        atomicAdd(&l0b_gradients[row0], bias_grad0);
    }
    if (!bn_no_bias && bias_grad1 != 0.0f) {
        atomicAdd(&l0b_gradients[row1], bias_grad1);
    }
}

// Read retained samples directly, without overwriting discarded feature rows.
// For paired inputs, encoded positions 2*i and 2*i+1 still address the same gradient tiles.
template<bool Scatter, bool Paired>
__global__ void sfnn_inverse_sampled_kernel(const int* first, const int* second,
    const float* factors, float* paired_factors, int* counts, int* positions,
    unsigned active, unsigned features) {
    const unsigned sample = blockIdx.x;
    const float factor = factors[sample];
    if constexpr (Paired && !Scatter) {
        if (threadIdx.x < 2) paired_factors[2*sample+threadIdx.x] = factor;
    }
    if (!factor) return;
    for (unsigned i = threadIdx.x; i < active; i += blockDim.x) {
        const unsigned j = sample * active + i;
        const int a = first[j], b = Paired ? second[j] : -1;
        if (static_cast<unsigned>(a) < features) {
            const int slot = atomicAdd(counts+a, 1);
            if constexpr (Scatter) positions[slot] = Paired ? 2*sample : sample;
        }
        if constexpr (Paired) {
            if (static_cast<unsigned>(b) < features) {
                const int slot = atomicAdd(counts+b, 1);
                if constexpr (Scatter) positions[slot] = 2*sample+1;
            }
        }
    }
}

__global__ void sfnn_inverse_feature_counts_kernel(
    const int* indices,
    int* counts,
    size_t total_entries,
    size_t max_active,
    size_t n_features) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_entries) {
        return;
    }
    int feature = indices[tid];
    if (feature >= 0 && static_cast<size_t>(feature) < n_features) {
        atomicAdd(&counts[feature], 1);
    }
}

__global__ void sfnn_inverse_prefix_sum_block_local_kernel(
    const int* counts,
    int* offsets,
    int* block_sums,
    size_t n_features) {
    __shared__ int partials[1024];
    size_t tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    int value = idx < n_features ? counts[idx] : 0;
    partials[tid] = value;
    __syncthreads();

    for (size_t stride = 1; stride < blockDim.x; stride <<= 1) {
        int add = tid >= stride ? partials[tid - stride] : 0;
        __syncthreads();
        partials[tid] += add;
        __syncthreads();
    }

    if (idx < n_features) {
        offsets[idx] = tid == 0 ? 0 : partials[tid - 1];
    }
    if (tid == blockDim.x - 1) {
        block_sums[blockIdx.x] = partials[tid];
    }
}

__global__ void sfnn_inverse_prefix_sum_small_kernel(
    const int* block_sums,
    int* block_offsets,
    size_t num_blocks) {
    __shared__ int partials[1024];
    size_t tid = threadIdx.x;
    int value = tid < num_blocks ? block_sums[tid] : 0;
    partials[tid] = value;
    __syncthreads();

    for (size_t stride = 1; stride < blockDim.x; stride <<= 1) {
        int add = tid >= stride ? partials[tid - stride] : 0;
        __syncthreads();
        partials[tid] += add;
        __syncthreads();
    }

    if (tid < num_blocks) {
        block_offsets[tid] = tid == 0 ? 0 : partials[tid - 1];
    }
    if (num_blocks > 0 && tid == num_blocks - 1) {
        block_offsets[num_blocks] = partials[tid];
    }
}

__global__ void sfnn_inverse_prefix_add_block_offsets_kernel(
    int* offsets,
    const int* block_offsets,
    size_t n_features,
    size_t num_blocks, int* counts, int* active_rows, bool accumulate, bool mark_new) {
    size_t tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    if (idx < n_features) {
        // Record the union of both views before reusing counts as absolute cursors.
        // A fresh row must overwrite stale data on this pass only. On the
        // next pass any nonzero marker becomes an ordinary active row.
        if (active_rows) {
            const bool prior = accumulate && active_rows[idx];
            active_rows[idx] = prior ? 1 : counts[idx] ? (mark_new ? 2 : 1) : 0;
        }
        counts[idx] = offsets[idx] += block_offsets[blockIdx.x];
    }
    if (blockIdx.x == 0 && tid == 0) {
        offsets[n_features] = block_offsets[num_blocks];
    }
}

__global__ void sfnn_inverse_scatter_positions_kernel(
    const int* indices,
    int* cursors,
    int* positions,
    size_t total_entries,
    size_t max_active,
    size_t n_features) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_entries) {
        return;
    }
    size_t sample = tid / max_active;
    int feature = indices[tid];
    if (feature >= 0 && static_cast<size_t>(feature) < n_features) {
        int pos = atomicAdd(&cursors[feature], 1);
        positions[pos] = static_cast<int>(sample);
    }
}

__global__ void sfnn_inverse_gather_l0w_gradients_kernel(
    const float* pre_gradients,
    const int* positions,
    const int* offsets,
    float* l0w_gradients,
    size_t n_features,
    size_t ft_size,
    int add_to_existing,bool skip_empty=false) {
    size_t feature = static_cast<size_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    size_t row = blockIdx.y * blockDim.x + threadIdx.x;
    if (feature >= n_features || row >= ft_size) {
        return;
    }

    size_t off_start = static_cast<size_t>(offsets[feature]);
    size_t off_end = static_cast<size_t>(offsets[feature + 1]);
    if(skip_empty && add_to_existing && off_start==off_end)return;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;
    size_t i = off_start;
    size_t unroll_end = off_end >= off_start + 3 ? off_end - 3 : off_start;
    while (i < unroll_end) {
        size_t sample0 = static_cast<size_t>(positions[i]);
        size_t sample1 = static_cast<size_t>(positions[i + 1]);
        size_t sample2 = static_cast<size_t>(positions[i + 2]);
        size_t sample3 = static_cast<size_t>(positions[i + 3]);
        sum0 += pre_gradients[sample0 * ft_size + row];
        sum1 += pre_gradients[sample1 * ft_size + row];
        sum2 += pre_gradients[sample2 * ft_size + row];
        sum3 += pre_gradients[sample3 * ft_size + row];
        i += 4;
    }
    while (i < off_end) {
        size_t sample = static_cast<size_t>(positions[i]);
        sum0 += pre_gradients[sample * ft_size + row];
        ++i;
    }
    float sum = (sum0 + sum1) + (sum2 + sum3);
    size_t weight_idx = feature * ft_size + row;
    if (add_to_existing != 0) {
        l0w_gradients[weight_idx] += sum;
    } else {
        l0w_gradients[weight_idx] = sum;
    }
}

int validate_buffer(BulletOuCudaCppContext*, BulletOuCudaCppF32Buffer*, size_t, const char*);
int validate_i32_buffer(BulletOuCudaCppContext*, BulletOuCudaCppI32Buffer*, size_t, const char*);
extern "C" int bulletou_test_dense_l1_16(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* input, BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppF32Buffer* bias,
    BulletOuCudaCppI32Buffer* buckets, BulletOuCudaCppF32Buffer* output,
    size_t batch, size_t input_dim, size_t stacks, int optimized) {
    if (validate_buffer(ctx, input, batch*input_dim, "test L1 input") ||
        validate_buffer(ctx, weights, stacks*16*input_dim, "test L1 weights") ||
        validate_buffer(ctx, bias, stacks*16, "test L1 bias") ||
        validate_i32_buffer(ctx, buckets, batch, "test L1 buckets") ||
        validate_buffer(ctx, output, batch*16, "test L1 output")) return -1;
    if (optimized) sfnn_dense_l1_16_warp<<<static_cast<unsigned>((batch+7)/8),256,0,ctx->stream>>>(
        input->ptr, weights->ptr, bias->ptr, buckets->ptr, output->ptr, batch, input_dim, stacks);
    else sfnn_dense_l1_plain_warp_kernel<<<static_cast<unsigned>((batch*16+7)/8),256,0,ctx->stream>>>(
        input->ptr, weights->ptr, bias->ptr, buckets->ptr, output->ptr, batch, input_dim, 16, stacks);
    return check_kernel_launch("test dense L1 16");
}
__global__ void test_packed_qat_ft_matches_combined(const float* combined, const int* packed, size_t words, int* mismatch) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const float4 x = reinterpret_cast<const float4*>(combined)[i];
    const unsigned a = static_cast<unsigned>(__float2int_rn(x.x * 127.0f));
    const unsigned b = static_cast<unsigned>(__float2int_rn(x.y * 127.0f));
    const unsigned c = static_cast<unsigned>(__float2int_rn(x.z * 127.0f));
    const unsigned d = static_cast<unsigned>(__float2int_rn(x.w * 127.0f));
    if (static_cast<unsigned>(packed[i]) != (a | (b << 8) | (c << 16) | (d << 24))) atomicExch(mismatch, 1);
}
extern "C" int bulletou_test_factorized_ft_half_fold(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppF32Buffer* output,
    size_t base, size_t ft, float alpha, int fused) {
    const size_t n = base * ft;
    if (!ctx || validate_buffer(ctx, weights, (base + SFNN_HALFKA2_PIECE_INPUTS) * ft, "test factorized FT") ||
        validate_buffer(ctx, output, n, "test FP16 fold output")) return -1;
    __half* half = nullptr;
    float* scratch = nullptr;
    cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&half), n * sizeof(__half));
    if (status != cudaSuccess) return fail("test FP16 fold allocation", status);
    if (!fused) {
        status = cudaMalloc(reinterpret_cast<void**>(&scratch), n * sizeof(float));
        if (status != cudaSuccess) { cudaFree(half); return fail("test FP32 fold allocation", status); }
    }
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    if (fused) sfnn_fold_ft_to_half<<<blocks,256,0,ctx->stream>>>(weights->ptr, half, ft, alpha, base);
    else {
        sfnn_fold_halfka2_l0w_kernel<<<blocks,256,0,ctx->stream>>>(weights->ptr, scratch, ft, alpha, base);
        sfnn_ft_to_half<<<blocks,256,0,ctx->stream>>>(scratch, half, n);
    }
    sfnn_test_ft_from_half<<<blocks,256,0,ctx->stream>>>(half, output->ptr, n);
    const int result = check_kernel_launch("test factorized FP16 fold");
    if (scratch) cudaFree(scratch);
    cudaFree(half);
    return result;
}

extern "C" int bulletou_test_sfnn_ft_sort(
    BulletOuCudaCppContext* ctx, BulletOuCudaCppI32Buffer* stm, BulletOuCudaCppI32Buffer* nstm,
    BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppF32Buffer* bias, BulletOuCudaCppF32Buffer* a,
    BulletOuCudaCppF32Buffer* b, BulletOuCudaCppF32Buffer* combined,
    BulletOuCudaCppI32Buffer* counts, BulletOuCudaCppI32Buffer* order,
    size_t batch, size_t active, size_t input, size_t ft, int sorted) {
    if (validate_i32_buffer(ctx, stm, batch * active, "test FT stm") ||
        validate_i32_buffer(ctx, nstm, batch * active, "test FT nstm") ||
        validate_i32_buffer(ctx, counts, 46, "test FT counts") ||
        validate_i32_buffer(ctx, order, batch, "test FT order") ||
        validate_buffer(ctx, weights, input * ft, "test FT weights") ||
        validate_buffer(ctx, bias, ft, "test FT bias") ||
        validate_buffer(ctx, a, batch * ft, "test FT a") ||
        validate_buffer(ctx, b, batch * ft, "test FT b") ||
        validate_buffer(ctx, combined, batch * ft, "test FT combined")) return -1;
    if (sorted && sorted != 11) {
        if (cudaMemsetAsync(counts->ptr, 0, 46 * sizeof(int), ctx->stream) != cudaSuccess) return -1;
        const unsigned blocks = static_cast<unsigned>((batch + 255) / 256);
        sfnn_hm2_sort_count<<<blocks, 256, 0, ctx->stream>>>(stm->ptr, counts->ptr, batch, active);
        sfnn_hm2_sort_prefix<<<1, 1, 0, ctx->stream>>>(counts->ptr);
        sfnn_hm2_sort_scatter<<<blocks, 256, 0, ctx->stream>>>(stm->ptr, counts->ptr, order->ptr, batch, active);
    }
    const size_t pairs = batch * ft / 2;
    if (sorted >= 2 && sorted <= 10) {
        const bool vector_half = sorted == 5 || sorted == 7 || sorted == 9 || sorted == 10;
        const unsigned ft_blocks = static_cast<unsigned>(((vector_half ? pairs / 2 : pairs) + 255) / 256);
        __half* half_weights = nullptr;
        __half* half_activations = nullptr;
        float* rounded_weights = nullptr;
        int* fused_pack = nullptr;
        if (sorted >= 8) {
            if (ft != 1536 && ft != 2304) return fail_message("fused FT test requires width 1536 or 2304");
            const cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&fused_pack), batch * ft);
            if (status != cudaSuccess) return fail("test packed FT allocation", status);
        }
        if (sorted >= 3 && sorted != 8) {
            const cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&half_weights), input * ft * sizeof(__half));
            if (status != cudaSuccess) return fail("test half allocation", status);
            sfnn_ft_to_half<<<static_cast<unsigned>((input*ft+255)/256), 256, 0, ctx->stream>>>(weights->ptr, half_weights, input*ft);
        }
        if (sorted == 6 || sorted == 7 || sorted == 10) {
            const cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&half_activations), 2 * batch * ft * sizeof(__half));
            if (status != cudaSuccess) { cudaFree(half_weights); return fail("test half activation allocation", status); }
        }
        if (sorted == 4) {
            const cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&rounded_weights), input * ft * sizeof(float));
            if (status != cudaSuccess) { cudaFree(half_weights); return fail("test rounded allocation", status); }
            sfnn_test_ft_from_half<<<static_cast<unsigned>((input*ft+255)/256), 256, 0, ctx->stream>>>(half_weights, rounded_weights, input*ft);
        }
        if (vector_half) {
            sfnn_hm2_one_view_half2_kernel<<<ft_blocks, 256, 0, ctx->stream>>>(stm->ptr, half_weights, bias->ptr,
                a->ptr, combined->ptr, batch, active, input, ft, order->ptr, 0, half_activations, fused_pack);
        } else if (sorted == 3 || sorted == 6) {
            sfnn_hm2_one_view_half_kernel<<<ft_blocks, 256, 0, ctx->stream>>>(stm->ptr, half_weights, bias->ptr,
                a->ptr, combined->ptr, batch, active, input, ft, order->ptr, 0, half_activations);
        } else sfnn_hm2_one_view_kernel<<<ft_blocks, 256, 0, ctx->stream>>>(stm->ptr, rounded_weights ? rounded_weights : weights->ptr, bias->ptr,
            a->ptr, combined->ptr, batch, active, input, ft, order->ptr, 0, fused_pack);
        if (cudaMemsetAsync(counts->ptr, 0, 46 * sizeof(int), ctx->stream) != cudaSuccess) return -1;
        const unsigned sort_blocks = static_cast<unsigned>((batch + 255) / 256);
        sfnn_hm2_sort_count<<<sort_blocks, 256, 0, ctx->stream>>>(nstm->ptr, counts->ptr, batch, active);
        sfnn_hm2_sort_prefix<<<1, 1, 0, ctx->stream>>>(counts->ptr);
        sfnn_hm2_sort_scatter<<<sort_blocks, 256, 0, ctx->stream>>>(nstm->ptr, counts->ptr, order->ptr, batch, active);
        if (vector_half) sfnn_hm2_one_view_half2_kernel<<<ft_blocks, 256, 0, ctx->stream>>>(nstm->ptr, half_weights, bias->ptr,
            b->ptr, combined->ptr, batch, active, input, ft, order->ptr, 1, half_activations ? half_activations + batch * ft : nullptr, fused_pack);
        else if (sorted == 3 || sorted == 6) sfnn_hm2_one_view_half_kernel<<<ft_blocks, 256, 0, ctx->stream>>>(nstm->ptr, half_weights, bias->ptr,
            b->ptr, combined->ptr, batch, active, input, ft, order->ptr, 1, half_activations ? half_activations + batch * ft : nullptr);
        else sfnn_hm2_one_view_kernel<<<ft_blocks, 256, 0, ctx->stream>>>(nstm->ptr, rounded_weights ? rounded_weights : weights->ptr, bias->ptr,
            b->ptr, combined->ptr, batch, active, input, ft, order->ptr, 1, fused_pack);
        if (half_activations) {
            const unsigned blocks = static_cast<unsigned>((batch*ft+255)/256);
            sfnn_test_ft_from_half<<<blocks,256,0,ctx->stream>>>(half_activations, a->ptr, batch*ft);
            sfnn_test_ft_from_half<<<blocks,256,0,ctx->stream>>>(half_activations + batch*ft, b->ptr, batch*ft);
        }
        int result = check_kernel_launch("test FT separate perspectives");
        if (fused_pack && result == 0) {
            cudaMemsetAsync(counts->ptr, 0, sizeof(int), ctx->stream);
            const size_t words = batch * ft / 4;
            test_packed_qat_ft_matches_combined<<<static_cast<unsigned>((words + 255) / 256), 256, 0, ctx->stream>>>(
                combined->ptr, fused_pack, words, counts->ptr);
            int mismatch = 0;
            cudaError_t status = cudaMemcpyAsync(&mismatch, counts->ptr, sizeof(int), cudaMemcpyDeviceToHost, ctx->stream);
            if (status == cudaSuccess) status = cudaStreamSynchronize(ctx->stream);
            if (status != cudaSuccess) result = fail("test packed QAT FT", status);
            else if (mismatch) result = fail_message("fused FT packed bytes differ from activations");
        }
        if (fused_pack != nullptr) cudaFree(fused_pack);
        if (half_activations != nullptr) cudaFree(half_activations);
        if (rounded_weights != nullptr) cudaFree(rounded_weights);
        if (half_weights != nullptr) cudaFree(half_weights);
        return result;
    }
    int* packed = nullptr;
    if (sorted == 11) {
        if (ft % 8 != 0) return fail_message("fused paired FT test requires width divisible by 8");
        const cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&packed), batch * ft);
        if (status != cudaSuccess) return fail("test paired FT packed allocation", status);
    }
    sfnn_sparse_l0_pairwise_concat_kernel<<<static_cast<unsigned>((pairs + 255) / 256), 256, 0, ctx->stream>>>(
        stm->ptr, nstm->ptr, weights->ptr, bias->ptr, a->ptr, b->ptr, combined->ptr,
        batch, active, input, ft, 1.0f, false, packed);
    int result = check_kernel_launch("test paired FT");
    if (packed && result == 0) {
        cudaMemsetAsync(counts->ptr, 0, sizeof(int), ctx->stream);
        const size_t words = batch * ft / 4;
        test_packed_qat_ft_matches_combined<<<static_cast<unsigned>((words + 255) / 256), 256, 0, ctx->stream>>>(
            combined->ptr, packed, words, counts->ptr);
        int mismatch = 0;
        cudaError_t status = cudaMemcpyAsync(&mismatch, counts->ptr, sizeof(int), cudaMemcpyDeviceToHost, ctx->stream);
        if (status == cudaSuccess) status = cudaStreamSynchronize(ctx->stream);
        if (status != cudaSuccess) result = fail("test paired FT packed output", status);
        else if (mismatch) result = fail_message("paired FT packed bytes differ from activations");
    }
    if (packed) cudaFree(packed);
    return result;
}
extern "C" int bulletou_test_sfnn_ft_gather(
    BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* pre,
    BulletOuCudaCppI32Buffer* positions, BulletOuCudaCppI32Buffer* offsets,
    BulletOuCudaCppF32Buffer* gradients, size_t features, size_t ft, int tiled, int add) {
    if (validate_buffer(ctx, pre, 1, "test FT pre") ||
        validate_i32_buffer(ctx, positions, 1, "test FT positions") ||
        validate_i32_buffer(ctx, offsets, features + 1, "test FT offsets") ||
        validate_buffer(ctx, gradients, features * ft, "test FT gradients")) return -1;
    dim3 block = tiled ? dim3(64, 4) : dim3(128, 1);
    dim3 grid(static_cast<unsigned>((features + block.y - 1) / block.y),
        static_cast<unsigned>((ft + block.x - 1) / block.x));
    sfnn_inverse_gather_l0w_gradients_kernel<<<grid, block, 0, ctx->stream>>>(
        pre->ptr, positions->ptr, offsets->ptr, gradients->ptr, features, ft, add, tiled != 0);
    return check_kernel_launch("test FT gather");
}

__global__ void sfnn_half_grad_gather(const __half* pre, const int* positions, const int* offsets,
    float* gradients, size_t features, size_t ft, float inv_scale) {
    const size_t feature = static_cast<size_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    const size_t row = static_cast<size_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (feature >= features || row >= ft) return;
    const size_t start = static_cast<size_t>(offsets[feature]);
    const size_t end = static_cast<size_t>(offsets[feature + 1]);
    if (start == end) return;
    float sums[4] = {0, 0, 0, 0};
    size_t i = start;
    for (; i + 3 < end; i += 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) sums[j] += __half2float(pre[static_cast<size_t>(positions[i+j]) * ft + row]);
    }
    for (; i < end; ++i) sums[0] += __half2float(pre[static_cast<size_t>(positions[i]) * ft + row]);
    gradients[feature * ft + row] += ((sums[0] + sums[1]) + (sums[2] + sums[3])) * inv_scale;
}

// Gather adjacent FT channels together without changing their reduction order.
__global__ void sfnn_half_grad_gather2(const __half* pre, const int* positions, const int* offsets,
    float* gradients, size_t features, size_t ft, float inv_scale) {
    const size_t feature = static_cast<size_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    const size_t pair = static_cast<size_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    const size_t row = pair * 2;
    if (feature >= features || row + 1 >= ft) return;
    const size_t start = static_cast<size_t>(offsets[feature]);
    const size_t end = static_cast<size_t>(offsets[feature + 1]);
    if (start == end) return;
    float2 sums[4] = {{0,0}, {0,0}, {0,0}, {0,0}};
    size_t i = start;
    for (; i + 3 < end; i += 4) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const size_t index = static_cast<size_t>(positions[i+j]) * ft + row;
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(pre + index));
            sums[j].x += v.x; sums[j].y += v.y;
        }
    }
    for (; i < end; ++i) {
        const size_t index = static_cast<size_t>(positions[i]) * ft + row;
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(pre + index));
        sums[0].x += v.x; sums[0].y += v.y;
    }
    float2* out = reinterpret_cast<float2*>(gradients + feature * ft + row);
    float2 old = *out;
    old.x += ((sums[0].x + sums[1].x) + (sums[2].x + sums[3].x)) * inv_scale;
    old.y += ((sums[0].y + sums[1].y) + (sums[2].y + sums[3].y)) * inv_scale;
    *out = old;
}

__global__ void sfnn_test_half_grad_convert(const float* src, __half* out, size_t n, float scale) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = sfnn_scaled_half_gradient(src[i], scale);
}

__global__ void sfnn_test_half_grad_decode(const __half* src, float* out, size_t n, float inv_scale) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(src[i]) * inv_scale;
}

extern "C" int bulletou_test_sfnn_half_grad_gather(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* pre, BulletOuCudaCppI32Buffer* positions,
    BulletOuCudaCppI32Buffer* offsets, BulletOuCudaCppF32Buffer* out,
    size_t batch, size_t features, size_t ft, size_t occurrences, int vector_width) {
    if (!ctx || validate_buffer(ctx, pre, batch*ft, "test pre") ||
        validate_i32_buffer(ctx, positions, occurrences, "test positions") ||
        validate_i32_buffer(ctx, offsets, features+1, "test offsets") ||
        validate_buffer(ctx, out, features*ft, "test out")) return -1;
    __half* half = nullptr;
    cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&half), batch*ft*sizeof(__half));
    if (status != cudaSuccess) return fail("test FT half gather allocation", status);
    const unsigned blocks = static_cast<unsigned>((batch*ft+255)/256);
    sfnn_test_half_grad_convert<<<blocks,256,0,ctx->stream>>>(pre->ptr, half, batch*ft, 1.0f);
    dim3 block(64,4);
    if (vector_width == 2 && ft % 2 == 0) {
        dim3 grid(static_cast<unsigned>((features+3)/4), static_cast<unsigned>((ft+127)/128));
        sfnn_half_grad_gather2<<<grid,block,0,ctx->stream>>>(half, positions->ptr, offsets->ptr,
            out->ptr, features, ft, 1.0f);
    } else {
        dim3 grid(static_cast<unsigned>((features+3)/4), static_cast<unsigned>((ft+63)/64));
        sfnn_half_grad_gather<<<grid,block,0,ctx->stream>>>(half, positions->ptr, offsets->ptr,
            out->ptr, features, ft, 1.0f);
    }
    const int result = check_kernel_launch("test FT half gather");
    cudaFree(half);
    return result;
}

extern "C" int bulletou_test_sfnn_half_grad(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* stm, BulletOuCudaCppF32Buffer* nstm, BulletOuCudaCppF32Buffer* combined,
    BulletOuCudaCppF32Buffer* out_stm, BulletOuCudaCppF32Buffer* out_nstm, BulletOuCudaCppF32Buffer* bias_grad,
    size_t batch, size_t ft, int fused) {
    const size_t n = batch * ft;
    if (validate_buffer(ctx, stm, n, "test stm") || validate_buffer(ctx, nstm, n, "test nstm") ||
        validate_buffer(ctx, combined, n, "test combined") || validate_buffer(ctx, out_stm, n, "test out stm") ||
        validate_buffer(ctx, out_nstm, n, "test out nstm") || validate_buffer(ctx, bias_grad, ft, "test bias grad")) return -1;
    __half* half = nullptr;
    cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&half), 2*n*sizeof(__half));
    if (status != cudaSuccess) return fail("test FT grad allocation", status);
    if (fused && !ctx->sfnn_ft_half_grad_clipped) {
        status = cudaMalloc(reinterpret_cast<void**>(&ctx->sfnn_ft_half_grad_clipped), 2 * sizeof(unsigned long long));
        if (status != cudaSuccess) { cudaFree(half); return fail("test FT grad counter allocation", status); }
        status = cudaMemsetAsync(ctx->sfnn_ft_half_grad_clipped, 0, 2 * sizeof(unsigned long long), ctx->stream);
        if (status != cudaSuccess) { cudaFree(half); return fail("test FT grad counter initialization", status); }
    }
    const float scale = 16384.0f * static_cast<float>(batch);
    __half* half_activations = nullptr;
    float* float_activations = nullptr;
    const unsigned convert_blocks = static_cast<unsigned>((n+255)/256);
    if (fused >= 2) {
        status = cudaMalloc(reinterpret_cast<void**>(&half_activations), 2*n*sizeof(__half));
        if (status != cudaSuccess) { cudaFree(half); return fail("test FT activation allocation", status); }
        sfnn_test_half_grad_convert<<<convert_blocks,256,0,ctx->stream>>>(stm->ptr, half_activations, n, 1.0f);
        sfnn_test_half_grad_convert<<<convert_blocks,256,0,ctx->stream>>>(nstm->ptr, half_activations+n, n, 1.0f);
        if (fused == 3) {
            status = cudaMalloc(reinterpret_cast<void**>(&float_activations), 2*n*sizeof(float));
            if (status != cudaSuccess) { cudaFree(half_activations); cudaFree(half); return fail("test FT float activation allocation", status); }
            sfnn_test_half_grad_decode<<<convert_blocks,256,0,ctx->stream>>>(half_activations, float_activations, n, 1.0f);
            sfnn_test_half_grad_decode<<<convert_blocks,256,0,ctx->stream>>>(half_activations+n, float_activations+n, n, 1.0f);
        }
    }
    const unsigned blocks = static_cast<unsigned>((batch*ft/2+255)/256);
    sfnn_pairwise_l0_pregrad_kernel<<<blocks,256,0,ctx->stream>>>(float_activations ? float_activations : stm->ptr,
        float_activations ? float_activations+n : nstm->ptr, combined->ptr,
        out_stm->ptr, out_nstm->ptr, bias_grad->ptr, batch, ft, FtSaturationConfig{}, false,
        fused ? half : nullptr, fused ? half+n : nullptr, scale,
        fused ? ctx->sfnn_ft_half_grad_clipped : nullptr,
        fused == 2 ? half_activations : nullptr, fused == 2 ? half_activations+n : nullptr);
    if (!fused) {
        sfnn_test_half_grad_convert<<<convert_blocks,256,0,ctx->stream>>>(out_stm->ptr, half, n, scale);
        sfnn_test_half_grad_convert<<<convert_blocks,256,0,ctx->stream>>>(out_nstm->ptr, half+n, n, scale);
    }
    sfnn_test_half_grad_decode<<<convert_blocks,256,0,ctx->stream>>>(half, out_stm->ptr, n, 1.0f/scale);
    sfnn_test_half_grad_decode<<<convert_blocks,256,0,ctx->stream>>>(half+n, out_nstm->ptr, n, 1.0f/scale);
    const int result = check_kernel_launch("test FT half grad");
    if (float_activations) cudaFree(float_activations);
    if (half_activations) cudaFree(half_activations);
    cudaFree(half);
    return result;
}

// Ka2 has very few feature rows and long occurrence lists. Divide each list
// among eight warps instead of serialising it in one thread per FT channel.
// One block owns the complete feature/channel tile, so accumulation across
// views and microbatches needs neither global atomics nor extra VRAM scratch.
__global__ void sfnn_ka2_gather_l0w_gradients_kernel(
    const float* pre_gradients, const int* positions, const int* offsets,
    float* gradients, size_t ft_size, int add_to_existing) {
    constexpr unsigned lanes = 32, groups = 8;
    const size_t feature = blockIdx.x;
    const unsigned lane = threadIdx.x % lanes, group = threadIdx.x / lanes;
    const size_t row = blockIdx.y * lanes + lane;
    const int begin = offsets[feature], end = offsets[feature + 1];
    __shared__ float sums[groups][lanes];
    float sum = 0.0f;
    if (row < ft_size) {
        for (int i = begin + group; i < end; i += groups) {
            sum += pre_gradients[static_cast<size_t>(positions[i]) * ft_size + row];
        }
    }
    sums[group][lane] = sum;
    __syncthreads();
    if (group == 0 && row < ft_size) {
        float total = 0.0f;
        #pragma unroll
        for (unsigned g = 0; g < groups; ++g) total += sums[g][lane];
        const size_t idx = feature * ft_size + row;
        if (add_to_existing) gradients[idx] += total;
        else gradients[idx] = total;
    }
}

__global__ void sfnn_reduce_halfka2_virtual_l0w_gradients_kernel(
    float* l0w_gradients,
    size_t ft_size, float ft_factorizer_alpha, size_t base) {
    size_t piece = blockIdx.x;
    size_t row = blockIdx.y * blockDim.x + threadIdx.x;
    if (piece >= SFNN_HALFKA2_PIECE_INPUTS || row >= ft_size) {
        return;
    }

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;
    size_t feature = piece;
    const size_t stride = SFNN_HALFKA2_PIECE_INPUTS;
    const size_t factorized_end = sfnn_cyf_extra_base(base) ? SFNN_HALFKA_HM2_BASE_INPUT_SIZE : base;
    const size_t unroll_end = factorized_end >= piece + 3 * stride
        ? factorized_end - 3 * stride
        : piece;
    while (feature < unroll_end) {
        sum0 += l0w_gradients[feature * ft_size + row];
        sum1 += l0w_gradients[(feature + stride) * ft_size + row];
        sum2 += l0w_gradients[(feature + 2 * stride) * ft_size + row];
        sum3 += l0w_gradients[(feature + 3 * stride) * ft_size + row];
        feature += 4 * stride;
    }
    while (feature < factorized_end) {
        sum0 += l0w_gradients[feature * ft_size + row];
        feature += stride;
    }
    float sum = (sum0 + sum1) + (sum2 + sum3);
    size_t virtual_feature = base + piece;
    l0w_gradients[virtual_feature * ft_size + row] = ft_factorizer_alpha * sum;
}

__device__ void sfnn_atomic_add_l0w_gradient(float* gradients, size_t feature, size_t input_size, size_t rows, size_t row, float value, float ft_factorizer_alpha) {
    size_t weight_idx = feature * rows + row;
    atomicAdd(&gradients[weight_idx], value);
    size_t virtual_feature = 0;
    if (sfnn_factorized_virtual_feature(feature, input_size, &virtual_feature)) {
        atomicAdd(&gradients[virtual_feature * rows + row], ft_factorizer_alpha * value);
    }
}

__global__ void sfnn_l0_sparse_backward_kernel(
    const int* stm_indices,
    const int* nstm_indices,
    const float* stm_activations,
    const float* nstm_activations,
    const float* stm_output_gradients,
    const float* nstm_output_gradients,
    float* stm_pre_gradients,
    float* nstm_pre_gradients,
    float* l0w_gradients,
    float* l0b_gradients,
    size_t batch,
    size_t max_active,
    size_t input_size,
    size_t ft_size, float ft_factorizer_alpha) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t l0_len = batch * ft_size;
    if (tid >= l0_len) {
        return;
    }

    size_t row = tid % ft_size;
    size_t sample = tid / ft_size;
    size_t sparse_base = sample * max_active;
    float stm_grad = crelu_pre_gradient_from_value(stm_activations[tid], stm_output_gradients[tid]);
    float nstm_grad = crelu_pre_gradient_from_value(nstm_activations[tid], nstm_output_gradients[tid]);
    stm_pre_gradients[tid] = stm_grad;
    nstm_pre_gradients[tid] = nstm_grad;

    if (stm_grad != 0.0f || nstm_grad != 0.0f) {
        atomicAdd(&l0b_gradients[row], stm_grad + nstm_grad);
    } else {
        return;
    }

    for (size_t slot = 0; slot < max_active; ++slot) {
        int stm_feature = stm_indices[sparse_base + slot];
        if (stm_grad != 0.0f && stm_feature >= 0 && static_cast<size_t>(stm_feature) < input_size) {
            sfnn_atomic_add_l0w_gradient(l0w_gradients, static_cast<size_t>(stm_feature), input_size, ft_size, row, stm_grad, ft_factorizer_alpha);
        }

        int nstm_feature = nstm_indices[sparse_base + slot];
        if (nstm_grad != 0.0f && nstm_feature >= 0 && static_cast<size_t>(nstm_feature) < input_size) {
            sfnn_atomic_add_l0w_gradient(
                l0w_gradients, static_cast<size_t>(nstm_feature), input_size, ft_size, row, nstm_grad, ft_factorizer_alpha);
        }
    }
}

__global__ void dense_output_backward_kernel(
    const float* inputs,
    const float* output_gradients,
    const float* weights,
    float* input_gradients,
    float* weight_gradients,
    float* bias_gradient,
    size_t batch,
    size_t input_len) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t input_gradient_len = batch * input_len;

    if (tid < input_gradient_len) {
        size_t sample = tid / input_len;
        size_t row = tid - sample * input_len;
        input_gradients[tid] = output_gradients[sample] * weights[row];
    }

    if (tid < input_len) {
        float sum = 0.0f;
        for (size_t sample = 0; sample < batch; ++sample) {
            sum += output_gradients[sample] * inputs[sample * input_len + tid];
        }
        weight_gradients[tid] = sum;
    }

    if (tid == 0) {
        float sum = 0.0f;
        for (size_t sample = 0; sample < batch; ++sample) {
            sum += output_gradients[sample];
        }
        bias_gradient[0] = sum;
    }
}

__global__ void dense_crelu_backward_kernel(
    const float* inputs,
    const float* activations,
    const float* output_gradients,
    const float* weights,
    float* input_gradients,
    float* weight_gradients,
    float* bias_gradients,
    size_t batch,
    size_t input_dim,
    size_t output_dim) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t input_gradient_len = batch * input_dim;
    size_t weight_len = input_dim * output_dim;

    if (tid < input_gradient_len) {
        size_t sample = tid / input_dim;
        size_t in_col = tid - sample * input_dim;
        float sum = 0.0f;
        for (size_t out_col = 0; out_col < output_dim; ++out_col) {
            size_t out_idx = sample * output_dim + out_col;
            float grad = crelu_pre_gradient_from_value(activations[out_idx], output_gradients[out_idx]);
            sum += grad * weights[in_col * output_dim + out_col];
        }
        input_gradients[tid] = sum;
    }

    if (tid < weight_len) {
        size_t in_col = tid / output_dim;
        size_t out_col = tid - in_col * output_dim;
        float sum = 0.0f;
        for (size_t sample = 0; sample < batch; ++sample) {
            size_t out_idx = sample * output_dim + out_col;
            float grad = crelu_pre_gradient_from_value(activations[out_idx], output_gradients[out_idx]);
            sum += grad * inputs[sample * input_dim + in_col];
        }
        weight_gradients[tid] = sum;
    }

    if (tid < output_dim) {
        float sum = 0.0f;
        for (size_t sample = 0; sample < batch; ++sample) {
            size_t out_idx = sample * output_dim + tid;
            sum += crelu_pre_gradient_from_value(activations[out_idx], output_gradients[out_idx]);
        }
        bias_gradients[tid] = sum;
    }
}

__global__ void dense_crelu_pre_gradient_kernel(
    const float* activations,
    float* gradients,
    size_t batch,
    size_t output_dim) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t len = batch * output_dim;
    if (tid >= len) {
        return;
    }
    gradients[tid] = crelu_pre_gradient_from_value(activations[tid], gradients[tid]);
}

__global__ void dense_bias_sum_kernel(
    const float* gradients,
    float* bias_gradients,
    size_t batch,
    size_t output_dim) {
    constexpr int threads = 256;
    __shared__ float partial[threads];

    size_t out_col = blockIdx.x;
    size_t tid = threadIdx.x;
    float sum = 0.0f;
    for (size_t sample = tid; sample < batch; sample += threads) {
        sum += gradients[sample * output_dim + out_col];
    }
    partial[tid] = sum;
    __syncthreads();

    for (int stride = threads / 2; stride > 0; stride >>= 1) {
        if (tid < static_cast<size_t>(stride)) {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        bias_gradients[out_col] = partial[0];
    }
}

__global__ void l0_crelu_backward_inplace_kernel(
    const float* activations,
    float* gradients,
    size_t len) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= len) {
        return;
    }
    gradients[tid] = crelu_pre_gradient_from_value(activations[tid], gradients[tid]);
}

int bn_backward_bound(BulletOuCudaCppContext*, int, float*, float*, const int*, size_t, size_t, float*);

int launch_dense_crelu_backward_gemm(
    BulletOuCudaCppContext* ctx,
    const char* label,
    const float* inputs,
    const float* activations,
    float* output_gradients,
    const float* weights,
    float* input_gradients,
    float* weight_gradients,
    float* bias_gradients,
    size_t batch,
    size_t input_dim,
    size_t output_dim, int bn_layer = -1) {
    constexpr int threads = 256;
    int blocks = 0;

    if (block_count_1d(batch * output_dim, threads, &blocks, "dense_crelu_pre_gradient_kernel") != 0) {
        return -1;
    }
    dense_crelu_pre_gradient_kernel<<<blocks, threads, 0, ctx->stream>>>(activations, output_gradients, batch, output_dim);
    if (check_kernel_launch("dense_crelu_pre_gradient_kernel launch") != 0) {
        return -1;
    }
    if (bn_layer >= 0 && ctx->bn[bn_layer].params &&
        bn_backward_bound(ctx, bn_layer, output_gradients, nullptr, nullptr, batch, output_dim, nullptr) != 0) return -1;

    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasStatus_t status = cublasSgemm(
        ctx->blas,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        static_cast<int>(input_dim),
        static_cast<int>(batch),
        static_cast<int>(output_dim),
        &alpha,
        weights,
        static_cast<int>(output_dim),
        output_gradients,
        static_cast<int>(output_dim),
        &beta,
        input_gradients,
        static_cast<int>(input_dim));
    if (status != CUBLAS_STATUS_SUCCESS) {
        return fail_blas(label, status);
    }

    status = cublasSgemm(
        ctx->blas,
        CUBLAS_OP_N,
        CUBLAS_OP_T,
        static_cast<int>(output_dim),
        static_cast<int>(input_dim),
        static_cast<int>(batch),
        &alpha,
        output_gradients,
        static_cast<int>(output_dim),
        inputs,
        static_cast<int>(input_dim),
        &beta,
        weight_gradients,
        static_cast<int>(output_dim));
    if (status != CUBLAS_STATUS_SUCCESS) {
        return fail_blas(label, status);
    }

    dense_bias_sum_kernel<<<static_cast<int>(output_dim), threads, 0, ctx->stream>>>(
        output_gradients, bias_gradients, batch, output_dim);
    if (check_kernel_launch("dense_bias_sum_kernel launch") != 0) {
        return -1;
    }

    return 0;
}

__global__ void nnue_l0_crelu_backward_kernel(
    const float* combined_gradients,
    const float* stm_activations,
    const float* nstm_activations,
    float* stm_gradients,
    float* nstm_gradients,
    size_t batch,
    size_t l1) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t combined_stride = l1 * 2;
    size_t combined_len = batch * combined_stride;
    if (tid >= combined_len) {
        return;
    }

    size_t sample = tid / combined_stride;
    size_t col = tid - sample * combined_stride;
    if (col < l1) {
        size_t perspective_idx = sample * l1 + col;
        stm_gradients[perspective_idx] =
            crelu_pre_gradient_from_value(stm_activations[perspective_idx], combined_gradients[tid]);
    } else {
        size_t row = col - l1;
        size_t perspective_idx = sample * l1 + row;
        nstm_gradients[perspective_idx] =
            crelu_pre_gradient_from_value(nstm_activations[perspective_idx], combined_gradients[tid]);
    }
}

__global__ void nnue_l0_sparse_zero_gradients_kernel(
    float* l0w_gradients,
    float* l0b_gradients,
    size_t input_size,
    size_t l1) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t weight_len = nnue_l0w_len_for_shape(input_size, l1);

    if (tid < weight_len) {
        l0w_gradients[tid] = 0.0f;
    }
    if (tid < l1) {
        l0b_gradients[tid] = 0.0f;
    }
}

__global__ void nnue_l0_sparse_backward_kernel(
    const int* stm_indices,
    const int* nstm_indices,
    const float* stm_gradients,
    const float* nstm_gradients,
    float* l0w_gradients,
    size_t batch,
    size_t max_active,
    size_t input_size,
    size_t l1) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t scatter_len = batch * max_active * l1;
    if (tid >= scatter_len) {
        return;
    }

    size_t row = tid % l1;
    size_t sparse_entry = tid / l1;
    size_t sample = sparse_entry / max_active;
    size_t slot = sparse_entry - sample * max_active;
    size_t sparse_base = sample * max_active + slot;

    int stm_feature = stm_indices[sparse_base];
    if (stm_feature >= 0 && static_cast<size_t>(stm_feature) < input_size) {
        size_t base_feature = 0;
        size_t virtual_feature = 0;
        float value = stm_gradients[sample * l1 + row];
        if (value != 0.0f) {
            if (nnue_halfkp_factorized_feature(
                    static_cast<size_t>(stm_feature), input_size, &base_feature, &virtual_feature)) {
                atomicAdd(&l0w_gradients[base_feature * l1 + row], value);
                atomicAdd(&l0w_gradients[virtual_feature * l1 + row], value);
            } else {
                atomicAdd(&l0w_gradients[static_cast<size_t>(stm_feature) * l1 + row], value);
            }
        }
    }

    int nstm_feature = nstm_indices[sparse_base];
    if (nstm_feature >= 0 && static_cast<size_t>(nstm_feature) < input_size) {
        size_t base_feature = 0;
        size_t virtual_feature = 0;
        float value = nstm_gradients[sample * l1 + row];
        if (value != 0.0f) {
            if (nnue_halfkp_factorized_feature(
                    static_cast<size_t>(nstm_feature), input_size, &base_feature, &virtual_feature)) {
                atomicAdd(&l0w_gradients[base_feature * l1 + row], value);
                atomicAdd(&l0w_gradients[virtual_feature * l1 + row], value);
            } else {
                atomicAdd(&l0w_gradients[static_cast<size_t>(nstm_feature) * l1 + row], value);
            }
        }
    }
}

__global__ void nnue_l0_bias_backward_kernel(
    const float* stm_gradients,
    const float* nstm_gradients,
    float* l0b_gradients,
    size_t batch,
    size_t l1) {
    constexpr int threads = 256;
    __shared__ float partial[threads];

    size_t row = blockIdx.x;
    size_t tid = threadIdx.x;
    float sum = 0.0f;
    for (size_t sample = tid; sample < batch; sample += threads) {
        sum += stm_gradients[sample * l1 + row] + nstm_gradients[sample * l1 + row];
    }
    partial[tid] = sum;
    __syncthreads();

    for (int stride = threads / 2; stride > 0; stride >>= 1) {
        if (tid < static_cast<size_t>(stride)) {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        l0b_gradients[row] = partial[0];
    }
}

int sync_after_kernel(const char* launch_label, const char* sync_label) {
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        return fail(launch_label, status);
    }
    status = cudaDeviceSynchronize();
    if (status != cudaSuccess) {
        return fail(sync_label, status);
    }
    return 0;
}

int check_kernel_launch(const char* launch_label) {
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        return fail(launch_label, status);
    }
    return 0;
}

int validate_host_ptr(const void* ptr, size_t len, const char* name) {
    if (len != 0 && ptr == nullptr) {
        char buffer[256];
        std::snprintf(buffer, sizeof(buffer), "%s must not be null when len > 0", name);
        return fail_message(buffer);
    }
    return 0;
}

int validate_context(BulletOuCudaCppContext* ctx) {
    if (ctx == nullptr) {
        return fail_message("context must not be null");
    }
    if (ctx->stream == nullptr) {
        return fail_message("context stream must not be null");
    }
    return 0;
}

int validate_buffer(BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* buffer, size_t len, const char* name) {
    if (validate_context(ctx) != 0) {
        return -1;
    }
    if (buffer == nullptr) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s buffer must not be null", name);
        return fail_message(message);
    }
    if (buffer->ptr == nullptr && buffer->len != 0) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s device pointer must not be null", name);
        return fail_message(message);
    }
    if (buffer->device != ctx->device) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s buffer belongs to device %d, context is device %d", name, buffer->device, ctx->device);
        return fail_message(message);
    }
    if (buffer->len < len) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s buffer length %zu is smaller than requested length %zu", name, buffer->len, len);
        return fail_message(message);
    }
    return 0;
}

int validate_i32_buffer(BulletOuCudaCppContext* ctx, BulletOuCudaCppI32Buffer* buffer, size_t len, const char* name) {
    if (validate_context(ctx) != 0) {
        return -1;
    }
    if (buffer == nullptr) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s buffer must not be null", name);
        return fail_message(message);
    }
    if (buffer->ptr == nullptr && buffer->len != 0) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s device pointer must not be null", name);
        return fail_message(message);
    }
    if (buffer->device != ctx->device) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s buffer belongs to device %d, context is device %d", name, buffer->device, ctx->device);
        return fail_message(message);
    }
    if (buffer->len < len) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s buffer length %zu is smaller than requested length %zu", name, buffer->len, len);
        return fail_message(message);
    }
    return 0;
}

int validate_pinned_f32_buffer(
    BulletOuCudaCppContext* ctx,
    BulletOuCudaCppPinnedF32Buffer* buffer,
    size_t len,
    const char* name) {
    if (validate_context(ctx) != 0) {
        return -1;
    }
    if (buffer == nullptr) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s pinned buffer must not be null", name);
        return fail_message(message);
    }
    if (buffer->ptr == nullptr && buffer->len != 0) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s pinned host pointer must not be null", name);
        return fail_message(message);
    }
    if (buffer->device != ctx->device) {
        char message[256];
        std::snprintf(
            message,
            sizeof(message),
            "%s pinned buffer belongs to device %d, context is device %d",
            name,
            buffer->device,
            ctx->device);
        return fail_message(message);
    }
    if (buffer->len < len) {
        char message[256];
        std::snprintf(
            message,
            sizeof(message),
            "%s pinned buffer length %zu is smaller than requested length %zu",
            name,
            buffer->len,
            len);
        return fail_message(message);
    }
    return 0;
}

int validate_pinned_i32_buffer(
    BulletOuCudaCppContext* ctx,
    BulletOuCudaCppPinnedI32Buffer* buffer,
    size_t len,
    const char* name) {
    if (validate_context(ctx) != 0) {
        return -1;
    }
    if (buffer == nullptr) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s pinned buffer must not be null", name);
        return fail_message(message);
    }
    if (buffer->ptr == nullptr && buffer->len != 0) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s pinned host pointer must not be null", name);
        return fail_message(message);
    }
    if (buffer->device != ctx->device) {
        char message[256];
        std::snprintf(
            message,
            sizeof(message),
            "%s pinned buffer belongs to device %d, context is device %d",
            name,
            buffer->device,
            ctx->device);
        return fail_message(message);
    }
    if (buffer->len < len) {
        char message[256];
        std::snprintf(
            message,
            sizeof(message),
            "%s pinned buffer length %zu is smaller than requested length %zu",
            name,
            buffer->len,
            len);
        return fail_message(message);
    }
    return 0;
}

int set_context_device(BulletOuCudaCppContext* ctx) {
    if (validate_context(ctx) != 0) {
        return -1;
    }
    cudaError_t status = cudaSetDevice(ctx->device);
    if (status != cudaSuccess) {
        return fail("cudaSetDevice", status);
    }
    return 0;
}

int validate_event(BulletOuCudaCppContext* ctx, BulletOuCudaCppEvent* event, const char* name) {
    if (validate_context(ctx) != 0) {
        return -1;
    }
    if (event == nullptr) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s event must not be null", name);
        return fail_message(message);
    }
    if (event->event == nullptr) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s event handle must not be null", name);
        return fail_message(message);
    }
    if (event->device != ctx->device) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s event belongs to device %d, context is device %d", name, event->device, ctx->device);
        return fail_message(message);
    }
    return 0;
}

int validate_graph(BulletOuCudaCppContext* ctx, BulletOuCudaCppGraphExec* graph, const char* name) {
    if (validate_context(ctx) != 0) {
        return -1;
    }
    if (graph == nullptr) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s graph must not be null", name);
        return fail_message(message);
    }
    if (graph->exec == nullptr) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s graph exec handle must not be null", name);
        return fail_message(message);
    }
    if (graph->device != ctx->device) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s graph belongs to device %d, context is device %d", name, graph->device, ctx->device);
        return fail_message(message);
    }
    return 0;
}

int block_count_1d(size_t len, int threads, int* blocks, const char* label) {
    if (len == 0) {
        *blocks = 0;
        return 0;
    }
    size_t computed = (len + static_cast<size_t>(threads) - 1) / static_cast<size_t>(threads);
    if (computed > static_cast<size_t>(INT_MAX)) {
        char message[256];
        std::snprintf(message, sizeof(message), "%s launch grid too large: %zu blocks", label, computed);
        return fail_message(message);
    }
    *blocks = static_cast<int>(computed);
    return 0;
}

__global__ void test_delay_kernel(unsigned long long ticks) {
    const unsigned long long start = clock64();
    while (clock64() - start < ticks) {}
}

extern "C" int bulletou_test_stream_delay(BulletOuCudaCppContext* ctx) {
    if (!ctx || set_context_device(ctx)) return -1;
    test_delay_kernel<<<1, 1, 0, ctx->stream>>>(150000000ULL);
    return check_kernel_launch("test stream delay");
}

// Test the production-width fold with a smaller number of buckets.
extern "C" int bulletou_test_l1_bucket_fold(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* w, BulletOuCudaCppF32Buffer* shared, BulletOuCudaCppF32Buffer* axis,
    BulletOuCudaCppF32Buffer* gates, BulletOuCudaCppF32Buffer* confidence,
    BulletOuCudaCppF32Buffer* out, BulletOuCudaCppI32Buffer* packed, int fast) {
    constexpr size_t width = 2304, outputs = 16, stacks = 36, king_dim = 3, axes = 46;
    const size_t cells = width * outputs;
    if (validate_buffer(ctx, w, stacks*cells, "test fold weights") ||
        validate_buffer(ctx, shared, cells, "test fold shared") ||
        validate_buffer(ctx, axis, axes*cells, "test fold axes") ||
        validate_buffer(ctx, gates, stacks, "test fold gates") ||
        validate_buffer(ctx, confidence, axes, "test fold confidence") ||
        validate_buffer(ctx, out, stacks*cells, "test fold output") ||
        (packed && validate_i32_buffer(ctx, packed, stacks*cells/4, "test fold packed")) || set_context_device(ctx)) return -1;
    constexpr int threads = 256;
    if (fast == 2) {
        const dim3 grid(static_cast<unsigned>((width / 32) * (outputs / 8)), stacks);
        sfnn_fold_l1_tiled_kernel<<<grid,threads,0,ctx->stream>>>(w->ptr,shared->ptr,axis->ptr,out->ptr,
            width,outputs,stacks,king_dim,0,1,1,1,0,1,0,1,0,
            0.7f,0.6f,0.8f,0.9f,0.4f,gates->ptr,confidence->ptr,true,packed ? packed->ptr : nullptr);
    } else if (fast) {
        const dim3 grid(static_cast<unsigned>(outputs * ((width + threads - 1) / threads)), stacks);
        sfnn_fold_l1_by_bucket_kernel<<<grid,threads,0,ctx->stream>>>(w->ptr,shared->ptr,axis->ptr,out->ptr,
            width,outputs,stacks,king_dim,0,1,1,1,0,1,0,1,0,
            0.7f,0.6f,0.8f,0.9f,0.4f,gates->ptr,confidence->ptr,true,packed ? packed->ptr : nullptr);
    } else {
        const size_t len = stacks*cells;
        sfnn_build_quantized_proxy_stacked_weights_kernel<<<static_cast<unsigned>((len+threads-1)/threads),threads,0,ctx->stream>>>(
            w->ptr,shared->ptr,axis->ptr,out->ptr,width,outputs,stacks,king_dim,0,1,1,1,1,0,1,0,1,0,
            0.7f,0.6f,0.8f,0.9f,0.4f,gates->ptr,confidence->ptr,64.0f,{},false,1,0,0,true,true);
    }
    return check_kernel_launch("test L1 bucket fold");
}

constexpr size_t SFNN_BACKWARD_PROFILE_MS_LEN = 7;

struct SfnnBackwardProfileEvents {
    bool enabled = false;
    float* out_ms = nullptr;
    cudaEvent_t events[7] = {};

    ~SfnnBackwardProfileEvents() {
        for (cudaEvent_t event : events) {
            if (event != nullptr) {
                cudaEventDestroy(event);
            }
        }
    }

    int init(BulletOuCudaCppContext* ctx, float* out, size_t out_len) {
        if (out == nullptr) {
            return 0;
        }
        if (out_len < SFNN_BACKWARD_PROFILE_MS_LEN) {
            return fail_message("SFNN backward profile output must have at least 7 floats");
        }
        enabled = true;
        out_ms = out;
        for (size_t i = 0; i < SFNN_BACKWARD_PROFILE_MS_LEN; ++i) {
            out_ms[i] = 0.0f;
        }
        for (size_t i = 0; i < 7; ++i) {
            cudaError_t status = cudaEventCreate(&events[i]);
            if (status != cudaSuccess) {
                return fail("cudaEventCreate SFNN backward profile", status);
            }
        }
        return record(0, ctx, "SFNN backward profile start");
    }

    int record(size_t idx, BulletOuCudaCppContext* ctx, const char* label) {
        if (!enabled) {
            return 0;
        }
        cudaError_t status = cudaEventRecord(events[idx], ctx->stream);
        if (status != cudaSuccess) {
            return fail(label, status);
        }
        return 0;
    }

    int finish() {
        if (!enabled) {
            return 0;
        }
        cudaError_t status = cudaEventSynchronize(events[6]);
        if (status != cudaSuccess) {
            return fail("cudaEventSynchronize SFNN backward profile", status);
        }
        const size_t ranges[SFNN_BACKWARD_PROFILE_MS_LEN][2] = {
            {0, 1}, // zero parameter gradients
            {1, 2}, // L3 backward
            {2, 3}, // L2 backward
            {3, 4}, // L2-input backward
            {4, 5}, // L1 backward
            {5, 6}, // pairwise/L0 backward
            {0, 6}, // total backward
        };
        for (size_t i = 0; i < SFNN_BACKWARD_PROFILE_MS_LEN; ++i) {
            status = cudaEventElapsedTime(&out_ms[i], events[ranges[i][0]], events[ranges[i][1]]);
            if (status != cudaSuccess) {
                return fail("cudaEventElapsedTime SFNN backward profile", status);
            }
        }
        return 0;
    }
};

int validate_nnue_shape(size_t input_size, size_t l1, size_t l2, size_t l3, size_t batch, size_t max_active) {
    if (input_size == 0 || l1 == 0 || l2 == 0 || l3 == 0) {
        return fail_message("NNUE shape dimensions must be greater than zero");
    }
    if (batch == 0) {
        return fail_message("NNUE batch size must be greater than zero");
    }
    if (max_active == 0) {
        return fail_message("NNUE max_active must be greater than zero");
    }
    return 0;
}

int validate_sfnn_shape(
    size_t input_size,
    size_t ft_size,
    size_t l1_hidden,
    int l1_skip,
    size_t l2_size,
    size_t num_stacks,
    size_t l1_group_count,
    size_t l1_common_size,
    size_t l1_shard_size,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    size_t batch,
    size_t max_active) {
    if (input_size == 0 || ft_size == 0 || l1_hidden == 0 || l2_size == 0 || num_stacks == 0 || l1_group_count == 0) {
        return fail_message("SFNN shape dimensions must be greater than zero");
    }
    if ((ft_size % 2) != 0) {
        return fail_message("SFNN ft_size must be even");
    }
    const size_t l1_out = sfnn_l1_out_for_shape(l1_hidden, l1_skip);
    const bool common_shard_l1 = sfnn_is_common_shard_l1_shape(l1_common_size, l1_shard_size);
    if (common_shard_l1 &&
        (l1_shard_size == 0 || l1_group_count <= 1 ||
            l1_common_size + l1_shard_size * l1_group_count != ft_size ||
            (l1_out % l1_group_count) != 0 ||
            (l1_common_size % 64) != 0 || (l1_shard_size % 64) != 0)) {
        return fail_message("SFNN common+shard L1 requires common + shard * group == ft_size, fc0 output count divisible by group, shard > 0, and common/shard multiples of 64");
    }
    if (!common_shard_l1 && sfnn_is_grouped_l1_shape(l1_group_count) && (ft_size % l1_group_count != 0 || (l1_out % l1_group_count) != 0)) {
        return fail_message("SFNN grouped L1 requires ft_size and fc0 output count to be divisible by l1_group_count");
    }
    if (factorizer_king_axis_dim != 0 && factorizer_king_axis_dim > SIZE_MAX / factorizer_king_axis_dim) {
        return fail_message("SFNN king axis bucket count overflow");
    }
    if (factorizer_hand_axis_dim != 0 && factorizer_hand_axis_dim > SIZE_MAX / factorizer_hand_axis_dim) {
        return fail_message("SFNN hand axis bucket count overflow");
    }
    const size_t king_bucket_count =
        factorizer_king_axis_dim == 0 ? 1 : factorizer_king_axis_dim * factorizer_king_axis_dim;
    const size_t hand_bucket_count =
        factorizer_hand_axis_dim == 0 ? 1 : factorizer_hand_axis_dim * factorizer_hand_axis_dim;
    if (king_bucket_count != 0 && hand_bucket_count > SIZE_MAX / king_bucket_count) {
        return fail_message("SFNN factorizer bucket count overflow");
    }
    const size_t expected_stacks = king_bucket_count * hand_bucket_count;
    if ((factorizer_king_axis_dim != 0 || factorizer_hand_axis_dim != 0) && (num_stacks % expected_stacks) != 0) {
        return fail_message("SFNN factorizer axis dimensions do not divide num_stacks");
    }
    if (batch == 0) {
        return fail_message("SFNN batch size must be greater than zero");
    }
    if (max_active == 0) {
        return fail_message("SFNN max_active must be greater than zero");
    }
    return 0;
}

int launch_dense_forward_gemm_raw(
    BulletOuCudaCppContext* ctx,
    const char* label,
    const float* inputs,
    const float* weights,
    float* output,
    size_t batch,
    size_t input_dim,
    size_t output_dim,
    float beta) {
    const float alpha = 1.0f;
    cublasStatus_t status = cublasSgemm(
        ctx->blas,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        static_cast<int>(output_dim),
        static_cast<int>(batch),
        static_cast<int>(input_dim),
        &alpha,
        weights,
        static_cast<int>(output_dim),
        inputs,
        static_cast<int>(input_dim),
        &beta,
        output,
        static_cast<int>(output_dim));
    if (status != CUBLAS_STATUS_SUCCESS) {
        return fail_blas(label, status);
    }
    return 0;
}

int launch_dense_forward_gemm(
    BulletOuCudaCppContext* ctx,
    const char* label,
    const float* inputs,
    const float* weights,
    const float* bias,
    float* output,
    size_t batch,
    size_t input_dim,
    size_t output_dim,
    int apply_crelu) {
    if (launch_dense_forward_gemm_raw(
            ctx,
            label,
            inputs,
            weights,
            output,
            batch,
            input_dim,
            output_dim,
            0.0f) != 0) {
        return -1;
    }

    constexpr int threads = 256;
    int blocks = 0;
    if (block_count_1d(batch * output_dim, threads, &blocks, "dense_add_bias_kernel") != 0) {
        return -1;
    }
    dense_add_bias_kernel<<<blocks, threads, 0, ctx->stream>>>(output, bias, batch, output_dim, apply_crelu);
    if (check_kernel_launch("dense_add_bias_kernel launch") != 0) {
        return -1;
    }
    return 0;
}

#include "batch_norm.cuh"

int launch_nnue_forward_kernels(
    BulletOuCudaCppContext* ctx,
    size_t input_size,
    size_t l1,
    size_t l2,
    size_t l3,
    size_t batch,
    size_t max_active,
    const int* stm_indices,
    const int* nstm_indices,
    const float* l0w,
    const float* l0b,
    const float* l1w,
    const float* l1b,
    const float* l2w,
    const float* l2b,
    const float* outw,
    const float* outb,
    float* stm_l0,
    float* nstm_l0,
    float* combined,
    float* hidden1,
    float* hidden2,
    float* output) {
    if (validate_nnue_shape(input_size, l1, l2, l3, batch, max_active) != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }

    constexpr int threads = 256;
    int blocks = 0;

    if (block_count_1d(batch * l1, threads, &blocks, "nnue_sparse_l0_crelu_kernel") != 0) {
        return -1;
    }
    nnue_sparse_l0_crelu_kernel<<<blocks, threads, 0, ctx->stream>>>(
        stm_indices, l0w, l0b, stm_l0, batch, max_active, input_size, l1, !ctx->bn[0].params);
    if (check_kernel_launch("nnue_sparse_l0_crelu_kernel stm launch") != 0) {
        return -1;
    }
    nnue_sparse_l0_crelu_kernel<<<blocks, threads, 0, ctx->stream>>>(
        nstm_indices, l0w, l0b, nstm_l0, batch, max_active, input_size, l1, !ctx->bn[0].params);
    if (check_kernel_launch("nnue_sparse_l0_crelu_kernel nstm launch") != 0) {
        return -1;
    }
    if (ctx->bn[0].params) {
        if (bn_forward_bound(ctx, 0, stm_l0, nstm_l0, nullptr, batch, l1) != 0) return -1;
        crelu_inplace_kernel<<<blocks, threads, 0, ctx->stream>>>(stm_l0, batch * l1);
        crelu_inplace_kernel<<<blocks, threads, 0, ctx->stream>>>(nstm_l0, batch * l1);
        if (check_kernel_launch("NNUE FT BN activation") != 0) return -1;
    }

    if (block_count_1d(batch * l1 * 2, threads, &blocks, "nnue_concat_l0_kernel") != 0) {
        return -1;
    }
    nnue_concat_l0_kernel<<<blocks, threads, 0, ctx->stream>>>(stm_l0, nstm_l0, combined, batch, l1);
    if (check_kernel_launch("nnue_concat_l0_kernel launch") != 0) {
        return -1;
    }

    if (block_count_1d(batch * l2, threads, &blocks, "nnue_dense_l1_crelu_kernel") != 0) {
        return -1;
    }
    nnue_dense_crelu_kernel<<<blocks, threads, 0, ctx->stream>>>(combined, l1w, l1b, hidden1, batch, l1 * 2, l2, !ctx->bn[1].params);
    if (check_kernel_launch("nnue_dense_l1_crelu_kernel launch") != 0) {
        return -1;
    }
    if (ctx->bn[1].params) {
        if (bn_forward_bound(ctx, 1, hidden1, nullptr, nullptr, batch, l2) != 0) return -1;
        crelu_inplace_kernel<<<blocks, threads, 0, ctx->stream>>>(hidden1, batch * l2);
        if (check_kernel_launch("NNUE L1 BN activation") != 0) return -1;
    }

    if (block_count_1d(batch * l3, threads, &blocks, "nnue_dense_l2_crelu_kernel") != 0) {
        return -1;
    }
    nnue_dense_crelu_kernel<<<blocks, threads, 0, ctx->stream>>>(hidden1, l2w, l2b, hidden2, batch, l2, l3, !ctx->bn[2].params);
    if (check_kernel_launch("nnue_dense_l2_crelu_kernel launch") != 0) {
        return -1;
    }
    if (ctx->bn[2].params) {
        if (bn_forward_bound(ctx, 2, hidden2, nullptr, nullptr, batch, l3) != 0) return -1;
        crelu_inplace_kernel<<<blocks, threads, 0, ctx->stream>>>(hidden2, batch * l3);
        if (check_kernel_launch("NNUE L2 BN activation") != 0) return -1;
    }

    if (block_count_1d(batch, threads, &blocks, "nnue_dense_output_kernel") != 0) {
        return -1;
    }
    nnue_dense_output_kernel<<<blocks, threads, 0, ctx->stream>>>(hidden2, outw, outb, output, batch, l3);
    if (check_kernel_launch("nnue_dense_output_kernel launch") != 0) {
        return -1;
    }

    return 0;
}

__global__ void dense_qat_ft_lattice_reference_kernel(float* values, size_t n) {
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n) values[i]=static_cast<float>(floor(fmin(127.0,fmax(0.0,static_cast<double>(values[i])*127.0))))/127.0f;
}

__device__ __forceinline__ int dense_qat_lattice_integer(float value) {
    const float x = fminf(1.0f, fmaxf(0.0f, value));
    const float scaled = __fmul_rn(x, 127.0f);
    int integer = __float2int_rd(scaled);
    // A rounded FP32 product can land exactly on the next integer. The FMA
    // recovers the sign of the residual without a slow FP64 operation.
    if (__fmaf_rn(x, 127.0f, -static_cast<float>(integer)) < 0.0f) --integer;
    return integer;
}

__global__ void dense_qat_ft_lattice_kernel(float* values, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) values[i] = static_cast<float>(dense_qat_lattice_integer(values[i])) / 127.0f;
}

extern "C" int bulletou_test_qat_ft_lattice(BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* values,
    size_t n, int fast) {
    if (!ctx || validate_buffer(ctx, values, n, "test QAT FT lattice")) return -1;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    if (fast) dense_qat_ft_lattice_kernel<<<blocks,256,0,ctx->stream>>>(values->ptr, n);
    else dense_qat_ft_lattice_reference_kernel<<<blocks,256,0,ctx->stream>>>(values->ptr, n);
    return check_kernel_launch("test QAT FT lattice");
}

__global__ void dense_qat_lattice_pack(float* values, int* packed, size_t words) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const float4 x = reinterpret_cast<const float4*>(values)[i];
    const int a = dense_qat_lattice_integer(x.x), b = dense_qat_lattice_integer(x.y);
    const int c = dense_qat_lattice_integer(x.z), d = dense_qat_lattice_integer(x.w);
    reinterpret_cast<float4*>(values)[i] = make_float4(static_cast<float>(a)/127.0f, static_cast<float>(b)/127.0f,
        static_cast<float>(c)/127.0f, static_cast<float>(d)/127.0f);
    packed[i] = static_cast<int>(static_cast<unsigned>(a) | (static_cast<unsigned>(b) << 8) |
        (static_cast<unsigned>(c) << 16) | (static_cast<unsigned>(d) << 24));
}

__global__ void dense_qat_weights_pack(const float* weights, int* packed, size_t words) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const float4 w = reinterpret_cast<const float4*>(weights)[i];
    const unsigned a = static_cast<unsigned>(__float2int_rn(w.x * 64.0f)) & 255u;
    const unsigned b = static_cast<unsigned>(__float2int_rn(w.y * 64.0f)) & 255u;
    const unsigned c = static_cast<unsigned>(__float2int_rn(w.z * 64.0f)) & 255u;
    const unsigned d = static_cast<unsigned>(__float2int_rn(w.w * 64.0f)) & 255u;
    packed[i] = static_cast<int>(a | (b << 8) | (c << 16) | (d << 24));
}

__device__ __forceinline__ int dense_qat_dp4a(int a, int b, int sum) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, sum);
#else
    const unsigned ua = static_cast<unsigned>(a), ub = static_cast<unsigned>(b);
    for (int shift = 0; shift < 32; shift += 8)
        sum += static_cast<int>(static_cast<signed char>(ua >> shift)) * static_cast<int>(static_cast<signed char>(ub >> shift));
    return sum;
#endif
}

__global__ void dense_qat_l1_packed(const int* input, const int* weights, const int* bias,
    const int* buckets, float* output, int* raw, size_t batch, size_t inputs, size_t outputs, size_t stacks) {
    const unsigned lane = threadIdx.x & 31u;
    const size_t i = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (i >= batch * outputs) return;
    const size_t sample = i / outputs, unit = i % outputs;
    const int bucket = buckets[sample];
    if (bucket < 0 || static_cast<size_t>(bucket) >= stacks) { if (lane == 0) { raw[i] = 0; output[i] = 0; } return; }
    const size_t words = inputs / 4, stack = static_cast<size_t>(bucket);
    const int* x = input + sample * words;
    const int* w = weights + (stack * outputs + unit) * words;
    int sum = 0;
    for (size_t j = lane; j < words; j += 32) sum = dense_qat_dp4a(x[j], w[j], sum);
    for (unsigned shift = 16; shift; shift >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, shift);
    if (lane == 0) {
        const int v = static_cast<int>(static_cast<long long>(sum) + static_cast<long long>(bias[stack * outputs + unit]));
        raw[i] = v;
        output[i] = static_cast<float>(static_cast<double>(v) / 8128.0);
    }
}

int launch_sfnn_build_inverse_index(BulletOuCudaCppContext*, const int*, size_t, size_t, size_t,
    int* = nullptr, bool = false, bool = false, const int* = nullptr, const float* = nullptr, float* = nullptr);

// Index tiles rather than physically permuting the FT activations. The extra
// capacity of one tile per bucket covers padding at bucket boundaries.
__global__ void dense_qat_make_bucket_tiles(const int* offsets, int* tiles, size_t stacks) {
    if (blockIdx.x || threadIdx.x) return;
    size_t tile = 0;
    for (size_t b = 0; b < stacks; ++b) {
        const int end = offsets[b + 1];
        for (int i = offsets[b]; i < end; i += 16) {
            tiles[2 * tile] = static_cast<int>(b);
            tiles[2 * tile + 1] = i;
            ++tile;
        }
    }
}

__global__ void dense_qat_clear_invalid_buckets(const int* buckets, float* output, int* raw,
    size_t batch, size_t stacks) {
    const size_t sample = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (sample >= batch) return;
    const int b = buckets[sample];
    if (b >= 0 && static_cast<size_t>(b) < stacks) return;
    for (size_t u = 0; u < 16; ++u) { output[sample * 16 + u] = 0; raw[sample * 16 + u] = 0; }
}

__global__ void dense_qat_l1_bucket_tiles(const int* input, const int* weights, const int* bias,
    const int* offsets, const int* positions, const int* tiles, float* output, int* raw,
    size_t words) {
    constexpr int GROUP = 16, CHUNK = 128;
    __shared__ int tile_weights[GROUP][CHUNK];
    const int bucket = tiles[2 * blockIdx.x];
    if (bucket < 0) return;
    const int start = tiles[2 * blockIdx.x + 1];
    const int row = threadIdx.x / GROUP, lane = threadIdx.x % GROUP;
    const bool active = start + row < offsets[bucket + 1];
    const int sample = active ? positions[start + row] : 0;
    const int* x = input + static_cast<size_t>(sample) * words;
    const int* w = weights + static_cast<size_t>(bucket) * GROUP * words;
    int sums[GROUP] = {};
    for (size_t base = 0; base < words; base += CHUNK) {
        const size_t width = min(static_cast<size_t>(CHUNK), words - base);
        for (int k = threadIdx.x; k < GROUP * CHUNK; k += blockDim.x) {
            const int unit = k / CHUNK, j = k % CHUNK;
            tile_weights[unit][j] = static_cast<size_t>(j) < width ? w[static_cast<size_t>(unit) * words + base + j] : 0;
        }
        __syncthreads();
        if (active) {
            for (size_t j = lane; j < width; j += GROUP) {
                const int v = x[base + j];
                #pragma unroll
                for (int u = 0; u < GROUP; ++u) sums[u] = dense_qat_dp4a(v, tile_weights[u][j], sums[u]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int u = 0; u < GROUP; ++u) {
        int sum = sums[u];
        for (int shift = 8; shift; shift >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, shift, GROUP);
        if (active && lane == 0) {
            const int v = static_cast<int>(static_cast<long long>(sum) + static_cast<long long>(bias[bucket * GROUP + u]));
            raw[static_cast<size_t>(sample) * GROUP + u] = v;
            output[static_cast<size_t>(sample) * GROUP + u] = static_cast<float>(static_cast<double>(v) / 8128.0);
        }
    }
}

int launch_dense_qat_l1_bucket_tiles(BulletOuCudaCppContext* ctx, const int* input, const int* weights,
    const int* bias, const int* buckets, float* output, int* raw, size_t batch, size_t inputs, size_t stacks) {
    if (launch_sfnn_build_inverse_index(ctx, buckets, batch, 1, stacks) != 0) return -1;
    const size_t max_tiles = (batch + 15) / 16 + stacks;
    if (ensure_i32_scratch(&ctx->dense_qat_bucket_tiles, &ctx->dense_qat_bucket_tiles_len,
            2 * max_tiles, "dense QAT bucket tiles")) return -1;
    cudaError_t status = cudaMemsetAsync(ctx->dense_qat_bucket_tiles, 0xff, 2 * max_tiles * sizeof(int), ctx->stream);
    if (status != cudaSuccess) return fail("clear dense QAT bucket tiles", status);
    dense_qat_make_bucket_tiles<<<1, 1, 0, ctx->stream>>>(ctx->sfnn_inverse_offsets, ctx->dense_qat_bucket_tiles, stacks);
    dense_qat_clear_invalid_buckets<<<static_cast<unsigned>((batch + 255) / 256), 256, 0, ctx->stream>>>(
        buckets, output, raw, batch, stacks);
    dense_qat_l1_bucket_tiles<<<static_cast<unsigned>(max_tiles), 256, 0, ctx->stream>>>(
        input, weights, bias, ctx->sfnn_inverse_offsets, ctx->sfnn_inverse_positions,
        ctx->dense_qat_bucket_tiles, output, raw, inputs / 4);
    return check_kernel_launch("dense QAT L1 bucket tiles");
}

__global__ void sfnn_f32_l1_clear_invalid(const int* buckets, float* output, size_t batch, size_t stacks) {
    const size_t sample = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (sample >= batch) return;
    const int b = buckets[sample];
    if (b >= 0 && static_cast<size_t>(b) < stacks) return;
    for (int u = 0; u < 16; ++u) output[sample * 16 + u] = 0.0f;
}

// A 16x16 L1 tile, using the folded shared weights and indirect
// bucket permutation so FT activations need not be copied.
__global__ void sfnn_f32_l1_bucket_tiles(const float* input, const float* weights,
    const float* bias, const float* shared_bias, const int* offsets, const int* positions,
    const int* tiles, float* output, size_t inputs, float alpha) {
    constexpr unsigned TILE = 16, CHUNK = 64;
    __shared__ __align__(16) float xs[TILE][CHUNK + 4];
    __shared__ float ws[CHUNK][TILE + 1];
    const int bucket = tiles[2 * blockIdx.x];
    if (bucket < 0) return;
    const int start = tiles[2 * blockIdx.x + 1];
    const unsigned row = threadIdx.x / TILE, out = threadIdx.x % TILE;
    const bool active = start + row < offsets[bucket + 1];
    const int sample = active ? positions[start + row] : 0;
    const unsigned load_row = threadIdx.x / TILE, load_col = (threadIdx.x % TILE) * 4;
    const bool load_active = start + load_row < offsets[bucket + 1];
    const int load_sample = load_active ? positions[start + load_row] : 0;
    float sum = 0.0f;
    for (size_t base = 0; base < inputs; base += CHUNK) {
        const float4 x = load_active ? *reinterpret_cast<const float4*>(input + static_cast<size_t>(load_sample) * inputs + base + load_col) : make_float4(0,0,0,0);
        const float4 w = *reinterpret_cast<const float4*>(weights + (static_cast<size_t>(bucket) * TILE + load_row) * inputs + base + load_col);
        *reinterpret_cast<float4*>(&xs[load_row][load_col]) = x;
        ws[load_col][load_row]=w.x; ws[load_col+1][load_row]=w.y;
        ws[load_col+2][load_row]=w.z; ws[load_col+3][load_row]=w.w;
        __syncthreads();
        #pragma unroll 4
        for (unsigned col=0; col<CHUNK; ++col) sum += xs[row][col] * ws[col][out];
        __syncthreads();
    }
    if (active) {
        sum += bias[static_cast<size_t>(bucket) * TILE + out];
        sum += alpha * shared_bias[out];
        output[static_cast<size_t>(sample) * TILE + out] = sum;
    }
}

int launch_sfnn_f32_l1_bucket_tiles(BulletOuCudaCppContext* ctx, const float* input,
    const float* weights, const float* bias, const float* shared_bias, const int* buckets,
    float* output, size_t batch, size_t inputs, size_t stacks, float alpha) {
    if (launch_sfnn_build_inverse_index(ctx, buckets, batch, 1, stacks)) return -1;
    const size_t max_tiles = (batch + 15) / 16 + stacks;
    if (ensure_i32_scratch(&ctx->dense_qat_bucket_tiles, &ctx->dense_qat_bucket_tiles_len,
            2 * max_tiles, "FP32 L1 bucket tiles")) return -1;
    const cudaError_t status = cudaMemsetAsync(ctx->dense_qat_bucket_tiles, 0xff, 2 * max_tiles * sizeof(int), ctx->stream);
    if (status != cudaSuccess) return fail("clear FP32 L1 tiles", status);
    dense_qat_make_bucket_tiles<<<1, 1, 0, ctx->stream>>>(ctx->sfnn_inverse_offsets, ctx->dense_qat_bucket_tiles, stacks);
    sfnn_f32_l1_clear_invalid<<<static_cast<unsigned>((batch + 255) / 256), 256, 0, ctx->stream>>>(buckets, output, batch, stacks);
    sfnn_f32_l1_bucket_tiles<<<static_cast<unsigned>(max_tiles), 256, 0, ctx->stream>>>(
        input, weights, bias, shared_bias, ctx->sfnn_inverse_offsets, ctx->sfnn_inverse_positions,
        ctx->dense_qat_bucket_tiles, output, inputs, alpha);
    return check_kernel_launch("FP32 L1 bucket tiles");
}

__global__ void dense_qat_l1_warp_kernel(const float* input,const float* weights,const int* bias,
    const int* buckets,float* output,int* raw,size_t batch,size_t inputs,size_t outputs,size_t stacks,
    size_t groups,size_t common,size_t shard) {
    constexpr unsigned WARPS=8;
    const unsigned lane=threadIdx.x&31u;
    const size_t i=static_cast<size_t>(blockIdx.x)*WARPS+(threadIdx.x>>5);
    if(i>=batch*outputs)return;
    const size_t sample=i/outputs, unit=i%outputs;
    const int bucket=buckets[sample];
    if(bucket<0 || static_cast<size_t>(bucket)>=stacks) { if(lane==0){raw[i]=0;output[i]=0;} return; }
    const size_t stack=static_cast<size_t>(bucket);
    long long sum=0;
    for(size_t j=lane;j<inputs;j+=32) {
        const size_t coordinate=sfnn_l1_coordinate(stack,unit,j,inputs,outputs,groups,common,shard);
        if(coordinate!=SIZE_MAX)
            sum+=static_cast<long long>(__float2int_rn(input[sample*inputs+j]*127.0f))*__float2int_rn(weights[coordinate]*64.0f);
    }
    for(unsigned shift=16;shift;shift>>=1) sum+=__shfl_down_sync(0xffffffffu,sum,shift);
    if(lane==0) {
        const int v=static_cast<int>(sum+static_cast<long long>(bias[stack*outputs+unit]));
        raw[i]=v; output[i]=static_cast<float>(static_cast<double>(v)/8128.0);
    }
}

extern "C" int bulletou_test_qat_packed_l1(BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* input,
    BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppI32Buffer* bias, BulletOuCudaCppI32Buffer* buckets,
    BulletOuCudaCppF32Buffer* output, BulletOuCudaCppI32Buffer* raw,
    size_t batch, size_t inputs, size_t outputs, size_t stacks, int packed) {
    if (!ctx || inputs % 4 || validate_buffer(ctx, input, batch*inputs, "test QAT input") ||
        validate_buffer(ctx, weights, stacks*outputs*inputs, "test QAT weights") ||
        validate_i32_buffer(ctx, bias, stacks*outputs, "test QAT bias") ||
        validate_i32_buffer(ctx, buckets, batch, "test QAT buckets") ||
        validate_buffer(ctx, output, batch*outputs, "test QAT output") ||
        validate_i32_buffer(ctx, raw, batch*outputs, "test QAT raw")) return -1;
    int* packed_input = nullptr;
    int* packed_weights = nullptr;
    if (packed) {
        cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&packed_input), batch*inputs);
        if (status != cudaSuccess) return fail("test QAT packed input allocation", status);
        status = cudaMalloc(reinterpret_cast<void**>(&packed_weights), stacks*outputs*inputs);
        if (status != cudaSuccess) { cudaFree(packed_input); return fail("test QAT packed weights allocation", status); }
        const size_t input_words = batch*inputs/4, weight_words = stacks*outputs*inputs/4;
        dense_qat_lattice_pack<<<static_cast<unsigned>((input_words+255)/256),256,0,ctx->stream>>>(input->ptr, packed_input, input_words);
        dense_qat_weights_pack<<<static_cast<unsigned>((weight_words+255)/256),256,0,ctx->stream>>>(weights->ptr, packed_weights, weight_words);
    } else dense_qat_ft_lattice_reference_kernel<<<static_cast<unsigned>((batch*inputs+255)/256),256,0,ctx->stream>>>(input->ptr, batch*inputs);
    const unsigned blocks = static_cast<unsigned>((batch*outputs+7)/8);
    if (packed == 2 && outputs == 16) {
        if (launch_dense_qat_l1_bucket_tiles(ctx, packed_input, packed_weights, bias->ptr, buckets->ptr,
                output->ptr, raw->ptr, batch, inputs, stacks)) return -1;
    } else if (packed) dense_qat_l1_packed<<<blocks,256,0,ctx->stream>>>(packed_input, packed_weights, bias->ptr,
        buckets->ptr, output->ptr, raw->ptr, batch, inputs, outputs, stacks);
    else dense_qat_l1_warp_kernel<<<blocks,256,0,ctx->stream>>>(input->ptr, weights->ptr, bias->ptr,
        buckets->ptr, output->ptr, raw->ptr, batch, inputs, outputs, stacks, 1, 0, 0);
    const int result = check_kernel_launch("test QAT packed L1");
    if (packed_input) cudaFree(packed_input);
    if (packed_weights) cudaFree(packed_weights);
    return result;
}

__global__ void dense_qat_l1_activations_kernel(const int* raw,float* output,size_t batch,size_t hidden,int skip) {
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=batch*hidden)return;
    const size_t row=i/hidden, col=i%hidden, l1out=hidden+static_cast<size_t>(skip);
    const long long x=raw[row*l1out+col];
    const int sq=static_cast<int>(min(127LL,(x*x)>>19));
    const int linear=max(0,min(127,static_cast<int>(x>>6)));
    output[row*hidden*2+col]=static_cast<float>(sq)/127.0f;
    output[row*hidden*2+hidden+col]=static_cast<float>(linear)/127.0f;
}

__global__ void dense_qat_l2_kernel(const float* input,const float* weights,const float* master_bias,
    const int* buckets,float* output,int* raw,size_t batch,size_t inputs,size_t outputs,size_t stacks) {
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=batch*outputs)return;
    const size_t row=i/outputs, unit=i%outputs; const int bucket=buckets[row];
    if(bucket<0 || static_cast<size_t>(bucket)>=stacks){raw[i]=0;output[i]=0;return;}
    const size_t neuron=static_cast<size_t>(bucket)*outputs+unit;
    const double b=fmin(2147483647.0,fmax(-2147483648.0,round(static_cast<double>(master_bias[neuron])*8128.0)));
    long long sum=static_cast<long long>(b);
    for(size_t j=0;j<inputs;++j)
        sum+=static_cast<long long>(__float2int_rn(input[row*inputs+j]*127.0f))*__float2int_rn(weights[neuron*inputs+j]*64.0f);
    const int v=static_cast<int>(sum); raw[i]=v;
    output[i]=static_cast<float>(max(0,min(127,v>>6)))/127.0f;
}

__global__ void dense_qat_l3_kernel(const float* input,const float* weights,const float* master_bias,
    const int* l1_raw,const int* buckets,float* output,size_t batch,size_t inputs,size_t l1out,int skip,size_t stacks) {
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=batch)return;
    const int bucket=buckets[i]; if(bucket<0 || static_cast<size_t>(bucket)>=stacks){output[i]=0;return;}
    const size_t stack=static_cast<size_t>(bucket);
    const double b=fmin(2147483647.0,fmax(-2147483648.0,round(static_cast<double>(master_bias[stack])*8128.0)));
    long long sum=static_cast<long long>(b);
    for(size_t j=0;j<inputs;++j)
        sum+=static_cast<long long>(__float2int_rn(input[i*inputs+j]*127.0f))*__float2int_rn(weights[stack*inputs+j]*64.0f);
    if(skip)sum+=static_cast<long long>(l1_raw[i*l1out+l1out-1]);
    output[i]=static_cast<float>(static_cast<double>(static_cast<int>(sum))/8128.0);
}

__global__ void dense_qat_l2_ste_kernel(const int* raw, const float* master_bias, const int* buckets,
    float* gradient, size_t n, size_t l2_size, size_t stacks) {
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const int x=raw[i];
    if(x<0 || x>8128){gradient[i]=0.0f;return;}
    if(x!=0 && x!=8128)return;
    const int bucket=buckets[i/l2_size];
    if(bucket<0 || static_cast<size_t>(bucket)>=stacks){gradient[i]=0.0f;return;}
    // The integer dot product is exact, but the master bias was rounded for
    // the forward lattice. For the rounding identity STE, restore its
    // fractional part before deciding which side of the clamp we are on.
    const double bias=fmin(2147483647.0,fmax(-2147483648.0,
        static_cast<double>(master_bias[static_cast<size_t>(bucket)*l2_size+i%l2_size])*8128.0));
    const double fraction=bias-round(bias);
    if((x==0 && fraction<=0.0) || (x==8128 && fraction>=0.0))gradient[i]=0.0f;
}

// FT QAT weights and biases are already folded and quantized to q/127.
// Reconstruct their integer values and reproduce the engine's doubled i16
// wrapping accumulator and pair product. Backward uses these same clamped
// activations, with the integer conversion and pair product treated as STEs.
__global__ void dense_qat_exact_ft_kernel(const int* stm,const int* nstm,const float* w,const float* bias,
    float* combined,int* packed,size_t batch,size_t active,size_t inputs,size_t width,
    float* stm_activation,float* nstm_activation,__half* half_activation) {
    const size_t half=width/2;
    const size_t tid=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(tid>=batch*half)return;
    const size_t sample=tid/half, unit=tid%half;
    int s0=2*__float2int_rn(__fmul_rn(bias[unit],127.0f));
    int s1=2*__float2int_rn(__fmul_rn(bias[half+unit],127.0f));
    int n0=s0,n1=s1;
    for(size_t j=0;j<active;++j) {
        const int a=stm[sample*active+j],b=nstm[sample*active+j];
        if(a>=0 && static_cast<size_t>(a)<inputs) {
            const size_t base=static_cast<size_t>(a)*width;
            s0+=2*__float2int_rn(__fmul_rn(w[base+unit],127.0f));
            s1+=2*__float2int_rn(__fmul_rn(w[base+half+unit],127.0f));
        }
        if(b>=0 && static_cast<size_t>(b)<inputs) {
            const size_t base=static_cast<size_t>(b)*width;
            n0+=2*__float2int_rn(__fmul_rn(w[base+unit],127.0f));
            n1+=2*__float2int_rn(__fmul_rn(w[base+half+unit],127.0f));
        }
    }
    s0=max(0,min(254,static_cast<int>(static_cast<short>(s0))));
    s1=max(0,min(254,static_cast<int>(static_cast<short>(s1))));
    n0=max(0,min(254,static_cast<int>(static_cast<short>(n0))));
    n1=max(0,min(254,static_cast<int>(static_cast<short>(n1))));
    if (stm_activation && nstm_activation) {
        const size_t i=sample*width+unit;
        const float fs0=static_cast<float>(s0)/254.0f, fs1=static_cast<float>(s1)/254.0f;
        const float fn0=static_cast<float>(n0)/254.0f, fn1=static_cast<float>(n1)/254.0f;
        stm_activation[i]=fs0; stm_activation[i+half]=fs1;
        nstm_activation[i]=fn0; nstm_activation[i+half]=fn1;
        if (half_activation) {
            half_activation[i]=__float2half_rn(fs0); half_activation[i+half]=__float2half_rn(fs1);
            half_activation[batch*width+i]=__float2half_rn(fn0);
            half_activation[batch*width+i+half]=__float2half_rn(fn1);
        }
    }
    const unsigned a=static_cast<unsigned>((s0*s1)>>9), b=static_cast<unsigned>((n0*n1)>>9);
    const size_t base=sample*width;
    combined[base+unit]=static_cast<float>(a)/127.0f;
    combined[base+half+unit]=static_cast<float>(b)/127.0f;
    if(packed) {
        const unsigned a1=__shfl_down_sync(0xffffffffu,a,1,4),a2=__shfl_down_sync(0xffffffffu,a,2,4),a3=__shfl_down_sync(0xffffffffu,a,3,4);
        const unsigned b1=__shfl_down_sync(0xffffffffu,b,1,4),b2=__shfl_down_sync(0xffffffffu,b,2,4),b3=__shfl_down_sync(0xffffffffu,b,3,4);
        if((unit&3)==0) {
            packed[(base+unit)/4]=static_cast<int>(a|(a1<<8)|(a2<<16)|(a3<<24));
            packed[(base+half+unit)/4]=static_cast<int>(b|(b1<<8)|(b2<<16)|(b3<<24));
        }
    }
}

extern "C" int bulletou_test_dense_qat_exact_ft(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppI32Buffer* stm,BulletOuCudaCppI32Buffer* nstm,BulletOuCudaCppF32Buffer* w,
    BulletOuCudaCppF32Buffer* bias,BulletOuCudaCppF32Buffer* output,BulletOuCudaCppI32Buffer* packed,
    size_t batch,size_t active,size_t inputs,size_t width) {
    if(!ctx || !batch || !inputs || !width || width%2 ||
       validate_i32_buffer(ctx,stm,batch*active,"exact FT stm") || validate_i32_buffer(ctx,nstm,batch*active,"exact FT nstm") ||
       validate_buffer(ctx,w,inputs*width,"exact FT weights") || validate_buffer(ctx,bias,width,"exact FT bias") ||
       validate_buffer(ctx,output,batch*width,"exact FT output") ||
       (packed && (width%8 || batch*width%128 || validate_i32_buffer(ctx,packed,batch*width/4,"exact FT packed")))) return -1;
    const size_t n=batch*width/2;
    dense_qat_exact_ft_kernel<<<static_cast<unsigned>((n+255)/256),256,0,ctx->stream>>>(
        stm->ptr,nstm->ptr,w->ptr,bias->ptr,output->ptr,packed?packed->ptr:nullptr,batch,active,inputs,width,nullptr,nullptr,nullptr);
    return check_kernel_launch("test exact FT");
}

int launch_sfnn_forward_kernels(
    BulletOuCudaCppContext* ctx,
    size_t input_size,
    size_t ft_size,
    size_t l1_hidden,
    int l1_skip,
    size_t l2_size,
    size_t num_stacks,
    size_t l1_group_count,
    size_t l1_common_size,
    size_t l1_shard_size,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    size_t batch,
    size_t max_active,
    const int* stm_indices,
    const int* nstm_indices,
    const int* buckets,
    const float* l0w,
    float* folded_l0w,
    const float* l0b,
    const float* l1w,
    const float* l1b,
    const float* l1fw,
    const float* l1fb,
    int has_l1f,
    const float* l1axw,
    const float* l1axb,
    int has_l1ax,
    const float* l2w,
    const float* l2b,
    const float* l2fw,
    const float* l2fb,
    int has_l2f,
    const float* l2axw,
    const float* l2axb,
    int has_l2ax,
    const float* l3w,
    const float* l3b,
    const float* l3fw,
    const float* l3fb,
    int has_l3f,
    const float* l3axw,
    const float* l3axb,
    int has_l3ax,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float ft_factorizer_alpha,
    float factorizer_shared_alpha,
    float factorizer_king_axis_alpha,
    float factorizer_hand_axis_alpha,
    float factorizer_progress_axis_alpha,
    float factorizer_pair_alpha,
    const float* residual_count_gates,
    const float* factorizer_axis_confidences,
    float* stm_l0,
    float* nstm_l0,
    float* combined,
    float* l1,
    float* l2_input,
    float* l2,
    float* output) {
    if (!ctx) return fail_message("null CUDA context");
    ctx->sfnn_ft_half_activation_stm_owner = nullptr;
    ctx->sfnn_ft_half_activation_nstm_owner = nullptr;
    ctx->sfnn_ft_half_activation_batch = 0;
    if (validate_sfnn_shape(
            input_size,
            ft_size,
            l1_hidden,
            l1_skip,
            l2_size,
            num_stacks,
            l1_group_count,
            l1_common_size,
            l1_shard_size,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            batch,
            max_active) != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }

    constexpr int threads = 256;
    int blocks = 0;
    const size_t pairwise = ft_size / 2;
    const size_t l1_out = sfnn_l1_out_for_shape(l1_hidden, l1_skip);
    const size_t l2_in = l1_hidden * 2;
    const bool common_shard_l1 = sfnn_is_common_shard_l1_shape(l1_common_size, l1_shard_size);
    const bool grouped_l1 = !common_shard_l1 && sfnn_is_grouped_l1_shape(l1_group_count);

    const float* effective_l0w = l0w;
    size_t effective_input_size = input_size;
    const size_t factorized_ft_base = sfnn_ft_factorized_base(input_size);
    const bool fused_factorized_half = sfnn_hm2_or_cyf_base(factorized_ft_base) &&
        ctx->sfnn_ft_fp16 && std::getenv("BULLETOU_FT_FP16_FOLD_REFERENCE") == nullptr;
    if (fused_factorized_half) {
        const size_t len = factorized_ft_base * ft_size;
        if (ctx->sfnn_ft_half_len < len) {
            if (ctx->sfnn_ft_half) cudaFree(ctx->sfnn_ft_half);
            ctx->sfnn_ft_half = nullptr; ctx->sfnn_ft_half_len = 0;
            const cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&ctx->sfnn_ft_half), len * sizeof(__half));
            if (status != cudaSuccess) return fail("folded FT FP16 allocation", status);
            ctx->sfnn_ft_half_len = len;
        }
        if (block_count_1d(len, threads, &blocks, "FT fold to FP16")) return -1;
        sfnn_fold_ft_to_half<<<blocks,threads,0,ctx->stream>>>(l0w,ctx->sfnn_ft_half,ft_size,ft_factorizer_alpha,factorized_ft_base);
        if (check_kernel_launch("FT fold to FP16")) return -1;
        effective_input_size = factorized_ft_base;
    }
    if (!fused_factorized_half && !folded_l0w && sfnn_hm2_or_cyf_base(factorized_ft_base) && ctx->sfnn_ft_fp16) {
        if (ensure_f32_scratch(&ctx->sfnn_fp16_folded_ft, &ctx->sfnn_fp16_folded_ft_len,
                factorized_ft_base * ft_size, "FP16 folded FT")) return -1;
        folded_l0w = ctx->sfnn_fp16_folded_ft;
    }
    if (!fused_factorized_half && folded_l0w != nullptr && factorized_ft_base != 0) {
        const size_t fold_len = factorized_ft_base * ft_size;
        if (block_count_1d(fold_len, threads, &blocks, "sfnn_fold_halfka2_l0w_kernel") != 0) {
            return -1;
        }
        sfnn_fold_halfka2_l0w_kernel<<<blocks, threads, 0, ctx->stream>>>(l0w, folded_l0w, ft_size, ft_factorizer_alpha, factorized_ft_base);
        if (check_kernel_launch("sfnn_fold_halfka2_l0w_kernel launch") != 0) {
            return -1;
        }
        effective_l0w = folded_l0w;
        effective_input_size = factorized_ft_base;
    }

    const int* ft_sample_order = nullptr;
    const bool sort_hm2_ft = !ctx->bn[0].params &&
        (sfnn_hm2_or_cyf_base(input_size) || ((folded_l0w || fused_factorized_half) && sfnn_hm2_or_cyf_base(effective_input_size)))
        && (ft_size == 2304 || (ft_size == 1536 && ctx->sfnn_ft_fp16) || (ft_size == 1024 && sfnn_hm2_or_cyf_base(effective_input_size))) && batch >= 1024 && batch <= static_cast<size_t>(INT_MAX)
        && std::getenv("BULLETOU_HM2_FT_SORT_REFERENCE") == nullptr;
    const bool qat_packed_candidate = ctx->dense_qat &&
        (input_size == SFNN_HALFKA_HM2_BASE_INPUT_SIZE ||
         input_size == SFNN_HALFKA_HM2_BASE_INPUT_SIZE + SFNN_HALFKA2_PIECE_INPUTS) &&
        (ft_size == 1536 || ft_size == 2304) && batch >= 1024 &&
        l1_group_count == 1 && l1_common_size == 0 && l1_shard_size == 0 &&
        std::getenv("BULLETOU_QAT_PACKED_REFERENCE") == nullptr;
    if (qat_packed_candidate && ctx->dense_qat_dp4a_available < 0) {
        int major = 0, minor = 0;
        cudaError_t status = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, ctx->device);
        if (status != cudaSuccess) return fail("query CUDA compute capability", status);
        status = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, ctx->device);
        if (status != cudaSuccess) return fail("query CUDA compute capability", status);
        ctx->dense_qat_dp4a_available = major > 6 || (major == 6 && minor >= 1);
    }
    const bool fused_qat_ft_pack = qat_packed_candidate && ctx->dense_qat_dp4a_available != 0 &&
        std::getenv("BULLETOU_FUSED_QAT_FT_PACK_REFERENCE") == nullptr;
    if (fused_qat_ft_pack && ensure_i32_scratch(&ctx->dense_qat_packed_input, &ctx->dense_qat_packed_input_len,
            batch * ft_size / 4, "fused FT packed QAT input")) return -1;
    if (ctx->sfnn_ft_fp16 && !sort_hm2_ft) return fail_message("FT FP16 requested for an unsupported forward shape");
    if (sort_hm2_ft) {
        if (ensure_i32_scratch(&ctx->sfnn_ft_sort_counts, &ctx->sfnn_ft_sort_counts_len, 46, "FT sort counts") != 0 ||
            ensure_i32_scratch(&ctx->sfnn_ft_sort_positions, &ctx->sfnn_ft_sort_positions_len, batch, "FT sort positions") != 0)
            return -1;
        if (cudaMemsetAsync(ctx->sfnn_ft_sort_counts, 0, 46 * sizeof(int), ctx->stream) != cudaSuccess)
            return fail_message("FT sort counts reset failed");
        if (block_count_1d(batch, threads, &blocks, "FT sort") != 0) return -1;
        sfnn_hm2_sort_count<<<blocks, threads, 0, ctx->stream>>>(stm_indices, ctx->sfnn_ft_sort_counts, batch, max_active);
        sfnn_hm2_sort_prefix<<<1, 1, 0, ctx->stream>>>(ctx->sfnn_ft_sort_counts);
        sfnn_hm2_sort_scatter<<<blocks, threads, 0, ctx->stream>>>(stm_indices, ctx->sfnn_ft_sort_counts,
            ctx->sfnn_ft_sort_positions, batch, max_active);
        if (check_kernel_launch("FT sort") != 0) return -1;
        ft_sample_order = ctx->sfnn_ft_sort_positions;
    }
    const bool separate_hm2_views = sort_hm2_ft;
    if (separate_hm2_views) {
        const bool half_ft = ctx->sfnn_ft_fp16;
        const bool half_act = half_ft && ctx->sfnn_ft_fp16_grad && !ctx->ft_guard.weights && ctx->sfnn_ft_fp16_act;
        if (ctx->sfnn_ft_fp16_act && !half_act) return fail_message("FT FP16 activations requested for an unsupported training path");
        const size_t act_count = batch * ft_size;
        if (half_act && ctx->sfnn_ft_half_activations_len < 2 * act_count) {
            if (ctx->sfnn_ft_half_activations) cudaFree(ctx->sfnn_ft_half_activations);
            ctx->sfnn_ft_half_activations = nullptr;
            ctx->sfnn_ft_half_activations_len = 0;
            const cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&ctx->sfnn_ft_half_activations), 2 * act_count * sizeof(__half));
            if (status != cudaSuccess) return fail("FT FP16 activation allocation", status);
            ctx->sfnn_ft_half_activations_len = 2 * act_count;
        }
        if (half_ft && !fused_factorized_half) {
            const size_t len = effective_input_size * ft_size;
            if (ctx->sfnn_ft_half_len < len) {
                if (ctx->sfnn_ft_half != nullptr) cudaFree(ctx->sfnn_ft_half);
                ctx->sfnn_ft_half = nullptr;
                ctx->sfnn_ft_half_len = 0;
                const cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&ctx->sfnn_ft_half), len * sizeof(__half));
                if (status != cudaSuccess) return fail("FT FP16 allocation", status);
                ctx->sfnn_ft_half_len = len;
            }
            if (block_count_1d(len, threads, &blocks, "FT FP16 conversion") != 0) return -1;
            sfnn_ft_to_half<<<blocks, threads, 0, ctx->stream>>>(effective_l0w, ctx->sfnn_ft_half, len);
            if (check_kernel_launch("FT FP16 conversion") != 0) return -1;
        }
        if (block_count_1d(batch * (half_ft ? pairwise / 2 : pairwise), threads, &blocks, "FT sorted perspective") != 0) return -1;
        if (half_ft) sfnn_hm2_one_view_half2_kernel<<<blocks, threads, 0, ctx->stream>>>(stm_indices, ctx->sfnn_ft_half, l0b,
            stm_l0, combined, batch, max_active, effective_input_size, ft_size, ft_sample_order, 0, half_act ? ctx->sfnn_ft_half_activations : nullptr, fused_qat_ft_pack ? ctx->dense_qat_packed_input : nullptr);
        else sfnn_hm2_one_view_kernel<<<blocks, threads, 0, ctx->stream>>>(stm_indices, effective_l0w, l0b,
            stm_l0, combined, batch, max_active, effective_input_size, ft_size, ft_sample_order, 0, fused_qat_ft_pack ? ctx->dense_qat_packed_input : nullptr);
        if (check_kernel_launch("FT sorted stm") != 0) return -1;
        if (cudaMemsetAsync(ctx->sfnn_ft_sort_counts, 0, 46 * sizeof(int), ctx->stream) != cudaSuccess)
            return fail_message("FT sort counts reset failed");
        int sort_blocks = 0;
        if (block_count_1d(batch, threads, &sort_blocks, "FT sort nstm") != 0) return -1;
        sfnn_hm2_sort_count<<<sort_blocks, threads, 0, ctx->stream>>>(nstm_indices, ctx->sfnn_ft_sort_counts, batch, max_active);
        sfnn_hm2_sort_prefix<<<1, 1, 0, ctx->stream>>>(ctx->sfnn_ft_sort_counts);
        sfnn_hm2_sort_scatter<<<sort_blocks, threads, 0, ctx->stream>>>(nstm_indices, ctx->sfnn_ft_sort_counts,
            ctx->sfnn_ft_sort_positions, batch, max_active);
        if (check_kernel_launch("FT sort nstm") != 0) return -1;
        if (half_ft) sfnn_hm2_one_view_half2_kernel<<<blocks, threads, 0, ctx->stream>>>(nstm_indices, ctx->sfnn_ft_half, l0b,
            nstm_l0, combined, batch, max_active, effective_input_size, ft_size, ft_sample_order, 1, half_act ? ctx->sfnn_ft_half_activations + act_count : nullptr, fused_qat_ft_pack ? ctx->dense_qat_packed_input : nullptr);
        else sfnn_hm2_one_view_kernel<<<blocks, threads, 0, ctx->stream>>>(nstm_indices, effective_l0w, l0b,
            nstm_l0, combined, batch, max_active, effective_input_size, ft_size, ft_sample_order, 1, fused_qat_ft_pack ? ctx->dense_qat_packed_input : nullptr);
        if (check_kernel_launch("FT sorted nstm") != 0) return -1;
        if (half_act) {
            ctx->sfnn_ft_half_activation_stm_owner = stm_l0;
            ctx->sfnn_ft_half_activation_nstm_owner = nstm_l0;
            ctx->sfnn_ft_half_activation_batch = batch;
        }
    } else {
    if (block_count_1d(batch * pairwise, threads, &blocks, "sfnn_sparse_l0_pairwise_concat_kernel") != 0) {
        return -1;
    }
    sfnn_sparse_l0_pairwise_concat_kernel<<<blocks, threads, 0, ctx->stream>>>(
        stm_indices,
        nstm_indices,
        effective_l0w,
        l0b,
        stm_l0,
        nstm_l0,
        combined,
        batch,
        max_active,
        effective_input_size,
        ft_size, ft_factorizer_alpha, ctx->bn[0].params != nullptr,
        fused_qat_ft_pack ? ctx->dense_qat_packed_input : nullptr);
    if (check_kernel_launch("sfnn_sparse_l0_pairwise_concat_kernel launch") != 0) {
        return -1;
    }
    }

    if(ctx->bn[0].params) {
        const bool fused=ctx->bn[0].training && !bn_use_reference();
        if(bn_forward_bound(ctx,0,stm_l0,nstm_l0,nullptr,batch,ft_size,fused?combined:nullptr)) return -1;
        if(!fused) bn_ft_activate<<<static_cast<unsigned>((batch*pairwise+255)/256),256,0,ctx->stream>>>(stm_l0,nstm_l0,combined,batch,ft_size);
        if(check_kernel_launch("BN FT activation"))return -1;
    }
    if (ctx->dense_qat && ctx->dense_qat_integer_ft) {
        const bool pack_exact = qat_packed_candidate && ctx->dense_qat_dp4a_available != 0;
        if (pack_exact && ensure_i32_scratch(&ctx->dense_qat_packed_input,&ctx->dense_qat_packed_input_len,
                batch*ft_size/4,"exact FT packed input")) return -1;
        if (block_count_1d(batch*pairwise,threads,&blocks,"exact QAT FT")) return -1;
        dense_qat_exact_ft_kernel<<<blocks,threads,0,ctx->stream>>>(stm_indices,nstm_indices,l0w,l0b,
            combined,pack_exact ? ctx->dense_qat_packed_input : nullptr,batch,max_active,
            factorized_ft_base ? factorized_ft_base : input_size,ft_size,stm_l0,nstm_l0,
            ctx->sfnn_ft_half_activation_stm_owner == stm_l0 && ctx->sfnn_ft_half_activation_nstm_owner == nstm_l0
                ? ctx->sfnn_ft_half_activations : nullptr);
        if (check_kernel_launch("exact QAT FT")) return -1;
    }
    const bool prepacked_l1 = ctx->dense_qat_weights_prepacked;
    ctx->dense_qat_weights_prepacked = false;
    if (ctx->dense_qat) {
        if(ctx->bn[0].params || ctx->bn[1].params || ctx->bn[2].params || has_l1f || has_l1ax || has_l2f || has_l2ax || has_l3f || has_l3ax)
            return fail_message("dense QAT requires folded L1 and unfactorized L2/L3 without BN");
        // The packed dot product uses i32 partial sums: 2304*127*128 fits i32.
        // Compact/grouped layouts use the original coordinate-aware kernel.
        const bool packed_qat = qat_packed_candidate && ctx->dense_qat_dp4a_available != 0;
        if (packed_qat) {
            const size_t input_words = batch * ft_size / 4;
            const size_t weight_words = num_stacks * l1_out * ft_size / 4;
            if (ensure_i32_scratch(&ctx->dense_qat_packed_input, &ctx->dense_qat_packed_input_len, input_words, "packed QAT input") ||
                ensure_i32_scratch(&ctx->dense_qat_packed_weights, &ctx->dense_qat_packed_weights_len, weight_words, "packed QAT weights")) return -1;
            if (!fused_qat_ft_pack && !ctx->dense_qat_integer_ft) {
                if (block_count_1d(input_words, threads, &blocks, "packed QAT lattice")) return -1;
                dense_qat_lattice_pack<<<blocks,threads,0,ctx->stream>>>(combined, ctx->dense_qat_packed_input, input_words);
                if (check_kernel_launch("packed QAT lattice")) return -1;
            }
            if (block_count_1d(weight_words, threads, &blocks, "packed QAT weights")) return -1;
            if (!prepacked_l1)
                dense_qat_weights_pack<<<blocks,threads,0,ctx->stream>>>(l1w, ctx->dense_qat_packed_weights, weight_words);
        } else if (!ctx->dense_qat_integer_ft) {
            if (block_count_1d(batch*ft_size,threads,&blocks,"dense QAT FT lattice")) return -1;
            dense_qat_ft_lattice_kernel<<<blocks,threads,0,ctx->stream>>>(combined,batch*ft_size);
        }
        if(check_kernel_launch("dense QAT FT lattice"))return -1;
        constexpr size_t warps=8;
        if(batch*l1_out > static_cast<size_t>(INT_MAX)*warps) return fail_message("dense QAT L1 grid overflow");
        blocks=static_cast<int>((batch*l1_out+warps-1)/warps);
        if (packed_qat && l1_out == 16 && (num_stacks == 8 || num_stacks == 648) &&
            std::getenv("BULLETOU_QAT_L1_BUCKET_TILES_REFERENCE") == nullptr) {
            if (launch_dense_qat_l1_bucket_tiles(ctx, ctx->dense_qat_packed_input, ctx->dense_qat_packed_weights,
                    ctx->dense_qat_l1_bias, buckets, l1, ctx->dense_qat_l1_raw, batch, ft_size, num_stacks)) return -1;
        } else if (packed_qat) dense_qat_l1_packed<<<blocks,256,0,ctx->stream>>>(ctx->dense_qat_packed_input,
            ctx->dense_qat_packed_weights,ctx->dense_qat_l1_bias,buckets,l1,ctx->dense_qat_l1_raw,batch,ft_size,l1_out,num_stacks);
        else dense_qat_l1_warp_kernel<<<blocks,256,0,ctx->stream>>>(combined,l1w,ctx->dense_qat_l1_bias,buckets,
            l1,ctx->dense_qat_l1_raw,batch,ft_size,l1_out,num_stacks,l1_group_count,l1_common_size,l1_shard_size);
        if(check_kernel_launch("dense QAT L1"))return -1;
        if(block_count_1d(batch*l1_hidden,threads,&blocks,"dense QAT L1 activation"))return -1;
        dense_qat_l1_activations_kernel<<<blocks,threads,0,ctx->stream>>>(ctx->dense_qat_l1_raw,l2_input,batch,l1_hidden,l1_skip);
        if(check_kernel_launch("dense QAT L1 activation"))return -1;
        if(block_count_1d(batch*l2_size,threads,&blocks,"dense QAT L2"))return -1;
        dense_qat_l2_kernel<<<blocks,threads,0,ctx->stream>>>(l2_input,l2w,ctx->dense_qat_l2_bias,buckets,l2,
            ctx->dense_qat_l2_raw,batch,l2_in,l2_size,num_stacks);
        if(check_kernel_launch("dense QAT L2"))return -1;
        if(block_count_1d(batch,threads,&blocks,"dense QAT L3"))return -1;
        dense_qat_l3_kernel<<<blocks,threads,0,ctx->stream>>>(l2,l3w,ctx->dense_qat_l3_bias,ctx->dense_qat_l1_raw,
            buckets,output,batch,l2_size,l1_out,l1_skip,num_stacks);
        return check_kernel_launch("dense QAT L3");
    }
    if (common_shard_l1 && !has_l1f && !has_l1ax) {
        const size_t group_output = l1_out / l1_group_count;
        if (block_count_1d(batch * l1_out, threads, &blocks, "sfnn_common_shard_l1_kernel") != 0) {
            return -1;
        }
        sfnn_common_shard_l1_kernel<<<blocks, threads, 0, ctx->stream>>>(
            combined,
            l1w,
            l1b,
            buckets,
            l1,
            batch,
            ft_size,
            l1_out,
            num_stacks,
            l1_group_count,
            l1_common_size,
            l1_shard_size,
            group_output);
        if (check_kernel_launch("sfnn_common_shard_l1_kernel launch") != 0) {
            return -1;
        }
    } else if (grouped_l1 && !has_l1f && !has_l1ax) {
        const size_t group_input = ft_size / l1_group_count;
        const size_t group_output = l1_out / l1_group_count;
        if (block_count_1d(batch * l1_out, threads, &blocks, "sfnn_grouped_l1_kernel") != 0) {
            return -1;
        }
        sfnn_grouped_l1_kernel<<<blocks, threads, 0, ctx->stream>>>(
            combined,
            l1w,
            l1b,
            buckets,
            l1,
            batch,
            ft_size,
            l1_out,
            num_stacks,
            l1_group_count,
            group_input,
            group_output);
        if (check_kernel_launch("sfnn_grouped_l1_kernel launch") != 0) {
            return -1;
        }
    } else {
        constexpr int l1_warp_threads = 256;
        constexpr int l1_warps_per_block = l1_warp_threads / 32;
        size_t l1_warps = batch * l1_out;
        if (l1_warps > static_cast<size_t>(INT_MAX) * l1_warps_per_block) {
            return fail_message("sfnn_stacked_l1_warp_kernel grid overflow");
        }
        blocks = static_cast<int>((l1_warps + l1_warps_per_block - 1) / l1_warps_per_block);
        if (!grouped_l1 && !common_shard_l1 && has_l1f && !has_l1ax &&
            !residual_count_gates && l1_out == 16 && num_stacks == 8 && batch >= 1024 &&
            std::getenv("BULLETOU_SHARED_L1_FOLD_REFERENCE") == nullptr) {
            const size_t n = num_stacks * l1_out * ft_size;
            if (ensure_f32_scratch(&ctx->sfnn_folded_l1_weights, &ctx->sfnn_folded_l1_weights_len,
                    n, "folded shared L1 weights")) return -1;
            sfnn_fold_shared_l1_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, ctx->stream>>>(
                l1w, l1fw, ctx->sfnn_folded_l1_weights, ft_size, num_stacks, factorizer_shared_alpha);
            if (check_kernel_launch("fold shared L1 weights") != 0) return -1;
            if (std::getenv("BULLETOU_F32_L1_TILES_REFERENCE") == nullptr && ft_size % 64 == 0) {
                if (launch_sfnn_f32_l1_bucket_tiles(ctx, combined, ctx->sfnn_folded_l1_weights,
                        l1b, l1fb, buckets, l1, batch, ft_size, num_stacks, factorizer_shared_alpha)) return -1;
            } else sfnn_folded_shared_l1_warp_kernel<<<blocks, l1_warp_threads, 0, ctx->stream>>>(
                combined, ctx->sfnn_folded_l1_weights, l1b, l1fb, buckets, l1,
                batch, ft_size, num_stacks, factorizer_shared_alpha);
        } else if (!grouped_l1 && !common_shard_l1 && !has_l1f && !has_l1ax && !bn_use_reference()) {
            if (l1_out == 16 && ft_size == 2304 && batch >= 1024) {
                const unsigned sample_blocks = static_cast<unsigned>((batch + 7) / 8);
                sfnn_dense_l1_16_warp<<<sample_blocks, l1_warp_threads, 0, ctx->stream>>>(
                    combined, l1w, l1b, buckets, l1, batch, ft_size, num_stacks);
            } else sfnn_dense_l1_plain_warp_kernel<<<blocks, l1_warp_threads, 0, ctx->stream>>>(
                combined, l1w, l1b, buckets, l1, batch, ft_size, l1_out, num_stacks);
        } else {
        sfnn_stacked_l1_warp_kernel<<<blocks, l1_warp_threads, 0, ctx->stream>>>(
            combined,
            l1w,
            l1b,
            l1fw,
            l1fb,
            l1axw,
            l1axb,
            buckets,
            l1,
            batch,
            ft_size,
            l1_out,
            num_stacks,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            has_l1f,
            has_l1ax,
            use_king_axis,
            use_hand_axis,
            use_progress_axis,
            use_king_hand_pair,
            use_king_progress_pair,
            use_hand_progress_pair,
            factorizer_shared_alpha,
            factorizer_king_axis_alpha,
            factorizer_hand_axis_alpha,
            factorizer_progress_axis_alpha,
            factorizer_pair_alpha,
            residual_count_gates,
            factorizer_axis_confidences, l1_group_count, l1_common_size, l1_shard_size);
        }
        if (check_kernel_launch("sfnn_stacked_l1_warp_kernel launch") != 0) {
            return -1;
        }
    }

    const bool fuse_bn_branches=ctx->bn[1].params && ctx->bn[1].training && !bn_use_reference();
    if(bn_forward_bound(ctx,1,l1,nullptr,buckets,batch,l1_out,nullptr,0,fuse_bn_branches?l2_input:nullptr)) return -1;
    if (block_count_1d(batch * l2_in, threads, &blocks, "sfnn_l2_input_kernel") != 0) {
        return -1;
    }
    if(!fuse_bn_branches)sfnn_l2_input_kernel<<<blocks, threads, 0, ctx->stream>>>(l1, l2_input, batch, l1_hidden, l1_skip);
    if (check_kernel_launch("sfnn_l2_input_kernel launch") != 0) {
        return -1;
    }

    if (block_count_1d(batch * l2_size, threads, &blocks, "sfnn_stacked_l2_crelu_kernel") != 0) {
        return -1;
    }
    sfnn_stacked_l2_crelu_kernel<<<blocks, threads, 0, ctx->stream>>>(
        l2_input,
        l2w,
        l2b,
        l2fw,
        l2fb,
        l2axw,
        l2axb,
        buckets,
        l2,
        batch,
        l2_in,
        l2_size,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        has_l2f,
        has_l2ax,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
            factorizer_shared_alpha,
            factorizer_king_axis_alpha,
            factorizer_hand_axis_alpha,
            factorizer_progress_axis_alpha,
            factorizer_pair_alpha,
            residual_count_gates,
            factorizer_axis_confidences, ctx->bn[2].params != nullptr);
    if (check_kernel_launch("sfnn_stacked_l2_crelu_kernel launch") != 0) {
        return -1;
    }

    if(ctx->bn[2].params) {
        const bool fused=ctx->bn[2].training && !bn_use_reference();
        if(bn_forward_bound(ctx,2,l2,nullptr,buckets,batch,l2_size,nullptr,fused?1:0))return -1;
        if(!fused)bn_activate<<<static_cast<unsigned>((batch*l2_size+255)/256),256,0,ctx->stream>>>(l2,batch*l2_size);
        if(check_kernel_launch("BN L2 activation"))return -1;
    }
    if (block_count_1d(batch, threads, &blocks, "sfnn_stacked_l3_output_kernel") != 0) {
        return -1;
    }
    sfnn_stacked_l3_output_kernel<<<blocks, threads, 0, ctx->stream>>>(
        l2,
        l1,
        l3w,
        l3b,
        l3fw,
        l3fb,
        l3axw,
        l3axb,
        buckets,
        output,
        batch,
        l2_size,
        l1_hidden,
        l1_skip,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        has_l3f,
        has_l3ax,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        factorizer_shared_alpha,
        factorizer_king_axis_alpha,
        factorizer_hand_axis_alpha,
        factorizer_progress_axis_alpha,
        factorizer_pair_alpha,
        residual_count_gates,
        factorizer_axis_confidences);
    if (check_kernel_launch("sfnn_stacked_l3_output_kernel launch") != 0) {
        return -1;
    }

    return 0;
}

int launch_fill_f32_raw(BulletOuCudaCppContext* ctx, float* ptr, size_t len, float value, const char* label) {
    if (len == 0) {
        return 0;
    }
    constexpr int threads = 256;
    int blocks = 0;
    if (block_count_1d(len, threads, &blocks, label) != 0) {
        return -1;
    }
    fill_f32_kernel<<<blocks, threads, 0, ctx->stream>>>(len, value, ptr);
    if (check_kernel_launch(label) != 0) {
        return -1;
    }
    return 0;
}

int launch_zero_sfnn_backward_parameter_gradients(
    BulletOuCudaCppContext* ctx,
    size_t input_size,
    size_t ft_size,
    size_t l1_hidden,
    int l1_skip,
    size_t l2_size,
    size_t num_stacks,
    size_t l1_group_count,
    size_t l1_common_size,
    size_t l1_shard_size,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float* l0w_gradients,
    float* l0b_gradients,
    float* l1w_gradients,
    float* l1b_gradients,
    float* l1fw_gradients,
    float* l1fb_gradients,
    float* l1axw_gradients,
    float* l1axb_gradients,
    float* l2w_gradients,
    float* l2b_gradients,
    float* l2fw_gradients,
    float* l2fb_gradients,
    float* l2axw_gradients,
    float* l2axb_gradients,
    float* l3w_gradients,
    float* l3b_gradients,
    float* l3fw_gradients,
    float* l3fb_gradients,
    float* l3axw_gradients,
    float* l3axb_gradients,
    int zero_l0w_gradients) {
    const size_t l1_out = sfnn_l1_out_for_shape(l1_hidden, l1_skip);
    const size_t l2_in = l1_hidden * 2;
    const size_t axis_count = sfnn_factorizer_axis_count(
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair);
    const size_t l1w_len =
        sfnn_l1w_len_for_shape(ft_size, l1_hidden, l1_skip, num_stacks, l1_group_count, l1_common_size, l1_shard_size);
    if (zero_l0w_gradients != 0 &&
        launch_fill_f32_raw(ctx, l0w_gradients, input_size * ft_size, 0.0f, "sfnn zero l0w_gradients") != 0) {
        return -1;
    }
    if (launch_fill_f32_raw(ctx, l0b_gradients, ft_size, 0.0f, "sfnn zero l0b_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l1w_gradients, l1w_len, 0.0f, "sfnn zero l1w_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l1b_gradients, num_stacks * l1_out, 0.0f, "sfnn zero l1b_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l1fw_gradients, ft_size * l1_out, 0.0f, "sfnn zero l1fw_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l1fb_gradients, l1_out, 0.0f, "sfnn zero l1fb_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l1axw_gradients, axis_count * ft_size * l1_out, 0.0f, "sfnn zero l1axw_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l1axb_gradients, axis_count * l1_out, 0.0f, "sfnn zero l1axb_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l2w_gradients, num_stacks * l2_size * l2_in, 0.0f, "sfnn zero l2w_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l2b_gradients, num_stacks * l2_size, 0.0f, "sfnn zero l2b_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l2fw_gradients, l2_size * l2_in, 0.0f, "sfnn zero l2fw_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l2fb_gradients, l2_size, 0.0f, "sfnn zero l2fb_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l2axw_gradients, axis_count * l2_size * l2_in, 0.0f, "sfnn zero l2axw_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l2axb_gradients, axis_count * l2_size, 0.0f, "sfnn zero l2axb_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l3w_gradients, num_stacks * l2_size, 0.0f, "sfnn zero l3w_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l3b_gradients, num_stacks, 0.0f, "sfnn zero l3b_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l3fw_gradients, l2_size, 0.0f, "sfnn zero l3fw_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l3fb_gradients, 1, 0.0f, "sfnn zero l3fb_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l3axw_gradients, axis_count * l2_size, 0.0f, "sfnn zero l3axw_gradients") != 0 ||
        launch_fill_f32_raw(ctx, l3axb_gradients, axis_count, 0.0f, "sfnn zero l3axb_gradients") != 0) {
        return -1;
    }
    return 0;
}

unsigned int sfnn_dense_reduce_split_count(size_t batch) {
    if (batch <= 2048) {
        return 1;
    }
    size_t splits = (batch + 2047) / 2048;
    splits = std::max<size_t>(1, std::min<size_t>(32, splits));
    return static_cast<unsigned int>(splits);
}

// Compact L1: contiguous input lanes, compile-time indexed bucket accumulators.
template<int Outputs>
__global__ void bn_l1_input_gradient(const float* dy,const float* w,const float* shared,
    const int* buckets,float* dx,size_t batch,size_t width,size_t stacks,float alpha) {
    size_t j=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;if(j>=batch*width)return;
    size_t row=j/width,u=j%width;
    int id=buckets[row];if(id<0 || static_cast<size_t>(id)>=stacks){dx[j]=0;return;}
    size_t stack=static_cast<size_t>(id);float sum=0;
    #pragma unroll
    for(int out=0;out<Outputs;++out) {
        float grad=dy[row*Outputs+out];
        if(grad!=0) {
            float weight=w[(stack*Outputs+out)*width+u];
            if(shared)weight+=alpha*shared[u*Outputs+out];
            sum+=grad*weight;
        }
    }
    dx[j]=sum;
}

// Combine the two perspectives' L1 input gradients with pairwise/CReLU
// backward. This avoids writing and rereading batch * FT-width floats.
__global__ void sfnn_l1_to_ft_half_gradient(const float* dy, const float* w, const int* buckets,
    const __half* activations, const float* stm_pre_round, const float* nstm_pre_round,
    __half* gradients, float* bias, unsigned long long* clipped,
    size_t batch, size_t width, size_t stacks) {
    const size_t pairwise = width / 2;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= batch * pairwise) return;
    const size_t sample = tid / pairwise, pair = tid % pairwise;
    const int bucket = buckets[sample];
    float stm_gradient = 0.0f, nstm_gradient = 0.0f;
    if (bucket >= 0 && static_cast<size_t>(bucket) < stacks) {
        #pragma unroll
        for (size_t out = 0; out < 16; ++out) {
            const float grad = dy[sample * 16 + out];
            if (grad != 0.0f) {
                const size_t weight = (static_cast<size_t>(bucket) * 16 + out) * width + pair;
                stm_gradient += grad * w[weight];
                nstm_gradient += grad * w[weight + pairwise];
            }
        }
    }
    const size_t i = sample * width + pair, view_size = batch * width;
    const float s0 = __half2float(activations[i]), s1 = __half2float(activations[i + pairwise]);
    const float n0 = __half2float(activations[view_size + i]), n1 = __half2float(activations[view_size + i + pairwise]);
    stm_gradient *= SFNN_PAIRWISE_SCALE;
    nstm_gradient *= SFNN_PAIRWISE_SCALE;
    const float sg0 = crelu_pre_gradient_from_value(stm_pre_round[i], stm_gradient * s1);
    const float sg1 = crelu_pre_gradient_from_value(stm_pre_round[i + pairwise], stm_gradient * s0);
    const float ng0 = crelu_pre_gradient_from_value(nstm_pre_round[i], nstm_gradient * n1);
    const float ng1 = crelu_pre_gradient_from_value(nstm_pre_round[i + pairwise], nstm_gradient * n0);
    const float scale = 16384.0f * static_cast<float>(batch);
    gradients[i] = sfnn_scaled_half_gradient(sg0, scale, clipped);
    gradients[i + pairwise] = sfnn_scaled_half_gradient(sg1, scale, clipped);
    gradients[view_size + i] = sfnn_scaled_half_gradient(ng0, scale, clipped);
    gradients[view_size + i + pairwise] = sfnn_scaled_half_gradient(ng1, scale, clipped);
    if (sg0 + ng0 != 0.0f) atomicAdd(&bias[pair], sg0 + ng0);
    if (sg1 + ng1 != 0.0f) atomicAdd(&bias[pair + pairwise], sg1 + ng1);
}

// FP32 counterpart: fuse the L1 input gradient with pairwise/FT backward so
// the batch-sized intermediate need not be written and read again.
__global__ void sfnn_l1_to_ft_f32_gradient(const float* dy, const float* w, const int* buckets,
    const float* stm, const float* nstm, float* stm_pre, float* nstm_pre, float* bias,
    size_t batch, size_t width, size_t stacks) {
    const size_t pairwise = width / 2;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= batch * pairwise) return;
    const size_t sample = tid / pairwise, pair = tid % pairwise;
    const int bucket = buckets[sample];
    float sg = 0.0f, ng = 0.0f;
    if (bucket >= 0 && static_cast<size_t>(bucket) < stacks) {
        #pragma unroll
        for (size_t out = 0; out < 16; ++out) {
            const float grad = dy[sample * 16 + out];
            if (grad != 0.0f) {
                const size_t weight = (static_cast<size_t>(bucket) * 16 + out) * width + pair;
                sg += grad * w[weight];
                ng += grad * w[weight + pairwise];
            }
        }
    }
    const size_t i = sample * width + pair;
    const float s0 = stm[i], s1 = stm[i + pairwise];
    const float n0 = nstm[i], n1 = nstm[i + pairwise];
    sg *= SFNN_PAIRWISE_SCALE; ng *= SFNN_PAIRWISE_SCALE;
    const float sg0 = crelu_pre_gradient_from_value(s0, sg * s1);
    const float sg1 = crelu_pre_gradient_from_value(s1, sg * s0);
    const float ng0 = crelu_pre_gradient_from_value(n0, ng * n1);
    const float ng1 = crelu_pre_gradient_from_value(n1, ng * n0);
    stm_pre[i] = sg0; stm_pre[i + pairwise] = sg1;
    nstm_pre[i] = ng0; nstm_pre[i + pairwise] = ng1;
    if (sg0 + ng0 != 0.0f) atomicAdd(&bias[pair], sg0 + ng0);
    if (sg1 + ng1 != 0.0f) atomicAdd(&bias[pair + pairwise], sg1 + ng1);
}

extern "C" int bulletou_test_l1_to_ft_f32_gradient(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* dy, BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppI32Buffer* buckets,
    BulletOuCudaCppF32Buffer* activations, BulletOuCudaCppF32Buffer* result, BulletOuCudaCppF32Buffer* bias,
    size_t batch, size_t width, size_t stacks, int fused) {
    const size_t n = batch * width;
    if (!ctx || width % 2 || validate_buffer(ctx, dy, batch * 16, "test L1 dy") ||
        validate_buffer(ctx, weights, stacks * 16 * width, "test L1 weights") ||
        validate_i32_buffer(ctx, buckets, batch, "test L1 buckets") ||
        validate_buffer(ctx, activations, 2 * n, "test FT activations") ||
        validate_buffer(ctx, result, 2 * n, "test FT result") || validate_buffer(ctx, bias, width, "test FT bias")) return -1;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    const unsigned pairs = static_cast<unsigned>((n / 2 + 255) / 256);
    float* dx = nullptr;
    if (fused) {
        sfnn_l1_to_ft_f32_gradient<<<pairs,256,0,ctx->stream>>>(dy->ptr, weights->ptr, buckets->ptr,
            activations->ptr, activations->ptr+n, result->ptr, result->ptr+n, bias->ptr, batch, width, stacks);
    } else {
        cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&dx), n * sizeof(float));
        if (status != cudaSuccess) return fail("test FT intermediate allocation", status);
        bn_l1_input_gradient<16><<<blocks,256,0,ctx->stream>>>(dy->ptr, weights->ptr, nullptr,
            buckets->ptr, dx, batch, width, stacks, 0.0f);
        sfnn_pairwise_l0_pregrad_kernel<<<pairs,256,0,ctx->stream>>>(activations->ptr, activations->ptr+n,
            dx, result->ptr, result->ptr+n, bias->ptr, batch, width, FtSaturationConfig{});
    }
    const int rc = check_kernel_launch("test FP32 fused L1 FT gradient");
    if (dx) cudaFree(dx);
    return rc;
}

extern "C" int bulletou_test_l1_to_ft_half_gradient(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* dy, BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppI32Buffer* buckets,
    BulletOuCudaCppF32Buffer* activations, BulletOuCudaCppF32Buffer* result, BulletOuCudaCppF32Buffer* bias,
    size_t batch, size_t width, size_t stacks, int fused) {
    const size_t n = batch * width;
    if (!ctx || width % 2 || validate_buffer(ctx, dy, batch * 16, "test L1 dy") ||
        validate_buffer(ctx, weights, stacks * 16 * width, "test L1 weights") ||
        validate_i32_buffer(ctx, buckets, batch, "test L1 buckets") ||
        validate_buffer(ctx, activations, 2 * n, "test FT activations") ||
        validate_buffer(ctx, result, 2 * n, "test FT result") || validate_buffer(ctx, bias, width, "test FT bias")) return -1;
    __half *act = nullptr, *out = nullptr;
    float* dx = nullptr;
    cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&act), 2 * n * sizeof(__half));
    if (status != cudaSuccess) return fail("test FT activations allocation", status);
    status = cudaMalloc(reinterpret_cast<void**>(&out), 2 * n * sizeof(__half));
    if (status != cudaSuccess) { cudaFree(act); return fail("test FT gradient allocation", status); }
    status = cudaMalloc(reinterpret_cast<void**>(&dx), n * sizeof(float));
    if (status != cudaSuccess) { cudaFree(out); cudaFree(act); return fail("test L1 gradient allocation", status); }
    constexpr int threads = 256;
    const unsigned blocks = static_cast<unsigned>((n + threads - 1) / threads);
    const unsigned pairs = static_cast<unsigned>((n / 2 + threads - 1) / threads);
    sfnn_test_half_grad_convert<<<blocks,threads,0,ctx->stream>>>(activations->ptr, act, n, 1.0f);
    sfnn_test_half_grad_convert<<<blocks,threads,0,ctx->stream>>>(activations->ptr + n, act + n, n, 1.0f);
    if (fused == 1) {
        sfnn_l1_to_ft_half_gradient<<<pairs,threads,0,ctx->stream>>>(dy->ptr, weights->ptr, buckets->ptr,
            act, activations->ptr, activations->ptr+n, out, bias->ptr, nullptr, batch, width, stacks);
    } else {
        if (fused == 2) {
            sfnn_stacked_affine_backward_kernel<<<blocks,threads,0,ctx->stream>>>(nullptr, dy->ptr, weights->ptr,
                buckets->ptr, dx, nullptr, nullptr, batch, width, 16, stacks, 0);
        } else {
            bn_l1_input_gradient<16><<<blocks,threads,0,ctx->stream>>>(dy->ptr, weights->ptr, nullptr,
                buckets->ptr, dx, batch, width, stacks, 0.0f);
        }
        sfnn_pairwise_l0_pregrad_kernel<<<pairs,threads,0,ctx->stream>>>(activations->ptr, activations->ptr + n,
            dx, nullptr, nullptr, bias->ptr, batch, width, FtSaturationConfig{}, false, out, out + n,
            16384.0f * static_cast<float>(batch), nullptr, act, act + n);
    }
    const float inv_scale = 1.0f / (16384.0f * static_cast<float>(batch));
    sfnn_test_half_grad_decode<<<blocks,threads,0,ctx->stream>>>(out, result->ptr, n, inv_scale);
    sfnn_test_half_grad_decode<<<blocks,threads,0,ctx->stream>>>(out + n, result->ptr + n, n, inv_scale);
    const int rc = check_kernel_launch("test fused L1 FT gradient");
    cudaFree(dx); cudaFree(out); cudaFree(act);
    return rc;
}
struct CompactL1AxisGradient {
    float *weights, *biases;
    size_t stacks, king_dim, hand_dim;
    int king, hand, progress, kh, kp, hp;
    float king_alpha, hand_alpha, progress_alpha, pair_alpha;
    const float* confidence;

    __device__ void add(size_t stack, size_t cell, size_t width, size_t out,
                        size_t outputs, bool bias, float gradient) const {
        size_t ids[8];
        const size_t n=sfnn_factorizer_axis_ids(stack,stacks,king_dim,hand_dim,
            king,hand,progress,kh,kp,hp,ids);
        float alphas[8];
        sfnn_factorizer_axis_alphas(ids,n,stacks,king_dim,hand_dim,kh,kp,hp,
            king_alpha,hand_alpha,progress_alpha,pair_alpha,confidence,alphas);
        for(size_t a=0;a<n;++a) {
            float* dst=bias?biases+ids[a]*outputs+out:weights+ids[a]*width*outputs+cell;
            atomicAdd(dst,alphas[a]*gradient);
        }
    }
};

// Many buckets: invert the sample->bucket map once, then each thread owns
// one (bucket, output, input) cell. Only the shared/axis terms need atomics.
// Add this microbatch's sums directly, not the accumulated master gradients.
__global__ void sfnn_l1_bucket_gather_gradient(
    const float* inputs, const float* dy, const int* offsets, const int* positions,
    float* dw, float* db, float* dfw, float* dfb,
    size_t width, size_t outputs, float shared_alpha, CompactL1AxisGradient axis) {
    const size_t lane = threadIdx.x % 32;
    const size_t out = blockIdx.z * 8 + threadIdx.x / 32;
    const size_t in = static_cast<size_t>(blockIdx.x) * 32 + lane;
    const size_t stack = blockIdx.y;
    if (out >= outputs || in > width) return;
    const bool bias = in == width;
    const int begin = offsets[stack], end = offsets[stack + 1];
    float sum = 0.0f;
    for (int i = begin; i < end; ++i) {
        const size_t sample = static_cast<size_t>(positions[i]);
        const float grad = dy[sample * outputs + out];
        const float value = bias ? 1.0f : inputs[sample * width + in];
        sum += grad * value;
    }
    if (sum == 0.0f) return;
    if (bias) {
        db[stack * outputs + out] += sum;
        if (dfb) atomicAdd(dfb + out, shared_alpha * sum);
    } else {
        dw[(stack * outputs + out) * width + in] += sum;
        if (dfw) atomicAdd(dfw + in * outputs + out, shared_alpha * sum);
    }
    if (axis.weights) axis.add(stack, in * outputs + out, width, out, outputs, bias, sum);
}

// Traverse each bucket's sample list for two adjacent input channels at once.
// Each channel retains its original FP32 accumulation order.
__global__ void sfnn_l1_bucket_gather_gradient2(
    const float* inputs, const float* dy, const int* offsets, const int* positions,
    float* dw, float* db, float* dfw, float* dfb,
    size_t width, size_t outputs, float shared_alpha, CompactL1AxisGradient axis) {
    const size_t lane = threadIdx.x % 32;
    const size_t out = blockIdx.z * 8 + threadIdx.x / 32;
    const size_t in = (static_cast<size_t>(blockIdx.x) * 32 + lane) * 2;
    const size_t stack = blockIdx.y;
    const int begin = offsets[stack], end = offsets[stack + 1];
    // The whole block belongs to one bucket, so this return is uniform and
    // avoids both axis setup and the barrier for buckets absent in the batch.
    if (begin == end) return;
    // Axis IDs and confidence coefficients depend on the bucket, not on the
    // input or output channel. Compute them once for the entire block.
    __shared__ size_t axis_ids[8], axis_count;
    __shared__ float axis_alphas[8];
    if (threadIdx.x == 0) {
        axis_count = axis.weights ? sfnn_factorizer_axis_ids(stack, axis.stacks, axis.king_dim, axis.hand_dim,
            axis.king, axis.hand, axis.progress, axis.kh, axis.kp, axis.hp, axis_ids) : 0;
        if (axis_count) sfnn_factorizer_axis_alphas(axis_ids, axis_count, axis.stacks, axis.king_dim, axis.hand_dim,
            axis.kh, axis.kp, axis.hp, axis.king_alpha, axis.hand_alpha, axis.progress_alpha,
            axis.pair_alpha, axis.confidence, axis_alphas);
    }
    __syncthreads();
    if (out >= outputs || in > width) return;
    const bool bias = in == width;
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int i = begin; i < end; ++i) {
        const size_t sample = static_cast<size_t>(positions[i]);
        const float grad = dy[sample * outputs + out];
        if (bias) sum0 += grad;
        else {
            const float2 values = *reinterpret_cast<const float2*>(inputs + sample * width + in);
            sum0 += grad * values.x;
            sum1 += grad * values.y;
        }
    }
    if (bias) {
        if (sum0 == 0.0f) return;
        db[stack * outputs + out] += sum0;
        if (dfb) atomicAdd(dfb + out, shared_alpha * sum0);
        for (size_t a = 0; a < axis_count; ++a)
            atomicAdd(axis.biases + axis_ids[a] * outputs + out, axis_alphas[a] * sum0);
    } else {
        if (sum0 != 0.0f) {
            dw[(stack * outputs + out) * width + in] += sum0;
            if (dfw) atomicAdd(dfw + in * outputs + out, shared_alpha * sum0);
        }
        if (sum1 != 0.0f) {
            dw[(stack * outputs + out) * width + in + 1] += sum1;
            if (dfw) atomicAdd(dfw + (in + 1) * outputs + out, shared_alpha * sum1);
        }
        for (size_t a = 0; a < axis_count && (sum0 != 0.0f || sum1 != 0.0f); ++a) {
            float* dst = axis.weights + axis_ids[a] * width * outputs + in * outputs + out;
            if (sum0 != 0.0f) atomicAdd(dst, axis_alphas[a] * sum0);
            if (sum1 != 0.0f) atomicAdd(dst + outputs, axis_alphas[a] * sum1);
        }
    }
}

// Exercise the actual two-channel gather with prebuilt bucket lists in GPU tests.
extern "C" int bulletou_test_l1_gather2(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* inputs, BulletOuCudaCppF32Buffer* dy,
    BulletOuCudaCppI32Buffer* offsets, BulletOuCudaCppI32Buffer* positions,
    BulletOuCudaCppF32Buffer* dw, BulletOuCudaCppF32Buffer* db,
    BulletOuCudaCppF32Buffer* dfw, BulletOuCudaCppF32Buffer* dfb,
    size_t batch, size_t width, size_t outputs, size_t stacks, float alpha) {
    if (!ctx || width % 2 || validate_buffer(ctx, inputs, batch * width, "test L1 inputs") ||
        validate_buffer(ctx, dy, batch * outputs, "test L1 dy") ||
        validate_i32_buffer(ctx, offsets, stacks + 1, "test L1 offsets") ||
        validate_i32_buffer(ctx, positions, batch, "test L1 positions") ||
        validate_buffer(ctx, dw, stacks * outputs * width, "test L1 dw") ||
        validate_buffer(ctx, db, stacks * outputs, "test L1 db") ||
        validate_buffer(ctx, dfw, width * outputs, "test L1 shared dw") ||
        validate_buffer(ctx, dfb, outputs, "test L1 shared db")) return -1;
    const CompactL1AxisGradient axis{};
    const dim3 grid(static_cast<unsigned>((width / 2 + 32) / 32),
        static_cast<unsigned>(stacks), static_cast<unsigned>((outputs + 7) / 8));
    sfnn_l1_bucket_gather_gradient2<<<grid, 256, 0, ctx->stream>>>(inputs->ptr, dy->ptr,
        offsets->ptr, positions->ptr, dw->ptr, db->ptr, dfw->ptr, dfb->ptr,
        width, outputs, alpha, axis);
    return check_kernel_launch("test L1 gather");
}

// Diagnostic hook for the king/progress factorizer used by the SGD investigation.
extern "C" int bulletou_test_l1_gather2_king_progress(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* inputs, BulletOuCudaCppF32Buffer* dy,
    BulletOuCudaCppI32Buffer* offsets, BulletOuCudaCppI32Buffer* positions,
    BulletOuCudaCppF32Buffer* dw, BulletOuCudaCppF32Buffer* db,
    BulletOuCudaCppF32Buffer* dfw, BulletOuCudaCppF32Buffer* dfb,
    BulletOuCudaCppF32Buffer* daw, BulletOuCudaCppF32Buffer* dab,
    BulletOuCudaCppF32Buffer* confidence,
    size_t batch, size_t width, size_t outputs, size_t stacks, size_t king_dim,
    float shared_alpha, float king_alpha, float progress_alpha, float pair_alpha) {
    const size_t axis_count=sfnn_factorizer_axis_count(stacks,king_dim,0,1,0,1,0);
    if (!ctx || width%2 || validate_buffer(ctx,inputs,batch*width,"test axis inputs") ||
        validate_buffer(ctx,dy,batch*outputs,"test axis dy") ||
        validate_i32_buffer(ctx,offsets,stacks+1,"test axis offsets") ||
        validate_i32_buffer(ctx,positions,batch,"test axis positions") ||
        validate_buffer(ctx,dw,stacks*outputs*width,"test axis dw") ||
        validate_buffer(ctx,db,stacks*outputs,"test axis db") ||
        validate_buffer(ctx,dfw,width*outputs,"test axis shared dw") ||
        validate_buffer(ctx,dfb,outputs,"test axis shared db") ||
        validate_buffer(ctx,daw,axis_count*width*outputs,"test axis dw") ||
        validate_buffer(ctx,dab,axis_count*outputs,"test axis db") ||
        validate_buffer(ctx,confidence,axis_count,"test axis confidence")) return -1;
    const CompactL1AxisGradient axis={daw->ptr,dab->ptr,stacks,king_dim,0,
        1,0,1,0,1,0,king_alpha,1.0f,progress_alpha,pair_alpha,confidence->ptr};
    const dim3 grid(static_cast<unsigned>((width/2+32)/32),static_cast<unsigned>(stacks),
        static_cast<unsigned>((outputs+7)/8));
    sfnn_l1_bucket_gather_gradient2<<<grid,256,0,ctx->stream>>>(inputs->ptr,dy->ptr,
        offsets->ptr,positions->ptr,dw->ptr,db->ptr,dfw->ptr,dfb->ptr,width,outputs,shared_alpha,axis);
    return check_kernel_launch("test L1 king/progress gather");
}

// No low-precision GEMM or changed gradients; accumulate across BPU as before.
template<int Stacks, bool Axis=false>
__global__ void bn_l1_param_reduce(const float* inputs,const float* dy,const int* buckets,
    float* dw,float* db,float* dfw,float* dfb,size_t batch,size_t width,size_t outputs,
    size_t stacks,float alpha,bool input_major,CompactL1AxisGradient axis={}) {
    size_t lane=threadIdx.x%32,out=blockIdx.z*8+threadIdx.x/32,in=static_cast<size_t>(blockIdx.x)*32+lane;
    if(out>=outputs || in>width)return;
    size_t begin=blockIdx.y*256,end=min(batch,begin+256);
    // One extra input column represents the bias. Keeping a second bucket
    // accumulator array in every lane wastes registers for 31/32 lanes.
    const bool bias=in==width;
    float ws[Stacks]={};
    for(size_t row=begin;row<end;++row) {
        int bucket=buckets[row];
        float grad=dy[row*outputs+out];
        float x=bias?1.0f:inputs[row*width+in];
        #pragma unroll
        for(int s=0;s<Stacks;++s) {
            if(bucket==s && s<stacks) {
                ws[s]+=grad*x;
            }
        }
    }
    float shared_w=0;
    #pragma unroll
    for(int s=0;s<Stacks;++s) {
        if(s<stacks) {
            if(ws[s]!=0)atomicAdd(bias?db+s*outputs+out:dw+(s*outputs+out)*width+in,ws[s]);
            // Scatter this tile's contribution, never the BPU-accumulated
            // residual gradient (which would count earlier microbatches twice).
            if constexpr(Axis) {
                if(ws[s]!=0)axis.add(s,input_major?in*outputs+out:out*width+in,
                    width,out,outputs,bias,ws[s]);
            }
            shared_w+=ws[s];
        }
    }
    if(bias) {
        if(dfb && shared_w!=0)atomicAdd(dfb+out,alpha*shared_w);
    } else if(dfw && shared_w!=0)atomicAdd(dfw+(input_major?in*outputs+out:out*width+in),alpha*shared_w);
}
int launch_sfnn_dense_param_reduce_tiled(
    BulletOuCudaCppContext* ctx,
    const float* inputs,
    const float* activations,
    const float* output_gradients,
    const int* buckets,
    float* weight_gradients,
    float* bias_gradients,
    float* shared_weight_gradients,
    float* shared_bias_gradients,
    float* axis_weight_gradients,
    float* axis_bias_gradients,
    size_t batch,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    int has_shared,
    int shared_weight_input_major,
    int has_axis,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float shared_alpha,
    float king_axis_alpha,
    float hand_axis_alpha,
    float progress_axis_alpha,
    float pair_alpha,
    const float* factorizer_axis_confidences,
    int use_crelu_gradient,
    const char* label) {
    if (batch == 0 || input_dim == 0 || output_dim == 0 || num_stacks == 0) {
        return 0;
    }
    const bool compact_l1 = input_dim >= 1024 && (output_dim == 8 || output_dim == 9 || output_dim == 16);
    const bool bn_l1 = ctx->bn[1].params && input_dim >= 32 &&
        output_dim >= ctx->bn[1].width && output_dim <= ctx->bn[1].width + 1;
    // This is an affine-gradient reduction, not a BN operation. The same
    // coalesced kernel also applies to ordinary/QAT L1. Axis contributions
    // are scattered once per tile/bucket, outside the sample accumulation loop.
    if((bn_l1 || compact_l1) && output_dim<=16 && num_stacks<=16 &&
        use_crelu_gradient==0 && !bn_use_reference()) {
        dim3 grid(static_cast<unsigned>((input_dim+1+31)/32),static_cast<unsigned>((batch+255)/256),
            static_cast<unsigned>((output_dim+7)/8));
        // Keep only the actual small bucket set in registers. The previous
        // 16-bucket accumulator paid for unused buckets on every input row.
        if (has_axis) {
            const CompactL1AxisGradient axis={axis_weight_gradients,axis_bias_gradients,
                num_stacks,factorizer_king_axis_dim,factorizer_hand_axis_dim,
                use_king_axis,use_hand_axis,use_progress_axis,use_king_hand_pair,
                use_king_progress_pair,use_hand_progress_pair,king_axis_alpha,hand_axis_alpha,
                progress_axis_alpha,pair_alpha,factorizer_axis_confidences};
            if(num_stacks<=8) {
                bn_l1_param_reduce<8,true><<<grid,256,0,ctx->stream>>>(inputs,output_gradients,buckets,
                    weight_gradients,bias_gradients,has_shared?shared_weight_gradients:nullptr,
                    has_shared?shared_bias_gradients:nullptr,batch,input_dim,output_dim,num_stacks,
                    shared_alpha,shared_weight_input_major!=0,axis);
            } else if(num_stacks==9) {
                bn_l1_param_reduce<9,true><<<grid,256,0,ctx->stream>>>(inputs,output_gradients,buckets,
                    weight_gradients,bias_gradients,has_shared?shared_weight_gradients:nullptr,
                    has_shared?shared_bias_gradients:nullptr,batch,input_dim,output_dim,num_stacks,
                    shared_alpha,shared_weight_input_major!=0,axis);
            } else {
                bn_l1_param_reduce<16,true><<<grid,256,0,ctx->stream>>>(inputs,output_gradients,buckets,
                    weight_gradients,bias_gradients,has_shared?shared_weight_gradients:nullptr,
                    has_shared?shared_bias_gradients:nullptr,batch,input_dim,output_dim,num_stacks,
                    shared_alpha,shared_weight_input_major!=0,axis);
            }
        } else if (num_stacks<=8) {
            bn_l1_param_reduce<8><<<grid,256,0,ctx->stream>>>(inputs,output_gradients,buckets,
                weight_gradients,bias_gradients,has_shared?shared_weight_gradients:nullptr,
                has_shared?shared_bias_gradients:nullptr,batch,input_dim,output_dim,num_stacks,
                shared_alpha,shared_weight_input_major!=0);
        } else if (num_stacks==9) {
            bn_l1_param_reduce<9><<<grid,256,0,ctx->stream>>>(inputs,output_gradients,buckets,
                weight_gradients,bias_gradients,has_shared?shared_weight_gradients:nullptr,
                has_shared?shared_bias_gradients:nullptr,batch,input_dim,output_dim,num_stacks,
                shared_alpha,shared_weight_input_major!=0);
        } else {
            bn_l1_param_reduce<16><<<grid,256,0,ctx->stream>>>(inputs,output_gradients,buckets,
                weight_gradients,bias_gradients,has_shared?shared_weight_gradients:nullptr,
                has_shared?shared_bias_gradients:nullptr,batch,input_dim,output_dim,num_stacks,
                shared_alpha,shared_weight_input_major!=0);
        }
        return check_kernel_launch(label);
    }
    if (num_stacks <= SFNN_DENSE_REDUCE_ACCUM_MAX_STACKS) {
        const size_t input_tiles = (input_dim + SFNN_DENSE_REDUCE_TILE - 1) / SFNN_DENSE_REDUCE_TILE;
        const size_t output_tiles = (output_dim + SFNN_DENSE_REDUCE_TILE - 1) / SFNN_DENSE_REDUCE_TILE;
        if (input_tiles == 0 || output_tiles == 0 || input_tiles > UINT_MAX / output_tiles) {
            return fail_message("sfnn dense reduce accum tile grid overflow");
        }
        const size_t tile_count = input_tiles * output_tiles;
        if (tile_count > static_cast<size_t>(INT_MAX)) {
            return fail_message("sfnn dense reduce accum x grid too large");
        }
        dim3 grid(
            static_cast<unsigned int>(tile_count),
            sfnn_dense_reduce_split_count(batch),
            1U);
        sfnn_dense_param_reduce_accum_stacks_kernel<<<grid, SFNN_DENSE_REDUCE_THREADS, 0, ctx->stream>>>(
            inputs,
            activations,
            output_gradients,
            buckets,
            weight_gradients,
            bias_gradients,
            shared_weight_gradients,
            shared_bias_gradients,
            axis_weight_gradients,
            axis_bias_gradients,
            batch,
            input_dim,
            output_dim,
            num_stacks,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            has_shared,
            shared_weight_input_major,
            has_axis,
            use_king_axis,
            use_hand_axis,
            use_progress_axis,
            use_king_hand_pair,
            use_king_progress_pair,
            use_hand_progress_pair,
            shared_alpha,
            king_axis_alpha,
            hand_axis_alpha,
            progress_axis_alpha,
            pair_alpha,
            factorizer_axis_confidences,
            use_crelu_gradient);
        if (check_kernel_launch(label) != 0) {
            return -1;
        }
        return 0;
    }
    if (has_axis != 0 || use_king_axis != 0 || use_hand_axis != 0 || use_progress_axis != 0) {
        return fail_message("sfnn dense reduce axis fast path was requested for too many stacks");
    }
    if (num_stacks > SFNN_DENSE_REDUCE_MAX_FAST_STACKS) {
        return fail_message("sfnn dense reduce fast path was requested for too many stacks");
    }
    const size_t input_tiles = (input_dim + SFNN_DENSE_REDUCE_TILE - 1) / SFNN_DENSE_REDUCE_TILE;
    const size_t output_tiles = (output_dim + SFNN_DENSE_REDUCE_TILE - 1) / SFNN_DENSE_REDUCE_TILE;
    if (input_tiles == 0 || output_tiles == 0 || input_tiles > UINT_MAX / output_tiles) {
        return fail_message("sfnn dense reduce tile grid overflow");
    }
    const size_t tile_count = input_tiles * output_tiles;
    if (tile_count > static_cast<size_t>(INT_MAX)) {
        return fail_message("sfnn dense reduce x grid too large");
    }
    if (num_stacks > 65535) {
        return fail_message("sfnn dense reduce z grid too large");
    }
    dim3 grid(
        static_cast<unsigned int>(tile_count),
        sfnn_dense_reduce_split_count(batch),
        static_cast<unsigned int>(num_stacks));
    sfnn_dense_param_reduce_tiled_kernel<<<grid, SFNN_DENSE_REDUCE_THREADS, 0, ctx->stream>>>(
        inputs,
        activations,
        output_gradients,
        buckets,
        weight_gradients,
        bias_gradients,
        shared_weight_gradients,
        shared_bias_gradients,
        batch,
        input_dim,
        output_dim,
        num_stacks,
        has_shared,
        shared_weight_input_major,
        shared_alpha,
        use_crelu_gradient);
    if (check_kernel_launch(label) != 0) {
        return -1;
    }
    return 0;
}

int launch_sfnn_add_saturation_penalty_gradients(
    BulletOuCudaCppContext* ctx,
    const float* weights,
    const float* shared_weights,
    const float* axis_weights,
    float* weight_gradients,
    float* shared_weight_gradients,
    float* axis_weight_gradients,
    const int* dirty_buckets,
    size_t dirty_count,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    int has_shared,
    int shared_weight_input_major,
    int has_axis,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float shared_alpha,
    float king_axis_alpha,
    float hand_axis_alpha,
    float progress_axis_alpha,
    float pair_alpha,
    const float* residual_count_gates,
    const float* factorizer_axis_confidences,
    float weight_scale,
    float threshold,
    float penalty,
    const char* label) {
    if (penalty == 0.0f) {
        return 0;
    }
    if (input_dim == 0 || output_dim == 0 || num_stacks == 0) {
        return fail_message("sfnn saturation penalty dimensions must be non-zero");
    }
    if (!(std::isfinite(weight_scale) && weight_scale > 0.0f)) {
        return fail_message("sfnn saturation penalty weight_scale must be finite and positive");
    }
    if (!(std::isfinite(threshold) && threshold > 0.0f && threshold <= 128.0f)) {
        return fail_message("sfnn saturation penalty threshold must be finite and in (0, 128]");
    }
    if (!(std::isfinite(penalty) && penalty >= 0.0f)) {
        return fail_message("sfnn saturation penalty must be finite and non-negative");
    }
    if (input_dim > SIZE_MAX / output_dim) {
        return fail_message("sfnn saturation penalty weight cell overflow");
    }
    const size_t weight_cell_count = input_dim * output_dim;
    const size_t stack_count = dirty_count == 0 ? num_stacks : dirty_count;
    if (stack_count > SIZE_MAX / weight_cell_count) {
        return fail_message("sfnn saturation penalty total size overflow");
    }
    const size_t total = stack_count * weight_cell_count;
    int blocks = 0;
    constexpr int threads = 256;
    if (block_count_1d(total, threads, &blocks, label) != 0) {
        return -1;
    }
    sfnn_add_saturation_penalty_gradients_kernel<<<blocks, threads, 0, ctx->stream>>>(
        weights,
        shared_weights,
        axis_weights,
        weight_gradients,
        shared_weight_gradients,
        axis_weight_gradients,
        dirty_buckets,
        dirty_count,
        input_dim,
        output_dim,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        has_shared,
        shared_weight_input_major,
        has_axis,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        shared_alpha,
        king_axis_alpha,
        hand_axis_alpha,
        progress_axis_alpha,
        pair_alpha,
        residual_count_gates,
        factorizer_axis_confidences,
        weight_scale,
        threshold,
        penalty);
    if (check_kernel_launch(label) != 0) {
        return -1;
    }
    return 0;
}

int launch_sfnn_add_residual_count_decay_gradients(
    BulletOuCudaCppContext* ctx,
    const float* weights,
    float* gradients,
    const float* decay_by_stack,
    const int* dirty_buckets,
    size_t dirty_count,
    size_t stride,
    size_t num_stacks,
    const char* label) {
    if (stride == 0 || num_stacks == 0) {
        return fail_message("sfnn residual count decay dimensions must be non-zero");
    }
    const size_t stack_count = dirty_count == 0 ? num_stacks : dirty_count;
    if (stack_count > SIZE_MAX / stride) {
        return fail_message("sfnn residual count decay total size overflow");
    }
    const size_t total = stack_count * stride;
    int blocks = 0;
    constexpr int threads = 256;
    if (block_count_1d(total, threads, &blocks, label) != 0) {
        return -1;
    }
    sfnn_add_residual_count_decay_gradients_kernel<<<blocks, threads, 0, ctx->stream>>>(
        weights,
        gradients,
        decay_by_stack,
        dirty_buckets,
        dirty_count,
        stride,
        num_stacks);
    if (check_kernel_launch(label) != 0) {
        return -1;
    }
    return 0;
}

int memset_i32_async(BulletOuCudaCppContext* ctx, int* ptr, size_t len, int value, const char* label) {
    if (len == 0) {
        return 0;
    }
    if (value != 0) {
        return fail_message("memset_i32_async currently supports only zero fills");
    }
    cudaError_t status = cudaMemsetAsync(ptr, 0, len * sizeof(int), ctx->stream);
    if (status != cudaSuccess) {
        return fail(label, status);
    }
    return 0;
}

int ensure_sfnn_inverse_index_scratch(
    BulletOuCudaCppContext* ctx,
    size_t n_features,
    size_t total_entries,
    size_t prefix_blocks) {
    if (prefix_blocks == 0 || prefix_blocks > 1024) {
        return fail_message("SFNN inverse-index prefix block count must be in 1..=1024");
    }
    if (ensure_i32_scratch(
            &ctx->sfnn_inverse_counts,
            &ctx->sfnn_inverse_counts_len,
            n_features,
            "cudaMalloc sfnn inverse counts") != 0 ||
        ensure_i32_scratch(
            &ctx->sfnn_inverse_offsets,
            &ctx->sfnn_inverse_offsets_len,
            n_features + 1,
            "cudaMalloc sfnn inverse offsets") != 0 ||
        ensure_i32_scratch(
            &ctx->sfnn_inverse_block_sums,
            &ctx->sfnn_inverse_block_sums_len,
            prefix_blocks,
            "cudaMalloc sfnn inverse block sums") != 0 ||
        ensure_i32_scratch(
            &ctx->sfnn_inverse_block_offsets,
            &ctx->sfnn_inverse_block_offsets_len,
            prefix_blocks + 1,
            "cudaMalloc sfnn inverse block offsets") != 0 ||
        ensure_i32_scratch(
            &ctx->sfnn_inverse_positions,
            &ctx->sfnn_inverse_positions_len,
            total_entries,
            "cudaMalloc sfnn inverse positions") != 0) {
        return -1;
    }
    return 0;
}

int launch_sfnn_build_inverse_index(
    BulletOuCudaCppContext* ctx,
    const int* indices,
    size_t batch,
    size_t max_active,
    size_t n_features, int* active_rows, bool accumulate, bool mark_new,
    const int* second, const float* factors, float* paired_factors) {
    if ((second && (!factors || !paired_factors || batch % 2)) ||
        (factors && (!batch || batch > INT_MAX || !max_active || max_active > UINT_MAX/batch || n_features > INT_MAX)))
        return fail_message("invalid sampled inverse index");
    constexpr int count_threads = 256;
    constexpr int scan_threads = 1024;
    const size_t total_entries = batch * max_active;
    const size_t prefix_blocks = (n_features + scan_threads - 1) / scan_threads;
    if (ensure_sfnn_inverse_index_scratch(ctx, n_features, total_entries, prefix_blocks) != 0) {
        return -1;
    }

    if (memset_i32_async(ctx, ctx->sfnn_inverse_counts, n_features, 0, "cudaMemsetAsync sfnn inverse counts") != 0) {
        return -1;
    }

    int blocks = 0;
    if (block_count_1d(total_entries, count_threads, &blocks, "sfnn_inverse_feature_counts_kernel") != 0) {
        return -1;
    }
    if (second) {
        sfnn_inverse_sampled_kernel<false,true><<<batch/2,128,0,ctx->stream>>>(
            indices,second,factors,paired_factors,ctx->sfnn_inverse_counts,
            ctx->sfnn_inverse_positions,max_active,n_features);
    } else if (factors) {
        sfnn_inverse_sampled_kernel<false,false><<<batch,128,0,ctx->stream>>>(
            indices,nullptr,factors,nullptr,ctx->sfnn_inverse_counts,
            ctx->sfnn_inverse_positions,max_active,n_features);
    } else {
        sfnn_inverse_feature_counts_kernel<<<blocks, count_threads, 0, ctx->stream>>>(
            indices,
            ctx->sfnn_inverse_counts,
            total_entries,
            max_active,
            n_features);
    }
    if (check_kernel_launch("sfnn_inverse_feature_counts_kernel launch") != 0) {
        return -1;
    }

    sfnn_inverse_prefix_sum_block_local_kernel<<<static_cast<int>(prefix_blocks), scan_threads, 0, ctx->stream>>>(
        ctx->sfnn_inverse_counts,
        ctx->sfnn_inverse_offsets,
        ctx->sfnn_inverse_block_sums,
        n_features);
    if (check_kernel_launch("sfnn_inverse_prefix_sum_block_local_kernel launch") != 0) {
        return -1;
    }
    sfnn_inverse_prefix_sum_small_kernel<<<1, scan_threads, 0, ctx->stream>>>(
        ctx->sfnn_inverse_block_sums,
        ctx->sfnn_inverse_block_offsets,
        prefix_blocks);
    if (check_kernel_launch("sfnn_inverse_prefix_sum_small_kernel launch") != 0) {
        return -1;
    }
    sfnn_inverse_prefix_add_block_offsets_kernel<<<static_cast<int>(prefix_blocks), scan_threads, 0, ctx->stream>>>(
        ctx->sfnn_inverse_offsets,
        ctx->sfnn_inverse_block_offsets,
        n_features,
        prefix_blocks, ctx->sfnn_inverse_counts, active_rows, accumulate, mark_new);
    if (check_kernel_launch("sfnn_inverse_prefix_add_block_offsets_kernel launch") != 0) {
        return -1;
    }

    if (second) {
        sfnn_inverse_sampled_kernel<true,true><<<batch/2,128,0,ctx->stream>>>(
            indices,second,factors,paired_factors,ctx->sfnn_inverse_counts,
            ctx->sfnn_inverse_positions,max_active,n_features);
    } else if (factors) {
        sfnn_inverse_sampled_kernel<true,false><<<batch,128,0,ctx->stream>>>(
            indices,nullptr,factors,nullptr,ctx->sfnn_inverse_counts,
            ctx->sfnn_inverse_positions,max_active,n_features);
    } else {
        sfnn_inverse_scatter_positions_kernel<<<blocks, count_threads, 0, ctx->stream>>>(
            indices,
            ctx->sfnn_inverse_counts,
            ctx->sfnn_inverse_positions,
            total_entries,
            max_active,
            n_features);
    }
    if (check_kernel_launch("sfnn_inverse_scatter_positions_kernel launch") != 0) {
        return -1;
    }

    return 0;
}

int launch_sfnn_inverse_index_for_perspective(
    BulletOuCudaCppContext* ctx, const int* indices,
    const float* pre_gradients, float* l0w_gradients,
    size_t batch, size_t max_active, size_t n_features,
    size_t ft_size, int add_to_existing, const __half* half_gradients=nullptr, float half_inv_scale=1.0f) {
    if (launch_sfnn_build_inverse_index(ctx, indices, batch, max_active, n_features) != 0)
        return -1;
    if (n_features == SFNN_KA2_INPUT_SIZE && ft_size >= 1024 && batch >= 1024) {
        sfnn_ka2_gather_l0w_gradients_kernel<<<
            dim3(static_cast<unsigned>(n_features), static_cast<unsigned>((ft_size + 31) / 32)),
            256, 0, ctx->stream>>>(pre_gradients, ctx->sfnn_inverse_positions,
                ctx->sfnn_inverse_offsets, l0w_gradients, ft_size, add_to_existing);
        return check_kernel_launch("sfnn_ka2_gather_l0w_gradients_kernel launch");
    }
    constexpr int gather_threads = 128;
    const bool bn_fast=ctx->bn[0].params && !bn_use_reference();

    // A block covers four independent feature rows. This reduces the number of
    // tiny blocks in the large HalfKA_hm2 FT while retaining each element's
    // summation order. Empty rows can be skipped when accumulating: their
    // contribution is zero and the previous minibatch gradient must remain.
    const bool hm2_gather = sfnn_hm2_or_cyf_base(n_features) &&
        (ft_size == 2304 || (ft_size == 1536 && half_gradients) || (ft_size == 1024 && (half_gradients || !ctx->bn[0].params))) && batch >= 1024
        && std::getenv("BULLETOU_HM2_FT_GATHER_REFERENCE") == nullptr;
    if (hm2_gather) {
        dim3 block(64, 4);
        dim3 grid(static_cast<unsigned>((n_features + 3) / 4), static_cast<unsigned>((ft_size + 63) / 64));
        if (half_gradients != nullptr) {
            dim3 pair_grid(static_cast<unsigned>((n_features + 3) / 4), static_cast<unsigned>((ft_size + 127) / 128));
            sfnn_half_grad_gather2<<<pair_grid, block, 0, ctx->stream>>>(half_gradients,
                ctx->sfnn_inverse_positions, ctx->sfnn_inverse_offsets, l0w_gradients, n_features, ft_size, half_inv_scale);
            return check_kernel_launch("sfnn hm2 FP16 FT gather launch");
        }
        sfnn_inverse_gather_l0w_gradients_kernel<<<grid, block, 0, ctx->stream>>>(
            pre_gradients, ctx->sfnn_inverse_positions, ctx->sfnn_inverse_offsets,
            l0w_gradients, n_features, ft_size, add_to_existing, true);
        return check_kernel_launch("sfnn hm2 FT gather launch");
    }

    dim3 gather_grid(
        static_cast<unsigned int>(n_features),
        static_cast<unsigned int>((ft_size + gather_threads - 1) / gather_threads),
        1);
    sfnn_inverse_gather_l0w_gradients_kernel<<<gather_grid, gather_threads, 0, ctx->stream>>>(
        pre_gradients,
        ctx->sfnn_inverse_positions,
        ctx->sfnn_inverse_offsets,
        l0w_gradients,
        n_features,
        ft_size,
        add_to_existing,bn_fast);
    if (check_kernel_launch("sfnn_inverse_gather_l0w_gradients_kernel launch") != 0) {
        return -1;
    }
    return 0;
}

int launch_sfnn_apply_residual_count_gates_to_gradients(
    BulletOuCudaCppContext* ctx,
    float* gradients,
    const float* gates,
    const int* dirty_buckets,
    size_t dirty_count,
    size_t stride,
    size_t num_stacks,
    const char* label) {
    if (stride == 0 || num_stacks == 0) {
        return fail_message("sfnn residual count gate dimensions must be non-zero");
    }
    const size_t stack_count = dirty_count == 0 ? num_stacks : dirty_count;
    if (stack_count > SIZE_MAX / stride) {
        return fail_message("sfnn residual count gate total size overflow");
    }
    const size_t total = stack_count * stride;
    int blocks = 0;
    constexpr int threads = 256;
    if (block_count_1d(total, threads, &blocks, label) != 0) {
        return -1;
    }
    sfnn_apply_residual_count_gates_to_gradients_kernel<<<blocks, threads, 0, ctx->stream>>>(
        gradients,
        gates,
        dirty_buckets,
        dirty_count,
        stride,
        num_stacks);
    if (check_kernel_launch(label) != 0) {
        return -1;
    }
    return 0;
}

int launch_ft_guard_fused_prepare(BulletOuCudaCppContext* ctx,
    const float* a,const float* b,float* gb,size_t batch,size_t ft);

int prepare_sfnn_ft_half_gradients(BulletOuCudaCppContext* ctx, size_t half_len) {
    if (ctx->sfnn_ft_half_grad_clipped == nullptr) {
        cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&ctx->sfnn_ft_half_grad_clipped), 2 * sizeof(unsigned long long));
        if (status != cudaSuccess) return fail("FT FP16 gradient counter allocation", status);
        status = cudaMemsetAsync(ctx->sfnn_ft_half_grad_clipped, 0, 2 * sizeof(unsigned long long), ctx->stream);
        if (status != cudaSuccess) return fail("FT FP16 gradient counter initialization", status);
    }
    if (ctx->sfnn_ft_half_grads_len < 2 * half_len) {
        if (ctx->sfnn_ft_half_grads != nullptr) cudaFree(ctx->sfnn_ft_half_grads);
        ctx->sfnn_ft_half_grads = nullptr;
        ctx->sfnn_ft_half_grads_len = 0;
        const cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&ctx->sfnn_ft_half_grads), 2 * half_len * sizeof(__half));
        if (status != cudaSuccess) return fail("FT FP16 gradient allocation", status);
        ctx->sfnn_ft_half_grads_len = 2 * half_len;
    }
    return 0;
}

int launch_sfnn_inverse_index_l0_backward(
    BulletOuCudaCppContext* ctx,
    const int* stm_indices,
    const int* nstm_indices,
    const float* stm_l0,
    const float* nstm_l0,
    const float* combined_gradients,
    float* stm_l0_pre_gradients,
    float* nstm_l0_pre_gradients,
    float* l0w_gradients,
    float* l0b_gradients,
    size_t batch,
    size_t max_active,
    size_t input_size,
    size_t ft_size, float ft_factorizer_alpha, bool prepared_l1_gradients = false) {
    constexpr int threads = 256;
    int blocks = 0;
    if(launch_ft_guard_fused_prepare(ctx,stm_l0,nstm_l0,l0b_gradients,batch,ft_size)) return -1;
    const bool half_grad = ctx->sfnn_ft_fp16 && !ctx->bn[0].params && !ctx->ft_guard.weights &&
        (sfnn_hm2_or_cyf_base(input_size) || sfnn_hm2_or_cyf_base(sfnn_ft_factorized_base(input_size))) &&
        (ft_size == 2304 || ft_size == 1536 || ft_size == 1024) && batch >= 1024 &&
        std::getenv("BULLETOU_HM2_FT_GATHER_REFERENCE") == nullptr && ctx->sfnn_ft_fp16_grad;
    if (ctx->sfnn_ft_fp16_grad && !half_grad) return fail_message("FT FP16 gradients requested for an unsupported training path");
    const size_t half_len = batch * ft_size;
    if (half_grad && prepare_sfnn_ft_half_gradients(ctx, half_len)) return -1;
    const bool cached_activations = half_grad && ctx->sfnn_ft_fp16_act &&
        ctx->sfnn_ft_half_activation_stm_owner == stm_l0 &&
        ctx->sfnn_ft_half_activation_nstm_owner == nstm_l0 && ctx->sfnn_ft_half_activation_batch == batch;
    const float half_scale = 16384.0f * static_cast<float>(batch);
    if (!prepared_l1_gradients) {
    if (block_count_1d(batch * (ft_size / 2), threads, &blocks, "sfnn_pairwise_l0_pregrad_kernel") != 0) {
        return -1;
    }
    sfnn_pairwise_l0_pregrad_kernel<<<blocks, threads, 0, ctx->stream>>>(
        stm_l0,
        nstm_l0,
        combined_gradients,
        stm_l0_pre_gradients,
        nstm_l0_pre_gradients,
        l0b_gradients,
        batch,
        ft_size, ctx->ft_guard, ctx->bn[0].params != nullptr,
        half_grad ? ctx->sfnn_ft_half_grads : nullptr,
        half_grad ? ctx->sfnn_ft_half_grads + half_len : nullptr, half_scale,
        half_grad ? ctx->sfnn_ft_half_grad_clipped : nullptr,
        cached_activations ? ctx->sfnn_ft_half_activations : nullptr,
        cached_activations ? ctx->sfnn_ft_half_activations + half_len : nullptr);
    if (check_kernel_launch("sfnn_pairwise_l0_pregrad_kernel launch") != 0) {
        return -1;
    }
    }

    if(ctx->bn[0].params) {
        const bool fused=!bn_use_reference();
        if(bn_backward_bound(ctx,0,stm_l0_pre_gradients,nstm_l0_pre_gradients,nullptr,batch,ft_size,fused?l0b_gradients:nullptr))return -1;
        if(!fused) bn_bias_sum_bound(ctx,stm_l0_pre_gradients,nstm_l0_pre_gradients,l0b_gradients,batch,ft_size);
        if(check_kernel_launch("BN FT bias backward"))return -1;
    }
    size_t n_features = input_size;
    const size_t factorized_ft_base = sfnn_ft_factorized_base(input_size);
    if (factorized_ft_base != 0) n_features = factorized_ft_base;

    // Training accumulates across mini-batches. Gradients are cleared at runner
    // initialization / optimizer update, not at the first perspective of each batch.
    if (launch_sfnn_inverse_index_for_perspective(
            ctx,
            stm_indices,
            stm_l0_pre_gradients,
            l0w_gradients,
            batch,
            max_active,
            n_features,
            ft_size,
            1, half_grad ? ctx->sfnn_ft_half_grads : nullptr, 1.0f / half_scale) != 0 ||
        launch_sfnn_inverse_index_for_perspective(
            ctx,
            nstm_indices,
            nstm_l0_pre_gradients,
            l0w_gradients,
            batch,
            max_active,
            n_features,
            ft_size,
            1, half_grad ? ctx->sfnn_ft_half_grads + half_len : nullptr, 1.0f / half_scale) != 0) {
        return -1;
    }

    if (factorized_ft_base != 0) {
        constexpr int gather_threads = 128;
        dim3 reduce_grid(
            static_cast<unsigned int>(SFNN_HALFKA2_PIECE_INPUTS),
            static_cast<unsigned int>((ft_size + gather_threads - 1) / gather_threads),
            1);
        sfnn_reduce_halfka2_virtual_l0w_gradients_kernel<<<reduce_grid, gather_threads, 0, ctx->stream>>>(
            l0w_gradients,
            ft_size, ft_factorizer_alpha, factorized_ft_base);
        if (check_kernel_launch("sfnn_reduce_halfka2_virtual_l0w_gradients_kernel launch") != 0) {
            return -1;
        }
    }

    return 0;
}

int launch_sfnn_backward_kernels(
    BulletOuCudaCppContext* ctx,
    size_t input_size,
    size_t ft_size,
    size_t l1_hidden,
    int l1_skip,
    size_t l2_size,
    size_t num_stacks,
    size_t l1_group_count,
    size_t l1_common_size,
    size_t l1_shard_size,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    size_t batch,
    size_t max_active,
    const int* stm_indices,
    const int* nstm_indices,
    const int* buckets,
    const float* stm_l0,
    const float* nstm_l0,
    const float* combined,
    const float* l1,
    const float* l2_input,
    const float* l2,
    const float* l1w,
    const float* qat_l1w,
    const float* l1fw,
    int has_l1f,
    const float* l1axw,
    int has_l1ax,
    const float* l2w,
    const float* l2fw,
    int has_l2f,
    const float* l2axw,
    int has_l2ax,
    const float* l3w,
    const float* l3fw,
    int has_l3f,
    const float* l3axw,
    int has_l3ax,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float ft_factorizer_alpha,
    float factorizer_shared_alpha,
    float factorizer_king_axis_alpha,
    float factorizer_hand_axis_alpha,
    float factorizer_progress_axis_alpha,
    float factorizer_pair_alpha,
    const float* residual_count_gates,
    const float* factorizer_axis_confidences,
    const float* mean_output_gradients,
    float* l2_gradients,
    float* l1_gradients,
    float* l2_input_gradients,
    float* combined_gradients,
    float* stm_l0_gradients,
    float* nstm_l0_gradients,
    float* stm_l0_pre_gradients,
    float* nstm_l0_pre_gradients,
    float* l0w_gradients,
    float* l0b_gradients,
    float* l1w_gradients,
    float* l1b_gradients,
    float* l1fw_gradients,
    float* l1fb_gradients,
    float* l1axw_gradients,
    float* l1axb_gradients,
    float* l2w_gradients,
    float* l2b_gradients,
    float* l2fw_gradients,
    float* l2fb_gradients,
    float* l2axw_gradients,
    float* l2axb_gradients,
    float* l3w_gradients,
    float* l3b_gradients,
    float* l3fw_gradients,
    float* l3fb_gradients,
    float* l3axw_gradients,
    float* l3axb_gradients,
    int zero_parameter_gradients,
    int fuse_pairwise_l0,
    float* profile_ms,
    size_t profile_ms_len,
    const float* entry_weights = nullptr) {
    if (validate_sfnn_shape(
            input_size,
            ft_size,
            l1_hidden,
            l1_skip,
            l2_size,
            num_stacks,
            l1_group_count,
            l1_common_size,
            l1_shard_size,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            batch,
            max_active) != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }

    const size_t l1_out = sfnn_l1_out_for_shape(l1_hidden, l1_skip);
    const size_t l2_in = l1_hidden * 2;
    const bool common_shard_l1 = sfnn_is_common_shard_l1_shape(l1_common_size, l1_shard_size);
    const bool grouped_l1 = !common_shard_l1 && sfnn_is_grouped_l1_shape(l1_group_count);
    const bool dense_param_reduce_accum_path = num_stacks <= SFNN_DENSE_REDUCE_ACCUM_MAX_STACKS;
    const bool dense_param_reduce_fast_path =
        dense_param_reduce_accum_path ||
        (num_stacks <= SFNN_DENSE_REDUCE_MAX_FAST_STACKS &&
         has_l1ax == 0 && has_l2ax == 0 && has_l3ax == 0 &&
         use_king_axis == 0 && use_hand_axis == 0);
    constexpr int threads = 256;
    int blocks = 0;
    SfnnBackwardProfileEvents profile;
    if (profile.init(ctx, profile_ms, profile_ms_len) != 0) {
        return -1;
    }

    if (zero_parameter_gradients != 0) {
        if (launch_zero_sfnn_backward_parameter_gradients(
                ctx,
                input_size,
                ft_size,
                l1_hidden,
                l1_skip,
                l2_size,
                num_stacks,
                l1_group_count,
                l1_common_size,
                l1_shard_size,
                factorizer_king_axis_dim,
                factorizer_hand_axis_dim,
                use_progress_axis,
                use_king_hand_pair,
                use_king_progress_pair,
                use_hand_progress_pair,
                l0w_gradients,
                l0b_gradients,
                l1w_gradients,
                l1b_gradients,
                l1fw_gradients,
                l1fb_gradients,
                l1axw_gradients,
                l1axb_gradients,
                l2w_gradients,
                l2b_gradients,
                l2fw_gradients,
                l2fb_gradients,
                l2axw_gradients,
                l2axb_gradients,
                l3w_gradients,
                l3b_gradients,
                l3fw_gradients,
                l3fb_gradients,
                l3axw_gradients,
                l3axb_gradients,
                1) != 0) {
            return -1;
        }
    }
    if (profile.record(1, ctx, "SFNN backward profile after zero") != 0) {
        return -1;
    }

    size_t l3_threads = std::max(batch * l2_size, batch * l1_out);
    l3_threads = std::max(l3_threads, batch);
    if (block_count_1d(l3_threads, threads, &blocks, "sfnn_stacked_l3_backward_kernel") != 0) {
        return -1;
    }
    // The scatter path accumulates each microbatch directly into shared/axis
    // gradients; folding cumulative stack gradients here would count older
    // microbatches repeatedly when batches_per_update is greater than one.
    sfnn_stacked_l3_backward_kernel<<<blocks, threads, 0, ctx->stream>>>(
        l2,
        mean_output_gradients,
        l3w,
        l3fw,
        l3axw,
        buckets,
        l2_gradients,
        l1_gradients,
        l3w_gradients,
        l3b_gradients,
        l3fw_gradients,
        l3fb_gradients,
        l3axw_gradients,
        l3axb_gradients,
        batch,
        l2_size,
        l1_out,
        l1_skip,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        has_l3f,
        has_l3ax,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        factorizer_shared_alpha,
        factorizer_king_axis_alpha,
        factorizer_hand_axis_alpha,
        factorizer_progress_axis_alpha,
        factorizer_pair_alpha,
        residual_count_gates,
        factorizer_axis_confidences,
        dense_param_reduce_fast_path ? 0 : 1,
        dense_param_reduce_fast_path ? 0 : 1);
    if (check_kernel_launch("sfnn_stacked_l3_backward_kernel launch") != 0) {
        return -1;
    }

    if (dense_param_reduce_fast_path) {
        if (launch_sfnn_dense_param_reduce_tiled(
                ctx,
                l2,
                nullptr,
                mean_output_gradients,
                buckets,
                l3w_gradients,
                l3b_gradients,
                has_l3f != 0 ? l3fw_gradients : nullptr,
                has_l3f != 0 ? l3fb_gradients : nullptr,
                has_l3ax != 0 ? l3axw_gradients : nullptr,
                has_l3ax != 0 ? l3axb_gradients : nullptr,
                batch,
                l2_size,
                1,
                num_stacks,
                factorizer_king_axis_dim,
                factorizer_hand_axis_dim,
                has_l3f,
                0,
                has_l3ax,
                use_king_axis,
                use_hand_axis,
                use_progress_axis,
                use_king_hand_pair,
                use_king_progress_pair,
                use_hand_progress_pair,
                factorizer_shared_alpha,
                factorizer_king_axis_alpha,
                factorizer_hand_axis_alpha,
                factorizer_progress_axis_alpha,
                factorizer_pair_alpha,
                factorizer_axis_confidences,
                0,
                "sfnn dense reduce L3 params") != 0) {
            return -1;
        }
    }
    if (profile.record(2, ctx, "SFNN backward profile after L3") != 0) {
        return -1;
    }

    if(ctx->dense_qat) {
        int qat_blocks=0;
        if(block_count_1d(batch*l2_size,threads,&qat_blocks,"dense QAT L2 STE"))return -1;
        dense_qat_l2_ste_kernel<<<qat_blocks,threads,0,ctx->stream>>>(ctx->dense_qat_l2_raw,
            ctx->dense_qat_l2_bias,buckets,l2_gradients,batch*l2_size,l2_size,num_stacks);
        if(check_kernel_launch("dense QAT L2 STE"))return -1;
    }

    if(ctx->bn[2].params) {
        // Apply clamp derivative once, then full BN derivative. Downstream
        // affine backward must not apply the clamp derivative a second time.
        dense_crelu_pre_gradient_kernel<<<static_cast<unsigned>((batch*l2_size+255)/256),256,0,ctx->stream>>>(l2,l2_gradients,batch,l2_size);
        if(check_kernel_launch("BN L2 clamp backward"))return -1;
        if(bn_backward_bound(ctx,2,l2_gradients,nullptr,buckets,batch,l2_size))return -1;
    }
    size_t l2_threads = dense_param_reduce_fast_path
        ? batch * l2_in
        : std::max(batch * l2_in, batch * l2_in * l2_size);
    if (!dense_param_reduce_fast_path) {
        l2_threads = std::max(l2_threads, batch * l2_size);
    }
    if (block_count_1d(l2_threads, threads, &blocks, "sfnn_stacked_crelu_backward_kernel") != 0) {
        return -1;
    }
    sfnn_stacked_crelu_backward_kernel<<<blocks, threads, 0, ctx->stream>>>(
        l2_input,
        l2,
        l2_gradients,
        l2w,
        l2fw,
        l2axw,
        buckets,
        l2_input_gradients,
        l2w_gradients,
        l2b_gradients,
        l2fw_gradients,
        l2fb_gradients,
        l2axw_gradients,
        l2axb_gradients,
        batch,
        l2_in,
        l2_size,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        has_l2f,
        has_l2ax,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        factorizer_shared_alpha,
        factorizer_king_axis_alpha,
        factorizer_hand_axis_alpha,
        factorizer_progress_axis_alpha,
        factorizer_pair_alpha,
        residual_count_gates,
        factorizer_axis_confidences,
        dense_param_reduce_fast_path ? 0 : 1,
        dense_param_reduce_fast_path ? 0 : 1, ctx->bn[2].params != nullptr || ctx->dense_qat);
    if (check_kernel_launch("sfnn_stacked_crelu_backward_kernel launch") != 0) {
        return -1;
    }

    if (dense_param_reduce_fast_path) {
        if (launch_sfnn_dense_param_reduce_tiled(
                ctx,
                l2_input,
                l2,
                l2_gradients,
                buckets,
                l2w_gradients,
                l2b_gradients,
                has_l2f != 0 ? l2fw_gradients : nullptr,
                has_l2f != 0 ? l2fb_gradients : nullptr,
                has_l2ax != 0 ? l2axw_gradients : nullptr,
                has_l2ax != 0 ? l2axb_gradients : nullptr,
                batch,
                l2_in,
                l2_size,
                num_stacks,
                factorizer_king_axis_dim,
                factorizer_hand_axis_dim,
                has_l2f,
                0,
                has_l2ax,
                use_king_axis,
                use_hand_axis,
                use_progress_axis,
                use_king_hand_pair,
                use_king_progress_pair,
                use_hand_progress_pair,
                factorizer_shared_alpha,
                factorizer_king_axis_alpha,
                factorizer_hand_axis_alpha,
                factorizer_progress_axis_alpha,
                factorizer_pair_alpha,
                factorizer_axis_confidences,
                (ctx->bn[2].params || ctx->dense_qat) ? 0 : 1,
                "sfnn dense reduce L2 params") != 0) {
            return -1;
        }
    }
    if (profile.record(3, ctx, "SFNN backward profile after L2") != 0) {
        return -1;
    }

    if (block_count_1d(batch * l1_out, threads, &blocks, "sfnn_l2_input_backward_kernel") != 0) {
        return -1;
    }
    sfnn_l2_input_backward_kernel<<<blocks, threads, 0, ctx->stream>>>(
        l1, l2_input, l2_input_gradients, l1_gradients, batch, l1_hidden, l1_skip,
        buckets, ctx->dense_qat ? ctx->dense_qat_l1_raw : nullptr,
        ctx->dense_qat ? ctx->dense_qat_l1_master_bias : nullptr,
        ctx->dense_qat ? ctx->dense_qat_l1_bias : nullptr, num_stacks);
    if (check_kernel_launch("sfnn_l2_input_backward_kernel launch") != 0) {
        return -1;
    }
    if(bn_backward_bound(ctx,1,l1_gradients,nullptr,buckets,batch,l1_out))return -1;
    if (const char* raw = std::getenv("BULLETOU_EXPERIMENT_L1_MEAN_PENALTY")) {
        char* end = nullptr;
        float strength = std::strtof(raw, &end);
        if (end == raw || *end != '\0' || !std::isfinite(strength) || strength < 0.0f || num_stacks > 256) {
            return fail_message("invalid experimental L1 mean penalty (limited to <=256 stacks)");
        }
        static bool announced = false;
        if (!announced) {
            std::fprintf(stderr,"  EXPERIMENT L1 mean penalty = %g, mean threshold=0.9; auxiliary loss excluded from reported task loss\n",strength);
            announced = true;
        }
        if (strength > 0.0f) {
            if (!entry_weights) return fail_message("experimental mean penalty requires explicit entry weights; this backward path is unsupported");
            experiment_l1_mean_penalty<<<num_stacks*l1_hidden,256,0,ctx->stream>>>(
                l1,buckets,entry_weights,l1_gradients,batch,l1_hidden,l1_out,strength);
            if (check_kernel_launch("experimental L1 mean penalty") != 0) return -1;
        }
    }
    if (profile.record(4, ctx, "SFNN backward profile after L2 input") != 0) {
        return -1;
    }

    bool prepared_l1_gradients = false;
    const bool can_fuse_l1_ft_half = fuse_pairwise_l0 && ctx->sfnn_ft_fp16 && ctx->sfnn_ft_fp16_grad &&
        ctx->sfnn_ft_fp16_act && !ctx->bn[0].params && !ctx->ft_guard.weights &&
        ctx->sfnn_ft_half_activation_stm_owner == stm_l0 &&
        ctx->sfnn_ft_half_activation_nstm_owner == nstm_l0 && ctx->sfnn_ft_half_activation_batch == batch &&
        (input_size == SFNN_HALFKA_HM2_BASE_INPUT_SIZE ||
         input_size == SFNN_HALFKA_HM2_BASE_INPUT_SIZE + SFNN_HALFKA2_PIECE_INPUTS) &&
        (ft_size == 2304 || ft_size == 1536) && batch >= 1024 && l1_out == 16 &&
        std::getenv("BULLETOU_HM2_FT_GATHER_REFERENCE") == nullptr &&
        std::getenv("BULLETOU_FUSED_L1_FT_REFERENCE") == nullptr;
    const bool can_fuse_l1_ft_f32 = fuse_pairwise_l0 && !ctx->sfnn_ft_fp16_grad &&
        !ctx->bn[0].params && !ctx->ft_guard.weights &&
        (input_size == SFNN_HALFKA_HM2_BASE_INPUT_SIZE ||
         input_size == SFNN_HALFKA_HM2_BASE_INPUT_SIZE + SFNN_HALFKA2_PIECE_INPUTS) && (ft_size == 1536 || ft_size == 2304) && batch >= 1024 && l1_out == 16 &&
        std::getenv("BULLETOU_HM2_FT_GATHER_REFERENCE") == nullptr &&
        std::getenv("BULLETOU_FUSED_L1_FT_REFERENCE") == nullptr;
    const bool can_fuse_l1_ft = can_fuse_l1_ft_half || can_fuse_l1_ft_f32;
    const auto launch_l1_ft = [&](const float* effective_weights) -> int {
        int fused_blocks = 0;
        if (block_count_1d(batch * (ft_size / 2), threads, &fused_blocks, "fused L1 FT gradient")) return -1;
        if (can_fuse_l1_ft_half) {
            if (prepare_sfnn_ft_half_gradients(ctx, batch * ft_size)) return -1;
            sfnn_l1_to_ft_half_gradient<<<fused_blocks, threads, 0, ctx->stream>>>(
            l1_gradients, effective_weights, buckets, ctx->sfnn_ft_half_activations,
            stm_l0, nstm_l0, ctx->sfnn_ft_half_grads, l0b_gradients, ctx->sfnn_ft_half_grad_clipped, batch, ft_size, num_stacks);
        } else {
            sfnn_l1_to_ft_f32_gradient<<<fused_blocks, threads, 0, ctx->stream>>>(
                l1_gradients, effective_weights, buckets, stm_l0, nstm_l0,
                stm_l0_pre_gradients, nstm_l0_pre_gradients, l0b_gradients, batch, ft_size, num_stacks);
        }
        if (check_kernel_launch("fused L1 FT gradient")) return -1;
        prepared_l1_gradients = true;
        return 0;
    };

    if (common_shard_l1 && !has_l1f && !has_l1ax && !qat_l1w) {
        const size_t group_output = l1_out / l1_group_count;
        const size_t row_input = l1_common_size + l1_shard_size;
        size_t l1_threads = std::max(batch * ft_size, batch * l1_out * row_input);
        l1_threads = std::max(l1_threads, batch * l1_out);
        if (block_count_1d(l1_threads, threads, &blocks, "sfnn_common_shard_l1_backward_kernel") != 0) {
            return -1;
        }
        sfnn_common_shard_l1_backward_kernel<<<blocks, threads, 0, ctx->stream>>>(
            combined,
            l1_gradients,
            l1w,
            buckets,
            combined_gradients,
            l1w_gradients,
            l1b_gradients,
            batch,
            ft_size,
            l1_out,
            num_stacks,
            l1_group_count,
            l1_common_size,
            l1_shard_size,
            group_output);
        if (check_kernel_launch("sfnn_common_shard_l1_backward_kernel launch") != 0) {
            return -1;
        }
    } else if (grouped_l1 && !has_l1f && !has_l1ax && !qat_l1w) {
        const size_t group_input = ft_size / l1_group_count;
        const size_t group_output = l1_out / l1_group_count;
        size_t l1_threads = std::max(batch * ft_size, batch * ft_size * group_output);
        l1_threads = std::max(l1_threads, batch * l1_out);
        if (block_count_1d(l1_threads, threads, &blocks, "sfnn_grouped_l1_backward_kernel") != 0) {
            return -1;
        }
        sfnn_grouped_l1_backward_kernel<<<blocks, threads, 0, ctx->stream>>>(
            combined,
            l1_gradients,
            l1w,
            buckets,
            combined_gradients,
            l1w_gradients,
            l1b_gradients,
            batch,
            ft_size,
            l1_out,
            num_stacks,
            l1_group_count,
            group_input,
            group_output);
        if (check_kernel_launch("sfnn_grouped_l1_backward_kernel launch") != 0) {
            return -1;
        }
    } else if (common_shard_l1 || grouped_l1 || has_l1f != 0 || has_l1ax != 0) {
        const bool compact=common_shard_l1 || grouped_l1;
        // The 8-bucket inverse gather is faster on the tested RTX 4090 at the
        // release benchmark's batch/widths. Keep the existing reduction on
        // other devices and shapes until they have been measured separately.
        const bool gather8_shape = !compact && !ctx->bn[1].params && qat_l1w &&
            has_l1f && !has_l1ax && !residual_count_gates && num_stacks == 8 &&
            batch == 65536 && (ft_size == 1536 || ft_size == 2304) && l1_out == 16;
        if (gather8_shape && ctx->l1_gather8_supported < 0) {
            cudaDeviceProp properties{};
            const cudaError_t status = cudaGetDeviceProperties(&properties, ctx->device);
            if (status != cudaSuccess) return fail("query L1 gather device", status);
            ctx->l1_gather8_supported = std::strcmp(properties.name, "NVIDIA GeForce RTX 4090") == 0;
        }
        const bool gather8 = gather8_shape && ctx->l1_gather8_supported == 1;
        const bool bucket_gather = !compact && !ctx->bn[1].params && !bn_use_reference()
            && qat_l1w && (num_stacks == 648 || num_stacks == 3528 || gather8) && batch >= 1024 && l1_out == 16
            && std::getenv("BULLETOU_L1_BUCKET_GATHER_DISABLE") == nullptr;
        if (bucket_gather) {
            if (launch_sfnn_build_inverse_index(ctx, buckets, batch, 1, num_stacks) != 0) return -1;
            if (can_fuse_l1_ft) {
                if (launch_l1_ft(qat_l1w)) return -1;
            } else {
                int input_blocks = 0;
                if (block_count_1d(batch * ft_size, threads, &input_blocks, "sfnn L1 input gradient") != 0) return -1;
                bn_l1_input_gradient<16><<<input_blocks, threads, 0, ctx->stream>>>(
                    l1_gradients, qat_l1w, nullptr, buckets, combined_gradients, batch, ft_size, num_stacks, 1.0f);
                if (check_kernel_launch("sfnn L1 input gradient") != 0) return -1;
            }
            const CompactL1AxisGradient axis={has_l1ax ? l1axw_gradients : nullptr,
                has_l1ax ? l1axb_gradients : nullptr, num_stacks, factorizer_king_axis_dim, factorizer_hand_axis_dim,
                use_king_axis, use_hand_axis, use_progress_axis, use_king_hand_pair, use_king_progress_pair,
                use_hand_progress_pair, factorizer_king_axis_alpha, factorizer_hand_axis_alpha,
                factorizer_progress_axis_alpha, factorizer_pair_alpha, factorizer_axis_confidences};
            const bool vector2 = (axis.weights || gather8) && (ft_size % 2 == 0) &&
                std::getenv("BULLETOU_L1_BUCKET_GATHER_REFERENCE") == nullptr;
            const dim3 grid(static_cast<unsigned>(((vector2 ? ft_size / 2 : ft_size) + 32) / 32),
                static_cast<unsigned>(num_stacks), static_cast<unsigned>((l1_out + 7) / 8));
            if (vector2) sfnn_l1_bucket_gather_gradient2<<<grid, 256, 0, ctx->stream>>>(
                combined, l1_gradients, ctx->sfnn_inverse_offsets, ctx->sfnn_inverse_positions,
                l1w_gradients, l1b_gradients, has_l1f ? l1fw_gradients : nullptr,
                has_l1f ? l1fb_gradients : nullptr, ft_size, l1_out, factorizer_shared_alpha, axis);
            else sfnn_l1_bucket_gather_gradient<<<grid, 256, 0, ctx->stream>>>(
                combined, l1_gradients, ctx->sfnn_inverse_offsets, ctx->sfnn_inverse_positions,
                l1w_gradients, l1b_gradients, has_l1f ? l1fw_gradients : nullptr,
                has_l1f ? l1fb_gradients : nullptr, ft_size, l1_out, factorizer_shared_alpha, axis);
            if (check_kernel_launch("sfnn L1 bucket gather gradient") != 0) return -1;
        } else {
        const bool reduce_l1_params = !compact && dense_param_reduce_fast_path;
        size_t l1_threads = reduce_l1_params ? batch * ft_size : std::max(batch * ft_size, batch * ft_size * l1_out);
        if (!reduce_l1_params) {
            l1_threads = std::max(l1_threads, batch * l1_out);
        }
        if (block_count_1d(l1_threads, threads, &blocks, "sfnn_factorized_l1_backward_kernel") != 0) {
            return -1;
        }
        const bool compact_input_fast=!compact && (ctx->bn[1].params || ft_size >= 1024) && !bn_use_reference() &&
            reduce_l1_params && (has_l1ax==0 || qat_l1w) &&
            (!residual_count_gates || qat_l1w) && (l1_out==8 || l1_out==9 || l1_out==16);
        if(compact_input_fast) {
            const float* effective = qat_l1w ? qat_l1w : l1w;
            const float* shared = !qat_l1w && has_l1f ? l1fw : nullptr;
            const bool folded_shared = !qat_l1w && has_l1f && !has_l1ax && !residual_count_gates &&
                num_stacks == 8 && l1_out == 16 && ctx->sfnn_folded_l1_weights &&
                std::getenv("BULLETOU_SHARED_L1_FOLD_REFERENCE") == nullptr;
            if (can_fuse_l1_ft && (qat_l1w || folded_shared)) {
                if (launch_l1_ft(qat_l1w ? qat_l1w : ctx->sfnn_folded_l1_weights)) return -1;
            } else if(l1_out==8)bn_l1_input_gradient<8><<<blocks,threads,0,ctx->stream>>>(l1_gradients,effective,shared,buckets,combined_gradients,batch,ft_size,num_stacks,factorizer_shared_alpha);
            else if(l1_out==9)bn_l1_input_gradient<9><<<blocks,threads,0,ctx->stream>>>(l1_gradients,effective,shared,buckets,combined_gradients,batch,ft_size,num_stacks,factorizer_shared_alpha);
            else bn_l1_input_gradient<16><<<blocks,threads,0,ctx->stream>>>(l1_gradients,effective,shared,buckets,combined_gradients,batch,ft_size,num_stacks,factorizer_shared_alpha);
        } else {
#define LAUNCH_L1_BACKWARD(is_compact) sfnn_factorized_l1_backward_kernel<is_compact><<<blocks, threads, 0, ctx->stream>>>( \
            combined, \
            l1_gradients, \
            l1w, \
            qat_l1w, \
            l1fw, \
            l1axw, \
            buckets, \
            combined_gradients, \
            l1w_gradients, \
            l1b_gradients, \
            l1fw_gradients, \
            l1fb_gradients, \
            l1axw_gradients, \
            l1axb_gradients, \
            batch, \
            ft_size, \
            l1_out, \
            num_stacks, \
            factorizer_king_axis_dim, \
            factorizer_hand_axis_dim, \
            has_l1f, \
            has_l1ax, \
            use_king_axis, \
            use_hand_axis, \
            use_progress_axis, \
            use_king_hand_pair, \
            use_king_progress_pair, \
            use_hand_progress_pair, \
            factorizer_shared_alpha, \
            factorizer_king_axis_alpha, \
            factorizer_hand_axis_alpha, \
            factorizer_progress_axis_alpha, \
            factorizer_pair_alpha, \
            residual_count_gates, \
            factorizer_axis_confidences, \
            reduce_l1_params ? 0 : 1, \
            reduce_l1_params ? 0 : 1, l1_group_count, l1_common_size, l1_shard_size)
            if (compact) { LAUNCH_L1_BACKWARD(true); }
            else { LAUNCH_L1_BACKWARD(false); }
#undef LAUNCH_L1_BACKWARD
        }
        if (check_kernel_launch("sfnn_factorized_l1_backward_kernel launch") != 0) {
            return -1;
        }

        if (reduce_l1_params) {
            if (launch_sfnn_dense_param_reduce_tiled(
                    ctx,
                    combined,
                    nullptr,
                    l1_gradients,
                    buckets,
                    l1w_gradients,
                    l1b_gradients,
                    has_l1f != 0 ? l1fw_gradients : nullptr,
                    has_l1f != 0 ? l1fb_gradients : nullptr,
                    has_l1ax != 0 ? l1axw_gradients : nullptr,
                    has_l1ax != 0 ? l1axb_gradients : nullptr,
                    batch,
                    ft_size,
                    l1_out,
                    num_stacks,
                    factorizer_king_axis_dim,
                    factorizer_hand_axis_dim,
                    has_l1f,
                    1,
                    has_l1ax,
                    use_king_axis,
                    use_hand_axis,
                    use_progress_axis,
                    use_king_hand_pair,
                    use_king_progress_pair,
                    use_hand_progress_pair,
                    factorizer_shared_alpha,
                    factorizer_king_axis_alpha,
                    factorizer_hand_axis_alpha,
                    factorizer_progress_axis_alpha,
                    factorizer_pair_alpha,
                    factorizer_axis_confidences,
                    0,
                    "sfnn dense reduce L1 params") != 0) {
                return -1;
            }
        }
        } // bucket_gather
    } else {
        const bool reduce_l1_params = dense_param_reduce_fast_path;
        size_t l1_threads = reduce_l1_params ? batch * ft_size : std::max(batch * ft_size, batch * ft_size * l1_out);
        if (!reduce_l1_params) {
            l1_threads = std::max(l1_threads, batch * l1_out);
        }
        if (block_count_1d(l1_threads, threads, &blocks, "sfnn_stacked_affine_backward_kernel") != 0) {
            return -1;
        }
        if (can_fuse_l1_ft && reduce_l1_params) {
            if (launch_l1_ft(qat_l1w ? qat_l1w : l1w)) return -1;
        } else sfnn_stacked_affine_backward_kernel<<<blocks, threads, 0, ctx->stream>>>(
            combined,
            l1_gradients,
            qat_l1w != nullptr ? qat_l1w : l1w,
            buckets,
            combined_gradients,
            l1w_gradients,
            l1b_gradients,
            batch,
            ft_size,
            l1_out,
            num_stacks,
            reduce_l1_params ? 0 : 1);
        if (check_kernel_launch("sfnn_stacked_affine_backward_kernel launch") != 0) {
            return -1;
        }
        if (reduce_l1_params) {
            if (launch_sfnn_dense_param_reduce_tiled(
                    ctx,
                    combined,
                    nullptr,
                    l1_gradients,
                    buckets,
                    l1w_gradients,
                    l1b_gradients,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    batch,
                    ft_size,
                    l1_out,
                    num_stacks,
                    factorizer_king_axis_dim,
                    factorizer_hand_axis_dim,
                    0,
                    0,
                    0,
                    use_king_axis,
                    use_hand_axis,
                    use_progress_axis,
                    use_king_hand_pair,
                    use_king_progress_pair,
                    use_hand_progress_pair,
                    factorizer_shared_alpha,
                    factorizer_king_axis_alpha,
                    factorizer_hand_axis_alpha,
                    factorizer_progress_axis_alpha,
                    factorizer_pair_alpha,
                    factorizer_axis_confidences,
                    0,
                    "sfnn dense reduce L1 params") != 0) {
                return -1;
            }
        }
    }
    if (profile.record(5, ctx, "SFNN backward profile after L1") != 0) {
        return -1;
    }

    if (fuse_pairwise_l0 != 0 || ctx->ft_guard.weights != nullptr || ctx->bn[0].params != nullptr) {
        if (launch_sfnn_inverse_index_l0_backward(
                ctx,
                stm_indices,
                nstm_indices,
                stm_l0,
                nstm_l0,
                combined_gradients,
                stm_l0_pre_gradients,
                nstm_l0_pre_gradients,
                l0w_gradients,
                l0b_gradients,
                batch,
                max_active,
                input_size,
                ft_size, ft_factorizer_alpha, prepared_l1_gradients) != 0) {
            return -1;
        }
    } else {
        if (block_count_1d(batch * ft_size, threads, &blocks, "sfnn_pairwise_backward_kernel") != 0) {
            return -1;
        }
        sfnn_pairwise_backward_kernel<<<blocks, threads, 0, ctx->stream>>>(
            stm_l0, nstm_l0, combined_gradients, stm_l0_gradients, nstm_l0_gradients, batch, ft_size);
        if (check_kernel_launch("sfnn_pairwise_backward_kernel launch") != 0) {
            return -1;
        }

        if (block_count_1d(batch * ft_size, threads, &blocks, "sfnn_l0_sparse_backward_kernel") != 0) {
            return -1;
        }
        sfnn_l0_sparse_backward_kernel<<<blocks, threads, 0, ctx->stream>>>(
            stm_indices,
            nstm_indices,
            stm_l0,
            nstm_l0,
            stm_l0_gradients,
            nstm_l0_gradients,
            stm_l0_pre_gradients,
            nstm_l0_pre_gradients,
            l0w_gradients,
            l0b_gradients,
            batch,
            max_active,
            input_size,
            ft_size, ft_factorizer_alpha);
        if (check_kernel_launch("sfnn_l0_sparse_backward_kernel launch") != 0) {
            return -1;
        }
    }
    if (profile.record(6, ctx, "SFNN backward profile after L0") != 0) {
        return -1;
    }
    if (profile.finish() != 0) {
        return -1;
    }

    return 0;
}

int validate_scalar_loss(size_t batch, int kind, float loss_pow_exp, float loss_param) {
    if (batch == 0) {
        return fail_message("scalar loss batch size must be greater than zero");
    }
    if (kind != 0 && kind != 1 && kind != 2 && kind != 3) {
        return fail_message("invalid scalar loss kind");
    }
    if (!(std::isfinite(loss_pow_exp) && loss_pow_exp >= 1.0f)) {
        return fail_message("loss_pow_exp must be finite and >= 1");
    }
    if ((kind == 1 || kind == 3) && !std::isfinite(loss_param)) {
        return fail_message("WRM loss parameter must be finite");
    }
    if (kind == 2 && !(std::isfinite(loss_param) && loss_param >= 0.0f)) {
        return fail_message("BCE error weight k must be finite and >= 0");
    }
    return 0;
}

int launch_scalar_loss_kernels(
    BulletOuCudaCppContext* ctx,
    int kind,
    float output_inv_scale,
    float loss_pow_exp,
    float loss_param,
    size_t batch,
    const float* outputs,
    const float* targets,
    const float* entry_weights,
    float* per_sample,
    float* mean_output_gradients,
    float* weighted_sum,
    float* mean,
    int finalize_loss) {
    if (validate_scalar_loss(batch, kind, loss_pow_exp, loss_param) != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }

    constexpr int threads = 256;
    int blocks = 0;
    if (block_count_1d(batch, threads, &blocks, "scalar loss reduce kernel") != 0) {
        return -1;
    }

    if (kind == 2) {
        loss_bce_with_logits_reduce_kernel<<<blocks, threads, 0, ctx->stream>>>(
            outputs, targets, entry_weights, per_sample, mean_output_gradients, output_inv_scale, batch);
        if (check_kernel_launch("loss_bce_with_logits_reduce_kernel launch") != 0) return -1;
        if (loss_param > 0.0f) {
            bce_mean_error_kernel<<<1, threads, 0, ctx->stream>>>(
                outputs, targets, entry_weights, output_inv_scale, batch, weighted_sum);
            if (check_kernel_launch("bce_mean_error_kernel launch") != 0) return -1;
            bce_apply_error_weight_kernel<<<blocks, threads, 0, ctx->stream>>>(
                outputs, targets, entry_weights, per_sample, mean_output_gradients,
                weighted_sum, output_inv_scale, loss_param, batch);
            if (check_kernel_launch("bce_apply_error_weight_kernel launch") != 0) return -1;
        }
    } else if (kind == 0) {
        loss_sigmoid_pow_reduce_kernel<<<blocks, threads, 0, ctx->stream>>>(
            outputs,
            targets,
            entry_weights,
            per_sample,
            mean_output_gradients,
            output_inv_scale,
            loss_pow_exp,
            batch);
        if (check_kernel_launch("loss_sigmoid_pow_reduce_kernel launch") != 0) {
            return -1;
        }
    } else {
        loss_win_rate_model_reduce_kernel<<<blocks, threads, 0, ctx->stream>>>(
            outputs,
            targets,
            entry_weights,
            per_sample,
            mean_output_gradients,
            loss_pow_exp,
            output_inv_scale,
            loss_param,
            kind == 3 ? 0.22866886710086187f : 0.0f,
            batch);
        if (check_kernel_launch("loss_win_rate_model_reduce_kernel launch") != 0) {
            return -1;
        }
    }

    if (finalize_loss != 0) {
        loss_finalize_from_per_sample_kernel<<<1, 1, 0, ctx->stream>>>(per_sample, weighted_sum, mean, batch);
        if (check_kernel_launch("loss_finalize_from_per_sample_kernel launch") != 0) {
            return -1;
        }
    }
    return 0;
}

__global__ void kppt_table_forward_kernel(
    const int* stm_indices,
    const int* nstm_indices,
    const float* table_w,
    const float* table_b,
    const float* outw,
    const float* outb,
    float* stm_eval,
    float* nstm_eval,
    float* outputs,
    size_t batch,
    size_t max_active,
    size_t input_size) {
    size_t sample = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (sample >= batch) {
        return;
    }

    size_t sparse_base = sample * max_active;
    float stm = table_b[0];
    float nstm = table_b[0];
    for (size_t slot = 0; slot < max_active; ++slot) {
        int stm_feature = stm_indices[sparse_base + slot];
        if (stm_feature >= 0 && static_cast<size_t>(stm_feature) < input_size) {
            stm += table_w[static_cast<size_t>(stm_feature)];
        }
        int nstm_feature = nstm_indices[sparse_base + slot];
        if (nstm_feature >= 0 && static_cast<size_t>(nstm_feature) < input_size) {
            nstm += table_w[static_cast<size_t>(nstm_feature)];
        }
    }
    stm_eval[sample] = stm;
    nstm_eval[sample] = nstm;
    outputs[sample] = outw[0] * stm + outw[1] * nstm + outb[0];
}

__global__ void kppt_table_backward_kernel(
    const int* stm_indices,
    const int* nstm_indices,
    const float* stm_eval,
    const float* nstm_eval,
    const float* outw,
    const float* mean_output_gradients,
    float* table_w_gradients,
    float* table_b_gradients,
    float* outw_gradients,
    float* outb_gradients,
    size_t batch,
    size_t max_active,
    size_t input_size) {
    size_t sample = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (sample >= batch) {
        return;
    }

    float grad = mean_output_gradients[sample];
    float stm = stm_eval[sample];
    float nstm = nstm_eval[sample];
    atomicAdd(&outw_gradients[0], grad * stm);
    atomicAdd(&outw_gradients[1], grad * nstm);
    atomicAdd(&outb_gradients[0], grad);

    float stm_grad = grad * outw[0];
    float nstm_grad = grad * outw[1];
    atomicAdd(&table_b_gradients[0], stm_grad + nstm_grad);

    size_t sparse_base = sample * max_active;
    for (size_t slot = 0; slot < max_active; ++slot) {
        int stm_feature = stm_indices[sparse_base + slot];
        if (stm_feature >= 0 && static_cast<size_t>(stm_feature) < input_size) {
            atomicAdd(&table_w_gradients[static_cast<size_t>(stm_feature)], stm_grad);
        }
        int nstm_feature = nstm_indices[sparse_base + slot];
        if (nstm_feature >= 0 && static_cast<size_t>(nstm_feature) < input_size) {
            atomicAdd(&table_w_gradients[static_cast<size_t>(nstm_feature)], nstm_grad);
        }
    }
}

int validate_kppt_table_shape(size_t input_size, size_t batch, size_t max_active) {
    if (input_size == 0) {
        return fail_message("KPPT table input_size must be greater than zero");
    }
    if (batch == 0) {
        return fail_message("KPPT table batch size must be greater than zero");
    }
    if (max_active == 0) {
        return fail_message("KPPT table max_active must be greater than zero");
    }
    return 0;
}

int launch_kppt_table_forward(
    BulletOuCudaCppContext* ctx,
    const int* stm_indices,
    const int* nstm_indices,
    const float* table_w,
    const float* table_b,
    const float* outw,
    const float* outb,
    float* stm_eval,
    float* nstm_eval,
    float* outputs,
    size_t input_size,
    size_t batch,
    size_t max_active) {
    if (validate_kppt_table_shape(input_size, batch, max_active) != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    constexpr int threads = 256;
    int blocks = 0;
    if (block_count_1d(batch, threads, &blocks, "kppt_table_forward_kernel") != 0) {
        return -1;
    }
    kppt_table_forward_kernel<<<blocks, threads, 0, ctx->stream>>>(
        stm_indices, nstm_indices, table_w, table_b, outw, outb, stm_eval, nstm_eval, outputs, batch, max_active, input_size);
    return check_kernel_launch("kppt_table_forward_kernel launch");
}

int launch_kppt_table_backward(
    BulletOuCudaCppContext* ctx,
    const int* stm_indices,
    const int* nstm_indices,
    const float* stm_eval,
    const float* nstm_eval,
    const float* outw,
    const float* mean_output_gradients,
    float* table_w_gradients,
    float* table_b_gradients,
    float* outw_gradients,
    float* outb_gradients,
    size_t input_size,
    size_t batch,
    size_t max_active) {
    if (validate_kppt_table_shape(input_size, batch, max_active) != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (launch_fill_f32_raw(ctx, table_w_gradients, input_size, 0.0f, "kppt zero table_w_gradients") != 0 ||
        launch_fill_f32_raw(ctx, table_b_gradients, 1, 0.0f, "kppt zero table_b_gradients") != 0 ||
        launch_fill_f32_raw(ctx, outw_gradients, 2, 0.0f, "kppt zero outw_gradients") != 0 ||
        launch_fill_f32_raw(ctx, outb_gradients, 1, 0.0f, "kppt zero outb_gradients") != 0) {
        return -1;
    }

    constexpr int threads = 256;
    int blocks = 0;
    if (block_count_1d(batch, threads, &blocks, "kppt_table_backward_kernel") != 0) {
        return -1;
    }
    kppt_table_backward_kernel<<<blocks, threads, 0, ctx->stream>>>(
        stm_indices,
        nstm_indices,
        stm_eval,
        nstm_eval,
        outw,
        mean_output_gradients,
        table_w_gradients,
        table_b_gradients,
        outw_gradients,
        outb_gradients,
        batch,
        max_active,
        input_size);
    return check_kernel_launch("kppt_table_backward_kernel launch");
}

int launch_nnue_backward_kernels(
    BulletOuCudaCppContext* ctx,
    size_t input_size,
    size_t l1,
    size_t l2,
    size_t l3,
    size_t batch,
    size_t max_active,
    const int* stm_indices,
    const int* nstm_indices,
    const float* combined,
    const float* hidden1,
    const float* hidden2,
    const float* stm_l0,
    const float* nstm_l0,
    const float* l1w,
    const float* l2w,
    const float* outw,
    const float* mean_output_gradients,
    float* hidden2_gradients,
    float* hidden1_gradients,
    float* combined_gradients,
    float* stm_l0_gradients,
    float* nstm_l0_gradients,
    float* l0w_gradients,
    float* l0b_gradients,
    float* l1w_gradients,
    float* l1b_gradients,
    float* l2w_gradients,
    float* l2b_gradients,
    float* outw_gradients,
    float* outb_gradients,
    int zero_l0_gradients) {
    if (validate_nnue_shape(input_size, l1, l2, l3, batch, max_active) != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }

    constexpr int threads = 256;
    int blocks = 0;

    size_t out_threads = std::max(batch * l3, std::max(l3, static_cast<size_t>(1)));
    if (block_count_1d(out_threads, threads, &blocks, "dense_output_backward_kernel") != 0) {
        return -1;
    }
    dense_output_backward_kernel<<<blocks, threads, 0, ctx->stream>>>(
        hidden2,
        mean_output_gradients,
        outw,
        hidden2_gradients,
        outw_gradients,
        outb_gradients,
        batch,
        l3);
    if (check_kernel_launch("dense_output_backward_kernel launch") != 0) {
        return -1;
    }

    if (launch_dense_crelu_backward_gemm(
            ctx,
            "dense_l2_crelu_backward_gemm",
        hidden1,
        hidden2,
        hidden2_gradients,
        l2w,
        hidden1_gradients,
        l2w_gradients,
        l2b_gradients,
        batch,
        l2,
            l3, 2) != 0) {
        return -1;
    }

    size_t l1_input_dim = l1 * 2;
    if (launch_dense_crelu_backward_gemm(
            ctx,
            "dense_l1_crelu_backward_gemm",
            combined,
            hidden1,
            hidden1_gradients,
            l1w,
            combined_gradients,
            l1w_gradients,
            l1b_gradients,
            batch,
            l1_input_dim,
            l2, 1) != 0) {
        return -1;
    }

    if (block_count_1d(batch * l1 * 2, threads, &blocks, "nnue_l0_crelu_backward_kernel") != 0) {
        return -1;
    }
    nnue_l0_crelu_backward_kernel<<<blocks, threads, 0, ctx->stream>>>(
        combined_gradients,
        stm_l0,
        nstm_l0,
        stm_l0_gradients,
        nstm_l0_gradients,
        batch,
        l1);
    if (check_kernel_launch("nnue_l0_crelu_backward_kernel launch") != 0) {
        return -1;
    }
    if (ctx->bn[0].params && bn_backward_bound(ctx, 0, stm_l0_gradients, nstm_l0_gradients,
        nullptr, batch, l1) != 0) return -1;

    if (zero_l0_gradients != 0) {
        size_t l0_zero_threads = std::max(nnue_l0w_len_for_shape(input_size, l1), l1);
        if (block_count_1d(l0_zero_threads, threads, &blocks, "nnue_l0_sparse_zero_gradients_kernel") != 0) {
            return -1;
        }
        nnue_l0_sparse_zero_gradients_kernel<<<blocks, threads, 0, ctx->stream>>>(
            l0w_gradients, l0b_gradients, input_size, l1);
        if (check_kernel_launch("nnue_l0_sparse_zero_gradients_kernel launch") != 0) {
            return -1;
        }
    }

    size_t l0_scatter_threads = batch * max_active * l1;
    if (block_count_1d(l0_scatter_threads, threads, &blocks, "nnue_l0_sparse_backward_kernel") != 0) {
        return -1;
    }
    nnue_l0_sparse_backward_kernel<<<blocks, threads, 0, ctx->stream>>>(
        stm_indices,
        nstm_indices,
        stm_l0_gradients,
        nstm_l0_gradients,
        l0w_gradients,
        batch,
        max_active,
        input_size,
        l1);
    if (check_kernel_launch("nnue_l0_sparse_backward_kernel launch") != 0) {
        return -1;
    }

    nnue_l0_bias_backward_kernel<<<static_cast<int>(l1), threads, 0, ctx->stream>>>(
        stm_l0_gradients, nstm_l0_gradients, l0b_gradients, batch, l1);
    if (check_kernel_launch("nnue_l0_bias_backward_kernel launch") != 0) {
        return -1;
    }

    return 0;
}

} // namespace

#include "bn_qat.cuh"

template<int KIND> __global__ void layer_qat_vector_kernel(const float* src,float* dst,size_t n) {
    size_t j=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(j>=n)return;
    constexpr float scale=KIND==0 || KIND==3?127.0f:KIND==1?64.0f:8128.0f;
    constexpr float lo=KIND==0?-32768.0f:KIND==1 || KIND==3?-128.0f:-2147483648.0f;
    constexpr float hi=KIND==0?32767.0f:KIND==1 || KIND==3?127.0f:2147483647.0f;
    dst[j]=sfnn_quantize_dequant_clamped(src[j],scale,lo,hi);
}
__global__ void layer_qat_ft_fold_kernel(const float* src,float* dst,size_t base,size_t vr,size_t width,float alpha,bool ft8) {
    const size_t f=blockIdx.x;
    // One feature per block: no per-weight 64-bit division/modulo.
    const size_t vrow=base+f%vr;
    for(size_t u=threadIdx.x;u<width;u+=blockDim.x) {
        const size_t j=f*width+u;
        if(f>=base) {dst[j]=0.0f;continue;}
        float v = sfnn_cyf_extra_base(base) && f >= SFNN_HALFKA_HM2_BASE_INPUT_SIZE
            ? src[j] : __fadd_rn(src[j],__fmul_rn(alpha,src[vrow*width+u]));
        dst[j]=sfnn_quantize_dequant_clamped(v,127.0f,ft8 ? -128.0f : -32768.0f,ft8 ? 127.0f : 32767.0f);
    }
}

// Standalone integer dense operation for dense-QAT parity testing. Inputs are
// already on the 0..127 lattice; weights and bias are quantized exactly as
// in the network exporter. Training does not call this kernel yet.
__global__ void dense_qat_integer_reference_kernel(
    const int* input, const float* weights, const float* bias, const int* buckets,
    int* output, size_t batch, size_t inputs, size_t outputs, size_t stacks) {
    const size_t tid=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (tid>=batch*outputs) return;
    const size_t sample=tid/outputs, unit=tid%outputs;
    const int bucket=buckets[sample];
    if (bucket<0 || static_cast<size_t>(bucket)>=stacks) { output[tid]=0; return; }
    const size_t row=static_cast<size_t>(bucket)*outputs+unit;
    const double b=fmin(2147483647.0,fmax(-2147483648.0,round(static_cast<double>(bias[row])*8128.0)));
    long long sum=static_cast<long long>(b);
    for (size_t i=0;i<inputs;++i) {
        const double q=fmin(127.0,fmax(-128.0,round(static_cast<double>(weights[row*inputs+i])*64.0)));
        sum+=static_cast<long long>(input[sample*inputs+i])*static_cast<long long>(q);
    }
    output[tid]=static_cast<int>(sum);
}

extern "C" int bulletou_dense_qat_integer_reference(
    BulletOuCudaCppContext* ctx, BulletOuCudaCppI32Buffer* input,
    BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppF32Buffer* bias,
    BulletOuCudaCppI32Buffer* buckets, BulletOuCudaCppI32Buffer* output,
    size_t batch, size_t inputs, size_t outputs, size_t stacks) {
    if (!ctx || !batch || !inputs || !outputs || !stacks ||
        batch>SIZE_MAX/inputs || batch>SIZE_MAX/outputs || stacks>SIZE_MAX/outputs ||
        stacks*outputs>SIZE_MAX/inputs) return fail_message("invalid dense QAT dimensions");
    if (validate_i32_buffer(ctx,input,batch*inputs,"dense QAT input") ||
        validate_buffer(ctx,weights,stacks*outputs*inputs,"dense QAT weights") ||
        validate_buffer(ctx,bias,stacks*outputs,"dense QAT bias") ||
        validate_i32_buffer(ctx,buckets,batch,"dense QAT buckets") ||
        validate_i32_buffer(ctx,output,batch*outputs,"dense QAT output")) return -1;
    int blocks=0;
    if (block_count_1d(batch*outputs,256,&blocks,"dense QAT reference") != 0) return -1;
    dense_qat_integer_reference_kernel<<<blocks,256,0,ctx->stream>>>(
        input->ptr,weights->ptr,bias->ptr,buckets->ptr,output->ptr,batch,inputs,outputs,stacks);
    return check_kernel_launch("dense QAT reference");
}

extern "C" int bulletou_dense_qat_begin(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* l2_bias, BulletOuCudaCppF32Buffer* l3_bias,
    size_t batch, size_t l1_out, size_t l2_size, size_t stacks, int integer_ft) {
    if (!ctx || !batch || !l1_out || !l2_size || !stacks ||
        batch>SIZE_MAX/l1_out || batch>SIZE_MAX/l2_size || stacks>SIZE_MAX/l1_out || stacks>SIZE_MAX/l2_size)
        return fail_message("invalid dense QAT dimensions");
    if (validate_buffer(ctx,l2_bias,stacks*l2_size,"dense QAT master L2 bias") ||
        validate_buffer(ctx,l3_bias,stacks,"dense QAT master L3 bias") || set_context_device(ctx)) return -1;
    if (ensure_i32_scratch(&ctx->dense_qat_l1_raw,&ctx->dense_qat_l1_raw_len,batch*l1_out,"dense QAT L1 raw") ||
        ensure_i32_scratch(&ctx->dense_qat_l2_raw,&ctx->dense_qat_l2_raw_len,batch*l2_size,"dense QAT L2 raw") ||
        ensure_i32_scratch(&ctx->dense_qat_l1_bias,&ctx->dense_qat_l1_bias_len,stacks*l1_out,"dense QAT L1 bias") ||
        ensure_f32_scratch(&ctx->dense_qat_l1_master_bias,&ctx->dense_qat_l1_master_bias_len,stacks*l1_out,"dense QAT L1 master bias")) return -1;
    ctx->dense_qat_l2_bias=l2_bias->ptr;
    ctx->dense_qat_l3_bias=l3_bias->ptr;
    ctx->dense_qat=true;
    ctx->dense_qat_integer_ft=integer_ft!=0;
    return 0;
}

extern "C" void bulletou_dense_qat_end(BulletOuCudaCppContext* ctx) {
    if (!ctx) return;
    ctx->dense_qat=false;
    ctx->dense_qat_integer_ft=false;
    ctx->dense_qat_l2_bias=nullptr;
    ctx->dense_qat_l3_bias=nullptr;
}

// Reference fused integer activations and their continuous STE derivatives.
// The real-valued derivative is deliberately computed from raw, not from the
// rounded activation (a positive value can round to zero).
__global__ void dense_qat_activation_reference_kernel(
    const int* raw, const float* square_gradient, const float* linear_gradient,
    int* square_output, int* linear_output, float* gradient, size_t n) {
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const long long v=raw[i];
    const long long square=(v*v)>>19;
    square_output[i]=static_cast<int>(min(127LL,square));
    linear_output[i]=max(0,min(127,raw[i]>>6));
    const float x=static_cast<float>(raw[i])/8128.0f;
    const float continuous_square=x*x*(127.0f/128.0f);
    const float gs=continuous_square>0.0f && continuous_square<1.0f
        ? square_gradient[i]*2.0f*x*(127.0f/128.0f) : 0.0f;
    const float gl=x>0.0f && x<1.0f ? linear_gradient[i] : 0.0f;
    gradient[i]=gs+gl;
}

extern "C" int bulletou_dense_qat_activation_reference(
    BulletOuCudaCppContext* ctx, BulletOuCudaCppI32Buffer* raw,
    BulletOuCudaCppF32Buffer* square_gradient, BulletOuCudaCppF32Buffer* linear_gradient,
    BulletOuCudaCppI32Buffer* square_output, BulletOuCudaCppI32Buffer* linear_output,
    BulletOuCudaCppF32Buffer* gradient, size_t n) {
    if (!ctx || n==0) return fail_message("invalid dense QAT activation dimensions");
    if (validate_i32_buffer(ctx,raw,n,"dense QAT raw") ||
        validate_buffer(ctx,square_gradient,n,"dense QAT square gradient") ||
        validate_buffer(ctx,linear_gradient,n,"dense QAT linear gradient") ||
        validate_i32_buffer(ctx,square_output,n,"dense QAT square output") ||
        validate_i32_buffer(ctx,linear_output,n,"dense QAT linear output") ||
        validate_buffer(ctx,gradient,n,"dense QAT gradient")) return -1;
    int blocks=0;
    if (block_count_1d(n,256,&blocks,"dense QAT activation") != 0) return -1;
    dense_qat_activation_reference_kernel<<<blocks,256,0,ctx->stream>>>(
        raw->ptr,square_gradient->ptr,linear_gradient->ptr,square_output->ptr,linear_output->ptr,gradient->ptr,n);
    return check_kernel_launch("dense QAT activation");
}

extern "C" int bulletou_dense_qat_l1_backward_reference(
    BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* l1,
    BulletOuCudaCppF32Buffer* l2_input, BulletOuCudaCppF32Buffer* l2_input_gradients,
    BulletOuCudaCppF32Buffer* l1_gradients, size_t batch, size_t hidden, int skip) {
    if (!ctx || !batch || !hidden || (skip!=0 && skip!=1) ||
        hidden>(SIZE_MAX-1)/2 || batch>SIZE_MAX/(hidden*2) || batch>SIZE_MAX/(hidden+static_cast<size_t>(skip)))
        return fail_message("invalid dense QAT L1 backward dimensions");
    const size_t l1_count=batch*(hidden+static_cast<size_t>(skip));
    const size_t l2_count=batch*hidden*2;
    if (validate_buffer(ctx,l1,l1_count,"dense QAT L1 values") ||
        validate_buffer(ctx,l2_input,l2_count,"dense QAT L2 inputs") ||
        validate_buffer(ctx,l2_input_gradients,l2_count,"dense QAT L2 gradients") ||
        validate_buffer(ctx,l1_gradients,l1_count,"dense QAT L1 gradients")) return -1;
    int blocks=0;
    if (block_count_1d(l1_count,256,&blocks,"dense QAT L1 backward") != 0) return -1;
    sfnn_l2_input_backward_kernel<<<blocks,256,0,ctx->stream>>>(
        l1->ptr,l2_input->ptr,l2_input_gradients->ptr,l1_gradients->ptr,batch,hidden,skip);
    return check_kernel_launch("dense QAT L1 backward");
}
extern "C" int bulletou_layer_qat(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* src,BulletOuCudaCppF32Buffer* dst,
    float scale,float lo,float hi,size_t base,size_t vr,size_t width,float alpha) {
    if(!ctx || !src || !dst || validate_buffer(ctx,dst,src->len,"layer QAT output"))return -1;
    const unsigned blocks=static_cast<unsigned>((src->len+255)/256);
    if(vr) {
        if(!width || src->len!=(base+vr)*width) return fail_message("invalid layer QAT FT layout");
        const bool ft8 = scale==127.0f && lo==-128.0f && hi==127.0f;
        const bool ft16 = scale==127.0f && lo==-32768.0f && hi==32767.0f;
        if (!ft16 && !(ft8 && sfnn_hm2_or_cyf_base(base) && vr==SFNN_HALFKA2_PIECE_INPUTS))
            return fail_message("unsupported factorized FT QAT layout or range");
        layer_qat_ft_fold_kernel<<<static_cast<unsigned>(base+vr),256,0,ctx->stream>>>(src->ptr,dst->ptr,base,vr,width,alpha,ft8);
    } else if(scale==127.0f && lo==-128.0f && hi==127.0f) layer_qat_vector_kernel<3><<<blocks,256,0,ctx->stream>>>(src->ptr,dst->ptr,src->len);
    else if(scale==127.0f && lo==-32768.0f && hi==32767.0f) layer_qat_vector_kernel<0><<<blocks,256,0,ctx->stream>>>(src->ptr,dst->ptr,src->len);
    else if(scale==64.0f) layer_qat_vector_kernel<1><<<blocks,256,0,ctx->stream>>>(src->ptr,dst->ptr,src->len);
    else if(scale==8128.0f) layer_qat_vector_kernel<2><<<blocks,256,0,ctx->stream>>>(src->ptr,dst->ptr,src->len);
    else return fail_message("unsupported layer QAT scale");
    return check_kernel_launch("layer QAT");
}

__global__ void layer_qat_nonzero_kernel(const float* w, size_t nw, const float* b, size_t nb, float* flag) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    bool nonzero = i < nw ? w[i] != 0.0f : (i < nw + nb && b[i - nw] != 0.0f);
    if (__syncthreads_or(nonzero) && threadIdx.x == 0) atomicExch(flag, 1.0f);
}

extern "C" int bulletou_layer_qat_nonzero(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* w, BulletOuCudaCppF32Buffer* b, BulletOuCudaCppF32Buffer* flag) {
    if (!ctx || !w || !b || !flag || validate_buffer(ctx,w,w->len,"FT QAT weights")
        || validate_buffer(ctx,b,b->len,"FT QAT bias") || validate_buffer(ctx,flag,1,"FT QAT flag")) return -1;
    layer_qat_nonzero_kernel<<<static_cast<unsigned>((w->len+b->len+255)/256),256,0,ctx->stream>>>(
        w->ptr,w->len,b->ptr,b->len,flag->ptr);
    return check_kernel_launch("FT QAT zero check");
}

extern "C" int bulletou_cuda_cpp_last_error(char* out, size_t out_len) {
    if (out == nullptr || out_len == 0) {
        return fail_message("last_error output buffer is null or empty");
    }
    size_t n = std::min(out_len - 1, g_last_error.size());
    std::memcpy(out, g_last_error.data(), n);
    out[n] = '\0';
    return 0;
}

extern "C" int bulletou_cuda_cpp_device_name(int device, char* out, size_t out_len) {
    if (out == nullptr || out_len == 0) {
        return fail_message("device_name output buffer is null or empty");
    }

    cudaError_t status = cudaSetDevice(device);
    if (status != cudaSuccess) {
        return fail("cudaSetDevice", status);
    }

    cudaDeviceProp prop{};
    status = cudaGetDeviceProperties(&prop, device);
    if (status != cudaSuccess) {
        return fail("cudaGetDeviceProperties", status);
    }

    size_t n = std::min(out_len - 1, std::strlen(prop.name));
    std::memcpy(out, prop.name, n);
    out[n] = '\0';
    return ok();
}

extern "C" int bulletou_cuda_cpp_context_create(int device, BulletOuCudaCppContext** out) {
    if (out == nullptr) {
        return fail_message("context_create output pointer must not be null");
    }
    *out = nullptr;

    cudaError_t status = cudaSetDevice(device);
    if (status != cudaSuccess) {
        return fail("cudaSetDevice", status);
    }

    BulletOuCudaCppContext* ctx = new BulletOuCudaCppContext();
    ctx->device = device;
    status = cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
    if (status != cudaSuccess) {
        delete ctx;
        return fail("cudaStreamCreateWithFlags", status);
    }
    cublasStatus_t blas_status = cublasCreate(&ctx->blas);
    if (blas_status != CUBLAS_STATUS_SUCCESS) {
        cudaStreamDestroy(ctx->stream);
        delete ctx;
        return fail_blas("cublasCreate", blas_status);
    }
    blas_status = cublasSetStream(ctx->blas, ctx->stream);
    if (blas_status != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(ctx->blas);
        cudaStreamDestroy(ctx->stream);
        delete ctx;
        return fail_blas("cublasSetStream", blas_status);
    }
    if (warmup_context(ctx) != 0) {
        cublasDestroy(ctx->blas);
        cudaStreamDestroy(ctx->stream);
        delete ctx;
        return -1;
    }

    *out = ctx;
    return ok();
}

extern "C" int bulletou_cuda_cpp_context_destroy(BulletOuCudaCppContext* ctx) {
    if (ctx == nullptr) {
        return 0;
    }
    cudaError_t status = cudaSetDevice(ctx->device);
    if (status != cudaSuccess) {
        delete ctx;
        return fail("cudaSetDevice", status);
    }
    if (free_i32_scratch(ctx->sfnn_inverse_counts, ctx->sfnn_inverse_counts_len, "cudaFree sfnn inverse counts") != 0 ||
        free_i32_scratch(ctx->sfnn_inverse_offsets, ctx->sfnn_inverse_offsets_len, "cudaFree sfnn inverse offsets") != 0 ||
        free_i32_scratch(ctx->sfnn_inverse_block_sums, ctx->sfnn_inverse_block_sums_len, "cudaFree sfnn inverse block sums") != 0 ||
        free_i32_scratch(ctx->sfnn_inverse_block_offsets, ctx->sfnn_inverse_block_offsets_len, "cudaFree sfnn inverse block offsets") != 0 ||
        free_i32_scratch(ctx->sfnn_inverse_positions, ctx->sfnn_inverse_positions_len, "cudaFree sfnn inverse positions") != 0 ||
        free_i32_scratch(ctx->sfnn_ft_sort_counts, ctx->sfnn_ft_sort_counts_len, "cudaFree FT sort counts") != 0 ||
        free_i32_scratch(ctx->sfnn_ft_sort_positions, ctx->sfnn_ft_sort_positions_len, "cudaFree FT sort positions") != 0 ||
        free_i32_scratch(ctx->dense_qat_l1_raw, ctx->dense_qat_l1_raw_len, "cudaFree dense QAT L1") != 0 ||
        free_i32_scratch(ctx->dense_qat_l2_raw, ctx->dense_qat_l2_raw_len, "cudaFree dense QAT L2") != 0 ||
        free_i32_scratch(ctx->dense_qat_l1_bias, ctx->dense_qat_l1_bias_len, "cudaFree dense QAT bias") != 0 ||
        free_f32_scratch(ctx->dense_qat_l1_master_bias, ctx->dense_qat_l1_master_bias_len, "cudaFree dense QAT master bias") != 0) {
        delete ctx;
        return -1;
    }
    if (ctx->sfnn_ft_half_grads != nullptr) cudaFree(ctx->sfnn_ft_half_grads);
    if (ctx->sfnn2_packed_piece_cache != nullptr) cudaFree(ctx->sfnn2_packed_piece_cache);
    if (ctx->sfnn2_packed_f32_piece_cache != nullptr) cudaFree(ctx->sfnn2_packed_f32_piece_cache);
    if (ctx->sfnn2_packed_threat_cache != nullptr) cudaFree(ctx->sfnn2_packed_threat_cache);
    if (ctx->sfnn2_l2_columns != nullptr) cudaFree(ctx->sfnn2_l2_columns);
    if (ctx->sfnn2_ft_float_grads != nullptr) cudaFree(ctx->sfnn2_ft_float_grads);
    if (ctx->sfnn_ft_half_grad_clipped != nullptr) cudaFree(ctx->sfnn_ft_half_grad_clipped);
    if (ctx->sfnn_ft_half_activations != nullptr) cudaFree(ctx->sfnn_ft_half_activations);
    if (ctx->dense_qat_packed_input != nullptr) cudaFree(ctx->dense_qat_packed_input);
    if (ctx->sfnn_fp16_folded_ft != nullptr) cudaFree(ctx->sfnn_fp16_folded_ft);
    if (ctx->sfnn_folded_l1_weights != nullptr) cudaFree(ctx->sfnn_folded_l1_weights);
    if (ctx->dense_qat_packed_weights != nullptr) cudaFree(ctx->dense_qat_packed_weights);
    if (ctx->dense_qat_bucket_tiles != nullptr) cudaFree(ctx->dense_qat_bucket_tiles);
    if (ctx->sfnn_ft_half != nullptr) cudaFree(ctx->sfnn_ft_half);
    if (ctx->norm_loss_scratch != nullptr) cudaFree(ctx->norm_loss_scratch);
    if (ctx->sfnn2_norm_partials) cudaFree(ctx->sfnn2_norm_partials);
    if (ctx->bn_qat_partials != nullptr) cudaFree(ctx->bn_qat_partials);
    if (ctx->blas != nullptr) {
        cublasStatus_t blas_status = cublasDestroy(ctx->blas);
        if (blas_status != CUBLAS_STATUS_SUCCESS) {
            delete ctx;
            return fail_blas("cublasDestroy", blas_status);
        }
    }
    if (ctx->stream != nullptr) {
        status = cudaStreamDestroy(ctx->stream);
        if (status != cudaSuccess) {
            delete ctx;
            return fail("cudaStreamDestroy", status);
        }
    }
    delete ctx;
    return ok();
}

extern "C" int bulletou_cuda_cpp_context_set_sfnn_ft_fp16_act(BulletOuCudaCppContext* ctx, int enabled) {
    if (!ctx) return fail_message("null CUDA context");
    ctx->sfnn_ft_fp16_act = enabled != 0;
    return 0;
}

extern "C" int bulletou_cuda_cpp_context_set_sfnn_ft_fp16_grad(BulletOuCudaCppContext* ctx, int enabled) {
    if (!ctx) return fail_message("null context");
    ctx->sfnn_ft_fp16_grad = enabled != 0;
    return 0;
}

extern "C" int bulletou_cuda_cpp_context_take_ft_half_grad_counts(BulletOuCudaCppContext* ctx, unsigned long long* out) {
    if (!ctx || !out) return fail_message("null FT FP16 gradient counter argument");
    out[0] = out[1] = 0;
    if (!ctx->sfnn_ft_half_grad_clipped) return 0;
    if (set_context_device(ctx) != 0) return -1;
    cudaError_t status = cudaMemcpyAsync(out, ctx->sfnn_ft_half_grad_clipped, 2 * sizeof(*out), cudaMemcpyDeviceToHost, ctx->stream);
    if (status != cudaSuccess) return fail("FT FP16 gradient counter read", status);
    status = cudaStreamSynchronize(ctx->stream);
    if (status != cudaSuccess) return fail("FT FP16 gradient counter synchronize", status);
    status = cudaMemsetAsync(ctx->sfnn_ft_half_grad_clipped, 0, 2 * sizeof(*out), ctx->stream);
    if (status != cudaSuccess) return fail("FT FP16 gradient counter reset", status);
    return 0;
}

extern "C" int bulletou_cuda_cpp_context_take_ft_half_grad_clipped(BulletOuCudaCppContext* ctx, unsigned long long* out) {
    if (!out) return fail_message("null FT FP16 gradient counter argument");
    unsigned long long counts[2] = {};
    const int result = bulletou_cuda_cpp_context_take_ft_half_grad_counts(ctx, counts);
    if (!result) *out = counts[0];
    return result;
}

extern "C" int bulletou_cuda_cpp_context_set_sfnn_ft_fp16(BulletOuCudaCppContext* ctx, int enabled) {
    if (ctx == nullptr) return fail_message("null CUDA context");
    ctx->sfnn_ft_fp16 = enabled != 0;
    return 0;
}

// Flags are switched around every training batch, so releasing in the setters
// would synchronize and reallocate on every step. Call this at a real mode
// transition, after disabling the corresponding flags.
extern "C" int bulletou_cuda_cpp_context_release_sfnn_ft_fp16_scratch(
    BulletOuCudaCppContext* ctx, int release_weights, int release_gradients, int release_activations) {
    if (!ctx) return fail_message("null CUDA context");
    if ((release_weights && ctx->sfnn_ft_fp16) || (release_gradients && ctx->sfnn_ft_fp16_grad) ||
        (release_activations && ctx->sfnn_ft_fp16_act))
        return fail_message("disable FT FP16 flags before releasing their scratch buffers");
    if (set_context_device(ctx)) return -1;
    const auto release = [](auto*& ptr, size_t& len, const char* label) -> int {
        if (ptr) {
            const cudaError_t status = cudaFree(ptr);
            if (status != cudaSuccess) return fail(label, status);
        }
        ptr = nullptr; len = 0; return 0;
    };
    if (release_weights && release(ctx->sfnn_ft_half, ctx->sfnn_ft_half_len, "FT FP16 weights release")) return -1;
    if (release_gradients && release(ctx->sfnn_ft_half_grads, ctx->sfnn_ft_half_grads_len, "FT FP16 gradients release")) return -1;
    if (release_activations) {
        if (release(ctx->sfnn_ft_half_activations, ctx->sfnn_ft_half_activations_len, "FT FP16 activations release")) return -1;
        ctx->sfnn_ft_half_activation_stm_owner = nullptr;
        ctx->sfnn_ft_half_activation_nstm_owner = nullptr;
        ctx->sfnn_ft_half_activation_batch = 0;
    }
    return ok();
}

extern "C" int bulletou_test_sfnn_ft_fp16_scratch_sizes(
    BulletOuCudaCppContext* ctx, size_t* weights, size_t* gradients, size_t* activations) {
    if (!ctx || !weights || !gradients || !activations) return -1;
    *weights = ctx->sfnn_ft_half_len;
    *gradients = ctx->sfnn_ft_half_grads_len;
    *activations = ctx->sfnn_ft_half_activations_len;
    return 0;
}

extern "C" int bulletou_cuda_cpp_context_synchronize(BulletOuCudaCppContext* ctx) {
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    cudaError_t status = cudaStreamSynchronize(ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaStreamSynchronize", status);
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_event_create(BulletOuCudaCppContext* ctx, BulletOuCudaCppEvent** out) {
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (out == nullptr) {
        return fail_message("event_create output pointer must not be null");
    }
    *out = nullptr;

    BulletOuCudaCppEvent* event = new BulletOuCudaCppEvent();
    event->device = ctx->device;
    cudaError_t status = cudaEventCreateWithFlags(&event->event, cudaEventDefault);
    if (status != cudaSuccess) {
        delete event;
        return fail("cudaEventCreateWithFlags", status);
    }

    *out = event;
    return ok();
}

extern "C" int bulletou_cuda_cpp_event_destroy(BulletOuCudaCppEvent* event) {
    if (event == nullptr) {
        return 0;
    }
    cudaError_t status = cudaSetDevice(event->device);
    if (status != cudaSuccess) {
        delete event;
        return fail("cudaSetDevice", status);
    }
    if (event->event != nullptr) {
        status = cudaEventDestroy(event->event);
        if (status != cudaSuccess) {
            delete event;
            return fail("cudaEventDestroy", status);
        }
    }
    delete event;
    return ok();
}

extern "C" int bulletou_cuda_cpp_event_record(BulletOuCudaCppContext* ctx, BulletOuCudaCppEvent* event) {
    if (validate_event(ctx, event, "record") != 0 || set_context_device(ctx) != 0) {
        return -1;
    }
    cudaError_t status = cudaEventRecord(event->event, ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaEventRecord", status);
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_event_wait(BulletOuCudaCppContext* ctx, BulletOuCudaCppEvent* event) {
    if (validate_event(ctx, event, "wait") != 0 || set_context_device(ctx) != 0) {
        return -1;
    }
    cudaError_t status = cudaStreamWaitEvent(ctx->stream, event->event, 0);
    if (status != cudaSuccess) {
        return fail("cudaStreamWaitEvent", status);
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_event_synchronize(BulletOuCudaCppEvent* event) {
    if (event == nullptr || event->event == nullptr) {
        return fail_message("event_synchronize event must not be null");
    }
    cudaError_t status = cudaSetDevice(event->device);
    if (status != cudaSuccess) {
        return fail("cudaSetDevice", status);
    }
    status = cudaEventSynchronize(event->event);
    if (status != cudaSuccess) {
        return fail("cudaEventSynchronize", status);
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_event_elapsed_ms(
    BulletOuCudaCppEvent* start,
    BulletOuCudaCppEvent* stop,
    float* out_ms) {
    if (start == nullptr || start->event == nullptr || stop == nullptr || stop->event == nullptr || out_ms == nullptr) {
        return fail_message("event_elapsed_ms arguments must not be null");
    }
    if (start->device != stop->device) {
        return fail_message("event_elapsed_ms events belong to different devices");
    }
    cudaError_t status = cudaSetDevice(start->device);
    if (status != cudaSuccess) {
        return fail("cudaSetDevice", status);
    }
    status = cudaEventElapsedTime(out_ms, start->event, stop->event);
    if (status != cudaSuccess) {
        return fail("cudaEventElapsedTime", status);
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_graph_begin_capture(BulletOuCudaCppContext* ctx) {
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    cudaError_t status = cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeGlobal);
    if (status != cudaSuccess) {
        return fail("cudaStreamBeginCapture", status);
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_graph_end_capture(
    BulletOuCudaCppContext* ctx,
    BulletOuCudaCppGraphExec** out) {
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (out == nullptr) {
        return fail_message("graph_end_capture output pointer must not be null");
    }
    *out = nullptr;

    cudaGraph_t graph = nullptr;
    cudaError_t status = cudaStreamEndCapture(ctx->stream, &graph);
    if (status != cudaSuccess) {
        return fail("cudaStreamEndCapture", status);
    }

    cudaGraphExec_t exec = nullptr;
    status = cudaGraphInstantiate(&exec, graph, 0);
    if (status != cudaSuccess) {
        cudaGraphDestroy(graph);
        return fail("cudaGraphInstantiate", status);
    }

    BulletOuCudaCppGraphExec* graph_exec = new BulletOuCudaCppGraphExec();
    graph_exec->device = ctx->device;
    graph_exec->graph = graph;
    graph_exec->exec = exec;
    *out = graph_exec;
    return ok();
}

extern "C" int bulletou_cuda_cpp_graph_destroy(BulletOuCudaCppGraphExec* graph) {
    if (graph == nullptr) {
        return 0;
    }
    cudaError_t status = cudaSetDevice(graph->device);
    if (status != cudaSuccess) {
        delete graph;
        return fail("cudaSetDevice", status);
    }
    if (graph->exec != nullptr) {
        status = cudaGraphExecDestroy(graph->exec);
        if (status != cudaSuccess) {
            delete graph;
            return fail("cudaGraphExecDestroy", status);
        }
    }
    if (graph->graph != nullptr) {
        status = cudaGraphDestroy(graph->graph);
        if (status != cudaSuccess) {
            delete graph;
            return fail("cudaGraphDestroy", status);
        }
    }
    delete graph;
    return ok();
}

extern "C" int bulletou_cuda_cpp_graph_launch(BulletOuCudaCppContext* ctx, BulletOuCudaCppGraphExec* graph) {
    if (validate_graph(ctx, graph, "launch") != 0 || set_context_device(ctx) != 0) {
        return -1;
    }
    cudaError_t status = cudaGraphLaunch(graph->exec, ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaGraphLaunch", status);
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_f32_buffer_create(
    BulletOuCudaCppContext* ctx,
    size_t len,
    BulletOuCudaCppF32Buffer** out) {
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (out == nullptr) {
        return fail_message("f32_buffer_create output pointer must not be null");
    }
    *out = nullptr;

    BulletOuCudaCppF32Buffer* buffer = new BulletOuCudaCppF32Buffer();
    buffer->device = ctx->device;
    buffer->len = len;
    if (checked_malloc(&buffer->ptr, len, "cudaMalloc f32 buffer") != 0) {
        delete buffer;
        return -1;
    }

    *out = buffer;
    return ok();
}

extern "C" int bulletou_cuda_cpp_f32_buffer_destroy(BulletOuCudaCppF32Buffer* buffer) {
    if (buffer == nullptr) {
        return 0;
    }
    cudaError_t status = cudaSetDevice(buffer->device);
    if (status != cudaSuccess) {
        delete buffer;
        return fail("cudaSetDevice", status);
    }
    if (buffer->ptr != nullptr) {
        status = cudaFree(buffer->ptr);
        if (status != cudaSuccess) {
            delete buffer;
            return fail("cudaFree f32 buffer", status);
        }
    }
    delete buffer;
    return ok();
}

extern "C" int bulletou_cuda_cpp_i32_buffer_create(
    BulletOuCudaCppContext* ctx,
    size_t len,
    BulletOuCudaCppI32Buffer** out) {
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (out == nullptr) {
        return fail_message("i32_buffer_create output pointer must not be null");
    }
    *out = nullptr;

    BulletOuCudaCppI32Buffer* buffer = new BulletOuCudaCppI32Buffer();
    buffer->device = ctx->device;
    buffer->len = len;
    if (checked_malloc(&buffer->ptr, len, "cudaMalloc i32 buffer") != 0) {
        delete buffer;
        return -1;
    }

    *out = buffer;
    return ok();
}

extern "C" int bulletou_cuda_cpp_i32_buffer_destroy(BulletOuCudaCppI32Buffer* buffer) {
    if (buffer == nullptr) {
        return 0;
    }
    cudaError_t status = cudaSetDevice(buffer->device);
    if (status != cudaSuccess) {
        delete buffer;
        return fail("cudaSetDevice", status);
    }
    if (buffer->ptr != nullptr) {
        status = cudaFree(buffer->ptr);
        if (status != cudaSuccess) {
            delete buffer;
            return fail("cudaFree i32 buffer", status);
        }
    }
    delete buffer;
    return ok();
}

extern "C" int bulletou_cuda_cpp_pinned_f32_buffer_create(
    BulletOuCudaCppContext* ctx,
    size_t len,
    BulletOuCudaCppPinnedF32Buffer** out) {
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (out == nullptr) {
        return fail_message("pinned_f32_buffer_create output pointer must not be null");
    }
    *out = nullptr;

    BulletOuCudaCppPinnedF32Buffer* buffer = new BulletOuCudaCppPinnedF32Buffer();
    buffer->device = ctx->device;
    buffer->len = len;
    if (checked_host_malloc(&buffer->ptr, len, "cudaMallocHost pinned f32 buffer") != 0) {
        delete buffer;
        return -1;
    }

    *out = buffer;
    return ok();
}

extern "C" int bulletou_cuda_cpp_pinned_f32_buffer_destroy(BulletOuCudaCppPinnedF32Buffer* buffer) {
    if (buffer == nullptr) {
        return 0;
    }
    cudaError_t status = cudaSetDevice(buffer->device);
    if (status != cudaSuccess) {
        delete buffer;
        return fail("cudaSetDevice", status);
    }
    if (buffer->ptr != nullptr) {
        status = cudaFreeHost(buffer->ptr);
        if (status != cudaSuccess) {
            delete buffer;
            return fail("cudaFreeHost pinned f32 buffer", status);
        }
    }
    delete buffer;
    return ok();
}

extern "C" int bulletou_cuda_cpp_pinned_i32_buffer_create(
    BulletOuCudaCppContext* ctx,
    size_t len,
    BulletOuCudaCppPinnedI32Buffer** out) {
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (out == nullptr) {
        return fail_message("pinned_i32_buffer_create output pointer must not be null");
    }
    *out = nullptr;

    BulletOuCudaCppPinnedI32Buffer* buffer = new BulletOuCudaCppPinnedI32Buffer();
    buffer->device = ctx->device;
    buffer->len = len;
    const int status = checked_host_malloc(&buffer->ptr, len, "cudaMallocHost pinned i32 buffer");
    if (status != 0) {
        // Optional staging can fall back to pageable memory. Do not report
        // this allocation failure again at the next kernel launch.
        if (status == static_cast<int>(cudaErrorMemoryAllocation)) cudaGetLastError();
        delete buffer;
        return -1;
    }

    *out = buffer;
    return ok();
}

extern "C" unsigned char* bulletou_cuda_cpp_pinned_bytes(BulletOuCudaCppPinnedI32Buffer* buffer) {
    return reinterpret_cast<unsigned char*>(buffer->ptr);
}

extern "C" int bulletou_cuda_cpp_pinned_i32_buffer_destroy(BulletOuCudaCppPinnedI32Buffer* buffer) {
    if (buffer == nullptr) {
        return 0;
    }
    cudaError_t status = cudaSetDevice(buffer->device);
    if (status != cudaSuccess) {
        delete buffer;
        return fail("cudaSetDevice", status);
    }
    if (buffer->ptr != nullptr) {
        status = cudaFreeHost(buffer->ptr);
        if (status != cudaSuccess) {
            delete buffer;
            return fail("cudaFreeHost pinned i32 buffer", status);
        }
    }
    delete buffer;
    return ok();
}

extern "C" int bulletou_cuda_cpp_f32_upload_staged(
    BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* dst,
    BulletOuCudaCppPinnedF32Buffer* staging,
    const float* src,
    size_t len) {
    if (validate_buffer(ctx, dst, len, "dst") != 0 ||
        validate_pinned_f32_buffer(ctx, staging, len, "staging") != 0 ||
        validate_host_ptr(src, len, "src") != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (len == 0) {
        return ok();
    }
    std::memcpy(staging->ptr, src, len * sizeof(float));
    cudaError_t status = cudaMemcpyAsync(dst->ptr, staging->ptr, len * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaMemcpyAsync staged f32 upload", status);
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_i32_upload_staged(
    BulletOuCudaCppContext* ctx,
    BulletOuCudaCppI32Buffer* dst,
    BulletOuCudaCppPinnedI32Buffer* staging,
    const int* src,
    size_t len) {
    if (validate_i32_buffer(ctx, dst, len, "dst") != 0 ||
        validate_pinned_i32_buffer(ctx, staging, len, "staging") != 0 ||
        validate_host_ptr(src, len, "src") != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (len == 0) {
        return ok();
    }
    std::memcpy(staging->ptr, src, len * sizeof(int));
    cudaError_t status = cudaMemcpyAsync(dst->ptr, staging->ptr, len * sizeof(int), cudaMemcpyHostToDevice, ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaMemcpyAsync staged i32 upload", status);
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_i32_upload(
    BulletOuCudaCppContext* ctx,
    BulletOuCudaCppI32Buffer* dst,
    const int* src,
    size_t len) {
    if (validate_i32_buffer(ctx, dst, len, "dst") != 0 || validate_host_ptr(src, len, "src") != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (len == 0) {
        return ok();
    }
    cudaError_t status = cudaMemcpyAsync(dst->ptr, src, len * sizeof(int), cudaMemcpyHostToDevice, ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaMemcpyAsync i32 upload", status);
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_i32_download(
    BulletOuCudaCppContext* ctx,
    const BulletOuCudaCppI32Buffer* src,
    int* dst,
    size_t len) {
    if (validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(src), len, "src") != 0 ||
        validate_host_ptr(dst, len, "dst") != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (len == 0) {
        return ok();
    }
    cudaError_t status = cudaMemcpyAsync(dst, src->ptr, len * sizeof(int), cudaMemcpyDeviceToHost, ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaMemcpyAsync i32 download", status);
    }
    status = cudaStreamSynchronize(ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaStreamSynchronize i32 download", status);
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_i32_copy_device(
    BulletOuCudaCppContext* ctx,
    BulletOuCudaCppI32Buffer* dst,
    const BulletOuCudaCppI32Buffer* src,
    size_t len) {
    if (validate_i32_buffer(ctx, dst, len, "dst") != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(src), len, "src") != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (len == 0) {
        return ok();
    }
    cudaError_t status = cudaMemcpyAsync(dst->ptr, src->ptr, len * sizeof(int), cudaMemcpyDeviceToDevice, ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaMemcpyAsync i32 device copy", status);
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_f32_upload(
    BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* dst,
    const float* src,
    size_t len) {
    if (validate_buffer(ctx, dst, len, "dst") != 0 || validate_host_ptr(src, len, "src") != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (len == 0) {
        return ok();
    }
    cudaError_t status = cudaMemcpyAsync(dst->ptr, src, len * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaMemcpyAsync f32 upload", status);
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_f32_download(
    BulletOuCudaCppContext* ctx,
    const BulletOuCudaCppF32Buffer* src,
    float* dst,
    size_t len) {
    if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src), len, "src") != 0 ||
        validate_host_ptr(dst, len, "dst") != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (len == 0) {
        return ok();
    }
    cudaError_t status = cudaMemcpyAsync(dst, src->ptr, len * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaMemcpyAsync f32 download", status);
    }
    status = cudaStreamSynchronize(ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaStreamSynchronize f32 download", status);
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_f32_copy_device(
    BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* dst,
    const BulletOuCudaCppF32Buffer* src,
    size_t len) {
    if (validate_buffer(ctx, dst, len, "dst") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src), len, "src") != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (len == 0) {
        return ok();
    }
    cudaError_t status = cudaMemcpyAsync(dst->ptr, src->ptr, len * sizeof(float), cudaMemcpyDeviceToDevice, ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaMemcpyAsync f32 device copy", status);
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_f32_fill(
    BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* dst,
    float value,
    size_t len) {
    if (validate_buffer(ctx, dst, len, "dst") != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (len == 0) {
        return ok();
    }
    int threads = 256;
    int blocks = static_cast<int>((len + threads - 1) / threads);
    fill_f32_kernel<<<blocks, threads, 0, ctx->stream>>>(len, value, dst->ptr);
    if (check_kernel_launch("fill_f32_kernel launch") != 0) {
        return -1;
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_scale_axis_rows_f32_device(
    BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* values,
    size_t value_len,
    const BulletOuCudaCppF32Buffer* row_scales,
    size_t row_count,
    size_t row_len) {
    if (row_len == 0) {
        return fail_message("scale_axis_rows row_len must be greater than zero");
    }
    if (row_count != 0 && row_len > SIZE_MAX / row_count) {
        return fail_message("scale_axis_rows row_count * row_len overflow");
    }
    const size_t expected_len = row_count * row_len;
    if (value_len != expected_len) {
        return fail_message("scale_axis_rows value length does not match row_count * row_len");
    }
    if (validate_buffer(ctx, values, value_len, "values") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(row_scales), row_count, "row_scales") != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (value_len == 0) {
        return ok();
    }
    int threads = 256;
    int blocks = static_cast<int>((value_len + threads - 1) / threads);
    scale_axis_rows_f32_kernel<<<blocks, threads, 0, ctx->stream>>>(value_len, row_len, row_scales->ptr, values->ptr);
    if (check_kernel_launch("scale_axis_rows_f32_kernel launch") != 0) {
        return -1;
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_axpy_device(
    BulletOuCudaCppContext* ctx,
    size_t len,
    float a,
    const BulletOuCudaCppF32Buffer* x,
    const BulletOuCudaCppF32Buffer* y,
    BulletOuCudaCppF32Buffer* out) {
    if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(x), len, "x") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(y), len, "y") != 0 ||
        validate_buffer(ctx, out, len, "out") != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (len == 0) {
        return ok();
    }
    int threads = 256;
    int blocks = static_cast<int>((len + threads - 1) / threads);
    axpy_kernel<<<blocks, threads, 0, ctx->stream>>>(len, a, x->ptr, y->ptr, out->ptr);
    if (check_kernel_launch("axpy_kernel launch") != 0) {
        return -1;
    }
    return ok();
}

// One norm per complete tensor, including every stack. No host readback.
__global__ void norm_loss_sum_kernel(const float* w, size_t n, float* sums) {
    __shared__ float values[256];
    float sum = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < n; i += 256 * 256)
        sum += w[i] * w[i];
    values[threadIdx.x] = sum;
    __syncthreads();
    for (int d = 128; d; d /= 2) {
        if (threadIdx.x < d) values[threadIdx.x] += values[threadIdx.x + d];
        __syncthreads();
    }
    if (!threadIdx.x) sums[blockIdx.x] = values[0];
}
__global__ void norm_loss_scale_kernel(float* w, size_t n, const float* sums, float rate) {
    __shared__ float values[256];
    values[threadIdx.x] = sums[threadIdx.x];
    __syncthreads();
    for (int d = 128; d; d /= 2) {
        if (threadIdx.x < d) values[threadIdx.x] += values[threadIdx.x + d];
        __syncthreads();
    }
    const float scale = 1.0f - rate * (1.0f - 1.0f / (sqrtf(values[0]) + 1.0e-7f));
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * 256)
        w[i] *= scale;
}
// Small tensors fit in one block, allowing the norm and scaling to share a
// kernel launch. The reduction order differs from the multi-block path.
__global__ void norm_loss_small_kernel(float* w, size_t n, float rate) {
    __shared__ float values[256];
    float sum = 0.0f;
    for (size_t i = threadIdx.x; i < n; i += 256) sum += w[i] * w[i];
    values[threadIdx.x] = sum;
    __syncthreads();
    for (int d = 128; d; d /= 2) {
        if (threadIdx.x < d) values[threadIdx.x] += values[threadIdx.x + d];
        __syncthreads();
    }
    const float scale = 1.0f - rate * (1.0f - 1.0f / (sqrtf(values[0]) + 1.0e-7f));
    for (size_t i = threadIdx.x; i < n; i += 256) w[i] *= scale;
}

int apply_norm_loss(BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* w, size_t n, float rate) {
    if (rate == 0.0f || n == 0) return 0;
    if (n <= 2048) {
        norm_loss_small_kernel<<<1, 256, 0, ctx->stream>>>(w->ptr, n, rate);
        return check_kernel_launch("small norm loss");
    }
    if (ctx->norm_loss_scratch == nullptr) {
        auto err = cudaMalloc(reinterpret_cast<void**>(&ctx->norm_loss_scratch), 256 * sizeof(float));
        if (err != cudaSuccess) return fail("cudaMalloc norm loss scratch", err);
    }
    norm_loss_sum_kernel<<<256, 256, 0, ctx->stream>>>(w->ptr, n, ctx->norm_loss_scratch);
    if (check_kernel_launch("norm loss sum") != 0) return -1;
    norm_loss_scale_kernel<<<256, 256, 0, ctx->stream>>>(w->ptr, n, ctx->norm_loss_scratch, rate);
    return check_kernel_launch("norm loss scale");
}

extern "C" int bulletou_cuda_cpp_ft_half_moments_create(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* momentum, BulletOuCudaCppF32Buffer* velocity, size_t len,
    int sgd, BulletOuCudaCppHalfMoments** out) {
    if (!ctx || !out || len == 0) return fail_message("FT FP16 moments require a context, output, and nonempty state");
    if (validate_buffer(ctx, momentum, len, "FT momentum") ||
        validate_buffer(ctx, velocity, len, "FT velocity") || set_context_device(ctx)) return -1;
    *out = nullptr;
    auto* state = new BulletOuCudaCppHalfMoments();
    state->device = ctx->device; state->len = len;
    state->sgd = sgd != 0;
    state->momentum_scale = sgd ? FT_SGD_MOMENTUM_SCALE : FT_MOMENTUM_SCALE;
    if (checked_malloc(&state->momentum, len, "FT FP16 momentum") ||
        checked_malloc(&state->velocity, len, "FT FP16 velocity") ||
        checked_malloc(&state->clipped, 2 * FT_MOMENT_COUNTER_SHARDS, "FT FP16 moment counter")) {
        cudaFree(state->momentum); cudaFree(state->velocity); cudaFree(state->clipped); delete state; return -1;
    }
    cudaError_t status = cudaMemsetAsync(state->clipped, 0, 2 * FT_MOMENT_COUNTER_SHARDS * sizeof(unsigned long long), ctx->stream);
    if (status != cudaSuccess) { cudaFree(state->momentum); cudaFree(state->velocity); cudaFree(state->clipped); delete state; return fail("FT FP16 moment counter initialization", status); }
    int blocks = 0;
    if (block_count_1d(len, 256, &blocks, "FT FP16 moments encode")) {
        cudaFree(state->momentum); cudaFree(state->velocity); cudaFree(state->clipped); delete state; return -1;
    }
    ft_half_moments_encode<<<blocks,256,0,ctx->stream>>>(momentum->ptr, velocity->ptr, state->momentum, state->velocity, len, state->momentum_scale, state->clipped, state->sgd);
    if (check_kernel_launch("FT FP16 moments encode")) {
        cudaFree(state->momentum); cudaFree(state->velocity); cudaFree(state->clipped); delete state; return -1;
    }
    *out = state;
    return ok();
}

extern "C" int bulletou_cuda_cpp_ft_half_moments_decode(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppHalfMoments* state, BulletOuCudaCppF32Buffer* momentum, BulletOuCudaCppF32Buffer* velocity) {
    if (!ctx || !state || state->device != ctx->device) return fail_message("FT FP16 moments belong to a different CUDA device");
    if (validate_buffer(ctx, momentum, state->len, "FT momentum") ||
        validate_buffer(ctx, velocity, state->len, "FT velocity") || set_context_device(ctx)) return -1;
    int blocks = 0;
    if (block_count_1d(state->len, 256, &blocks, "FT FP16 moments decode")) return -1;
    ft_half_moments_decode<<<blocks,256,0,ctx->stream>>>(state->momentum, state->velocity, momentum->ptr, velocity->ptr, state->len, state->momentum_scale, state->sgd);
    return check_kernel_launch("FT FP16 moments decode");
}

extern "C" int bulletou_cuda_cpp_ft_half_moments_decode_range(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppHalfMoments* state, BulletOuCudaCppF32Buffer* momentum, BulletOuCudaCppF32Buffer* velocity,
    size_t offset, size_t count) {
    if (!ctx || !state || state->device != ctx->device || offset > state->len || count > state->len-offset || state->sgd)
        return fail_message("invalid RAdam FT FP16 moment range");
    if (validate_buffer(ctx,momentum,count,"FT momentum range") || validate_buffer(ctx,velocity,count,"FT velocity range") || set_context_device(ctx)) return -1;
    if (count == 0) return ok();
    int blocks=0;
    if (block_count_1d(count,256,&blocks,"FT FP16 moments decode range")) return -1;
    ft_half_moments_decode<<<blocks,256,0,ctx->stream>>>(state->momentum+offset,state->velocity+offset,
        momentum->ptr,velocity->ptr,count,state->momentum_scale,false);
    return check_kernel_launch("FT FP16 moments decode range");
}

extern "C" int bulletou_cuda_cpp_ft_half_moments_take_counts(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppHalfMoments* state, unsigned long long* out) {
    if (!ctx || !state || !out || state->device != ctx->device) return fail_message("invalid FT FP16 moment counter request");
    if (set_context_device(ctx)) return -1;
    unsigned long long counts[2 * FT_MOMENT_COUNTER_SHARDS];
    cudaError_t status = cudaMemcpyAsync(counts, state->clipped, sizeof(counts), cudaMemcpyDeviceToHost, ctx->stream);
    if (status != cudaSuccess) return fail("FT FP16 moment counter copy", status);
    status = cudaStreamSynchronize(ctx->stream);
    if (status != cudaSuccess) return fail("FT FP16 moment counter synchronize", status);
    out[0] = out[1] = 0;
    for (size_t shard = 0; shard < FT_MOMENT_COUNTER_SHARDS; ++shard) {
        out[0] += counts[2 * shard];
        out[1] += counts[2 * shard + 1];
    }
    status = cudaMemsetAsync(state->clipped, 0, sizeof(counts), ctx->stream);
    if (status != cudaSuccess) return fail("FT FP16 moment counter reset", status);
    return ok();
}

extern "C" int bulletou_cuda_cpp_ft_half_moments_take_clipped(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppHalfMoments* state, unsigned long long* out) {
    if (!out) return fail_message("invalid FT FP16 moment counter request");
    unsigned long long counts[2] = {};
    const int result = bulletou_cuda_cpp_ft_half_moments_take_counts(ctx, state, counts);
    if (!result) *out = counts[0];
    return result;
}

extern "C" int bulletou_cuda_cpp_ft_half_moments_destroy(BulletOuCudaCppHalfMoments* state) {
    if (!state) return 0;
    cudaError_t status = cudaSetDevice(state->device);
    if (status != cudaSuccess) { delete state; return fail("FT FP16 moments device", status); }
    cudaFree(state->momentum); cudaFree(state->velocity); cudaFree(state->clipped);
    delete state;
    return ok();
}

// SGD uses its otherwise-unused FP32 velocity slot as the low part of the
// master weight. Preserve sub-ULP updates instead of rounding them away on
// every step. Explicit rounded operations prevent compiler reassociation.
__device__ __forceinline__ float sgd_two_sum_error(float a, float b, float sum) {
    const float b_virtual = __fsub_rn(sum, a);
    return __fadd_rn(__fsub_rn(a, __fsub_rn(sum, b_virtual)), __fsub_rn(b, b_virtual));
}
__device__ __forceinline__ float sgd_compensated_weight(float weight, float& remainder,
    float momentum, float learning_rate, float decay, float min_weight, float max_weight) {
    const float decay_rate = learning_rate * decay;
    const float step = __fadd_rn(-learning_rate * momentum, -decay_rate * weight);
    const float carry = remainder * (1.0f - decay_rate);
    const float delta = __fadd_rn(step, carry);
    const float delta_error = sgd_two_sum_error(step, carry, delta);
    const float updated = __fadd_rn(weight, delta);
    const float clipped = clip_updated_weight(updated, min_weight, max_weight);
    remainder = clipped == updated ? __fadd_rn(sgd_two_sum_error(weight, delta, updated), delta_error) : 0.0f;
    if ((clipped >= max_weight && remainder > 0.0f) || (clipped <= min_weight && remainder < 0.0f))
        remainder = 0.0f;
    return clipped;
}

__global__ void sgd_momentum_update_kernel(float* gradients, float* weights, float* momentum, float* remainder,
    size_t len, float gradient_factor, float learning_rate, float decay, float beta,
    float min_weight, float max_weight) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= len) return;
    float g = gradients[i] * gradient_factor;
    float m = beta * momentum[i] + g;
    momentum[i] = m;
    float r = remainder[i];
    weights[i] = sgd_compensated_weight(weights[i], r, m, learning_rate, decay, min_weight, max_weight);
    remainder[i] = r;
    gradients[i] = 0.0f;
}

__global__ void sgd_momentum_update_half_kernel(float* gradients, float* weights, __half* momentum, float* remainder,
    size_t len, float gradient_factor, float learning_rate, float decay, float beta,
    float min_weight, float max_weight, float momentum_scale, unsigned long long* clipped) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= len) return;
    float m = beta * (__half2float(momentum[i]) / momentum_scale) + gradients[i] * gradient_factor;
    float r = remainder[i];
    weights[i] = sgd_compensated_weight(weights[i], r, m, learning_rate, decay, min_weight, max_weight);
    remainder[i] = r;
    momentum[i] = __float2half_rn(ft_half_moment_scaled(m, momentum_scale, clipped));
    gradients[i] = 0.0f;
}

// Factorizer coordinates represent alpha * weight in the folded network.
// Clip that contribution, not the arbitrary unscaled coordinates.
__device__ __forceinline__ void axis_clip_bounds(size_t axis, size_t king_end, size_t hand_end,
    size_t pair_end, float king_alpha, float hand_alpha, float pair_alpha, float progress_alpha,
    const float* confidence, float min_weight, float max_weight, float& lo, float& hi) {
    float a = axis < king_end ? king_alpha : axis < hand_end ? hand_alpha :
        axis < pair_end ? pair_alpha : progress_alpha;
    if (confidence) a *= confidence[axis];
    lo = a > 0.0f && min_weight != -FLT_MAX ? fmaxf(-FLT_MAX, min_weight / a) : -FLT_MAX;
    hi = a > 0.0f && max_weight != FLT_MAX ? fminf(FLT_MAX, max_weight / a) : FLT_MAX;
}

__global__ void factor_axis_update_kernel(float* gradients, float* weights, float* momentum, float* velocity,
    size_t len, size_t stride, size_t king_end, size_t hand_end, size_t pair_end,
    float king_alpha, float hand_alpha, float pair_alpha, float progress_alpha, const float* confidence,
    float grad_factor, float lr, float decay, float beta1, float beta2, float epsilon, float step_size,
    int use_denom, int sgd, float min_weight, float max_weight) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= len) return;
    float lo, hi;
    axis_clip_bounds(i / stride, king_end, hand_end, pair_end, king_alpha, hand_alpha, pair_alpha,
        progress_alpha, confidence, min_weight, max_weight, lo, hi);
    float g = gradients[i] * grad_factor;
    if (sgd) {
        float m = beta1 * momentum[i] + g;
        float r = velocity[i];
        weights[i] = sgd_compensated_weight(weights[i], r, m, lr, decay, lo, hi);
        momentum[i] = m;
        velocity[i] = r;
    } else {
        float w = weights[i], m = momentum[i], v = velocity[i];
        radam_update_one(g, lr, step_size, use_denom, decay, beta1, beta2, epsilon, lo, hi, &w, &m, &v);
        weights[i] = w; momentum[i] = m; velocity[i] = v;
    }
    gradients[i] = 0.0f;
}

__global__ void factor_axis_lookahead_kernel(float* weights, float* slow, size_t len, size_t stride,
    size_t king_end, size_t hand_end, size_t pair_end, float king_alpha, float hand_alpha,
    float pair_alpha, float progress_alpha, const float* confidence, float lookahead_alpha,
    int clip_after, float min_weight, float max_weight) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= len) return;
    float lo = -FLT_MAX, hi = FLT_MAX;
    if (clip_after) axis_clip_bounds(i / stride, king_end, hand_end, pair_end, king_alpha, hand_alpha,
        pair_alpha, progress_alpha, confidence, min_weight, max_weight, lo, hi);
    const float w = clip_updated_weight(lookahead_alpha * weights[i] + (1.0f-lookahead_alpha)*slow[i], lo, hi);
    weights[i] = slow[i] = w;
}

extern "C" int bulletou_factor_axis_update_device(BulletOuCudaCppContext* ctx, size_t len, size_t stride,
    size_t king_end, size_t hand_end, size_t pair_end, float king_alpha, float hand_alpha, float pair_alpha,
    float progress_alpha, BulletOuCudaCppF32Buffer* confidence, float gradient_factor, float lr, float decay,
    float beta1, float beta2, float epsilon, float step_size, int use_denom, int sgd, float min_weight,
    float max_weight, float norm_rate, int norm_before, int do_lookahead, float lookahead_alpha, int clip_after,
    BulletOuCudaCppF32Buffer* gradients, BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppF32Buffer* momentum,
    BulletOuCudaCppF32Buffer* velocity, BulletOuCudaCppF32Buffer* slow) {
    if (!stride || len % stride || king_end > hand_end || hand_end > pair_end || pair_end > len / stride)
        return fail_message("invalid factorizer axis clipping layout");
    if (validate_buffer(ctx, gradients, len, "axis gradients") || validate_buffer(ctx, weights, len, "axis weights") ||
        validate_buffer(ctx, momentum, len, "axis momentum") || validate_buffer(ctx, velocity, len, "axis velocity") ||
        validate_buffer(ctx, slow, len, "axis slow") ||
        (confidence && validate_buffer(ctx, confidence, len / stride, "axis confidence")) || set_context_device(ctx)) return -1;
    if (!len) return ok();
    int blocks = 0;
    if (block_count_1d(len, 256, &blocks, "factorizer axis update")) return -1;
    if (!sgd && norm_before && apply_norm_loss(ctx, weights, len, norm_rate)) return -1;
    factor_axis_update_kernel<<<blocks,256,0,ctx->stream>>>(gradients->ptr, weights->ptr, momentum->ptr,
        velocity->ptr, len, stride, king_end, hand_end, pair_end, king_alpha, hand_alpha, pair_alpha,
        progress_alpha, confidence ? confidence->ptr : nullptr, gradient_factor, lr, decay, beta1, beta2,
        epsilon, step_size, use_denom, sgd, min_weight, max_weight);
    if (check_kernel_launch("factorizer axis update")) return -1;
    if (!sgd && !norm_before && apply_norm_loss(ctx, weights, len, norm_rate)) return -1;
    if (!sgd && do_lookahead) {
        factor_axis_lookahead_kernel<<<blocks,256,0,ctx->stream>>>(weights->ptr, slow->ptr, len, stride,
            king_end, hand_end, pair_end, king_alpha, hand_alpha, pair_alpha, progress_alpha,
            confidence ? confidence->ptr : nullptr, lookahead_alpha, clip_after, min_weight, max_weight);
        if (check_kernel_launch("factorizer axis lookahead")) return -1;
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_sgd_momentum_update_device(
    BulletOuCudaCppContext* ctx, size_t len, float gradient_factor, float learning_rate,
    float decay, float beta, float min_weight, float max_weight,
    BulletOuCudaCppF32Buffer* gradients, BulletOuCudaCppF32Buffer* weights,
    BulletOuCudaCppF32Buffer* momentum, BulletOuCudaCppF32Buffer* remainder, BulletOuCudaCppHalfMoments* half_moments) {
    if (validate_buffer(ctx, gradients, len, "SGD gradients") ||
        validate_buffer(ctx, weights, len, "SGD weights") ||
        validate_buffer(ctx, momentum, len, "SGD momentum") ||
        validate_buffer(ctx, remainder, len, "SGD update remainder") || set_context_device(ctx)) return -1;
    if (half_moments && (half_moments->device != ctx->device || half_moments->len != len ||
        half_moments->momentum_scale != FT_SGD_MOMENTUM_SCALE))
        return fail_message("SGD FT FP16 moments require matching device, length and optimizer");
    int blocks = 0;
    if (block_count_1d(len, 256, &blocks, "SGD momentum")) return -1;
    if (len && half_moments) sgd_momentum_update_half_kernel<<<blocks, 256, 0, ctx->stream>>>(gradients->ptr,
        weights->ptr, half_moments->momentum, remainder->ptr, len, gradient_factor, learning_rate, decay, beta,
        min_weight, max_weight, half_moments->momentum_scale, half_moments->clipped);
    else if (len) sgd_momentum_update_kernel<<<blocks, 256, 0, ctx->stream>>>(gradients->ptr, weights->ptr,
        momentum->ptr, remainder->ptr, len, gradient_factor, learning_rate, decay, beta, min_weight, max_weight);
    return check_kernel_launch("SGD momentum update");
}

namespace sfnn2_norm {
    __global__ void dense(float*, unsigned, float, float*);
}

extern "C" int bulletou_cuda_cpp_ranger_update_device(
    BulletOuCudaCppContext* ctx,
    float norm_loss_rate,
    int norm_loss_before,
    size_t len,
    float gradient_factor,
    float learning_rate,
    float step_size,
    int use_denom,
    float decay,
    float beta1,
    float beta2,
    float epsilon,
    float min_weight,
    float max_weight,
    int do_lookahead,
    float lookahead_alpha,
    int clip_after_lookahead,
    BulletOuCudaCppF32Buffer* gradients,
    BulletOuCudaCppF32Buffer* weights,
    BulletOuCudaCppF32Buffer* momentum,
    BulletOuCudaCppF32Buffer* velocity,
    BulletOuCudaCppF32Buffer* slow_params,
    BulletOuCudaCppHalfMoments* half_moments, int overwrite_gradients,
    BulletOuCudaCppF32Buffer* row_scales, size_t row_width, float row_rate) {
    if (validate_buffer(ctx, gradients, len, "gradients") != 0 || validate_buffer(ctx, weights, len, "weights") != 0 ||
        (!half_moments && (validate_buffer(ctx, momentum, len, "momentum") != 0 || validate_buffer(ctx, velocity, len, "velocity") != 0)) ||
        validate_buffer(ctx, slow_params, len, "slow_params") != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (half_moments && (half_moments->device != ctx->device || half_moments->len != len || len % 4 != 0 ||
        half_moments->momentum_scale != FT_MOMENTUM_SCALE))
        return fail_message("FT FP16 moments require matching device and vector-aligned length");
    if (len == 0) {
        return ok();
    }

    constexpr int threads = 256;
    const bool use_vec4 = (len % 4) == 0;
    const size_t update_threads = use_vec4 ? len / 4 : len;
    int blocks = 0;
    if (block_count_1d(update_threads, threads, &blocks, "radam_update_reset_gradients_kernel") != 0) {
        return -1;
    }
    if (row_scales) {
        if (!row_width || row_width % 4 || row_width > 4096 || len % row_width ||
            len / 4 > UINT_MAX || len / row_width > INT_MAX || half_moments || norm_loss_rate != 0.f ||
            !std::isfinite(row_rate) || row_rate <= 0.f ||
            validate_buffer(ctx,row_scales,len/row_width,"Ranger row scales"))
            return fail_message("invalid Ranger per-row norm correction");
        sfnn2_norm::dense<<<len/row_width,128,0,ctx->stream>>>(weights->ptr,row_width,row_rate,row_scales->ptr);
        if (check_kernel_launch("Ranger row norm calculation")) return -1;
    }
    if (norm_loss_before && apply_norm_loss(ctx, weights, len, norm_loss_rate) != 0) return -1;
    // Dense SFNNv20 gradients are overwritten on the next pass. Keep the
    // separate path whenever a post-update norm operation could intervene.
    const bool fuse_lookahead = do_lookahead && overwrite_gradients && use_vec4 &&
        !half_moments && norm_loss_rate == 0.f;
    const float lookahead_min = clip_after_lookahead ? min_weight : -FLT_MAX;
    const float lookahead_max = clip_after_lookahead ? max_weight : FLT_MAX;
    if (half_moments) {
        radam_update_reset_gradients_half_moments_kernel<<<blocks, threads, 0, ctx->stream>>>(
            gradients->ptr, weights->ptr, half_moments->momentum, half_moments->velocity, len / 4,
            gradient_factor, learning_rate, step_size, use_denom, decay, beta1, beta2, epsilon,
            min_weight, max_weight, half_moments->clipped);
        if (check_kernel_launch("radam FT FP16 moments update")) return -1;
    } else if (use_vec4) {
        auto launch = [&](auto fuse) {
            radam_update_reset_gradients_vec4_kernel<decltype(fuse)::value><<<blocks, threads, 0, ctx->stream>>>(
                gradients->ptr,
                weights->ptr,
                momentum->ptr,
                velocity->ptr,
                len / 4,
                gradient_factor,
                learning_rate,
                step_size,
                use_denom,
                decay,
                beta1,
                beta2,
                epsilon,
                min_weight,
                max_weight,
                (len >= (1u << 24) || std::getenv("BULLETOU_ZERO_UPDATE_TEST") != nullptr) &&
                    std::getenv("BULLETOU_ZERO_UPDATE_REFERENCE") == nullptr && decay == 0.0f &&
                    std::isfinite(gradient_factor) && gradient_factor > 0.0f &&
                    std::isfinite(learning_rate) && learning_rate > 0.0f && std::isfinite(step_size) && step_size > 0.0f &&
                    std::isfinite(learning_rate * step_size) && beta1 >= 0.0f && beta1 <= 1.0f && !std::signbit(beta1) &&
                    beta2 >= 0.0f && beta2 <= 1.0f && !std::signbit(beta2) &&
                    (!use_denom || (std::isfinite(epsilon) && epsilon >= FLT_MIN)),
                !overwrite_gradients, row_scales ? row_scales->ptr : nullptr, row_width / 4,
                slow_params->ptr, lookahead_alpha, lookahead_min, lookahead_max);
        };
        if (fuse_lookahead) launch(std::true_type{});
        else launch(std::false_type{});
        if (check_kernel_launch("radam_update_reset_gradients_vec4_kernel launch") != 0) {
            return -1;
        }
    } else {
        radam_update_reset_gradients_kernel<<<blocks, threads, 0, ctx->stream>>>(
            gradients->ptr,
            weights->ptr,
            momentum->ptr,
            velocity->ptr,
            len,
            gradient_factor,
            learning_rate,
            step_size,
            use_denom,
            decay,
            beta1,
            beta2,
            epsilon,
            min_weight,
            max_weight);
        if (check_kernel_launch("radam_update_reset_gradients_kernel launch") != 0) {
            return -1;
        }
    }

    if (!norm_loss_before && apply_norm_loss(ctx, weights, len, norm_loss_rate) != 0) return -1;
    if (do_lookahead != 0 && !fuse_lookahead) {
        if (use_vec4) {
            ranger_lookahead_vec4_kernel<<<blocks, threads, 0, ctx->stream>>>(
                weights->ptr, slow_params->ptr, len / 4, lookahead_alpha, lookahead_min, lookahead_max);
            if (check_kernel_launch("ranger_lookahead_vec4_kernel launch") != 0) {
                return -1;
            }
        } else {
            ranger_lookahead_kernel<<<blocks, threads, 0, ctx->stream>>>(
                weights->ptr, slow_params->ptr, len, lookahead_alpha, lookahead_min, lookahead_max);
            if (check_kernel_launch("ranger_lookahead_kernel launch") != 0) {
                return -1;
            }
        }
    }

    return ok();
}

// Non-owning views let the existing optimizer kernels update disjoint FT
// parameter groups with different learning rates while retaining their state.
// Column normalization, RAdam and optional Lookahead share one traversal.
// The compact Threat columns map onto the two halves of the full FT.
// Compare the representation, including signed zeros and NaN payloads.
// Only redundant stores are omitted. Even a zero gradient updates momentum.
__device__ __forceinline__ bool sfnn2_changed(float4 a, float4 b) {
    return ((__float_as_uint(a.x) ^ __float_as_uint(b.x)) |
            (__float_as_uint(a.y) ^ __float_as_uint(b.y)) |
            (__float_as_uint(a.z) ^ __float_as_uint(b.z)) |
            (__float_as_uint(a.w) ^ __float_as_uint(b.w))) != 0;
}

struct alignas(8) Sfnn2Half4 { __half2 lo, hi; };

// Kept in sync with Rust FtWindowUpdate. All rates include RAdam rectification.
struct FtWindowUpdate {
    float keep1, gain1, keep2, prior, gradient, rate, decay;
};
static_assert(sizeof(FtWindowUpdate) == 7 * sizeof(float));

// Definitions shared with the standalone forward packer.
__device__ __forceinline__ size_t sfnn2_threat_pair(size_t row);
template<typename Output> __device__ __forceinline__ Output sfnn2_forward_copy(float4 x);
constexpr unsigned Sfnn2NormParts = 256;
struct alignas(8) Sfnn2ForwardHalf4 { __half2 lo, hi; };

template<bool Half, bool Masked, bool Windowed, bool Pack = false, typename Output = char4>
__global__ void sfnn2_ranger_norm_update(float4* grad, float4* weights, void* m, void* v, float4* slow,
    const float4* factors, unsigned n, unsigned stride, unsigned width, float gradient_factor,
    float lr, float step, int denom, float decay, float beta1, float beta2, float eps,
    float lower, float upper, int lookahead, float alpha, int post_clip, unsigned long long* counts, unsigned* mask, const int* active_rows, FtWindowUpdate win, bool retain_grad,
    Output* cache, float4* partial, const float4* partners, unsigned shared_rows, bool threat) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (!Pack) { if (i >= n) return; }
    unsigned col = i % stride;
    if (col >= stride/2) col += (width-stride)/2;
    const float4 f = factors[col];
    const auto update_vector = [&](unsigned i) {
        const float4 g = (!active_rows || active_rows[i / stride]) ? grad[i] : make_float4(0.f,0.f,0.f,0.f);
        const float4 original = weights[i];
        float4 w = original, moment, velocity;
        const unsigned lane = i % 32;
        unsigned live = ~0u;
        if constexpr (Masked) {
            // One bit per float4, set if either moment is not all positive zero.
            // The launch guarantees complete warps and disjoint mask words.
            live = __shfl_sync(0xffffffffu, lane == 0 ? mask[i / 32] : 0u, 0);
        }
        Sfnn2Half4 hm, hv;
        if constexpr (Half) {
            if (!Masked || (live & (1u << lane))) {
                hm = static_cast<const Sfnn2Half4*>(m)[i];
                hv = static_cast<const Sfnn2Half4*>(v)[i];
            } else {
                hm.lo = hm.hi = hv.lo = hv.hi = __float2half2_rn(0.f);
            }
            const float2 a = __half22float2(hm.lo), b = __half22float2(hm.hi);
            const float2 c = __half22float2(hv.lo), d = __half22float2(hv.hi);
            moment = make_float4(a.x/FT_MOMENTUM_SCALE,a.y/FT_MOMENTUM_SCALE,b.x/FT_MOMENTUM_SCALE,b.y/FT_MOMENTUM_SCALE);
            velocity = make_float4(c.x/FT_VELOCITY_SCALE,c.y/FT_VELOCITY_SCALE,d.x/FT_VELOCITY_SCALE,d.y/FT_VELOCITY_SCALE);
        } else if (Masked && !(live & (1u << lane))) {
            moment = velocity = make_float4(0.f,0.f,0.f,0.f);
        } else {
            moment = static_cast<float4*>(m)[i];
            velocity = static_cast<float4*>(v)[i];
        }
        const float4 old_m = moment, old_v = velocity;
        const float4 zero = make_float4(0.f,0.f,0.f,0.f);
        if (!retain_grad && sfnn2_changed(g, zero)) grad[i] = zero;
        const auto update = [&](float& weight, float factor, float gradient, float& mt, float& vt, bool last = false) {
            weight = __fmul_rn(weight, factor);
            if constexpr (Windowed) {
                const float g = gradient_factor * gradient;
                const float direction = win.prior * mt + win.gradient * g;
                mt = win.keep1 * mt + win.gain1 * g;
                vt = win.keep2 * vt + (1.f-beta2) * g * g;
                weight = clip_updated_weight(weight * win.decay - win.rate * (direction / (sqrtf(vt)+eps)), lower, upper);
            } else radam_update_one(gradient_factor*gradient,lr,step,denom,decay,beta1,beta2,eps,lower,upper,&weight,&mt,&vt,Pack && last);
        };
        update(w.x,f.x,g.x,moment.x,velocity.x);
        update(w.y,f.y,g.y,moment.y,velocity.y);
        update(w.z,f.z,g.z,moment.z,velocity.z);
        // Match the standalone vector update: nvcc rounds the decayed
        // weight before the final FMA for the last component. Moving the
        // vector into a loop otherwise changes that contraction.
        update(w.w,f.w,g.w,moment.w,velocity.w,true);
        if constexpr (Half) {
            const auto store = [&](void* dst, float4 val, float scale, Sfnn2Half4 prev) {
                Sfnn2Half4 out;
                out.lo = __floats2half2_rn(ft_half_moment_scaled(val.x,scale,counts),ft_half_moment_scaled(val.y,scale,counts));
                out.hi = __floats2half2_rn(ft_half_moment_scaled(val.z,scale,counts),ft_half_moment_scaled(val.w,scale,counts));
                // Compare stored bits after rounding and clipping. Only positive
                // zero can be reconstructed without reading the next step.
                const auto bits = [](Sfnn2Half4 h) {
                    uint2 u;
                    static_assert(sizeof(u) == sizeof(h));
                    memcpy(&u, &h, sizeof(u));
                    return u;
                };
                const uint2 a = bits(out), b = bits(prev);
                if (a.x != b.x || a.y != b.y) static_cast<Sfnn2Half4*>(dst)[i] = out;
                return a.x | a.y;
            };
            const unsigned mb = store(m,moment,FT_MOMENTUM_SCALE,hm);
            const unsigned vb = store(v,velocity,FT_VELOCITY_SCALE,hv);
            if constexpr (Masked) {
                const unsigned next = __ballot_sync(0xffffffffu, (mb | vb) != 0);
                if (lane == 0 && live != next) mask[i / 32] = next;
            }
        } else {
            if constexpr (Masked) {
                const unsigned next = __ballot_sync(0xffffffffu,
                    sfnn2_changed(moment, zero) || sfnn2_changed(velocity, zero));
                if (lane == 0 && live != next) mask[i / 32] = next;
            }
            if (sfnn2_changed(old_m, moment)) static_cast<float4*>(m)[i] = moment;
            if (sfnn2_changed(old_v, velocity)) static_cast<float4*>(v)[i] = velocity;
        }
        if (lookahead) {
            const float4 prev = slow[i];
            const auto mix = [&](float x, float y) {
                return clip_updated_weight(alpha*x+(1.f-alpha)*y, post_clip?lower:-FLT_MAX, post_clip?upper:FLT_MAX);
            };
            w = make_float4(mix(w.x,prev.x),mix(w.y,prev.y),mix(w.z,prev.z),mix(w.w,prev.w));
            // The fast and slow weights can change independently. Compare against
            // the previous slow value, including the sign of zero, before storing.
            if (sfnn2_changed(prev, w)) slow[i] = w;
        }
        // Even inactive rows can change through normalization, clipping or Lookahead.
        // Compare the final bits so signed zero and nonfinite values are preserved.
        if (sfnn2_changed(original, w)) weights[i] = w;
        return w;
    };
    if constexpr (!Pack) {
        update_vector(i);
    } else {
        // One thread per (norm partition, column). Preserve pack_reduce's
        // row order, including the transition from pieces to Threat.
        const unsigned local = i % stride;
        const unsigned slot = (i / stride) * width + col;
        float4 sum = threat ? partial[slot] : float4{};
        for (; i < n; i += stride * Sfnn2NormParts) {
            const float4 w = update_vector(i);
            const unsigned row = i / stride;
            const float4 y = shared_rows ? partners[(threat ? sfnn2_threat_pair(row) : row % shared_rows) * stride + local] : float4{};
            cache[i] = sfnn2_forward_copy<Output>(make_float4(w.x+y.x,w.y+y.y,w.z+y.z,w.w+y.w));
            sum.x += w.x*w.x; sum.y += w.y*w.y;
            sum.z += w.z*w.z; sum.w += w.w*w.w;
        }
        partial[slot] = sum;
    }
}

extern "C" int bulletou_cuda_cpp_ranger_update_range_device(
    BulletOuCudaCppContext* ctx, size_t total, size_t offset, size_t count,
    float norm_loss_rate, int norm_loss_before, float gradient_factor, float learning_rate,
    float step_size, int use_denom, float decay, float beta1, float beta2, float epsilon,
    float min_weight, float max_weight, int do_lookahead, float lookahead_alpha,
    int clip_after_lookahead, int sgd, BulletOuCudaCppF32Buffer* gradients,
    BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppF32Buffer* momentum,
    BulletOuCudaCppF32Buffer* velocity, BulletOuCudaCppF32Buffer* slow,
    BulletOuCudaCppHalfMoments* half, size_t norm_stride, size_t norm_width,
    BulletOuCudaCppI32Buffer* live_moments, BulletOuCudaCppI32Buffer* active_rows, size_t row_start,
    const FtWindowUpdate* window, BulletOuCudaCppF32Buffer* products, int retain_grad,
    BulletOuCudaCppF32Buffer* cache, BulletOuCudaCppF32Buffer* partial, size_t partner_start, size_t shared_rows, int float_bits) {
    if (!ctx || offset > total || count > total - offset || norm_loss_rate != 0.0f)
        return fail_message("invalid optimizer range or unsupported norm loss");
    if (validate_buffer(ctx, gradients, total, "range gradients") ||
        validate_buffer(ctx, weights, total, "range weights") ||
        validate_buffer(ctx, slow, total, "range slow") ||
        ((!half || sgd) && (validate_buffer(ctx, momentum, total, "range momentum") ||
                             validate_buffer(ctx, velocity, total, "range velocity"))) ||
        set_context_device(ctx)) return -1;
    if (count % 4 == 0 && offset % 4 != 0)
        return fail_message("unaligned vector optimizer range");
    if (half && (half->device != ctx->device || half->len != total ||
                 (!sgd && ((offset % 4) != 0 || (count % 4) != 0))))
        return fail_message("invalid FP16 moment optimizer range");
    if (count == 0) return ok();
    if (window && (!norm_stride || !use_denom || !products ||
        validate_buffer(ctx,products,norm_width,"FT window scales")))
        return fail_message("invalid Ranger FT update window");
    if (learning_rate == 0.0f && !window) {
        const auto err = cudaMemsetAsync(gradients->ptr + offset, 0, count * sizeof(float), ctx->stream);
        return err == cudaSuccess ? ok() : fail("clear frozen optimizer range", err);
    }
    BulletOuCudaCppF32Buffer g{gradients->device, count, gradients->ptr + offset};
    BulletOuCudaCppF32Buffer w{weights->device, count, weights->ptr + offset};
    BulletOuCudaCppF32Buffer m{momentum->device, momentum->len ? count : 0, momentum->len ? momentum->ptr + offset : nullptr};
    BulletOuCudaCppF32Buffer v{velocity->device, velocity->len ? count : 0, velocity->len ? velocity->ptr + offset : nullptr};
    BulletOuCudaCppF32Buffer s{slow->device, count, slow->ptr + offset};
    BulletOuCudaCppHalfMoments h{};
    if (half) {
        h = *half; h.len = count; h.momentum += offset; h.velocity += offset;
    }
    if (norm_stride) {
        if (sgd || norm_stride > norm_width || norm_width > 4096 || norm_width % 8 || norm_stride % 8 ||
            count % norm_stride || (!window && !ctx->sfnn2_norm_partials) || count/4 > UINT_MAX - 256 ||
            (half && h.momentum_scale != FT_MOMENTUM_SCALE))
            return fail_message("invalid packed FT column norm update");
        if (active_rows && (row_start > active_rows->len || count/norm_stride > active_rows->len - row_start ||
            validate_i32_buffer(ctx,active_rows,active_rows->len,"FT active rows")))
            return fail_message("invalid packed FT active rows");
        if (live_moments && (offset % 128 || count % 128 ||
            validate_i32_buffer(ctx,live_moments,total/128,"FT moment mask")))
            return fail_message("invalid packed FT moment mask");
        if (cache && ((float_bits != 0 && float_bits != 16 && float_bits != 32) || !live_moments || norm_stride%128 || norm_width%128 ||
            (!offset && norm_stride != norm_width) || (offset && (count/norm_stride != 216720 || (shared_rows && shared_rows != 324))) ||
            partner_start < offset+count || partner_start > total || partner_start%4 ||
            shared_rows > (total-partner_start)/norm_stride ||
            validate_buffer(ctx,cache,(offset+count)/(float_bits == 32 ? 1 : float_bits == 16 ? 2 : 4),"updated FT cache") ||
            validate_buffer(ctx,partial,norm_width*Sfnn2NormParts,"updated FT norm")))
            return fail_message("invalid packed FT update cache");
        const auto run = [&](auto hp, auto masked, auto grouped, auto pack) {
            constexpr bool fused = !std::is_same_v<decltype(pack),std::nullptr_t>;
            using Output = std::conditional_t<fused,std::remove_pointer_t<decltype(pack)>,char4>;
            const unsigned threads = fused ? 128 : 256;
            const unsigned blocks = fused ? (norm_stride/4)*Sfnn2NormParts/threads : (count/4+255)/256;
            sfnn2_ranger_norm_update<decltype(hp)::value,decltype(masked)::value,decltype(grouped)::value,fused,Output><<<blocks,threads,0,ctx->stream>>>(
                reinterpret_cast<float4*>(g.ptr), reinterpret_cast<float4*>(w.ptr),
                half ? static_cast<void*>(h.momentum) : static_cast<void*>(m.ptr),
                half ? static_cast<void*>(h.velocity) : static_cast<void*>(v.ptr),
                reinterpret_cast<float4*>(s.ptr),reinterpret_cast<float4*>(window ? products->ptr : ctx->sfnn2_norm_partials),
                count/4,norm_stride/4,norm_width/4,gradient_factor,learning_rate,step_size,use_denom,decay,
                beta1,beta2,epsilon,min_weight,max_weight,do_lookahead,lookahead_alpha,clip_after_lookahead,
                half ? h.clipped : nullptr,
                live_moments ? reinterpret_cast<unsigned*>(live_moments->ptr) + offset/128 : nullptr,
                active_rows ? active_rows->ptr + row_start : nullptr, window ? *window : FtWindowUpdate{}, retain_grad && active_rows,
                fused ? reinterpret_cast<Output*>(cache->ptr)+offset/4 : nullptr,
                fused ? reinterpret_cast<float4*>(partial->ptr) : nullptr,
                fused ? reinterpret_cast<const float4*>(weights->ptr+partner_start) : nullptr,shared_rows,offset!=0);
        };
        const auto launch = [&](auto hp, auto masked) {
            if constexpr (decltype(masked)::value) {
                if (cache) {
                    const auto build = [&](auto grouped) {
                        if (float_bits == 32) return run(hp,masked,grouped,reinterpret_cast<float4*>(cache->ptr));
                        if (float_bits == 16) return run(hp,masked,grouped,reinterpret_cast<Sfnn2ForwardHalf4*>(cache->ptr));
                        return run(hp,masked,grouped,reinterpret_cast<char4*>(cache->ptr));
                    };
                    if (window) return build(std::true_type{});
                    return build(std::false_type{});
                }
            }
            if (window) run(hp,masked,std::true_type{},nullptr);
            else run(hp,masked,std::false_type{},nullptr);
        };
        if (half && live_moments) launch(std::true_type{},std::true_type{});
        else if (half) launch(std::true_type{},std::false_type{});
        else if (live_moments) launch(std::false_type{},std::true_type{});
        else launch(std::false_type{},std::false_type{});
        return check_kernel_launch("packed FT column norm update");
    }
    if (sgd) return bulletou_cuda_cpp_sgd_momentum_update_device(ctx, count, gradient_factor,
        learning_rate, decay, beta1, min_weight, max_weight, &g, &w, &m, &v, half ? &h : nullptr);
    return bulletou_cuda_cpp_ranger_update_device(ctx, 0.0f, norm_loss_before, count,
        gradient_factor, learning_rate, step_size, use_denom, decay, beta1, beta2, epsilon,
        min_weight, max_weight, do_lookahead, lookahead_alpha, clip_after_lookahead,
        &g, &w, &m, &v, &s, half ? &h : nullptr, 0, nullptr, 0, 0.f);
}

extern "C" int bulletou_cuda_cpp_ranger_update_stacked_dirty_device(
    BulletOuCudaCppContext* ctx,
    float norm_loss_rate,
    int norm_loss_before,
    size_t len,
    size_t stride,
    size_t dirty_count,
    float gradient_factor,
    float learning_rate,
    float step_size,
    int use_denom,
    float decay,
    float beta1,
    float beta2,
    float epsilon,
    float min_weight,
    float max_weight,
    int do_lookahead,
    float lookahead_alpha,
    int clip_after_lookahead,
    const BulletOuCudaCppI32Buffer* dirty_buckets,
    BulletOuCudaCppF32Buffer* gradients,
    BulletOuCudaCppF32Buffer* weights,
    BulletOuCudaCppF32Buffer* momentum,
    BulletOuCudaCppF32Buffer* velocity,
    BulletOuCudaCppF32Buffer* slow_params) {
    if (validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(dirty_buckets), dirty_count, "dirty_buckets") != 0 ||
        validate_buffer(ctx, gradients, len, "gradients") != 0 || validate_buffer(ctx, weights, len, "weights") != 0 ||
        validate_buffer(ctx, momentum, len, "momentum") != 0 || validate_buffer(ctx, velocity, len, "velocity") != 0 ||
        validate_buffer(ctx, slow_params, len, "slow_params") != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (len == 0 || stride == 0 || dirty_count == 0) {
        return ok();
    }
    if (dirty_count > SIZE_MAX / stride) {
        return fail_message("ranger dirty stacked update length overflow");
    }

    constexpr int threads = 256;
    const bool use_vec4 = (stride % 4) == 0 && (len % 4) == 0;
    const size_t effective_stride = use_vec4 ? stride / 4 : stride;
    const size_t effective_len = use_vec4 ? len / 4 : len;
    const size_t update_threads = dirty_count * effective_stride;
    int blocks = 0;
    if (block_count_1d(update_threads, threads, &blocks, "radam_update_reset_gradients_stacked_dirty_kernel") != 0) {
        return -1;
    }

    if (learning_rate == 0.0f) {
        if (use_vec4) {
            clear_gradients_stacked_dirty_vec4_kernel<<<blocks, threads, 0, ctx->stream>>>(
                dirty_buckets->ptr,
                dirty_count,
                effective_stride,
                effective_len,
                gradients->ptr);
            if (check_kernel_launch("clear_gradients_stacked_dirty_vec4_kernel launch") != 0) {
                return -1;
            }
        } else {
            clear_gradients_stacked_dirty_kernel<<<blocks, threads, 0, ctx->stream>>>(
                dirty_buckets->ptr,
                dirty_count,
                stride,
                len,
                gradients->ptr);
            if (check_kernel_launch("clear_gradients_stacked_dirty_kernel launch") != 0) {
                return -1;
            }
        }
        return ok();
    }

    if (norm_loss_before && apply_norm_loss(ctx, weights, len, norm_loss_rate) != 0) return -1;
    if (use_vec4) {
        radam_update_reset_gradients_stacked_dirty_vec4_kernel<<<blocks, threads, 0, ctx->stream>>>(
            dirty_buckets->ptr,
            dirty_count,
            effective_stride,
            effective_len,
            gradients->ptr,
            weights->ptr,
            momentum->ptr,
            velocity->ptr,
            gradient_factor,
            learning_rate,
            step_size,
            use_denom,
            decay,
            beta1,
            beta2,
            epsilon,
            min_weight,
            max_weight);
        if (check_kernel_launch("radam_update_reset_gradients_stacked_dirty_vec4_kernel launch") != 0) {
            return -1;
        }
    } else {
        radam_update_reset_gradients_stacked_dirty_kernel<<<blocks, threads, 0, ctx->stream>>>(
            dirty_buckets->ptr,
            dirty_count,
            stride,
            len,
            gradients->ptr,
            weights->ptr,
            momentum->ptr,
            velocity->ptr,
            gradient_factor,
            learning_rate,
            step_size,
            use_denom,
            decay,
            beta1,
            beta2,
            epsilon,
            min_weight,
            max_weight);
        if (check_kernel_launch("radam_update_reset_gradients_stacked_dirty_kernel launch") != 0) {
            return -1;
        }
    }

    if (!norm_loss_before && apply_norm_loss(ctx, weights, len, norm_loss_rate) != 0) return -1;
    if (do_lookahead != 0) {
        const float lookahead_min = clip_after_lookahead ? min_weight : -FLT_MAX;
        const float lookahead_max = clip_after_lookahead ? max_weight : FLT_MAX;
        if (use_vec4) {
            ranger_lookahead_stacked_dirty_vec4_kernel<<<blocks, threads, 0, ctx->stream>>>(
                dirty_buckets->ptr,
                dirty_count,
                effective_stride,
                effective_len,
                weights->ptr,
                slow_params->ptr,
                lookahead_alpha,
                lookahead_min,
                lookahead_max);
            if (check_kernel_launch("ranger_lookahead_stacked_dirty_vec4_kernel launch") != 0) {
                return -1;
            }
        } else {
            ranger_lookahead_stacked_dirty_kernel<<<blocks, threads, 0, ctx->stream>>>(
                dirty_buckets->ptr,
                dirty_count,
                stride,
                len,
                weights->ptr,
                slow_params->ptr,
                lookahead_alpha,
                lookahead_min,
                lookahead_max);
            if (check_kernel_launch("ranger_lookahead_stacked_dirty_kernel launch") != 0) {
                return -1;
            }
        }
    }

    return ok();
}

extern "C" int bulletou_cuda_cpp_nnue_forward_device(
    BulletOuCudaCppContext* ctx,
    size_t input_size,
    size_t l1,
    size_t l2,
    size_t l3,
    size_t batch,
    size_t max_active,
    const BulletOuCudaCppI32Buffer* stm_indices,
    const BulletOuCudaCppI32Buffer* nstm_indices,
    const BulletOuCudaCppF32Buffer* l0w,
    const BulletOuCudaCppF32Buffer* l0b,
    const BulletOuCudaCppF32Buffer* l1w,
    const BulletOuCudaCppF32Buffer* l1b,
    const BulletOuCudaCppF32Buffer* l2w,
    const BulletOuCudaCppF32Buffer* l2b,
    const BulletOuCudaCppF32Buffer* outw,
    const BulletOuCudaCppF32Buffer* outb,
    BulletOuCudaCppF32Buffer* stm_l0,
    BulletOuCudaCppF32Buffer* nstm_l0,
    BulletOuCudaCppF32Buffer* combined,
    BulletOuCudaCppF32Buffer* hidden1,
    BulletOuCudaCppF32Buffer* hidden2,
    BulletOuCudaCppF32Buffer* output) {
    if (validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(stm_indices), batch * max_active, "stm_indices") != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(nstm_indices), batch * max_active, "nstm_indices") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l0w), nnue_l0w_len_for_shape(input_size, l1), "l0w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l0b), l1, "l0b") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1w), l1 * 2 * l2, "l1w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1b), l2, "l1b") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2w), l2 * l3, "l2w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2b), l3, "l2b") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(outw), l3, "outw") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(outb), 1, "outb") != 0 ||
        validate_buffer(ctx, stm_l0, batch * l1, "stm_l0") != 0 ||
        validate_buffer(ctx, nstm_l0, batch * l1, "nstm_l0") != 0 ||
        validate_buffer(ctx, combined, batch * l1 * 2, "combined") != 0 ||
        validate_buffer(ctx, hidden1, batch * l2, "hidden1") != 0 ||
        validate_buffer(ctx, hidden2, batch * l3, "hidden2") != 0 ||
        validate_buffer(ctx, output, batch, "output") != 0) {
        return -1;
    }

    if (launch_nnue_forward_kernels(
            ctx,
            input_size,
            l1,
            l2,
            l3,
            batch,
            max_active,
            stm_indices->ptr,
            nstm_indices->ptr,
            l0w->ptr,
            l0b->ptr,
            l1w->ptr,
            l1b->ptr,
            l2w->ptr,
            l2b->ptr,
            outw->ptr,
            outb->ptr,
            stm_l0->ptr,
            nstm_l0->ptr,
            combined->ptr,
            hidden1->ptr,
            hidden2->ptr,
            output->ptr) != 0) {
        return -1;
    }

    return ok();
}

extern "C" int bulletou_cuda_cpp_sfnn_build_quantized_proxy_device(
    BulletOuCudaCppContext* ctx,
    size_t src_input_size,
    size_t dst_input_size,
    size_t virtual_rows,
    size_t ft_size,
    size_t l1_hidden,
    int l1_skip,
    size_t l2_size,
    size_t num_stacks,
    size_t l1_group_count,
    size_t l1_common_size,
    size_t l1_shard_size,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    const BulletOuCudaCppF32Buffer* src_l0w,
    const BulletOuCudaCppF32Buffer* src_l0b,
    const BulletOuCudaCppF32Buffer* src_l1w,
    const BulletOuCudaCppF32Buffer* src_l1b,
    const BulletOuCudaCppF32Buffer* src_l1fw,
    const BulletOuCudaCppF32Buffer* src_l1fb,
    int has_l1f,
    const BulletOuCudaCppF32Buffer* src_l1axw,
    const BulletOuCudaCppF32Buffer* src_l1axb,
    int has_l1ax,
    const BulletOuCudaCppF32Buffer* src_l2w,
    const BulletOuCudaCppF32Buffer* src_l2b,
    const BulletOuCudaCppF32Buffer* src_l2fw,
    const BulletOuCudaCppF32Buffer* src_l2fb,
    int has_l2f,
    const BulletOuCudaCppF32Buffer* src_l2axw,
    const BulletOuCudaCppF32Buffer* src_l2axb,
    int has_l2ax,
    const BulletOuCudaCppF32Buffer* src_l3w,
    const BulletOuCudaCppF32Buffer* src_l3b,
    const BulletOuCudaCppF32Buffer* src_l3fw,
    const BulletOuCudaCppF32Buffer* src_l3fb,
    int has_l3f,
    const BulletOuCudaCppF32Buffer* src_l3axw,
    const BulletOuCudaCppF32Buffer* src_l3axb,
    int has_l3ax,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float ft_factorizer_alpha,
    float factorizer_shared_alpha,
    float factorizer_king_axis_alpha,
    float factorizer_hand_axis_alpha,
    float factorizer_progress_axis_alpha,
    float factorizer_pair_alpha,
    const BulletOuCudaCppF32Buffer* residual_count_gates,
    const BulletOuCudaCppF32Buffer* factorizer_axis_confidences,
    BulletOuCudaCppF32Buffer* dst_l0w,
    BulletOuCudaCppF32Buffer* dst_l0b,
    BulletOuCudaCppF32Buffer* dst_l1w,
    BulletOuCudaCppF32Buffer* dst_l1b,
    BulletOuCudaCppF32Buffer* dst_l2w,
    BulletOuCudaCppF32Buffer* dst_l2b,
    BulletOuCudaCppF32Buffer* dst_l3w,
    BulletOuCudaCppF32Buffer* dst_l3b, int skip_ft_weights) {
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (src_input_size == 0 || dst_input_size == 0 || ft_size == 0 || l2_size == 0 || num_stacks == 0) {
        return fail_message("sfnn quantized GPU proxy dimensions must be non-zero");
    }
    if (!(src_input_size == dst_input_size ||
          (virtual_rows != 0 && src_input_size == dst_input_size + virtual_rows))) {
        return fail_message("sfnn quantized GPU proxy input sizes do not match base/factorized layout");
    }
    if (validate_sfnn_shape(
            src_input_size,
            ft_size,
            l1_hidden,
            l1_skip,
            l2_size,
            num_stacks,
            l1_group_count,
            l1_common_size,
            l1_shard_size,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            1,
            1) != 0) {
        return -1;
    }

    const size_t l1_out = sfnn_l1_out_for_shape(l1_hidden, l1_skip);
    const size_t l2_in = l1_hidden * 2;
    const size_t axis_count = sfnn_factorizer_axis_count(
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair);
    const size_t src_l0w_len = src_input_size * ft_size;
    const size_t dst_l0w_len = dst_input_size * ft_size;
    const size_t l1w_len = num_stacks * l1_out * ft_size;
    const size_t src_l1w_len = sfnn_l1w_len_for_shape(ft_size,l1_hidden,l1_skip,num_stacks,
        l1_group_count,l1_common_size,l1_shard_size);
    const size_t l1b_len = num_stacks * l1_out;
    const size_t l2w_len = num_stacks * l2_size * l2_in;
    const size_t l2b_len = num_stacks * l2_size;
    const size_t l3w_len = num_stacks * l2_size;
    const size_t l3b_len = num_stacks;
    const float* residual_count_gates_ptr = nullptr;
    const float* factorizer_axis_confidences_ptr = nullptr;

    if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l0w), src_l0w_len, "sfnn proxy src l0w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l0b), ft_size, "sfnn proxy src l0b") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l1w), src_l1w_len, "sfnn proxy src l1w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l1b), l1b_len, "sfnn proxy src l1b") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l2w), l2w_len, "sfnn proxy src l2w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l2b), l2b_len, "sfnn proxy src l2b") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l3w), l3w_len, "sfnn proxy src l3w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l3b), l3b_len, "sfnn proxy src l3b") != 0 ||
        validate_buffer(ctx, dst_l0w, dst_l0w_len, "sfnn proxy dst l0w") != 0 ||
        validate_buffer(ctx, dst_l0b, ft_size, "sfnn proxy dst l0b") != 0 ||
        validate_buffer(ctx, dst_l1w, l1w_len, "sfnn proxy dst l1w") != 0 ||
        validate_buffer(ctx, dst_l1b, l1b_len, "sfnn proxy dst l1b") != 0 ||
        validate_buffer(ctx, dst_l2w, l2w_len, "sfnn proxy dst l2w") != 0 ||
        validate_buffer(ctx, dst_l2b, l2b_len, "sfnn proxy dst l2b") != 0 ||
        validate_buffer(ctx, dst_l3w, l3w_len, "sfnn proxy dst l3w") != 0 ||
        validate_buffer(ctx, dst_l3b, l3b_len, "sfnn proxy dst l3b") != 0) {
        return -1;
    }

    if (has_l1f != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l1fw), ft_size * l1_out, "sfnn proxy src l1fw") != 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l1fb), l1_out, "sfnn proxy src l1fb") != 0) {
            return -1;
        }
    }
    if (has_l1ax != 0) {
        if (axis_count == 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l1axw), axis_count * ft_size * l1_out, "sfnn proxy src l1axw") != 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l1axb), axis_count * l1_out, "sfnn proxy src l1axb") != 0) {
            return -1;
        }
    }
    if (has_l2f != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l2fw), l2_size * l2_in, "sfnn proxy src l2fw") != 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l2fb), l2_size, "sfnn proxy src l2fb") != 0) {
            return -1;
        }
    }
    if (has_l2ax != 0) {
        if (axis_count == 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l2axw), axis_count * l2_size * l2_in, "sfnn proxy src l2axw") != 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l2axb), axis_count * l2_size, "sfnn proxy src l2axb") != 0) {
            return -1;
        }
    }
    if (has_l3f != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l3fw), l2_size, "sfnn proxy src l3fw") != 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l3fb), 1, "sfnn proxy src l3fb") != 0) {
            return -1;
        }
    }
    if (has_l3ax != 0) {
        if (axis_count == 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l3axw), axis_count * l2_size, "sfnn proxy src l3axw") != 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(src_l3axb), axis_count, "sfnn proxy src l3axb") != 0) {
            return -1;
        }
    }
    if (factorizer_axis_confidences != nullptr) {
        if (axis_count == 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(factorizer_axis_confidences), axis_count, "sfnn proxy factorizer axis confidences") != 0) {
            return -1;
        }
        factorizer_axis_confidences_ptr = factorizer_axis_confidences->ptr;
    }
    if (residual_count_gates != nullptr) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(residual_count_gates), num_stacks, "sfnn proxy residual count gates") != 0) {
            return -1;
        }
        residual_count_gates_ptr = residual_count_gates->ptr;
    }

    constexpr int threads = 256;
    int blocks = 0;
    constexpr float qa = 127.0f;
    constexpr float qb = 64.0f;
    constexpr float fc_bias_scale = qa * qb;

    if (!skip_ft_weights) {
    if (block_count_1d(dst_l0w_len, threads, &blocks, "sfnn proxy l0w") != 0) return -1;
    sfnn_build_quantized_proxy_l0w_kernel<<<blocks, threads, 0, ctx->stream>>>(
        src_l0w->ptr,
        dst_l0w->ptr,
        src_input_size,
        dst_input_size,
        virtual_rows,
        ft_size,
        qa, ft_factorizer_alpha, ctx->bn[0], ctx->bn[0].params || ctx->bn[1].params || ctx->bn[2].params);
    if (check_kernel_launch("sfnn_build_quantized_proxy_l0w_kernel launch") != 0) return -1;
    }

    if (block_count_1d(ft_size, threads, &blocks, "sfnn proxy l0b") != 0) return -1;
    sfnn_build_quantized_proxy_vector_kernel<<<blocks, threads, 0, ctx->stream>>>(
        src_l0b->ptr,
        dst_l0b->ptr,
        ft_size,
        qa,
        -32768.0f,
        32767.0f, ctx->bn[0], ctx->bn[0].params || ctx->bn[1].params || ctx->bn[2].params);
    if (check_kernel_launch("sfnn_build_quantized_proxy_l0b_kernel launch") != 0) return -1;

    if (block_count_1d(l1w_len, threads, &blocks, "sfnn proxy l1w") != 0) return -1;
    sfnn_build_quantized_proxy_stacked_weights_kernel<<<blocks, threads, 0, ctx->stream>>>(
        src_l1w->ptr,
        has_l1f != 0 ? src_l1fw->ptr : nullptr,
        has_l1ax != 0 ? src_l1axw->ptr : nullptr,
        dst_l1w->ptr,
        ft_size,
        l1_out,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        has_l1f,
        1,
        has_l1ax,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        factorizer_shared_alpha,
        factorizer_king_axis_alpha,
        factorizer_hand_axis_alpha,
        factorizer_progress_axis_alpha,
        factorizer_pair_alpha,
        residual_count_gates_ptr,
        factorizer_axis_confidences_ptr,
        qb, ctx->bn[1], ctx->bn[0].params || ctx->bn[1].params || ctx->bn[2].params,
        l1_group_count, l1_common_size, l1_shard_size);
    if (check_kernel_launch("sfnn_build_quantized_proxy_l1w_kernel launch") != 0) return -1;

    if (block_count_1d(l1b_len, threads, &blocks, "sfnn proxy l1b") != 0) return -1;
    sfnn_build_quantized_proxy_stacked_bias_kernel<<<blocks, threads, 0, ctx->stream>>>(
        src_l1b->ptr,
        has_l1f != 0 ? src_l1fb->ptr : nullptr,
        has_l1ax != 0 ? src_l1axb->ptr : nullptr,
        dst_l1b->ptr,
        l1_out,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        has_l1f,
        has_l1ax,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        factorizer_shared_alpha,
        factorizer_king_axis_alpha,
        factorizer_hand_axis_alpha,
        factorizer_progress_axis_alpha,
        factorizer_pair_alpha,
        residual_count_gates_ptr,
        factorizer_axis_confidences_ptr,
        fc_bias_scale, ctx->bn[1], ctx->bn[0].params || ctx->bn[1].params || ctx->bn[2].params);
    if (check_kernel_launch("sfnn_build_quantized_proxy_l1b_kernel launch") != 0) return -1;

    if (block_count_1d(l2w_len, threads, &blocks, "sfnn proxy l2w") != 0) return -1;
    sfnn_build_quantized_proxy_stacked_weights_kernel<<<blocks, threads, 0, ctx->stream>>>(
        src_l2w->ptr,
        has_l2f != 0 ? src_l2fw->ptr : nullptr,
        has_l2ax != 0 ? src_l2axw->ptr : nullptr,
        dst_l2w->ptr,
        l2_in,
        l2_size,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        has_l2f,
        0,
        has_l2ax,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        factorizer_shared_alpha,
        factorizer_king_axis_alpha,
        factorizer_hand_axis_alpha,
        factorizer_progress_axis_alpha,
        factorizer_pair_alpha,
        residual_count_gates_ptr,
        factorizer_axis_confidences_ptr,
        qb, ctx->bn[2], ctx->bn[0].params || ctx->bn[1].params || ctx->bn[2].params);
    if (check_kernel_launch("sfnn_build_quantized_proxy_l2w_kernel launch") != 0) return -1;

    if (block_count_1d(l2b_len, threads, &blocks, "sfnn proxy l2b") != 0) return -1;
    sfnn_build_quantized_proxy_stacked_bias_kernel<<<blocks, threads, 0, ctx->stream>>>(
        src_l2b->ptr,
        has_l2f != 0 ? src_l2fb->ptr : nullptr,
        has_l2ax != 0 ? src_l2axb->ptr : nullptr,
        dst_l2b->ptr,
        l2_size,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        has_l2f,
        has_l2ax,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        factorizer_shared_alpha,
        factorizer_king_axis_alpha,
        factorizer_hand_axis_alpha,
        factorizer_progress_axis_alpha,
        factorizer_pair_alpha,
        residual_count_gates_ptr,
        factorizer_axis_confidences_ptr,
        fc_bias_scale, ctx->bn[2], ctx->bn[0].params || ctx->bn[1].params || ctx->bn[2].params);
    if (check_kernel_launch("sfnn_build_quantized_proxy_l2b_kernel launch") != 0) return -1;

    if (block_count_1d(l3w_len, threads, &blocks, "sfnn proxy l3w") != 0) return -1;
    sfnn_build_quantized_proxy_stacked_weights_kernel<<<blocks, threads, 0, ctx->stream>>>(
        src_l3w->ptr,
        has_l3f != 0 ? src_l3fw->ptr : nullptr,
        has_l3ax != 0 ? src_l3axw->ptr : nullptr,
        dst_l3w->ptr,
        l2_size,
        1,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        has_l3f,
        0,
        has_l3ax,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        factorizer_shared_alpha,
        factorizer_king_axis_alpha,
        factorizer_hand_axis_alpha,
        factorizer_progress_axis_alpha,
        factorizer_pair_alpha,
        residual_count_gates_ptr,
        factorizer_axis_confidences_ptr,
        qb, {}, ctx->bn[0].params || ctx->bn[1].params || ctx->bn[2].params);
    if (check_kernel_launch("sfnn_build_quantized_proxy_l3w_kernel launch") != 0) return -1;

    if (block_count_1d(l3b_len, threads, &blocks, "sfnn proxy l3b") != 0) return -1;
    sfnn_build_quantized_proxy_stacked_bias_kernel<<<blocks, threads, 0, ctx->stream>>>(
        src_l3b->ptr,
        has_l3f != 0 ? src_l3fb->ptr : nullptr,
        has_l3ax != 0 ? src_l3axb->ptr : nullptr,
        dst_l3b->ptr,
        1,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        has_l3f,
        has_l3ax,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        factorizer_shared_alpha,
        factorizer_king_axis_alpha,
        factorizer_hand_axis_alpha,
        factorizer_progress_axis_alpha,
        factorizer_pair_alpha,
        residual_count_gates_ptr,
        factorizer_axis_confidences_ptr,
        fc_bias_scale, {}, ctx->bn[0].params || ctx->bn[1].params || ctx->bn[2].params);
    if (check_kernel_launch("sfnn_build_quantized_proxy_l3b_kernel launch") != 0) return -1;

    return ok();
}

extern "C" int bulletou_cuda_cpp_sfnn_forward_device(
    BulletOuCudaCppContext* ctx,
    size_t input_size,
    size_t ft_size,
    size_t l1_hidden,
    int l1_skip,
    size_t l2_size,
    size_t num_stacks,
    size_t l1_group_count,
    size_t l1_common_size,
    size_t l1_shard_size,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    size_t batch,
    size_t max_active,
    const BulletOuCudaCppI32Buffer* stm_indices,
    const BulletOuCudaCppI32Buffer* nstm_indices,
    const BulletOuCudaCppI32Buffer* buckets,
    const BulletOuCudaCppF32Buffer* l0w,
    BulletOuCudaCppF32Buffer* folded_l0w,
    const BulletOuCudaCppF32Buffer* l0b,
    const BulletOuCudaCppF32Buffer* l1w,
    const BulletOuCudaCppF32Buffer* l1b,
    const BulletOuCudaCppF32Buffer* l1fw,
    const BulletOuCudaCppF32Buffer* l1fb,
    int has_l1f,
    const BulletOuCudaCppF32Buffer* l1axw,
    const BulletOuCudaCppF32Buffer* l1axb,
    int has_l1ax,
    const BulletOuCudaCppF32Buffer* l2w,
    const BulletOuCudaCppF32Buffer* l2b,
    const BulletOuCudaCppF32Buffer* l2fw,
    const BulletOuCudaCppF32Buffer* l2fb,
    int has_l2f,
    const BulletOuCudaCppF32Buffer* l2axw,
    const BulletOuCudaCppF32Buffer* l2axb,
    int has_l2ax,
    const BulletOuCudaCppF32Buffer* l3w,
    const BulletOuCudaCppF32Buffer* l3b,
    const BulletOuCudaCppF32Buffer* l3fw,
    const BulletOuCudaCppF32Buffer* l3fb,
    int has_l3f,
    const BulletOuCudaCppF32Buffer* l3axw,
    const BulletOuCudaCppF32Buffer* l3axb,
    int has_l3ax,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float ft_factorizer_alpha,
    float factorizer_shared_alpha,
    float factorizer_king_axis_alpha,
    float factorizer_hand_axis_alpha,
    float factorizer_progress_axis_alpha,
    float factorizer_pair_alpha,
    const BulletOuCudaCppF32Buffer* residual_count_gates,
    const BulletOuCudaCppF32Buffer* factorizer_axis_confidences,
    BulletOuCudaCppF32Buffer* stm_l0,
    BulletOuCudaCppF32Buffer* nstm_l0,
    BulletOuCudaCppF32Buffer* combined,
    BulletOuCudaCppF32Buffer* l1,
    BulletOuCudaCppF32Buffer* l2_input,
    BulletOuCudaCppF32Buffer* l2,
    BulletOuCudaCppF32Buffer* output,
    BulletOuCudaCppF32Buffer* qat_l1w,
    BulletOuCudaCppF32Buffer* qat_l1b,
    int refresh_qat_l1) {
    const size_t l1_out = sfnn_l1_out_for_shape(l1_hidden, l1_skip);
    const size_t l2_in = l1_hidden * 2;
    const size_t axis_count = sfnn_factorizer_axis_count(
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair);
    const size_t l1w_len =
        sfnn_l1w_len_for_shape(ft_size, l1_hidden, l1_skip, num_stacks, l1_group_count, l1_common_size, l1_shard_size);
    const bool common_shard_l1 = sfnn_is_common_shard_l1_shape(l1_common_size, l1_shard_size);
    const bool grouped_l1 = !common_shard_l1 && sfnn_is_grouped_l1_shape(l1_group_count);
    const float* residual_count_gates_ptr = nullptr;
    const float* factorizer_axis_confidences_ptr = nullptr;
    if (validate_sfnn_shape(
            input_size,
            ft_size,
            l1_hidden,
            l1_skip,
            l2_size,
            num_stacks,
            l1_group_count,
            l1_common_size,
            l1_shard_size,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            batch,
            max_active) != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(stm_indices), batch * max_active, "sfnn stm_indices") != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(nstm_indices), batch * max_active, "sfnn nstm_indices") != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(buckets), batch, "sfnn buckets") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l0w), input_size * ft_size, "sfnn l0w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l0b), ft_size, "sfnn l0b") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1w), l1w_len, "sfnn l1w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1b), num_stacks * l1_out, "sfnn l1b") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2w), num_stacks * l2_size * l2_in, "sfnn l2w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2b), num_stacks * l2_size, "sfnn l2b") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l3w), num_stacks * l2_size, "sfnn l3w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l3b), num_stacks, "sfnn l3b") != 0 ||
        validate_buffer(ctx, stm_l0, batch * ft_size, "sfnn stm_l0") != 0 ||
        validate_buffer(ctx, nstm_l0, batch * ft_size, "sfnn nstm_l0") != 0 ||
        validate_buffer(ctx, combined, batch * ft_size, "sfnn combined") != 0 ||
        validate_buffer(ctx, l1, batch * l1_out, "sfnn l1") != 0 ||
        validate_buffer(ctx, l2_input, batch * l2_in, "sfnn l2_input") != 0 ||
        validate_buffer(ctx, l2, batch * l2_size, "sfnn l2") != 0 ||
        validate_buffer(ctx, output, batch, "sfnn output") != 0) {
        return -1;
    }
    if (folded_l0w != nullptr &&
        validate_buffer(ctx, folded_l0w, input_size * ft_size, "sfnn folded_l0w scratch") != 0) {
        return -1;
    }
    if (has_l1f != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1fw), ft_size * l1_out, "sfnn l1fw") != 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1fb), l1_out, "sfnn l1fb") != 0) {
            return -1;
        }
    } else if (l1fw != nullptr || l1fb != nullptr) {
        return fail_message("sfnn l1fw/l1fb must be null when has_l1f is false");
    }
    if (has_l1ax != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1axw), axis_count * ft_size * l1_out, "sfnn l1axw") != 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1axb), axis_count * l1_out, "sfnn l1axb") != 0) {
            return -1;
        }
    } else if (l1axw != nullptr || l1axb != nullptr) {
        return fail_message("sfnn l1axw/l1axb must be null when has_l1ax is false");
    }
    if (has_l2f != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2fw), l2_size * l2_in, "sfnn l2fw") != 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2fb), l2_size, "sfnn l2fb") != 0) {
            return -1;
        }
    } else if (l2fw != nullptr || l2fb != nullptr) {
        return fail_message("sfnn l2fw/l2fb must be null when has_l2f is false");
    }
    if (has_l2ax != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2axw), axis_count * l2_size * l2_in, "sfnn l2axw") != 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2axb), axis_count * l2_size, "sfnn l2axb") != 0) {
            return -1;
        }
    } else if (l2axw != nullptr || l2axb != nullptr) {
        return fail_message("sfnn l2axw/l2axb must be null when has_l2ax is false");
    }
    if (has_l3f != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l3fw), l2_size, "sfnn l3fw") != 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l3fb), 1, "sfnn l3fb") != 0) {
            return -1;
        }
    } else if (l3fw != nullptr || l3fb != nullptr) {
        return fail_message("sfnn l3fw/l3fb must be null when has_l3f is false");
    }
    if (has_l3ax != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l3axw), axis_count * l2_size, "sfnn l3axw") != 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l3axb), axis_count, "sfnn l3axb") != 0) {
            return -1;
        }
    } else if (l3axw != nullptr || l3axb != nullptr) {
        return fail_message("sfnn l3axw/l3axb must be null when has_l3ax is false");
    }
    if (factorizer_axis_confidences != nullptr) {
        if (axis_count == 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(factorizer_axis_confidences), axis_count, "sfnn factorizer axis confidences") != 0) {
            return -1;
        }
        factorizer_axis_confidences_ptr = factorizer_axis_confidences->ptr;
    }
    if (residual_count_gates != nullptr) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(residual_count_gates), num_stacks, "sfnn residual count gates") != 0) {
            return -1;
        }
        residual_count_gates_ptr = residual_count_gates->ptr;
    }

    // L1-only QAT: fold first, then use exactly the GPU export quantizer.
    // Keep FP32 master tensors untouched. Rebuild only after an update/restore.
    if ((qat_l1w == nullptr) != (qat_l1b == nullptr)) {
        return fail_message("L1 QAT requires both weight and bias scratch buffers");
    }
    ctx->dense_qat_weights_prepacked = false;
    if (qat_l1w != nullptr) {
        if (validate_buffer(ctx, qat_l1w, l1w_len, "QAT L1 weights") != 0 ||
            validate_buffer(ctx, qat_l1b, num_stacks * l1_out, "QAT L1 bias") != 0) return -1;
        const bool quantize_l1 = refresh_qat_l1 >= 0;
        const bool refresh_l1 = refresh_qat_l1 == 1 || refresh_qat_l1 == -2;
        if (refresh_l1) {
            constexpr int threads = 256;
            int blocks = 0;
            if (block_count_1d(l1w_len, threads, &blocks, "QAT L1 weights") != 0) return -1;
            if (num_stacks == 3528 && l1_out == 16 && l1_group_count == 1 &&
                l1_common_size == 0 && l1_shard_size == 0 && !bn_use_reference() &&
                std::getenv("BULLETOU_L1_FOLD_BUCKET_REFERENCE") == nullptr) {
                int* packed_out = nullptr;
                if (ctx->dense_qat && ctx->dense_qat_dp4a_available > 0 && quantize_l1 &&
                    ft_size == 2304 && batch >= 1024 &&
                    (input_size == SFNN_HALFKA_HM2_BASE_INPUT_SIZE ||
                     input_size == SFNN_HALFKA_HM2_BASE_INPUT_SIZE + SFNN_HALFKA2_PIECE_INPUTS) &&
                    std::getenv("BULLETOU_QAT_PACKED_REFERENCE") == nullptr &&
                    std::getenv("BULLETOU_FUSED_L1_PACK_REFERENCE") == nullptr) {
                    if (ensure_i32_scratch(&ctx->dense_qat_packed_weights, &ctx->dense_qat_packed_weights_len,
                            l1w_len / 4, "fused packed QAT weights")) return -1;
                    packed_out = ctx->dense_qat_packed_weights;
                    ctx->dense_qat_weights_prepacked = true;
                }
                const dim3 grid(static_cast<unsigned>(l1_out * ((ft_size + threads - 1) / threads)),
                    static_cast<unsigned>(num_stacks));
                if (ft_size == 2304 && std::getenv("BULLETOU_L1_TILED_FOLD_REFERENCE") == nullptr)
                sfnn_fold_l1_tiled_kernel<<<grid, threads, 0, ctx->stream>>>(
                    l1w->ptr, has_l1f ? l1fw->ptr : nullptr, has_l1ax ? l1axw->ptr : nullptr,
                    qat_l1w->ptr, ft_size, l1_out, num_stacks, factorizer_king_axis_dim, factorizer_hand_axis_dim,
                    has_l1f, has_l1ax, use_king_axis, use_hand_axis, use_progress_axis,
                    use_king_hand_pair, use_king_progress_pair, use_hand_progress_pair,
                    factorizer_shared_alpha, factorizer_king_axis_alpha, factorizer_hand_axis_alpha,
                    factorizer_progress_axis_alpha, factorizer_pair_alpha,
                    residual_count_gates_ptr, factorizer_axis_confidences_ptr, quantize_l1, packed_out);
                else sfnn_fold_l1_by_bucket_kernel<<<grid, threads, 0, ctx->stream>>>(
                    l1w->ptr, has_l1f ? l1fw->ptr : nullptr, has_l1ax ? l1axw->ptr : nullptr,
                    qat_l1w->ptr, ft_size, l1_out, num_stacks, factorizer_king_axis_dim, factorizer_hand_axis_dim,
                    has_l1f, has_l1ax, use_king_axis, use_hand_axis, use_progress_axis,
                    use_king_hand_pair, use_king_progress_pair, use_hand_progress_pair,
                    factorizer_shared_alpha, factorizer_king_axis_alpha, factorizer_hand_axis_alpha,
                    factorizer_progress_axis_alpha, factorizer_pair_alpha,
                    residual_count_gates_ptr, factorizer_axis_confidences_ptr, quantize_l1, packed_out);
            } else sfnn_build_quantized_proxy_stacked_weights_kernel<<<blocks, threads, 0, ctx->stream>>>(
                l1w->ptr, has_l1f ? l1fw->ptr : nullptr, has_l1ax ? l1axw->ptr : nullptr,
                qat_l1w->ptr, ft_size, l1_out, num_stacks,
                factorizer_king_axis_dim, factorizer_hand_axis_dim,
                has_l1f, 1, has_l1ax,
                use_king_axis, use_hand_axis, use_progress_axis,
                use_king_hand_pair, use_king_progress_pair, use_hand_progress_pair,
                factorizer_shared_alpha, factorizer_king_axis_alpha, factorizer_hand_axis_alpha,
                factorizer_progress_axis_alpha, factorizer_pair_alpha,
                residual_count_gates_ptr, factorizer_axis_confidences_ptr, 64.0f, {}, false,
                l1_group_count, l1_common_size, l1_shard_size, true, quantize_l1);
            if (check_kernel_launch("QAT L1 weights launch") != 0) return -1;
        }
        // The integer bias scratch belongs to the context and may have been
        // used by another runner, so refresh it even within an accumulation group.
        if (refresh_l1 || ctx->dense_qat) {
            constexpr int threads = 256;
            int blocks = 0;
            if (block_count_1d(num_stacks * l1_out, threads, &blocks, "QAT L1 bias") != 0) return -1;
            sfnn_build_quantized_proxy_stacked_bias_kernel<<<blocks, threads, 0, ctx->stream>>>(
                l1b->ptr, has_l1f ? l1fb->ptr : nullptr, has_l1ax ? l1axb->ptr : nullptr,
                qat_l1b->ptr, l1_out, num_stacks,
                factorizer_king_axis_dim, factorizer_hand_axis_dim,
                has_l1f, has_l1ax,
                use_king_axis, use_hand_axis, use_progress_axis,
                use_king_hand_pair, use_king_progress_pair, use_hand_progress_pair,
                factorizer_shared_alpha, factorizer_king_axis_alpha, factorizer_hand_axis_alpha,
                factorizer_progress_axis_alpha, factorizer_pair_alpha,
                residual_count_gates_ptr, factorizer_axis_confidences_ptr, 127.0f * 64.0f, {}, false,
                ctx->dense_qat ? ctx->dense_qat_l1_bias : nullptr, quantize_l1,
                ctx->dense_qat ? ctx->dense_qat_l1_master_bias : nullptr);
            if (check_kernel_launch("QAT L1 bias launch") != 0) return -1;
        }
    }

    if (launch_sfnn_forward_kernels(
            ctx,
            input_size,
            ft_size,
            l1_hidden,
            l1_skip,
            l2_size,
            num_stacks,
            l1_group_count,
            l1_common_size,
            l1_shard_size,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            batch,
            max_active,
            stm_indices->ptr,
            nstm_indices->ptr,
            buckets->ptr,
            l0w->ptr,
            folded_l0w != nullptr ? folded_l0w->ptr : nullptr,
            l0b->ptr,
            qat_l1w != nullptr ? qat_l1w->ptr : l1w->ptr,
            qat_l1b != nullptr ? qat_l1b->ptr : l1b->ptr,
            has_l1f != 0 && qat_l1w == nullptr ? l1fw->ptr : nullptr,
            has_l1f != 0 && qat_l1w == nullptr ? l1fb->ptr : nullptr,
            qat_l1w != nullptr ? 0 : has_l1f,
            has_l1ax != 0 && qat_l1w == nullptr ? l1axw->ptr : nullptr,
            has_l1ax != 0 && qat_l1w == nullptr ? l1axb->ptr : nullptr,
            qat_l1w != nullptr ? 0 : has_l1ax,
            l2w->ptr,
            l2b->ptr,
            has_l2f != 0 ? l2fw->ptr : nullptr,
            has_l2f != 0 ? l2fb->ptr : nullptr,
            has_l2f,
            has_l2ax != 0 ? l2axw->ptr : nullptr,
            has_l2ax != 0 ? l2axb->ptr : nullptr,
            has_l2ax,
            l3w->ptr,
            l3b->ptr,
            has_l3f != 0 ? l3fw->ptr : nullptr,
            has_l3f != 0 ? l3fb->ptr : nullptr,
            has_l3f,
            has_l3ax != 0 ? l3axw->ptr : nullptr,
            has_l3ax != 0 ? l3axb->ptr : nullptr,
            has_l3ax,
            use_king_axis,
            use_hand_axis,
            use_progress_axis,
            use_king_hand_pair,
            use_king_progress_pair,
            use_hand_progress_pair,
            ft_factorizer_alpha,
            factorizer_shared_alpha,
            factorizer_king_axis_alpha,
            factorizer_hand_axis_alpha,
            factorizer_progress_axis_alpha,
            factorizer_pair_alpha,
            residual_count_gates_ptr,
            factorizer_axis_confidences_ptr,
            stm_l0->ptr,
            nstm_l0->ptr,
            combined->ptr,
            l1->ptr,
            l2_input->ptr,
            l2->ptr,
            output->ptr) != 0) {
        return -1;
    }

    return ok();
}

extern "C" int bulletou_cuda_cpp_nnue_forward_host(
    int device,
    size_t input_size,
    size_t l1,
    size_t l2,
    size_t l3,
    size_t batch,
    size_t max_active,
    const int* stm_indices,
    const int* nstm_indices,
    const float* l0w,
    const float* l0b,
    const float* l1w,
    const float* l1b,
    const float* l2w,
    const float* l2b,
    const float* outw,
    const float* outb,
    float* output) {
    if (validate_nnue_shape(input_size, l1, l2, l3, batch, max_active) != 0 ||
        validate_host_ptr(stm_indices, batch * max_active, "stm_indices") != 0 ||
        validate_host_ptr(nstm_indices, batch * max_active, "nstm_indices") != 0 ||
        validate_host_ptr(l0w, nnue_l0w_len_for_shape(input_size, l1), "l0w") != 0 ||
        validate_host_ptr(l0b, l1, "l0b") != 0 ||
        validate_host_ptr(l1w, l1 * 2 * l2, "l1w") != 0 ||
        validate_host_ptr(l1b, l2, "l1b") != 0 ||
        validate_host_ptr(l2w, l2 * l3, "l2w") != 0 ||
        validate_host_ptr(l2b, l3, "l2b") != 0 ||
        validate_host_ptr(outw, l3, "outw") != 0 ||
        validate_host_ptr(outb, 1, "outb") != 0 ||
        validate_host_ptr(output, batch, "output") != 0) {
        return -1;
    }

    BulletOuCudaCppContext* ctx = nullptr;
    if (bulletou_cuda_cpp_context_create(device, &ctx) != 0) {
        return -1;
    }

    BulletOuCudaCppI32Buffer* d_stm = nullptr;
    BulletOuCudaCppI32Buffer* d_nstm = nullptr;
    BulletOuCudaCppF32Buffer* d_l0w = nullptr;
    BulletOuCudaCppF32Buffer* d_l0b = nullptr;
    BulletOuCudaCppF32Buffer* d_l1w = nullptr;
    BulletOuCudaCppF32Buffer* d_l1b = nullptr;
    BulletOuCudaCppF32Buffer* d_l2w = nullptr;
    BulletOuCudaCppF32Buffer* d_l2b = nullptr;
    BulletOuCudaCppF32Buffer* d_outw = nullptr;
    BulletOuCudaCppF32Buffer* d_outb = nullptr;
    BulletOuCudaCppF32Buffer* d_stm_l0 = nullptr;
    BulletOuCudaCppF32Buffer* d_nstm_l0 = nullptr;
    BulletOuCudaCppF32Buffer* d_combined = nullptr;
    BulletOuCudaCppF32Buffer* d_hidden1 = nullptr;
    BulletOuCudaCppF32Buffer* d_hidden2 = nullptr;
    BulletOuCudaCppF32Buffer* d_output = nullptr;

    int rc = 0;
    if (rc == 0) rc = bulletou_cuda_cpp_i32_buffer_create(ctx, batch * max_active, &d_stm);
    if (rc == 0) rc = bulletou_cuda_cpp_i32_buffer_create(ctx, batch * max_active, &d_nstm);
    const size_t l0w_len = nnue_l0w_len_for_shape(input_size, l1);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, l0w_len, &d_l0w);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, l1, &d_l0b);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, l1 * 2 * l2, &d_l1w);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, l2, &d_l1b);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, l2 * l3, &d_l2w);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, l3, &d_l2b);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, l3, &d_outw);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, 1, &d_outb);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, batch * l1, &d_stm_l0);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, batch * l1, &d_nstm_l0);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, batch * l1 * 2, &d_combined);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, batch * l2, &d_hidden1);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, batch * l3, &d_hidden2);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, batch, &d_output);

    if (rc == 0) {
        if (rc == 0) rc = bulletou_cuda_cpp_i32_upload(ctx, d_stm, stm_indices, batch * max_active);
        if (rc == 0) rc = bulletou_cuda_cpp_i32_upload(ctx, d_nstm, nstm_indices, batch * max_active);
        if (rc == 0) rc = bulletou_cuda_cpp_f32_upload(ctx, d_l0w, l0w, l0w_len);
        if (rc == 0) rc = bulletou_cuda_cpp_f32_upload(ctx, d_l0b, l0b, l1);
        if (rc == 0) rc = bulletou_cuda_cpp_f32_upload(ctx, d_l1w, l1w, l1 * 2 * l2);
        if (rc == 0) rc = bulletou_cuda_cpp_f32_upload(ctx, d_l1b, l1b, l2);
        if (rc == 0) rc = bulletou_cuda_cpp_f32_upload(ctx, d_l2w, l2w, l2 * l3);
        if (rc == 0) rc = bulletou_cuda_cpp_f32_upload(ctx, d_l2b, l2b, l3);
        if (rc == 0) rc = bulletou_cuda_cpp_f32_upload(ctx, d_outw, outw, l3);
        if (rc == 0) rc = bulletou_cuda_cpp_f32_upload(ctx, d_outb, outb, 1);
    }

    if (rc == 0) {
        rc = bulletou_cuda_cpp_nnue_forward_device(
            ctx,
            input_size,
            l1,
            l2,
            l3,
            batch,
            max_active,
            d_stm,
            d_nstm,
            d_l0w,
            d_l0b,
            d_l1w,
            d_l1b,
            d_l2w,
            d_l2b,
            d_outw,
            d_outb,
            d_stm_l0,
            d_nstm_l0,
            d_combined,
            d_hidden1,
            d_hidden2,
            d_output);
    }
    if (rc == 0) {
        rc = bulletou_cuda_cpp_f32_download(ctx, d_output, output, batch);
    }

    bulletou_cuda_cpp_i32_buffer_destroy(d_stm);
    bulletou_cuda_cpp_i32_buffer_destroy(d_nstm);
    bulletou_cuda_cpp_f32_buffer_destroy(d_l0w);
    bulletou_cuda_cpp_f32_buffer_destroy(d_l0b);
    bulletou_cuda_cpp_f32_buffer_destroy(d_l1w);
    bulletou_cuda_cpp_f32_buffer_destroy(d_l1b);
    bulletou_cuda_cpp_f32_buffer_destroy(d_l2w);
    bulletou_cuda_cpp_f32_buffer_destroy(d_l2b);
    bulletou_cuda_cpp_f32_buffer_destroy(d_outw);
    bulletou_cuda_cpp_f32_buffer_destroy(d_outb);
    bulletou_cuda_cpp_f32_buffer_destroy(d_stm_l0);
    bulletou_cuda_cpp_f32_buffer_destroy(d_nstm_l0);
    bulletou_cuda_cpp_f32_buffer_destroy(d_combined);
    bulletou_cuda_cpp_f32_buffer_destroy(d_hidden1);
    bulletou_cuda_cpp_f32_buffer_destroy(d_hidden2);
    bulletou_cuda_cpp_f32_buffer_destroy(d_output);
    bulletou_cuda_cpp_context_destroy(ctx);

    return rc == 0 ? ok() : rc;
}

extern "C" int bulletou_cuda_cpp_scalar_loss_device_with_finalize(
    BulletOuCudaCppContext* ctx,
    int kind,
    float output_inv_scale,
    float loss_pow_exp,
    float loss_param,
    size_t batch,
    const BulletOuCudaCppF32Buffer* outputs,
    const BulletOuCudaCppF32Buffer* targets,
    const BulletOuCudaCppF32Buffer* entry_weights,
    BulletOuCudaCppF32Buffer* per_sample,
    BulletOuCudaCppF32Buffer* mean_output_gradients,
    BulletOuCudaCppF32Buffer* weighted_sum,
    BulletOuCudaCppF32Buffer* mean,
    int finalize_loss) {
    if (validate_scalar_loss(batch, kind, loss_pow_exp, loss_param) != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(outputs), batch, "outputs") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(targets), batch, "targets") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(entry_weights), batch, "entry_weights") != 0 ||
        validate_buffer(ctx, per_sample, batch, "per_sample") != 0 ||
        validate_buffer(ctx, mean_output_gradients, batch, "mean_output_gradients") != 0 ||
        validate_buffer(ctx, weighted_sum, 1, "weighted_sum") != 0 ||
        validate_buffer(ctx, mean, 1, "mean") != 0) {
        return -1;
    }

    if (launch_scalar_loss_kernels(
            ctx,
            kind,
            output_inv_scale,
            loss_pow_exp,
            loss_param,
            batch,
            outputs->ptr,
            targets->ptr,
            entry_weights->ptr,
            per_sample->ptr,
            mean_output_gradients->ptr,
            weighted_sum->ptr,
            mean->ptr,
            finalize_loss) != 0) {
        return -1;
    }

    return ok();
}

extern "C" int bulletou_cuda_cpp_scalar_loss_device(
    BulletOuCudaCppContext* ctx,
    int kind,
    float output_inv_scale,
    float loss_pow_exp,
    float unused_loss_param,
    size_t batch,
    const BulletOuCudaCppF32Buffer* outputs,
    const BulletOuCudaCppF32Buffer* targets,
    const BulletOuCudaCppF32Buffer* entry_weights,
    BulletOuCudaCppF32Buffer* per_sample,
    BulletOuCudaCppF32Buffer* mean_output_gradients,
    BulletOuCudaCppF32Buffer* weighted_sum,
    BulletOuCudaCppF32Buffer* mean) {
    return bulletou_cuda_cpp_scalar_loss_device_with_finalize(
        ctx,
        kind,
        output_inv_scale,
        loss_pow_exp,
        unused_loss_param,
        batch,
        outputs,
        targets,
        entry_weights,
        per_sample,
        mean_output_gradients,
        weighted_sum,
        mean,
        1);
}

extern "C" int bulletou_cuda_cpp_kppt_forward_device(
    BulletOuCudaCppContext* ctx,
    size_t input_size,
    size_t batch,
    size_t max_active,
    const BulletOuCudaCppI32Buffer* stm_indices,
    const BulletOuCudaCppI32Buffer* nstm_indices,
    const BulletOuCudaCppF32Buffer* table_w,
    const BulletOuCudaCppF32Buffer* table_b,
    const BulletOuCudaCppF32Buffer* outw,
    const BulletOuCudaCppF32Buffer* outb,
    BulletOuCudaCppF32Buffer* stm_eval,
    BulletOuCudaCppF32Buffer* nstm_eval,
    BulletOuCudaCppF32Buffer* outputs) {
    size_t sparse_len = batch * max_active;
    if (validate_kppt_table_shape(input_size, batch, max_active) != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(stm_indices), sparse_len, "kppt stm_indices") != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(nstm_indices), sparse_len, "kppt nstm_indices") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(table_w), input_size, "kppt table_w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(table_b), 1, "kppt table_b") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(outw), 2, "kppt outw") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(outb), 1, "kppt outb") != 0 ||
        validate_buffer(ctx, stm_eval, batch, "kppt stm_eval") != 0 ||
        validate_buffer(ctx, nstm_eval, batch, "kppt nstm_eval") != 0 ||
        validate_buffer(ctx, outputs, batch, "kppt outputs") != 0) {
        return -1;
    }

    if (launch_kppt_table_forward(
            ctx,
            stm_indices->ptr,
            nstm_indices->ptr,
            table_w->ptr,
            table_b->ptr,
            outw->ptr,
            outb->ptr,
            stm_eval->ptr,
            nstm_eval->ptr,
            outputs->ptr,
            input_size,
            batch,
            max_active) != 0) {
        return -1;
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_kppt_backward_device(
    BulletOuCudaCppContext* ctx,
    size_t input_size,
    size_t batch,
    size_t max_active,
    const BulletOuCudaCppI32Buffer* stm_indices,
    const BulletOuCudaCppI32Buffer* nstm_indices,
    const BulletOuCudaCppF32Buffer* stm_eval,
    const BulletOuCudaCppF32Buffer* nstm_eval,
    const BulletOuCudaCppF32Buffer* outw,
    const BulletOuCudaCppF32Buffer* mean_output_gradients,
    BulletOuCudaCppF32Buffer* table_w_gradients,
    BulletOuCudaCppF32Buffer* table_b_gradients,
    BulletOuCudaCppF32Buffer* outw_gradients,
    BulletOuCudaCppF32Buffer* outb_gradients) {
    size_t sparse_len = batch * max_active;
    if (validate_kppt_table_shape(input_size, batch, max_active) != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(stm_indices), sparse_len, "kppt stm_indices") != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(nstm_indices), sparse_len, "kppt nstm_indices") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(stm_eval), batch, "kppt stm_eval") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(nstm_eval), batch, "kppt nstm_eval") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(outw), 2, "kppt outw") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(mean_output_gradients), batch, "kppt mean_output_gradients") != 0 ||
        validate_buffer(ctx, table_w_gradients, input_size, "kppt table_w_gradients") != 0 ||
        validate_buffer(ctx, table_b_gradients, 1, "kppt table_b_gradients") != 0 ||
        validate_buffer(ctx, outw_gradients, 2, "kppt outw_gradients") != 0 ||
        validate_buffer(ctx, outb_gradients, 1, "kppt outb_gradients") != 0) {
        return -1;
    }

    if (launch_kppt_table_backward(
            ctx,
            stm_indices->ptr,
            nstm_indices->ptr,
            stm_eval->ptr,
            nstm_eval->ptr,
            outw->ptr,
            mean_output_gradients->ptr,
            table_w_gradients->ptr,
            table_b_gradients->ptr,
            outw_gradients->ptr,
            outb_gradients->ptr,
            input_size,
            batch,
            max_active) != 0) {
        return -1;
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_scalar_loss_host(
    int device,
    int kind,
    float output_inv_scale,
    float loss_pow_exp,
    float unused_loss_param,
    size_t batch,
    const float* outputs,
    const float* targets,
    const float* entry_weights,
    float* per_sample,
    float* mean_output_gradients,
    float* weighted_sum,
    float* mean) {
    if (validate_scalar_loss(batch, kind, loss_pow_exp, unused_loss_param) != 0 ||
        validate_host_ptr(outputs, batch, "outputs") != 0 ||
        validate_host_ptr(targets, batch, "targets") != 0 ||
        validate_host_ptr(entry_weights, batch, "entry_weights") != 0 ||
        validate_host_ptr(per_sample, batch, "per_sample") != 0 ||
        validate_host_ptr(mean_output_gradients, batch, "mean_output_gradients") != 0 ||
        validate_host_ptr(weighted_sum, 1, "weighted_sum") != 0 ||
        validate_host_ptr(mean, 1, "mean") != 0) {
        return -1;
    }

    BulletOuCudaCppContext* ctx = nullptr;
    if (bulletou_cuda_cpp_context_create(device, &ctx) != 0) {
        return -1;
    }

    BulletOuCudaCppF32Buffer* d_outputs = nullptr;
    BulletOuCudaCppF32Buffer* d_targets = nullptr;
    BulletOuCudaCppF32Buffer* d_entry_weights = nullptr;
    BulletOuCudaCppF32Buffer* d_per_sample = nullptr;
    BulletOuCudaCppF32Buffer* d_mean_output_gradients = nullptr;
    BulletOuCudaCppF32Buffer* d_weighted_sum = nullptr;
    BulletOuCudaCppF32Buffer* d_mean = nullptr;

    int rc = 0;
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, batch, &d_outputs);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, batch, &d_targets);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, batch, &d_entry_weights);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, batch, &d_per_sample);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, batch, &d_mean_output_gradients);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, 1, &d_weighted_sum);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_buffer_create(ctx, 1, &d_mean);

    if (rc == 0) rc = bulletou_cuda_cpp_f32_upload(ctx, d_outputs, outputs, batch);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_upload(ctx, d_targets, targets, batch);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_upload(ctx, d_entry_weights, entry_weights, batch);

    if (rc == 0) {
        rc = bulletou_cuda_cpp_scalar_loss_device(
            ctx,
            kind,
            output_inv_scale,
            loss_pow_exp,
            unused_loss_param,
            batch,
            d_outputs,
            d_targets,
            d_entry_weights,
            d_per_sample,
            d_mean_output_gradients,
            d_weighted_sum,
            d_mean);
    }

    if (rc == 0) rc = bulletou_cuda_cpp_f32_download(ctx, d_per_sample, per_sample, batch);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_download(ctx, d_mean_output_gradients, mean_output_gradients, batch);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_download(ctx, d_weighted_sum, weighted_sum, 1);
    if (rc == 0) rc = bulletou_cuda_cpp_f32_download(ctx, d_mean, mean, 1);

    bulletou_cuda_cpp_f32_buffer_destroy(d_outputs);
    bulletou_cuda_cpp_f32_buffer_destroy(d_targets);
    bulletou_cuda_cpp_f32_buffer_destroy(d_entry_weights);
    bulletou_cuda_cpp_f32_buffer_destroy(d_per_sample);
    bulletou_cuda_cpp_f32_buffer_destroy(d_mean_output_gradients);
    bulletou_cuda_cpp_f32_buffer_destroy(d_weighted_sum);
    bulletou_cuda_cpp_f32_buffer_destroy(d_mean);
    bulletou_cuda_cpp_context_destroy(ctx);

    return rc == 0 ? ok() : rc;
}

extern "C" int bulletou_cuda_cpp_nnue_backward_device(
    BulletOuCudaCppContext* ctx,
    size_t input_size,
    size_t l1,
    size_t l2,
    size_t l3,
    size_t batch,
    size_t max_active,
    const BulletOuCudaCppI32Buffer* stm_indices,
    const BulletOuCudaCppI32Buffer* nstm_indices,
    const BulletOuCudaCppF32Buffer* combined,
    const BulletOuCudaCppF32Buffer* hidden1,
    const BulletOuCudaCppF32Buffer* hidden2,
    const BulletOuCudaCppF32Buffer* stm_l0,
    const BulletOuCudaCppF32Buffer* nstm_l0,
    const BulletOuCudaCppF32Buffer* l1w,
    const BulletOuCudaCppF32Buffer* l2w,
    const BulletOuCudaCppF32Buffer* outw,
    const BulletOuCudaCppF32Buffer* mean_output_gradients,
    BulletOuCudaCppF32Buffer* hidden2_gradients,
    BulletOuCudaCppF32Buffer* hidden1_gradients,
    BulletOuCudaCppF32Buffer* combined_gradients,
    BulletOuCudaCppF32Buffer* stm_l0_gradients,
    BulletOuCudaCppF32Buffer* nstm_l0_gradients,
    BulletOuCudaCppF32Buffer* l0w_gradients,
    BulletOuCudaCppF32Buffer* l0b_gradients,
    BulletOuCudaCppF32Buffer* l1w_gradients,
    BulletOuCudaCppF32Buffer* l1b_gradients,
    BulletOuCudaCppF32Buffer* l2w_gradients,
    BulletOuCudaCppF32Buffer* l2b_gradients,
    BulletOuCudaCppF32Buffer* outw_gradients,
    BulletOuCudaCppF32Buffer* outb_gradients,
    int zero_l0_gradients) {
    if (validate_nnue_shape(input_size, l1, l2, l3, batch, max_active) != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(stm_indices), batch * max_active, "stm_indices") != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(nstm_indices), batch * max_active, "nstm_indices") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(combined), batch * l1 * 2, "combined") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(hidden1), batch * l2, "hidden1") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(hidden2), batch * l3, "hidden2") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(stm_l0), batch * l1, "stm_l0") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(nstm_l0), batch * l1, "nstm_l0") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1w), l1 * 2 * l2, "l1w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2w), l2 * l3, "l2w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(outw), l3, "outw") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(mean_output_gradients), batch, "mean_output_gradients") != 0 ||
        validate_buffer(ctx, hidden2_gradients, batch * l3, "hidden2_gradients") != 0 ||
        validate_buffer(ctx, hidden1_gradients, batch * l2, "hidden1_gradients") != 0 ||
        validate_buffer(ctx, combined_gradients, batch * l1 * 2, "combined_gradients") != 0 ||
        validate_buffer(ctx, stm_l0_gradients, batch * l1, "stm_l0_gradients") != 0 ||
        validate_buffer(ctx, nstm_l0_gradients, batch * l1, "nstm_l0_gradients") != 0 ||
        validate_buffer(ctx, l0w_gradients, nnue_l0w_len_for_shape(input_size, l1), "l0w_gradients") != 0 ||
        validate_buffer(ctx, l0b_gradients, l1, "l0b_gradients") != 0 ||
        validate_buffer(ctx, l1w_gradients, l1 * 2 * l2, "l1w_gradients") != 0 ||
        validate_buffer(ctx, l1b_gradients, l2, "l1b_gradients") != 0 ||
        validate_buffer(ctx, l2w_gradients, l2 * l3, "l2w_gradients") != 0 ||
        validate_buffer(ctx, l2b_gradients, l3, "l2b_gradients") != 0 ||
        validate_buffer(ctx, outw_gradients, l3, "outw_gradients") != 0 ||
        validate_buffer(ctx, outb_gradients, 1, "outb_gradients") != 0) {
        return -1;
    }

    if (launch_nnue_backward_kernels(
            ctx,
            input_size,
            l1,
            l2,
            l3,
            batch,
            max_active,
            stm_indices->ptr,
            nstm_indices->ptr,
            combined->ptr,
            hidden1->ptr,
            hidden2->ptr,
            stm_l0->ptr,
            nstm_l0->ptr,
            l1w->ptr,
            l2w->ptr,
            outw->ptr,
            mean_output_gradients->ptr,
            hidden2_gradients->ptr,
            hidden1_gradients->ptr,
            combined_gradients->ptr,
            stm_l0_gradients->ptr,
            nstm_l0_gradients->ptr,
            l0w_gradients->ptr,
            l0b_gradients->ptr,
            l1w_gradients->ptr,
            l1b_gradients->ptr,
            l2w_gradients->ptr,
            l2b_gradients->ptr,
            outw_gradients->ptr,
            outb_gradients->ptr,
            zero_l0_gradients) != 0) {
        return -1;
    }

    return ok();
}

extern "C" int bulletou_cuda_cpp_nnue_train_warmup_device(
    BulletOuCudaCppContext* ctx,
    size_t input_size,
    size_t l1,
    size_t l2,
    size_t l3,
    size_t batch,
    size_t max_active,
    const BulletOuCudaCppF32Buffer* combined,
    const BulletOuCudaCppF32Buffer* hidden1,
    const BulletOuCudaCppF32Buffer* hidden2,
    const BulletOuCudaCppF32Buffer* l1w,
    const BulletOuCudaCppF32Buffer* l2w,
    const BulletOuCudaCppF32Buffer* outw,
    const BulletOuCudaCppF32Buffer* mean_output_gradients,
    BulletOuCudaCppF32Buffer* hidden2_gradients,
    BulletOuCudaCppF32Buffer* hidden1_gradients,
    BulletOuCudaCppF32Buffer* combined_gradients,
    BulletOuCudaCppF32Buffer* l1w_gradients,
    BulletOuCudaCppF32Buffer* l1b_gradients,
    BulletOuCudaCppF32Buffer* l2w_gradients,
    BulletOuCudaCppF32Buffer* l2b_gradients,
    BulletOuCudaCppF32Buffer* outw_gradients,
    BulletOuCudaCppF32Buffer* outb_gradients) {
    if (validate_nnue_shape(input_size, l1, l2, l3, batch, max_active) != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(combined), batch * l1 * 2, "warmup combined") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(hidden1), batch * l2, "warmup hidden1") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(hidden2), batch * l3, "warmup hidden2") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1w), l1 * 2 * l2, "warmup l1w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2w), l2 * l3, "warmup l2w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(outw), l3, "warmup outw") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(mean_output_gradients), batch, "warmup mean_output_gradients") != 0 ||
        validate_buffer(ctx, hidden2_gradients, batch * l3, "warmup hidden2_gradients") != 0 ||
        validate_buffer(ctx, hidden1_gradients, batch * l2, "warmup hidden1_gradients") != 0 ||
        validate_buffer(ctx, combined_gradients, batch * l1 * 2, "warmup combined_gradients") != 0 ||
        validate_buffer(ctx, l1w_gradients, l1 * 2 * l2, "warmup l1w_gradients") != 0 ||
        validate_buffer(ctx, l1b_gradients, l2, "warmup l1b_gradients") != 0 ||
        validate_buffer(ctx, l2w_gradients, l2 * l3, "warmup l2w_gradients") != 0 ||
        validate_buffer(ctx, l2b_gradients, l3, "warmup l2b_gradients") != 0 ||
        validate_buffer(ctx, outw_gradients, l3, "warmup outw_gradients") != 0 ||
        validate_buffer(ctx, outb_gradients, 1, "warmup outb_gradients") != 0) {
        return -1;
    }
    if (set_context_device(ctx) != 0) {
        return -1;
    }

    constexpr int threads = 256;
    int blocks = 0;
    size_t out_threads = std::max(batch * l3, std::max(l3, static_cast<size_t>(1)));
    if (block_count_1d(out_threads, threads, &blocks, "warmup dense_output_backward_kernel") != 0) {
        return -1;
    }
    dense_output_backward_kernel<<<blocks, threads, 0, ctx->stream>>>(
        hidden2->ptr,
        mean_output_gradients->ptr,
        outw->ptr,
        hidden2_gradients->ptr,
        outw_gradients->ptr,
        outb_gradients->ptr,
        batch,
        l3);
    if (check_kernel_launch("warmup dense_output_backward_kernel launch") != 0) {
        return -1;
    }

    if (launch_dense_crelu_backward_gemm(
            ctx,
            "warmup dense_l2_crelu_backward_gemm",
            hidden1->ptr,
            hidden2->ptr,
            hidden2_gradients->ptr,
            l2w->ptr,
            hidden1_gradients->ptr,
            l2w_gradients->ptr,
            l2b_gradients->ptr,
            batch,
            l2,
            l3) != 0) {
        return -1;
    }

    if (launch_dense_crelu_backward_gemm(
            ctx,
            "warmup dense_l1_crelu_backward_gemm",
            combined->ptr,
            hidden1->ptr,
            hidden1_gradients->ptr,
            l1w->ptr,
            combined_gradients->ptr,
            l1w_gradients->ptr,
            l1b_gradients->ptr,
            batch,
            l1 * 2,
            l2) != 0) {
        return -1;
    }

    cudaError_t status = cudaStreamSynchronize(ctx->stream);
    if (status != cudaSuccess) {
        return fail("cudaStreamSynchronize NNUE train warmup", status);
    }
    return ok();
}

extern "C" int bulletou_cuda_cpp_sfnn_backward_device(
    BulletOuCudaCppContext* ctx,
    size_t input_size,
    size_t ft_size,
    size_t l1_hidden,
    int l1_skip,
    size_t l2_size,
    size_t num_stacks,
    size_t l1_group_count,
    size_t l1_common_size,
    size_t l1_shard_size,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    size_t batch,
    size_t max_active,
    const BulletOuCudaCppI32Buffer* stm_indices,
    const BulletOuCudaCppI32Buffer* nstm_indices,
    const BulletOuCudaCppI32Buffer* buckets,
    const BulletOuCudaCppF32Buffer* stm_l0,
    const BulletOuCudaCppF32Buffer* nstm_l0,
    const BulletOuCudaCppF32Buffer* combined,
    const BulletOuCudaCppF32Buffer* l1,
    const BulletOuCudaCppF32Buffer* l2_input,
    const BulletOuCudaCppF32Buffer* l2,
    const BulletOuCudaCppF32Buffer* l1w,
    const BulletOuCudaCppF32Buffer* qat_l1w,
    const BulletOuCudaCppF32Buffer* l1fw,
    int has_l1f,
    const BulletOuCudaCppF32Buffer* l1axw,
    int has_l1ax,
    const BulletOuCudaCppF32Buffer* l2w,
    const BulletOuCudaCppF32Buffer* l2fw,
    int has_l2f,
    const BulletOuCudaCppF32Buffer* l2axw,
    int has_l2ax,
    const BulletOuCudaCppF32Buffer* l3w,
    const BulletOuCudaCppF32Buffer* l3fw,
    int has_l3f,
    const BulletOuCudaCppF32Buffer* l3axw,
    int has_l3ax,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float ft_factorizer_alpha,
    float factorizer_shared_alpha,
    float factorizer_king_axis_alpha,
    float factorizer_hand_axis_alpha,
    float factorizer_progress_axis_alpha,
    float factorizer_pair_alpha,
    const BulletOuCudaCppF32Buffer* residual_count_gates,
    const BulletOuCudaCppF32Buffer* factorizer_axis_confidences,
    const BulletOuCudaCppF32Buffer* mean_output_gradients,
    BulletOuCudaCppF32Buffer* l2_gradients,
    BulletOuCudaCppF32Buffer* l1_gradients,
    BulletOuCudaCppF32Buffer* l2_input_gradients,
    BulletOuCudaCppF32Buffer* combined_gradients,
    BulletOuCudaCppF32Buffer* stm_l0_gradients,
    BulletOuCudaCppF32Buffer* nstm_l0_gradients,
    BulletOuCudaCppF32Buffer* stm_l0_pre_gradients,
    BulletOuCudaCppF32Buffer* nstm_l0_pre_gradients,
    BulletOuCudaCppF32Buffer* l0w_gradients,
    BulletOuCudaCppF32Buffer* l0b_gradients,
    BulletOuCudaCppF32Buffer* l1w_gradients,
    BulletOuCudaCppF32Buffer* l1b_gradients,
    BulletOuCudaCppF32Buffer* l1fw_gradients,
    BulletOuCudaCppF32Buffer* l1fb_gradients,
    BulletOuCudaCppF32Buffer* l1axw_gradients,
    BulletOuCudaCppF32Buffer* l1axb_gradients,
    BulletOuCudaCppF32Buffer* l2w_gradients,
    BulletOuCudaCppF32Buffer* l2b_gradients,
    BulletOuCudaCppF32Buffer* l2fw_gradients,
    BulletOuCudaCppF32Buffer* l2fb_gradients,
    BulletOuCudaCppF32Buffer* l2axw_gradients,
    BulletOuCudaCppF32Buffer* l2axb_gradients,
    BulletOuCudaCppF32Buffer* l3w_gradients,
    BulletOuCudaCppF32Buffer* l3b_gradients,
    BulletOuCudaCppF32Buffer* l3fw_gradients,
    BulletOuCudaCppF32Buffer* l3fb_gradients,
    BulletOuCudaCppF32Buffer* l3axw_gradients,
    BulletOuCudaCppF32Buffer* l3axb_gradients) {
    const size_t l1_out = sfnn_l1_out_for_shape(l1_hidden, l1_skip);
    const size_t l2_in = l1_hidden * 2;
    const size_t axis_count = sfnn_factorizer_axis_count(
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair);
    const size_t l1w_len =
        sfnn_l1w_len_for_shape(ft_size, l1_hidden, l1_skip, num_stacks, l1_group_count, l1_common_size, l1_shard_size);
    const bool common_shard_l1 = sfnn_is_common_shard_l1_shape(l1_common_size, l1_shard_size);
    const bool grouped_l1 = !common_shard_l1 && sfnn_is_grouped_l1_shape(l1_group_count);
    if (qat_l1w != nullptr && (
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(qat_l1w), l1w_len, "QAT L1 backward weights") != 0)) {
        return fail_message("invalid L1 QAT backward buffer/shape");
    }
    const float* residual_count_gates_ptr = nullptr;
    const float* factorizer_axis_confidences_ptr = nullptr;
    if (validate_sfnn_shape(
            input_size,
            ft_size,
            l1_hidden,
            l1_skip,
            l2_size,
            num_stacks,
            l1_group_count,
            l1_common_size,
            l1_shard_size,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            batch,
            max_active) != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(stm_indices), batch * max_active, "sfnn stm_indices") != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(nstm_indices), batch * max_active, "sfnn nstm_indices") != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(buckets), batch, "sfnn buckets") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(stm_l0), batch * ft_size, "sfnn stm_l0") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(nstm_l0), batch * ft_size, "sfnn nstm_l0") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(combined), batch * ft_size, "sfnn combined") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1), batch * l1_out, "sfnn l1") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2_input), batch * l2_in, "sfnn l2_input") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2), batch * l2_size, "sfnn l2") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1w), l1w_len, "sfnn l1w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2w), num_stacks * l2_size * l2_in, "sfnn l2w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l3w), num_stacks * l2_size, "sfnn l3w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(mean_output_gradients), batch, "sfnn mean_output_gradients") != 0 ||
        validate_buffer(ctx, l2_gradients, batch * l2_size, "sfnn l2_gradients") != 0 ||
        validate_buffer(ctx, l1_gradients, batch * l1_out, "sfnn l1_gradients") != 0 ||
        validate_buffer(ctx, l2_input_gradients, batch * l2_in, "sfnn l2_input_gradients") != 0 ||
        validate_buffer(ctx, combined_gradients, batch * ft_size, "sfnn combined_gradients") != 0 ||
        validate_buffer(ctx, stm_l0_gradients, batch * ft_size, "sfnn stm_l0_gradients") != 0 ||
        validate_buffer(ctx, nstm_l0_gradients, batch * ft_size, "sfnn nstm_l0_gradients") != 0 ||
        validate_buffer(ctx, stm_l0_pre_gradients, batch * ft_size, "sfnn stm_l0_pre_gradients") != 0 ||
        validate_buffer(ctx, nstm_l0_pre_gradients, batch * ft_size, "sfnn nstm_l0_pre_gradients") != 0 ||
        validate_buffer(ctx, l0w_gradients, input_size * ft_size, "sfnn l0w_gradients") != 0 ||
        validate_buffer(ctx, l0b_gradients, ft_size, "sfnn l0b_gradients") != 0 ||
        validate_buffer(ctx, l1w_gradients, l1w_len, "sfnn l1w_gradients") != 0 ||
        validate_buffer(ctx, l1b_gradients, num_stacks * l1_out, "sfnn l1b_gradients") != 0 ||
        validate_buffer(ctx, l1fw_gradients, ft_size * l1_out, "sfnn l1fw_gradients") != 0 ||
        validate_buffer(ctx, l1fb_gradients, l1_out, "sfnn l1fb_gradients") != 0 ||
        validate_buffer(ctx, l1axw_gradients, axis_count * ft_size * l1_out, "sfnn l1axw_gradients") != 0 ||
        validate_buffer(ctx, l1axb_gradients, axis_count * l1_out, "sfnn l1axb_gradients") != 0 ||
        validate_buffer(ctx, l2w_gradients, num_stacks * l2_size * l2_in, "sfnn l2w_gradients") != 0 ||
        validate_buffer(ctx, l2b_gradients, num_stacks * l2_size, "sfnn l2b_gradients") != 0 ||
        validate_buffer(ctx, l2fw_gradients, l2_size * l2_in, "sfnn l2fw_gradients") != 0 ||
        validate_buffer(ctx, l2fb_gradients, l2_size, "sfnn l2fb_gradients") != 0 ||
        validate_buffer(ctx, l2axw_gradients, axis_count * l2_size * l2_in, "sfnn l2axw_gradients") != 0 ||
        validate_buffer(ctx, l2axb_gradients, axis_count * l2_size, "sfnn l2axb_gradients") != 0 ||
        validate_buffer(ctx, l3w_gradients, num_stacks * l2_size, "sfnn l3w_gradients") != 0 ||
        validate_buffer(ctx, l3b_gradients, num_stacks, "sfnn l3b_gradients") != 0 ||
        validate_buffer(ctx, l3fw_gradients, l2_size, "sfnn l3fw_gradients") != 0 ||
        validate_buffer(ctx, l3fb_gradients, 1, "sfnn l3fb_gradients") != 0 ||
        validate_buffer(ctx, l3axw_gradients, axis_count * l2_size, "sfnn l3axw_gradients") != 0 ||
        validate_buffer(ctx, l3axb_gradients, axis_count, "sfnn l3axb_gradients") != 0) {
        return -1;
    }
    if (has_l1f != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1fw), ft_size * l1_out, "sfnn l1fw") != 0) {
            return -1;
        }
    } else if (l1fw != nullptr) {
        return fail_message("sfnn l1fw must be null when has_l1f is false");
    }
    if (has_l1ax != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1axw), axis_count * ft_size * l1_out, "sfnn l1axw") != 0) {
            return -1;
        }
    } else if (l1axw != nullptr) {
        return fail_message("sfnn l1axw must be null when has_l1ax is false");
    }
    if (has_l2f != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2fw), l2_size * l2_in, "sfnn l2fw") != 0) {
            return -1;
        }
    } else if (l2fw != nullptr) {
        return fail_message("sfnn l2fw must be null when has_l2f is false");
    }
    if (has_l2ax != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2axw), axis_count * l2_size * l2_in, "sfnn l2axw") != 0) {
            return -1;
        }
    } else if (l2axw != nullptr) {
        return fail_message("sfnn l2axw must be null when has_l2ax is false");
    }
    if (has_l3f != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l3fw), l2_size, "sfnn l3fw") != 0) {
            return -1;
        }
    } else if (l3fw != nullptr) {
        return fail_message("sfnn l3fw must be null when has_l3f is false");
    }
    if (has_l3ax != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l3axw), axis_count * l2_size, "sfnn l3axw") != 0) {
            return -1;
        }
    } else if (l3axw != nullptr) {
        return fail_message("sfnn l3axw must be null when has_l3ax is false");
    }
    if (factorizer_axis_confidences != nullptr) {
        if (axis_count == 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(factorizer_axis_confidences), axis_count, "sfnn factorizer axis confidences") != 0) {
            return -1;
        }
        factorizer_axis_confidences_ptr = factorizer_axis_confidences->ptr;
    }
    if (residual_count_gates != nullptr) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(residual_count_gates), num_stacks, "sfnn residual count gates") != 0) {
            return -1;
        }
        residual_count_gates_ptr = residual_count_gates->ptr;
    }

    if (launch_sfnn_backward_kernels(
            ctx,
            input_size,
            ft_size,
            l1_hidden,
            l1_skip,
            l2_size,
            num_stacks,
            l1_group_count,
            l1_common_size,
            l1_shard_size,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            batch,
            max_active,
            stm_indices->ptr,
            nstm_indices->ptr,
            buckets->ptr,
            stm_l0->ptr,
            nstm_l0->ptr,
            combined->ptr,
            l1->ptr,
            l2_input->ptr,
            l2->ptr,
            l1w->ptr,
            qat_l1w != nullptr ? qat_l1w->ptr : nullptr,
            has_l1f != 0 ? l1fw->ptr : nullptr,
            has_l1f,
            has_l1ax != 0 ? l1axw->ptr : nullptr,
            has_l1ax,
            l2w->ptr,
            has_l2f != 0 ? l2fw->ptr : nullptr,
            has_l2f,
            has_l2ax != 0 ? l2axw->ptr : nullptr,
            has_l2ax,
            l3w->ptr,
            has_l3f != 0 ? l3fw->ptr : nullptr,
            has_l3f,
            has_l3ax != 0 ? l3axw->ptr : nullptr,
            has_l3ax,
            use_king_axis,
            use_hand_axis,
            use_progress_axis,
            use_king_hand_pair,
            use_king_progress_pair,
            use_hand_progress_pair,
            ft_factorizer_alpha,
            factorizer_shared_alpha,
            factorizer_king_axis_alpha,
            factorizer_hand_axis_alpha,
            factorizer_progress_axis_alpha,
            factorizer_pair_alpha,
            residual_count_gates_ptr,
            factorizer_axis_confidences_ptr,
            mean_output_gradients->ptr,
            l2_gradients->ptr,
            l1_gradients->ptr,
            l2_input_gradients->ptr,
            combined_gradients->ptr,
            stm_l0_gradients->ptr,
            nstm_l0_gradients->ptr,
            stm_l0_pre_gradients->ptr,
            nstm_l0_pre_gradients->ptr,
            l0w_gradients->ptr,
            l0b_gradients->ptr,
            l1w_gradients->ptr,
            l1b_gradients->ptr,
            l1fw_gradients->ptr,
            l1fb_gradients->ptr,
            l1axw_gradients->ptr,
            l1axb_gradients->ptr,
            l2w_gradients->ptr,
            l2b_gradients->ptr,
            l2fw_gradients->ptr,
            l2fb_gradients->ptr,
            l2axw_gradients->ptr,
            l2axb_gradients->ptr,
            l3w_gradients->ptr,
            l3b_gradients->ptr,
            l3fw_gradients->ptr,
            l3fb_gradients->ptr,
            l3axw_gradients->ptr,
            l3axb_gradients->ptr,
            1,
            0,
            nullptr,
            0) != 0) {
        return -1;
    }

    return ok();
}

int sfnn_backward_train_device_impl(
    BulletOuCudaCppContext* ctx,
    size_t input_size,
    size_t ft_size,
    size_t l1_hidden,
    int l1_skip,
    size_t l2_size,
    size_t num_stacks,
    size_t l1_group_count,
    size_t l1_common_size,
    size_t l1_shard_size,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    size_t batch,
    size_t max_active,
    const BulletOuCudaCppI32Buffer* stm_indices,
    const BulletOuCudaCppI32Buffer* nstm_indices,
    const BulletOuCudaCppI32Buffer* buckets,
    const BulletOuCudaCppF32Buffer* stm_l0,
    const BulletOuCudaCppF32Buffer* nstm_l0,
    const BulletOuCudaCppF32Buffer* combined,
    const BulletOuCudaCppF32Buffer* l1,
    const BulletOuCudaCppF32Buffer* l2_input,
    const BulletOuCudaCppF32Buffer* l2,
    const BulletOuCudaCppF32Buffer* l1w,
    const BulletOuCudaCppF32Buffer* qat_l1w,
    const BulletOuCudaCppF32Buffer* l1fw,
    int has_l1f,
    const BulletOuCudaCppF32Buffer* l1axw,
    int has_l1ax,
    const BulletOuCudaCppF32Buffer* l2w,
    const BulletOuCudaCppF32Buffer* l2fw,
    int has_l2f,
    const BulletOuCudaCppF32Buffer* l2axw,
    int has_l2ax,
    const BulletOuCudaCppF32Buffer* l3w,
    const BulletOuCudaCppF32Buffer* l3fw,
    int has_l3f,
    const BulletOuCudaCppF32Buffer* l3axw,
    int has_l3ax,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float ft_factorizer_alpha,
    float factorizer_shared_alpha,
    float factorizer_king_axis_alpha,
    float factorizer_hand_axis_alpha,
    float factorizer_progress_axis_alpha,
    float factorizer_pair_alpha,
    const float* residual_count_gates,
    const float* factorizer_axis_confidences,
    const BulletOuCudaCppF32Buffer* mean_output_gradients,
    BulletOuCudaCppF32Buffer* l2_gradients,
    BulletOuCudaCppF32Buffer* l1_gradients,
    BulletOuCudaCppF32Buffer* l2_input_gradients,
    BulletOuCudaCppF32Buffer* combined_gradients,
    BulletOuCudaCppF32Buffer* stm_l0_gradients,
    BulletOuCudaCppF32Buffer* nstm_l0_gradients,
    BulletOuCudaCppF32Buffer* stm_l0_pre_gradients,
    BulletOuCudaCppF32Buffer* nstm_l0_pre_gradients,
    BulletOuCudaCppF32Buffer* l0w_gradients,
    BulletOuCudaCppF32Buffer* l0b_gradients,
    BulletOuCudaCppF32Buffer* l1w_gradients,
    BulletOuCudaCppF32Buffer* l1b_gradients,
    BulletOuCudaCppF32Buffer* l1fw_gradients,
    BulletOuCudaCppF32Buffer* l1fb_gradients,
    BulletOuCudaCppF32Buffer* l1axw_gradients,
    BulletOuCudaCppF32Buffer* l1axb_gradients,
    BulletOuCudaCppF32Buffer* l2w_gradients,
    BulletOuCudaCppF32Buffer* l2b_gradients,
    BulletOuCudaCppF32Buffer* l2fw_gradients,
    BulletOuCudaCppF32Buffer* l2fb_gradients,
    BulletOuCudaCppF32Buffer* l2axw_gradients,
    BulletOuCudaCppF32Buffer* l2axb_gradients,
    BulletOuCudaCppF32Buffer* l3w_gradients,
    BulletOuCudaCppF32Buffer* l3b_gradients,
    BulletOuCudaCppF32Buffer* l3fw_gradients,
    BulletOuCudaCppF32Buffer* l3fb_gradients,
    BulletOuCudaCppF32Buffer* l3axw_gradients,
    BulletOuCudaCppF32Buffer* l3axb_gradients,
    int zero_parameter_gradients,
    float* profile_ms,
    size_t profile_ms_len,
    const float* entry_weights = nullptr) {
    const size_t l1_out = sfnn_l1_out_for_shape(l1_hidden, l1_skip);
    const size_t l2_in = l1_hidden * 2;
    const size_t axis_count = sfnn_factorizer_axis_count(
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair);
    const size_t l1w_len =
        sfnn_l1w_len_for_shape(ft_size, l1_hidden, l1_skip, num_stacks, l1_group_count, l1_common_size, l1_shard_size);
    const bool common_shard_l1 = sfnn_is_common_shard_l1_shape(l1_common_size, l1_shard_size);
    const bool grouped_l1 = !common_shard_l1 && sfnn_is_grouped_l1_shape(l1_group_count);
    if (qat_l1w != nullptr && (
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(qat_l1w), l1w_len, "QAT L1 backward weights") != 0)) {
        return fail_message("invalid L1 QAT backward buffer/shape");
    }
    if (validate_sfnn_shape(
            input_size,
            ft_size,
            l1_hidden,
            l1_skip,
            l2_size,
            num_stacks,
            l1_group_count,
            l1_common_size,
            l1_shard_size,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            batch,
            max_active) != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(stm_indices), batch * max_active, "sfnn stm_indices") != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(nstm_indices), batch * max_active, "sfnn nstm_indices") != 0 ||
        validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(buckets), batch, "sfnn buckets") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(stm_l0), batch * ft_size, "sfnn stm_l0") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(nstm_l0), batch * ft_size, "sfnn nstm_l0") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(combined), batch * ft_size, "sfnn combined") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1), batch * l1_out, "sfnn l1") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2_input), batch * l2_in, "sfnn l2_input") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2), batch * l2_size, "sfnn l2") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1w), l1w_len, "sfnn l1w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2w), num_stacks * l2_size * l2_in, "sfnn l2w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l3w), num_stacks * l2_size, "sfnn l3w") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(mean_output_gradients), batch, "sfnn mean_output_gradients") != 0 ||
        validate_buffer(ctx, l2_gradients, batch * l2_size, "sfnn l2_gradients") != 0 ||
        validate_buffer(ctx, l1_gradients, batch * l1_out, "sfnn l1_gradients") != 0 ||
        validate_buffer(ctx, l2_input_gradients, batch * l2_in, "sfnn l2_input_gradients") != 0 ||
        validate_buffer(ctx, combined_gradients, batch * ft_size, "sfnn combined_gradients") != 0 ||
        validate_buffer(ctx, stm_l0_gradients, batch * ft_size, "sfnn stm_l0_gradients") != 0 ||
        validate_buffer(ctx, nstm_l0_gradients, batch * ft_size, "sfnn nstm_l0_gradients") != 0 ||
        validate_buffer(ctx, stm_l0_pre_gradients, batch * ft_size, "sfnn stm_l0_pre_gradients") != 0 ||
        validate_buffer(ctx, nstm_l0_pre_gradients, batch * ft_size, "sfnn nstm_l0_pre_gradients") != 0 ||
        validate_buffer(ctx, l0w_gradients, input_size * ft_size, "sfnn l0w_gradients") != 0 ||
        validate_buffer(ctx, l0b_gradients, ft_size, "sfnn l0b_gradients") != 0 ||
        validate_buffer(ctx, l1w_gradients, l1w_len, "sfnn l1w_gradients") != 0 ||
        validate_buffer(ctx, l1b_gradients, num_stacks * l1_out, "sfnn l1b_gradients") != 0 ||
        validate_buffer(ctx, l1fw_gradients, ft_size * l1_out, "sfnn l1fw_gradients") != 0 ||
        validate_buffer(ctx, l1fb_gradients, l1_out, "sfnn l1fb_gradients") != 0 ||
        validate_buffer(ctx, l1axw_gradients, axis_count * ft_size * l1_out, "sfnn l1axw_gradients") != 0 ||
        validate_buffer(ctx, l1axb_gradients, axis_count * l1_out, "sfnn l1axb_gradients") != 0 ||
        validate_buffer(ctx, l2w_gradients, num_stacks * l2_size * l2_in, "sfnn l2w_gradients") != 0 ||
        validate_buffer(ctx, l2b_gradients, num_stacks * l2_size, "sfnn l2b_gradients") != 0 ||
        validate_buffer(ctx, l2fw_gradients, l2_size * l2_in, "sfnn l2fw_gradients") != 0 ||
        validate_buffer(ctx, l2fb_gradients, l2_size, "sfnn l2fb_gradients") != 0 ||
        validate_buffer(ctx, l2axw_gradients, axis_count * l2_size * l2_in, "sfnn l2axw_gradients") != 0 ||
        validate_buffer(ctx, l2axb_gradients, axis_count * l2_size, "sfnn l2axb_gradients") != 0 ||
        validate_buffer(ctx, l3w_gradients, num_stacks * l2_size, "sfnn l3w_gradients") != 0 ||
        validate_buffer(ctx, l3b_gradients, num_stacks, "sfnn l3b_gradients") != 0 ||
        validate_buffer(ctx, l3fw_gradients, l2_size, "sfnn l3fw_gradients") != 0 ||
        validate_buffer(ctx, l3fb_gradients, 1, "sfnn l3fb_gradients") != 0 ||
        validate_buffer(ctx, l3axw_gradients, axis_count * l2_size, "sfnn l3axw_gradients") != 0 ||
        validate_buffer(ctx, l3axb_gradients, axis_count, "sfnn l3axb_gradients") != 0) {
        return -1;
    }
    if (has_l1f != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1fw), ft_size * l1_out, "sfnn l1fw") != 0) {
            return -1;
        }
    } else if (l1fw != nullptr) {
        return fail_message("sfnn l1fw must be null when has_l1f is false");
    }
    if (has_l1ax != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l1axw), axis_count * ft_size * l1_out, "sfnn l1axw") != 0) {
            return -1;
        }
    } else if (l1axw != nullptr) {
        return fail_message("sfnn l1axw must be null when has_l1ax is false");
    }
    if (has_l2f != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2fw), l2_size * l2_in, "sfnn l2fw") != 0) {
            return -1;
        }
    } else if (l2fw != nullptr) {
        return fail_message("sfnn l2fw must be null when has_l2f is false");
    }
    if (has_l2ax != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l2axw), axis_count * l2_size * l2_in, "sfnn l2axw") != 0) {
            return -1;
        }
    } else if (l2axw != nullptr) {
        return fail_message("sfnn l2axw must be null when has_l2ax is false");
    }
    if (has_l3f != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l3fw), l2_size, "sfnn l3fw") != 0) {
            return -1;
        }
    } else if (l3fw != nullptr) {
        return fail_message("sfnn l3fw must be null when has_l3f is false");
    }
    if (has_l3ax != 0) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(l3axw), axis_count * l2_size, "sfnn l3axw") != 0) {
            return -1;
        }
    } else if (l3axw != nullptr) {
        return fail_message("sfnn l3axw must be null when has_l3ax is false");
    }

    if (launch_sfnn_backward_kernels(
            ctx,
            input_size,
            ft_size,
            l1_hidden,
            l1_skip,
            l2_size,
            num_stacks,
            l1_group_count,
            l1_common_size,
            l1_shard_size,
            factorizer_king_axis_dim,
            factorizer_hand_axis_dim,
            batch,
            max_active,
            stm_indices->ptr,
            nstm_indices->ptr,
            buckets->ptr,
            stm_l0->ptr,
            nstm_l0->ptr,
            combined->ptr,
            l1->ptr,
            l2_input->ptr,
            l2->ptr,
            l1w->ptr,
            qat_l1w != nullptr ? qat_l1w->ptr : nullptr,
            has_l1f != 0 ? l1fw->ptr : nullptr,
            has_l1f,
            has_l1ax != 0 ? l1axw->ptr : nullptr,
            has_l1ax,
            l2w->ptr,
            has_l2f != 0 ? l2fw->ptr : nullptr,
            has_l2f,
            has_l2ax != 0 ? l2axw->ptr : nullptr,
            has_l2ax,
            l3w->ptr,
            has_l3f != 0 ? l3fw->ptr : nullptr,
            has_l3f,
            has_l3ax != 0 ? l3axw->ptr : nullptr,
            has_l3ax,
            use_king_axis,
            use_hand_axis,
            use_progress_axis,
            use_king_hand_pair,
            use_king_progress_pair,
            use_hand_progress_pair,
            ft_factorizer_alpha,
            factorizer_shared_alpha,
            factorizer_king_axis_alpha,
            factorizer_hand_axis_alpha,
            factorizer_progress_axis_alpha,
            factorizer_pair_alpha,
            residual_count_gates,
            factorizer_axis_confidences,
            mean_output_gradients->ptr,
            l2_gradients->ptr,
            l1_gradients->ptr,
            l2_input_gradients->ptr,
            combined_gradients->ptr,
            stm_l0_gradients->ptr,
            nstm_l0_gradients->ptr,
            stm_l0_pre_gradients->ptr,
            nstm_l0_pre_gradients->ptr,
            l0w_gradients->ptr,
            l0b_gradients->ptr,
            l1w_gradients->ptr,
            l1b_gradients->ptr,
            l1fw_gradients->ptr,
            l1fb_gradients->ptr,
            l1axw_gradients->ptr,
            l1axb_gradients->ptr,
            l2w_gradients->ptr,
            l2b_gradients->ptr,
            l2fw_gradients->ptr,
            l2fb_gradients->ptr,
            l2axw_gradients->ptr,
            l2axb_gradients->ptr,
            l3w_gradients->ptr,
            l3b_gradients->ptr,
            l3fw_gradients->ptr,
            l3fb_gradients->ptr,
            l3axw_gradients->ptr,
            l3axb_gradients->ptr,
            zero_parameter_gradients,
            1,
            profile_ms,
            profile_ms_len,
            entry_weights) != 0) {
        return -1;
    }

    return ok();
}

extern "C" int bulletou_cuda_cpp_sfnn_backward_train_device(
    BulletOuCudaCppContext* ctx,
    size_t input_size,
    size_t ft_size,
    size_t l1_hidden,
    int l1_skip,
    size_t l2_size,
    size_t num_stacks,
    size_t l1_group_count,
    size_t l1_common_size,
    size_t l1_shard_size,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    size_t batch,
    size_t max_active,
    const BulletOuCudaCppI32Buffer* stm_indices,
    const BulletOuCudaCppI32Buffer* nstm_indices,
    const BulletOuCudaCppI32Buffer* buckets,
    const BulletOuCudaCppF32Buffer* stm_l0,
    const BulletOuCudaCppF32Buffer* nstm_l0,
    const BulletOuCudaCppF32Buffer* combined,
    const BulletOuCudaCppF32Buffer* l1,
    const BulletOuCudaCppF32Buffer* l2_input,
    const BulletOuCudaCppF32Buffer* l2,
    const BulletOuCudaCppF32Buffer* l1w,
    const BulletOuCudaCppF32Buffer* qat_l1w,
    const BulletOuCudaCppF32Buffer* l1fw,
    int has_l1f,
    const BulletOuCudaCppF32Buffer* l1axw,
    int has_l1ax,
    const BulletOuCudaCppF32Buffer* l2w,
    const BulletOuCudaCppF32Buffer* l2fw,
    int has_l2f,
    const BulletOuCudaCppF32Buffer* l2axw,
    int has_l2ax,
    const BulletOuCudaCppF32Buffer* l3w,
    const BulletOuCudaCppF32Buffer* l3fw,
    int has_l3f,
    const BulletOuCudaCppF32Buffer* l3axw,
    int has_l3ax,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float ft_factorizer_alpha,
    float factorizer_shared_alpha,
    float factorizer_king_axis_alpha,
    float factorizer_hand_axis_alpha,
    float factorizer_progress_axis_alpha,
    float factorizer_pair_alpha,
    const BulletOuCudaCppF32Buffer* residual_count_gates,
    const BulletOuCudaCppF32Buffer* factorizer_axis_confidences,
    const BulletOuCudaCppF32Buffer* mean_output_gradients,
    BulletOuCudaCppF32Buffer* l2_gradients,
    BulletOuCudaCppF32Buffer* l1_gradients,
    BulletOuCudaCppF32Buffer* l2_input_gradients,
    BulletOuCudaCppF32Buffer* combined_gradients,
    BulletOuCudaCppF32Buffer* stm_l0_gradients,
    BulletOuCudaCppF32Buffer* nstm_l0_gradients,
    BulletOuCudaCppF32Buffer* stm_l0_pre_gradients,
    BulletOuCudaCppF32Buffer* nstm_l0_pre_gradients,
    BulletOuCudaCppF32Buffer* l0w_gradients,
    BulletOuCudaCppF32Buffer* l0b_gradients,
    BulletOuCudaCppF32Buffer* l1w_gradients,
    BulletOuCudaCppF32Buffer* l1b_gradients,
    BulletOuCudaCppF32Buffer* l1fw_gradients,
    BulletOuCudaCppF32Buffer* l1fb_gradients,
    BulletOuCudaCppF32Buffer* l1axw_gradients,
    BulletOuCudaCppF32Buffer* l1axb_gradients,
    BulletOuCudaCppF32Buffer* l2w_gradients,
    BulletOuCudaCppF32Buffer* l2b_gradients,
    BulletOuCudaCppF32Buffer* l2fw_gradients,
    BulletOuCudaCppF32Buffer* l2fb_gradients,
    BulletOuCudaCppF32Buffer* l2axw_gradients,
    BulletOuCudaCppF32Buffer* l2axb_gradients,
    BulletOuCudaCppF32Buffer* l3w_gradients,
    BulletOuCudaCppF32Buffer* l3b_gradients,
    BulletOuCudaCppF32Buffer* l3fw_gradients,
    BulletOuCudaCppF32Buffer* l3fb_gradients,
    BulletOuCudaCppF32Buffer* l3axw_gradients,
    BulletOuCudaCppF32Buffer* l3axb_gradients,
    int zero_parameter_gradients,
    BulletOuCudaCppF32Buffer* entry_weights) {
    if (entry_weights && validate_buffer(ctx, entry_weights, batch, "backward entry weights") != 0) return -1;
    const size_t axis_count = sfnn_factorizer_axis_count(
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair);
    const float* residual_count_gates_ptr = nullptr;
    const float* factorizer_axis_confidences_ptr = nullptr;
    if (residual_count_gates != nullptr) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(residual_count_gates), num_stacks, "sfnn train residual count gates") != 0) {
            return -1;
        }
        residual_count_gates_ptr = residual_count_gates->ptr;
    }
    if (factorizer_axis_confidences != nullptr) {
        if (axis_count == 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(factorizer_axis_confidences), axis_count, "sfnn train factorizer axis confidences") != 0) {
            return -1;
        }
        factorizer_axis_confidences_ptr = factorizer_axis_confidences->ptr;
    }
    return sfnn_backward_train_device_impl(
        ctx,
        input_size,
        ft_size,
        l1_hidden,
        l1_skip,
        l2_size,
        num_stacks,
        l1_group_count,
        l1_common_size,
        l1_shard_size,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        batch,
        max_active,
        stm_indices,
        nstm_indices,
        buckets,
        stm_l0,
        nstm_l0,
        combined,
        l1,
        l2_input,
        l2,
        l1w,
        qat_l1w,
        l1fw,
        has_l1f,
        l1axw,
        has_l1ax,
        l2w,
        l2fw,
        has_l2f,
        l2axw,
        has_l2ax,
        l3w,
        l3fw,
        has_l3f,
        l3axw,
        has_l3ax,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        ft_factorizer_alpha,
        factorizer_shared_alpha,
        factorizer_king_axis_alpha,
        factorizer_hand_axis_alpha,
        factorizer_progress_axis_alpha,
        factorizer_pair_alpha,
        residual_count_gates_ptr,
        factorizer_axis_confidences_ptr,
        mean_output_gradients,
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
        l1axw_gradients,
        l1axb_gradients,
        l2w_gradients,
        l2b_gradients,
        l2fw_gradients,
        l2fb_gradients,
        l2axw_gradients,
        l2axb_gradients,
        l3w_gradients,
        l3b_gradients,
        l3fw_gradients,
        l3fb_gradients,
        l3axw_gradients,
        l3axb_gradients,
        zero_parameter_gradients,
        nullptr,
        0,
        entry_weights ? entry_weights->ptr : nullptr);
}

extern "C" int bulletou_cuda_cpp_sfnn_backward_train_profile_device(
    BulletOuCudaCppContext* ctx,
    size_t input_size,
    size_t ft_size,
    size_t l1_hidden,
    int l1_skip,
    size_t l2_size,
    size_t num_stacks,
    size_t l1_group_count,
    size_t l1_common_size,
    size_t l1_shard_size,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    size_t batch,
    size_t max_active,
    const BulletOuCudaCppI32Buffer* stm_indices,
    const BulletOuCudaCppI32Buffer* nstm_indices,
    const BulletOuCudaCppI32Buffer* buckets,
    const BulletOuCudaCppF32Buffer* stm_l0,
    const BulletOuCudaCppF32Buffer* nstm_l0,
    const BulletOuCudaCppF32Buffer* combined,
    const BulletOuCudaCppF32Buffer* l1,
    const BulletOuCudaCppF32Buffer* l2_input,
    const BulletOuCudaCppF32Buffer* l2,
    const BulletOuCudaCppF32Buffer* l1w,
    const BulletOuCudaCppF32Buffer* qat_l1w,
    const BulletOuCudaCppF32Buffer* l1fw,
    int has_l1f,
    const BulletOuCudaCppF32Buffer* l1axw,
    int has_l1ax,
    const BulletOuCudaCppF32Buffer* l2w,
    const BulletOuCudaCppF32Buffer* l2fw,
    int has_l2f,
    const BulletOuCudaCppF32Buffer* l2axw,
    int has_l2ax,
    const BulletOuCudaCppF32Buffer* l3w,
    const BulletOuCudaCppF32Buffer* l3fw,
    int has_l3f,
    const BulletOuCudaCppF32Buffer* l3axw,
    int has_l3ax,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float ft_factorizer_alpha,
    float factorizer_shared_alpha,
    float factorizer_king_axis_alpha,
    float factorizer_hand_axis_alpha,
    float factorizer_progress_axis_alpha,
    float factorizer_pair_alpha,
    const BulletOuCudaCppF32Buffer* residual_count_gates,
    const BulletOuCudaCppF32Buffer* factorizer_axis_confidences,
    const BulletOuCudaCppF32Buffer* mean_output_gradients,
    BulletOuCudaCppF32Buffer* l2_gradients,
    BulletOuCudaCppF32Buffer* l1_gradients,
    BulletOuCudaCppF32Buffer* l2_input_gradients,
    BulletOuCudaCppF32Buffer* combined_gradients,
    BulletOuCudaCppF32Buffer* stm_l0_gradients,
    BulletOuCudaCppF32Buffer* nstm_l0_gradients,
    BulletOuCudaCppF32Buffer* stm_l0_pre_gradients,
    BulletOuCudaCppF32Buffer* nstm_l0_pre_gradients,
    BulletOuCudaCppF32Buffer* l0w_gradients,
    BulletOuCudaCppF32Buffer* l0b_gradients,
    BulletOuCudaCppF32Buffer* l1w_gradients,
    BulletOuCudaCppF32Buffer* l1b_gradients,
    BulletOuCudaCppF32Buffer* l1fw_gradients,
    BulletOuCudaCppF32Buffer* l1fb_gradients,
    BulletOuCudaCppF32Buffer* l1axw_gradients,
    BulletOuCudaCppF32Buffer* l1axb_gradients,
    BulletOuCudaCppF32Buffer* l2w_gradients,
    BulletOuCudaCppF32Buffer* l2b_gradients,
    BulletOuCudaCppF32Buffer* l2fw_gradients,
    BulletOuCudaCppF32Buffer* l2fb_gradients,
    BulletOuCudaCppF32Buffer* l2axw_gradients,
    BulletOuCudaCppF32Buffer* l2axb_gradients,
    BulletOuCudaCppF32Buffer* l3w_gradients,
    BulletOuCudaCppF32Buffer* l3b_gradients,
    BulletOuCudaCppF32Buffer* l3fw_gradients,
    BulletOuCudaCppF32Buffer* l3fb_gradients,
    BulletOuCudaCppF32Buffer* l3axw_gradients,
    BulletOuCudaCppF32Buffer* l3axb_gradients,
    int zero_parameter_gradients,
    float* profile_ms,
    size_t profile_ms_len) {
    const size_t axis_count = sfnn_factorizer_axis_count(
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair);
    const float* residual_count_gates_ptr = nullptr;
    const float* factorizer_axis_confidences_ptr = nullptr;
    if (residual_count_gates != nullptr) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(residual_count_gates), num_stacks, "sfnn train residual count gates") != 0) {
            return -1;
        }
        residual_count_gates_ptr = residual_count_gates->ptr;
    }
    if (factorizer_axis_confidences != nullptr) {
        if (axis_count == 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(factorizer_axis_confidences), axis_count, "sfnn train factorizer axis confidences") != 0) {
            return -1;
        }
        factorizer_axis_confidences_ptr = factorizer_axis_confidences->ptr;
    }
    return sfnn_backward_train_device_impl(
        ctx,
        input_size,
        ft_size,
        l1_hidden,
        l1_skip,
        l2_size,
        num_stacks,
        l1_group_count,
        l1_common_size,
        l1_shard_size,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        batch,
        max_active,
        stm_indices,
        nstm_indices,
        buckets,
        stm_l0,
        nstm_l0,
        combined,
        l1,
        l2_input,
        l2,
        l1w,
        qat_l1w,
        l1fw,
        has_l1f,
        l1axw,
        has_l1ax,
        l2w,
        l2fw,
        has_l2f,
        l2axw,
        has_l2ax,
        l3w,
        l3fw,
        has_l3f,
        l3axw,
        has_l3ax,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        ft_factorizer_alpha,
        factorizer_shared_alpha,
        factorizer_king_axis_alpha,
        factorizer_hand_axis_alpha,
        factorizer_progress_axis_alpha,
        factorizer_pair_alpha,
        residual_count_gates_ptr,
        factorizer_axis_confidences_ptr,
        mean_output_gradients,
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
        l1axw_gradients,
        l1axb_gradients,
        l2w_gradients,
        l2b_gradients,
        l2fw_gradients,
        l2fb_gradients,
        l2axw_gradients,
        l2axb_gradients,
        l3w_gradients,
        l3b_gradients,
        l3fw_gradients,
        l3fb_gradients,
        l3axw_gradients,
        l3axb_gradients,
        zero_parameter_gradients,
        profile_ms,
        profile_ms_len);
}

extern "C" int bulletou_cuda_cpp_sfnn_add_saturation_penalty_gradients_device(
    BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* weights,
    BulletOuCudaCppF32Buffer* shared_weights,
    int has_shared,
    BulletOuCudaCppF32Buffer* axis_weights,
    int has_axis,
    BulletOuCudaCppF32Buffer* gradients,
    BulletOuCudaCppF32Buffer* shared_gradients,
    BulletOuCudaCppF32Buffer* axis_gradients,
    BulletOuCudaCppI32Buffer* dirty_buckets,
    size_t dirty_count,
    size_t input_dim,
    size_t output_dim,
    size_t num_stacks,
    size_t factorizer_king_axis_dim,
    size_t factorizer_hand_axis_dim,
    int use_king_axis,
    int use_hand_axis,
    int use_progress_axis,
    int use_king_hand_pair,
    int use_king_progress_pair,
    int use_hand_progress_pair,
    float ft_factorizer_alpha,
    float factorizer_shared_alpha,
    float factorizer_king_axis_alpha,
    float factorizer_hand_axis_alpha,
    float factorizer_progress_axis_alpha,
    float factorizer_pair_alpha,
    const BulletOuCudaCppF32Buffer* residual_count_gates,
    const BulletOuCudaCppF32Buffer* factorizer_axis_confidences,
    int shared_weight_input_major,
    float weight_scale,
    float threshold,
    float penalty) {
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (input_dim == 0 || output_dim == 0 || num_stacks == 0) {
        return fail_message("sfnn saturation penalty dimensions must be non-zero");
    }
    if (input_dim > SIZE_MAX / output_dim) {
        return fail_message("sfnn saturation penalty weight cell overflow");
    }
    const size_t weight_cell_count = input_dim * output_dim;
    if (num_stacks > SIZE_MAX / weight_cell_count) {
        return fail_message("sfnn saturation penalty weight length overflow");
    }
    const size_t weight_total = num_stacks * weight_cell_count;
    const size_t axis_count = sfnn_factorizer_axis_count(
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair);
    if (validate_buffer(ctx, weights, weight_total, "sfnn saturation weights") != 0 ||
        validate_buffer(ctx, gradients, weight_total, "sfnn saturation gradients") != 0) {
        return -1;
    }
    if (has_shared != 0) {
        if (validate_buffer(ctx, shared_weights, weight_cell_count, "sfnn saturation shared weights") != 0 ||
            validate_buffer(ctx, shared_gradients, weight_cell_count, "sfnn saturation shared gradients") != 0) {
            return -1;
        }
    }
    if (has_axis != 0) {
        if (axis_count == 0 || axis_count > SIZE_MAX / weight_cell_count) {
            return fail_message("sfnn saturation axis weight length overflow");
        }
        const size_t axis_weight_total = axis_count * weight_cell_count;
        if (validate_buffer(ctx, axis_weights, axis_weight_total, "sfnn saturation axis weights") != 0 ||
            validate_buffer(ctx, axis_gradients, axis_weight_total, "sfnn saturation axis gradients") != 0) {
            return -1;
        }
    }
    const float* residual_count_gates_ptr = nullptr;
    const float* factorizer_axis_confidences_ptr = nullptr;
    if (residual_count_gates != nullptr) {
        if (validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(residual_count_gates), num_stacks, "sfnn saturation residual count gates") != 0) {
            return -1;
        }
        residual_count_gates_ptr = residual_count_gates->ptr;
    }
    if (factorizer_axis_confidences != nullptr) {
        if (axis_count == 0 ||
            validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(factorizer_axis_confidences), axis_count, "sfnn saturation factorizer axis confidences") != 0) {
            return -1;
        }
        factorizer_axis_confidences_ptr = factorizer_axis_confidences->ptr;
    }
    if (dirty_count != 0 &&
        validate_i32_buffer(ctx, dirty_buckets, dirty_count, "sfnn saturation dirty_buckets") != 0) {
        return -1;
    }

    return launch_sfnn_add_saturation_penalty_gradients(
        ctx,
        weights->ptr,
        has_shared != 0 ? shared_weights->ptr : nullptr,
        has_axis != 0 ? axis_weights->ptr : nullptr,
        gradients->ptr,
        has_shared != 0 ? shared_gradients->ptr : nullptr,
        has_axis != 0 ? axis_gradients->ptr : nullptr,
        dirty_count != 0 ? dirty_buckets->ptr : nullptr,
        dirty_count,
        input_dim,
        output_dim,
        num_stacks,
        factorizer_king_axis_dim,
        factorizer_hand_axis_dim,
        has_shared,
        shared_weight_input_major,
        has_axis,
        use_king_axis,
        use_hand_axis,
        use_progress_axis,
        use_king_hand_pair,
        use_king_progress_pair,
        use_hand_progress_pair,
        factorizer_shared_alpha,
        factorizer_king_axis_alpha,
        factorizer_hand_axis_alpha,
        factorizer_progress_axis_alpha,
        factorizer_pair_alpha,
        residual_count_gates_ptr,
        factorizer_axis_confidences_ptr,
        weight_scale,
        threshold,
        penalty,
        "sfnn saturation penalty gradients");
}

extern "C" int bulletou_cuda_cpp_sfnn_add_residual_count_decay_gradients_device(
    BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* weights,
    BulletOuCudaCppF32Buffer* gradients,
    BulletOuCudaCppF32Buffer* decay_by_stack,
    BulletOuCudaCppI32Buffer* dirty_buckets,
    size_t dirty_count,
    size_t stride,
    size_t num_stacks) {
    if (set_context_device(ctx) != 0) {
        return -1;
    }
    if (stride == 0 || num_stacks == 0) {
        return fail_message("sfnn residual count decay dimensions must be non-zero");
    }
    if (num_stacks > SIZE_MAX / stride) {
        return fail_message("sfnn residual count decay weight length overflow");
    }
    const size_t total = num_stacks * stride;
    if (validate_buffer(ctx, weights, total, "sfnn residual count decay weights") != 0 ||
        validate_buffer(ctx, gradients, total, "sfnn residual count decay gradients") != 0 ||
        validate_buffer(ctx, decay_by_stack, num_stacks, "sfnn residual count decay by-stack coefficients") != 0) {
        return -1;
    }
    if (dirty_count != 0 &&
        validate_i32_buffer(ctx, dirty_buckets, dirty_count, "sfnn residual count decay dirty_buckets") != 0) {
        return -1;
    }
    return launch_sfnn_add_residual_count_decay_gradients(
        ctx,
        weights->ptr,
        gradients->ptr,
        decay_by_stack->ptr,
        dirty_count != 0 ? dirty_buckets->ptr : nullptr,
        dirty_count,
        stride,
        num_stacks,
        "sfnn residual count decay gradients");
}

extern "C" int bulletou_cuda_cpp_sfnn_apply_residual_count_gates_to_gradients_device(
    BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* gradients,
    const BulletOuCudaCppF32Buffer* gates,
    const BulletOuCudaCppI32Buffer* dirty_buckets,
    size_t dirty_count,
    size_t stride,
    size_t num_stacks) {
    if (stride == 0 || num_stacks == 0) {
        return fail_message("sfnn residual count gate dimensions must be non-zero");
    }
    if (num_stacks > SIZE_MAX / stride) {
        return fail_message("sfnn residual count gate length overflow");
    }
    if (validate_buffer(ctx, gradients, num_stacks * stride, "sfnn residual count gate gradients") != 0 ||
        validate_buffer(ctx, const_cast<BulletOuCudaCppF32Buffer*>(gates), num_stacks, "sfnn residual count gates") != 0) {
        return -1;
    }
    if (dirty_count > 0) {
        if (dirty_buckets == nullptr || validate_i32_buffer(ctx, const_cast<BulletOuCudaCppI32Buffer*>(dirty_buckets), dirty_count, "sfnn residual count gate dirty buckets") != 0) {
            return -1;
        }
    }
    return launch_sfnn_apply_residual_count_gates_to_gradients(
        ctx,
        gradients->ptr,
        gates->ptr,
        dirty_count > 0 ? dirty_buckets->ptr : nullptr,
        dirty_count,
        stride,
        num_stacks,
        "sfnn residual count gate gradients");
}

extern "C" int bulletou_cuda_cpp_sfnn_validation_stats(
    BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* stm, BulletOuCudaCppF32Buffer* nstm,
    BulletOuCudaCppF32Buffer* l2_input, BulletOuCudaCppF32Buffer* l2,
    BulletOuCudaCppF32Buffer* output, BulletOuCudaCppF32Buffer* partials,
    size_t batch, size_t ft, size_t hidden, size_t l2_size) {
    if (set_context_device(ctx) != 0) return -1;
    if (batch == 0 || ft == 0 || hidden == 0 || l2_size == 0 ||
        ft > SIZE_MAX / batch || hidden > SIZE_MAX / batch / 2 || l2_size > SIZE_MAX / batch)
        return fail_message("invalid SFNN validation stats dimensions");
    if (validate_buffer(ctx, stm, batch * ft, "stats stm") != 0 ||
        validate_buffer(ctx, nstm, batch * ft, "stats nstm") != 0 ||
        validate_buffer(ctx, l2_input, batch * hidden * 2, "stats l2 input") != 0 ||
        validate_buffer(ctx, l2, batch * l2_size, "stats l2") != 0 ||
        validate_buffer(ctx, output, batch, "stats output") != 0 ||
        validate_buffer(ctx, partials, 5 * 256, "stats partials") != 0) return -1;
    sfnn_validation_stats_kernel<<<dim3(256, 5), 256, 0, ctx->stream>>>(
        stm->ptr, nstm->ptr, l2_input->ptr, l2->ptr, output->ptr, partials->ptr,
        batch, ft, hidden, l2_size);
    return check_kernel_launch("sfnn_validation_stats_kernel launch");
}

extern "C" int bulletou_cuda_cpp_sfnn_unit_stats(
    BulletOuCudaCppContext* ctx, BulletOuCudaCppF32Buffer* stm,
    BulletOuCudaCppF32Buffer* nstm, BulletOuCudaCppF32Buffer* input,
    BulletOuCudaCppF32Buffer* l2, BulletOuCudaCppI32Buffer* buckets,
    BulletOuCudaCppI32Buffer* counts, size_t batch, size_t ft,
    size_t hidden, size_t width, size_t stacks) {
    if (set_context_device(ctx) != 0) return -1;
    if (!batch || batch > 1048576 || !ft || !hidden || !width || !stacks ||
        ft > SIZE_MAX / batch || hidden > SIZE_MAX / batch / 2 || width > SIZE_MAX / batch ||
        hidden > (SIZE_MAX - 1 - width) / 2)
        return fail_message("invalid unit stats dimensions");
    size_t stride = 1 + 2 * hidden + width;
    if (stacks > (SIZE_MAX / sizeof(int) - ft) / stride)
        return fail_message("unit stats size overflow");
    size_t len = ft + stacks * stride;
    if (validate_buffer(ctx, stm, batch*ft, "unit stats stm") != 0 ||
        validate_buffer(ctx, nstm, batch*ft, "unit stats nstm") != 0 ||
        validate_buffer(ctx, input, batch*2*hidden, "unit stats input") != 0 ||
        validate_buffer(ctx, l2, batch*width, "unit stats l2") != 0 ||
        validate_i32_buffer(ctx, buckets, batch, "unit stats buckets") != 0 ||
        validate_i32_buffer(ctx, counts, len, "unit stats counts") != 0) return -1;
    cudaError_t status = cudaMemsetAsync(counts->ptr, 0, len*sizeof(int), ctx->stream);
    if (status != cudaSuccess) return fail("clear unit stats", status);
    sfnn_unit_ft_stats_kernel<<<dim3((ft+255)/256, (batch+255)/256),256,0,ctx->stream>>>(stm->ptr,nstm->ptr,counts->ptr,batch,ft);
    if (check_kernel_launch("unit FT stats") != 0) return -1;
    sfnn_unit_dense_stats_kernel<<<(batch+255)/256,256,0,ctx->stream>>>(input->ptr,l2->ptr,buckets->ptr,counts->ptr,batch,ft,hidden,width,stacks);
    return check_kernel_launch("unit dense stats");
}

extern "C" int bulletou_cuda_cpp_axpy_host(
    int device,
    size_t len,
    float a,
    const float* x,
    const float* y,
    float* out) {
    if (validate_host_ptr(x, len, "x") != 0 || validate_host_ptr(y, len, "y") != 0 ||
        validate_host_ptr(out, len, "out") != 0) {
        return -1;
    }

    cudaError_t status = cudaSetDevice(device);
    if (status != cudaSuccess) {
        return fail("cudaSetDevice", status);
    }

    DeviceFloats dx;
    DeviceFloats dy;
    DeviceFloats dout;
    if (dx.allocate(len, "cudaMalloc x") != 0 || dy.allocate(len, "cudaMalloc y") != 0 ||
        dout.allocate(len, "cudaMalloc out") != 0) {
        return -1;
    }
    if (copy_h2d(dx.ptr, x, len, "cudaMemcpy x H2D") != 0 || copy_h2d(dy.ptr, y, len, "cudaMemcpy y H2D") != 0) {
        return -1;
    }

    if (len != 0) {
        int threads = 256;
        int blocks = static_cast<int>((len + threads - 1) / threads);
        axpy_kernel<<<blocks, threads>>>(len, a, dx.ptr, dy.ptr, dout.ptr);
        if (sync_after_kernel("axpy_kernel launch", "axpy_kernel sync") != 0) {
            return -1;
        }
    }

    if (copy_d2h(out, dout.ptr, len, "cudaMemcpy out D2H") != 0) {
        return -1;
    }
    return ok();
}

__global__ void rebase_shared_fold_kernel(
    float* base, float* slow, float* momentum, float* velocity,
    const float* shared, const float* shared_slow, const float* gates,
    size_t count, size_t shared_count, size_t input_dim, size_t output_dim, float old_alpha) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t cell = i % shared_count;
    const size_t j = input_dim == 0 ? cell : (cell % input_dim) * output_dim + cell / input_dim;
    const float gate = gates == nullptr ? 1.0f : gates[i / shared_count];
    base[i] += old_alpha * shared[j] / gate;
    slow[i] += old_alpha * shared_slow[j] / gate;
    // Mixing coordinates has no exact diagonal-moment transformation.
    momentum[i] = 0.0f;
    velocity[i] = 0.0f;
}

__global__ void rebase_shared_scale_kernel(
    float* weights, float* slow, float* momentum, float* velocity, size_t count, float ratio) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (ratio == 0.0f) {
        weights[i] = slow[i] = momentum[i] = velocity[i] = 0.0f;
    } else {
        weights[i] *= ratio;
        slow[i] *= ratio;
        momentum[i] /= ratio;
        velocity[i] /= ratio * ratio;
    }
}

extern "C" int bulletou_cuda_cpp_rebase_shared_device(
    BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* base, BulletOuCudaCppF32Buffer* base_slow,
    BulletOuCudaCppF32Buffer* base_m, BulletOuCudaCppF32Buffer* base_v,
    BulletOuCudaCppF32Buffer* shared, BulletOuCudaCppF32Buffer* shared_slow,
    BulletOuCudaCppF32Buffer* shared_m, BulletOuCudaCppF32Buffer* shared_v,
    BulletOuCudaCppF32Buffer* gates,
    size_t base_count, size_t shared_count, size_t shared_offset,
    size_t input_dim, size_t output_dim, float old_alpha, float new_alpha) {
    if (set_context_device(ctx) != 0) return -1;
    if (base_count == 0 || shared_count == 0 || base_count % shared_count != 0 ||
        shared_offset > SIZE_MAX - shared_count ||
        !std::isfinite(old_alpha) || !std::isfinite(new_alpha) || old_alpha < 0.0f || new_alpha < 0.0f)
        return fail_message("invalid shared rebase dimensions or coefficients");
    if (base == nullptr || base_slow == nullptr || base_m == nullptr || base_v == nullptr ||
        shared == nullptr || shared_slow == nullptr || shared_m == nullptr || shared_v == nullptr)
        return fail_message("null shared rebase buffer");
    const size_t n = shared_offset + shared_count;
    // Buffers may contain an appended FT virtual-row region.
    if (validate_buffer(ctx, base, base->len, "rebase base") != 0 || base->len < base_count ||
        validate_buffer(ctx, base_slow, base_slow->len, "rebase base slow") != 0 || base_slow->len < base_count ||
        validate_buffer(ctx, base_m, base_m->len, "rebase base momentum") != 0 || base_m->len < base_count ||
        validate_buffer(ctx, base_v, base_v->len, "rebase base velocity") != 0 || base_v->len < base_count ||
        validate_buffer(ctx, shared, shared->len, "rebase shared") != 0 || shared->len < n ||
        validate_buffer(ctx, shared_slow, shared_slow->len, "rebase shared slow") != 0 || shared_slow->len < n ||
        validate_buffer(ctx, shared_m, shared_m->len, "rebase shared momentum") != 0 || shared_m->len < n ||
        validate_buffer(ctx, shared_v, shared_v->len, "rebase shared velocity") != 0 || shared_v->len < n)
        return fail_message("invalid shared rebase buffer length");
    if (input_dim != 0 && (output_dim == 0 || input_dim > SIZE_MAX / output_dim || input_dim * output_dim != shared_count))
        return fail_message("invalid shared rebase transpose dimensions");
    if (gates != nullptr && validate_buffer(ctx, gates, base_count / shared_count, "rebase gates") != 0) return -1;
    if (old_alpha == new_alpha) return 0;
    const float ratio = new_alpha == 0.0f ? 0.0f : old_alpha / new_alpha;
    if (!std::isfinite(ratio) || (ratio != 0.0f && (!std::isfinite(1.0f / ratio) || !std::isfinite(1.0f / (ratio * ratio)))))
        return fail_message("shared rebase ratio is not representable");
    constexpr int threads = 256;
    int blocks = 0;
    if (new_alpha == 0.0f && old_alpha != 0.0f) {
        if (block_count_1d(base_count, threads, &blocks, "shared rebase fold") != 0) return -1;
        rebase_shared_fold_kernel<<<blocks, threads, 0, ctx->stream>>>(
            base->ptr, base_slow->ptr, base_m->ptr, base_v->ptr,
            shared->ptr + shared_offset, shared_slow->ptr + shared_offset,
            gates == nullptr ? nullptr : gates->ptr, base_count, shared_count, input_dim, output_dim, old_alpha);
        if (check_kernel_launch("shared rebase fold") != 0) return -1;
    }
    if (block_count_1d(shared_count, threads, &blocks, "shared rebase scale") != 0) return -1;
    rebase_shared_scale_kernel<<<blocks, threads, 0, ctx->stream>>>(
        shared->ptr + shared_offset, shared_slow->ptr + shared_offset,
        shared_m->ptr + shared_offset, shared_v->ptr + shared_offset, shared_count, ratio);
    return check_kernel_launch("shared rebase scale");
}

// Counts use unweighted eligible positions; both perspectives belong to the same FT unit.
__global__ void ft_guard_count(const float* a,const float* b,const float* weights,
    int* counts,size_t batch,size_t ft) {
    __shared__ int hits[256];
    __shared__ int eligible[8];
    const unsigned x=threadIdx.x,y=threadIdx.y;
    const size_t u=static_cast<size_t>(blockIdx.x)*32+x;
    int h=0,n=0;
    for(size_t i=blockIdx.y*8+y;i<batch;i+=gridDim.y*8) {
        if(weights[i]>0.0f) {
            n+=2;
            if(u<ft) h+=(a[i*ft+u]>=1.0f)+(b[i*ft+u]>=1.0f);
        }
    }
    hits[y*32+x]=h;
    if(x==0) eligible[y]=n;
    __syncthreads();
    if(y==0 && u<ft) {
        int sum=0;
        for(unsigned j=0;j<8;++j) sum+=hits[j*32+x];
        atomicAdd(counts+u,sum);
    }
    if(blockIdx.x==0 && x==0 && y==0) {
        int sum=0;
        for(unsigned j=0;j<8;++j) sum+=eligible[j];
        atomicAdd(counts+ft,sum);
    }
}

__global__ void ft_guard_streak(const int* counts,int* streaks,size_t ft,float rate,int patience) {
    const size_t u=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(u>=ft) return;
    // Compare in the rate's f32 representation so exact fractions such as 2/10
    // qualify at rate=0.2f (promoting 0.2f to double would exclude that boundary).
    if(counts[ft]>0 && float(counts[u])/float(counts[ft])>=rate)
        streaks[u]=streaks[u]<patience?streaks[u]+1:patience;
    else streaks[u]=0;
}

__global__ void ft_guard_bias_gradient(const float* a,const float* b,const float* weights,
    const int* streaks,float* gb,size_t batch,size_t ft,float strength,int patience) {
    // Contiguous FT reads; one reduced bias atomic per unit and row block.
    const unsigned x=threadIdx.x,y=threadIdx.y;
    const size_t u=static_cast<size_t>(blockIdx.x)*32+x;
    const bool enabled=u<ft && streaks[u]>=patience;
    float g=0.0f;
    for(size_t i=blockIdx.y*8+y;i<batch;i+=gridDim.y*8) {
        if(!enabled || !(weights[i]>0.0f)) continue;
        const float delta=strength*weights[i]/(2.0f*float(batch)*float(ft));
        for(int view=0;view<2;++view) {
            if((view?b:a)[i*ft+u]<1.0f) continue;
            g+=delta;
        }
    }
    __shared__ float sums[256];
    sums[y*32+x]=g;
    __syncthreads();
    if(y==0 && enabled) {
        float sum=0.0f;
        for(unsigned j=0;j<8;++j) sum+=sums[j*32+x];
        if(sum!=0.0f) atomicAdd(gb+u,sum);
    }
}

__global__ void ft_guard_gather_gradient(const float* activation,const float* weights,
    const int* positions,const int* offsets,const int* streaks,float* gw,
    size_t batch,size_t ft,size_t inputs,float ft_alpha,float strength,int patience) {
    const size_t feature=blockIdx.x;
    const size_t u=blockIdx.y*blockDim.x+threadIdx.x;
    if(u>=ft || streaks[u]<patience) return;
    const int begin=offsets[feature],end=offsets[feature+1];
    float sum=0.0f;
    for(int j=begin;j<end;++j) {
        const size_t i=positions[j];
        if(weights[i]>0.0f && !(activation[i*ft+u]<1.0f))
            sum+=strength*weights[i]/(2.0f*float(batch)*float(ft));
    }
    // Aggregate before writing. At most one base and one virtual-feature
    // atomic per feature/unit, rather than per saturated position/feature/unit.
    if(sum!=0.0f) sfnn_atomic_add_l0w_gradient(gw,feature,inputs,ft,u,sum,ft_alpha);
}

namespace {
int launch_ft_guard_fused_prepare(BulletOuCudaCppContext* ctx,
    const float* a,const float* b,float* gb,size_t batch,size_t ft) {
    const auto& g=ctx->ft_guard;
    if(!g.weights) return 0;
    if(g.batch!=batch || g.ft!=ft) return fail_message("FT guard/backward layout mismatch");
    auto status=cudaMemsetAsync(g.counts,0,(ft+1)*sizeof(int),ctx->stream);
    if(status!=cudaSuccess) return fail("FT saturation count reset",status);
    ft_guard_count<<<dim3((ft+31)/32,32),dim3(32,8),0,ctx->stream>>>(a,b,g.weights,g.counts,batch,ft);
    if(check_kernel_launch("fused FT saturation count")) return -1;
    ft_guard_streak<<<(ft+255)/256,256,0,ctx->stream>>>(g.counts,g.streaks,ft,g.rate,g.patience);
    if(check_kernel_launch("fused FT saturation streak")) return -1;
    const unsigned row_blocks=static_cast<unsigned>(std::min(size_t(256),(batch+7)/8));
    ft_guard_bias_gradient<<<dim3((ft+31)/32,row_blocks),dim3(32,8),0,ctx->stream>>>(
        a,b,g.weights,g.streaks,gb,batch,ft,g.strength,g.patience);
    return check_kernel_launch("fused FT saturation bias");
}
}

// Borrowed pointers are scoped by the Rust runner's RAII binding; clear also
// on error so another runner sharing this context cannot inherit the policy.
extern "C" int bulletou_bind_ft_saturation_guard(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* weights,BulletOuCudaCppI32Buffer* counts,
    BulletOuCudaCppI32Buffer* streaks,size_t batch,size_t ft,float strength,float rate,int patience) {
    if(!ctx) return fail_message("null FT guard context");
    ctx->ft_guard={};
    if(!weights) return 0;
    if(!batch || batch>INT_MAX/2 || !ft || ft>65535 || patience<1 ||
        !std::isfinite(strength) || strength<0 || !std::isfinite(rate) || rate<=0 || rate>1)
        return fail_message("invalid fused FT guard parameters");
    if(validate_buffer(ctx,weights,batch,"FT guard weights") ||
        validate_i32_buffer(ctx,counts,ft+1,"FT guard counts") ||
        validate_i32_buffer(ctx,streaks,ft,"FT guard streaks")) return -1;
    ctx->ft_guard={weights->ptr,counts->ptr,streaks->ptr,batch,ft,strength,rate,patience};
    return 0;
}

extern "C" int bulletou_ft_saturation_guard(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* a,BulletOuCudaCppF32Buffer* b,BulletOuCudaCppF32Buffer* weights,
    BulletOuCudaCppI32Buffer* ai,BulletOuCudaCppI32Buffer* bi,
    BulletOuCudaCppI32Buffer* counts,BulletOuCudaCppI32Buffer* streaks,
    BulletOuCudaCppF32Buffer* gw,BulletOuCudaCppF32Buffer* gb,
    size_t batch,size_t ft,size_t active,size_t inputs,float ft_alpha,float strength,float rate,int patience) {
    if(!ctx || !batch || batch>INT_MAX/2 || !ft || ft>65535 || !active || !inputs || patience<1
        || !std::isfinite(strength) || strength<0 || !std::isfinite(rate) || rate<=0 || rate>1
        || !std::isfinite(ft_alpha) || batch>SIZE_MAX/ft || batch>SIZE_MAX/active || inputs>SIZE_MAX/ft)
        return fail_message("invalid FT saturation guard parameters");
    if(validate_buffer(ctx,a,batch*ft,"FT stm") || validate_buffer(ctx,b,batch*ft,"FT nstm")
        || validate_buffer(ctx,weights,batch,"FT entry weights")
        || validate_i32_buffer(ctx,ai,batch*active,"FT stm indices") || validate_i32_buffer(ctx,bi,batch*active,"FT nstm indices")
        || validate_i32_buffer(ctx,counts,ft+1,"FT saturation counts") || validate_i32_buffer(ctx,streaks,ft,"FT saturation streaks")
        || validate_buffer(ctx,gw,inputs*ft,"FT weight gradient") || validate_buffer(ctx,gb,ft,"FT bias gradient")) return -1;
    auto status=cudaMemsetAsync(counts->ptr,0,(ft+1)*sizeof(int),ctx->stream);
    if(status!=cudaSuccess) return fail("FT saturation count reset",status);
    ft_guard_count<<<dim3((ft+31)/32,32),dim3(32,8),0,ctx->stream>>>(a->ptr,b->ptr,weights->ptr,counts->ptr,batch,ft);
    if(check_kernel_launch("FT saturation count")) return -1;
    ft_guard_streak<<<(ft+255)/256,256,0,ctx->stream>>>(counts->ptr,streaks->ptr,ft,rate,patience);
    if(check_kernel_launch("FT saturation streak")) return -1;
    const unsigned row_blocks=static_cast<unsigned>(std::min(size_t(256),(batch+7)/8));
    ft_guard_bias_gradient<<<dim3((ft+31)/32,row_blocks),dim3(32,8),0,ctx->stream>>>(
        a->ptr,b->ptr,weights->ptr,streaks->ptr,gb->ptr,batch,ft,strength,patience);
    if(check_kernel_launch("FT saturation bias gradient")) return -1;
    for(int view=0;view<2;++view) {
        // Reuse the ordinary backward scratch: no full activation/gradient copy.
        if(launch_sfnn_build_inverse_index(ctx,(view?bi:ai)->ptr,batch,active,inputs)) return -1;
        ft_guard_gather_gradient<<<dim3(inputs,(ft+127)/128),128,0,ctx->stream>>>(
            (view?b:a)->ptr,weights->ptr,ctx->sfnn_inverse_positions,ctx->sfnn_inverse_offsets,
            streaks->ptr,gw->ptr,batch,ft,inputs,ft_alpha,strength,patience);
        if(check_kernel_launch("FT saturation gathered gradient")) return -1;
    }
    return 0;
}

__global__ void clip_effective_l1_kernel(float* w,float* slow,const float* shared,const float* shared_slow,float* remainder,
    size_t n,size_t cols,size_t outputs,float alpha) {
    const size_t i=static_cast<size_t>(blockIdx.x)*static_cast<size_t>(blockDim.x)+threadIdx.x;
    if(i>=n) return;
    const size_t si=(i%cols)*outputs+(i/cols)%outputs;
    const float f=shared ? alpha*shared[si] : 0.0f;
    const float s=shared_slow ? alpha*shared_slow[si] : 0.0f;
    // Preserve in-range masters bit-for-bit. Do not fold the correction into bias.
    const float v=w[i]+f, vs=slow[i]+s;
    if(v < -2.0f) { w[i]=-2.0f-f; if(remainder) remainder[i]=0.0f; }
    else if(v > 127.0f/64.0f) { w[i]=127.0f/64.0f-f; if(remainder) remainder[i]=0.0f; }
    if(vs < -2.0f) slow[i]=-2.0f-s;
    else if(vs > 127.0f/64.0f) slow[i]=127.0f/64.0f-s;
}

extern "C" int bulletou_clip_effective_l1(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* w,BulletOuCudaCppF32Buffer* slow,
    BulletOuCudaCppF32Buffer* shared,BulletOuCudaCppF32Buffer* shared_slow,BulletOuCudaCppF32Buffer* remainder,
    size_t cols,size_t outputs,float alpha) {
    if(!ctx || !w || !cols || !outputs || cols>SIZE_MAX/outputs || !std::isfinite(alpha)
        || w->len%(cols*outputs) || (shared==nullptr)!=(shared_slow==nullptr))
        return fail_message("invalid effective L1 clip shape");
    if(validate_buffer(ctx,w,w->len,"effective L1") || validate_buffer(ctx,slow,w->len,"slow effective L1")) return -1;
    if(remainder && validate_buffer(ctx,remainder,w->len,"L1 SGD remainder")) return -1;
    if(shared && (validate_buffer(ctx,shared,cols*outputs,"shared L1") ||
        validate_buffer(ctx,shared_slow,cols*outputs,"slow shared L1"))) return -1;
    int blocks=0;
    if(block_count_1d(w->len,256,&blocks,"effective L1 clip")) return -1;
    clip_effective_l1_kernel<<<blocks,256,0,ctx->stream>>>(w->ptr,slow->ptr,shared?shared->ptr:nullptr,
        shared_slow?shared_slow->ptr:nullptr,remainder?remainder->ptr:nullptr,w->len,cols,outputs,alpha);
    return check_kernel_launch("effective L1 clip");
}

// Project the folded effective weight by adjusting only its bucket residual.
// Factorizer coordinates and optimizer moments stay intact.
__global__ void clip_effective_l1_axis_kernel(float* w, float* slow, const float* shared,
    const float* shared_slow, const float* axis, const float* axis_slow, float* remainder,
    size_t cols, size_t outputs, size_t stacks, size_t king_dim, size_t hand_dim,
    int king, int hand, int progress, int kh, int kp, int hp,
    float shared_alpha, float king_alpha, float hand_alpha, float progress_alpha, float pair_alpha) {
    const size_t stack=blockIdx.y, local=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    __shared__ size_t ids[8], count;
    __shared__ float alphas[8];
    if (threadIdx.x==0) {
        count=sfnn_factorizer_axis_ids(stack,stacks,king_dim,hand_dim,king,hand,progress,kh,kp,hp,ids);
        sfnn_factorizer_axis_alphas(ids,count,stacks,king_dim,hand_dim,kh,kp,hp,
            king_alpha,hand_alpha,progress_alpha,pair_alpha,nullptr,alphas);
    }
    __syncthreads();
    if (local>=cols*outputs) return;
    const size_t out=local/cols, in=local%cols, factor=in*outputs+out, index=stack*cols*outputs+local;
    float fast=w[index], slower=slow[index];
    if(shared) { fast=__fadd_rn(fast,__fmul_rn(shared_alpha,shared[factor]));
        slower=__fadd_rn(slower,__fmul_rn(shared_alpha,shared_slow[factor])); }
    for(size_t j=0;j<count;++j) {
        const size_t ai=ids[j]*cols*outputs+factor;
        fast=__fadd_rn(fast,__fmul_rn(alphas[j],axis[ai]));
        slower=__fadd_rn(slower,__fmul_rn(alphas[j],axis_slow[ai]));
    }
    if(fast < -2.0f) { w[index]+=(-2.0f-fast); if(remainder) remainder[index]=0.0f; }
    else if(fast > 127.0f/64.0f) { w[index]+=(127.0f/64.0f-fast); if(remainder) remainder[index]=0.0f; }
    if(slower < -2.0f) slow[index]+=(-2.0f-slower);
    else if(slower > 127.0f/64.0f) slow[index]+=(127.0f/64.0f-slower);
}
extern "C" int bulletou_clip_effective_l1_axis(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* w, BulletOuCudaCppF32Buffer* slow,
    BulletOuCudaCppF32Buffer* shared, BulletOuCudaCppF32Buffer* shared_slow,
    BulletOuCudaCppF32Buffer* axis, BulletOuCudaCppF32Buffer* axis_slow, BulletOuCudaCppF32Buffer* remainder,
    size_t cols,size_t outputs,size_t stacks,size_t king_dim,size_t hand_dim,
    int king,int hand,int progress,int kh,int kp,int hp,
    float shared_alpha,float king_alpha,float hand_alpha,float progress_alpha,float pair_alpha) {
    if(!ctx || !w || !axis || !axis_slow || !cols || !outputs || !stacks ||
       cols>SIZE_MAX/outputs || stacks>SIZE_MAX/(cols*outputs) || w->len!=stacks*cols*outputs ||
       (shared==nullptr)!=(shared_slow==nullptr)) return fail_message("invalid axis effective L1 clip shape");
    size_t count=sfnn_factorizer_axis_count(stacks,king_dim,hand_dim,progress,kh,kp,hp);
    if(validate_buffer(ctx,w,w->len,"effective L1") || validate_buffer(ctx,slow,w->len,"slow L1") ||
       validate_buffer(ctx,axis,count*cols*outputs,"axis L1") || validate_buffer(ctx,axis_slow,count*cols*outputs,"slow axis L1") ||
       (remainder && validate_buffer(ctx,remainder,w->len,"L1 SGD remainder")) ||
       (shared && (validate_buffer(ctx,shared,cols*outputs,"shared L1") ||
                   validate_buffer(ctx,shared_slow,cols*outputs,"slow shared L1"))) || set_context_device(ctx)) return -1;
    dim3 grid(static_cast<unsigned>((cols*outputs+255)/256),static_cast<unsigned>(stacks));
    clip_effective_l1_axis_kernel<<<grid,256,0,ctx->stream>>>(w->ptr,slow->ptr,shared?shared->ptr:nullptr,
        shared_slow?shared_slow->ptr:nullptr,axis->ptr,axis_slow->ptr,remainder?remainder->ptr:nullptr,cols,outputs,stacks,king_dim,hand_dim,
        king,hand,progress,kh,kp,hp,shared_alpha,king_alpha,hand_alpha,progress_alpha,pair_alpha);
    return check_kernel_launch("effective L1 axis clip");
}

// Experimental SGD projection: keep the shared/axis low parts and project the
// complete latent folded value by changing only this bucket's residual pair.
__global__ void clip_effective_l1_axis_sgd_kernel(float* w, float* slow, float* rem,
    const float* shared, const float* shared_slow, const float* shared_rem,
    const float* axis, const float* axis_slow, const float* axis_rem,
    size_t cols, size_t outputs, size_t stacks, size_t king_dim, size_t hand_dim,
    int king, int hand, int progress, int kh, int kp, int hp,
    float shared_alpha, float king_alpha, float hand_alpha, float progress_alpha, float pair_alpha) {
    const size_t stack=blockIdx.y, local=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    __shared__ size_t ids[8], count;
    __shared__ float alphas[8];
    if(threadIdx.x==0) {
        count=sfnn_factorizer_axis_ids(stack,stacks,king_dim,hand_dim,king,hand,progress,kh,kp,hp,ids);
        sfnn_factorizer_axis_alphas(ids,count,stacks,king_dim,hand_dim,kh,kp,hp,
            king_alpha,hand_alpha,progress_alpha,pair_alpha,nullptr,alphas);
    }
    __syncthreads();
    if(local>=cols*outputs) return;
    const size_t factor=(local%cols)*outputs+local/cols, index=stack*cols*outputs+local;
    float fast=w[index], slower=slow[index];
    double factors=0.0;
    if(shared) {
        fast=__fadd_rn(fast,__fmul_rn(shared_alpha,shared[factor]));
        slower=__fadd_rn(slower,__fmul_rn(shared_alpha,shared_slow[factor]));
        factors=static_cast<double>(shared_alpha)*(static_cast<double>(shared[factor])+shared_rem[factor]);
    }
    for(size_t j=0;j<count;++j) {
        const size_t ai=ids[j]*cols*outputs+factor;
        fast=__fadd_rn(fast,__fmul_rn(alphas[j],axis[ai]));
        slower=__fadd_rn(slower,__fmul_rn(alphas[j],axis_slow[ai]));
        factors+=static_cast<double>(alphas[j])*(static_cast<double>(axis[ai])+axis_rem[ai]);
    }
    const double folded=static_cast<double>(w[index])+rem[index]+factors;
    const double upper=127.0/64.0;
    if(folded < -2.0 || folded > upper || fast < -2.0f || fast > 127.0f/64.0f) {
        const double target=fmin(fmax(folded,-2.0),upper)-factors;
        float hi=static_cast<float>(target);
        // Also check the actual sequential FP32 fold used by forward. Move
        // the high part inward where rounding leaves it outside, while keeping
        // the exact latent residual in the low part.
        for(int attempt=0;attempt<32;++attempt) {
            float visible=hi;
            if(shared) visible=__fadd_rn(visible,__fmul_rn(shared_alpha,shared[factor]));
            for(size_t j=0;j<count;++j) {
                const size_t ai=ids[j]*cols*outputs+factor;
                visible=__fadd_rn(visible,__fmul_rn(alphas[j],axis[ai]));
            }
            if(visible >= -2.0f && visible <= 127.0f/64.0f) break;
            const float correction=__fsub_rn(visible < -2.0f ? -2.0f : 127.0f/64.0f, visible);
            float next=__fadd_rn(hi,correction);
            if(next==hi) next=nextafterf(hi,visible < -2.0f ? INFINITY : -INFINITY);
            if(next==hi) break;
            hi=next;
        }
        w[index]=hi;
        rem[index]=static_cast<float>(target-static_cast<double>(hi));
    }
    if(slower < -2.0f) slow[index]+=(-2.0f-slower);
    else if(slower > 127.0f/64.0f) slow[index]+=(127.0f/64.0f-slower);
}

extern "C" int bulletou_clip_effective_l1_axis_sgd(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* w, BulletOuCudaCppF32Buffer* slow, BulletOuCudaCppF32Buffer* rem,
    BulletOuCudaCppF32Buffer* shared, BulletOuCudaCppF32Buffer* shared_slow, BulletOuCudaCppF32Buffer* shared_rem,
    BulletOuCudaCppF32Buffer* axis, BulletOuCudaCppF32Buffer* axis_slow, BulletOuCudaCppF32Buffer* axis_rem,
    size_t cols,size_t outputs,size_t stacks,size_t king_dim,size_t hand_dim,
    int king,int hand,int progress,int kh,int kp,int hp,
    float shared_alpha,float king_alpha,float hand_alpha,float progress_alpha,float pair_alpha) {
    if(!ctx || !w || !slow || !rem || !axis || !axis_slow || !axis_rem || !cols || !outputs || !stacks ||
       cols>SIZE_MAX/outputs || stacks>SIZE_MAX/(cols*outputs) || w->len!=stacks*cols*outputs ||
       ((shared!=nullptr)!=(shared_slow!=nullptr)) || ((shared!=nullptr)!=(shared_rem!=nullptr)))
       return fail_message("invalid SGD axis effective L1 clip shape");
    const size_t count=sfnn_factorizer_axis_count(stacks,king_dim,hand_dim,progress,kh,kp,hp);
    if(validate_buffer(ctx,w,w->len,"SGD effective L1") || validate_buffer(ctx,slow,w->len,"slow L1") ||
       validate_buffer(ctx,rem,w->len,"L1 remainder") || validate_buffer(ctx,axis,count*cols*outputs,"axis L1") ||
       validate_buffer(ctx,axis_slow,count*cols*outputs,"slow axis L1") || validate_buffer(ctx,axis_rem,count*cols*outputs,"axis remainder") ||
       (shared && (validate_buffer(ctx,shared,cols*outputs,"shared L1") || validate_buffer(ctx,shared_slow,cols*outputs,"slow shared") ||
                   validate_buffer(ctx,shared_rem,cols*outputs,"shared remainder"))) || set_context_device(ctx)) return -1;
    dim3 grid(static_cast<unsigned>((cols*outputs+255)/256),static_cast<unsigned>(stacks));
    clip_effective_l1_axis_sgd_kernel<<<grid,256,0,ctx->stream>>>(w->ptr,slow->ptr,rem->ptr,
        shared?shared->ptr:nullptr,shared_slow?shared_slow->ptr:nullptr,shared_rem?shared_rem->ptr:nullptr,
        axis->ptr,axis_slow->ptr,axis_rem->ptr,cols,outputs,stacks,king_dim,hand_dim,
        king,hand,progress,kh,kp,hp,shared_alpha,king_alpha,hand_alpha,progress_alpha,pair_alpha);
    return check_kernel_launch("SGD effective L1 axis clip");
}

__device__ void center_affine_row(float* w,float* b,float* sw,float* sb,float* gw,
    const float* gb,const float* c,size_t row,size_t rows,size_t cols,bool before,bool column_major) {
    __shared__ float fast[256];
    __shared__ float slow[256];
    const size_t j=threadIdx.x;
    float f=0.0f,s=0.0f;
    for(size_t col=j;col<cols;col+=blockDim.x) {
        const size_t i=column_major?col*rows+row:row*cols+col;
        f+=w[i]*c[col]; s+=sw[i]*c[col];
        if(before) gw[i]-=gb[row]*c[col];
    }
    fast[j]=f; slow[j]=s; __syncthreads();
    for(unsigned step=128;step;step>>=1) {
        if(j<step) {fast[j]+=fast[j+step];slow[j]+=slow[j+step];}
        __syncthreads();
    }
    if(j==0) {const float sign=before?1.0f:-1.0f;b[row]+=sign*fast[0];sb[row]+=sign*slow[0];}
}

__global__ void experiment_center_affine_kernel(float* w,float* b,float* sw,float* sb,
    float* gw,const float* gb,const float* c,size_t cols,bool before,size_t group_rows,size_t center_stride,bool column_major=false) {
    center_affine_row(w,b,sw,sb,gw,gb,c+(blockIdx.x/group_rows)*center_stride,
        blockIdx.x,gridDim.x,cols,before,column_major);
}

struct CenterAffineGroup { float *w,*b,*sw,*sb,*gw,*gb; size_t rows; };
__global__ void center_l1_groups(CenterAffineGroup a,CenterAffineGroup b,const float* c,size_t cols,bool before) {
    const bool shared=blockIdx.x>=a.rows;
    const auto g=shared?b:a;
    const size_t row=shared?blockIdx.x-a.rows:blockIdx.x;
    center_affine_row(g.w,g.b,g.sw,g.sb,g.gw,g.gb,c,row,g.rows,cols,before,shared);
}

extern "C" int bulletou_center_l1_groups(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* w,BulletOuCudaCppF32Buffer* b,BulletOuCudaCppF32Buffer* sw,BulletOuCudaCppF32Buffer* sb,
    BulletOuCudaCppF32Buffer* gw,BulletOuCudaCppF32Buffer* gb,
    BulletOuCudaCppF32Buffer* fw,BulletOuCudaCppF32Buffer* fb,BulletOuCudaCppF32Buffer* fsw,BulletOuCudaCppF32Buffer* fsb,
    BulletOuCudaCppF32Buffer* fgw,BulletOuCudaCppF32Buffer* fgb,
    BulletOuCudaCppF32Buffer* c,size_t cols,int before) {
    if(!cols || cols>65536 || !b || !b->len || b->len>65536 || validate_buffer(ctx,c,cols,"l1 center")!=0) return -1;
    auto validate=[&](BulletOuCudaCppF32Buffer* w,BulletOuCudaCppF32Buffer* b,BulletOuCudaCppF32Buffer* sw,
        BulletOuCudaCppF32Buffer* sb,BulletOuCudaCppF32Buffer* gw,BulletOuCudaCppF32Buffer* gb,CenterAffineGroup& out) {
        if(!b || !b->len || b->len>65536 || b->len>SIZE_MAX/cols) return false;
        const size_t rows=b->len;
        if(validate_buffer(ctx,w,rows*cols,"l1 w") || validate_buffer(ctx,b,rows,"l1 b") ||
           validate_buffer(ctx,sw,rows*cols,"l1 slow w") || validate_buffer(ctx,sb,rows,"l1 slow b") ||
           validate_buffer(ctx,gw,rows*cols,"l1 gw") || validate_buffer(ctx,gb,rows,"l1 gb"))return false;
        out={w->ptr,b->ptr,sw->ptr,sb->ptr,gw->ptr,gb->ptr,rows};return true;
    };
    CenterAffineGroup a{},f{};
    if(!validate(w,b,sw,sb,gw,gb,a))return -1;
    if(fw && !validate(fw,fb,fsw,fsb,fgw,fgb,f))return -1;
    center_l1_groups<<<static_cast<unsigned>(a.rows+f.rows),256,0,ctx->stream>>>(a,f,c->ptr,cols,before!=0);
    return check_kernel_launch("fused L1 residual/shared centering");
}

extern "C" int bulletou_experiment_center_affine(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* w, BulletOuCudaCppF32Buffer* b,
    BulletOuCudaCppF32Buffer* sw, BulletOuCudaCppF32Buffer* sb,
    BulletOuCudaCppF32Buffer* gw, BulletOuCudaCppF32Buffer* gb,
    BulletOuCudaCppF32Buffer* c, size_t rows, size_t cols, int before) {
    if(rows==0 || cols==0 || cols>256 || rows>65536 || rows>SIZE_MAX/cols ||
       validate_buffer(ctx,w,rows*cols,"center w")!=0 || validate_buffer(ctx,b,rows,"center b")!=0 ||
       validate_buffer(ctx,sw,rows*cols,"center slow w")!=0 || validate_buffer(ctx,sb,rows,"center slow b")!=0 ||
       validate_buffer(ctx,gw,rows*cols,"center gw")!=0 || validate_buffer(ctx,gb,rows,"center gb")!=0 ||
       validate_buffer(ctx,c,cols,"center c")!=0) return -1;
    experiment_center_affine_kernel<<<static_cast<unsigned>(rows),256,0,ctx->stream>>>(
        w->ptr,b->ptr,sw->ptr,sb->ptr,gw->ptr,gb->ptr,c->ptr,cols,before!=0,rows,cols);
    return check_kernel_launch("experimental output centering");
}

extern "C" int bulletou_center_affine_layout(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* w, BulletOuCudaCppF32Buffer* b,
    BulletOuCudaCppF32Buffer* sw, BulletOuCudaCppF32Buffer* sb,
    BulletOuCudaCppF32Buffer* gw, BulletOuCudaCppF32Buffer* gb,
    BulletOuCudaCppF32Buffer* c, size_t rows, size_t cols, int before, int column_major) {
    if(rows==0 || cols==0 || cols>65536 || rows>65536 || rows>SIZE_MAX/cols ||
       validate_buffer(ctx,w,rows*cols,"center w")!=0 || validate_buffer(ctx,b,rows,"center b")!=0 ||
       validate_buffer(ctx,sw,rows*cols,"center slow w")!=0 || validate_buffer(ctx,sb,rows,"center slow b")!=0 ||
       validate_buffer(ctx,gw,rows*cols,"center gw")!=0 || validate_buffer(ctx,gb,rows,"center gb")!=0 ||
       validate_buffer(ctx,c,cols,"center c")!=0) return -1;
    experiment_center_affine_kernel<<<static_cast<unsigned>(rows),256,0,ctx->stream>>>(
        w->ptr,b->ptr,sw->ptr,sb->ptr,gw->ptr,gb->ptr,c->ptr,cols,before!=0,rows,cols,column_major!=0);
    return check_kernel_launch("L1 centered optimizer coordinates");
}

__global__ void center_scale_kernel(const float* src,float* dst,size_t n,float scale) {
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n) dst[i]=src[i]*scale;
}
extern "C" int bulletou_center_scale(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* src,BulletOuCudaCppF32Buffer* dst,size_t n,float scale) {
    if(n==0 || !std::isfinite(scale) || validate_buffer(ctx,src,n,"center src")!=0 ||
       validate_buffer(ctx,dst,n,"center dst")!=0) return -1;
    center_scale_kernel<<<(n+255)/256,256,0,ctx->stream>>>(src->ptr,dst->ptr,n,scale);
    return check_kernel_launch("center scale/copy");
}

extern "C" int bulletou_experiment_column_mean(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* input, BulletOuCudaCppF32Buffer* scratch, size_t rows, size_t cols) {
    if (rows == 0 || cols == 0 || cols > 65536 || rows > SIZE_MAX / cols ||
        validate_buffer(ctx,input,rows*cols,"centering input") != 0 ||
        validate_buffer(ctx,scratch,32*cols,"centering scratch") != 0) return -1;
    center_mean_tiled<<<dim3((cols+31)/32,32),dim3(32,8),0,ctx->stream>>>(input->ptr,scratch->ptr,rows,cols);
    if (check_kernel_launch("centering partial") != 0) return -1;
    experiment_mean_finish<<<(cols+255)/256,256,0,ctx->stream>>>(scratch->ptr,rows,cols);
    return check_kernel_launch("centering finish");
}

// Retained for numerical/performance regression tests, not a training switch.
extern "C" int bulletou_center_mean_reference(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* input,BulletOuCudaCppF32Buffer* scratch,size_t rows,size_t cols) {
    if(!rows || !cols || cols>65536 || rows>SIZE_MAX/cols ||
       validate_buffer(ctx,input,rows*cols,"reference input")!=0 ||
       validate_buffer(ctx,scratch,32*cols,"reference scratch")!=0) return -1;
    experiment_mean_partial<<<dim3((cols+255)/256,32),256,0,ctx->stream>>>(input->ptr,scratch->ptr,rows,cols);
    if(check_kernel_launch("reference partial")!=0)return -1;
    experiment_mean_finish<<<(cols+255)/256,256,0,ctx->stream>>>(scratch->ptr,rows,cols);
    return check_kernel_launch("reference finish");
}

__global__ void bucket_center_partial(const float* x,const int* buckets,float* scratch,size_t n,size_t d,size_t stacks) {
    const size_t c=threadIdx.x, b=blockIdx.x, part=blockIdx.y;
    if(c>d) return;
    float s=0;
    for(size_t i=part;i<n;i+=32) if(buckets[i]==b) s+=c==d?1.0f:x[i*d+c];
    scratch[part*stacks*(d+1)+b*(d+1)+c]=s;
}
__global__ void bucket_center_finish(float* scratch,size_t n,size_t width) {
    const size_t c=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(c>=width)return;
    float s=0;for(size_t p=0;p<32;++p)s+=scratch[p*width+c];
    scratch[c]=s/n;
}
__global__ void bucket_center_normalize(const float* sums,float* centers,size_t d,size_t stacks) {
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=stacks*(d+1))return;
    float count=sums[(i/(d+1))*(d+1)+d];
    centers[i]=count>0?sums[i]/count:0;
}
extern "C" int bulletou_experiment_bucket_mean(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* input,BulletOuCudaCppI32Buffer* buckets,BulletOuCudaCppF32Buffer* scratch,
    size_t n,size_t d,size_t stacks) {
    if(!n || !d || d>256 || !stacks || stacks>65536 ||
       validate_buffer(ctx,input,n*d,"bucket mean x")!=0 || validate_i32_buffer(ctx,buckets,n,"bucket mean ids")!=0 ||
       validate_buffer(ctx,scratch,32*stacks*(d+1),"bucket mean scratch")!=0)return -1;
    bucket_center_partial<<<dim3(stacks,32),d+1,0,ctx->stream>>>(input->ptr,buckets->ptr,scratch->ptr,n,d,stacks);
    if(check_kernel_launch("bucket center partial")!=0)return -1;
    size_t width=stacks*(d+1);
    bucket_center_finish<<<(width+255)/256,256,0,ctx->stream>>>(scratch->ptr,n,width);
    return check_kernel_launch("bucket center finish");
}
extern "C" int bulletou_experiment_bucket_centers(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* sums,BulletOuCudaCppF32Buffer* centers,size_t d,size_t stacks) {
    const size_t width=stacks*(d+1);
    if(validate_buffer(ctx,sums,width,"bucket sums")!=0 || validate_buffer(ctx,centers,width,"bucket centers")!=0)return -1;
    bucket_center_normalize<<<(width+255)/256,256,0,ctx->stream>>>(sums->ptr,centers->ptr,d,stacks);
    return check_kernel_launch("bucket center normalize");
}
extern "C" int bulletou_experiment_center_affine_bucket(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* w,BulletOuCudaCppF32Buffer* b,BulletOuCudaCppF32Buffer* sw,BulletOuCudaCppF32Buffer* sb,
    BulletOuCudaCppF32Buffer* gw,BulletOuCudaCppF32Buffer* gb,BulletOuCudaCppF32Buffer* c,
    size_t rows,size_t cols,size_t group_rows,int before) {
    if(!rows || !cols || cols>256 || !group_rows || rows%group_rows ||
       validate_buffer(ctx,w,rows*cols,"bucket w")!=0 || validate_buffer(ctx,b,rows,"bucket b")!=0 ||
       validate_buffer(ctx,sw,rows*cols,"bucket sw")!=0 || validate_buffer(ctx,sb,rows,"bucket sb")!=0 ||
       validate_buffer(ctx,gw,rows*cols,"bucket gw")!=0 || validate_buffer(ctx,gb,rows,"bucket gb")!=0 ||
       validate_buffer(ctx,c,(rows/group_rows)*(cols+1),"bucket c")!=0)return -1;
    experiment_center_affine_kernel<<<rows,256,0,ctx->stream>>>(w->ptr,b->ptr,sw->ptr,sb->ptr,gw->ptr,gb->ptr,c->ptr,cols,before!=0,group_rows,cols+1);
    return check_kernel_launch("bucket affine center");
}

extern "C" int bulletou_experiment_mean_penalty_test(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppF32Buffer* z, BulletOuCudaCppI32Buffer* buckets, BulletOuCudaCppF32Buffer* weights, BulletOuCudaCppF32Buffer* grad,
    size_t batch, size_t hidden, size_t stride, size_t stacks, float strength) {
    if (batch == 0 || hidden == 0 || stride < hidden || stacks == 0 || stacks > 256 ||
        validate_buffer(ctx,z,batch*stride,"mean penalty z") != 0 ||
        validate_buffer(ctx,weights,batch,"mean penalty weights") != 0 ||
        validate_buffer(ctx,grad,batch*stride,"mean penalty grad") != 0 ||
        validate_i32_buffer(ctx,buckets,batch,"mean penalty buckets") != 0) return -1;
    experiment_l1_mean_penalty<<<stacks*hidden,256,0,ctx->stream>>>(z->ptr,buckets->ptr,weights->ptr,grad->ptr,batch,hidden,stride,strength);
    return check_kernel_launch("mean penalty test");
}

extern "C" int bulletou_cuda_cpp_ranger_update_host(
    int device,
    size_t len,
    float gradient_factor,
    float learning_rate,
    float step_size,
    int use_denom,
    float decay,
    float beta1,
    float beta2,
    float epsilon,
    float min_weight,
    float max_weight,
    int do_lookahead,
    float lookahead_alpha,
    int clip_after_lookahead,
    float* gradients,
    float* weights,
    float* momentum,
    float* velocity,
    float* slow_params) {
    if (validate_host_ptr(gradients, len, "gradients") != 0 || validate_host_ptr(weights, len, "weights") != 0 ||
        validate_host_ptr(momentum, len, "momentum") != 0 || validate_host_ptr(velocity, len, "velocity") != 0 ||
        validate_host_ptr(slow_params, len, "slow_params") != 0) {
        return -1;
    }

    cudaError_t status = cudaSetDevice(device);
    if (status != cudaSuccess) {
        return fail("cudaSetDevice", status);
    }

    DeviceFloats dgrad;
    DeviceFloats dw;
    DeviceFloats dm;
    DeviceFloats dv;
    DeviceFloats dslow;
    if (dgrad.allocate(len, "cudaMalloc gradients") != 0 || dw.allocate(len, "cudaMalloc weights") != 0 ||
        dm.allocate(len, "cudaMalloc momentum") != 0 || dv.allocate(len, "cudaMalloc velocity") != 0 ||
        dslow.allocate(len, "cudaMalloc slow_params") != 0) {
        return -1;
    }

    if (copy_h2d(dgrad.ptr, gradients, len, "cudaMemcpy gradients H2D") != 0 ||
        copy_h2d(dw.ptr, weights, len, "cudaMemcpy weights H2D") != 0 ||
        copy_h2d(dm.ptr, momentum, len, "cudaMemcpy momentum H2D") != 0 ||
        copy_h2d(dv.ptr, velocity, len, "cudaMemcpy velocity H2D") != 0 ||
        copy_h2d(dslow.ptr, slow_params, len, "cudaMemcpy slow_params H2D") != 0) {
        return -1;
    }

    if (len != 0) {
        int threads = 256;
        int blocks = static_cast<int>((len + threads - 1) / threads);
        radam_update_reset_gradients_kernel<<<blocks, threads>>>(
            dgrad.ptr,
            dw.ptr,
            dm.ptr,
            dv.ptr,
            len,
            gradient_factor,
            learning_rate,
            step_size,
            use_denom,
            decay,
            beta1,
            beta2,
            epsilon,
            min_weight,
            max_weight);
        if (sync_after_kernel("radam_update_reset_gradients_kernel launch", "radam_update_reset_gradients_kernel sync") != 0) {
            return -1;
        }

        if (do_lookahead != 0) {
            const float lookahead_min = clip_after_lookahead ? min_weight : -FLT_MAX;
            const float lookahead_max = clip_after_lookahead ? max_weight : FLT_MAX;
            ranger_lookahead_kernel<<<blocks, threads>>>(
                dw.ptr, dslow.ptr, len, lookahead_alpha, lookahead_min, lookahead_max);
            if (sync_after_kernel("ranger_lookahead_kernel launch", "ranger_lookahead_kernel sync") != 0) {
                return -1;
            }
        }
    }

    if (copy_d2h(gradients, dgrad.ptr, len, "cudaMemcpy gradients D2H") != 0 ||
        copy_d2h(weights, dw.ptr, len, "cudaMemcpy weights D2H") != 0 ||
        copy_d2h(momentum, dm.ptr, len, "cudaMemcpy momentum D2H") != 0 ||
        copy_d2h(velocity, dv.ptr, len, "cudaMemcpy velocity D2H") != 0 ||
        copy_d2h(slow_params, dslow.ptr, len, "cudaMemcpy slow_params D2H") != 0) {
        return -1;
    }

    return ok();
}

// Exact FT8 inference for validation. Weights are already rounded/clamped on
// the host by the same export code used by CPU integer validation.
__global__ void sfnn_ft8_exact_validation_ft(const int* stm, const int* nstm,
    const int* weights, const int* bias, int* output, int* saturation, size_t batch, size_t active,
    size_t inputs, size_t ft) {
    const size_t id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= batch * ft) return;
    const size_t sample = id / ft, channel = id % ft, pairwise = ft / 2;
    const size_t view = channel / pairwise, pair = channel % pairwise;
    const int* indices = view ? nstm : stm;
    int a = bias[pair] * 2, b = bias[pair + pairwise] * 2;
    for (size_t j = 0; j < active; ++j) {
        const int row = indices[sample * active + j];
        if (row >= 0 && static_cast<size_t>(row) < inputs) {
            const size_t at = static_cast<size_t>(row) * ft + pair;
            a += weights[at] * 2; b += weights[at + pairwise] * 2;
        }
    }
    a = static_cast<int>(static_cast<short>(a));
    b = static_cast<int>(static_cast<short>(b));
    if (saturation) saturation[id] = (a >= 254 ? 1 : 0) | (b >= 254 ? 2 : 0);
    a = max(0, min(254, a));
    b = max(0, min(254, b));
    output[id] = (a * b) >> 9;
}
__global__ void sfnn_ft8_exact_validation_ft_saturation(const int* flags, int* counts,
    size_t batch, size_t ft) {
    const size_t pair = blockIdx.x, half = ft / 2;
    __shared__ int first[256], second[256];
    int a = 0, b = 0;
    for (size_t sample = threadIdx.x; sample < batch; sample += blockDim.x) {
        const int x = flags[sample * ft + pair];
        const int y = flags[sample * ft + half + pair];
        a += (x & 1) + (y & 1);
        b += ((x >> 1) & 1) + ((y >> 1) & 1);
    }
    first[threadIdx.x] = a; second[threadIdx.x] = b;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride; stride >>= 1) {
        if (threadIdx.x < stride) { first[threadIdx.x] += first[threadIdx.x + stride]; second[threadIdx.x] += second[threadIdx.x + stride]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { counts[pair] = first[0]; counts[pair + half] = second[0]; }
}
__global__ void sfnn_ft8_exact_validation_l1(const int* ft_in, const int* buckets,
    const int* weights, const int* bias, int* output, size_t batch, size_t ft,
    size_t hidden, size_t pad, size_t stacks, int skip) {
    const size_t nout = hidden + static_cast<size_t>(skip);
    const unsigned lane = threadIdx.x & 31u;
    const size_t id = static_cast<size_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (id >= batch * nout) return;
    const size_t sample = id / nout, unit = id % nout;
    const int b = buckets[sample];
    if (b < 0 || static_cast<size_t>(b) >= stacks) { if (lane == 0) output[id] = 0; return; }
    const size_t row = (static_cast<size_t>(b) * nout + unit) * pad;
    unsigned int sum = 0;
    for (size_t j = lane; j < ft; j += 32)
        sum += static_cast<unsigned int>(ft_in[sample * ft + j] * weights[row + j]);
    for (unsigned offset = 16; offset; offset >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0) output[id] = static_cast<int>(sum + static_cast<unsigned int>(bias[static_cast<size_t>(b) * nout + unit]));
}
__global__ void sfnn_ft8_exact_validation_l2(const int* l1, const int* buckets,
    const int* weights, const int* bias, int* output, size_t batch,
    size_t hidden, size_t l2, size_t pad, size_t stacks, int skip) {
    const size_t id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= batch * l2) return;
    const size_t sample = id / l2, unit = id % l2, nout = hidden + static_cast<size_t>(skip);
    const int b = buckets[sample];
    if (b < 0 || static_cast<size_t>(b) >= stacks) { output[id] = 0; return; }
    const size_t row = (static_cast<size_t>(b) * l2 + unit) * pad;
    unsigned int sum = static_cast<unsigned int>(bias[static_cast<size_t>(b) * l2 + unit]);
    for (size_t j = 0; j < hidden; ++j) {
        const int x = l1[sample * nout + j];
        const long long square = (static_cast<long long>(x) * x) >> 19;
        const int sq = static_cast<int>(min(127LL, square));
        const int relu = max(0, min(127, x >> 6));
        sum += static_cast<unsigned int>(sq * weights[row + j]);
        sum += static_cast<unsigned int>(relu * weights[row + hidden + j]);
    }
    output[id] = max(0, min(127, static_cast<int>(sum) >> 6));
}
__global__ void sfnn_ft8_exact_validation_l3(const int* l1, const int* l2in, const int* buckets,
    const int* weights, const int* bias, int* output, size_t batch, size_t hidden,
    size_t l2, size_t pad, size_t stacks, int skip) {
    const size_t sample = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (sample >= batch) return;
    const int b = buckets[sample];
    if (b < 0 || static_cast<size_t>(b) >= stacks) { output[sample] = 0; return; }
    unsigned int sum = static_cast<unsigned int>(bias[b]);
    for (size_t j = 0; j < l2; ++j)
        sum += static_cast<unsigned int>(l2in[sample * l2 + j] * weights[static_cast<size_t>(b) * pad + j]);
    if (skip) sum += static_cast<unsigned int>(l1[sample * (hidden + 1) + hidden]);
    output[sample] = static_cast<int>(sum);
}
// Per-bucket position counts and upper-clamp hits. Skip output is excluded.
__global__ void sfnn_ft8_exact_validation_dense_saturation(const int* l1, const int* l2out,
    const int* buckets, int* counts, size_t batch, size_t hidden, size_t l2, size_t stacks, int skip) {
    const size_t p = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= batch) return;
    const int b = buckets[p];
    if (b < 0 || static_cast<size_t>(b) >= stacks) return;
    int* row = counts + static_cast<size_t>(b) * (1 + 2 * hidden + l2);
    atomicAdd(row, 1);
    for (size_t u = 0; u < hidden; ++u) {
        const int x = l1[p * (hidden + static_cast<size_t>(skip)) + u];
        if ((x >> 6) >= 127) atomicAdd(row + 1 + u, 1);
        if ((static_cast<long long>(x) * x >> 19) >= 127) atomicAdd(row + 1 + hidden + u, 1);
    }
    for (size_t u = 0; u < l2; ++u)
        if (l2out[p * l2 + u] >= 127) atomicAdd(row + 1 + 2 * hidden + u, 1);
}
extern "C" int bulletou_sfnn_ft8_exact_validation(BulletOuCudaCppContext* ctx,
    BulletOuCudaCppI32Buffer* stm, BulletOuCudaCppI32Buffer* nstm, BulletOuCudaCppI32Buffer* buckets,
    BulletOuCudaCppI32Buffer* l0w, BulletOuCudaCppI32Buffer* l0b,
    BulletOuCudaCppI32Buffer* l1w, BulletOuCudaCppI32Buffer* l1b,
    BulletOuCudaCppI32Buffer* l2w, BulletOuCudaCppI32Buffer* l2b,
    BulletOuCudaCppI32Buffer* l3w, BulletOuCudaCppI32Buffer* l3b,
    BulletOuCudaCppI32Buffer* ft_out, BulletOuCudaCppI32Buffer* l1_out,
    BulletOuCudaCppI32Buffer* l2_out, BulletOuCudaCppI32Buffer* raw_out,
    BulletOuCudaCppI32Buffer* saturation, BulletOuCudaCppI32Buffer* saturation_counts,
    BulletOuCudaCppI32Buffer* dense_counts,
    size_t batch, size_t active, size_t inputs, size_t ft, size_t hidden, size_t l2,
    size_t stacks, size_t l1pad, size_t l2pad, size_t l3pad, int skip) {
    if (!ctx || !batch || !ft || ft % 2 || !hidden || !l2 || !stacks || (skip != 0 && skip != 1))
        return fail_message("invalid FT8 exact validation shape");
    const size_t out = hidden + static_cast<size_t>(skip);
    if ((saturation == nullptr) != (saturation_counts == nullptr) ||
        (saturation == nullptr) != (dense_counts == nullptr)) return fail_message("incomplete FT8 saturation buffers");
    if ((saturation && (validate_i32_buffer(ctx,saturation,batch*ft,"FT8 saturation flags") ||
                        validate_i32_buffer(ctx,saturation_counts,ft,"FT8 saturation counts") ||
                        validate_i32_buffer(ctx,dense_counts,stacks*(1+2*hidden+l2),"FT8 dense saturation counts"))) ||
        validate_i32_buffer(ctx,stm,batch*active,"FT8 validation stm") ||
        validate_i32_buffer(ctx,nstm,batch*active,"FT8 validation nstm") ||
        validate_i32_buffer(ctx,buckets,batch,"FT8 validation buckets") ||
        validate_i32_buffer(ctx,l0w,inputs*ft,"FT8 validation l0w") ||
        validate_i32_buffer(ctx,l0b,ft,"FT8 validation l0b") ||
        validate_i32_buffer(ctx,l1w,stacks*out*l1pad,"FT8 validation l1w") ||
        validate_i32_buffer(ctx,l1b,stacks*out,"FT8 validation l1b") ||
        validate_i32_buffer(ctx,l2w,stacks*l2*l2pad,"FT8 validation l2w") ||
        validate_i32_buffer(ctx,l2b,stacks*l2,"FT8 validation l2b") ||
        validate_i32_buffer(ctx,l3w,stacks*l3pad,"FT8 validation l3w") ||
        validate_i32_buffer(ctx,l3b,stacks,"FT8 validation l3b") ||
        validate_i32_buffer(ctx,ft_out,batch*ft,"FT8 validation FT output") ||
        validate_i32_buffer(ctx,l1_out,batch*out,"FT8 validation L1 output") ||
        validate_i32_buffer(ctx,l2_out,batch*l2,"FT8 validation L2 output") ||
        validate_i32_buffer(ctx,raw_out,batch,"FT8 validation output") || set_context_device(ctx)) return -1;
    int blocks = 0; constexpr int threads = 256;
    if (block_count_1d(batch*ft,threads,&blocks,"FT8 validation FT")) return -1;
    sfnn_ft8_exact_validation_ft<<<blocks,threads,0,ctx->stream>>>(stm->ptr,nstm->ptr,l0w->ptr,l0b->ptr,ft_out->ptr,saturation ? saturation->ptr : nullptr,batch,active,inputs,ft);
    if (check_kernel_launch("FT8 validation FT")) return -1;
    if (saturation) {
        sfnn_ft8_exact_validation_ft_saturation<<<ft / 2,threads,0,ctx->stream>>>(saturation->ptr,saturation_counts->ptr,batch,ft);
        if (check_kernel_launch("FT8 validation saturation")) return -1;
    }
    if (block_count_1d(batch*out*32,threads,&blocks,"FT8 validation L1")) return -1;
    sfnn_ft8_exact_validation_l1<<<blocks,threads,0,ctx->stream>>>(ft_out->ptr,buckets->ptr,l1w->ptr,l1b->ptr,l1_out->ptr,batch,ft,hidden,l1pad,stacks,skip);
    if (check_kernel_launch("FT8 validation L1")) return -1;
    if (block_count_1d(batch*l2,threads,&blocks,"FT8 validation L2")) return -1;
    sfnn_ft8_exact_validation_l2<<<blocks,threads,0,ctx->stream>>>(l1_out->ptr,buckets->ptr,l2w->ptr,l2b->ptr,l2_out->ptr,batch,hidden,l2,l2pad,stacks,skip);
    if (check_kernel_launch("FT8 validation L2")) return -1;
    if (dense_counts) {
        if (cudaMemsetAsync(dense_counts->ptr, 0, stacks*(1+2*hidden+l2)*sizeof(int), ctx->stream) != cudaSuccess)
            return fail_message("FT8 dense saturation reset failed");
        if (block_count_1d(batch,threads,&blocks,"FT8 dense saturation")) return -1;
        sfnn_ft8_exact_validation_dense_saturation<<<blocks,threads,0,ctx->stream>>>(l1_out->ptr,l2_out->ptr,buckets->ptr,dense_counts->ptr,batch,hidden,l2,stacks,skip);
        if (check_kernel_launch("FT8 dense saturation")) return -1;
    }
    if (block_count_1d(batch,threads,&blocks,"FT8 validation L3")) return -1;
    sfnn_ft8_exact_validation_l3<<<blocks,threads,0,ctx->stream>>>(l1_out->ptr,l2_out->ptr,buckets->ptr,l3w->ptr,l3b->ptr,raw_out->ptr,batch,hidden,l2,l3pad,stacks,skip);
    return check_kernel_launch("FT8 validation L3");
}

#include "sfnn2_dense.cuh"
#include "sfnn2_ft.cuh"
#include "sfnn2_sampling.cuh"
#include "sfnn2_threat.cuh"
