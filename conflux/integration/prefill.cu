#include "prefill.h"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/quantize.cuh"

extern "C" void * conflux_mmq_create() {
    return new ggml_backend_cuda_context(ggml_cuda_get_device());
}

extern "C" void conflux_mmq_destroy(void * ctx) {
    delete static_cast<ggml_backend_cuda_context *>(ctx);
}

extern "C" size_t conflux_mmq_bytes(int k, int columns) {

    return size_t(columns) * GGML_PAD(k, MATRIX_ROW_PADDING) / QK8_1 * sizeof(block_q8_1)
        + size_t(columns) * sizeof(block_q8_1_mmq);
}

extern "C" void conflux_mmq_pack(const float * x, void * q, ggml_type type, int k, int n, cudaStream_t stream) {
    quantize_mmq_q8_1_cuda(x, nullptr, q, type, k, k, int64_t(k)*n, int64_t(k)*n,
                            GGML_PAD(k, MATRIX_ROW_PADDING), n, 1, 1, stream);
}

static void project(ggml_backend_cuda_context & ctx, const char * w, const int * q, float * y,
                    ggml_type type, int k, int rows, int n, int pitch, bool whole_k, cudaStream_t stream) {

    ggml_cuda_pool_alloc<char> guarded(ctx.pool());
    if (k % MATRIX_ROW_PADDING) {
        const size_t bytes = rows * ggml_row_size(type, k);
        const size_t tail = ggml_row_size(type, GGML_PAD(k, MATRIX_ROW_PADDING) - k);
        guarded.alloc(bytes + tail);
        CUDA_CHECK(cudaMemcpyAsync(guarded.ptr, w, bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(guarded.ptr + bytes, 0, tail, stream));
        w = guarded.ptr;
    }
    const int stride = k / ggml_blck_size(type);
    const int qstride = n * GGML_PAD(k, MATRIX_ROW_PADDING) / QK8_1 * sizeof(block_q8_1) / sizeof(int);
    const mmq_args args = {w, type, q, nullptr, nullptr, y, k, rows, n, stride, n, pitch,
                           1, 1, rows*stride, qstride, n*pitch, 1, 1, rows*stride, qstride, n*pitch, n, whole_k};
    switch (type) {
        case GGML_TYPE_Q4_K: return mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, args, stream);
        case GGML_TYPE_Q6_K: return mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, args, stream);
        case GGML_TYPE_Q8_0: return mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, args, stream);
        case GGML_TYPE_Q5_0: return mul_mat_q_case<GGML_TYPE_Q5_0>(ctx, args, stream);
        default: GGML_ABORT("unsupported Conflux MMQ weight");
    }
}

static __global__ void swiglu(float * y, const float * gate, int rows, int pitch) {
    const int row = blockIdx.x*blockDim.x + threadIdx.x;
    if (row < rows) {
        const float g = gate[blockIdx.y*rows + row];
        y[blockIdx.y*pitch + row] *= g / (1.0f + expf(-g));
    }
}

extern "C" void conflux_mmq_project(void * state, const char * up, const char * gate, const void * packed,
                                    float * y, float * tmp, ggml_type type, int k, int rows, int n,
                                    int pitch, cudaStream_t stream) {
    auto & ctx = *static_cast<ggml_backend_cuda_context *>(state);
    const int * q = static_cast<const int *>(packed);
    project(ctx, up, q, y, type, k, rows, n, pitch, gate != nullptr, stream);
    if (gate) {
        project(ctx, gate, q, tmp, type, k, rows, n, rows, true, stream);
        swiglu<<<dim3((rows+255)/256, n), 256, 0, stream>>>(y, tmp, rows, pitch);
    }
    CUDA_CHECK(cudaGetLastError());
}
