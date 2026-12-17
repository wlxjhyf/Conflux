#include "ggml-cuda/mmvq.cu"
#include "row-offer.h"
#include <cuda/atomic>

extern "C" __attribute__((visibility("default"))) size_t locality_qbytes(int k) {
    return GGML_PAD(k, MATRIX_ROW_PADDING) / QK8_1 * sizeof(block_q8_1);
}

extern "C" __attribute__((visibility("default"))) void locality_quant(
        const float * x, void * q, int k, ggml_type type, cudaStream_t stream) {
    quantize_row_q8_1_cuda(x, nullptr, q, type, k, k, k, k,
                           GGML_PAD(k, MATRIX_ROW_PADDING), 1, 1, 1, stream);
}

extern "C" __attribute__((visibility("default"))) void locality_project(
        const void * up, const void * gate, const void * q, float * out, int k, int rows, ggml_type type, cudaStream_t stream) {
    ggml_cuda_mm_fusion_args_device fusion{};
    fusion.gate = gate;
    fusion.glu_op = GGML_GLU_OP_SWIGLU;
    const int row_blocks = k / ggml_blck_size(type);
    const int q_blocks = GGML_PAD(k, MATRIX_ROW_PADDING) / QK8_1;
    mul_mat_vec_q_switch_type(
        up, type, q, nullptr, fusion, out, k, rows, 1, row_blocks, q_blocks, rows,
        1, 1, 1, rows*row_blocks, q_blocks, rows, 1, 1, rows*row_blocks, q_blocks, rows, 0, stream);
}

static __global__ void store_tiles(const int32_t * ids, const float * dense, float * output, int rows) {
    const int tile = blockIdx.x;
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
        output[ids[tile]*rows+i] = dense[tile*rows+i];
    }
}

extern "C" __attribute__((visibility("default"))) void locality_project_tiles(
        const void * up, const void * gate, const void * q, float * dense, float * output,
        const int32_t * ids, int count, int weight_tiles, int k, int rows, ggml_type type, cudaStream_t stream) {
    if (count == 0) return;
    ggml_cuda_mm_fusion_args_device fusion{};
    fusion.gate = gate;
    fusion.glu_op = GGML_GLU_OP_SWIGLU;
    const int row_blocks = k / ggml_blck_size(type);
    const int q_blocks = GGML_PAD(k, MATRIX_ROW_PADDING) / QK8_1;

    mul_mat_vec_q_switch_type(up, type, q, ids, fusion, dense, k, rows, 1,
            row_blocks, q_blocks, rows, weight_tiles, 1, count, rows*row_blocks, 0, rows,
            1, 1, 0, 0, 0, count, stream);
    store_tiles<<<count, 32, 0, stream>>>(ids, dense, output, rows);
}

struct ClaimRows {
    RowOffer * offer;
    int * device_cut;
    int block_rows;

    __device__ bool operator()(int row) const {
        __shared__ int cut;
        if (!threadIdx.x && !threadIdx.y) {
            cuda::atomic_ref<int, cuda::thread_scope_device> selected(*device_cut);
            int value = -1;
            if (selected.compare_exchange_strong(value, -2, cuda::memory_order_acq_rel)) {
                using Flag = cuda::atomic_ref<int, cuda::thread_scope_system>;
                Flag(offer->started).store(1, cuda::memory_order_seq_cst);
                value = Flag(offer->available).load(cuda::memory_order_seq_cst);
                Flag(offer->granted).store(value, cuda::memory_order_release);
                selected.store(value, cuda::memory_order_release);
            } else {
                while (value == -2) value = selected.load(cuda::memory_order_acquire);
            }
            cut = value * block_rows;
        }
        __syncthreads();
        return row < cut;
    }
};

template <ggml_type type, bool gated, bool small_k>
static void launch_claim_rows(const void * weight, const void * gate, const void * packed, float * output, int k, int rows,
                       ClaimRows claim, cudaStream_t stream) {
    const auto & gpu = ggml_cuda_info().devices[ggml_cuda_get_device()];
    const auto dims = calc_launch_params<type>(1, rows, 1, 1, gpu.warp_size, get_device_table_id(gpu.cc),small_k);
    const auto one = init_fastdiv_values(1);
    const int stride = k / ggml_cuda_type_traits<type>::qk;
    ggml_cuda_mm_fusion_args_device fusion{};
    fusion.gate=gate;
    fusion.glu_op=GGML_GLU_OP_SWIGLU;
    mul_mat_vec_q<type, 1, gated, small_k, ClaimRows><<<dims.first,dims.second,0,stream>>>(
        weight, packed, nullptr, fusion, output, k, make_uint3(0,0,0), stride, 0, rows,
        one, 0, 0, 0, one, 0, 0, 0, 0, claim);
}

template <ggml_type type, bool gated = false>
static void claim_rows(const void * weight, const void * gate, const void * packed, float * output,
                       int k, int rows, ClaimRows claim, cudaStream_t stream) {
    const auto & gpu = ggml_cuda_info().devices[ggml_cuda_get_device()];
    const int warps = calc_nwarps(type,1,get_device_table_id(gpu.cc));
    const int per_iter = warps * gpu.warp_size * get_vdr_mmvq(type) / ggml_cuda_type_traits<type>::qi;
    if (warps > 1 && k / ggml_cuda_type_traits<type>::qk < per_iter) {
        launch_claim_rows<type,gated,true>(weight,gate,packed,output,k,rows,claim,stream);
    } else {
        launch_claim_rows<type,gated,false>(weight,gate,packed,output,k,rows,claim,stream);
    }
}

extern "C" __attribute__((visibility("default"))) void locality_claim_rows(
        const void * weight, const void * gate, const void * packed, float * output, int k, int rows, ggml_type type,
        RowOffer * offer, int * selected, int block_rows, cudaStream_t stream) {
    const ClaimRows claim{offer, selected, block_rows};
    if (gate) {
        GGML_ASSERT(type == GGML_TYPE_Q4_K);
        claim_rows<GGML_TYPE_Q4_K,true>(weight,gate,packed,output,k,rows,claim,stream);
        return;
    }
    switch (type) {
        case GGML_TYPE_Q4_K: claim_rows<GGML_TYPE_Q4_K>(weight,nullptr,packed,output,k,rows,claim,stream); break;
        case GGML_TYPE_Q6_K: claim_rows<GGML_TYPE_Q6_K>(weight,nullptr,packed,output,k,rows,claim,stream); break;
        case GGML_TYPE_Q5_0: claim_rows<GGML_TYPE_Q5_0>(weight,nullptr,packed,output,k,rows,claim,stream); break;
        case GGML_TYPE_Q8_0: claim_rows<GGML_TYPE_Q8_0>(weight,nullptr,packed,output,k,rows,claim,stream); break;
        default: GGML_ABORT("unsupported down weight");
    }
}
