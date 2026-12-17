#include "common.cuh"
#include "ggml.h"

struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;
    int64_t slot_stride;
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);
