#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

struct ggml_cuda_ar_pipeline;

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
    const int * devices, size_t n_devices);

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * pipeline);

bool ggml_cuda_ar_allreduce(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors);
