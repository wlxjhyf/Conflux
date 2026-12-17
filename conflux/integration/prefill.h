#pragma once
#include "ggml.h"
#include <cuda_runtime_api.h>

extern "C" void * conflux_mmq_create();
extern "C" void conflux_mmq_destroy(void *);
extern "C" size_t conflux_mmq_bytes(int k, int columns);
extern "C" void conflux_mmq_pack(const float *, void *, ggml_type, int k, int columns, cudaStream_t);
extern "C" void conflux_mmq_project(void *, const char *, const char *, const void *, float *, float *,
                                    ggml_type, int k, int rows, int columns, int pitch, cudaStream_t);
