#pragma once

#include "row-device.h"
#include <memory>

struct conflux_ffn_runtime;
struct conflux_weights {
    const ggml_tensor * up;
    const ggml_tensor * gate;
    const ggml_tensor * down;
};

std::shared_ptr<conflux_ffn_runtime> conflux_ffn_open(const conflux_weights * layers, int count, const char * mode);
void * conflux_ffn_layer(conflux_ffn_runtime * state, int layer);
void conflux_ffn_compute(ggml_tensor * dst, const ggml_tensor * src, int ith, int nth, void * state);

bool conflux_ffn_uses_rows(const conflux_ffn_runtime * state);
const conflux_row_ops * conflux_ffn_row_ops();
