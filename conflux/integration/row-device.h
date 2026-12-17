#pragma once

#include "ggml.h"

struct conflux_row_ops {
    ggml_custom1_op_t host;
    void (*device)(ggml_tensor *, const ggml_tensor *, void *, void *);
};

using conflux_register_rows = void (*)(const conflux_row_ops *);
