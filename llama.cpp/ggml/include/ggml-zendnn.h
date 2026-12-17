#pragma once

#include "ggml-backend.h"
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

GGML_BACKEND_API ggml_backend_t ggml_backend_zendnn_init(void);

GGML_BACKEND_API bool ggml_backend_is_zendnn(ggml_backend_t backend);

GGML_BACKEND_API void ggml_backend_zendnn_set_n_threads(ggml_backend_t backend_zendnn, int n_threads);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_zendnn_reg(void);

#ifdef __cplusplus
}
#endif
