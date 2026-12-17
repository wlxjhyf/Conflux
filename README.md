# Conflux

Conflux is a CPU–GPU inference runtime integrated into `llama.cpp`. It divides attention and feed-forward network (FFN) operators into blocks that the CPU and GPU claim from opposite ends of a shared range. The resulting split guides asynchronous transfers of KV cache pages and FFN weights for subsequent layers.

## How Conflux fits into llama.cpp

`llama.cpp` loads the GGUF model, builds the Qwen2 graph, and runs the token generation loop. Conflux uses the [Qwen2 loader](llama.cpp/src/models/qwen2.cpp#L53) to access FFN weights and the [KV cache interface](llama.cpp/src/llama-kv-cache.cpp#L18) to track the active token range.

| Operator | Entry point in llama.cpp | Conflux runtime |
| --- | --- | --- |
| Attention | [CUDA attention dispatch](llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu#L2232-L2237) | [`conflux_attn_forward`](conflux/attn/kv-route.cuh#L47) |
| FFN | [Qwen2 graph construction](llama.cpp/src/models/qwen2.cpp#L190-L205) | [`conflux_ffn_runtime::compute`](conflux/integration/runtime.cpp#L559) |

## Double-ended claiming and data transfer

The GPU claims blocks from the front of the range. CPU workers claim blocks from the back. Each claim shrinks the unassigned range until the two ends meet.

```text
                   front              back
                     |                  |
       +-------------+------------------+-------------+
       | GPU prefix  |    unclaimed     | CPU suffix  |
       +-------------+------------------+-------------+
                     ---->          <----
```

The **computation boundary** records how much work each processor claimed. **Data placement** tracks where the corresponding weights and KV pages reside. Conflux uses the most recent boundary to guide prefetching for later layers. When the boundary shifts, either processor can reuse a local replica.

- **Attention** partitions the KV range by page and head group. Each processor computes partial outputs and softmax statistics. An online softmax reduction combines them.
- **FFN** partitions projections by output row. Up and Gate share the same row assignments. During decode, the optional [whole-Down path](conflux/integration/runtime.cpp#L405) selects one processor for the full Down projection.

## From the paper to the code

| Mechanism | Attention | FFN |
| --- | --- | --- |
| Computation and data blocks | [Pages and head groups](conflux/attn/claim-layout.h#L5-L39) · [KV placement](conflux/attn/kv-alloc.cuh#L1) | [Row blocks and weight pages](conflux/ffn/locality/projection.hpp#L452-L466) |
| Double-ended claiming | [`Queue::claim`](conflux/attn/span-workers.cpp#L126) | [`Queue::gpu`](conflux/ffn/locality/projection.hpp#L196) · [`Queue::cpu`](conflux/ffn/locality/projection.hpp#L177) |
| Boundary coordination | [Device claims](conflux/attn/span.cu#L125) · [Output reduction](conflux/attn/span.cu#L42) | [`RowOffer`](conflux/ffn/locality/row-offer.h#L3) · [`ClaimRows`](conflux/ffn/locality/native.cu#L50) |
| Feedback-guided data transfer | [Prefetch range](conflux/attn/kv-route.cuh#L107-L112) · [KV transfers](conflux/attn/kv-route.cuh#L129-L152) | [Row prediction](conflux/ffn/locality/projection.hpp#L358) · [Weight buffers](conflux/integration/runtime.cpp#L472-L493) |
| Redundant boundary replicas | [Host pages](conflux/attn/host-prefetch.cuh#L3) · [GPU pages](conflux/attn/kv-route.cuh#L63-L79) | [Resident weights](conflux/integration/runtime.cpp#L123) · [Down cache](conflux/integration/runtime.cpp#L335-L403) |

## Repository layout

```text
Conflux/
├── conflux/
│   ├── attn/            Attention scheduling, KV placement, and reduction
│   ├── ffn/locality/    Row scheduling and projection kernels for CPU and GPU
│   ├── integration/     Layer coordination and weight transfers
│   └── CMakeLists.txt   Conflux build targets
├── llama.cpp/
│   ├── src/             Model loading, Qwen2 graph, and KV cache
│   ├── ggml/            Tensor operations, x86 CPU backend, and CUDA backend
│   ├── include/         Public llama.cpp headers
│   └── examples/simple/ Single-sequence inference example
├── CMakeLists.txt
└── README.md
```

## Build

The repository includes the inference sources from [llama.cpp 47c7869](https://github.com/ggml-org/llama.cpp/tree/47c786924ad1ab7e91da2cdc72fcdb563780c2bd) with Conflux integrated. See the [upstream license](llama.cpp/LICENSE).

The build targets Linux x86-64 with a Sapphire Rapids-compatible CPU, a C++17 compiler with OpenMP, CMake 3.24 or later, and CUDA Toolkit 12.8 or later. The default CUDA architecture is `89`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-simple
```
