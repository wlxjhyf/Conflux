#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

struct conflux_span {
    const float * q;
    const void * k;
    const void * v;
    const void * mask;
    const void * host_mask;
    float * out;
    int queries, heads, groups, length, stride_q, stride_head, stride_k, stride_mask;
    bool mask_f32;
};

bool conflux_cuda_span_fused(const conflux_span & op, int start, int end, int group, int groups,
                             float * state, cudaStream_t stream);
void conflux_cuda_span_partial(const conflux_span & op, int start, int end, int group, int groups,
                       int splits, float * data, void * meta, float * state, cudaStream_t stream);
void conflux_cuda_finish(const float * gpu,const float * cpu,float * out,int rows,cudaStream_t stream,
                         const unsigned * ready=nullptr,unsigned sequence=0);
struct conflux_cpu_coverage { int first[8]; };
void conflux_cuda_finish_mapped(const conflux_span & op,const float * gpu,const float * cpu,
                                conflux_cpu_coverage coverage,cudaStream_t stream);

struct conflux_span_stats {
    int gpu_blocks=0, cpu_blocks=0, cpu_batches=0;
};
using conflux_span_completion=std::function<conflux_span_stats()>;
using conflux_claim_word=unsigned long long;
void conflux_cuda_claim_remaining(const conflux_span & staged,const conflux_span & original,int begin,int ready,
                                  int max_splits,conflux_claim_word * bounds,unsigned epoch,int * lengths,
                                  float * data,void * meta,float * state,cudaStream_t stream);
struct conflux_host_prefix {
    uint16_t * k,* v;
    uint64_t * valid;
    uint64_t epoch;
};
struct conflux_gpu_prefix {
    void * k=nullptr,* v=nullptr;
    int begin=0,end=0;
};
std::shared_ptr<void> conflux_make_workers();
conflux_span_stats conflux_run_spans(void * workers,const conflux_span & op,
                void * staged_k,void * staged_v,int resident,int prefetched,
                int fixed_gpu,cudaStream_t stream,conflux_host_prefix * cache=nullptr,cudaEvent_t staged_ready=nullptr,
                conflux_gpu_prefix replica={},conflux_span_completion * completion=nullptr);
