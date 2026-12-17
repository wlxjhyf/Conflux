#include "span.h"
#include <math_constants.h>
#include <cuda/atomic>
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/fattn-common.cuh"

#undef FAST_FP16_AVAILABLE
#undef GGML_USE_WMMA_FATTN
#include "ggml-cuda/fattn-tile.cuh"

#include "batch-mma.cuh"
#include "prefill-module.cuh"

namespace {
constexpr int d=128, width=d+2;

__global__ void accumulate_spans(const float * data,const float2 * meta,float * state,
                                 int heads,int offset,int batch_heads,int splits) {
    int r=blockIdx.x, j=threadIdx.x;
    float * dst=state+((r/batch_heads)*heads+offset+r%batch_heads)*width;
    const float old_sum=dst[d+1],old_max=dst[d];
    float m=old_sum>0 ? old_max : -CUDART_INF_F;
    for(int i=0;i<splits;++i) if(meta[r*splits+i].y>0)
        m=fmaxf(m,meta[r*splits+i].x);
    if (!isfinite(m)) return;
    const float old_weight=old_sum>0 ? expf(old_max-m) : 0;
    float v=dst[j]*old_weight, sum=old_sum*old_weight;
    for(int i=0;i<splits;++i) {
        float2 s=meta[r*splits+i];
        if(s.y>0) {
            float w=expf(s.x-m);
            sum=fmaf(w,s.y,sum);
            v=fmaf(w,data[(r*splits+i)*d+j],v);
        }
    }
    __syncthreads();
    dst[j]=v;
    if(!j) { dst[d]=m;dst[d+1]=sum; }
}

template<bool sparse>
__global__ void finish_spans(const float * gpu,const float * cpu,float * out,
                             int heads,int ratio,conflux_cpu_coverage coverage,const unsigned * ready=nullptr,unsigned sequence=0) {
    if (ready) {
        if (!threadIdx.x) {
            cuda::atomic_ref<const unsigned,cuda::thread_scope_system> signal(*ready);
            while (signal.load(cuda::memory_order_acquire)!=sequence) {
#if __CUDA_ARCH__ >= 700
                __nanosleep(128);
#endif
            }
        }
        __syncthreads();
    }
    const int row=blockIdx.x,j=threadIdx.x;
    const float * a=gpu+row*width,*b=cpu+row*width;
    if (sparse && row/heads<coverage.first[row%heads/ratio]) {
        out[row*d+j]=a[j]/a[d+1];
        return;
    }
    float m=fmaxf(a[d+1]>0?a[d]:-CUDART_INF_F,b[d+1]>0?b[d]:-CUDART_INF_F);
    float x=a[d+1]>0?expf(a[d]-m):0.0f, y=b[d+1]>0?expf(b[d]-m):0.0f;
    out[row*d+j]=(x*a[j]+y*b[j])/(x*a[d+1]+y*b[d+1]);
}

template<int tokens,int gqa>
void run_tile(const conflux_span & op,int start,int end,int group,int groups,int splits,
              float * data,float2 * meta,cudaStream_t stream,const int * limit=nullptr) {
    const int ratio=op.heads/op.groups, heads=ratio*groups;
    constexpr int threads=ggml_cuda_fattn_tile_get_config_nvidia_fp32(d,d,tokens*gqa) & 1023;
    const char * q=reinterpret_cast<const char *>(op.q+group*ratio*op.stride_head);
    const char * k=static_cast<const char *>(op.k)+(start*op.stride_k+group*d)*sizeof(half);
    const char * v=static_cast<const char *>(op.v)+(start*op.stride_k+group*d)*sizeof(half);
    const char * mask=static_cast<const char *>(op.mask)+start*sizeof(half);
    flash_attn_tile<d,d,tokens,gqa,false><<<dim3((op.queries+tokens-1)/tokens,splits,heads/gqa),dim3(32,threads/32),0,stream>>>(
        q,k,v,mask,nullptr,limit,data,meta,1.f/sqrtf(128.f),0,1,1,1,0,
        d,init_fastdiv_values(op.queries),heads,1,op.stride_q*4,op.stride_head*4,0,
        d,end-start,groups,1,op.stride_k*2,d*2,0,op.stride_k*2,d*2,0,
        op.queries,1,1,op.stride_mask*2,0,0);
}
}

bool conflux_cuda_span_fused(const conflux_span & op,int start,int end,int group,int groups,
                             float * state,cudaStream_t stream) {
    if (op.queries>=16) {
        static thread_local prefill_module module;
        if (module.run(op,start,end,group,groups,state,stream)) return true;
    }
    static const bool use_batch_mma=std::getenv("CONFLUX_ATTN_BATCH_MMA")!=nullptr;
    if(use_batch_mma && op.queries%16==0 && (end-start)%64==0) {
        batch_mma<<<dim3(op.queries/16,groups*(op.heads/op.groups)),128,0,stream>>>(op,start,end,group,groups,state);
        return true;
    }
    return false;
}

void conflux_cuda_span_partial(const conflux_span & op,int start,int end,int group,int groups,int splits,
                               float * data,void * raw_meta,float * state,cudaStream_t stream) {
    auto * meta=static_cast<float2 *>(raw_meta);
    int ratio=op.heads/op.groups;
    if (op.queries==1 && ratio==8 && end-start>64 && (end-start)%64) {
        const int aligned=end-(end-start)%64;
        run_tile<1,8>(op,start,aligned,group,groups,splits,data,meta,stream);
        accumulate_spans<<<groups*ratio,d,0,stream>>>(data,meta,state,op.heads,group*ratio,groups*ratio,splits);
        start=aligned;
        splits=2;
    }
    if (ratio==8 && (end-start)%64==0) {
        if (op.queries==1) run_tile<1,8>(op,start,end,group,groups,splits,data,meta,stream);
        else run_tile<4,8>(op,start,end,group,groups,splits,data,meta,stream);
    } else run_tile<16,1>(op,start,end,group,groups,splits,data,meta,stream);
    accumulate_spans<<<op.queries*groups*ratio,d,0,stream>>>(data,meta,state,op.heads,group*ratio,groups*ratio,splits);
}

void conflux_cuda_finish(const float * gpu,const float * cpu,float * out,int rows,cudaStream_t stream,
                         const unsigned * ready,unsigned sequence) {
    finish_spans<false><<<rows,d,0,stream>>>(gpu,cpu,out,1,1,{},ready,sequence);
}

void conflux_cuda_finish_mapped(const conflux_span & op,const float * gpu,const float * cpu,
                                conflux_cpu_coverage coverage,cudaStream_t stream) {
    finish_spans<true><<<op.queries*op.heads,d,0,stream>>>(gpu,cpu,op.out,op.heads,op.heads/op.groups,coverage);
}

static __global__ void reserve_follow(conflux_claim_word * word,unsigned epoch,int first,int live,int ready,int groups,int * length) {
    cuda::atomic_ref<conflux_claim_word,cuda::thread_scope_system> bounds(*word);
    auto old=bounds.load(cuda::memory_order_acquire);
    int finish=first/groups*64;
    while (unsigned(old>>32)==epoch) {
        int front=old&65535u,end=(old>>16)&65535u;
        if (front!=first || end<=front) break;
        auto next=(old&~65535ull)|unsigned(end);
        if (bounds.compare_exchange_weak(old,next,cuda::memory_order_acq_rel)) {
            finish=min(live,end/groups*64);
            break;
        }
    }
    length[0]=max(0,min(ready,finish)-first/groups*64);
    length[1]=max(0,finish/64*64-ready);
    length[2]=max(0,finish-live/64*64);
}
void conflux_cuda_claim_remaining(const conflux_span & op,const conflux_span & original,int begin,int ready,int max_splits,
                    conflux_claim_word * word,unsigned epoch,int * length,float * data,void * raw_meta,float * state,cudaStream_t stream) {
    const int live=op.length,aligned=live/64*64;
    reserve_follow<<<1,1,0,stream>>>(word,epoch,begin/64*op.groups,live,ready,op.groups,length);
    auto * meta=static_cast<float2 *>(raw_meta);
    auto tile=[&](const conflux_span & kv,int from,int to,int part) {
        if (to<=from) return;
        int splits=std::clamp((to-from+127)/128,2,max_splits);
        if (part==2) run_tile<16,1>(kv,from,to,0,op.groups,splits,data,meta,stream,length+part);
        else run_tile<1,8>(kv,from,to,0,op.groups,splits,data,meta,stream,length+part);
        accumulate_spans<<<op.heads,d,0,stream>>>(data,meta,state,op.heads,0,op.heads,splits);
    };
    tile(op,begin,ready,0);
    tile(original,ready,aligned,1);
    tile(original,aligned,live,2);
}
