#include <cstring>
#include "host-prefetch.cuh"
#include "span.h"
#include "claim-layout.h"

static conflux_kv_mapping * conflux_kv_for_attn(const ggml_tensor * node) {
    if (node->op!=GGML_OP_FLASH_ATTN_EXT) return nullptr;
    auto * k=node->src[1];
    auto * buf=k->view_src?k->view_src->buffer:k->buffer;
    if (!buf || !ggml_backend_buffer_is_cuda(buf)) return nullptr;
    return static_cast<ggml_backend_cuda_buffer_context *>(buf->context)->kv.get();
}

static void conflux_kv_slots(ggml_backend_buffer_t buf,int first,int live,const void * mask,bool f32,int queries,int stride) {
    if (ggml_backend_buffer_is_cuda(buf)) {
        auto & kv=static_cast<ggml_backend_cuda_buffer_context *>(buf->context)->kv;
        if (kv) {
            kv->collect();
            if (first==-2 || (first>=0 && first<kv->resident_tokens)) kv->invalidate();
            else if (first>=0) kv->discard_staging();
            if (first>=0) { kv->first_slot=first;kv->live=live; }
            if (mask) {
                if (kv->copy && kv->route!="staged" && kv->route!="lookahead" && stride>kv->resident_tokens) {

                    size_t bytes=size_t(queries)*stride*(f32?sizeof(float):sizeof(uint16_t));
                    kv->mask_storage.resize((bytes+sizeof(uint32_t)-1)/sizeof(uint32_t));
                    std::memcpy(kv->mask_storage.data(),mask,bytes);
                    kv->host_mask=kv->mask_storage.data();
                    kv->mask_f32=f32;
                } else {
                    kv->host_mask=nullptr;
                }
            }
        }
    }
}

static void conflux_stage(const conflux_kv_mapping::layer & layer,int begin,int end,size_t stride,cudaStream_t stream) {
    if (begin>=end) return;
    size_t offset=size_t(begin)*stride;
    for (auto plane:{layer.k,layer.v})
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void *>(plane.staged+offset),
                                   reinterpret_cast<void *>(plane.data+offset),size_t(end-begin)*stride,
                                   cudaMemcpyHostToDevice,stream));
}

static bool conflux_attn_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst, conflux_kv_mapping * kv) {
    if (!kv || !kv->copy) return false;
    kv->collect();
    ggml_tensor k=*dst->src[1],v=*dst->src[2];
    const int length=k.ne[1], resident=kv->resident_tokens;
    const auto it=kv->by_key.find(k.data);
    if (it==kv->by_key.end()) return false;
    const int il=it->second, bank=il%2;
    auto stream=ctx.stream();
    kv->check_pressure(il,stream);
    if (length<=resident) {
        return false;
    }
    auto & layer=kv->layers[il];
    const int live=std::min(kv->live,length);
    conflux_gpu_prefix replica;
    if (kv->replica) {
        replica.k=kv->replica+2*il*kv->replica_plane;
        replica.v=static_cast<char *>(replica.k)+kv->replica_plane;
        replica.begin=resident;
        replica.end=std::min(live,resident+kv->replica_slots);
        int first=std::max(resident,layer.replica_epoch==kv->epoch?std::min(layer.replica_end,kv->first_slot):0);
        if (first<replica.end) {
            size_t offset=size_t(first)*k.nb[1],bytes=size_t(replica.end-first)*k.nb[1];
            size_t dst_offset=size_t(first-resident)*k.nb[1];
            for (auto plane:{std::pair{replica.k,k.data},std::pair{replica.v,v.data}})
                CUDA_CHECK(cudaMemcpyAsync(static_cast<char *>(plane.first)+dst_offset,static_cast<char *>(plane.second)+offset,
                                           bytes,cudaMemcpyHostToDevice,stream));
        }
        layer.replica_epoch=kv->epoch;
        layer.replica_end=replica.end;
    }
    int local=std::max(resident,replica.end);
    int start=local;
    cudaEvent_t staged_ready=nullptr;
    if (kv->prepared[bank]==il) {
        staged_ready=kv->ready[bank];
        if (kv->host_copy_pending[bank]) CUDA_CHECK(cudaStreamWaitEvent(stream,staged_ready,0));
        start=std::max(start,kv->until[bank]);
        kv->prepared[bank]=-1;
    }
    const auto * q=dst->src[0];
    const bool compute=kv->route!="staged" && kv->route!="lookahead";
    int until=std::min(kv->first_slot,length);
    conflux_span_stats stats;
    conflux_span_completion pending;
    conflux_claim_layout layout(live,int(k.ne[2]),int(q->ne[1]));
    if (compute && live>0 && kv->host_mask && dst->src[3] && q->ne[3]==1 && q->ne[0]==128) {
        if (!kv->execution) kv->execution=conflux_make_workers();
        conflux_span op{static_cast<const float *>(q->data),k.data,v.data,dst->src[3]->data,kv->host_mask,
                        static_cast<float *>(dst->data),int(q->ne[1]),int(q->ne[2]),int(k.ne[2]),live,
                        int(q->nb[1]/4),int(q->nb[2]/4),int(k.nb[1]/2),int(dst->src[3]->nb[1]/2),kv->mask_f32};
        int tasks=(live+63)/64*op.groups;
        int fixed=kv->route=="cpu"?0:kv->route=="gpu"?tasks:kv->route=="fixed"?std::min(tasks,local/64*op.groups):-1;
        conflux_host_prefix copy{};
        if(kv->host_prefix && op.queries==1) {
            copy.k=kv->host_prefix+il*2*kv->prefix_elements;
            copy.v=copy.k+kv->prefix_elements;
            copy.valid=layer.valid.data();copy.epoch=kv->epoch;
        }
        stats=conflux_run_spans(kv->execution.get(),op,reinterpret_cast<void *>(layer.k.staged),
                                reinterpret_cast<void *>(layer.v.staged),resident,start,fixed,stream,copy.k?&copy:nullptr,
                                staged_ready,replica,kv->route=="guided"?&pending:nullptr);

        if(pending) stats.gpu_blocks=std::clamp(kv->previous_gpu_blocks,0,tasks);
        until=std::min(until,layout.contiguous_pages(stats.gpu_blocks)*64);
    } else {
        if(staged_ready) CUDA_CHECK(cudaStreamWaitEvent(stream,staged_ready,0));
        if(replica.end>replica.begin) {
            size_t off=size_t(replica.begin)*k.nb[1], bytes=size_t(replica.end-replica.begin)*k.nb[1];
            CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void *>(layer.k.staged+off),replica.k,bytes,cudaMemcpyDeviceToDevice,stream));
            CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void *>(layer.v.staged+off),replica.v,bytes,cudaMemcpyDeviceToDevice,stream));
        }
        conflux_stage(layer,start,length,k.nb[1],stream);
        k.data=reinterpret_cast<void *>(layer.k.staged);
        v.data=reinterpret_cast<void *>(layer.v.staged);
        ggml_tensor op=*dst;
        op.src[1]=&k;
        op.src[2]=&v;
        ggml_cuda_flash_attn_ext(ctx,&op);
        stats.gpu_blocks=(live+63)/64*k.ne[2];
    }
    CUDA_CHECK(cudaEventRecord(kv->consumed[bank],stream));
    size_t prefetched=0, host_prefetched=0;
    if ((kv->route=="lookahead" || kv->route=="guided") && il+1<int(kv->layers.size())) {
        int next=(il+1)%2;
        auto & target=kv->layers[il+1];
        if (kv->guide_host && kv->host_prefix && q->ne[1]==1 && (!pending || kv->previous_gpu_blocks>=0)) {
            const int end=std::min(resident,kv->first_slot)/64;
            uint16_t * hk=kv->host_prefix+(il+1)*2*kv->prefix_elements;
            host_prefetched=conflux_prefetch_host_pages(target.valid,kv->epoch,until/64,end,k.nb[1],
                reinterpret_cast<const void *>(target.k.data),reinterpret_cast<const void *>(target.v.data),
                hk,hk+kv->prefix_elements,kv->copy);
        }
        if (until>local) {
            CUDA_CHECK(cudaStreamWaitEvent(kv->copy,kv->consumed[next],0));
            conflux_stage(target,local,until,k.nb[1],kv->copy);
            prefetched=2*size_t(until-local)*k.nb[1];
        }
        if (prefetched || host_prefetched) {
            CUDA_CHECK(cudaEventRecord(kv->ready[next],kv->copy));
            kv->prepared[next]=il+1;
            kv->until[next]=until;
            kv->host_copy_pending[next]=host_prefetched!=0;
        }
    }
    if(pending) {
        kv->pending=[=]{
            auto actual=pending();
            kv->previous_gpu_blocks=actual.gpu_blocks;
        };
    } else {
        kv->previous_gpu_blocks=stats.gpu_blocks;
    }
    return true;
}

static bool conflux_attn_dispatch(ggml_backend_cuda_context & ctx,ggml_tensor * dst) {
    auto * kv=conflux_kv_for_attn(dst);
    return conflux_attn_forward(ctx,dst,kv);
}
