#include "span.h"
#include "claim-layout.h"
#include "ggml-cpu/simd-gemm.h"
#include "ggml-cpu/vec.h"
#include <immintrin.h>
#include <omp.h>
#include <sched.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

namespace {
constexpr int dim=128, page=64, width=dim+2;
void checked(cudaError_t status) {
    if (status!=cudaSuccess) {
        std::fprintf(stderr,"Conflux Attention: %s\n",cudaGetErrorString(status));
        std::abort();
    }
}
class Buffer {
    void * ptr=nullptr;
    size_t allocated=0;
    bool host;
    void * alias=nullptr;
public:
    explicit Buffer(bool host=false):host(host){}
    ~Buffer(){ if(ptr) { if(host) cudaFreeHost(ptr); else cudaFree(ptr); } }
    void reserve(size_t bytes) {
        if (bytes<=allocated) return;
        if(ptr) { if(host) checked(cudaFreeHost(ptr)); else checked(cudaFree(ptr)); }
        alias=nullptr;
        if(host) checked(cudaMallocHost(&ptr,bytes)); else checked(cudaMalloc(&ptr,bytes));
        allocated=bytes;
    }
    template<class T=float> T * get() {return static_cast<T *>(ptr);}
    float * mapped() {
        if(!alias) checked(cudaHostGetDevicePointer(&alias,ptr,0));
        return static_cast<float *>(alias);
    }
};
float dot(const float * q,const uint16_t * k) {
    __m512 v=_mm512_setzero_ps();
    for(int c=0;c<dim;c+=16) {
        auto x=_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(k+c)));
        v=_mm512_fmadd_ps(x,_mm512_loadu_ps(q+c),v);
    }
    return _mm512_reduce_add_ps(v)*0.08838834765f;
}

#include "cpu-prefill.h"

void cpu_rows(const conflux_span & op,const float * query,const uint16_t * k,const uint16_t * v,
              float * state,int pos,int count,int group,int groups,int kstride,int first_query,int nth) {
    const int ratio=op.heads/op.groups, h0=group*ratio, nh=groups*ratio;
    static const bool use_tile=std::getenv("CONFLUX_ATTN_CPU_TILE")!=nullptr;
    if(use_tile && ratio==8 && op.queries-first_query>=8) {
        cpu_tile_rows(op,query,k,v,state,pos,count,group,groups,kstride,first_query,nth);
        return;
    }
    #pragma omp parallel for num_threads(nth) schedule(static)
    for(int r=first_query*nh;r<op.queries*nh;++r) {
        const int iq=r/nh,h=h0+r%nh,g=(h-h0)/ratio;
        float * out=state+(iq*op.heads+h)*width;
        const float * q=query+(iq*op.heads+h)*dim;
        for(int base=0;base<count;base+=page) {
            int part=std::min(page,count-base);
            float scores[page];
            float m=out[dim+1]>0?out[dim]:-INFINITY;
            for(int t=0;t<part;++t) {
                const int idx=iq*op.stride_mask+pos+base+t;
                const float mask=op.mask_f32?static_cast<const float *>(op.host_mask)[idx]:
                                             _cvtsh_ss(static_cast<const uint16_t *>(op.host_mask)[idx]);
                scores[t]=std::isfinite(mask)?dot(q,k+(base+t)*kstride+g*dim)+mask:-INFINITY;
                m=std::max(m,scores[t]);
            }
            if (!std::isfinite(m)) continue;
            const float scale=out[dim+1]>0?std::exp(out[dim]-m):0;
            float sum=out[dim+1]*scale;
            const auto mx=_mm512_set1_ps(m);
            auto mass=_mm512_setzero_ps();
            for(int t=0;t<part;t+=16) {
                __mmask16 valid=(1u<<std::min(16,part-t))-1;
                auto s=_mm512_mask_loadu_ps(_mm512_set1_ps(-INFINITY),valid,scores+t);
                auto weight=ggml_v_expf(_mm512_sub_ps(s,mx));
                mass=_mm512_add_ps(mass,weight);
                _mm512_mask_storeu_ps(scores+t,valid,weight);
            }
            sum+=_mm512_reduce_add_ps(mass);
            __m512 acc[dim/16];
            for(int c=0;c<dim;c+=16)
                acc[c/16]=_mm512_setzero_ps();
            for(int t=0;t<part;++t) {
                auto weight=_mm512_set1_ps(scores[t]);
                const auto * row=v+(base+t)*kstride+g*dim;
                for(int c=0;c<dim;c+=16) {
                    auto values=_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(row+c)));
                    acc[c/16]=_mm512_fmadd_ps(weight,values,acc[c/16]);
                }
            }
            for(int c=0;c<dim;c+=16) {
                auto combined=_mm512_fmadd_ps(_mm512_loadu_ps(out+c),_mm512_set1_ps(scale),acc[c/16]);
                _mm512_storeu_ps(out+c,combined);
            }
            out[dim]=m;out[dim+1]=sum;
        }
    }
}

struct Queue {
    int front=0,back=0,split=0;
    std::mutex mutex;
    std::atomic<bool> drained{false};

    conflux_claim_word * bounds=nullptr;
    unsigned epoch=0;
    int gpu_count() const { return bounds ? int(__atomic_load_n(bounds,__ATOMIC_ACQUIRE)&65535u) : front; }
    std::pair<int,int> claim(bool gpu,int count,bool * last=nullptr) {
        if (bounds) {
            auto old=__atomic_load_n(bounds,__ATOMIC_RELAXED);
            for (;;) {
                int lo=old&65535u,hi=(old>>16)&65535u;
                int n=std::min(hi-lo,count);
                const int front_after=gpu?lo+n:lo;
                const int back_after=gpu?hi:hi-n;
                const conflux_claim_word next=(conflux_claim_word(epoch)<<32)|(conflux_claim_word(back_after)<<16)|unsigned(front_after);
                if (__atomic_compare_exchange_n(bounds,&old,next,true,__ATOMIC_ACQ_REL,__ATOMIC_RELAXED)) {
                    if (last) *last=hi-lo==n;
                    if (!gpu && hi-lo==n) drained.store(true,std::memory_order_release);
                    return gpu ? std::pair{lo,lo+n} : std::pair{hi-n,hi};
                }
            }
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (gpu) {
            int lo=front;
            int limit=split<0?back:std::min(back,split);
            front=std::min(front+count,limit);
            if(last) *last=front==limit;
            return {lo,front};
        }
        int hi=back;
        back=std::max(back-count,split<0?front:std::max(front,split));
        if(back==front) drained.store(true,std::memory_order_release);
        return {back,hi};
    }
};

struct Workers {
    Queue queue;
    std::atomic<int> cpu_completed{0};
    conflux_span_stats stats;
    conflux_cpu_coverage coverage{};
    bool can_claim=false;
    int sample=0, slow_samples=0, device_layers=0;
    int query_ready_us=0;

    void observe_queue_delay() {

        if (sample && query_ready_us>=500) ++slow_samples;
        if (++sample==4) {
            if (slow_samples>=2) device_layers=28;
            slow_samples=sample=0;
        }
    }
    Buffer query{true}, host_state{true}, cpu_state, gpu_state, part, meta, borrow_k{true},borrow_v{true};
    conflux_claim_word * bounds=nullptr;
    unsigned epoch=0;
    Buffer length;
    Buffer signal{true};
    unsigned sequence=0;
    cudaStream_t cpu;
    cudaEvent_t born,grant_done,delivered;
    int device,threads;
    std::mutex mutex;
    std::condition_variable cv;
    bool quit=false, running=false;
    std::function<void()> job;
    std::thread worker;

    Workers() {
        checked(cudaGetDevice(&device));
        int concurrent=0;
        checked(cudaDeviceGetAttribute(&concurrent,cudaDevAttrConcurrentManagedAccess,device));
        can_claim=concurrent!=0;
        checked(cudaEventCreateWithFlags(&delivered,cudaEventDisableTiming));
        checked(cudaStreamCreateWithFlags(&cpu,cudaStreamNonBlocking));
        checked(cudaEventCreateWithFlags(&born,cudaEventDisableTiming));
        checked(cudaEventCreateWithFlags(&grant_done,cudaEventDisableTiming));
        cpu_set_t allowed;
        sched_getaffinity(0,sizeof(allowed),&allowed);
        threads=std::max(1,CPU_COUNT(&allowed)-1);
        worker=std::thread([this]{
            checked(cudaSetDevice(device));
            std::unique_lock<std::mutex> lock(mutex);
            for(;;) {
                cv.wait(lock,[this]{return quit || bool(job);});
                if(quit) return;
                auto fn=std::move(job);
                lock.unlock();fn();lock.lock();
                running=false;cv.notify_all();
            }
        });
    }
    ~Workers() {
        { std::lock_guard<std::mutex> lock(mutex);quit=true; }
        cv.notify_all();worker.join();
        if(bounds) checked(cudaFree(bounds));
        cudaStreamDestroy(cpu);cudaEventDestroy(born);cudaEventDestroy(grant_done);cudaEventDestroy(delivered);
    }
    void start(std::function<void()> fn) {
        { std::lock_guard<std::mutex> lock(mutex);running=true;job=std::move(fn); }
        cv.notify_all();
    }
    void join() {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock,[this]{return !running;});
    }
};
}
std::shared_ptr<void> conflux_make_workers() {return std::make_shared<Workers>();}

conflux_span_stats conflux_run_spans(void * pointer,const conflux_span & op,void * staged_k,
                                    void * staged_v,int resident,int prefetched,int fixed_gpu,cudaStream_t stream,
                                    conflux_host_prefix * cache,cudaEvent_t staged_ready,conflux_gpu_prefix replica,
                                    conflux_span_completion * completion) {
    auto & w=*static_cast<Workers *>(pointer);
    int rows=op.queries*op.heads, tasks=(op.length+page-1)/page*op.groups;
    conflux_claim_layout layout(op.length,op.groups,op.queries);
    static const int decode_pages=[]{
        const char * s=std::getenv("CONFLUX_ATTN_DECODE_CPU_PAGES");
        return s?std::clamp(std::atoi(s),1,16):1;
    }();
    static const int prefill_grant=[] {
        const char * s=std::getenv("CONFLUX_ATTN_PREFILL_GRANT_PAGES");
        return s?std::clamp(std::atoi(s),0,16):0;
    }();
    const bool bounded_prefill=op.queries>1 && fixed_gpu<0 && prefill_grant>0 && layout.strip==1;
    static const bool team_ready=std::getenv("CONFLUX_ATTN_TEAM_READY")!=nullptr;
    const bool prepare_team=bounded_prefill && team_ready;
    int cpu_pages=op.queries==1?decode_pages:bounded_prefill?prefill_grant:layout.strip;
    static const bool mapped_decode=std::getenv("CONFLUX_ATTN_MAPPED_RESULT")!=nullptr;
    bool publish=mapped_decode && op.queries==1 && fixed_gpu!=tasks;
    const bool publish_prefill=op.queries>1 && fixed_gpu!=tasks;
    static const bool map_prefill=std::getenv("CONFLUX_ATTN_MAPPED_PREFILL")!=nullptr;
    const bool mapped_prefill=publish_prefill && op.groups<=8 && map_prefill;
    auto & coverage=w.coverage;
    coverage={};
    int max_splits=op.queries==1?32:2;
    size_t states=size_t(rows)*width*sizeof(float), qbytes=size_t(rows)*dim*sizeof(float);
    w.gpu_state.reserve(states);w.host_state.reserve(states);w.query.reserve(qbytes);
    if(!mapped_prefill) w.cpu_state.reserve(states);
    size_t borrow=size_t(page)*std::max((op.queries==1 || bounded_prefill?cpu_pages:1)*op.stride_k,layout.strip*dim)*2;
    w.borrow_k.reserve(borrow);w.borrow_v.reserve(borrow);
    bool post_query=publish && op.stride_head==dim;
    const auto submitted=std::chrono::steady_clock::now();
    if(post_query) {
        checked(cudaEventRecord(w.born,stream));
        checked(cudaStreamWaitEvent(w.cpu,w.born,0));
        checked(cudaMemcpyAsync(w.query.get(),op.q,qbytes,cudaMemcpyDeviceToHost,w.cpu));
    }
    checked(cudaMemsetAsync(w.gpu_state.get(),0,states,stream));
    if(!mapped_prefill) checked(cudaMemsetAsync(w.cpu_state.get(),0,states,stream));
    if(!post_query) {
        checked(cudaEventRecord(w.born,stream));
        checked(cudaStreamWaitEvent(w.cpu,w.born,0));
    }
    int local=std::max(resident,replica.end);
    bool static_resident = local>0 && local<op.length && fixed_gpu==local/page*op.groups;
    auto & queue=w.queue;
    queue.front=0;
    queue.back=tasks;
    queue.split=fixed_gpu;
    queue.bounds=nullptr;
    queue.drained.store(false,std::memory_order_relaxed);
    static const bool grow_offer=std::getenv("CONFLUX_ATTN_GROW_OFFER")!=nullptr;
    static const bool async_last=std::getenv("CONFLUX_ATTN_ASYNC_LAST")!=nullptr;
    const bool adaptive=grow_offer && fixed_gpu<0;
    static const int decode_grant_limit=[] {
        const char * value=std::getenv("CONFLUX_ATTN_DECODE_GRANT_PAGES");
        return value ? std::clamp(std::atoi(value),0,64) : 0;
    }();
    const bool bounded=op.queries==1 && fixed_gpu<0 && decode_grant_limit>0;
    const bool eligible=!bounded && completion && w.can_claim && post_query && adaptive && async_last &&
                      !replica.k && op.heads==8*op.groups && tasks<65536 &&
                      op.length>resident && resident>=16*page && resident%page==0;
    const bool follow=eligible && w.device_layers>0;
    if (follow) {
        --w.device_layers;
        if (!w.bounds) {
            checked(cudaMallocManaged(reinterpret_cast<void **>(&w.bounds),sizeof(conflux_claim_word)));
            checked(cudaMemAdvise(w.bounds,sizeof(conflux_claim_word),cudaMemAdviseSetPreferredLocation,cudaCpuDeviceId));
            checked(cudaMemAdvise(w.bounds,sizeof(conflux_claim_word),cudaMemAdviseSetAccessedBy,w.device));
            w.length.reserve(3*sizeof(int));
            w.signal.reserve(sizeof(unsigned));
            *w.signal.get<unsigned>()=0;
        }
        checked(cudaEventRecord(w.delivered,w.cpu));
        w.part.reserve(size_t(rows)*dim*max_splits*sizeof(float));
        w.meta.reserve(size_t(rows)*2*max_splits*sizeof(float));
        queue.bounds=w.bounds;
        queue.epoch=++w.epoch;
        __atomic_store_n(w.bounds,(conflux_claim_word(queue.epoch)<<32)|(conflux_claim_word(tasks)<<16),__ATOMIC_RELEASE);
    }
    auto & cpu_completed=w.cpu_completed;
    cpu_completed.store(0,std::memory_order_relaxed);
    auto & stats=w.stats;
    stats={};
    const unsigned sequence=follow ? ++w.sequence : 0;
    const conflux_host_prefix host_cache=cache ? *cache : conflux_host_prefix{};
    if (fixed_gpu!=tasks) w.start([=,&w,&queue,&stats,&coverage,&cpu_completed] {
        const auto * cache=host_cache.k ? &host_cache : nullptr;
        std::vector<int> loaded(op.groups,post_query?0:op.queries), visible(layout.pages*(cpu_pages+1),-1);
        checked(cudaStreamSynchronize(w.cpu));
        if (eligible && !follow) {
            w.query_ready_us=std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now()-submitted).count();
        }
        if(publish) std::fill_n(w.host_state.get(),size_t(rows)*width,0.f);
        if(prepare_team) {

            float * state=w.host_state.get();
            #pragma omp parallel for num_threads(w.threads) schedule(static)
            for(int i=0;i<rows;++i) std::fill_n(state+i*width,width,0.f);
        }
        for (;;) {
            int pages=std::min(cpu_pages,1<<std::min(stats.cpu_batches,4));
            int batch=op.queries==1?op.groups*pages:bounded_prefill?op.groups*prefill_grant:layout.strip;
            auto [lo,hi]=queue.claim(false,static_resident?tasks:batch);
            if(lo==hi) break;
            auto process=[&](int p0,int p1,int g,int ng) {
                int pos=p0*page, count=std::min(p1*page,op.length)-pos;
                int all=-1;
                int & first=p1-p0>cpu_pages?all:visible[p0*(cpu_pages+1)+(p1-p0)];
                if(first<0) {
                    for(first=0;first<op.queries;++first) {
                        bool any=false;
                        for(int t=0;t<count && !any;++t) {
                            int i=first*op.stride_mask+pos+t;
                            any=op.mask_f32 ? std::isfinite(static_cast<const float *>(op.host_mask)[i]) :
                                              (static_cast<const uint16_t *>(op.host_mask)[i]&0x7c00)!=0x7c00;
                        }
                        if(any) break;
                    }
                }
                if(first==op.queries) return;
                const int ratio=op.heads/op.groups;
                bool transferred=false;
                for(int g0=g;g0<g+ng;) {
                    int g1=g0+1;
                    while(g1<g+ng && loaded[g1]==loaded[g0]) ++g1;
                    int stop=loaded[g0], h0=g0*ratio, nh=(g1-g0)*ratio;
                    if(first<stop) {
                        float * hq=w.query.get()+(first*op.heads+h0)*dim;
                        const float * dq=op.q+first*op.stride_q+h0*op.stride_head;
                        if(op.stride_head==dim)
                            checked(cudaMemcpy2DAsync(hq,op.heads*dim*4,dq,op.stride_q*4,nh*dim*4,stop-first,cudaMemcpyDeviceToHost,w.cpu));
                        else for(int i=0;i<stop-first;++i)
                            checked(cudaMemcpy2DAsync(hq+i*op.heads*dim,dim*4,dq+i*op.stride_q,op.stride_head*4,dim*4,nh,cudaMemcpyDeviceToHost,w.cpu));
                        if(!prepare_team) {
                            for(int i=first;i<stop;++i) std::fill_n(w.host_state.get()+(i*op.heads+h0)*width,nh*width,0.f);
                        }
                        std::fill(loaded.begin()+g0,loaded.begin()+g1,first);
                        transferred=true;
                    }
                    g0=g1;
                }
                auto * k=static_cast<const uint16_t *>(op.k)+pos*op.stride_k+g*dim;
                auto * v=static_cast<const uint16_t *>(op.v)+pos*op.stride_k+g*dim;
                int stride=op.stride_k;
                if(pos<resident && cache) {
                    for(int p=p0;p<p1;) {
                        if(cache->valid[p]==cache->epoch) {
                            ++p;continue;
                        }
                        int begin=p;
                        while(p<p1 && cache->valid[p]!=cache->epoch) ++p;
                        size_t off=size_t(begin)*page*op.stride_k;
                        size_t bytes=size_t(p-begin)*page*op.stride_k*sizeof(uint16_t);
                        checked(cudaMemcpyAsync(cache->k+off,static_cast<const uint16_t *>(op.k)+off,bytes,cudaMemcpyDeviceToHost,w.cpu));
                        checked(cudaMemcpyAsync(cache->v+off,static_cast<const uint16_t *>(op.v)+off,bytes,cudaMemcpyDeviceToHost,w.cpu));
                        std::fill(cache->valid+begin,cache->valid+p,cache->epoch);
                        transferred=true;
                    }
                    k=cache->k+size_t(pos)*op.stride_k+g*dim;
                    v=cache->v+size_t(pos)*op.stride_k+g*dim;
                } else if(pos<resident) {
                    auto bytes=ng*dim*2;
                    checked(cudaMemcpy2DAsync(w.borrow_k.get(),bytes,k,stride*2,bytes,count,cudaMemcpyDeviceToHost,w.cpu));
                    checked(cudaMemcpy2DAsync(w.borrow_v.get(),bytes,v,stride*2,bytes,count,cudaMemcpyDeviceToHost,w.cpu));
                    transferred=true;
                    k=w.borrow_k.get<uint16_t>();v=w.borrow_v.get<uint16_t>();stride=ng*dim;
                }
                if(transferred) checked(cudaStreamSynchronize(w.cpu));
                {
                    cpu_rows(op,w.query.get(),k,v,w.host_state.get(),pos,count,g,ng,stride,first,w.threads);
                }
                if(publish || publish_prefill) return;
                const int offset=(first*op.heads+g*(op.heads/op.groups))*width;
                size_t copied=ng*(op.heads/op.groups)*width*4;
                checked(cudaMemcpy2DAsync(w.cpu_state.get()+offset,op.heads*width*4,w.host_state.get()+offset,
                            op.heads*width*4,copied,op.queries-first,cudaMemcpyHostToDevice,w.cpu));
            };
            layout.visit(lo,hi,[&](int p0,int p1,int g,int ng) {
                int boundary=resident/page;
                if(p0<boundary && boundary<p1) {
                    process(p0,boundary,g,ng);
                    process(boundary,p1,g,ng);
                } else process(p0,p1,g,ng);
            });
            if(!publish && !publish_prefill) checked(cudaStreamSynchronize(w.cpu));
            ++stats.cpu_batches;
            if(adaptive) cpu_completed.fetch_add(hi-lo,std::memory_order_relaxed);
        }
        if(follow) __atomic_store_n(w.signal.get<unsigned>(),sequence,__ATOMIC_RELEASE);
        if(mapped_prefill) {
            for(int g=0;g<op.groups;++g) {
                coverage.first[g]=loaded[g];
            }
        } else if(publish_prefill) {
            const int ratio=op.heads/op.groups;
            for(int g=0;g<op.groups;) {
                int end=g+1,first=loaded[g];
                while(end<op.groups && loaded[end]==first) ++end;
                if(first<op.queries) {
                    size_t bytes=(end-g)*ratio*width*sizeof(float);
                    size_t offset=size_t(first*op.heads+g*ratio)*width;
                    checked(cudaMemcpy2DAsync(w.cpu_state.get()+offset,op.heads*width*4,w.host_state.get()+offset,
                            op.heads*width*4,bytes,op.queries-first,cudaMemcpyHostToDevice,w.cpu));
                }
                g=end;
            }
            checked(cudaEventRecord(w.delivered,w.cpu));
        }
    });
    conflux_span gpu=op;
    auto dispatch=[&](int start,int end,int g,int ng,bool use_replica) {
        end=std::min(end,op.length);
        if(!use_replica && staged_ready && end>resident) {
            checked(cudaStreamWaitEvent(stream,staged_ready,0));
            staged_ready=nullptr;
        }
        int first=std::max(start,prefetched);
        if (!use_replica && first<end) {
            for(auto planes : {std::pair{op.k,staged_k},std::pair{op.v,staged_v}}) {
                size_t offset=(size_t(first)*op.stride_k+g*dim)*2;
                checked(cudaMemcpy2DAsync(static_cast<char *>(planes.second)+offset,op.stride_k*2,
                                    (const char *)planes.first+offset,op.stride_k*2,ng*dim*2,end-first,
                                    cudaMemcpyHostToDevice,stream));
            }
        }
        int splits=std::clamp((end-start+127)/128,2,max_splits);
        gpu.k=use_replica?replica.k:staged_k;
        gpu.v=use_replica?replica.v:staged_v;
        int origin=use_replica?replica.begin:0;
        gpu.mask=static_cast<const uint16_t *>(op.mask)+origin;
        gpu.length=op.length-origin;
        if (conflux_cuda_span_fused(gpu,start-origin,end-origin,g,ng,w.gpu_state.get(),stream)) return;
        size_t partials=size_t(op.queries)*ng*(op.heads/op.groups)*splits;
        w.part.reserve(partials*dim*sizeof(float));
        w.meta.reserve(partials*2*sizeof(float));
        conflux_cuda_span_partial(gpu,start-origin,end-origin,g,ng,splits,w.part.get(),w.meta.get(),w.gpu_state.get(),stream);
    };
    if(fixed_gpu!=0) {
        const int initial_pages=std::clamp((layout.pages+3)/4,1,16);

        const bool submit_resident = post_query && adaptive && local/page >= initial_pages;
        if (!submit_resident) {
            checked(cudaEventSynchronize(w.born));
        }
        int pages=op.queries==1 && adaptive?std::max(initial_pages,local/page):initial_pages;
        if (submit_resident && staged_ready && prefetched/page > pages) {
            const auto ready = cudaEventQuery(staged_ready);
            if (ready == cudaSuccess) pages = std::min(2*pages, prefetched/page);
            else if (ready != cudaErrorNotReady) checked(ready);
        }
        int previous_cpu=0;
        for(;;) {
            if (bounded) pages=std::min(pages,decode_grant_limit);
            if (bounded_prefill) pages=std::min(pages,prefill_grant);
            int offer=(pages+layout.strip-1)/layout.strip*layout.strip*op.groups;
            bool last=false;
            auto [lo,hi]=queue.claim(true,static_resident?tasks:offer,&last);
            if(lo==hi) break;
            layout.visit(lo,hi,[&](int p0,int p1,int g,int ng) {
                int begin=p0*page,end=std::min(p1*page,op.length);
                if(begin<replica.begin) dispatch(begin,std::min(end,replica.begin),g,ng,false);
                if(std::max(begin,replica.begin)<std::min(end,replica.end))
                    dispatch(std::max(begin,replica.begin),std::min(end,replica.end),g,ng,true);
                if(end>replica.end) dispatch(std::max(begin,replica.end),end,g,ng,false);
            });
            if (follow && !last) {
                const int begin=hi/op.groups*page;
                const int end=std::min(op.length,prefetched)/page*page;
                if (begin<op.length) {
                    if (staged_ready) checked(cudaStreamWaitEvent(stream,staged_ready,0));
                    conflux_cuda_claim_remaining(gpu,op,begin,std::max(begin,end),max_splits,queue.bounds,queue.epoch,w.length.get<int>(),
                                   w.part.get(),w.meta.get(),w.gpu_state.get(),stream);
                    break;
                }
            }
            if(last && async_last) break;
            {
                if (async_last && fixed_gpu<0 && op.queries==1) {
                    checked(cudaEventRecord(w.grant_done,stream));
                    int spins=0;
                    while (!queue.drained.load(std::memory_order_acquire)) {
                        auto ready=cudaEventQuery(w.grant_done);
                        if (ready==cudaSuccess) break;
                        if (ready!=cudaErrorNotReady) checked(ready);
                        if (++spins>8) std::this_thread::sleep_for(std::chrono::microseconds(25));
                    }
                    if (queue.drained.load(std::memory_order_acquire)) break;
                } else checked(cudaStreamSynchronize(stream));
            }
            if(adaptive) {
                int completed=cpu_completed.load(std::memory_order_relaxed);
                int cpu_work=completed-previous_cpu, gpu_work=hi-lo;
                if(cpu_work*8<=gpu_work) pages=std::min(pages*2,64);
                else if(cpu_work>=gpu_work) pages=std::max(pages/2,4);
                previous_cpu=completed;
            }
        }
    }
    const bool posted=follow && queue.gpu_count()>=resident/page*op.groups;
    if (posted) {

        checked(cudaStreamWaitEvent(stream,w.delivered,0));
        conflux_cuda_finish(w.gpu_state.get(),w.host_state.mapped(),op.out,rows,stream,
                            reinterpret_cast<unsigned *>(w.signal.mapped()),sequence);
    }
    auto collect=[=,&w,&queue,&stats] {
        if(fixed_gpu!=tasks) w.join();
        if (eligible && !follow) w.observe_queue_delay();
        stats.gpu_blocks=queue.gpu_count();
        stats.cpu_blocks=tasks-stats.gpu_blocks;
        return stats;
    };
    if(posted) {

        *completion=collect;
        return {};
    }
    collect();
    if(mapped_prefill) {
        conflux_cuda_finish_mapped(op,w.gpu_state.get(),w.host_state.mapped(),coverage,stream);
        return stats;
    }
    if(publish_prefill) checked(cudaStreamWaitEvent(stream,w.delivered,0));
    float * partial=w.cpu_state.get();
    if(publish && stats.cpu_blocks) {
        partial=w.host_state.mapped();
    }
    conflux_cuda_finish(w.gpu_state.get(),partial,op.out,rows,stream);
    return stats;
}
