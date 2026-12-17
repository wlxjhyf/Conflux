#pragma once
#include "ggml-cpp.h"
#include "row-offer.h"
#include "down-q5-cpu.hpp"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <cuda_runtime_api.h>
#include <cudaTypedefs.h>
#include <omp.h>
#include <sched.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <functional>
#include <utility>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <string>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

extern "C" size_t locality_qbytes(int k);
extern "C" void locality_quant(const float *, void *, int, ggml_type, cudaStream_t);
extern "C" void locality_project(const void *, const void *, const void *, float *, int, int, ggml_type, cudaStream_t);
extern "C" void ggml_vec_swiglu_f32(int, float *, const float *, const float *);

extern "C" void locality_claim_rows(const void *,const void *,const void *,float *,int,int,ggml_type,RowOffer *,int *,int,cudaStream_t);

using Clock = std::chrono::steady_clock;
static int64_t now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(); }
static int ceildiv(int n, int d) { return (n+d-1)/d; }
static void check(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
static void cuda_check(cudaError_t e) { check(e == cudaSuccess, cudaGetErrorString(e)); }
static void pin(int first, int last) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    for (int i=first; i<=last; ++i) CPU_SET(i,&mask);
    check(sched_setaffinity(0,sizeof(mask),&mask)==0,"CPU affinity failed");
}

struct Buffer {
    char * data = nullptr;
    bool host, borrowed;
    Buffer(size_t size, bool host, void * existing=nullptr) : data(static_cast<char *>(existing)),
        host(host),borrowed(existing!=nullptr) {
        if (borrowed) return;
        void * raw = nullptr;
        if (!size) return;
        if (host) cuda_check(cudaMallocHost(&raw,size));
        else cuda_check(cudaMalloc(&raw,size));
        data=static_cast<char *>(raw);
    }
    Buffer(const Buffer &) = delete;
    ~Buffer() { if (!data || borrowed) return; if (host) cudaFreeHost(data); else cudaFree(data); }
    float * floats() { return reinterpret_cast<float *>(data); }
};

struct RowCopyFence {
    Buffer flag{sizeof(uint32_t),true};
    uint32_t * host=reinterpret_cast<uint32_t *>(flag.data);
    uint32_t sequence=0;
    CUdeviceptr mapped=0;
    PFN_cuStreamWaitValue32_v2 wait_value=nullptr;

    explicit RowCopyFence(cudaStream_t stream) {
        *host=0;
        void * alias=nullptr;
        cuda_check(cudaHostGetDevicePointer(&alias,host,0));
        mapped=reinterpret_cast<CUdeviceptr>(alias);
        void * entry=nullptr;
        if (cudaGetDriverEntryPointByVersion("cuStreamWaitValue32",&entry,11070,cudaEnableDefault)!=cudaSuccess) {
            cudaGetLastError();
            return;
        }
        wait_value=reinterpret_cast<PFN_cuStreamWaitValue32_v2>(entry);
        if (wait_value) {
            if (wait_value(stream,mapped,0,CU_STREAM_WAIT_VALUE_EQ)==CUDA_SUCCESS)
                cuda_check(cudaStreamSynchronize(stream));
            else wait_value=nullptr;
        }
    }
    void arm(cudaStream_t stream) {
        check(wait_value(stream,mapped,++sequence,CU_STREAM_WAIT_VALUE_EQ)==CUDA_SUCCESS,"cannot arm FFN result transfer");
    }
    void publish() { __atomic_store_n(host,sequence,__ATOMIC_RELEASE); }
};
struct Stream {
    cudaStream_t s;
    Stream() { cuda_check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(s); }
    void wait() { cuda_check(cudaStreamSynchronize(s)); }
};

struct RowLaunch {
    Buffer flags{sizeof(RowOffer),true};
    Buffer selected{sizeof(int),false};
    Buffer input;
    cudaEvent_t done=nullptr;
    RowOffer * mapped_offer=nullptr;
    float * mapped_input=nullptr;

    explicit RowLaunch(int k) : input(k*sizeof(float),true) {
        cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void **>(&mapped_offer),flags.data,0));
        cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void **>(&mapped_input),input.data,0));
        cuda_check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
    }
    ~RowLaunch() { cudaEventSynchronize(done); cudaEventDestroy(done); }
    RowOffer * offer() { return reinterpret_cast<RowOffer *>(flags.data); }
    bool available() const {
        const auto status=cudaEventQuery(done);
        if (status==cudaErrorNotReady) return false;
        cuda_check(status);
        return true;
    }
};

struct Model {
    int k, rows;
    size_t stride;
    ggml_type type;
    int matrices;
    Model(const ggml_tensor * first,const ggml_tensor * gate) : matrices(gate?2:1) {
        read_layout(first,0,!gate);
        if (gate) read_layout(gate,1,false);
    }
    void read_layout(const ggml_tensor * t,int i,bool down) {
        check(t && ggml_is_matrix(t) && ggml_is_contiguous(t),"expected contiguous FFN weight");
        check(down?(t->type==GGML_TYPE_Q6_K || t->type==GGML_TYPE_Q8_0 || t->type==GGML_TYPE_Q4_K || t->type==GGML_TYPE_Q5_0):t->type==GGML_TYPE_Q4_K,
              "unsupported first-layer weight type");
        if (i==0) { type=t->type; k=t->ne[0]; rows=t->ne[1]; stride=t->nb[1]; }
        check(t->ne[0]==k && t->ne[1]==rows && t->nb[1]==stride,"up and gate disagree");
    }

};

struct Config {
    std::string id, policy, order, engine;
    int block, page, claim, batch;
    bool reuse;
    int gpu_percent;
};

struct Queue {
    std::mutex mutex;
    int front=0, back, fixed_end;
    bool dynamic;
    RowOffer * offer=nullptr;
    int offered_blocks=0, offer_base=0;
    bool offer_page(int first, int end, RowOffer * page) {
        std::lock_guard<std::mutex> lock(mutex);
        const int available=std::min(end,back)-first;
        if (available<=0) return false;
        offer_base=first;
        offered_blocks=end;
        *page={available,0,-1};
        offer=page;
        return true;
    }
    void accept_device_prefix(int blocks) {
        std::lock_guard<std::mutex> lock(mutex);
        front=std::max(front,blocks);
        offer=nullptr;
    }
    Queue(int blocks, const std::string & policy, int gpu_percent, int resident_blocks) : back(blocks), fixed_end(blocks), dynamic(policy=="dynamic" || policy=="dynamic_trim") {
        if (policy=="fixed") fixed_end=(blocks*gpu_percent)/100;
        if (policy=="resident") fixed_end=resident_blocks;
        if (policy=="cpu") fixed_end=0;
    }
    int cpu(int limit, int & start, int expected_end) {
        std::lock_guard<std::mutex> lock(mutex);
        if (expected_end>=0 && back!=expected_end) return 0;
        int count=std::min(limit,back-(dynamic?front:fixed_end));
        if (offer && back-count<offered_blocks) {

            __atomic_store_n(&offer->available,back-count-offer_base,__ATOMIC_SEQ_CST);
            if (__atomic_load_n(&offer->started,__ATOMIC_SEQ_CST)) {
                int cut;
                while ((cut=__atomic_load_n(&offer->granted,__ATOMIC_ACQUIRE))<0) std::this_thread::yield();
                front=std::max(front,offer_base+cut);
                offer=nullptr;
                count=std::min(count,back-front);
            }
        }
        back-=count;
        start=back;
        return count;
    }
    int gpu(int start, int ready, int limit) {
        std::lock_guard<std::mutex> lock(mutex);
        if (dynamic) check(start==front,"noncontiguous dynamic prefix");
        int count=std::clamp(std::min(ready,dynamic?back:fixed_end)-start,0,limit);
        if (dynamic) front+=count;
        return count;
    }
    int unclaimed_end() {
        std::lock_guard<std::mutex> lock(mutex);
        return back;
    }
    bool gpu_needed(int block) {
        std::lock_guard<std::mutex> lock(mutex);
        return block<(dynamic?back:fixed_end);
    }
};

struct StageClock {
    int64_t start=0, dispatched=0, cpu_input=0, cpu_computed=0, cpu_done=0, gpu_ready=0, gpu_done=0;
    int64_t staged_begin=0, delivery_ns=0, down_math_ns=0, down_submit_ns=0;
    int delivered_batches=0, first_grant=-1;
    int remote_offers=0, remote_rows=0;
    uint64_t mapped_weight_bytes=0;
    bool empty_pending=false;
    bool cancelled=false;
};

struct BatchProjection {
    virtual void project(const Model & model, const char * up, const char * gate, const float * x,
                         float * out, int rows, int columns, bool pack, cudaStream_t stream) = 0;
    virtual bool cpu_down(const Model & model, const char * weights, const char * packed,
                          float * out, int rows, int columns) = 0;
    virtual ~BatchProjection() = default;
};

class DecodeSubmitter {
    std::mutex mutex;
    std::condition_variable changed;
    std::packaged_task<void()> pending;
    bool stop=false;
    std::atomic<bool> wake{false};
    std::thread worker;

public:
    explicit DecodeSubmitter(int core) : worker([this,core] {
        pin(core,core);
        cuda_check(cudaSetDevice(0));
        const char * budget=std::getenv("CONFLUX_SUBMIT_SPIN_US");
        const int spin_us=budget ? std::atoi(budget) : 0;
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            changed.wait(lock,[&] { return stop || pending.valid(); });
            if (stop) return;
            auto task=std::move(pending);
            wake.store(false,std::memory_order_relaxed);
            lock.unlock();
            task();

            if (spin_us>0) {
                const auto deadline=Clock::now()+std::chrono::microseconds(spin_us);
                while (!wake.load(std::memory_order_relaxed) && Clock::now()<deadline) {
#if defined(__x86_64__) || defined(__i386__)
                    __builtin_ia32_pause();
#else
                    std::this_thread::yield();
#endif
                }
            }
            lock.lock();
        }
    }) {}

    std::future<void> submit(std::packaged_task<void()> task) {
        auto done=task.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex);
            pending=std::move(task);
            wake.store(true,std::memory_order_relaxed);
        }
        changed.notify_one();
        return done;
    }

    bool cancel_pending() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!pending.valid()) return false;
        pending={};
        return true;
    }

    ~DecodeSubmitter() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop=true;
            wake.store(true,std::memory_order_relaxed);
        }
        changed.notify_one();
        worker.join();
    }
};

static int prefetch_depth() {
    const char * arg=std::getenv("CONFLUX_STAGING_DEPTH");
    return arg ? std::stoi(arg) : 1;
}

static int prefill_page_group(int columns) {
    static const bool enabled = [] {
        const char * value = std::getenv("CONFLUX_PREFILL_MERGE");
        return !value || std::strcmp(value, "1") == 0;
    }();
    return enabled && columns == 512 ? 8 : 1;
}

struct Projection {
    const int slot;
    Model m;
    int resident;
    int permanent=0;
    const char * permanent_up=nullptr, * permanent_gate=nullptr;
    const char * host_suffix=nullptr, * host_gate_suffix=nullptr;
    Buffer up, gate, slot_up, slot_gate, dx, dq, result, hx, cpu_out;
    Stream gpu_stream, host_stream;
    const ggml_type_traits_cpu * trait;
    const int capacity;
    const size_t host_qbytes, device_qbytes;
    int submit_core=47;
    float * mapped_input=nullptr, * mapped_output=nullptr;
    bool whole_resident=false, completion_rows=false, defer_extra_up=false;
    bool defer_extra_down=false;
    std::unique_ptr<RowCopyFence> delivery_fence;
    std::vector<std::unique_ptr<RowLaunch>> launch_slots;
    void enable_device_claim() {
        for (int i=0;i<2;++i) launch_slots.push_back(std::make_unique<RowLaunch>(m.k));
    }
    RowLaunch * free_launch(const RowLaunch * exclude=nullptr) const {
        for (auto & candidate:launch_slots) {
            if (candidate.get()!=exclude && candidate->available()) return candidate.get();
        }
        return nullptr;
    }
    int decode_limit=-1, skipped_projections=0;

    int predict_prefetch(int gpu_rows, const StageClock & clock, int page, int staging_rows) {
        if (decode_limit==0 && ++skipped_projections<4) return 0;
        skipped_projections=0;
        int target=page;
        if (gpu_rows>0) {
            const double gpu_ns=std::max<int64_t>(1,clock.gpu_done-clock.start);
            const double cpu_ns=std::max<int64_t>(1,clock.cpu_computed-clock.start);
            const double gpu_rate=gpu_rows/gpu_ns;
            const double cpu_rate=(m.rows-gpu_rows)/cpu_ns;
            const double pcie_bytes_per_ns=24.7;
            const double transfer_cost=cpu_rate*m.stride*m.matrices/pcie_bytes_per_ns;
            const double resident_target=m.rows*gpu_rate/(gpu_rate+cpu_rate);
            const double streamed_target=(m.rows+transfer_cost*permanent)/(1+cpu_rate/gpu_rate+transfer_cost);
            target=int(std::min(resident_target,streamed_target));
            if (gpu_rows<=page && gpu_ns*cpu_rate>=m.rows) target=0;
        }
        decode_limit=std::min(ceildiv(target,32)*32,std::min(m.rows,permanent+staging_rows));
        return std::min(staging_rows,ceildiv(std::max(0,decode_limit-permanent),page)*page);
    }
    int predict_completed_rows(int gpu_rows,const StageClock & clock,int page,int staging_rows) const {
        const double cpu_ns=std::max<int64_t>(1,clock.cpu_done-clock.start);
        int target=page;
        if (gpu_rows) {
            const double gpu_ns=std::max<int64_t>(1,clock.gpu_done-clock.start);
            const int cpu_rows=std::max(1,m.rows-gpu_rows);
            const double cpu_work_ns=std::max<int64_t>(1,clock.cpu_done-clock.cpu_input-clock.delivery_ns);
            const double cpu_row_ns=cpu_work_ns/cpu_rows;

            if (gpu_ns>cpu_ns+gpu_rows*cpu_row_ns) {
                return 0;
            }
            const int streamed=std::max(0,gpu_rows-permanent);
            const double gpu_row_ns=streamed && clock.staged_begin ?
                    double(clock.gpu_done-clock.staged_begin)/streamed : gpu_ns/gpu_rows;
            target=std::clamp(double(gpu_rows)+(cpu_ns-gpu_ns)/(cpu_row_ns+gpu_row_ns),0.0,double(m.rows));
            if (!streamed) target=std::min(target,permanent+page);
        }
        return std::min(staging_rows,ceildiv(std::max(0,target-permanent),page)*page);
    }

    std::function<void()> start_next_copy, queued_last_copy;
    cudaEvent_t stage_ready=nullptr;
    std::vector<char> cpu_q;
    Projection(const ggml_tensor * first,const ggml_tensor * gate_weight,int resident_rows,int columns,int depth=prefetch_depth()) :
        Projection(Model(first,gate_weight),resident_rows,columns,first->data,gate_weight?gate_weight->data:nullptr,depth) {}
private:
    Projection(Model layout,int resident_rows,int columns,void * first,void * second,int depth) :
        slot(layout.matrices==1 ? 512*depth+128*std::max(2,prefill_page_group(columns)) :
                                  2048*depth+512*std::max(2,prefill_page_group(columns))),m(layout),resident(resident_rows),
        up(m.rows*m.stride,true,first),gate(m.matrices==1?0:m.rows*m.stride,true,second),
        slot_up(slot*m.stride,false),slot_gate(m.matrices==1?0:slot*m.stride,false),dx(columns*m.k*sizeof(float),false),
        dq(columns*locality_qbytes(m.k),false),result(columns*m.rows*sizeof(float),false),hx(columns*m.k*sizeof(float),true),
        cpu_out(columns*m.rows*sizeof(float),true),trait(ggml_get_type_traits_cpu(m.type)),
        capacity(columns),host_qbytes(ggml_row_size(trait->vec_dot_type,m.k)),device_qbytes(locality_qbytes(m.k)),
        cpu_q(columns*host_qbytes) {
        check(resident>=0 && resident<slot && resident<=m.rows,"resident prefix outside weight buffer");
        for (int i=0; i<m.matrices; ++i) {
            char * host=i==0?up.data:gate.data;
            if (resident) cuda_check(cudaMemcpy(i==0?slot_up.data:slot_gate.data,host,
                                                resident*m.stride,cudaMemcpyHostToDevice));
        }
    }

public:
    void cpu_tile(int base, int n, const void * q, float * out) {
        if (m.matrices==1) {
            for (int j=0;j<n;++j)
                trait->vec_dot(m.k,out+base+j,0,up.data+(base+j)*m.stride,0,q,0,1);
            return;
        }
        alignas(64) float u[16],g[16];
        for (int j=0;j<n;++j) {
            size_t offset=(base+j)*m.stride;
            trait->vec_dot(m.k,u+j,0,up.data+offset,0,q,0,1);
            trait->vec_dot(m.k,g+j,0,gate.data+offset,0,q,0,1);
        }
        ggml_vec_swiglu_f32(n,out+base,g,u);
    }

    void consume_cpu(const Config & c, Queue & queue, bool team, const float * input, int columns, int max_batch, BatchProjection * batch) {
        std::vector<char> temporary(c.reuse ? 0 : cpu_q.size());
        const char * quantized=c.reuse ? cpu_q.data() : temporary.data();
        while (true) {
            int count=0, first=-1;
            while (count<max_batch) {
                int from;
                int limit=completion_rows && columns==1 ? max_batch-count : std::min(c.claim,max_batch-count);
                int n=queue.cpu(limit,from,first);
                if (!n) break;
                first=from;
                count+=n;
            }
            if (!count) break;
            int row=first*c.block,end=std::min(m.rows,(first+count)*c.block);
            if (!c.reuse) for (int t=0;t<columns;++t)
                ggml_get_type_traits_cpu(trait->vec_dot_type)->from_float(input+t*m.k,temporary.data()+t*host_qbytes,m.k);
            auto tile=[&](int base) {
                for (int t=0;t<columns;++t)
                    cpu_tile(base,std::min(16,end-base),quantized+t*host_qbytes,cpu_out.floats()+t*m.rows);
            };
            if (batch && c.reuse && m.matrices==1 &&
                batch->cpu_down(m,up.data+row*m.stride,quantized,cpu_out.floats()+row,end-row,columns)) {
                continue;
            }
            if (team) {
                for (int base=row; base<end; base+=16) tile(base);
            } else {
                #pragma omp parallel for schedule(static)
                for (int base=row; base<end; base+=16) tile(base);
            }
        }
    }

    void run(const Config & c, const float * device_input, float * host_input, int missing_host_rows, bool deliver_to_gpu,
                int & cpu_first, int columns=1, bool wait_input=false, StageClock * clock=nullptr, BatchProjection * batch=nullptr, DecodeSubmitter * submitter=nullptr, float * device_dst=nullptr, const cudaStream_t * host_input_stream=nullptr, RowLaunch * input_launch=nullptr, bool allow_device_claim=true) {
        check(columns>=1 && columns<=capacity,"column count exceeds workspace");
        const int blocks=ceildiv(m.rows,c.block);
        const int cpu_batch = batch ? 1 : c.batch;
        Queue q(blocks,c.policy,c.gpu_percent,(permanent+resident)/c.block);
        const int window=std::lcm(c.page,c.block);
        check(window<=slot-resident && resident%window==0,"prefix and staging must fit aligned windows");
        const bool merged = batch && prefill_page_group(columns)>1 && q.dynamic && c.order=="linear";
        const int merged_rows = merged ? prefill_page_group(columns)*window : window;
        check(!merged || (merged_rows<=slot-resident && permanent%window==0), "unaligned merged FFN pages");
        const bool open_decode=submitter && completion_rows && q.dynamic;
        const int limit=submitter && !open_decode && decode_limit>=0 ? decode_limit : m.rows;
        const int gpu_rows=std::min(limit,q.fixed_end*c.block);
        std::vector<int> windows(ceildiv(gpu_rows,window));
        std::iota(windows.begin(),windows.end(),0);
        if (c.order=="interleave") {
            check(!q.dynamic,"interleaving requires a fixed ownership control");
            auto original=windows;
            for (size_t i=0;i<windows.size();++i)
                windows[i]=original[i%2==0?i/2:(windows.size()+1)/2+i/2];
        }
        std::atomic<bool> ready{false},go{false};
        if (clock) clock->start=now();
        RowLaunch * launch=input_launch;
        std::atomic<bool> cpu_finished{false};
        if (allow_device_claim && open_decode && device_dst && permanent && whole_resident && columns==1) launch=free_launch();
        if (launch) {
            q.offer=launch->offer();
            q.offered_blocks=permanent/c.block;
            *q.offer={q.offered_blocks,0,-1};
            if (!input_launch) std::memcpy(launch->input.data,host_input,m.k*sizeof(float));
            cuda_check(cudaMemsetAsync(launch->selected.data,0xff,sizeof(int),gpu_stream.s));
            locality_quant(launch->mapped_input,dq.data,m.k,m.type,gpu_stream.s);
            locality_claim_rows(permanent_up,permanent_gate,dq.data,device_dst ? device_dst : mapped_output,
                                m.k,permanent,m.type,launch->mapped_offer,
                                reinterpret_cast<int *>(launch->selected.data),c.block,gpu_stream.s);
            cuda_check(cudaGetLastError());
            cuda_check(cudaEventRecord(launch->done,gpu_stream.s));
        }
        auto project_gpu = [&] {
            if (!submitter) {
                if (submit_core>=0) pin(submit_core,submit_core);
                cuda_check(cudaSetDevice(0));
                ready.store(true);
                while (!go.load()) std::this_thread::yield();
            }
            if (wait_input) gpu_stream.wait();
            if (clock) clock->gpu_ready=now();
            if (c.policy=="cpu") return;
            bool packed=false;
            int pending=0;
            bool copy_pending=false;
            size_t first_window=0;
            if (launch) {
                int granted;
                while ((granted=__atomic_load_n(&launch->offer()->granted,__ATOMIC_ACQUIRE))<0) {
                    if (cpu_finished.load(std::memory_order_acquire) && q.unclaimed_end()==0) return;
                    std::this_thread::yield();
                }
                if (!granted) return;
                cuda_check(cudaEventSynchronize(launch->done));
                q.accept_device_prefix(granted);
                packed=true;
                first_window=permanent/window;
                if (granted<permanent/c.block) first_window=windows.size();
            }
            for (size_t wi=first_window; wi<windows.size(); ++wi) {
                const int base=windows[wi]*window;
                const bool in_permanent=base<permanent;
                const bool in_prefix=base<permanent+resident;
                if (submitter && !open_decode && !in_prefix) break;
                const int device_base=in_permanent?base:in_prefix?base-permanent:resident;
                const char * gpu_up=in_permanent?permanent_up:slot_up.data;
                const char * gpu_gate=in_permanent?permanent_gate:slot_gate.data;

                const bool resident_decode = (in_permanent || (whole_resident && in_prefix)) && columns==1 && (q.dynamic || c.policy=="resident") && c.order=="linear";
                const int available_rows = (in_permanent ? permanent : permanent+resident) - base;

                const int run = merged && in_prefix ? std::min(merged_rows,available_rows) : merged_rows;
                const int span = resident_decode ? (whole_resident ? available_rows : std::min(2048, available_rows)) : run;
                const int page = resident_decode || merged ? span : c.page;
                const int gpu_batch = resident_decode || batch || (open_decode && !in_prefix) ? page/c.block : c.batch;
                if (resident_decode || merged) wi += span/window-1;
                int cursor=base/c.block;
                if (!q.gpu_needed(cursor)) break;
                if (submitter && stage_ready && base==permanent && in_prefix) {
                    if (clock) clock->staged_begin=now();
                    cuda_check(cudaEventSynchronize(stage_ready));
                }
                for (int p=base;p<std::min(base+span,m.rows);p+=page) {
                    if (!q.gpu_needed(cursor)) break;
                    int end=std::min(p+page,gpu_rows);
                    if (c.policy=="dynamic_trim" && !in_prefix) {
                        end=std::min(end,q.unclaimed_end()*c.block);
                        if (end<=p) break;
                    }
                    if (!in_prefix && !open_decode) {
                        const size_t dst=(device_base+p-base)*m.stride, src=p*m.stride, bytes=(end-p)*m.stride;

                        const bool pinned = batch && completion_rows && host_suffix;
                        const size_t suffix_offset = (p-permanent)*m.stride;
                        const char * source = pinned ? host_suffix+suffix_offset : up.data+src;
                        cuda_check(cudaMemcpyAsync(slot_up.data+dst,source,bytes,cudaMemcpyHostToDevice,gpu_stream.s));
                        if (m.matrices==2) {
                            const char * gates = pinned ? host_gate_suffix+suffix_offset : gate.data+src;
                            cuda_check(cudaMemcpyAsync(slot_gate.data+dst,gates,bytes,cudaMemcpyHostToDevice,gpu_stream.s));
                        }

                        if (merged) copy_pending=true;
                        else gpu_stream.wait();
                    }
                    const int complete=end==m.rows?blocks:end/c.block;
                    const bool late_down=defer_extra_down && launch && device_dst && host_suffix;
                    if (open_decode && !in_permanent && packed && ((defer_extra_up && host_input_stream) || late_down)) {

                        RowLaunch * page=free_launch(late_down ? launch : nullptr);
                        if (page && q.offer_page(cursor,complete,page->offer())) {
                            if (clock) {
                                if (!clock->staged_begin) clock->staged_begin=now();
                                ++clock->remote_offers;
                            }
                            const int first=cursor*c.block;
                            const size_t src=(first-permanent)*m.stride;

                            const char * weights=in_prefix ? slot_up.data : host_suffix;
                            const char * gates=in_prefix ? slot_gate.data : host_gate_suffix;
                            cuda_check(cudaMemsetAsync(page->selected.data,0xff,sizeof(int),gpu_stream.s));
                            locality_claim_rows(weights+src,m.matrices==2 ? gates+src : nullptr,dq.data,
                                    (device_dst ? device_dst : mapped_output)+first,
                                    m.k,end-first,m.type,page->mapped_offer,reinterpret_cast<int *>(page->selected.data),
                                    c.block,gpu_stream.s);
                            cuda_check(cudaGetLastError());
                            cuda_check(cudaEventRecord(page->done,gpu_stream.s));
                            int granted;
                            while ((granted=__atomic_load_n(&page->offer()->granted,__ATOMIC_ACQUIRE))<0) {
                                if (cpu_finished.load(std::memory_order_acquire) && q.unclaimed_end()==cursor) return;
                                std::this_thread::yield();
                            }
                            if (!granted) return;
                            q.accept_device_prefix(cursor+granted);
                            cuda_check(cudaEventSynchronize(page->done));
                            if (clock) {
                                clock->gpu_done=now();
                                clock->remote_rows+=granted*c.block;
                                if (!in_prefix) clock->mapped_weight_bytes+=uint64_t(granted)*c.block*m.stride*m.matrices;
                            }
                            cursor+=granted;
                            if (cursor<complete) return;
                            continue;
                        }
                    }
                    while (cursor<complete) {
                        int count=0;
                        while (count<gpu_batch) {
                            int n=q.gpu(cursor+count,complete,completion_rows && submitter ? gpu_batch-count : std::min(c.claim,gpu_batch-count));
                            if (!n) break;
                            count+=n;
                        }
                        if (!count) break;
                        int first=cursor*c.block, last=std::min(m.rows,(cursor+count)*c.block);
                        size_t offset=(device_base+first-base)*m.stride;
                        if (open_decode && !in_prefix) {
                            if (clock && !clock->staged_begin) clock->staged_begin=now();
                            const size_t bytes=(last-first)*m.stride;
                            const size_t src=(first-permanent)*m.stride;
                            cuda_check(cudaMemcpyAsync(slot_up.data+offset,host_suffix+src,bytes,cudaMemcpyHostToDevice,gpu_stream.s));
                            if (m.matrices==2) cuda_check(cudaMemcpyAsync(slot_gate.data+offset,host_gate_suffix+src,bytes,cudaMemcpyHostToDevice,gpu_stream.s));
                        }
                        if (batch) {
                            batch->project(m, gpu_up+offset, m.matrices==2 ? gpu_gate+offset : nullptr,
                                           device_input, result.floats()+first, last-first, columns,
                                           !packed, gpu_stream.s);
                        } else {
                            for (int t=0;t<columns;++t) {
                                char * qcol=dq.data+t*device_qbytes;
                                if (!packed || !c.reuse) locality_quant(device_input+t*m.k,qcol,m.k,m.type,gpu_stream.s);
                                locality_project(gpu_up+offset,m.matrices==2?gpu_gate+offset:nullptr,
                                                 qcol,(device_dst ? device_dst : submitter && mapped_output ? mapped_output : result.floats())+t*m.rows+first,m.k,last-first,m.type,gpu_stream.s);
                            }
                        }
                        if (batch && !packed && start_next_copy) {
                            auto copy=std::exchange(start_next_copy,{});
                            copy();
                        }
                        packed=true;
                        if (!merged || ++pending==2) {
                            gpu_stream.wait();
                            pending=0;
                            copy_pending=false;
                        }
                        if (clock && defer_extra_up) clock->gpu_done=now();
                        cursor+=count;
                    }
                }
            }

            if (pending || copy_pending) gpu_stream.wait();
            if (clock) clock->gpu_done=now();
        };
        std::thread worker;
        std::future<void> submitted;
        if (submitter) {
            if (gpu_rows) submitted=submitter->submit(std::packaged_task<void()>(project_gpu));
        } else {
            worker=std::thread(project_gpu);
            while (!ready.load()) std::this_thread::yield();
        }

        go.store(true);
        if (c.policy!="gpu") {
            if (missing_host_rows) {
                cuda_check(cudaMemcpy2DAsync(host_input,m.k*sizeof(float),device_input,m.k*sizeof(float),
                                             missing_host_rows*sizeof(float),columns,cudaMemcpyDeviceToHost,host_stream.s));
                host_stream.wait();
            }
            if (host_input_stream) cuda_check(cudaStreamSynchronize(*host_input_stream));
            if (clock) clock->cpu_input=now();
            auto quantize_column = [&](int t) {
                ggml_get_type_traits_cpu(trait->vec_dot_type)->from_float(host_input+t*m.k,cpu_q.data()+t*host_qbytes,m.k);
            };
            const bool parallel_pack = batch && c.reuse && c.engine=="team";
            if (c.reuse && !parallel_pack)
                for (int t=0;t<columns;++t) quantize_column(t);
            if (device_dst && completion_rows) {

                const int batch_blocks=omp_get_max_threads();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                const bool four_q5=m.type==GGML_TYPE_Q5_0 && c.block%4==0 && m.rows%4==0 &&
                        __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vl") &&
                        __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("f16c") && __builtin_cpu_supports("fma");
#endif
                int first=0;
                for (;;) {
                    const bool waiting = launch && first>0 &&
                            !__atomic_load_n(&launch->offer()->started,__ATOMIC_ACQUIRE);
                    int limit=waiting ? 4*batch_blocks : batch_blocks;
                    if (defer_extra_down && launch) {

                        if (first==0) limit=std::max(1,blocks/2);
                        else if (waiting) limit=first;
                    }
                    const int count=q.cpu(limit,first,-1);
                    if (!count) break;
                    const int begin=first*c.block, end=std::min(m.rows,(first+count)*c.block);
                    auto copy=[&] {
                        return cudaMemcpyAsync(device_dst+begin,cpu_out.floats()+begin,
                                               (end-begin)*sizeof(float),cudaMemcpyHostToDevice,host_stream.s);
                    };
                    const auto submit=clock ? now() : 0;
                    if (delivery_fence) {
                        delivery_fence->arm(host_stream.s);
                        const auto status=copy();
                        if (status!=cudaSuccess) delivery_fence->publish();
                        cuda_check(status);
                        if (begin==0 && queued_last_copy) queued_last_copy();
                    }
                    const auto math=clock ? now() : 0;
                    #pragma omp parallel for schedule(static)
                    for (int row=begin;row<end;row+=16) {
                        const int limit=std::min(row+16,end);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                        if (four_q5) {
                            for (int r=row;r<limit;r+=4)
                                q5_down_four(m.k,up.data+r*m.stride,cpu_q.data(),cpu_out.floats()+r);
                            continue;
                        }
#endif
                        cpu_tile(row,limit-row,cpu_q.data(),cpu_out.floats());
                    }
                    const auto send=now();
                    if (clock) {
                        clock->down_submit_ns+=math-submit;
                        clock->down_math_ns+=send-math;
                        clock->cpu_computed=send;
                    }
                    if (delivery_fence) delivery_fence->publish();
                    else cuda_check(copy());
                    host_stream.wait();
                    if (clock) {
                        clock->delivery_ns+=now()-send;
                        ++clock->delivered_batches;
                    }
                }
            } else if (c.engine=="team") {
                #pragma omp parallel
                {
                    if (parallel_pack) {
                        #pragma omp for schedule(static)
                        for (int t=0;t<columns;++t) quantize_column(t);
                    }
                    consume_cpu(c,q,true,host_input,columns,cpu_batch,batch);
                }
            } else consume_cpu(c,q,false,host_input,columns,cpu_batch,batch);
            if (clock && !clock->cpu_computed) clock->cpu_computed=now();
            cpu_first=std::min(m.rows,q.back*c.block);
            if (deliver_to_gpu && !(device_dst && completion_rows) && cpu_first<m.rows) {
                cuda_check(cudaMemcpy2DAsync((device_dst ? device_dst : result.floats())+cpu_first,m.rows*sizeof(float),cpu_out.floats()+cpu_first,
                    m.rows*sizeof(float),(m.rows-cpu_first)*sizeof(float),columns,cudaMemcpyHostToDevice,host_stream.s));
                host_stream.wait();
            }
        } else cpu_first=m.rows;
        cpu_finished.store(true,std::memory_order_release);
        if (clock) clock->cpu_done=now();
        if (submitter) {
            if (submitted.valid()) {
                if (completion_rows && q.dynamic && cpu_first==0 && submitter->cancel_pending()) {
                    if (clock) clock->cancelled=true;
                } else submitted.get();
            }
        } else worker.join();
        if (launch && clock) {
            clock->first_grant=std::min(cpu_first,permanent);
            clock->empty_pending=cpu_first==0 && !launch->available();
        }
    }
};
