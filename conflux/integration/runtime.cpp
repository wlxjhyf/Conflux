#include "runtime.h"
#include "prefill.h"
#include "../ffn/locality/channel-projection.hpp"
#include <unistd.h>
#include <condition_variable>
#include <fstream>

struct HostRegistration {
    std::vector<void *> owned;
    HostRegistration(const ggml_tensor * up,const ggml_tensor * gate,const ggml_tensor * down) {
        const long page=sysconf(_SC_PAGESIZE);
        check(page>0,"cannot determine page size");
        std::vector<std::pair<uintptr_t,uintptr_t>> ranges,merged;
        for (const auto * w : {up,gate,down}) {
            const uintptr_t begin=reinterpret_cast<uintptr_t>(w->data);
            ranges.emplace_back(begin/page*page,(begin+ggml_nbytes(w)+page-1)/page*page);
        }
        std::sort(ranges.begin(),ranges.end());
        for (auto r:ranges) {
            if (!merged.empty() && r.first<=merged.back().second)
                merged.back().second=std::max(merged.back().second,r.second);
            else merged.push_back(r);
        }
        owned.reserve(merged.size());
        for (auto r:merged) {
            auto * begin=reinterpret_cast<void *>(r.first);
            auto status=cudaHostRegister(begin,r.second-r.first,cudaHostRegisterReadOnly);
            if (status==cudaSuccess) owned.push_back(begin);
            else (void)cudaGetLastError();
        }
        std::fprintf(stderr,"Conflux FFN: borrowing GGML host weights, registered %zu/%zu ranges\n",owned.size(),merged.size());
    }
    ~HostRegistration() { for (void * addr:owned) cudaHostUnregister(addr); }
};

struct PrefillProjection final : BatchProjection {
    Buffer packed, gate;
    std::unique_ptr<void, decltype(&conflux_mmq_destroy)> ctx;

    PrefillProjection(int k, int columns, int page) :
        packed(conflux_mmq_bytes(k, columns), false), gate(size_t(page)*columns*sizeof(float), false),
        ctx(conflux_mmq_create(), conflux_mmq_destroy) {}

    bool cpu_down(const Model & m, const char * weights, const char * input,
                  float * out, int rows, int columns) override {
        if (m.type!=GGML_TYPE_Q5_0 && m.type!=GGML_TYPE_Q8_0) return false;
        cpu_matmul(m, weights, input, GGML_TYPE_Q8_0, out, rows, columns, 1, nullptr);
        return true;
    }

    static void cpu_matmul(const Model & m, const char * weights, const void * input,
                           ggml_type input_type, float * out, int rows, int columns,
                           int threads, ggml_threadpool * pool) {
        thread_local ggml_context_ptr meta(ggml_init({
            4*ggml_tensor_overhead()+ggml_graph_overhead_custom(8,false), nullptr, true}));
        ggml_reset(meta.get());
        auto * w=ggml_new_tensor_2d(meta.get(),m.type,m.k,rows);
        auto * x=ggml_new_tensor_2d(meta.get(),input_type,m.k,columns);
        auto * y=ggml_mul_mat(meta.get(),w,x);
        w->data=const_cast<char *>(weights);
        x->data=const_cast<void *>(input);
        y->data=out;
        y->nb[1]=m.rows*sizeof(float);
        y->nb[2]=y->nb[3]=y->nb[1]*columns;
        auto * graph=ggml_new_graph_custom(meta.get(),8,false);
        ggml_build_forward_expand(graph,y);
        auto plan=ggml_graph_plan(graph,threads,pool);
        thread_local std::vector<uint8_t> work;
        work.resize(plan.work_size);
        plan.work_data=work.data();
        check(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS,"CPU down projection");
    }

    void project(const Model & m, const char * up, const char * g, const float * x, float * out,
                 int rows, int columns, bool pack, cudaStream_t stream) override {
        if (pack) conflux_mmq_pack(x, packed.data, m.type, m.k, columns, stream);
        conflux_mmq_project(ctx.get(), up, g, packed.data, out, gate.floats(), m.type,
                            m.k, rows, columns, m.rows, stream);
    }
};

struct conflux_ffn_runtime {
    bool full;
    const int channel_cut=full && std::getenv("CONFLUX_DECODE_CHANNELS") ? std::stoi(std::getenv("CONFLUX_DECODE_CHANNELS")) : 0;
    const std::string legacy_decode = std::getenv("CONFLUX_DECODE_MODE") ? std::getenv("CONFLUX_DECODE_MODE") : "";
    const std::string row_mode = [this]() -> std::string {
        if (!full) return {};
        if (const char * mode=std::getenv("CONFLUX_ROW_DELIVERY")) return mode;
        return channel_cut || !legacy_decode.empty() ? "" : "dynamic";
    }();
    const std::string claim_mode = std::getenv("CONFLUX_DEVICE_CLAIM") ? std::getenv("CONFLUX_DEVICE_CLAIM") : "auto";
    const std::string decode_mode = row_mode.empty() ? legacy_decode : "whole";
    const bool adaptive_decode = row_mode=="dynamic" ||
            (row_mode.empty() && decode_mode=="whole" && std::getenv("CONFLUX_ADAPT"));
    static bool option(const char * name, bool fallback) {
        const char * value = std::getenv(name);
        return value ? std::strcmp(value, "1") == 0 : fallback;
    }

    const bool defer_requested = claim_mode == "auto" && option("CONFLUX_DECODE_DEFER_DOWN", false);
    const bool whole_down = row_mode == "dynamic" &&
            option("CONFLUX_WHOLE_DOWN", claim_mode == "auto" && !defer_requested);
    const bool defer_down = row_mode == "dynamic" && !whole_down && defer_requested;
    const bool cache_up_first = whole_down && option("CONFLUX_CACHE_UP_FIRST", true);
    std::vector<std::unique_ptr<Buffer>> whole_down_weights;
    std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> whole_down_pool{nullptr, ggml_threadpool_free};
    int whole_down_threads = 0;

    std::vector<size_t> down_queue;
    size_t down_offset = 0;
    cudaEvent_t down_chunk_ready = nullptr;
    const int resident_pct;
    const int staging_depth;
    const int columns;
    std::mutex mutex;
    HostRegistration registration;
    Projection up, down;
    Buffer next_u, next_g, next_d;
    cudaEvent_t next_up_ready=nullptr, next_down_ready=nullptr;
    Config uconf, dconf;
    Config prefill_up_conf, prefill_down_conf;

    struct Prefix {
        Buffer up, gate, down, gpu_up, gpu_down, channel_gate;
        std::unique_ptr<Buffer> gpu_gate;
        Prefix(conflux_weights w,int u,int d,int cut,bool stream_gate,int host_up_rows,int host_down_rows) :
            up(host_up_rows*w.up->nb[1],true), gate(host_up_rows*w.gate->nb[1],true), down(host_down_rows*w.down->nb[1],true),
            gpu_up(u*w.up->nb[1],false),
            gpu_down(std::max(d*w.down->nb[1],size_t(w.down->ne[1])*ggml_row_size(w.down->type,cut)),false),
            channel_gate(stream_gate?cut*w.gate->nb[1]:0,true),gpu_gate(std::make_unique<Buffer>(u*w.gate->nb[1],false)) {
            auto prepare=[](const ggml_tensor * w,Buffer & tmp,Buffer & gpu,int rows,int extra) {
                size_t bytes=rows*w->nb[1];
                if (bytes) cuda_check(cudaMemcpy(gpu.data,w->data,bytes,cudaMemcpyHostToDevice));
                std::memcpy(tmp.data,static_cast<const char *>(w->data)+bytes,extra*w->nb[1]);
            };
            prepare(w.up,up,gpu_up,u,host_up_rows);
            if (stream_gate) std::memcpy(channel_gate.data,w.gate->data,cut*w.gate->nb[1]);
            prepare(w.gate,gate,*gpu_gate,u,host_up_rows);
            prepare(w.down,down,gpu_down,d,host_down_rows);
        }
    };
    struct Layer { conflux_ffn_runtime * state; int index; };
    std::vector<Layer> bindings;
    std::vector<conflux_weights> weights;
    std::vector<std::unique_ptr<Prefix>> prefix;
    const bool stream_gate=channel_cut && std::getenv("CONFLUX_STREAM_GATE");
    std::unique_ptr<Buffer> channel_bank, channel_partial;
    cudaEvent_t gate_consumed=nullptr, gate_ready=nullptr;
    bool channel_layout=false;
    int gate_layer=-1;
    const char * pressure_file = std::getenv("CONFLUX_GATE_PRESSURE_FILE");
    std::vector<std::unique_ptr<Buffer>> host_gate_cache;
    bool gates_on_host = false;

    void update_gate_cache() {
        char signal = 0;
        std::ifstream(pressure_file).get(signal);
        const bool shrink = signal == '1';
        if (gates_on_host == shrink) return;
        const size_t bytes = up.permanent * up.m.stride;
        up.gpu_stream.wait();
        for (size_t layer=0; layer<host_gate_cache.size(); ++layer) {
            auto & gpu = prefix[layer]->gpu_gate;
            if (shrink) {
                gpu.reset();
            } else {
                gpu = std::make_unique<Buffer>(bytes, false);
                cuda_check(cudaMemcpy(gpu->data,host_gate_cache[layer]->data,bytes,cudaMemcpyHostToDevice));
            }
        }
        gates_on_host = shrink;
    }
    int prior_up=2048, prior_down=512;
    const int decode_depth=std::getenv("CONFLUX_DECODE_DEPTH") ?
            std::clamp(std::stoi(std::getenv("CONFLUX_DECODE_DEPTH")),1,staging_depth) : staging_depth;
    const int batch_workers=std::getenv("CONFLUX_PREFILL_WORKERS") ?
            std::stoi(std::getenv("CONFLUX_PREFILL_WORKERS")) : 31;
    const int decode_workers = std::getenv("CONFLUX_DECODE_WORKERS") ? std::atoi(std::getenv("CONFLUX_DECODE_WORKERS")) : 31;
    const bool stage_extra = std::getenv("CONFLUX_PREFETCH") != nullptr;
    std::unique_ptr<PrefillProjection> prefill;
    std::unique_ptr<DecodeSubmitter> decode_submitter;
    Stream transfer;
    int loaded=0, next_up=2048, next_down=512;
    uint64_t generation=0;
    bool pair, ahead, guided, cpu_only;
    const bool keep_worker = true;
    std::thread worker;
    std::mutex submission, mailbox;
    std::condition_variable changed;
    bool stop=false, downstream_queued=false;
    cudaEvent_t last_delivery=nullptr;
    ggml_tensor * output=nullptr;
    const ggml_tensor * input=nullptr;
    cudaEvent_t device_input_ready=nullptr;
    cudaStream_t job_stream=nullptr;
    bool job_input_queued=false;
    int job_layer=0;

    static int resident_percent(bool full) {
        if (!full) return 0;
        const char * option=std::getenv("LLAMA_CONFLUX_RESIDENT_PCT");
        if (!option) return 25;
        size_t parsed=0;
        int pct=std::stoi(option,&parsed);
        check(parsed==std::strlen(option) && pct>=0 && pct<=90,"invalid resident percent");
        return pct;
    }

    static int row_staging_depth(const conflux_weights & w,int pct,const std::string & mode) {
        if (mode!="dynamic" || std::getenv("CONFLUX_STAGING_DEPTH")) return prefetch_depth();
        const auto host_rows=[pct](const ggml_tensor * weights,int page) {
            const int rows=weights->ne[1];
            return rows-rows*pct/100/page*page;
        };
        return std::max(1,std::min({4,host_rows(w.up,512)/2048,host_rows(w.down,128)/512}));
    }

    conflux_ffn_runtime(const conflux_weights * layers, int count, const std::string & mode) :
        full(mode=="full-guided"),resident_pct(resident_percent(full)),
        staging_depth(row_staging_depth(layers[0],resident_pct,row_mode)),columns(full ? 512 : 8),
        registration(layers[0].up,layers[0].gate,layers[0].down), up(layers[0].up,layers[0].gate,2048,columns,staging_depth),down(layers[0].down,nullptr,512,columns,staging_depth),
        next_u(mode=="full-guided" ? up.slot*up.m.stride : 0,false),
        next_g(mode=="full-guided" ? up.slot*up.m.stride : 0,false),
        next_d(mode=="full-guided" ? down.slot*down.m.stride : 0,false),
        uconf{"up","dynamic","linear","team",32,512,1,4,true,20},
        dconf{"down","dynamic","linear","team",32,128,1,4,true,up.m.k==5120?10:20},
        weights(layers,layers+count),pair(count>1),ahead(true),guided(true),cpu_only(false) {
        check(full,"invalid Conflux FFN mode");
        if (full) {
            prefill_up_conf = uconf;
            prefill_down_conf = dconf;

            prefill_up_conf.block = prefill_down_conf.block = 8;
            cuda_check(cudaEventCreateWithFlags(&up.stage_ready,cudaEventDisableTiming));
            cuda_check(cudaEventCreateWithFlags(&down.stage_ready,cudaEventDisableTiming));
            cuda_check(cudaEventCreateWithFlags(&next_up_ready,cudaEventDisableTiming));
            cuda_check(cudaEventCreateWithFlags(&next_down_ready,cudaEventDisableTiming));
        }
        check(row_mode.empty() || ((row_mode=="fixed" || row_mode=="dynamic") && !channel_cut),"invalid row delivery mode");
        if (!row_mode.empty()) {
            cuda_check(cudaEventCreateWithFlags(&device_input_ready,cudaEventDisableTiming));
            std::fprintf(stderr,"Conflux decode: %s output rows, %d layers, block=%d, staging depth=%d\n",
                         row_mode.c_str(),count,uconf.block,decode_depth);
        }
        if (row_mode=="dynamic") {
            check(claim_mode=="auto" || claim_mode=="off" || claim_mode=="down" || claim_mode=="both","invalid device claim mode");
            if (!whole_down) {
                if (claim_mode!="off") down.enable_device_claim();
                auto fence=std::make_unique<RowCopyFence>(down.host_stream.s);
                if (fence->wait_value) down.delivery_fence=std::move(fence);
            }
            if (claim_mode=="both" || claim_mode=="auto") up.enable_device_claim();
            std::fprintf(stderr, "Conflux FFN: decode Down=%s, cache Up/Gate first=%d, prefill group=%d pages\n",
                         whole_down ? "whole" : defer_down ? "deferred" : "split", cache_up_first, prefill_page_group(columns));
        }
        if (full && !decode_mode.empty()) {
            for (auto * p : {&up,&down}) {
                cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void **>(&p->mapped_output),p->cpu_out.data,0));
                if (p==&up) cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void **>(&p->mapped_input),p->hx.data,0));
                p->whole_resident = decode_mode == "whole";
                p->completion_rows = row_mode=="dynamic";
            }
        }
        if (channel_cut && !up.mapped_input)
            cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void **>(&up.mapped_input),up.hx.data,0));
        for (int i=0;i<count;++i) bindings.push_back({this,i});
        if (pair) {
            up.permanent=up.m.rows*resident_pct/100/512*512;
            down.permanent=down.m.rows*resident_pct/100/128*128;
            if (channel_cut) {
                check(channel_cut>0 && channel_cut%512==0 && channel_cut<up.m.rows,"unaligned channel cut");
                up.permanent=channel_cut;
                down.permanent=(down.m.rows*channel_cut/up.m.rows)/128*128;
                channel_partial=std::make_unique<Buffer>(down.m.rows*sizeof(float),true);
                if (stream_gate) {
                    channel_bank=std::make_unique<Buffer>(channel_cut*up.m.stride,false);
                    cuda_check(cudaEventCreateWithFlags(&gate_consumed,cudaEventDisableTiming));
                    cuda_check(cudaEventCreateWithFlags(&gate_ready,cudaEventDisableTiming));
                }
            }
            check(up.permanent+staging_depth*2048<=up.m.rows && down.permanent+staging_depth*512<=down.m.rows,"resident budget too large");
            size_t total=whole_down ? cache_down_matrices() : 0;
            for (auto w:weights) {
                Model u(w.up,w.gate),d(w.down,nullptr);
                check(u.k==up.m.k && u.rows==up.m.rows && u.type==up.m.type &&
                      d.k==down.m.k && d.rows==down.m.rows && d.stride<=down.m.stride &&
                      ggml_get_type_traits_cpu(d.type)->vec_dot_type==down.trait->vec_dot_type,
                      "incompatible shared FFN workspace");
                const int host_up_rows=up.completion_rows ? u.rows-up.permanent : staging_depth*2048;
                const int host_down_rows=down.completion_rows ? d.rows-down.permanent : staging_depth*512;
                prefix.push_back(std::make_unique<Prefix>(w,up.permanent,down.permanent,channel_cut,stream_gate,host_up_rows,host_down_rows));
                total+=2*up.permanent*u.stride+down.permanent*d.stride;
            }
            if (pressure_file) {
                const size_t bytes = up.permanent * up.m.stride;
                const size_t layers_to_move = std::min(weights.size(), ((size_t(768) << 20) + bytes-1) / bytes);
                for (size_t i=0; i<layers_to_move; ++i) {
                    auto host = std::make_unique<Buffer>(bytes,true);
                    std::memcpy(host->data,weights[i].gate->data,bytes);
                    host_gate_cache.push_back(std::move(host));
                }
            }
            if (full) {
                loaded=-1;
                prefill=std::make_unique<PrefillProjection>(std::max(up.m.k,down.m.k),columns,prefill_page_group(columns)*uconf.page);
                std::fprintf(stderr,"Conflux permanent FFN weights: %zu bytes, rows %d/%d per layer\n",
                             total,up.permanent,down.permanent);
            }
        }
        check(up.m.k==down.m.rows && up.m.rows==down.m.k,"incompatible FFN shape");
    }

    ~conflux_ffn_runtime() {
        if (worker.joinable()) {
            {
                std::unique_lock<std::mutex> lock(mailbox);
                changed.wait(lock,[this] { return !output; });
                stop=true;
            }
            changed.notify_one();
            worker.join();
        }
        if (pair) cudaStreamSynchronize(transfer.s);
        if (device_input_ready) cudaEventDestroy(device_input_ready);
        if (down_chunk_ready) cudaEventDestroy(down_chunk_ready);
        if (last_delivery) cudaEventDestroy(last_delivery);
        if (gate_ready) cudaEventDestroy(gate_ready);
        if (gate_consumed) cudaEventDestroy(gate_consumed);
        if (next_up_ready) cudaEventDestroy(next_up_ready);
        if (next_down_ready) cudaEventDestroy(next_down_ready);
        if (up.stage_ready) cudaEventDestroy(up.stage_ready);
        if (down.stage_ready) cudaEventDestroy(down.stage_ready);
    }

    size_t cache_down_matrices() {
        size_t budget = 0;
        for (const auto & w : weights) budget += down.permanent * w.down->nb[1];
        const char * value = std::getenv("CONFLUX_DOWN_CACHE_MIB");
        size_t reserve = 0;
        if (value && cache_up_first) {
            size_t parsed = 0;
            const int mib = std::stoi(value, &parsed);
            check(mib >= 0 && parsed == std::strlen(value), "invalid Down cache size");
            reserve = std::min(budget, size_t(mib) << 20);
        }
        if (cache_up_first) {
            const size_t page_bytes = weights.size() * 512 * 2 * up.m.stride;
            const int free_pages = (up.m.rows - up.permanent - staging_depth * 2048) / 512;
            const int pages = std::min<size_t>(free_pages, (budget - reserve) / page_bytes);
            up.permanent += pages * 512;
            budget -= pages * page_bytes;
        }
        down.permanent = 0;
        whole_down_weights.resize(weights.size());
        std::vector<size_t> order(weights.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return ggml_nbytes(weights[a].down) < ggml_nbytes(weights[b].down);
        });
        size_t used = 0;
        for (size_t layer : order) {
            const auto * weight = weights[layer].down;
            const size_t bytes = ggml_nbytes(weight);
            if (bytes > budget - used) break;
            auto buffer = std::make_unique<Buffer>(bytes, false);
            if (reserve) down_queue.push_back(layer);
            else cuda_check(cudaMemcpy(buffer->data, weight->data, bytes, cudaMemcpyHostToDevice));
            whole_down_weights[layer] = std::move(buffer);
            used += bytes;
            std::fprintf(stderr, "whole-down %s layer %zu bytes %zu\n", reserve ? "reserved" : "resident", layer, bytes);
        }
        if (!down_queue.empty()) {
            std::reverse(down_queue.begin(), down_queue.end());
            cuda_check(cudaEventCreateWithFlags(&down_chunk_ready, cudaEventDisableTiming));
        }
        return used;
    }

    size_t fill_down_cache(bool available) {
        if (down_queue.empty()) return 0;
        size_t layer = down_queue.back();
        if (down_offset) {
            const auto status = cudaEventQuery(down_chunk_ready);
            if (status == cudaErrorNotReady) return 0;
            cuda_check(status);
            if (down_offset == ggml_nbytes(weights[layer].down)) {
                down_offset = 0;
                down_queue.pop_back();
                if (down_queue.empty()) return 0;
                layer = down_queue.back();
            }
        }
        if (!available) return 0;
        const auto status = cudaStreamQuery(transfer.s);
        if (status == cudaErrorNotReady) return 0;
        cuda_check(status);
        const size_t bytes = std::min<size_t>(16 << 20, ggml_nbytes(weights[layer].down) - down_offset);
        cuda_check(cudaMemcpyAsync(whole_down_weights[layer]->data + down_offset, prefix[layer]->down.data + down_offset,
                                   bytes, cudaMemcpyHostToDevice, transfer.s));
        cuda_check(cudaEventRecord(down_chunk_ready, transfer.s));
        down_offset += bytes;
        return bytes;
    }

    int run_whole_down(size_t layer, bool gpu_available, float * output, cudaStream_t producer, StageClock & clock) {
        clock.start = clock.dispatched = clock.cpu_input = clock.gpu_ready = now();
        if (!last_delivery) cuda_check(cudaEventCreateWithFlags(&last_delivery, cudaEventDisableTiming));
        const bool gpu = gpu_available && whole_down_weights[layer] &&
                std::find(down_queue.begin(), down_queue.end(), layer) == down_queue.end();
        if (gpu) {
            clock.cpu_done = clock.cpu_computed = clock.start;
            locality_quant(up.mapped_output, down.dq.data, down.m.k, down.m.type, producer);
            locality_project(whole_down_weights[layer]->data, nullptr, down.dq.data, output,
                             down.m.k, down.m.rows, down.m.type, producer);
            cuda_check(cudaGetLastError());
            cuda_check(cudaEventRecord(last_delivery, producer));
        } else {
            const int threads = omp_get_max_threads();
            if (threads != whole_down_threads) {
                auto params = ggml_threadpool_params_default(threads);
                whole_down_pool.reset(ggml_threadpool_new(&params));
                whole_down_threads = threads;
            }
            PrefillProjection::cpu_matmul(down.m, down.up.data, up.cpu_out.data, GGML_TYPE_F32,
                                         down.cpu_out.floats(), down.m.rows, 1, threads, whole_down_pool.get());
            clock.cpu_computed = now();
            clock.down_math_ns = clock.cpu_computed - clock.start;
            cuda_check(cudaMemcpyAsync(output, down.cpu_out.data, down.m.rows * sizeof(float),
                                       cudaMemcpyHostToDevice, down.host_stream.s));
            cuda_check(cudaEventRecord(last_delivery, down.host_stream.s));
            cuda_check(cudaStreamWaitEvent(producer, last_delivery, 0));
        }
        {
            std::lock_guard<std::mutex> lock(mailbox);
            downstream_queued = true;
            changed.notify_all();
        }
        cuda_check(cudaEventSynchronize(last_delivery));
        if (gpu) {
            clock.gpu_done = now();
            return down.m.rows;
        }
        clock.cpu_done = now();
        clock.delivery_ns = clock.cpu_done - clock.cpu_computed;
        clock.delivered_batches = 1;
        return 0;
    }

    void stage_up(int layer,int u) {
        const auto & p=*prefix[layer];
        const size_t bytes=u*up.m.stride;
        if (bytes) {
            cuda_check(cudaMemcpyAsync(up.slot_up.data,p.up.data,bytes,cudaMemcpyHostToDevice,transfer.s));
            cuda_check(cudaMemcpyAsync(up.slot_gate.data,p.gate.data,bytes,cudaMemcpyHostToDevice,transfer.s));
        }
        if (up.stage_ready) cuda_check(cudaEventRecord(up.stage_ready,transfer.s));
    }

    uint64_t load(int layer, int u, int d) {
        const auto & p=*prefix[layer];
        size_t ub=u*up.m.stride, db=d*weights[layer].down->nb[1];
        stage_up(layer,u);
        if (db) cuda_check(cudaMemcpyAsync(down.slot_up.data,p.down.data,db,cudaMemcpyHostToDevice,transfer.s));
        if (down.stage_ready) cuda_check(cudaEventRecord(down.stage_ready,transfer.s));
        loaded=layer;
        up.resident=u;
        down.resident=d;
        ++generation;
        return 2*ub+db;
    }

    uint64_t copy_next_bank(int layer,int u,int d) {
        const auto & p=*prefix[layer];
        const size_t ub=u*up.m.stride, db=d*weights[layer].down->nb[1];
        cuda_check(cudaMemcpyAsync(next_u.data,p.up.data,ub,cudaMemcpyHostToDevice,transfer.s));
        cuda_check(cudaMemcpyAsync(next_g.data,p.gate.data,ub,cudaMemcpyHostToDevice,transfer.s));
        cuda_check(cudaEventRecord(next_up_ready,transfer.s));
        cuda_check(cudaMemcpyAsync(next_d.data,p.down.data,db,cudaMemcpyHostToDevice,transfer.s));
        cuda_check(cudaEventRecord(next_down_ready,transfer.s));
        return 2*ub+db;
    }

    void use_next_bank(int layer,int u,int d) {
        std::swap(up.slot_up.data,next_u.data);
        std::swap(up.slot_gate.data,next_g.data);
        std::swap(down.slot_up.data,next_d.data);
        std::swap(up.stage_ready,next_up_ready);
        std::swap(down.stage_ready,next_down_ready);
        loaded=layer;
        up.resident=u;
        down.resident=d;
        ++generation;
    }

    void set_channel_layout(bool decode) {
        transfer.wait();
        std::vector<char> packed;
        for (size_t i=0;i<weights.size();++i) {
            const auto & w=weights[i];
            auto & p=*prefix[i];
            const size_t gb=channel_cut*up.m.stride;
            if (decode) {
                if (stream_gate) p.gpu_gate.reset();
                const auto stride=ggml_row_size(w.down->type,channel_cut);
                packed.resize(w.down->ne[1]*stride);
                for (int row=0;row<w.down->ne[1];++row)
                    std::memcpy(packed.data()+row*stride,static_cast<const char *>(w.down->data)+row*w.down->nb[1],stride);
                cuda_check(cudaMemcpy(p.gpu_down.data,packed.data(),packed.size(),cudaMemcpyHostToDevice));
            } else {
                if (stream_gate) {
                    p.gpu_gate=std::make_unique<Buffer>(gb,false);
                    cuda_check(cudaMemcpy(p.gpu_gate->data,p.channel_gate.data,gb,cudaMemcpyHostToDevice));
                }
                cuda_check(cudaMemcpy(p.gpu_down.data,w.down->data,down.permanent*w.down->nb[1],cudaMemcpyHostToDevice));
            }
        }
        channel_layout=decode;
        gate_layer=loaded=-1;
        prior_up=next_up=2048;
        prior_down=next_down=512;
    }

    void copy_channel_gate(int layer) {
        cuda_check(cudaMemcpyAsync(channel_bank->data,prefix[layer]->channel_gate.data,
                                   channel_cut*up.m.stride,cudaMemcpyHostToDevice,transfer.s));
        cuda_check(cudaEventRecord(gate_ready,transfer.s));
        gate_layer=layer;
    }

    void compute_channels(ggml_tensor * dst,const ggml_tensor * src,int layer,int last) {
        if (!decode_submitter) decode_submitter=std::make_unique<DecodeSubmitter>(last);
        auto & p=*prefix[layer];
        const auto stream=up.gpu_stream.s;
        std::memcpy(up.hx.data,src->data,up.m.k*sizeof(float));
        const bool cold_gate=stream_gate && gate_layer!=layer;
        if (cold_gate) copy_channel_gate(layer);
        auto job=decode_submitter->submit(std::packaged_task<void()>([&] {
            if (stream_gate) cuda_check(cudaStreamWaitEvent(stream,gate_ready,0));
            locality_quant(up.mapped_input,up.dq.data,up.m.k,up.m.type,stream);
            locality_project(p.gpu_up.data,stream_gate?channel_bank->data:p.gpu_gate->data,up.dq.data,
                             up.result.floats(),up.m.k,channel_cut,up.m.type,stream);
            if (stream_gate) cuda_check(cudaEventRecord(gate_consumed,stream));
            channel_gpu_down(down,p.gpu_down.data,up.result.floats(),channel_cut,stream);
            cuda_check(cudaMemcpyAsync(channel_partial->data,down.result.data,down.m.rows*sizeof(float),
                                       cudaMemcpyDeviceToHost,stream));
            if (stream_gate) {
                cuda_check(cudaStreamWaitEvent(transfer.s,gate_consumed,0));
                copy_channel_gate((layer+1)%weights.size());
            }
            up.gpu_stream.wait();
        }));
        channel_cpu_up(up,channel_cut);
        channel_cpu_down(down,up.cpu_out.floats(),channel_cut,0);
        job.get();
        float * y=static_cast<float *>(dst->data);
        for (int i=0;i<down.m.rows;++i) y[i]=down.cpu_out.floats()[i]+channel_partial->floats()[i];
    }

    void compute(ggml_tensor * dst,const ggml_tensor * src,int layer,cudaStream_t producer=nullptr) {
        const int width=up.m.k;
        check(src->type==GGML_TYPE_F32 && dst->type==GGML_TYPE_F32 && src->ne[0]==width &&
              ggml_are_same_shape(src,dst) && ggml_is_contiguous(src) && ggml_is_contiguous(dst),"FFN layout");
        std::lock_guard<std::mutex> guard(mutex);
        cuda_check(cudaSetDevice(0));
        cpu_set_t allowed;
        check(sched_getaffinity(0,sizeof(allowed),&allowed)==0,"cannot read CPU affinity");
        int last=-1;
        for (int i=0;i<CPU_SETSIZE;++i) if (CPU_ISSET(i,&allowed)) last=i;
        int available=CPU_COUNT(&allowed);
        int workers=std::max(1,available-1);
        if (full) workers=std::min(workers,ggml_nrows(src)==1 ? decode_workers : batch_workers);
        if (!full) workers=std::min(15,workers);

        if (full && available>1) {
            cpu_set_t compute=allowed;
            CPU_CLR(last,&compute);
            check(sched_setaffinity(0,sizeof(compute),&compute)==0,"cannot reserve submission core");
        }
        up.submit_core=down.submit_core=last;
        omp_set_dynamic(0); omp_set_num_threads(workers);
        if (pressure_file && ggml_nrows(src)>1) update_gate_cache();
        const int64_t tokens=ggml_nrows(src);
        const bool on_device=!row_mode.empty() && tokens==1 && dst->buffer && !ggml_backend_buffer_is_host(dst->buffer);
        const bool use_whole_down = on_device && whole_down;
        if (pair) {
            auto w=weights[layer];
            up.permanent_up=prefix[layer]->gpu_up.data;

            down.permanent_up=prefix[layer]->gpu_down.data;
            down.m=Model(w.down,nullptr);
            down.trait=ggml_get_type_traits_cpu(down.m.type);
            up.up.data=static_cast<char *>(w.up->data);
            up.gate.data=static_cast<char *>(w.gate->data);
            down.up.data=static_cast<char *>(w.down->data);
            up.host_suffix=prefix[layer]->up.data;
            up.host_gate_suffix=prefix[layer]->gate.data;
            down.host_suffix=prefix[layer]->down.data;
            if (channel_cut) {
                const bool decode=ggml_nrows(src)==1;
                if (channel_layout!=decode) set_channel_layout(decode);
                if (decode) {
                    compute_channels(dst,src,layer,last);
                    if (available>1) check(sched_setaffinity(0,sizeof(allowed),&allowed)==0,"restore coordinator affinity");
                    return;
                }
            }
            if (prefix[layer]->gpu_gate) up.permanent_gate=prefix[layer]->gpu_gate->data;
            else { void * alias=nullptr; cuda_check(cudaHostGetDevicePointer(&alias,host_gate_cache[layer]->data,0)); up.permanent_gate=static_cast<char *>(alias); }
            if (loaded!=layer) load(layer,layer?next_up:2048,use_whole_down ? 0 : (layer?next_down:512));
            if (!(full && ggml_nrows(src)==1 && !decode_mode.empty())) {
            cudaEvent_t ready;
            cuda_check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
            cuda_check(cudaEventRecord(ready,transfer.s));
            cuda_check(cudaStreamWaitEvent(up.gpu_stream.s,ready,0));
            cuda_check(cudaStreamWaitEvent(down.gpu_stream.s,ready,0));
            cuda_check(cudaEventDestroy(ready));
            }
        }
        if (full && generation<=1) {
            std::fprintf(stderr,"Conflux CPU workers=%d submission_cpu=%d allowed=%d\n",workers,last,available);
        }
        const size_t pitch=width*sizeof(float);
        const int tile = tokens >= 16 ? columns : 8;
        for (int64_t t=0;t<tokens;t+=tile) {
            int n=std::min<int64_t>(tile,tokens-t);
            const float * x=static_cast<const float *>(src->data)+t*width;
            float * y=static_cast<float *>(dst->data)+t*width;
            RowLaunch * input_launch=on_device && claim_mode=="both" && up.permanent ? up.free_launch() : nullptr;
            float * host_x=input_launch ? input_launch->input.floats() : up.hx.floats();
            if (on_device) {
                if (!job_input_queued) {
                    if (input_launch) cuda_check(cudaMemcpyAsync(host_x,x,n*pitch,cudaMemcpyDeviceToHost,producer));
                    cuda_check(cudaEventRecord(device_input_ready,producer));
                }
                cuda_check(cudaStreamWaitEvent(up.gpu_stream.s,device_input_ready,0));
                if (!input_launch && !job_input_queued) cuda_check(cudaMemcpyAsync(host_x,x,n*pitch,cudaMemcpyDeviceToHost,producer));
            } else std::memcpy(host_x,x,n*pitch);
            int u=0,d=0;
            StageClock us{},ds{};
            bool mapped = full && n==1 && up.mapped_output;
            const bool adapt=mapped && adaptive_decode;
            bool clocks=adapt;
            const Config host_conf{"single","cpu","linear","team",32,128,1,4,true,0};
            const bool fixed=mapped && row_mode=="fixed";
            static const Config fixed_conf{"up","resident","linear","team",32,512,1,4,true,0};
            static const Config fixed_down{"down","resident","linear","team",32,128,1,4,true,0};
            bool host_math = mapped && decode_mode == "host";
            if (!cpu_only && !mapped) cuda_check(cudaMemcpyAsync(up.dx.data,up.hx.data,n*pitch,cudaMemcpyHostToDevice,up.gpu_stream.s));
            auto * batch = n>=16 ? prefill.get() : nullptr;
            if (full && n==1 && !decode_submitter) decode_submitter=std::make_unique<DecodeSubmitter>(last);
            auto * submitter=n==1 ? decode_submitter.get() : nullptr;
            const int next_layer=(layer+1)%weights.size();
            const bool alternate=full && batch && t+n==tokens;
            const bool decode_prefetch=mapped && (stage_extra || adapt) && t+n==tokens;
            const int staged_up=adapt ? std::min(next_up,2048*decode_depth) : 2048*decode_depth;
            const int staged_down=use_whole_down ? 0 : adapt ? std::min(next_down,512*decode_depth) : 512*decode_depth;
            if (decode_prefetch) {
                copy_next_bank(next_layer,staged_up,staged_down);
            } else if (alternate) {
                up.start_next_copy=[&] { copy_next_bank(next_layer,prior_up,prior_down); };
            }
            const bool large_prefill = batch && n == 512;
            const auto & up_config = large_prefill ? prefill_up_conf : uconf;
            const auto & down_config = large_prefill ? prefill_down_conf : dconf;
            up.run(fixed?fixed_conf:host_math?host_conf:up_config,on_device?x:mapped?up.mapped_input:up.dx.floats(),host_x,0,!cpu_only && !mapped,u,n,!cpu_only && !mapped,clocks?&us:nullptr,batch,submitter,nullptr,on_device?&producer:nullptr,input_launch);
            if (up.start_next_copy) {
                auto copy=std::exchange(up.start_next_copy,{});
                copy();
            }
            const bool delayed_input=on_device && adapt && us.cpu_input-us.start > (us.cpu_done-us.cpu_input)/2;
            const bool missed_page=us.remote_offers && !us.remote_rows;
            const bool wait_dominated=missed_page || (delayed_input && (up.defer_extra_up || us.gpu_done>us.cpu_done));
            down.defer_extra_down=defer_down && wait_dominated;
            if (!use_whole_down && on_device && (missed_page || down.defer_extra_down) && keep_worker && producer) {
                down.queued_last_copy=[this,producer] {
                    if (!last_delivery) cuda_check(cudaEventCreateWithFlags(&last_delivery,cudaEventDisableTiming));
                    cuda_check(cudaEventRecord(last_delivery,down.host_stream.s));
                    cuda_check(cudaStreamWaitEvent(producer,last_delivery,0));
                    std::lock_guard<std::mutex> lock(mailbox);
                    downstream_queued=true;
                    changed.notify_all();
                };
            }
            if (use_whole_down) {

                const bool caught_up = down_chunk_ready && us.remote_rows > 0 &&
                        us.cpu_input - us.start < us.cpu_done - us.cpu_input;
                const bool available = !missed_page && (!delayed_input || caught_up);
                fill_down_cache(available);
                d = run_whole_down(layer, available, y, producer, ds);
            } else {
                down.run(fixed?fixed_down:host_math?host_conf:down_config,mapped?up.mapped_output:up.result.floats(),up.cpu_out.floats(),mapped?0:u,on_device,d,n,pair && !mapped,clocks?&ds:nullptr,batch,submitter,on_device?y:nullptr,nullptr,nullptr,
                         claim_mode!="auto" || wait_dominated);
            }
            down.queued_last_copy={};
            if (d && !mapped) {
                cuda_check(cudaMemcpy2DAsync(down.cpu_out.data,pitch,down.result.data,pitch,d*sizeof(float),
                                             n,cudaMemcpyDeviceToHost,down.host_stream.s));
                down.host_stream.wait();
            }
            if (!on_device) std::memcpy(y,down.cpu_out.data,n*pitch);
            if (ahead && (full || layer==0) && t+n==tokens) {
                next_up=guided?std::min(2048,ceildiv(std::max(0,u-up.permanent),512)*512):2048;
                next_down=guided?std::min(512,ceildiv(std::max(0,d-down.permanent),128)*128):512;
                if (adapt && up.completion_rows) {
                    next_up=up.predict_completed_rows(u,us,512,2048*decode_depth);
                    if (missed_page) next_up=0;
                    next_down=use_whole_down ? 0 : down.predict_completed_rows(d,ds,128,512*decode_depth);
                } else if (adapt) {
                    next_up=up.predict_prefetch(u,us,512,2048*decode_depth);
                    next_down=down.predict_prefetch(d,ds,128,512*decode_depth);
                } else if (full && n==1 && stage_extra) {
                    next_up=2048*decode_depth;
                    next_down=512*decode_depth;
                } else if (alternate) {
                    next_up=prior_up;
                    next_down=prior_down;
                    prior_up=std::min(2048*staging_depth,ceildiv(std::max(0,u-up.permanent),512)*512);
                    prior_down=std::min(512*staging_depth,ceildiv(std::max(0,d-down.permanent),128)*128);
                }
                if (decode_prefetch) {
                    use_next_bank(next_layer,staged_up,staged_down);
                } else if (alternate) {
                    use_next_bank(next_layer,next_up,next_down);
                } else {
                    load(next_layer,next_up,next_down);
                }
            }
            up.defer_extra_up=claim_mode=="auto" && (delayed_input || missed_page);
        }
        if (full && available>1) {
            check(sched_setaffinity(0,sizeof(allowed),&allowed)==0,"cannot restore coordinator affinity");
        }
    }
    void run_checked(ggml_tensor * dst, const ggml_tensor * src, int layer, cudaStream_t producer) {
        try {
            compute(dst,src,layer,producer);
        } catch (const std::exception & e) {
            GGML_ABORT("Conflux FFN: %s",e.what());
        }
    }

    void dispatch(ggml_tensor * dst,const ggml_tensor * src,int layer,cudaStream_t producer=nullptr) {
        std::lock_guard<std::mutex> serial(submission);
        std::unique_lock<std::mutex> lock(mailbox);
        if (!worker.joinable()) worker=std::thread([this] {
            std::unique_lock<std::mutex> pending(mailbox);
            while (true) {
                changed.wait(pending,[this] { return stop || output; });
                if (stop) return;
                pending.unlock();
                run_checked(output,input,job_layer,job_stream);
                pending.lock();
                output=nullptr;
                changed.notify_one();
            }
        });

        const bool queue_input=downstream_queued && producer && ggml_nrows(src)==1;
        if (queue_input) {
            cuda_check(cudaEventRecord(device_input_ready,producer));
            cuda_check(cudaMemcpyAsync(up.hx.data,src->data,src->ne[0]*sizeof(float),cudaMemcpyDeviceToHost,producer));
        }
        changed.wait(lock,[this] { return !output; });
        job_input_queued=queue_input;
        downstream_queued=false;
        output=dst;
        input=src;
        job_layer=layer;
        job_stream=producer;
        changed.notify_one();
        changed.wait(lock,[this] { return !output || downstream_queued; });
    }

};

std::shared_ptr<conflux_ffn_runtime> conflux_ffn_open(const conflux_weights * layers,int count,const char * mode) {
    ggml_cpu_init();
    int previous=0;
    cuda_check(cudaGetDevice(&previous));
    cuda_check(cudaSetDevice(0));
    try {
        auto state=std::make_shared<conflux_ffn_runtime>(layers,count,mode);
        cuda_check(cudaSetDevice(previous));
        return state;
    } catch (...) {
        cudaSetDevice(previous);
        throw;
    }
}

void * conflux_ffn_layer(conflux_ffn_runtime * state,int layer) {
    return &state->bindings.at(layer);
}

void conflux_ffn_compute(ggml_tensor * dst,const ggml_tensor * src,int ith,int,void * state) {
    if (ith!=0) return;
    auto & binding=*static_cast<conflux_ffn_runtime::Layer *>(state);
    binding.state->dispatch(dst,src,binding.index);
}

bool conflux_ffn_uses_rows(const conflux_ffn_runtime * state) {
    return !state->row_mode.empty();
}

const conflux_row_ops * conflux_ffn_row_ops() {
    static const conflux_row_ops ops{
        [](ggml_tensor * dst,const ggml_tensor * src,int ith,int nth,void * binding) {
            conflux_ffn_compute(dst,src,ith,nth,binding);
        },
        [](ggml_tensor * dst,const ggml_tensor * src,void * state,void * stream) {
            auto & binding=*static_cast<conflux_ffn_runtime::Layer *>(state);
            binding.state->dispatch(dst,src,binding.index,static_cast<cudaStream_t>(stream));
        }
    };
    return &ops;
}
