#include <functional>
#include <utility>

struct conflux_kv_mapping {
    std::function<void()> pending;
    int previous_gpu_blocks=-1;
    void collect() {
        if (pending) {
            auto complete=std::exchange(pending,{});
            complete();
        }
    }
    CUdeviceptr address = 0;
    size_t bytes = 0;
    int resident_tokens = 0;
    int first_slot = 0, live = 0;
    std::vector<uint32_t> mask_storage;
    const void * host_mask=nullptr;
    bool mask_f32=false;
    struct plane { CUdeviceptr data=0, staged=0; };
    struct layer {
        plane k, v;
        std::vector<uint64_t> valid;
        uint64_t replica_epoch=0;
        int replica_end=0;
    };
    char * replica=nullptr;
    int replica_slots=0;
    size_t replica_plane=0;
    const char * pressure_file=nullptr;
    uint16_t * host_prefix=nullptr;
    bool guide_host=false, host_copy_pending[2]{};
    size_t prefix_elements=0;
    uint64_t epoch=1;
    std::vector<layer> layers;
    std::unordered_map<const void *,int> by_key;
    std::string route="native";
    cudaStream_t copy=nullptr;
    cudaEvent_t ready[2]{}, consumed[2]{};
    int prepared[2]{-1,-1}, until[2]{};
    CUdeviceptr alias=0;
    std::vector<std::pair<CUdeviceptr,size_t>> alias_segments;
    std::shared_ptr<void> execution;
    std::vector<std::pair<CUdeviceptr,size_t>> segments;

    void discard_staging() {
        if (prepared[0]>=0 || prepared[1]>=0) {
            CUDA_CHECK(cudaStreamSynchronize(copy));
            prepared[0]=prepared[1]=-1;
        }
    }

    void invalidate() {
        collect();
        ++epoch;
        previous_gpu_blocks=-1;
        discard_staging();
    }

    void resize_replica(bool keep) {
        size_t size=2*layers.size()*replica_plane;
        if (keep) CUDA_CHECK(cudaMalloc(&replica,size));
        else { CUDA_CHECK(cudaFree(replica)); replica=nullptr; }
        for (auto & layer:layers) layer.replica_end=0;
    }

    void check_pressure(int il,cudaStream_t stream) {
        if (!pressure_file || il%4) return;
        auto * file=fopen(pressure_file,"r");
        if (!file) return;
        const int signal=fgetc(file);
        fclose(file);
        if ((signal!='0' && signal!='1') || (signal=='0')==(replica!=nullptr)) return;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamSynchronize(copy));
        prepared[0]=prepared[1]=-1;
        resize_replica(signal=='0');
    }

    template<class Transfer>
    void visit_range(const void * data,size_t length,Transfer transfer) const {
        auto begin=reinterpret_cast<CUdeviceptr>(data), end=begin+length;
        for (auto segment : segments) {
            auto lo=std::max(begin,segment.first),hi=std::min(end,segment.first+segment.second);
            if (lo<hi) transfer(reinterpret_cast<void *>(lo),lo-begin,hi-lo);
        }
    }

    ~conflux_kv_mapping() {
        collect();
        if (copy) {
            CUDA_CHECK(cudaStreamSynchronize(copy));
            for (auto event : ready) CUDA_CHECK(cudaEventDestroy(event));
            for (auto event : consumed) CUDA_CHECK(cudaEventDestroy(event));
            CUDA_CHECK(cudaStreamDestroy(copy));
        }
        execution.reset();
        if (replica) CUDA_CHECK(cudaFree(replica));
        if (host_prefix) CUDA_CHECK(cudaFreeHost(host_prefix));
        for (auto segment : alias_segments) CU_CHECK(cuMemUnmap(segment.first,segment.second));
        if (alias) CU_CHECK(cuMemAddressFree(alias,bytes));
        for (auto segment : segments) CU_CHECK(cuMemUnmap(segment.first,segment.second));
        if (address) CU_CHECK(cuMemAddressFree(address,bytes));
    }

    bool map(size_t offset, size_t size, CUmemLocation location, int device) {
        if (!size) return true;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location = location;
        CUmemGenericAllocationHandle handle;
        auto status = cuMemCreate(&handle,size,&prop,0);
        if (status != CUDA_SUCCESS) {
            GGML_LOG_ERROR("Conflux KV: allocation of %.2f MiB failed: %s\n",size/1048576.0,cu_get_error_str(status));
            return false;
        }
        status = cuMemMap(address+offset,size,0,handle,0);
        CU_CHECK(cuMemRelease(handle));
        if (status != CUDA_SUCCESS) return false;
        segments.emplace_back(address+offset,size);
        CUmemAccessDesc access[2] = {{{CU_MEM_LOCATION_TYPE_DEVICE,device},CU_MEM_ACCESS_FLAGS_PROT_READWRITE},
                                      {location,CU_MEM_ACCESS_FLAGS_PROT_READWRITE}};
        return cuMemSetAccess(address+offset,size,access,location.type==CU_MEM_LOCATION_TYPE_DEVICE?1:2)==CUDA_SUCCESS;
    }
};
