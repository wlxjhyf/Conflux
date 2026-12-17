static ggml_backend_buffer_t conflux_alloc_kv(ggml_context * tensors, ggml_backend_buffer_type_t buft, int slots, int numa) {
    const int device = static_cast<ggml_backend_cuda_buffer_type_context *>(buft->context)->device;
    ggml_cuda_set_device(device);
    auto mapping = std::make_shared<conflux_kv_mapping>();
    CUmemLocation gpu{CU_MEM_LOCATION_TYPE_DEVICE,device}, host{CU_MEM_LOCATION_TYPE_HOST_NUMA,numa};
    size_t gran = 1;
    for (auto location : {gpu,host}) {
        CUmemAllocationProp p{};
        p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        p.location = location;
        size_t bytes;
        if (cuMemGetAllocationGranularity(&bytes,&p,CU_MEM_ALLOC_GRANULARITY_MINIMUM)!=CUDA_SUCCESS) return nullptr;
        gran = std::max(gran,bytes);
    }
    auto rounded = [gran](size_t bytes) { return (bytes+gran-1)/gran*gran; };
    struct plane { ggml_tensor * t; size_t offset, size, gpu; };
    std::vector<plane> planes;
    size_t total_gpu = 0;
    for (auto * t=ggml_get_first_tensor(tensors);t;t=ggml_get_next_tensor(tensors,t)) {
        if (t->view_src) continue;
        size_t size=rounded(ggml_nbytes(t));
        size_t local=std::min(size, size_t(slots)*t->nb[1]/gran*gran);
        planes.push_back({t,mapping->bytes,size,local});
        mapping->bytes+=size;
        total_gpu+=local;
        mapping->resident_tokens=std::min(int(local/t->nb[1]),int(t->ne[1]));
    }
    if (cuMemAddressReserve(&mapping->address,mapping->bytes,gran,0,0)!=CUDA_SUCCESS) return nullptr;
    for (auto & p:planes)
        if (!mapping->map(p.offset,p.gpu,gpu,device) || !mapping->map(p.offset+p.gpu,p.size-p.gpu,host,device)) return nullptr;
    if (const char * route=std::getenv("CONFLUX_ATTN_ROUTE")) mapping->route=route;
    if (mapping->route!="native" && mapping->route!="native-nograph") {
        if (mapping->route!="staged" && mapping->route!="lookahead" && mapping->route!="dynamic" && mapping->route!="guided" && mapping->route!="fixed" && mapping->route!="cpu" && mapping->route!="gpu")
            return nullptr;
        CU_CHECK(cuMemAddressReserve(&mapping->alias,mapping->bytes,gran,0,0));
        CUmemGenericAllocationHandle scratch[2][2]{};
        size_t temporary=0;
        for (auto & p:planes) {
            int il=-1;
            bool key=sscanf(p.t->name,"cache_k_l%d",&il)==1;
            if (!key && sscanf(p.t->name,"cache_v_l%d",&il)!=1) return nullptr;
            mapping->layers.resize(std::max(mapping->layers.size(),size_t(il+1)));
            CUdeviceptr data=mapping->address+p.offset, alias=mapping->alias+p.offset;
            auto bind=[&](CUdeviceptr dst,size_t size,CUmemGenericAllocationHandle h) {
                CU_CHECK(cuMemMap(dst,size,0,h,0));
                mapping->alias_segments.emplace_back(dst,size);
                CUmemAccessDesc access{gpu,CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
                CU_CHECK(cuMemSetAccess(dst,size,&access,1));
            };
            if (p.gpu) {
                CUmemGenericAllocationHandle handle;
                CU_CHECK(cuMemRetainAllocationHandle(&handle,reinterpret_cast<void *>(data)));
                bind(alias,p.gpu,handle);
                CU_CHECK(cuMemRelease(handle));
            }
            if (p.size>p.gpu) {
                auto & h=scratch[il%2][key];
                if (!h) {
                    CUmemAllocationProp prop{};
                    prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
                    prop.location=gpu;
                    CU_CHECK(cuMemCreate(&h,p.size-p.gpu,&prop,0));
                    temporary+=p.size-p.gpu;
                }
                bind(alias+p.gpu,p.size-p.gpu,h);
            }
            (key ? mapping->layers[il].k : mapping->layers[il].v)={data,alias};
            if (key) mapping->by_key[reinterpret_cast<void *>(data)]=il;
        }
        for (auto & bank:scratch) for (auto h:bank) if (h) CU_CHECK(cuMemRelease(h));
        if (const char * slots_s=std::getenv("CONFLUX_ATTN_ELASTIC_SLOTS")) {
            int n=std::atoi(slots_s);
            if (n<64 || n%64 || mapping->resident_tokens>=planes.front().t->ne[1]) return nullptr;
            mapping->replica_slots=std::min(n,int(planes.front().t->ne[1])-mapping->resident_tokens);
            mapping->replica_plane=size_t(mapping->replica_slots)*planes.front().t->nb[1];
            mapping->pressure_file=std::getenv("CONFLUX_ATTN_ELASTIC_FILE");
            mapping->resize_replica(true);
        }
        const bool cpu_claims = mapping->route=="guided" || mapping->route=="dynamic" ||
                                mapping->route=="cpu" || mapping->route=="fixed";
        mapping->guide_host=mapping->route=="guided" && std::getenv("CONFLUX_ATTN_GUIDE_HOST");
        if (cpu_claims && mapping->resident_tokens && (mapping->guide_host || std::getenv("CONFLUX_ATTN_KEEP_BORROWED"))) {
            mapping->prefix_elements=size_t(mapping->resident_tokens)*planes.front().t->nb[1]/2;
            size_t bytes=mapping->layers.size()*2*mapping->prefix_elements*sizeof(uint16_t);
            CUDA_CHECK(cudaMallocHost(&mapping->host_prefix,bytes));
            for(auto & layer:mapping->layers) layer.valid.resize((mapping->resident_tokens+63)/64);
            GGML_LOG_INFO("Conflux borrowed KV host storage: %.2f MiB\n",bytes/1048576.);
        }
        CUDA_CHECK(cudaStreamCreateWithFlags(&mapping->copy,cudaStreamNonBlocking));
        for (int i=0;i<2;++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&mapping->ready[i],cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&mapping->consumed[i],cudaEventDisableTiming));
        }
        GGML_LOG_INFO("Conflux KV scratch: two shared layer slots, %.2f MiB GPU\n",temporary/1048576.);
    }
    auto * ctx=new ggml_backend_cuda_buffer_context(device,reinterpret_cast<void *>(mapping->address));
    ctx->kv=mapping;
    auto * buffer=ggml_backend_buffer_init(buft,ggml_backend_cuda_buffer_interface,ctx,mapping->bytes);
    for (auto & p:planes) GGML_ASSERT(ggml_backend_tensor_alloc(buffer,p.t,reinterpret_cast<void *>(mapping->address+p.offset))==GGML_STATUS_SUCCESS);
    for (auto * t=ggml_get_first_tensor(tensors);t;t=ggml_get_next_tensor(tensors,t))
        if (t->view_src) GGML_ASSERT(ggml_backend_view_init(t)==GGML_STATUS_SUCCESS);
    GGML_LOG_INFO("Conflux KV physical allocation: %zu planes, %d GPU slots/plane, GPU %.2f MiB, NUMA %d %.2f MiB\n",
                  planes.size(),mapping->resident_tokens,total_gpu/1048576.,numa,(mapping->bytes-total_gpu)/1048576.);
    return buffer;
}
