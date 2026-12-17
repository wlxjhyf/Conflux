#include <fstream>

namespace {
struct prefill_module {
    CUmodule module=nullptr;
    CUfunction tile=nullptr;
    int threads=0, shared=0, rows=0, positions=0;

    prefill_module() {
        const char * path=std::getenv("CONFLUX_ATTN_PREFILL_MODULE");
        if (!path) return;
        std::string name;
        std::ifstream config(std::string(path)+".cfg");
        if (!(config>>name>>threads>>shared>>rows>>positions)) throw std::runtime_error("invalid prefill tile configuration");
        CU_CHECK(cuModuleLoad(&module,path));
        CU_CHECK(cuModuleGetFunction(&tile,module,name.c_str()));
        CU_CHECK(cuFuncSetAttribute(tile,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,shared));
    }
    ~prefill_module() { if (module) cuModuleUnload(module); }

    bool run(conflux_span op,int start,int end,int group,int groups,float * state,cudaStream_t stream) const {
        if (!tile || (op.stride_q|op.stride_head|op.stride_k|op.stride_mask)%16 || op.heads!=8*op.groups || op.queries*8%rows || (end-start)%positions) return false;
        CUdeviceptr unused=0;
        void * args[]={&op.q,&op.k,&op.v,&op.mask,&state,&op.heads,&group,&op.stride_q,
                     &op.stride_head,&op.stride_k,&op.stride_mask,&start,&end,&unused,&unused};
        CU_CHECK(cuLaunchKernel(tile,op.queries*8/rows,groups,1,threads,1,1,shared,stream,args,nullptr));
        return true;
    }
};
}
