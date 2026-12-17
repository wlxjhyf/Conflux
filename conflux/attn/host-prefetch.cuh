#pragma once

static size_t conflux_prefetch_host_pages(std::vector<uint64_t> & valid,uint64_t epoch,
        int first,int end,size_t stride,const void * k,const void * v,void * host_k,void * host_v,cudaStream_t stream) {
    size_t total=0;
    for (int page=first;page<end;) {
        if (valid[page]==epoch) { ++page; continue; }
        const int begin=page;
        while (page<end && valid[page]!=epoch) ++page;
        const size_t offset=size_t(begin)*64*stride, bytes=size_t(page-begin)*64*stride;
        for (auto plane : {std::pair{host_k,k},std::pair{host_v,v}})
            CUDA_CHECK(cudaMemcpyAsync(static_cast<char *>(plane.first)+offset,static_cast<const char *>(plane.second)+offset,
                                       bytes,cudaMemcpyDeviceToHost,stream));
        std::fill(valid.begin()+begin,valid.begin()+page,epoch);
        total+=2*bytes;
    }
    return total;
}
