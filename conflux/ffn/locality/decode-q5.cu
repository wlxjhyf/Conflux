#include "ggml-cuda/vecdotq.cuh"
#include <cuda_runtime.h>

static __global__ void pack_q8_cpu(const float * x, block_q8_0 * packed, int blocks) {
    const int group=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if (group>=blocks) return;
    const float value=x[group*32+lane];
    float maximum=fabsf(value);
    for (int shift=16; shift; shift/=2) maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,shift));
    const float inv=maximum>0 ? 127.0f/maximum : 0;
    packed[group].qs[lane]=__float2int_rn(value*inv);
    if (lane==0) packed[group].d=__float2half_rn(maximum/127.0f);
}

static __device__ __forceinline__ unsigned high_bits(unsigned bits) {
    return ((bits & 1u) << 4) | ((bits & 2u) << 11) |
           ((bits & 4u) << 18) | ((bits & 8u) << 25);
}

static __global__ void project_q5(const block_q5_0 * weights,const block_q8_0 * x,float * y,int blocks,int rows) {
    const int lane=threadIdx.x%32, row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (row>=rows) return;
    float partial=0;
    for (int b=lane/4;b<blocks;b+=8) {
        const auto & w=weights[row*blocks+b];
        const int group=lane%4;
        const unsigned low=get_int_b2(w.qs,group);
        const unsigned high=unsigned(get_int_b2(w.qh,0)) >> (4*group);
        const unsigned lo=(low & 0x0f0f0f0f) | high_bits(high);
        const unsigned hi=((low >> 4) & 0x0f0f0f0f) | high_bits(high >> 16);
        const int dot_lo=ggml_cuda_dp4a(int(__vsub4(lo,0x10101010)),get_int_b2(x[b].qs,group),0);
        const int dot=ggml_cuda_dp4a(int(__vsub4(hi,0x10101010)),get_int_b2(x[b].qs,group+4),dot_lo);
        partial+=dot*(__half2float(w.d)*__half2float(x[b].d));
    }
    for (int shift=16;shift;shift/=2) partial+=__shfl_down_sync(0xffffffff,partial,shift);
    if (lane==0) y[row]=partial;
}

extern "C" void channel_down_q5(const void * weights,const float * x,void * scratch,float * y,
                                 int k,int rows,cudaStream_t stream) {
    const int blocks=k/QK5_0;
    auto * packed=static_cast<block_q8_0 *>(scratch);
    pack_q8_cpu<<<(blocks+3)/4,128,0,stream>>>(x,packed,blocks);
    project_q5<<<(rows+3)/4,128,0,stream>>>(static_cast<const block_q5_0 *>(weights),packed,y,blocks,rows);
}
