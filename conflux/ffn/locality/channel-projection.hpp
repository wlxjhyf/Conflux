#pragma once
#include "projection.hpp"

extern "C" void channel_down_q5(const void *,const float *,void *,float *,int,int,cudaStream_t);

static void channel_gpu_down(Projection & down,const char * weights,const float * hidden,int k,cudaStream_t stream) {
    if (down.m.type==GGML_TYPE_Q5_0) {
        channel_down_q5(weights,hidden,down.dq.data,down.result.floats(),k,down.m.rows,stream);
    } else {
        locality_quant(hidden,down.dq.data,k,down.m.type,stream);
        locality_project(weights,nullptr,down.dq.data,down.result.floats(),k,down.m.rows,down.m.type,stream);
    }
}

static void channel_cpu_up(Projection & up,int channels) {
    ggml_get_type_traits_cpu(up.trait->vec_dot_type)->from_float(up.hx.floats(),up.cpu_q.data(),up.m.k);
    #pragma omp parallel for schedule(static)
    for (int row=channels;row<up.m.rows;row+=16) {
        up.cpu_tile(row,std::min(16,up.m.rows-row),up.cpu_q.data(),up.cpu_out.floats());
    }
}
static void channel_cpu_down(Projection & down,const float * hidden,int skip_channels,int first_row) {
    const int k=down.m.k-skip_channels;
    const char * weights=down.up.data+ggml_row_size(down.m.type,skip_channels);
    ggml_get_type_traits_cpu(down.trait->vec_dot_type)->from_float(
        hidden+skip_channels,down.cpu_q.data(),k);
    #pragma omp parallel for schedule(static)
    for (int row=first_row;row<down.m.rows;++row) {
        down.trait->vec_dot(k,down.cpu_out.floats()+row,0,weights+row*down.m.stride,0,down.cpu_q.data(),0,1);
    }
}
