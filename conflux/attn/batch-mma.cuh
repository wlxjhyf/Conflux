#include <mma.h>

namespace {
__global__ void batch_mma(conflux_span op,int start,int stop,int first_group,int groups,float * state) {
#if __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    constexpr int d=128, lanes=4;
    int warp=threadIdx.x/32, lane=threadIdx.x%32, iq=blockIdx.x*16;
    int ratio=op.heads/op.groups, head=first_group*ratio+blockIdx.y, group=head/ratio;
    __shared__ __align__(32) half q[2][16][d];
    __shared__ __align__(32) float product[lanes][16][16], result[lanes][16][d];
    __shared__ float mx[lanes][16],sum[lanes][16], weight[lanes+1][16],next_m[16],next_s[16];
    for(int i=threadIdx.x;i<16*d;i+=blockDim.x) {
        int row=i/d,c=i%d;
        float x=op.q[(iq+row)*op.stride_q+head*op.stride_head+c];
        half hi=__float2half(x);
        q[0][row][c]=hi;q[1][row][c]=__float2half(x-__half2float(hi));
    }
    for(int i=lane;i<16*d;i+=32) result[warp][i/d][i%d]=0;
    if(lane<16) {mx[warp][lane]=-CUDART_INF_F;sum[warp][lane]=0;}
    __syncthreads();
    for(int pos=start+warp*16;pos<stop;pos+=lanes*16) {
        const half * k=static_cast<const half *>(op.k)+pos*op.stride_k+group*d;
        const half * v=static_cast<const half *>(op.v)+pos*op.stride_k+group*d;
        wm::fragment<wm::accumulator,16,16,16,float> dot;
        wm::fill_fragment(dot,0.f);
        for(int c=0;c<d;c+=16) {
            wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> key;
            wm::load_matrix_sync(key,k+c,op.stride_k);
            for(int i=0;i<2;++i) {
                wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> query;
                wm::load_matrix_sync(query,&q[i][0][c],d);
                wm::mma_sync(dot,query,key,dot);
            }
        }
        wm::store_matrix_sync(&product[warp][0][0],dot,16,wm::mem_row_major);
        __syncwarp();
        if(lane<16) {
            float scores[16], m=mx[warp][lane], old=m;
            for(int j=0;j<16;++j) {
                float mask=__half2float(static_cast<const half *>(op.mask)[(iq+lane)*op.stride_mask+pos+j]);
                scores[j]=fmaf(product[warp][lane][j],.08838834765f,mask);
                m=fmaxf(m,scores[j]);
            }
            float alpha=isfinite(old)?__expf(old-m):0.f;
            float total=alpha*sum[warp][lane];
            auto * prob=reinterpret_cast<half *>(product[warp][lane]);
            for(int j=0;j<16;++j) {
                float p=isfinite(scores[j])?__expf(scores[j]-m):0.f;
                total+=p;
                half hi=__float2half(p);
                prob[j]=hi;
                prob[16+j]=__float2half(p-__half2float(hi));
            }
            weight[warp][lane]=alpha;mx[warp][lane]=m;sum[warp][lane]=total;
        }
        __syncwarp();
        for(int i=lane;i<16*d;i+=32) result[warp][i/d][i%d]*=weight[warp][i/d];
        __syncwarp();
        wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> ph,pl;
        auto * prob=reinterpret_cast<const half *>(&product[warp][0][0]);
        wm::load_matrix_sync(ph,prob,32);
        wm::load_matrix_sync(pl,prob+16,32);
        for(int c=0;c<d;c+=16) {
            wm::fragment<wm::matrix_b,16,16,16,half,wm::row_major> value;
            wm::fragment<wm::accumulator,16,16,16,float> acc;
            wm::load_matrix_sync(value,v+c,op.stride_k);
            wm::load_matrix_sync(acc,&result[warp][0][c],d,wm::mem_row_major);
            wm::mma_sync(acc,ph,value,acc);
            wm::mma_sync(acc,pl,value,acc);
            wm::store_matrix_sync(&result[warp][0][c],acc,d,wm::mem_row_major);
        }
        __syncwarp();
    }
    __syncthreads();
    if(threadIdx.x<16) {
        int r=threadIdx.x;
        float * prev=state+((iq+r)*op.heads+head)*(d+2);
        float m=prev[d+1]>0?prev[d]:-CUDART_INF_F;
        for(int i=0;i<lanes;++i) m=fmaxf(m,mx[i][r]);
        float w=prev[d+1]>0?__expf(prev[d]-m):0.f;
        weight[lanes][r]=w;
        float s=w*prev[d+1];
        for(int i=0;i<lanes;++i) {
            weight[i][r]=sum[i][r]>0?__expf(mx[i][r]-m):0.f;
            s+=weight[i][r]*sum[i][r];
        }
        next_m[r]=m;next_s[r]=s;
    }
    __syncthreads();
    for(int i=threadIdx.x;i<16*d;i+=blockDim.x) {
        int r=i/d,c=i%d;
        float * dst=state+((iq+r)*op.heads+head)*(d+2);
        float val=dst[c]*weight[lanes][r];
        for(int j=0;j<lanes;++j) val=fmaf(result[j][r][c],weight[j][r],val);
        dst[c]=val;
        if(c==0) {dst[d]=next_m[r];dst[d+1]=next_s[r];}
    }
#endif
}
}
