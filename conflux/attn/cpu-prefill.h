static void cpu_tile_rows(const conflux_span & op,const float * query,const uint16_t * k,const uint16_t * v,
                          float * state,int pos,int count,int group,int groups,int stride,int first,int nth) {
    constexpr int head_count=8;
    static thread_local std::vector<float> packed;
    packed.resize(size_t(groups)*2*dim*page);
    float * storage=packed.data();
    #pragma omp parallel num_threads(nth)
    {
        alignas(64) float score[head_count*page], acc[head_count*dim], mask[page];
        for(int base=0;base<count;base+=page) {
            const int part=std::min(page,count-base);
            #pragma omp for collapse(2) schedule(static)
            for(int g=0;g<groups;++g) for(int c=0;c<dim;c+=16) {
                float * kt=storage+g*2*dim*page;
                float * values=kt+dim*page;
                for(int t=0;t<page;++t) {
                    const size_t off=size_t(base+t)*stride+g*dim+c;
                    auto val=t<part?_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(v+off))):_mm512_setzero_ps();
                    auto key=t<part?_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(k+off))):_mm512_setzero_ps();
                    _mm512_storeu_ps(values+t*dim+c,val);
                    alignas(64) float lane[16];
                    _mm512_store_ps(lane,key);
                    for(int j=0;j<16;++j) kt[(c+j)*page+t]=lane[j];
                }
            }
            #pragma omp for collapse(2) schedule(static)
            for(int iq=first;iq<op.queries;++iq) for(int g=0;g<groups;++g) {
                bool visible=false;
                for(int t=0;t<page;++t) {
                    int i=iq*op.stride_mask+pos+base+t;
                    mask[t]=t>=part?-INFINITY:op.mask_f32?static_cast<const float *>(op.host_mask)[i]:
                            _cvtsh_ss(static_cast<const uint16_t *>(op.host_mask)[i]);
                    visible|=std::isfinite(mask[t]);
                }
                if(!visible) continue;
                int row=iq*op.heads+(group+g)*head_count;
                float * kt=storage+g*2*dim*page;
                std::fill_n(score,head_count*page,0.f);
                simd_gemm(score,query+row*dim,kt,head_count,dim,page);
                for(int h=0;h<head_count;++h) {
                    float * s=score+h*page,* out=state+(row+h)*width;
                    auto high=_mm512_set1_ps(out[dim+1]>0?out[dim]:-INFINITY);
                    for(int t=0;t<page;t+=16) {
                        auto dot=_mm512_fmadd_ps(_mm512_load_ps(s+t),_mm512_set1_ps(0.08838834765f),_mm512_load_ps(mask+t));
                        _mm512_store_ps(s+t,dot);
                        high=_mm512_max_ps(high,dot);
                    }
                    float m=_mm512_reduce_max_ps(high);
                    float scale=out[dim+1]>0?std::exp(out[dim]-m):0;
                    auto sum=_mm512_setzero_ps();
                    for(int t=0;t<page;t+=16) {
                        auto weight=ggml_v_expf(_mm512_sub_ps(_mm512_load_ps(s+t),_mm512_set1_ps(m)));
                        _mm512_store_ps(s+t,weight);
                        sum=_mm512_add_ps(sum,weight);
                    }
                    for(int c=0;c<dim;c+=16) _mm512_store_ps(acc+h*dim+c,
                            _mm512_mul_ps(_mm512_set1_ps(scale),_mm512_loadu_ps(out+c)));
                    out[dim]=m;out[dim+1]=out[dim+1]*scale+_mm512_reduce_add_ps(sum);
                }
                simd_gemm(acc,score,kt+dim*page,head_count,page,dim);
                for(int h=0;h<head_count;++h) std::copy_n(acc+h*dim,dim,state+(row+h)*width);
            }
        }
    }
}
