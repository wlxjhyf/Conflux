#pragma once

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#undef GGML_COMMON_DECL_CPP
#include <cstring>
#include <immintrin.h>

__attribute__((target("avx512vl,avx512bw,avx512vnni,avx2,f16c,fma")))
static void q5_down_four(int width, const char * weight, const void * input, float * dst) {
    auto w=reinterpret_cast<const block_q5_0 *>(weight);
    auto x=reinterpret_cast<const block_q8_0 *>(input);
    const int blocks=width/QK5_0;
    __m256 sum[4]={};
    for (int b=0;b<blocks;++b) {
        const __m256i act=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[b].qs));

        const __m256i zero_point=_mm256_dpbusd_epi32(_mm256_setzero_si256(),_mm256_set1_epi8(16),act);
        const float scale=_cvtsh_ss(x[b].d);
        for (int row=0;row<4;++row) {
            const auto & v=w[row*blocks+b];
            uint32_t high;
            std::memcpy(&high,v.qh,sizeof(high));
            const __m128i nibble=_mm_loadu_si128(reinterpret_cast<const __m128i *>(v.qs));
            __m256i values=_mm256_set_m128i(_mm_srli_epi16(nibble,4),nibble);
            values=_mm256_and_si256(values,_mm256_set1_epi8(15));
            values=_mm256_or_si256(values,_mm256_maskz_set1_epi8(high,16));
            const __m256i dot=_mm256_sub_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(),values,act),zero_point);
            sum[row]=_mm256_fmadd_ps(_mm256_set1_ps(scale*_cvtsh_ss(v.d)),_mm256_cvtepi32_ps(dot),sum[row]);
        }
    }
    for (int row=0;row<4;++row) {
        __m128 a=_mm_add_ps(_mm256_extractf128_ps(sum[row],1),_mm256_castps256_ps128(sum[row]));
        a=_mm_add_ps(a,_mm_movehl_ps(a,a));
        dst[row]=_mm_cvtss_f32(_mm_add_ss(a,_mm_movehdup_ps(a)));
    }
}

#endif
