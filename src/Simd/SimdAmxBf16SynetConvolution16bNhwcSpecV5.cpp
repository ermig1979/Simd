/*
* Simd Library (http://ermig1979.github.io/Simd).
*
* Copyright (c) 2011-2026 Yermalayeu Ihar.
*
* Permission is hereby granted, free of charge, to any person obtaining a copy
* of this software and associated documentation files (the "Software"), to deal
* in the Software without restriction, including without limitation the rights
* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
* copies of the Software, and to permit persons to whom the Software is
* furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
* SOFTWARE.
*/
#include "Simd/SimdSynetConvolution16b.h"
#include "Simd/SimdSynetConvolution16bCommon.h"
#include "Simd/SimdBFloat16.h"
#include "Simd/SimdSynet.h"
#include "Simd/SimdAmxBf16.h"
#include "Simd/SimdSet.h"
#include "Simd/SimdCopy.h"
#include "Simd/SimdCpu.h"
#include "Simd/SimdTile.h"

namespace Simd
{
#if (defined(SIMD_AMXBF16_ENABLE) || (defined(SIMD_AVX512BW_ENABLE) && defined(SIMD_AMX_EMULATE)))
    namespace AmxBf16
    {
        typedef Base::SynetConvolution16bNhwcSpecV5::AlgParam AlgParam;
        typedef Base::SynetConvolution16bNhwcSpecV5::LastConvPtr LastConvPtr;

        //-------------------------------------------------------------------------------------------------

        static void Convert16bNhwcSpecV5(const uint8_t* src8, const ConvParam& p, const AlgParam& a, uint16_t* dst)
        {
            assert(a.microC == DF);
            const float* src = (float*)src8;
            size_t srcCDF = Simd::AlignLo(p.srcC, DF);
            __mmask32 tailC = TailMask32(p.srcC - srcCDF);
            size_t cD = a.srcH * a.srcW + a.padE, sD = a.microC;
            for (size_t s = 0, n = a.padV * a.srcW; s < n; ++s)
                for (size_t c = 0; c < a.srcC; c += a.microC)
                    Avx512bw::SetZero(dst + c * cD + s * sD);
            dst += a.padV * a.srcW * sD;
            for (size_t sy = 0; sy < p.srcH; ++sy)
            {
                if (a.padH)
                {
                    for (size_t s = 0; s < a.padH; ++s)
                        for (size_t c = 0; c < a.srcC; c += a.microC)
                            Avx512bw::SetZero(dst + c * cD + s * sD);
                    dst += a.padH * sD;
                }
                for (size_t sx = 0; sx < p.srcW; ++sx)
                {
                    size_t sc = 0;
                    for (; sc < srcCDF; sc += DF)
                        AmxBf16::Float32ToBFloat16(src + sc, dst + sc * cD);
                    if (tailC)
                        AmxBf16::Float32ToBFloat16(src + sc, dst + sc * cD, tailC);
                    src += p.srcC;
                    dst += sD;
                }
            }
            for (size_t s = 0; s < a.padE; ++s)
                for (size_t c = 0; c < a.srcC; c += a.microC)
                    Avx512bw::SetZero(dst + c * cD + s * sD);
        }

        static void Reorder16bNhwcSpecV5(const uint8_t* src8, const ConvParam& p, const AlgParam& a, uint16_t* dst)
        {
            assert(a.microC == DF);
            const uint16_t* src = (uint16_t*)src8;
            size_t srcCDF = Simd::AlignLo(p.srcC, DF);
            __mmask32 tailC = TailMask32(p.srcC - srcCDF);
            size_t cD = a.srcH * a.srcW + a.padE, sD = a.microC;
            for (size_t s = 0, n = a.padV * a.srcW; s < n; ++s)
                for (size_t c = 0; c < a.srcC; c += a.microC)
                    Avx512bw::SetZero(dst + c * cD + s * sD);
            dst += a.padV * a.srcW * sD;
            for (size_t sy = 0; sy < p.srcH; ++sy)
            {
                if (a.padH)
                {
                    for (size_t s = 0; s < a.padH; ++s)
                        for (size_t c = 0; c < a.srcC; c += a.microC)
                            Avx512bw::SetZero(dst + c * cD + s * sD);
                    dst += a.padH * sD;
                }
                for (size_t sx = 0; sx < p.srcW; ++sx)
                {
                    size_t sc = 0;
                    for (; sc < srcCDF; sc += DF)
                        Avx512bw::Copy(src + sc, dst + sc * cD);
                    if (tailC)
                        Avx512bw::Copy(src + sc, dst + sc * cD, tailC);
                    src += p.srcC;
                    dst += sD;
                }
            }
            for (size_t s = 0; s < a.padE; ++s)
                for (size_t c = 0; c < a.srcC; c += a.microC)
                    Avx512bw::SetZero(dst + c * cD + s * sD);
        }

        //-------------------------------------------------------------------------------------------------

        template<Term16bType term, SimdConvolutionActivationType type, int M> static SIMD_INLINE void ApplySpecV5Mx1(
            uint8_t *& ptr, int dP, float* buf, const __m512* bias, const __m512* params, const int* mask, __mmask32 tail = __mmask32(-1))
        {
            uint32_t msk = mask[0];
            tail = tail & msk;
            if (M == 1)
            {
                __m512 f0 = Activate<type>(_mm512_add_ps(_mm512_loadu_ps(buf), bias[0]), params, 0);
                _mm_prefetch((const char*)buf + 0, _MM_HINT_NTA);
                if (term == Term16bLast16b)
                {
                    _mm256_mask_storeu_epi16((uint16_t*)ptr, (__mmask16)tail, (__m256i)_mm512_cvtneps_pbh(f0));
                }
                else
                {
                    _mm512_mask_storeu_ps((float*)ptr, (__mmask16)tail, f0);
                }
            }
            else if (M == 2)
            {
                __m512 f0 = Activate<type>(_mm512_add_ps(_mm512_loadu_ps(buf + 0), bias[0]), params, 0);
                _mm_prefetch((const char*)buf + 0, _MM_HINT_NTA);
                __m512 f1 = Activate<type>(_mm512_add_ps(_mm512_loadu_ps(buf + F), bias[1]), params, 1);
                _mm_prefetch((const char*)buf + A, _MM_HINT_NTA);
                if (term == Term16bLast16b)
                {
                    _mm512_mask_storeu_epi16((uint16_t*)ptr, tail, (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
                }
                else
                {
                    _mm512_mask_storeu_ps((float*)ptr, (__mmask16)msk, f0);
                    _mm512_mask_storeu_ps((float*)(ptr + A), (__mmask16)tail, f1);
                }
            }
            ptr += dP & msk;
        }

        template<Term16bType term, SimdConvolutionActivationType type, int M, int N> static SIMD_INLINE void ApplySpecV5MxN(
            uint8_t*& ptr, int dP, float* buf, const __m512* bias, const __m512* params, const int* mask, __mmask32 tail = __mmask32(-1))
        {
            if (N > 0) ApplySpecV5Mx1<term, type, M>(ptr, dP, buf + 0 * DF, bias, params, mask + 0, tail);
            if (N > 1) ApplySpecV5Mx1<term, type, M>(ptr, dP, buf + 1 * DF, bias, params, mask + 1, tail);
            if (N > 2) ApplySpecV5Mx1<term, type, M>(ptr, dP, buf + 2 * DF, bias, params, mask + 2, tail);
            if (N > 3) ApplySpecV5Mx1<term, type, M>(ptr, dP, buf + 3 * DF, bias, params, mask + 3, tail);
            if (N > 4) ApplySpecV5Mx1<term, type, M>(ptr, dP, buf + 4 * DF, bias, params, mask + 4, tail);
            if (N > 5) ApplySpecV5Mx1<term, type, M>(ptr, dP, buf + 5 * DF, bias, params, mask + 5, tail);
            if (N > 6) ApplySpecV5Mx1<term, type, M>(ptr, dP, buf + 6 * DF, bias, params, mask + 6, tail);
            if (N > 7) ApplySpecV5Mx1<term, type, M>(ptr, dP, buf + 7 * DF, bias, params, mask + 7, tail);
        }

        //-------------------------------------------------------------------------------------------------

        template<bool apply = false, Term16bType term = Term16bLast16b, SimdConvolutionActivationType type = SimdConvolutionActivationIdentity>
        static SIMD_INLINE void Convolution16bNhwcSpecV5Body32x32(const uint16_t* src0, const AlgParam& a, const int* offs, size_t nK,
            int zero, const uint16_t* weight0, float* buf0, float* prev = NULL, const __m512* bias = NULL, const __m512* params = NULL,
            const int* mask = NULL, uint8_t* dst = NULL, int stride = 0)
        {
            int dB = int(a.microD), dS = (int)a.microC, strideS = dS * 2, dW = 512, strideW = 64, strideB = dB * 4;
            const uint16_t* weight1 = weight0 + a.K * F;
            const uint16_t* src1 = src0 + 16 * dS;
            float* buf1 = buf0 + 16 * dB;

            if (zero)
            {
                _tile_zero(0);
                _tile_zero(1);
                _tile_zero(2);
                _tile_zero(3);
            }
            else
            {
                _tile_stream_loadd(0, buf0 + 0, strideB);
                _tile_stream_loadd(1, buf0 + F, strideB);
                _tile_stream_loadd(2, buf1 + 0, strideB);
                _tile_stream_loadd(3, buf1 + F, strideB);
            }

            int n1 = (int)nK - 1, o = offs[0];
            _tile_loadd(4, src0 + o, strideS);
            _tile_stream_loadd(6, weight0, strideW);
            // Each input channel block has at least 9 K steps. Finish all 32 rows of the previous
            // output block before storing the current tiles, even when prev == buf0.
            int i = 0;
            if (apply)
            {
                assert(nK >= 9);
                for (; i < 8; ++i, weight1 += dW)
                {
                    _tile_loadd(5, src1 + o, strideS);
                    _tile_stream_loadd(7, weight1, strideW);
                    _tile_dpbf16ps(0, 4, 6);
                    ApplySpecV5Mx1<term, type, 2>(dst, stride, prev + 0 * DF, bias, params, mask + 0);
                    _tile_dpbf16ps(1, 4, 7);
                    ApplySpecV5Mx1<term, type, 2>(dst, stride, prev + 1 * DF, bias, params, mask + 1);
                    o = offs[i + 1];
                    _tile_loadd(4, src0 + o, strideS);
                    _tile_dpbf16ps(2, 5, 6);
                    ApplySpecV5Mx1<term, type, 2>(dst, stride, prev + 2 * DF, bias, params, mask + 2);
                    weight0 += dW;
                    _tile_stream_loadd(6, weight0, strideW);
                    _tile_dpbf16ps(3, 5, 7);
                    ApplySpecV5Mx1<term, type, 2>(dst, stride, prev + 3 * DF, bias, params, mask + 3);
                    prev += 4 * DF;
                    mask += 4;
                }
            }
            for (; i < n1; ++i, weight1 += dW)
            {
                _tile_loadd(5, src1 + o, strideS);
                _tile_stream_loadd(7, weight1, strideW);
                _tile_dpbf16ps(0, 4, 6);
                _tile_dpbf16ps(1, 4, 7);
                o = offs[i + 1];
                _tile_loadd(4, src0 + o, strideS);
                _tile_dpbf16ps(2, 5, 6);
                weight0 += dW;
                _tile_stream_loadd(6, weight0, strideW);
                _tile_dpbf16ps(3, 5, 7);
            }
            _tile_stream_loadd(7, weight1, strideW);
            _tile_loadd(5, src1 + offs[n1], strideS);

            _tile_dpbf16ps(0, 4, 6);
            _tile_stored(0, buf0 + 0, strideB);

            _tile_dpbf16ps(1, 4, 7);
            _tile_stored(1, buf0 + F, strideB);

            _tile_dpbf16ps(2, 5, 6);
            _tile_stored(2, buf1 + 0, strideB);

            _tile_dpbf16ps(3, 5, 7);
            _tile_stored(3, buf1 + F, strideB);
        }

        static void Convolution16bNhwcSpecV5Body(const uint16_t* src, const ConvParam& p, const AlgParam& a, const int* offs,
            size_t nK, int zero, const uint16_t* weight, float* sum)
        {
            SetTileConfFull();
            for (size_t dc = 0; dc < p.dstC; dc += DF)
                Convolution16bNhwcSpecV5Body32x32(src, a, offs, nK, zero, weight + dc * a.K, sum + dc * DF);
        }

        template<Term16bType term, SimdConvolutionActivationType type> static void Convolution16bNhwcSpecV5Last(
            const uint16_t* src, const ConvParam& p, const AlgParam& a, const int* offs, size_t nK, int zero,
            const uint16_t* weight, float* sum, const float* bias, const float* params, const int* mask, uint8_t* dst)
        {
            SetTileConfFull();
            __m512 _params[2] = { _mm512_set1_ps(params[0]), _mm512_set1_ps(params[1]) };
            int stride = int(p.dstC * a.elem);
            float* block = sum;
            Convolution16bNhwcSpecV5Body32x32(src, a, offs, nK, zero, weight, block);
            for (size_t dc = 0; ; dc += DF)
            {
                __m512 _bias[2] = { _mm512_loadu_ps(bias + dc), _mm512_loadu_ps(bias + dc + F) };
                if (type == SimdConvolutionActivationPrelu)
                {
                    _params[0] = _mm512_loadu_ps(params + dc);
                    _params[1] = _mm512_loadu_ps(params + dc + F);
                }
                uint8_t* out = dst + dc * a.elem;
                if (dc + DF < p.dstC)
                {
                    // Partial sums have a separate tile per channel block. A single K pass reuses one tile.
                    float* next = zero ? sum : sum + (dc + DF) * DF;
                    Convolution16bNhwcSpecV5Body32x32<true, term, type>(src, a, offs, nK, zero, weight + (dc + DF) * a.K,
                        next, block, _bias, _params, mask, out, stride);
                    block = next;
                    continue;
                }

                size_t dC = p.dstC - dc;
                if (dC > F)
                {
                    __mmask32 tail = term == Term16bLast16b ? TailMask32(dC) : TailMask16(dC - F);
                    for (size_t i = 0; i < a.microS; i += 8)
                        ApplySpecV5MxN<term, type, 2, 8>(out, stride, block + i * DF, _bias, _params, mask + i, tail);
                }
                else
                {
                    for (size_t i = 0; i < a.microS; i += 8)
                        ApplySpecV5MxN<term, type, 1, 8>(out, stride, block + i * DF, _bias, _params, mask + i, TailMask16(dC));
                }
                break;
            }
        }

        template<SimdConvolutionActivationType type> static void SetLastConvV5(const ConvParam& p, LastConvPtr& lastConv)
        {
            if (p.dstT == SimdTensorData16b)
                lastConv = Convolution16bNhwcSpecV5Last<Term16bLast16b, type>;
            else
                lastConv = Convolution16bNhwcSpecV5Last<Term16bLast32f, type>;
        }

        SynetConvolution16bNhwcSpecV5::SynetConvolution16bNhwcSpecV5(const ConvParam& p)
            : Base::SynetConvolution16bNhwcSpecV5(p)
        {
            _preprocess = _src16b ? Reorder16bNhwcSpecV5 : Convert16bNhwcSpecV5;
            _bodyConv = Convolution16bNhwcSpecV5Body;
            switch (p.activation)
            {
            case SimdConvolutionActivationIdentity: SetLastConvV5<SimdConvolutionActivationRestrictRange>(p, _lastConv); break;
            case SimdConvolutionActivationRelu: SetLastConvV5<SimdConvolutionActivationRestrictRange>(p, _lastConv); break;
            case SimdConvolutionActivationLeakyRelu: SetLastConvV5<SimdConvolutionActivationPrelu>(p, _lastConv); break;
            case SimdConvolutionActivationRestrictRange: SetLastConvV5<SimdConvolutionActivationRestrictRange>(p, _lastConv); break;
            case SimdConvolutionActivationPrelu: SetLastConvV5<SimdConvolutionActivationPrelu>(p, _lastConv); break;
            case SimdConvolutionActivationElu: SetLastConvV5<SimdConvolutionActivationElu>(p, _lastConv); break;
            case SimdConvolutionActivationHswish: SetLastConvV5<SimdConvolutionActivationHswish>(p, _lastConv); break;
            case SimdConvolutionActivationMish: SetLastConvV5<SimdConvolutionActivationMish>(p, _lastConv); break;
            case SimdConvolutionActivationHardSigmoid: SetLastConvV5<SimdConvolutionActivationHardSigmoid>(p, _lastConv); break;
            case SimdConvolutionActivationSwish: SetLastConvV5<SimdConvolutionActivationSwish>(p, _lastConv); break;
            case SimdConvolutionActivationGelu: SetLastConvV5<SimdConvolutionActivationGelu>(p, _lastConv); break;
            default: assert(0);
            }
        }
    }
#endif
}
