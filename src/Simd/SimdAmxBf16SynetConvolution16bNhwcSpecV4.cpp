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
#include "Simd/SimdSet.h"
#include "Simd/SimdCopy.h"
#include "Simd/SimdTile.h"

namespace Simd
{
#if (defined(SIMD_AMXBF16_ENABLE) || (defined(SIMD_AVX512BW_ENABLE) && defined(SIMD_AMX_EMULATE)))
    namespace AmxBf16
    {
        typedef Base::SynetConvolution16bNhwcSpecV4::AlgParam AlgParam;
        typedef Base::SynetConvolution16bNhwcSpecV4::ConvolutionPtr ConvolutionPtr;

        //-------------------------------------------------------------------------------------------------

        static void SetTileConfSpecV4(int rows, bool twoM)
        {
            if (rows == 16)
            {
                SetTileConfFull();
                return;
            }
            TileConf conf(false);
            uint8_t r = (uint8_t)rows;
            if (twoM)
            {
                conf.rows[0] = conf.rows[1] = conf.rows[2] = conf.rows[3] = r;
                conf.rows[4] = conf.rows[5] = r;
            }
            else
            {
                conf.rows[0] = r;
                conf.rows[1] = r;
                conf.rows[4] = r;
            }
            _tile_loadconfig(&conf);
            TileConfChanged(0, 1);
        }

        //-------------------------------------------------------------------------------------------------

        static void Zero16bNhwcSpecV4(uint16_t* dst, size_t size)
        {
            Avx512bw::SetZeros(dst, size);
        }

        static void Convert16bNhwcSpecV4(const uint8_t* src8, const ConvParam& p, const AlgParam& a, uint16_t* dst)
        {
            const float* src = (float*)src8;
            size_t srcC = p.srcC, srcCDF = Simd::AlignLo(srcC, DF);
            __mmask32 tailC = TailMask32(srcC - srcCDF);
            size_t rowD = a.srcW * a.srcC;
            if (p.padY)
                Zero16bNhwcSpecV4(dst, p.padY * rowD);
            for (size_t y = 0; y < p.srcH; ++y)
            {
                uint16_t* row = dst + (y + p.padY) * rowD;
                if (p.padX)
                    Zero16bNhwcSpecV4(row, p.padX * a.srcC);
                const float* s = src + y * p.srcW * srcC;
                uint16_t* d = row + p.padX * a.srcC;
                if (tailC)
                {
                    for (size_t x = 0; x < p.srcW; ++x)
                    {
                        size_t c = 0;
                        for (; c < srcCDF; c += DF)
                            Float32ToBFloat16(s + c, d + c);
                        Float32ToBFloat16(s + c, d + c, tailC, tailC);
                        Zero16bNhwcSpecV4(d + srcC, a.srcC - srcC);
                        s += srcC;
                        d += a.srcC;
                    }
                }
                else
                {
                    size_t rowS = p.srcW * srcC;
                    for (size_t c = 0; c < rowS; c += DF)
                        Float32ToBFloat16(s + c, d + c);
                }
                if (p.padW)
                    Zero16bNhwcSpecV4(row + (p.padX + p.srcW) * a.srcC, p.padW * a.srcC);
            }
            if (p.padH)
                Zero16bNhwcSpecV4(dst + (p.padY + p.srcH) * rowD, p.padH * rowD);
        }

        static void Reorder16bNhwcSpecV4(const uint8_t* src8, const ConvParam& p, const AlgParam& a, uint16_t* dst)
        {
            const uint16_t* src = (uint16_t*)src8;
            size_t srcC = p.srcC, srcCDF = Simd::AlignLo(srcC, DF);
            __mmask32 tailC = TailMask32(srcC - srcCDF);
            size_t rowD = a.srcW * a.srcC;
            if (p.padY)
                Zero16bNhwcSpecV4(dst, p.padY * rowD);
            for (size_t y = 0; y < p.srcH; ++y)
            {
                uint16_t* row = dst + (y + p.padY) * rowD;
                if (p.padX)
                    Zero16bNhwcSpecV4(row, p.padX * a.srcC);
                const uint16_t* s = src + y * p.srcW * srcC;
                uint16_t* d = row + p.padX * a.srcC;
                if (tailC)
                {
                    for (size_t x = 0; x < p.srcW; ++x)
                    {
                        size_t c = 0;
                        for (; c < srcCDF; c += DF)
                            Avx512bw::Copy(s + c, d + c);
                        Avx512bw::Copy(s + c, d + c, tailC, tailC);
                        Zero16bNhwcSpecV4(d + srcC, a.srcC - srcC);
                        s += srcC;
                        d += a.srcC;
                    }
                }
                else
                    memcpy(d, s, p.srcW * srcC * sizeof(uint16_t));
                if (p.padW)
                    Zero16bNhwcSpecV4(row + (p.padX + p.srcW) * a.srcC, p.padW * a.srcC);
            }
            if (p.padH)
                Zero16bNhwcSpecV4(dst + (p.padY + p.srcH) * rowD, p.padH * rowD);
        }

        //-------------------------------------------------------------------------------------------------

        template<Term16bType term, SimdConvolutionActivationType type> struct PostprocessV4
        {
            __m512 bias[2], params[2];
            size_t stride;
            __mmask32 mask;

            SIMD_INLINE PostprocessV4(const float* b, const float* p, int oc0, int oc)
            {
                bias[0] = _mm512_loadu_ps(b + oc0);
                bias[1] = _mm512_loadu_ps(b + oc0 + F);
                if (type == SimdConvolutionActivationPrelu)
                {
                    params[0] = _mm512_loadu_ps(p + oc0);
                    params[1] = _mm512_loadu_ps(p + oc0 + F);
                }
                else
                {
                    params[0] = _mm512_set1_ps(p[0]);
                    params[1] = _mm512_set1_ps(p[1]);
                }
                stride = size_t(oc) * (term == Term16bLast16b ? 2 : 4);
                mask = TailMask32(oc - oc0);
            }

            template<bool tail> SIMD_INLINE void Store(const float* acc, uint8_t* dst) const
            {
                __m512 v0 = Activate<type>(_mm512_add_ps(_mm512_loadu_ps(acc + 0), bias[0]), params, 0);
                __m512 v1 = Activate<type>(_mm512_add_ps(_mm512_loadu_ps(acc + F), bias[1]), params, 1);
                if (term == Term16bLast16b)
                {
                    __m512i value = (__m512i)_mm512_cvtne2ps_pbh(v1, v0);
                    if (tail)
                        _mm512_mask_storeu_epi16(dst, mask, value);
                    else
                        _mm512_storeu_si512(dst, value);
                }
                else if (tail)
                {
                    _mm512_mask_storeu_ps((float*)dst, (__mmask16)mask, v0);
                    if (mask >> 16)
                        _mm512_mask_storeu_ps((float*)dst + F, (__mmask16)(mask >> 16), v1);
                }
                else
                {
                    _mm512_storeu_ps((float*)dst, v0);
                    _mm512_storeu_ps((float*)dst + F, v1);
                }
            }

            template<bool tail> SIMD_INLINE void StoreRows(const float* acc, int rows, uint8_t* dst) const
            {
                for (int r = 0; r < rows; ++r)
                    Store<tail>(acc + r * DF, dst + r * stride);
            }

            SIMD_INLINE void StoreRows(const float* acc, int rows, uint8_t* dst) const
            {
                if (mask == __mmask32(-1))
                    StoreRows<false>(acc, rows, dst);
                else
                    StoreRows<true>(acc, rows, dst);
            }
        };

        //-------------------------------------------------------------------------------------------------

        static void Gemm16x32(const uint16_t* src, int oh, int ow, int wp, int ic, int kh, int kw, const uint16_t* weight, float* acc)
        {
            _tile_zero(0);
            _tile_zero(1);
            const int strideS = ic * (int)sizeof(uint16_t);
            const int nK = kh * kw * (ic / 32);
            const uint16_t* b = weight;
            _tile_loadd(4, src + ((size_t)oh * wp + ow) * ic, strideS);
            _tile_stream_loadd(6, b, 64);
            int step = 0;
            for (int y = 0; y < kh; ++y)
            {
                for (int x = 0; x < kw; ++x)
                {
                    const uint16_t* row = src + ((size_t)(oh + y) * wp + (ow + x)) * ic;
                    for (int c = 0; c < ic; c += 32, ++step)
                    {
                        const uint16_t* nextA = row + c;
                        const uint16_t* nextB = weight + (size_t)step * 1024;
                        if (step == 0)
                            continue;
                        _tile_stream_loadd(7, b + 512, 64);
                        _tile_dpbf16ps(0, 4, 6);
                        _tile_dpbf16ps(1, 4, 7);
                        _tile_loadd(4, nextA, strideS);
                        _tile_stream_loadd(6, nextB, 64);
                        b = nextB;
                    }
                }
            }
            if (nK > 0)
            {
                _tile_stream_loadd(7, b + 512, 64);
                _tile_dpbf16ps(0, 4, 6);
                _tile_stored(0, acc, 128);
                _tile_dpbf16ps(1, 4, 7);
                _tile_stored(1, acc + 16, 128);
            }
        }

        template<Term16bType term, SimdConvolutionActivationType type, bool tail = false> static SIMD_INLINE void GemmStep(
            const uint16_t* next, const uint16_t*& src1, size_t gap, int stride, const uint16_t*& weight,
            const PostprocessV4<term, type>* post = NULL, const float* prev = NULL, uint8_t* dst = NULL)
        {
            _tile_loadd(5, src1, stride);
            _tile_stream_loadd(7, weight + 512, 64);
            _tile_dpbf16ps(0, 4, 6);
            if (post)
                post->template Store<tail>(prev, dst);
            _tile_dpbf16ps(1, 4, 7);
            _tile_loadd(4, next, stride);
            _tile_dpbf16ps(2, 5, 6);
            if (post)
                post->template Store<tail>(prev + DF, dst + post->stride);
            weight += 1024;
            _tile_stream_loadd(6, weight, 64);
            _tile_dpbf16ps(3, 5, 7);
            src1 = next + gap;
        }

        // The two halves cover adjacent rows for narrow outputs or consecutive groups of 16 columns.
        template<Term16bType term, SimdConvolutionActivationType type, bool tail = false> static void Gemm32x32(
            const uint16_t* src, const AlgParam& a, size_t gap, const uint16_t* weight, float* acc,
            const PostprocessV4<term, type>* post = NULL, const float* prev = NULL, uint8_t* dst = NULL, int rows = 16, size_t jump = 16)
        {
            _tile_zero(0);
            _tile_zero(1);
            _tile_zero(2);
            _tile_zero(3);
            const int stride = int(a.srcC * sizeof(uint16_t));
            const uint16_t* src1 = src + gap;
            const size_t* offs = a.srcOffs.data;
            const size_t nK = a.srcOffs.size;
            _tile_loadd(4, src, stride);
            _tile_stream_loadd(6, weight, 64);
            // Alternate halves of the previous block, processing two positions per K step.
            size_t k = 1;
            int end = 0;
            if (post)
            {
                // Keep the vectors local across the interleaved tile loads and output stores.
                const PostprocessV4<term, type> block = *post;
                end = Simd::Min(rows / 2, int((nK - 1) / 2)) * 2;
                for (int r = 0; r < end; r += 2)
                {
                    GemmStep<term, type, tail>(src + offs[k++], src1, gap, stride, weight, &block,
                        prev + r * DF, dst + r * block.stride);
                    GemmStep<term, type, tail>(src + offs[k++], src1, gap, stride, weight, &block,
                        prev + (16 + r) * DF, dst + (jump + r) * block.stride);
                }
            }
            for (; k < nK; ++k)
                GemmStep<term, type>(src + offs[k], src1, gap, stride, weight);
            if (post && end < rows)
            {
                post->template StoreRows<tail>(prev + end * DF, rows - end, dst + end * post->stride);
                post->template StoreRows<tail>(prev + (16 + end) * DF, rows - end, dst + (jump + end) * post->stride);
            }
            _tile_loadd(5, src1, stride);
            _tile_stream_loadd(7, weight + 512, 64);
            _tile_dpbf16ps(0, 4, 6);
            _tile_stored(0, acc, 128);
            _tile_dpbf16ps(1, 4, 7);
            _tile_stored(1, acc + 16, 128);
            _tile_dpbf16ps(2, 5, 6);
            _tile_stored(2, acc + 16 * 32, 128);
            _tile_dpbf16ps(3, 5, 7);
            _tile_stored(3, acc + 16 * 32 + 16, 128);
        }

        //-------------------------------------------------------------------------------------------------

        template<Term16bType term, SimdConvolutionActivationType type> void Convolution16bNhwcSpecV4(const uint16_t* src, const ConvParam& p, const AlgParam& a,
            const uint16_t* weight, const float* bias, const float* params, uint8_t* dst)
        {
            const int ic = (int)a.srcC, oc = (int)p.dstC, kh = (int)p.kernelY, kw = (int)p.kernelX;
            const int wp = (int)a.srcW, hp = (int)a.srcH, dstH = (int)p.dstH, dstW = (int)p.dstW;
            const int elem = term == Term16bLast16b ? 2 : 4;
            typedef PostprocessV4<term, type> Post;
            const size_t weightBlock = a.weightStep;
            SIMD_ALIGNED(SIMD_ALIGN) float acc[2 * 32 * 32];

            if (dstW < 32)
            {
                const size_t panelBytes = weightBlock * sizeof(uint16_t);
                const size_t budget = 1536u * 1024u;
                const int pairs = dstH / 2;
                int chunkPairs = pairs > 0 ? pairs : 1;
                const size_t imageBytes = (size_t)hp * wp * ic * sizeof(uint16_t);
                if (pairs > 1 && imageBytes + panelBytes > budget)
                {
                    chunkPairs = 1;
                    for (int np = 1; np <= pairs; ++np)
                    {
                        int h = Simd::Min(hp, 2 * np + kh - 1);
                        size_t bytes = (size_t)h * wp * ic * sizeof(uint16_t) + panelBytes;
                        if (bytes <= budget)
                            chunkPairs = np;
                    }
                }
                const int full = dstW / 16;
                const int tail = dstW % 16;
                for (int pc = 0; pc < pairs; pc += chunkPairs)
                {
                    int np = Simd::Min(chunkPairs, pairs - pc);
                    for (int part = 0; part < full + (tail != 0); ++part)
                    {
                        const int rows = part < full ? 16 : tail;
                        const int ow = part * 16;
                        SetTileConfSpecV4(rows, true);
                        for (int oc0 = 0; oc0 < oc; oc0 += 32)
                        {
                            const uint16_t* w = weight + (size_t)(oc0 / 32) * weightBlock;
                            const size_t gap = a.srcW * a.srcC;
                            const uint16_t* in = src + ((size_t)pc * 2 * wp + ow) * ic;
                            uint8_t* out = dst + (((size_t)pc * 2 * dstW + ow) * oc + oc0) * elem;
                            float* prev = acc;
                            float* next = acc + 1024;
                            Gemm32x32<term, type>(in, a, gap, w, prev);
                            const Post post(bias, params, oc0, oc);
                            for (int pi = 1; pi < np; ++pi)
                            {
                                in += 2 * gap;
                                if (oc0 + 32 <= oc)
                                    Gemm32x32<term, type, false>(in, a, gap, w, next, &post, prev, out, rows, dstW);
                                else
                                    Gemm32x32<term, type, true>(in, a, gap, w, next, &post, prev, out, rows, dstW);
                                std::swap(prev, next);
                                out += (size_t)2 * dstW * oc * elem;
                            }
                            post.StoreRows(prev, rows, out);
                            post.StoreRows(prev + 512, rows, out + dstW * post.stride);
                        }
                    }
                }
                if ((dstH % 2) != 0)
                {
                    int oh = dstH - 1;
                    int ow = 0;
                    for (; ow + 16 <= dstW; ow += 16)
                    {
                        SetTileConfFull();
                        for (int oc0 = 0; oc0 < oc; oc0 += 32)
                        {
                            const uint16_t* w = weight + (size_t)(oc0 / 32) * weightBlock;
                            Gemm16x32(src, oh, ow, wp, ic, kh, kw, w, acc);
                            Post(bias, params, oc0, oc).StoreRows(acc, 16, dst + (((size_t)oh * dstW + ow) * oc + oc0) * elem);
                        }
                    }
                    if (ow < dstW)
                    {
                        int rows = dstW - ow;
                        SetTileConfSpecV4(rows, false);
                        for (int oc0 = 0; oc0 < oc; oc0 += 32)
                        {
                            const uint16_t* w = weight + (size_t)(oc0 / 32) * weightBlock;
                            Gemm16x32(src, oh, ow, wp, ic, kh, kw, w, acc);
                            Post(bias, params, oc0, oc).StoreRows(acc, rows, dst + (((size_t)oh * dstW + ow) * oc + oc0) * elem);
                        }
                    }
                }
            }
            else
            {
                SetTileConfFull();
                for (int oh = 0; oh < dstH; ++oh)
                {
                    int ow = 0;
                    for (; ow + 32 <= dstW; ow += 32)
                    {
                        const uint16_t* in = src + ((size_t)oh * wp + ow) * ic;
                        uint8_t* out = dst + ((size_t)oh * dstW + ow) * oc * elem;
                        float* prev = acc;
                        float* next = acc + 1024;
                        int oc0 = 0;
                        Gemm32x32<term, type>(in, a, 16 * a.srcC, weight, prev);
                        for (; oc0 + 32 < oc; oc0 += 32)
                        {
                            const uint16_t* w = weight + (size_t)(oc0 / 32 + 1) * weightBlock;
                            const Post post(bias, params, oc0, oc);
                            Gemm32x32<term, type>(in, a, 16 * a.srcC, w, next, &post, prev, out + oc0 * elem);
                            std::swap(prev, next);
                        }
                        Post(bias, params, oc0, oc).StoreRows(prev, 32, out + oc0 * elem);
                    }
                    while (ow < dstW)
                    {
                        int rows = Simd::Min(16, dstW - ow);
                        SetTileConfSpecV4(rows, false);
                        for (int oc0 = 0; oc0 < oc; oc0 += 32)
                        {
                            const uint16_t* w = weight + (size_t)(oc0 / 32) * weightBlock;
                            Gemm16x32(src, oh, ow, wp, ic, kh, kw, w, acc);
                            Post(bias, params, oc0, oc).StoreRows(acc, rows, dst + (((size_t)oh * dstW + ow) * oc + oc0) * elem);
                        }
                        ow += rows;
                        SetTileConfFull();
                    }
                }
            }
            SetTileConfFull(true);
        }

        //-------------------------------------------------------------------------------------------------

        template<Term16bType term, SimdConvolutionActivationType type> SIMD_INLINE void SetConvolution(ConvolutionPtr& convolution)
        {
            convolution = Convolution16bNhwcSpecV4<term, type>;
        }

        template<SimdConvolutionActivationType type> SIMD_INLINE void SetConvolution(const ConvParam& p, ConvolutionPtr& convolution)
        {
            if (p.dstT == SimdTensorData16b)
                SetConvolution<Term16bLast16b, type>(convolution);
            else
                SetConvolution<Term16bLast32f, type>(convolution);
        }

        SynetConvolution16bNhwcSpecV4::SynetConvolution16bNhwcSpecV4(const ConvParam& p)
            : Base::SynetConvolution16bNhwcSpecV4(p)
        {
            SetAlgParam();
            if (_src16b)
                _preprocess = Reorder16bNhwcSpecV4;
            else
                _preprocess = Convert16bNhwcSpecV4;
            switch (p.activation)
            {
            case SimdConvolutionActivationIdentity: SetConvolution<SimdConvolutionActivationRestrictRange>(p, _convolution); break;
            case SimdConvolutionActivationRelu: SetConvolution<SimdConvolutionActivationRestrictRange>(p, _convolution); break;
            case SimdConvolutionActivationLeakyRelu: SetConvolution<SimdConvolutionActivationPrelu>(p, _convolution); break;
            case SimdConvolutionActivationRestrictRange: SetConvolution<SimdConvolutionActivationRestrictRange>(p, _convolution); break;
            case SimdConvolutionActivationPrelu: SetConvolution<SimdConvolutionActivationPrelu>(p, _convolution); break;
            case SimdConvolutionActivationElu: SetConvolution<SimdConvolutionActivationElu>(p, _convolution); break;
            case SimdConvolutionActivationHswish: SetConvolution<SimdConvolutionActivationHswish>(p, _convolution); break;
            case SimdConvolutionActivationMish: SetConvolution<SimdConvolutionActivationMish>(p, _convolution); break;
            case SimdConvolutionActivationHardSigmoid: SetConvolution<SimdConvolutionActivationHardSigmoid>(p, _convolution); break;
            case SimdConvolutionActivationSwish: SetConvolution<SimdConvolutionActivationSwish>(p, _convolution); break;
            case SimdConvolutionActivationGelu: SetConvolution<SimdConvolutionActivationGelu>(p, _convolution); break;
            default: assert(0);
            }
        }
    }
#endif
}
