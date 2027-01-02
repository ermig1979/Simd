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
#include "Simd/SimdAvx512bw.h"
#include "Simd/SimdCpu.h"
#include "Simd/SimdTile.h"
#include "Simd/SimdCopy.h"
#include "Simd/SimdSet.h"
#include "Simd/SimdSynetApply16b.h"

namespace Simd
{
#if (defined(SIMD_AMXBF16_ENABLE) || (defined(SIMD_AVX512BW_ENABLE) && defined(SIMD_AMX_EMULATE)))
    namespace AmxBf16
    {
        typedef Base::SynetConvolution16bNhwcGemmV3::AlgParam AlgParam;
        typedef Base::SynetConvolution16bNhwcGemmV3::GemmPtr GemmPtr;

        //-----------------------------------------------------------------------------------------

        static void Convolution16bNhwcGemmV3_ConvertAnyD(const uint8_t* src8, const ConvParam& p, const AlgParam& a, size_t yBeg, size_t yEnd, uint16_t* dst)
        {
            const float* src = (float*)src8;
            size_t srcC32 = AlignLo(p.srcC, 32);
            __mmask16 srcMask0 = TailMask16(p.srcC - srcC32 - F * 0);
            __mmask16 srcMask1 = TailMask16(p.srcC - srcC32 - F * 1);
            __mmask32 dstMask = TailMask32(p.srcC - srcC32);
            __mmask32 gapMask = TailMask32(a.bufK - a.K);
            for (size_t dy = yBeg, dr = 0; dy < yEnd; ++dy)
            {
                for (size_t dx = 0; dx < p.dstW; ++dx, ++dr)
                {
                    uint16_t* row = dst + dr * a.bufK;
                    for (size_t ky = 0, k = 0; ky < p.kernelY; ky++)
                    {
                        size_t sy = dy * p.strideY + ky * p.dilationY - p.padY;
                        if (sy < p.srcH)
                        {
                            for (size_t kx = 0; kx < p.kernelX; kx++)
                            {
                                size_t sx = dx * p.strideX + kx * p.dilationX - p.padX;
                                if (sx < p.srcW)
                                {
                                    const float* ps = src + (sy * p.srcW + sx) * p.srcC;
                                    size_t sc = 0;
                                    for (; sc < srcC32; sc += 32)
                                        ConvertA(ps + sc, row + sc);
                                    if (srcC32 < p.srcC)
                                        ConvertA(ps + sc, row + sc, srcMask0, srcMask1, dstMask);
                                    row += p.srcC;
                                }
                                else
                                {
                                    SetZeros(row, srcC32, dstMask);
                                    row += p.srcC;
                                }
                            }
                        }
                        else
                        {
                            SetZeros(row, p.kernelX * p.srcC);
                            row += p.kernelX * p.srcC;
                        }
                    }
                    SetZero(row, gapMask);
                }
            }
        }

        static void Convolution16bNhwcGemmV3_ConvertAnyD_1d32ck(const uint8_t* src8, const ConvParam& p, const AlgParam& a, size_t yBeg, size_t yEnd, uint16_t* dst)
        {
            assert(p.IsDilation(1) && p.srcC <= 8 && p.srcC * p.kernelX <= 32);
            const float* src = (float*)src8;
            size_t K = a.bufK, C = p.srcC, C32 = AlignLo(C, 32), kY = p.kernelY, kX = p.kernelX, kcX = kX * C, sX = p.strideX, cW = p.srcW * C, scX = sX * C;
            // The padded borders can overlap on small outputs.
            const size_t dyB = Min(p.dstH, DivHi(p.padY, p.strideY)), dxB = Min(p.dstW, DivHi(p.padX, p.strideX));
            const size_t dyE = p.dstH - Min(p.dstH, DivHi(p.padH, p.strideY)), dxE = p.dstW - Min(p.dstW, DivHi(p.padW, p.strideX));
            __mmask32 gM = TailMask32(K - a.K), kcM = TailMask32(kcX);
            __mmask16 skcM0 = TailMask16(kcX - F * 0), skcM1 = TailMask16(kcX - F * 1);
            __mmask8 cM = TailMask8(C);
            for (size_t dy = yBeg, dr = 0; dy < yEnd; ++dy)
            {
                size_t dx = 0;
                for (; dx < dxB; ++dx, dst += K)
                {
                    uint16_t* pd = dst;
                    ptrdiff_t sxcB = (dx * sX - p.padX) * C, sxcE = sxcB + kcX;
                    for (size_t ky = 0; ky < kY; ky++)
                    {
                        size_t sy = dy * p.strideY + ky - p.padY;
                        if (sy < p.srcH)
                        {
                            for (ptrdiff_t sxc = sxcB; sxc < sxcE; sxc += C, pd += C)
                            {
                                if ((size_t)sxc < cW)
                                    ConvertAq(src + sy * cW + sxc, pd, cM);
                                else
                                    _mm_mask_storeu_epi16(pd, cM, _mm_setzero_si128());
                            }
                        }
                        else
                        {
                            _mm512_mask_storeu_epi16(pd, kcM, _mm512_setzero_si512());
                            pd += kcX;
                        }
                    }
                    _mm512_mask_storeu_epi16(pd, gM, _mm512_setzero_si512());
                }
                if (dy >= dyB && dy < dyE && dx < dxE)
                {
                    const float* ps = src + (dy * p.strideY - p.padY) * cW + (dx * sX - p.padX) * C;
                    for (; dx < dxE; ++dx, dst += K, ps += scX)
                    {
                        uint16_t* pd = dst;
                        for (size_t ky = 0; ky < kY; ky++, pd += kcX)
                            ConvertA(ps + ky * cW, pd, skcM0, skcM1, kcM);
                        _mm512_mask_storeu_epi16(pd, gM, _mm512_setzero_si512());
                    }
                }
                else
                {
                    for (; dx < dxE; ++dx, dst += K)
                    {
                        uint16_t* pd = dst;
                        ptrdiff_t sxcB = (dx * sX - p.padX) * C;
                        for (size_t ky = 0; ky < kY; ky++)
                        {
                            size_t sy = dy * p.strideY + ky - p.padY;
                            if (sy < p.srcH)
                                ConvertA(src + sy * cW + sxcB, pd, skcM0, skcM1, kcM);
                            else
                                _mm512_mask_storeu_epi16(pd, kcM, _mm512_setzero_si512());
                            pd += kcX;
                        }
                        _mm512_mask_storeu_epi16(pd, gM, _mm512_setzero_si512());
                    }
                }
                for (; dx < p.dstW; ++dx, dst += K)
                {
                    uint16_t* pd = dst;
                    ptrdiff_t sxcB = (dx * sX - p.padX) * C, sxcE = sxcB + kcX;
                    for (size_t ky = 0; ky < kY; ky++)
                    {
                        size_t sy = dy * p.strideY + ky - p.padY;
                        if (sy < p.srcH)
                        {
                            for (ptrdiff_t sxc = sxcB; sxc < sxcE; sxc += C, pd += C)
                            {
                                if ((size_t)sxc < cW)
                                    ConvertAq(src + sy * cW + sxc, pd, cM);
                                else
                                    _mm_mask_storeu_epi16(pd, cM, _mm_setzero_si128());
                            }
                        }
                        else
                        {
                            _mm512_mask_storeu_epi16(pd, kcM, _mm512_setzero_si512());
                            pd += kcX;
                        }
                    }
                    _mm512_mask_storeu_epi16(pd, gM, _mm512_setzero_si512());
                }
            }
        }

        static void Convolution16bNhwcGemmV3_ConvertAnyR(const uint8_t* src8, const ConvParam& p, const AlgParam& a, size_t yBeg, size_t yEnd, uint16_t* dst)
        {
            const float* src = (float*)src8;
            size_t srcC32 = AlignLo(p.srcC, 32);
            assert(p.srcC == srcC32);
            for (size_t dy = yBeg, dr = 0; dy < yEnd; ++dy)
            {
                for (size_t dx = 0; dx < p.dstW; ++dx, ++dr)
                {
                    size_t drB = dr & (~15), drO = dr & 15;
                    uint16_t* row = dst + drB * a.bufK + drO * 32;
                    for (size_t ky = 0, k = 0; ky < p.kernelY; ky++)
                    {
                        size_t sy = dy * p.strideY + ky * p.dilationY - p.padY;
                        if (sy < p.srcH)
                        {
                            for (size_t kx = 0; kx < p.kernelX; kx++)
                            {
                                size_t sx = dx * p.strideX + kx * p.dilationX - p.padX;
                                if (sx < p.srcW)
                                {
                                    const float* ps = src + (sy * p.srcW + sx) * p.srcC;
                                    for (size_t sc = 0; sc < srcC32; sc += 32, row += 512)
                                        ConvertA(ps + sc, row);
                                }
                                else
                                {
                                    for (size_t sc = 0; sc < srcC32; sc += 32, row += 512)
                                        SetZero(row);
                                }
                            }
                        }
                        else
                        {
                            for (size_t sc = 0, scN = p.kernelX * srcC32; sc < scN; sc += 32, row += 512)
                                SetZero(row);
                        }
                    }
                }
            }
        }

        static void Convolution16bNhwcGemmV3_Convert1x1R(const uint8_t* src8, const ConvParam& p, const AlgParam& a, size_t M, uint16_t* dst)
        {
            const float* src = (float*)src8;
            size_t srcC32 = AlignLo(p.srcC, 32);
            __mmask16 srcMask0 = TailMask16(p.srcC - srcC32 - F * 0);
            __mmask16 srcMask1 = TailMask16(p.srcC - srcC32 - F * 1);
            for (size_t i = 0; i < M; i += 16)
            {
                size_t m = Min(i + 16, M) - i;
                size_t sc = 0;
                for (; sc < srcC32; sc += 32)
                {
                    size_t j = 0;
                    for(; j < m; ++j)
                        ConvertA(src + sc + j * p.srcC, dst + j * 32 + sc * 16);
                    for (; j < 16; ++j)
                        SetZero(dst + j * 32 + sc * 16);
                }
                if (srcC32 < p.srcC)
                {
                    size_t j = 0;
                    for (; j < m; ++j)
                        ConvertA(src + sc + j * p.srcC, dst + j * 32 + sc * 16, srcMask0, srcMask1);
                    for (; j < 16; ++j)
                        SetZero(dst + j * 32 + sc * 16);
                }
                src += p.srcC * 16;
                dst += a.bufK * 16;
            }
        }

        static void Convolution16bNhwcGemmV3_ReorderAnyD(const uint8_t* src8, const ConvParam& p, const AlgParam& a, size_t yBeg, size_t yEnd, uint16_t* dst)
        {
            const uint16_t* src = (uint16_t*)src8;
            size_t srcC32 = AlignLo(p.srcC, 32);
            __mmask32 gapMask = TailMask32(a.bufK - a.K), tailMask = TailMask32(p.srcC - srcC32);
            for (size_t dy = yBeg, dr = 0; dy < yEnd; ++dy)
            {
                for (size_t dx = 0; dx < p.dstW; ++dx, ++dr)
                {
                    uint16_t* row = dst + dr * a.bufK;
                    for (size_t ky = 0, k = 0; ky < p.kernelY; ky++)
                    {
                        size_t sy = dy * p.strideY + ky * p.dilationY - p.padY;
                        if (sy < p.srcH)
                        {
                            for (size_t kx = 0; kx < p.kernelX; kx++)
                            {
                                size_t sx = dx * p.strideX + kx * p.dilationX - p.padX;
                                if (sx < p.srcW)
                                {
                                    Copy(src + (sy * p.srcW + sx) * p.srcC, srcC32, tailMask, row);
                                    row += p.srcC;
                                }
                                else
                                {
                                    SetZeros(row, srcC32, tailMask);
                                    row += p.srcC;
                                }
                            }
                        }
                        else
                        {
                            SetZeros(row, p.kernelX * p.srcC);
                            row += p.kernelX * p.srcC;
                        }
                    }
                    SetZero(row, gapMask);
                }
            }
        }

        static void Convolution16bNhwcGemmV3_ReorderAnyD_1d32ck(const uint8_t* src8, const ConvParam& p, const AlgParam& a, size_t yBeg, size_t yEnd, uint16_t* dst)
        {
            assert(p.IsDilation(1) && p.srcC <= 8 && p.srcC * p.kernelX <= 32);
            const uint16_t* src = (uint16_t*)src8;
            size_t K = a.bufK, C = p.srcC, C32 = AlignLo(C, 32), kY = p.kernelY, kX = p.kernelX, kcX = kX * C, sX = p.strideX, cW = p.srcW * C, scX = sX * C;
            // The padded borders can overlap on small outputs.
            const size_t dyB = Min(p.dstH, DivHi(p.padY, p.strideY)), dxB = Min(p.dstW, DivHi(p.padX, p.strideX));
            const size_t dyE = p.dstH - Min(p.dstH, DivHi(p.padH, p.strideY)), dxE = p.dstW - Min(p.dstW, DivHi(p.padW, p.strideX));
            __mmask32 gM = TailMask32(K - a.K), kcM = TailMask32(kcX);
            __mmask8 cM = TailMask8(C);
            for (size_t dy = yBeg, dr = 0; dy < yEnd; ++dy)
            {
                size_t dx = 0;
                for (; dx < dxB; ++dx, dst += K)
                {
                    uint16_t* pd = dst;
                    ptrdiff_t sxcB = (dx * sX - p.padX) * C, sxcE = sxcB + kcX;
                    for (size_t ky = 0; ky < kY; ky++)
                    {
                        size_t sy = dy * p.strideY + ky - p.padY;
                        if (sy < p.srcH)
                        {
                            for (ptrdiff_t sxc = sxcB; sxc < sxcE; sxc += C, pd += C)
                            {
                                if ((size_t)sxc < cW)
                                    _mm_mask_storeu_epi16(pd, cM, _mm_maskz_loadu_epi16(cM, src + sy * cW + sxc));
                                else
                                    _mm_mask_storeu_epi16(pd, cM, _mm_setzero_si128());
                            }
                        }
                        else
                        {
                            _mm512_mask_storeu_epi16(pd, kcM, _mm512_setzero_si512());
                            pd += kcX;
                        }
                    }
                    _mm512_mask_storeu_epi16(pd, gM, _mm512_setzero_si512());
                }
                if (dy >= dyB && dy < dyE && dx < dxE)
                {
                    const uint16_t* ps = src + (dy * p.strideY - p.padY) * cW + (dx * sX - p.padX) * C;
                    for (; dx < dxE; ++dx, dst += K, ps += scX)
                    {
                        uint16_t* pd = dst;
                        for (size_t ky = 0; ky < kY; ky++, pd += kcX)
                            _mm512_mask_storeu_epi16(pd, kcM, _mm512_maskz_loadu_epi16(kcM, ps + ky * cW));
                        _mm512_mask_storeu_epi16(pd, gM, _mm512_setzero_si512());
                    }
                }
                else
                {
                    for (; dx < dxE; ++dx, dst += K)
                    {
                        uint16_t* pd = dst;
                        ptrdiff_t sxcB = (dx * sX - p.padX) * C;
                        for (size_t ky = 0; ky < kY; ky++)
                        {
                            size_t sy = dy * p.strideY + ky - p.padY;
                            if (sy < p.srcH)
                                _mm512_mask_storeu_epi16(pd, kcM, _mm512_maskz_loadu_epi16(kcM, src + sy * cW + sxcB));
                            else
                                _mm512_mask_storeu_epi16(pd, kcM, _mm512_setzero_si512());
                            pd += kcX;
                        }
                        _mm512_mask_storeu_epi16(pd, gM, _mm512_setzero_si512());
                    }
                }
                for (; dx < p.dstW; ++dx, dst += K)
                {
                    uint16_t* pd = dst;
                    ptrdiff_t sxcB = (dx * sX - p.padX) * C, sxcE = sxcB + kcX;
                    for (size_t ky = 0; ky < kY; ky++)
                    {
                        size_t sy = dy * p.strideY + ky - p.padY;
                        if (sy < p.srcH)
                        {
                            for (ptrdiff_t sxc = sxcB; sxc < sxcE; sxc += C, pd += C)
                            {
                                if ((size_t)sxc < cW)
                                    _mm_mask_storeu_epi16(pd, cM, _mm_maskz_loadu_epi16(cM, src + sy * cW + sxc));
                                else
                                    _mm_mask_storeu_epi16(pd, cM, _mm_setzero_si128());
                            }
                        }
                        else
                        {
                            _mm512_mask_storeu_epi16(pd, kcM, _mm512_setzero_si512());
                            pd += kcX;
                        }
                    }
                    _mm512_mask_storeu_epi16(pd, gM, _mm512_setzero_si512());
                }
            }
        }

        static void Convolution16bNhwcGemmV3_ReorderAnyR(const uint8_t* src8, const ConvParam& p, const AlgParam& a, size_t yBeg, size_t yEnd, uint16_t* dst)
        {
            const uint16_t* src = (uint16_t*)src8;
            size_t srcC32 = AlignLo(p.srcC, 32);
            assert(p.srcC == srcC32);
            for (size_t dy = yBeg, dr = 0; dy < yEnd; ++dy)
            {
                for (size_t dx = 0; dx < p.dstW; ++dx, ++dr)
                {
                    size_t drB = dr & (~15), drO = dr & 15;
                    uint16_t* row = dst + drB * a.bufK + drO * 32;
                    for (size_t ky = 0, k = 0; ky < p.kernelY; ky++)
                    {
                        size_t sy = dy * p.strideY + ky * p.dilationY - p.padY;
                        if (sy < p.srcH)
                        {
                            for (size_t kx = 0; kx < p.kernelX; kx++)
                            {
                                size_t sx = dx * p.strideX + kx * p.dilationX - p.padX;
                                if (sx < p.srcW)
                                {
                                    const uint16_t* ps = src + (sy * p.srcW + sx) * p.srcC;
                                    for (size_t sc = 0; sc < srcC32; sc += 32, row += 512)
                                        Avx512bw::Copy(ps + sc, row);
                                }
                                else
                                {
                                    for (size_t sc = 0; sc < srcC32; sc += 32, row += 512)
                                        SetZero(row);
                                }
                            }
                        }
                        else
                        {
                            for (size_t sc = 0, scN = p.kernelX * srcC32; sc < scN; sc += 32, row += 512)
                                SetZero(row);
                        }
                    }
                }
            }
        }

        static void Convolution16bNhwcGemmV3_Reorder1x1R(const uint8_t* src8, const ConvParam& p, const AlgParam& a, size_t M, uint16_t* dst)
        {
            const uint16_t* src = (uint16_t*)src8;
            size_t srcC32 = AlignLo(p.srcC, 32);
            __mmask32 srcMask = TailMask32(p.srcC - srcC32);
            for (size_t i = 0; i < M; i += 16)
            {
                size_t m = Min(i + 16, M) - i;
                size_t sc = 0;
                for (; sc < srcC32; sc += 32)
                {
                    size_t j = 0;
                    for (; j < m; ++j)
                        Avx512bw::Copy(src + sc + j * p.srcC, dst + j * 32 + sc * 16);
                    for (; j < 16; ++j)
                        SetZero(dst + j * 32 + sc * 16);
                }
                if (srcC32 < p.srcC)
                {
                    size_t j = 0;
                    for (; j < m; ++j)
                        Avx512bw::Copy(src + sc + j * p.srcC, dst + j * 32 + sc * 16, srcMask);
                    for (; j < 16; ++j)
                        SetZero(dst + j * 32 + sc * 16);
                }
                src += p.srcC * 16;
                dst += a.bufK * 16;
            }
        }

        //--------------------------------------------------------------------------------------------------

        // Reuse a full 32-position input tile in L1 and stream the next 32 output channels from L2.
        template<Term16bType term, SimdConvolutionActivationType type, int step, bool tail> SIMD_INLINE void ApplyRows(
            uint8_t* dst, size_t dD, float* buf, const __m512* bias, const __m512* params, size_t& ds, size_t rows)
        {
            if (!tail || ds + step <= rows)
            {
                ApplyMxN<term, type, 0, 2, step>(dst + ds * dD, dD, buf + ds * DF, bias, params);
                ds += step;
            }
            else
                for (; ds < rows; ++ds)
                    ApplyMxN<term, type, 0, 2, 1>(dst + ds * dD, dD, buf + ds * DF, bias, params);
        }

        template<Term16bType term, SimdConvolutionActivationType type, bool apply, bool tail, int step> SIMD_INLINE void Convolution16bNhwcGemmV3_Gemm2x2(
            const uint16_t* src0, const ConvParam& p, const AlgParam& a, const uint16_t* weight0, const __m512* bias,
            const __m512* params, float* buf1, float* buf2, uint8_t* dst, size_t rows)
        {
            const int dD = int(p.dstC * a.elem), dS = (int)a.bufK, dW = 16, strideW = 64;
            const int stepS = a.reorderType ? 512 : 32, strideS = a.reorderType ? 64 : dS * 2;
            const int strideB = DF * sizeof(float);
            const uint16_t* src1 = src0 + 16 * dS;
            const uint16_t* weight1 = weight0 + a.bufK * F;

            _tile_zero(0);
            _tile_zero(1);
            _tile_zero(2);
            _tile_zero(3);

            // Apply four groups of rows per K iteration, reserving four groups for the last iteration.
            const int sC32 = (int)a.bufK - 32, aC32 = apply ? (8 / step - 1) * 32 : 0;
            int sc = 0;
            size_t ds = 0;

            _tile_loadd(4, src0, strideS);
            _tile_stream_loadd(6, weight0 + sc * dW, strideW);
            for (; sc < aC32; src1 += stepS)
            {
                _tile_stream_loadd(7, weight1 + sc * dW, strideW);
                _tile_dpbf16ps(0, 4, 6);
                ApplyRows<term, type, step, tail>(dst, dD, buf1, bias, params, ds, rows);
                _tile_loadd(5, src1, strideS);
                _tile_dpbf16ps(1, 4, 7);
                ApplyRows<term, type, step, tail>(dst, dD, buf1, bias, params, ds, rows);
                src0 += stepS;
                _tile_loadd(4, src0, strideS);
                _tile_dpbf16ps(2, 5, 6);
                ApplyRows<term, type, step, tail>(dst, dD, buf1, bias, params, ds, rows);
                sc += 32;
                _tile_stream_loadd(6, weight0 + sc * dW, strideW);
                _tile_dpbf16ps(3, 5, 7);
                ApplyRows<term, type, step, tail>(dst, dD, buf1, bias, params, ds, rows);
            }
            for (; sc < sC32; src1 += stepS)
            {
                _tile_stream_loadd(7, weight1 + sc * dW, strideW);
                _tile_dpbf16ps(0, 4, 6);
                _tile_loadd(5, src1, strideS);
                _tile_dpbf16ps(1, 4, 7);
                src0 += stepS;
                _tile_loadd(4, src0, strideS);
                _tile_dpbf16ps(2, 5, 6);
                sc += 32;
                _tile_stream_loadd(6, weight0 + sc * dW, strideW);
                _tile_dpbf16ps(3, 5, 7);
            }
            _tile_stream_loadd(7, weight1 + sc * dW, strideW);
            _tile_loadd(5, src1, strideS);
            _tile_dpbf16ps(0, 4, 6);
            if (apply) ApplyRows<term, type, step, tail>(dst, dD, buf1, bias, params, ds, rows);
            _tile_stored(0, buf2 + 0, strideB);
            _tile_dpbf16ps(1, 4, 7);
            if (apply) ApplyRows<term, type, step, tail>(dst, dD, buf1, bias, params, ds, rows);
            _tile_stored(1, buf2 + F, strideB);
            buf2 += 16 * DF;
            _tile_dpbf16ps(2, 5, 6);
            if (apply) ApplyRows<term, type, step, tail>(dst, dD, buf1, bias, params, ds, rows);
            _tile_stored(2, buf2 + 0, strideB);
            _tile_dpbf16ps(3, 5, 7);
            if (apply) ApplyRows<term, type, step, tail>(dst, dD, buf1, bias, params, ds, rows);
            _tile_stored(3, buf2 + F, strideB);
        }

        template<Term16bType term, SimdConvolutionActivationType type, bool apply, int step> SIMD_INLINE void Convolution16bNhwcGemmV3_Gemm1x2(
            const uint16_t* src, const ConvParam& p, const AlgParam& a, const uint16_t* weight, const __m512* bias,
            const __m512* params, float* prev, float* curr, uint8_t* dst, size_t rows, size_t K, const float* sum)
        {
            const size_t stepS = a.reorderType ? 512 : 32, strideS = a.reorderType ? 64 : a.bufK * 2;
            const size_t dD = p.dstC * a.elem, strideB = DF * sizeof(float);
            const uint16_t* weight1 = weight + a.bufK * F;
            if (sum)
            {
                _tile_loadd(0, sum, strideB);
                _tile_loadd(1, sum + F, strideB);
            }
            else
            {
                _tile_zero(0);
                _tile_zero(1);
            }
            for (size_t sc = 0, ds = 0; sc < K; sc += 32, src += stepS)
            {
                _tile_loadd(4, src, strideS);
                _tile_stream_loadd(6, weight + sc * F, 64);
                _tile_stream_loadd(7, weight1 + sc * F, 64);
                _tile_dpbf16ps(0, 4, 6);
                if (apply) ApplyRows<term, type, step, true>(dst, dD, prev, bias, params, ds, rows);
                _tile_dpbf16ps(1, 4, 7);
                if (apply) ApplyRows<term, type, step, true>(dst, dD, prev, bias, params, ds, rows);
            }
            _tile_stored(0, curr, strideB);
            _tile_stored(1, curr + F, strideB);
        }

        template<Term16bType term, SimdConvolutionActivationType type, int vectors> SIMD_INLINE void Convolution16bNhwcGemmV3_ApplyLast(
            uint8_t* dst, size_t dD, float* buf, const __m512* bias, const __m512* params, size_t rows, size_t channels)
        {
            // BF16 uses one packed store. For FP32 only the last 16-channel store is masked.
            const __mmask32 mask = term == Term16bLast16b ? TailMask32(channels) : (__mmask32)TailMask16(channels - (vectors - 1) * F);
            size_t ds = 0;
            for (; ds + 8 <= rows; ds += 8)
                ApplyMxN<term, type, 0, vectors, 8>(dst + ds * dD, dD, buf + ds * DF, bias, params, mask);
            for (; ds < rows; ++ds)
                ApplyMxN<term, type, 0, vectors, 1>(dst + ds * dD, dD, buf + ds * DF, bias, params, mask);
        }

        static void Convolution16bNhwcGemmV3_Interim(const uint16_t* src, const ConvParam& p, const AlgParam& a, size_t N,
            size_t M, size_t K, int zero, const uint16_t* weight, const float*, const float*, float* sum, float*, uint8_t*)
        {
            assert(M <= F && a.sumBuf);
            SetTileConf1x2(M, DF);
            // Store FP32 sums by channel tile. Bias and activation are applied only in the final K block.
            for (size_t j = 0; j < N; j += DF)
            {
                float* tile = sum + j * M;
                Convolution16bNhwcGemmV3_Gemm1x2<Term16bInterim, SimdConvolutionActivationIdentity, false, 1>(
                    src, p, a, weight + j * a.bufK, NULL, NULL, NULL, tile, NULL, M, K, zero ? NULL : tile);
            }
        }

        template<Term16bType term, SimdConvolutionActivationType type, bool tail, int step> SIMD_INLINE void Convolution16bNhwcGemmV3_Block(
            const uint16_t* src, const ConvParam& p, const AlgParam& a, size_t N, size_t rows, const uint16_t* weight,
            const float* bias, const float* params, float* buf, uint8_t* dst, size_t K, const float* sum)
        {
            const size_t dD = p.dstC * a.elem;
            __m512 _bias[2], _params[2];
            _params[0] = _mm512_set1_ps(params[0]);
            _params[1] = _mm512_set1_ps(params[1]);

            // Finish the previous 32 channels while computing the next block.
            float* prev = buf, * curr = buf + 1024;
            if (tail && rows <= F)
                Convolution16bNhwcGemmV3_Gemm1x2<term, type, false, step>(src, p, a, weight, _bias, _params, prev, curr, dst, rows, K, sum);
            else
                Convolution16bNhwcGemmV3_Gemm2x2<term, type, false, tail, step>(src, p, a, weight, _bias, _params, prev, curr, dst, rows);
            for (size_t j = 0; j < N; j += DF)
            {
                _bias[0] = _mm512_loadu_ps(bias + j);
                _bias[1] = _mm512_loadu_ps(bias + j + F);
                if (type == SimdConvolutionActivationPrelu)
                {
                    _params[0] = _mm512_loadu_ps(params + j);
                    _params[1] = _mm512_loadu_ps(params + j + F);
                }
                uint8_t* out = dst + j * a.elem;
                if (j + DF < N)
                {
                    Swap(prev, curr);
                    weight += DF * a.bufK;
                    if (tail && rows <= F)
                        Convolution16bNhwcGemmV3_Gemm1x2<term, type, true, step>(src, p, a, weight, _bias, _params, prev, curr, out,
                            rows, K, sum ? sum + (j + DF) * rows : NULL);
                    else
                        Convolution16bNhwcGemmV3_Gemm2x2<term, type, true, tail, step>(src, p, a, weight, _bias, _params, prev, curr, out, rows);
                }
                else if (N - j > F)
                    Convolution16bNhwcGemmV3_ApplyLast<term, type, 2>(out, dD, curr, _bias, _params, rows, N - j);
                else
                    Convolution16bNhwcGemmV3_ApplyLast<term, type, 1>(out, dD, curr, _bias, _params, rows, N - j);
            }
        }

        template<Term16bType term, SimdConvolutionActivationType type, int step> void Convolution16bNhwcGemmV3_Gemm(const uint16_t* src, const ConvParam& p,
            const AlgParam& a, size_t N, size_t M, size_t K, int zero, const uint16_t* weight, const float* bias, const float* params, float* sum, float* buf, uint8_t* dst)
        {
            assert(K >= 96 && (zero ? K == a.bufK : M <= F && a.sumBuf));
            const size_t M32 = AlignLo(M, DF), rows = M - M32;
            if (M32)
            {
                SetTileConfFull();
                for (size_t i = 0; i < M32; i += DF)
                {
                    Convolution16bNhwcGemmV3_Block<term, type, false, step>(src, p, a, N, DF, weight, bias, params, buf, dst, K, NULL);
                    src += DF * a.bufK;
                    dst += DF * p.dstC * a.elem;
                }
            }
            if (rows)
            {
                if (rows <= F)
                    SetTileConf1x2(rows, DF);
                else
                    SetTileConf2x2(rows, DF);
                Convolution16bNhwcGemmV3_Block<term, type, true, step>(src, p, a, N, rows, weight, bias, params, buf, dst, K, zero ? NULL : sum);
            }
        }

        template<SimdConvolutionActivationType type, int step> void SetGemmV3(const ConvParam& p, GemmPtr& gemm)
        {
            if (p.dstT == SimdTensorData16b)
                gemm = Convolution16bNhwcGemmV3_Gemm<Term16bLast16b, type, step>;
            else
                gemm = Convolution16bNhwcGemmV3_Gemm<Term16bLast32f, type, step>;
        }

        template<SimdConvolutionActivationType type> void SetGemmV3(const ConvParam& p, const AlgParam& a, GemmPtr& gemm)
        {
            // Short K leaves fewer tile loads to overlap with processing the previous 32 rows.
            const size_t lastK = a.bufK - AlignLoAny(a.bufK - 1, a.macroK);
            if (lastK >= 256)
                SetGemmV3<type, 1>(p, gemm);
            else if (lastK >= 128)
                SetGemmV3<type, 2>(p, gemm);
            else
                SetGemmV3<type, 4>(p, gemm);
        }

        SynetConvolution16bNhwcGemmV3::SynetConvolution16bNhwcGemmV3(const ConvParam& p)
            : Base::SynetConvolution16bNhwcGemmV3(p)
        {
            const AlgParam& a = _alg;
            if (a.tmpBuf)
            {
                if (_is1x1)
                    _conv1x1 = _src16b ? Convolution16bNhwcGemmV3_Reorder1x1R : Convolution16bNhwcGemmV3_Convert1x1R;
                else if (a.reorderType)
                    _convAny = _src16b ? Convolution16bNhwcGemmV3_ReorderAnyR : Convolution16bNhwcGemmV3_ConvertAnyR;
                else if (p.IsDilation(1) && p.srcC <= 8 && p.srcC * p.kernelX <= 32)
                    _convAny = _src16b ? Convolution16bNhwcGemmV3_ReorderAnyD_1d32ck : Convolution16bNhwcGemmV3_ConvertAnyD_1d32ck;
                else
                    _convAny = _src16b ? Convolution16bNhwcGemmV3_ReorderAnyD : Convolution16bNhwcGemmV3_ConvertAnyD;
            }
            if (a.sumBuf)
                _gemm[0] = Convolution16bNhwcGemmV3_Interim;
            switch (p.activation)
            {
            case SimdConvolutionActivationIdentity: SetGemmV3<SimdConvolutionActivationIdentity>(p, a, _gemm[1]); break;
            case SimdConvolutionActivationRelu: SetGemmV3<SimdConvolutionActivationRelu>(p, a, _gemm[1]); break;
            case SimdConvolutionActivationLeakyRelu: SetGemmV3<SimdConvolutionActivationLeakyRelu>(p, a, _gemm[1]); break;
            case SimdConvolutionActivationRestrictRange: SetGemmV3<SimdConvolutionActivationRestrictRange>(p, a, _gemm[1]); break;
            case SimdConvolutionActivationPrelu: SetGemmV3<SimdConvolutionActivationPrelu>(p, a, _gemm[1]); break;
            case SimdConvolutionActivationElu: SetGemmV3<SimdConvolutionActivationElu>(p, a, _gemm[1]); break;
            case SimdConvolutionActivationHswish: SetGemmV3<SimdConvolutionActivationHswish>(p, a, _gemm[1]); break;
            case SimdConvolutionActivationMish: SetGemmV3<SimdConvolutionActivationMish>(p, a, _gemm[1]); break;
            case SimdConvolutionActivationHardSigmoid: SetGemmV3<SimdConvolutionActivationHardSigmoid>(p, a, _gemm[1]); break;
            case SimdConvolutionActivationSwish: SetGemmV3<SimdConvolutionActivationSwish>(p, a, _gemm[1]); break;
            case SimdConvolutionActivationGelu: SetGemmV3<SimdConvolutionActivationGelu>(p, a, _gemm[1]); break;
            default: assert(0);
            }
        }
    }
#endif
}
