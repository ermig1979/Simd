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
#include "Simd/SimdSynetConvolution32f.h"
#include "Simd/SimdSynetConvolution32fCommon.h"
#include "Simd/SimdCpu.h"
#include "Simd/SimdSve2.h"

namespace Simd
{
#if defined(SIMD_SVE2_ENABLE) && defined(SIMD_SYNET_ENABLE)    
    namespace Sve2
    {
        using AlgParam = SynetConvolution32fNhwcDirect::AlgParam;

        typedef void(*ConvolutionNhwcDirect_NxM_Ptr)(const float* src0, const ConvParam& p, const AlgParam& a, size_t dy, size_t dx, size_t srcC, size_t dstC, const float* weight0, const float* bias, const float* params, float* dst, int first);
        typedef void(*ConvolutionNhwcDirect1x1_NxM_Ptr)(const float* src0, const ConvParam& p, const AlgParam& a, size_t srcC, size_t dstC, const float* weight0, const float* bias, const float* params, float* dst, int first);

        //---------------------------------------------------------------------

        template<TermType term, SimdConvolutionActivationType type> void ConvolutionNhwcDirect_3x1(const float* src0, const ConvParam& p,
            const AlgParam& a, size_t dy, size_t dx, size_t srcC, size_t dstC, const float* weight0, const float* bias, const float* params, float* dst, int first)
        {
            const size_t F = a.F;
            svfloat32_t d00, d01, d02, s0, w0, w1, w2;
            size_t srcH = p.srcH, srcW = p.srcW, dilY = p.dilationY, dilX = p.dilationX;
            size_t dY = p.srcW * p.srcC, dX = p.srcC, dS = p.srcC * p.strideX, dW = p.srcC * F;
            size_t sy = dy * p.strideY - p.padY, sx = dx * p.strideX - p.padX;
            size_t kY = p.kernelY * p.dilationY, kX = p.kernelX * p.dilationX;
            const float* weight1 = weight0 + a.stepW;
            const float* weight2 = weight1 + a.stepW;
            if (dstC > 2 * F)
            {
                if (first)
                    d00 = svdup_n_f32(0.0f), d01 = svdup_n_f32(0.0f), d02 = svdup_n_f32(0.0f);
                else
                    d00 = svld1_f32(svptrue_b32(), dst + 0 * F), d01 = svld1_f32(svptrue_b32(), dst + 1 * F), d02 = svld1_f32(svwhilelt_b32(2 * F, dstC), dst + 2 * F);
                for (size_t ky = 0; ky < kY; ky += dilY)
                {
                    size_t beg = (sy + ky) * dY + sx * dX;
                    for (size_t kx = 0; kx < kX; kx += dilX)
                    {
                        if (sy + ky < srcH && sx + kx < srcW)
                        {
                            size_t offs = beg + kx * dX, end = offs + srcC, offw = 0;
                            for (; offs < end; ++offs, offw += F)
                            {
                                w0 = svld1_f32(svptrue_b32(), weight0 + offw);
                                w1 = svld1_f32(svptrue_b32(), weight1 + offw);
                                w2 = svld1_f32(svptrue_b32(), weight2 + offw);
                                s0 = svdup_n_f32(src0[offs]), d00 = svmla_f32_x(svptrue_b32(), d00, s0, w0), d01 = svmla_f32_x(svptrue_b32(), d01, s0, w1), d02 = svmla_f32_x(svptrue_b32(), d02, s0, w2);
                            }
                        }
                        weight0 += dW, weight1 += dW, weight2 += dW;
                    }
                }
                if (dstC == 3 * F)
                    Save3<term, type>(dst, d00, d01, d02, bias, params);
                else
                    Save3<term, type>(dst, d00, d01, d02, bias, params, dstC - 2 * F);
            }
            else if (dstC > F)
            {
                if (first)
                    d00 = svdup_n_f32(0.0f), d01 = svdup_n_f32(0.0f);
                else
                    d00 = svld1_f32(svptrue_b32(), dst + 0 * F), d01 = svld1_f32(svwhilelt_b32(F, dstC), dst + 1 * F);
                for (size_t ky = 0; ky < kY; ky += dilY)
                {
                    size_t beg = (sy + ky) * dY + sx * dX;
                    for (size_t kx = 0; kx < kX; kx += dilX)
                    {
                        if (sy + ky < srcH && sx + kx < srcW)
                        {
                            size_t offs = beg + kx * dX, end = offs + srcC, offw = 0;
                            for (; offs < end; ++offs, offw += F)
                            {
                                w0 = svld1_f32(svptrue_b32(), weight0 + offw);
                                w1 = svld1_f32(svptrue_b32(), weight1 + offw);
                                s0 = svdup_n_f32(src0[offs]), d00 = svmla_f32_x(svptrue_b32(), d00, s0, w0), d01 = svmla_f32_x(svptrue_b32(), d01, s0, w1);
                            }
                        }
                        weight0 += dW, weight1 += dW;
                    }
                }
                if (dstC == 2 * F)
                    Save2<term, type>(dst, d00, d01, bias, params);
                else
                    Save2<term, type>(dst, d00, d01, bias, params, dstC - F);
            }
            else
            {
                if (first)
                    d00 = svdup_n_f32(0.0f);
                else
                    d00 = svld1_f32(svwhilelt_b32((size_t)0, dstC), dst + 0 * F);
                for (size_t ky = 0; ky < kY; ky += dilY)
                {
                    size_t beg = (sy + ky) * dY + sx * dX;
                    for (size_t kx = 0; kx < kX; kx += dilX)
                    {
                        if (sy + ky < srcH && sx + kx < srcW)
                        {
                            size_t offs = beg + kx * dX, end = offs + srcC, offw = 0;
                            for (; offs < end; ++offs, offw += F)
                            {
                                w0 = svld1_f32(svptrue_b32(), weight0 + offw);
                                s0 = svdup_n_f32(src0[offs]), d00 = svmla_f32_x(svptrue_b32(), d00, s0, w0);
                            }
                        }
                        weight0 += dW;
                    }
                }
                if (dstC == F)
                    Save1<term, type>(dst, d00, bias, params);
                else
                    Save1<term, type>(dst, d00, bias, params, dstC);
            }
        }

        template<TermType term, SimdConvolutionActivationType type, int M> void ConvolutionNhwcDirect_3xM(const float* src0, const ConvParam& p,
            const AlgParam& a, size_t dy, size_t dx, size_t srcC, size_t dstC, const float* weight0, const float* bias, const float* params, float* dst, int first)
        {
            const size_t F = a.F, DF = 2 * F;
            svfloat32_t d00, d01, d02, d10, d11, d12, d20, d21, d22, d30, d31, d32, d40, d41, d42, d50, d51, d52, d60, d61, d62, d70, d71, d72, s0, w0, w1, w2;
            size_t srcH = p.srcH, srcW = p.srcW, dilY = p.dilationY, dilX = p.dilationX;
            size_t dY = p.srcW * p.srcC, dX = p.srcC, dS = p.srcC * p.strideX, dW = p.srcC * F, dWz = p.kernelX * p.srcC * F, dD = p.dstC;
            size_t sy = dy * p.strideY - p.padY, sx = dx * p.strideX - p.padX;
            size_t kY = p.kernelY * p.dilationY, kX = p.kernelX * p.dilationX;
            const float* weight1 = weight0 + a.stepW;
            const float* weight2 = weight1 + a.stepW;
            const float* src1 = src0 + 1 * dS;
            const float* src2 = src0 + 2 * dS;
            const float* src3 = src0 + 3 * dS;
            if (dstC > 2 * F)
            {
                if (first)
                {
                    if (M > 0) d00 = svdup_n_f32(0.0f), d01 = svdup_n_f32(0.0f), d02 = svdup_n_f32(0.0f);
                    if (M > 1) d10 = svdup_n_f32(0.0f), d11 = svdup_n_f32(0.0f), d12 = svdup_n_f32(0.0f);
                    if (M > 2) d20 = svdup_n_f32(0.0f), d21 = svdup_n_f32(0.0f), d22 = svdup_n_f32(0.0f);
                    if (M > 3) d30 = svdup_n_f32(0.0f), d31 = svdup_n_f32(0.0f), d32 = svdup_n_f32(0.0f);
                    if (M > 4) d40 = svdup_n_f32(0.0f), d41 = svdup_n_f32(0.0f), d42 = svdup_n_f32(0.0f);
                    if (M > 5) d50 = svdup_n_f32(0.0f), d51 = svdup_n_f32(0.0f), d52 = svdup_n_f32(0.0f);
                    if (M > 6) d60 = svdup_n_f32(0.0f), d61 = svdup_n_f32(0.0f), d62 = svdup_n_f32(0.0f);
                    if (M > 7) d70 = svdup_n_f32(0.0f), d71 = svdup_n_f32(0.0f), d72 = svdup_n_f32(0.0f);
                }
                else
                {
                    const svbool_t tail = svwhilelt_b32(2 * F, dstC);
                    if (M > 0) d00 = svld1_f32(svptrue_b32(), dst + 0 * dD + 0 * F), d01 = svld1_f32(svptrue_b32(), dst + 0 * dD + 1 * F), d02 = svld1_f32(tail, dst + 0 * dD + 2 * F);
                    if (M > 1) d10 = svld1_f32(svptrue_b32(), dst + 1 * dD + 0 * F), d11 = svld1_f32(svptrue_b32(), dst + 1 * dD + 1 * F), d12 = svld1_f32(tail, dst + 1 * dD + 2 * F);
                    if (M > 2) d20 = svld1_f32(svptrue_b32(), dst + 2 * dD + 0 * F), d21 = svld1_f32(svptrue_b32(), dst + 2 * dD + 1 * F), d22 = svld1_f32(tail, dst + 2 * dD + 2 * F);
                    if (M > 3) d30 = svld1_f32(svptrue_b32(), dst + 3 * dD + 0 * F), d31 = svld1_f32(svptrue_b32(), dst + 3 * dD + 1 * F), d32 = svld1_f32(tail, dst + 3 * dD + 2 * F);
                    if (M > 4) d40 = svld1_f32(svptrue_b32(), dst + 4 * dD + 0 * F), d41 = svld1_f32(svptrue_b32(), dst + 4 * dD + 1 * F), d42 = svld1_f32(tail, dst + 4 * dD + 2 * F);
                    if (M > 5) d50 = svld1_f32(svptrue_b32(), dst + 5 * dD + 0 * F), d51 = svld1_f32(svptrue_b32(), dst + 5 * dD + 1 * F), d52 = svld1_f32(tail, dst + 5 * dD + 2 * F);
                    if (M > 6) d60 = svld1_f32(svptrue_b32(), dst + 6 * dD + 0 * F), d61 = svld1_f32(svptrue_b32(), dst + 6 * dD + 1 * F), d62 = svld1_f32(tail, dst + 6 * dD + 2 * F);
                    if (M > 7) d70 = svld1_f32(svptrue_b32(), dst + 7 * dD + 0 * F), d71 = svld1_f32(svptrue_b32(), dst + 7 * dD + 1 * F), d72 = svld1_f32(tail, dst + 7 * dD + 2 * F);
                }
                for (size_t ky = 0; ky < kY; ky += dilY)
                {
                    if (sy + ky < srcH)
                    {
                        size_t beg = (sy + ky) * dY + sx * dX;
                        for (size_t kx = 0; kx < kX; kx += dilX)
                        {
                            assert(sx + kx < srcW && sx + kx + M <= srcW);
                            size_t off0 = beg + kx * dX, end = off0 + srcC, off4 = off0 + 4 * dS, offw = 0;
                            for (; off0 < end; ++off0, ++off4, offw += F)
                            {
                                w0 = svld1_f32(svptrue_b32(), weight0 + offw);
                                w1 = svld1_f32(svptrue_b32(), weight1 + offw);
                                w2 = svld1_f32(svptrue_b32(), weight2 + offw);
                                if (M > 0) s0 = svdup_n_f32(src0[off0]), d00 = svmla_f32_x(svptrue_b32(), d00, s0, w0), d01 = svmla_f32_x(svptrue_b32(), d01, s0, w1), d02 = svmla_f32_x(svptrue_b32(), d02, s0, w2);
                                if (M > 1) s0 = svdup_n_f32(src1[off0]), d10 = svmla_f32_x(svptrue_b32(), d10, s0, w0), d11 = svmla_f32_x(svptrue_b32(), d11, s0, w1), d12 = svmla_f32_x(svptrue_b32(), d12, s0, w2);
                                if (M > 2) s0 = svdup_n_f32(src2[off0]), d20 = svmla_f32_x(svptrue_b32(), d20, s0, w0), d21 = svmla_f32_x(svptrue_b32(), d21, s0, w1), d22 = svmla_f32_x(svptrue_b32(), d22, s0, w2);
                                if (M > 3) s0 = svdup_n_f32(src3[off0]), d30 = svmla_f32_x(svptrue_b32(), d30, s0, w0), d31 = svmla_f32_x(svptrue_b32(), d31, s0, w1), d32 = svmla_f32_x(svptrue_b32(), d32, s0, w2);
                                if (M > 4) s0 = svdup_n_f32(src0[off4]), d40 = svmla_f32_x(svptrue_b32(), d40, s0, w0), d41 = svmla_f32_x(svptrue_b32(), d41, s0, w1), d42 = svmla_f32_x(svptrue_b32(), d42, s0, w2);
                                if (M > 5) s0 = svdup_n_f32(src1[off4]), d50 = svmla_f32_x(svptrue_b32(), d50, s0, w0), d51 = svmla_f32_x(svptrue_b32(), d51, s0, w1), d52 = svmla_f32_x(svptrue_b32(), d52, s0, w2);
                                if (M > 6) s0 = svdup_n_f32(src2[off4]), d60 = svmla_f32_x(svptrue_b32(), d60, s0, w0), d61 = svmla_f32_x(svptrue_b32(), d61, s0, w1), d62 = svmla_f32_x(svptrue_b32(), d62, s0, w2);
                                if (M > 7) s0 = svdup_n_f32(src3[off4]), d70 = svmla_f32_x(svptrue_b32(), d70, s0, w0), d71 = svmla_f32_x(svptrue_b32(), d71, s0, w1), d72 = svmla_f32_x(svptrue_b32(), d72, s0, w2);
                            }
                            weight0 += dW, weight1 += dW, weight2 += dW;
                        }
                    }
                    else
                        weight0 += dWz, weight1 += dWz, weight2 += dWz;
                }
                if (dstC == 3 * F)
                {
                    if (M > 0) Save3<term, type>(dst, d00, d01, d02, bias, params), dst += dD;
                    if (M > 1) Save3<term, type>(dst, d10, d11, d12, bias, params), dst += dD;
                    if (M > 2) Save3<term, type>(dst, d20, d21, d22, bias, params), dst += dD;
                    if (M > 3) Save3<term, type>(dst, d30, d31, d32, bias, params), dst += dD;
                    if (M > 4) Save3<term, type>(dst, d40, d41, d42, bias, params), dst += dD;
                    if (M > 5) Save3<term, type>(dst, d50, d51, d52, bias, params), dst += dD;
                    if (M > 6) Save3<term, type>(dst, d60, d61, d62, bias, params), dst += dD;
                    if (M > 7) Save3<term, type>(dst, d70, d71, d72, bias, params), dst += dD;
                }
                else
                {
                    dstC -= 2 * F;
                    if (M > 0) Save3<term, type>(dst, d00, d01, d02, bias, params, dstC), dst += dD;
                    if (M > 1) Save3<term, type>(dst, d10, d11, d12, bias, params, dstC), dst += dD;
                    if (M > 2) Save3<term, type>(dst, d20, d21, d22, bias, params, dstC), dst += dD;
                    if (M > 3) Save3<term, type>(dst, d30, d31, d32, bias, params, dstC), dst += dD;
                    if (M > 4) Save3<term, type>(dst, d40, d41, d42, bias, params, dstC), dst += dD;
                    if (M > 5) Save3<term, type>(dst, d50, d51, d52, bias, params, dstC), dst += dD;
                    if (M > 6) Save3<term, type>(dst, d60, d61, d62, bias, params, dstC), dst += dD;
                    if (M > 7) Save3<term, type>(dst, d70, d71, d72, bias, params, dstC), dst += dD;
                }
            }
            else if (dstC > F)
            {
                if (first)
                {
                    if (M > 0) d00 = svdup_n_f32(0.0f), d01 = svdup_n_f32(0.0f);
                    if (M > 1) d10 = svdup_n_f32(0.0f), d11 = svdup_n_f32(0.0f);
                    if (M > 2) d20 = svdup_n_f32(0.0f), d21 = svdup_n_f32(0.0f);
                    if (M > 3) d30 = svdup_n_f32(0.0f), d31 = svdup_n_f32(0.0f);
                    if (M > 4) d40 = svdup_n_f32(0.0f), d41 = svdup_n_f32(0.0f);
                    if (M > 5) d50 = svdup_n_f32(0.0f), d51 = svdup_n_f32(0.0f);
                    if (M > 6) d60 = svdup_n_f32(0.0f), d61 = svdup_n_f32(0.0f);
                    if (M > 7) d70 = svdup_n_f32(0.0f), d71 = svdup_n_f32(0.0f);
                }
                else
                {
                    const svbool_t tail = svwhilelt_b32(F, dstC);
                    if (M > 0) d00 = svld1_f32(svptrue_b32(), dst + 0 * dD + 0 * F), d01 = svld1_f32(tail, dst + 0 * dD + 1 * F);
                    if (M > 1) d10 = svld1_f32(svptrue_b32(), dst + 1 * dD + 0 * F), d11 = svld1_f32(tail, dst + 1 * dD + 1 * F);
                    if (M > 2) d20 = svld1_f32(svptrue_b32(), dst + 2 * dD + 0 * F), d21 = svld1_f32(tail, dst + 2 * dD + 1 * F);
                    if (M > 3) d30 = svld1_f32(svptrue_b32(), dst + 3 * dD + 0 * F), d31 = svld1_f32(tail, dst + 3 * dD + 1 * F);
                    if (M > 4) d40 = svld1_f32(svptrue_b32(), dst + 4 * dD + 0 * F), d41 = svld1_f32(tail, dst + 4 * dD + 1 * F);
                    if (M > 5) d50 = svld1_f32(svptrue_b32(), dst + 5 * dD + 0 * F), d51 = svld1_f32(tail, dst + 5 * dD + 1 * F);
                    if (M > 6) d60 = svld1_f32(svptrue_b32(), dst + 6 * dD + 0 * F), d61 = svld1_f32(tail, dst + 6 * dD + 1 * F);
                    if (M > 7) d70 = svld1_f32(svptrue_b32(), dst + 7 * dD + 0 * F), d71 = svld1_f32(tail, dst + 7 * dD + 1 * F);
                }
                for (size_t ky = 0; ky < kY; ky += dilY)
                {
                    if (sy + ky < srcH)
                    {
                        size_t beg = (sy + ky) * dY + sx * dX;
                        for (size_t kx = 0; kx < kX; kx += dilX)
                        {
                            assert(sx + kx < srcW && sx + kx + M <= srcW);
                            size_t off0 = beg + kx * dX, end = off0 + srcC, off4 = off0 + 4 * dS, offw = 0;
                            for (; off0 < end; ++off0, ++off4, offw += F)
                            {
                                w0 = svld1_f32(svptrue_b32(), weight0 + offw);
                                w1 = svld1_f32(svptrue_b32(), weight1 + offw);
                                w2 = svld1_f32(svptrue_b32(), weight2 + offw);
                                if (M > 0) s0 = svdup_n_f32(src0[off0]), d00 = svmla_f32_x(svptrue_b32(), d00, s0, w0), d01 = svmla_f32_x(svptrue_b32(), d01, s0, w1);
                                if (M > 1) s0 = svdup_n_f32(src1[off0]), d10 = svmla_f32_x(svptrue_b32(), d10, s0, w0), d11 = svmla_f32_x(svptrue_b32(), d11, s0, w1);
                                if (M > 2) s0 = svdup_n_f32(src2[off0]), d20 = svmla_f32_x(svptrue_b32(), d20, s0, w0), d21 = svmla_f32_x(svptrue_b32(), d21, s0, w1);
                                if (M > 3) s0 = svdup_n_f32(src3[off0]), d30 = svmla_f32_x(svptrue_b32(), d30, s0, w0), d31 = svmla_f32_x(svptrue_b32(), d31, s0, w1);
                                if (M > 4) s0 = svdup_n_f32(src0[off4]), d40 = svmla_f32_x(svptrue_b32(), d40, s0, w0), d41 = svmla_f32_x(svptrue_b32(), d41, s0, w1);
                                if (M > 5) s0 = svdup_n_f32(src1[off4]), d50 = svmla_f32_x(svptrue_b32(), d50, s0, w0), d51 = svmla_f32_x(svptrue_b32(), d51, s0, w1);
                                if (M > 6) s0 = svdup_n_f32(src2[off4]), d60 = svmla_f32_x(svptrue_b32(), d60, s0, w0), d61 = svmla_f32_x(svptrue_b32(), d61, s0, w1);
                                if (M > 7) s0 = svdup_n_f32(src3[off4]), d70 = svmla_f32_x(svptrue_b32(), d70, s0, w0), d71 = svmla_f32_x(svptrue_b32(), d71, s0, w1);
                            }
                            weight0 += dW, weight1 += dW;
                        }
                    }
                    else
                        weight0 += dWz, weight1 += dWz;
                }
                if (dstC == DF)
                {
                    if (M > 0) Save2<term, type>(dst, d00, d01, bias, params), dst += dD;
                    if (M > 1) Save2<term, type>(dst, d10, d11, bias, params), dst += dD;
                    if (M > 2) Save2<term, type>(dst, d20, d21, bias, params), dst += dD;
                    if (M > 3) Save2<term, type>(dst, d30, d31, bias, params), dst += dD;
                    if (M > 4) Save2<term, type>(dst, d40, d41, bias, params), dst += dD;
                    if (M > 5) Save2<term, type>(dst, d50, d51, bias, params), dst += dD;
                    if (M > 6) Save2<term, type>(dst, d60, d61, bias, params), dst += dD;
                    if (M > 7) Save2<term, type>(dst, d70, d71, bias, params), dst += dD;
                }
                else
                {
                    dstC -= F;
                    if (M > 0) Save2<term, type>(dst, d00, d01, bias, params, dstC), dst += dD;
                    if (M > 1) Save2<term, type>(dst, d10, d11, bias, params, dstC), dst += dD;
                    if (M > 2) Save2<term, type>(dst, d20, d21, bias, params, dstC), dst += dD;
                    if (M > 3) Save2<term, type>(dst, d30, d31, bias, params, dstC), dst += dD;
                    if (M > 4) Save2<term, type>(dst, d40, d41, bias, params, dstC), dst += dD;
                    if (M > 5) Save2<term, type>(dst, d50, d51, bias, params, dstC), dst += dD;
                    if (M > 6) Save2<term, type>(dst, d60, d61, bias, params, dstC), dst += dD;
                    if (M > 7) Save2<term, type>(dst, d70, d71, bias, params, dstC), dst += dD;
                }
            }
            else
            {
                if (first)
                {
                    if (M > 0) d00 = svdup_n_f32(0.0f);
                    if (M > 1) d10 = svdup_n_f32(0.0f);
                    if (M > 2) d20 = svdup_n_f32(0.0f);
                    if (M > 3) d30 = svdup_n_f32(0.0f);
                    if (M > 4) d40 = svdup_n_f32(0.0f);
                    if (M > 5) d50 = svdup_n_f32(0.0f);
                    if (M > 6) d60 = svdup_n_f32(0.0f);
                    if (M > 7) d70 = svdup_n_f32(0.0f);
                }
                else
                {
                    const svbool_t tail = svwhilelt_b32((size_t)0, dstC);
                    if (M > 0) d00 = svld1_f32(tail, dst + 0 * dD + 0 * F);
                    if (M > 1) d10 = svld1_f32(tail, dst + 1 * dD + 0 * F);
                    if (M > 2) d20 = svld1_f32(tail, dst + 2 * dD + 0 * F);
                    if (M > 3) d30 = svld1_f32(tail, dst + 3 * dD + 0 * F);
                    if (M > 4) d40 = svld1_f32(tail, dst + 4 * dD + 0 * F);
                    if (M > 5) d50 = svld1_f32(tail, dst + 5 * dD + 0 * F);
                    if (M > 6) d60 = svld1_f32(tail, dst + 6 * dD + 0 * F);
                    if (M > 7) d70 = svld1_f32(tail, dst + 7 * dD + 0 * F);
                }
                for (size_t ky = 0; ky < kY; ky += dilY)
                {
                    if (sy + ky < srcH)
                    {
                        size_t beg = (sy + ky) * dY + sx * dX;
                        for (size_t kx = 0; kx < kX; kx += dilX)
                        {
                            assert(sx + kx < srcW && sx + kx + M <= srcW);
                            size_t off0 = beg + kx * dX, end = off0 + srcC, off4 = off0 + 4 * dS, offw = 0;
                            for (; off0 < end; ++off0, ++off4, offw += F)
                            {
                                w0 = svld1_f32(svptrue_b32(), weight0 + offw);
                                if (M > 0) s0 = svdup_n_f32(src0[off0]), d00 = svmla_f32_x(svptrue_b32(), d00, s0, w0);
                                if (M > 1) s0 = svdup_n_f32(src1[off0]), d10 = svmla_f32_x(svptrue_b32(), d10, s0, w0);
                                if (M > 2) s0 = svdup_n_f32(src2[off0]), d20 = svmla_f32_x(svptrue_b32(), d20, s0, w0);
                                if (M > 3) s0 = svdup_n_f32(src3[off0]), d30 = svmla_f32_x(svptrue_b32(), d30, s0, w0);
                                if (M > 4) s0 = svdup_n_f32(src0[off4]), d40 = svmla_f32_x(svptrue_b32(), d40, s0, w0);
                                if (M > 5) s0 = svdup_n_f32(src1[off4]), d50 = svmla_f32_x(svptrue_b32(), d50, s0, w0);
                                if (M > 6) s0 = svdup_n_f32(src2[off4]), d60 = svmla_f32_x(svptrue_b32(), d60, s0, w0);
                                if (M > 7) s0 = svdup_n_f32(src3[off4]), d70 = svmla_f32_x(svptrue_b32(), d70, s0, w0);
                            }
                            weight0 += dW;
                        }
                    }
                    else
                        weight0 += dWz;
                }
                if (dstC == F)
                {
                    if (M > 0) Save1<term, type>(dst, d00, bias, params), dst += dD;
                    if (M > 1) Save1<term, type>(dst, d10, bias, params), dst += dD;
                    if (M > 2) Save1<term, type>(dst, d20, bias, params), dst += dD;
                    if (M > 3) Save1<term, type>(dst, d30, bias, params), dst += dD;
                    if (M > 4) Save1<term, type>(dst, d40, bias, params), dst += dD;
                    if (M > 5) Save1<term, type>(dst, d50, bias, params), dst += dD;
                    if (M > 6) Save1<term, type>(dst, d60, bias, params), dst += dD;
                    if (M > 7) Save1<term, type>(dst, d70, bias, params), dst += dD;
                }
                else
                {
                    if (M > 0) Save1<term, type>(dst, d00, bias, params, dstC), dst += dD;
                    if (M > 1) Save1<term, type>(dst, d10, bias, params, dstC), dst += dD;
                    if (M > 2) Save1<term, type>(dst, d20, bias, params, dstC), dst += dD;
                    if (M > 3) Save1<term, type>(dst, d30, bias, params, dstC), dst += dD;
                    if (M > 4) Save1<term, type>(dst, d40, bias, params, dstC), dst += dD;
                    if (M > 5) Save1<term, type>(dst, d50, bias, params, dstC), dst += dD;
                    if (M > 6) Save1<term, type>(dst, d60, bias, params, dstC), dst += dD;
                    if (M > 7) Save1<term, type>(dst, d70, bias, params, dstC), dst += dD;
                }
            }
        }

        template<TermType term, SimdConvolutionActivationType type> ConvolutionNhwcDirect_NxM_Ptr GetConvolutionNhwcDirect_3xM(size_t M)
        {
            switch (M)
            {
            case 0x0: return NULL;
            case 0x1: return ConvolutionNhwcDirect_3xM<term, type, 0x1>;
            case 0x2: return ConvolutionNhwcDirect_3xM<term, type, 0x2>;
            case 0x3: return ConvolutionNhwcDirect_3xM<term, type, 0x3>;
            case 0x4: return ConvolutionNhwcDirect_3xM<term, type, 0x4>;
            case 0x5: return ConvolutionNhwcDirect_3xM<term, type, 0x5>;
            case 0x6: return ConvolutionNhwcDirect_3xM<term, type, 0x6>;
            case 0x7: return ConvolutionNhwcDirect_3xM<term, type, 0x7>;
            case 0x8: return ConvolutionNhwcDirect_3xM<term, type, 0x8>;
            }
            assert(0);
            return NULL;
        }

        template<TermType term, SimdConvolutionActivationType type> void ConvolutionNhwcDirect_3(const float* src, const ConvParam& p, const AlgParam& a,
            size_t dstC, size_t yBeg, size_t yEnd, size_t srcC, const float* weight, const float* bias, const float* params, float* dst, int first)
        {
            const size_t F = a.F;
            size_t noseH = p.NoseH(), noseW = p.NoseW(), bodyH = p.BodyH(), bodyW = p.BodyW();
            ConvolutionNhwcDirect_NxM_Ptr convolutionNhwcDirect_3x1 = ConvolutionNhwcDirect_3x1<term, type>;
            size_t n = 8, bodyWn = AlignLoAny(bodyW - noseW, n) + noseW, m = bodyW - bodyWn;
            ConvolutionNhwcDirect_NxM_Ptr convolutionNhwcDirect_3xN = GetConvolutionNhwcDirect_3xM<term, type>(n);
            ConvolutionNhwcDirect_NxM_Ptr convolutionNhwcDirect_3xM = GetConvolutionNhwcDirect_3xM<term, type>(m);
            size_t tailH = p.dstH, tailW = p.dstW;
            size_t kY = p.kernelY - noseH, kX = p.kernelX - noseW, kH = bodyH + p.kernelY - 1, kW = bodyW + p.kernelX - 1;
            for (size_t dc = 0; dc < dstC; dc += a.microD)
            {
                size_t dC = Simd::Min(a.microD, dstC - dc);
                const float* _bias = bias + dc;
                const float* _params = type == ::SimdConvolutionActivationPrelu ? params + dc : params;
                float* d = dst + dc + yBeg * p.dstW * p.dstC;
                for (size_t dy = yBeg; dy < yEnd; dy++)
                {
                    size_t dx = 0;
                    for (; dx < noseW; dx++, d += p.dstC)
                        convolutionNhwcDirect_3x1(src, p, a, dy, dx, srcC, dC, weight, _bias, _params, d, first);
                    for (; dx < bodyWn; dx += n, d += p.dstC * n)
                        convolutionNhwcDirect_3xN(src, p, a, dy, dx, srcC, dC, weight, _bias, _params, d, first);
                    for (; dx < bodyW; dx += m, d += p.dstC * m)
                        convolutionNhwcDirect_3xM(src, p, a, dy, dx, srcC, dC, weight, _bias, _params, d, first);
                    for (; dx < tailW; dx++, d += p.dstC)
                        convolutionNhwcDirect_3x1(src, p, a, dy, dx, srcC, dC, weight, _bias, _params, d, first);
                }
                weight += p.kernelY * p.kernelX * p.srcC * a.microD;
            }
        }

        //---------------------------------------------------------------------

        template<TermType term, SimdConvolutionActivationType type, int M> void ConvolutionNhwcDirect1x1_3xM(const float* src0, const ConvParam& p,
            const AlgParam& a, size_t srcC, size_t dstC, const float* weight0, const float* bias, const float* params, float* dst, int first)
        {
            const size_t F = a.F, DF = 2 * F;
            svfloat32_t d00, d01, d02, d10, d11, d12, d20, d21, d22, d30, d31, d32, d40, d41, d42, d50, d51, d52, d60, d61, d62, d70, d71, d72, s0, w0, w1, w2;
            size_t dS = p.srcC, dD = p.dstC;
            const float* weight1 = weight0 + a.stepW;
            const float* weight2 = weight1 + a.stepW;
            const float* src1 = src0 + 1 * dS;
            const float* src2 = src0 + 2 * dS;
            const float* src3 = src0 + 3 * dS;
            if (dstC > 2 * F)
            {
                if (first)
                {
                    if (M > 0) d00 = svdup_n_f32(0.0f), d01 = svdup_n_f32(0.0f), d02 = svdup_n_f32(0.0f);
                    if (M > 1) d10 = svdup_n_f32(0.0f), d11 = svdup_n_f32(0.0f), d12 = svdup_n_f32(0.0f);
                    if (M > 2) d20 = svdup_n_f32(0.0f), d21 = svdup_n_f32(0.0f), d22 = svdup_n_f32(0.0f);
                    if (M > 3) d30 = svdup_n_f32(0.0f), d31 = svdup_n_f32(0.0f), d32 = svdup_n_f32(0.0f);
                    if (M > 4) d40 = svdup_n_f32(0.0f), d41 = svdup_n_f32(0.0f), d42 = svdup_n_f32(0.0f);
                    if (M > 5) d50 = svdup_n_f32(0.0f), d51 = svdup_n_f32(0.0f), d52 = svdup_n_f32(0.0f);
                    if (M > 6) d60 = svdup_n_f32(0.0f), d61 = svdup_n_f32(0.0f), d62 = svdup_n_f32(0.0f);
                    if (M > 7) d70 = svdup_n_f32(0.0f), d71 = svdup_n_f32(0.0f), d72 = svdup_n_f32(0.0f);
                }
                else
                {
                    const svbool_t tail = svwhilelt_b32(2 * F, dstC);
                    if (M > 0) d00 = svld1_f32(svptrue_b32(), dst + 0 * dD + 0 * F), d01 = svld1_f32(svptrue_b32(), dst + 0 * dD + 1 * F), d02 = svld1_f32(tail, dst + 0 * dD + 2 * F);
                    if (M > 1) d10 = svld1_f32(svptrue_b32(), dst + 1 * dD + 0 * F), d11 = svld1_f32(svptrue_b32(), dst + 1 * dD + 1 * F), d12 = svld1_f32(tail, dst + 1 * dD + 2 * F);
                    if (M > 2) d20 = svld1_f32(svptrue_b32(), dst + 2 * dD + 0 * F), d21 = svld1_f32(svptrue_b32(), dst + 2 * dD + 1 * F), d22 = svld1_f32(tail, dst + 2 * dD + 2 * F);
                    if (M > 3) d30 = svld1_f32(svptrue_b32(), dst + 3 * dD + 0 * F), d31 = svld1_f32(svptrue_b32(), dst + 3 * dD + 1 * F), d32 = svld1_f32(tail, dst + 3 * dD + 2 * F);
                    if (M > 4) d40 = svld1_f32(svptrue_b32(), dst + 4 * dD + 0 * F), d41 = svld1_f32(svptrue_b32(), dst + 4 * dD + 1 * F), d42 = svld1_f32(tail, dst + 4 * dD + 2 * F);
                    if (M > 5) d50 = svld1_f32(svptrue_b32(), dst + 5 * dD + 0 * F), d51 = svld1_f32(svptrue_b32(), dst + 5 * dD + 1 * F), d52 = svld1_f32(tail, dst + 5 * dD + 2 * F);
                    if (M > 6) d60 = svld1_f32(svptrue_b32(), dst + 6 * dD + 0 * F), d61 = svld1_f32(svptrue_b32(), dst + 6 * dD + 1 * F), d62 = svld1_f32(tail, dst + 6 * dD + 2 * F);
                    if (M > 7) d70 = svld1_f32(svptrue_b32(), dst + 7 * dD + 0 * F), d71 = svld1_f32(svptrue_b32(), dst + 7 * dD + 1 * F), d72 = svld1_f32(tail, dst + 7 * dD + 2 * F);
                }
                for (size_t off0 = 0, off4 = 4 * dS, offw = 0; off0 < srcC; ++off0, ++off4, offw += F)
                {
                    w0 = svld1_f32(svptrue_b32(), weight0 + offw);
                    w1 = svld1_f32(svptrue_b32(), weight1 + offw);
                    w2 = svld1_f32(svptrue_b32(), weight2 + offw);
                    if (M > 0) s0 = svdup_n_f32(src0[off0]), d00 = svmla_f32_x(svptrue_b32(), d00, s0, w0), d01 = svmla_f32_x(svptrue_b32(), d01, s0, w1), d02 = svmla_f32_x(svptrue_b32(), d02, s0, w2);
                    if (M > 1) s0 = svdup_n_f32(src1[off0]), d10 = svmla_f32_x(svptrue_b32(), d10, s0, w0), d11 = svmla_f32_x(svptrue_b32(), d11, s0, w1), d12 = svmla_f32_x(svptrue_b32(), d12, s0, w2);
                    if (M > 2) s0 = svdup_n_f32(src2[off0]), d20 = svmla_f32_x(svptrue_b32(), d20, s0, w0), d21 = svmla_f32_x(svptrue_b32(), d21, s0, w1), d22 = svmla_f32_x(svptrue_b32(), d22, s0, w2);
                    if (M > 3) s0 = svdup_n_f32(src3[off0]), d30 = svmla_f32_x(svptrue_b32(), d30, s0, w0), d31 = svmla_f32_x(svptrue_b32(), d31, s0, w1), d32 = svmla_f32_x(svptrue_b32(), d32, s0, w2);
                    if (M > 4) s0 = svdup_n_f32(src0[off4]), d40 = svmla_f32_x(svptrue_b32(), d40, s0, w0), d41 = svmla_f32_x(svptrue_b32(), d41, s0, w1), d42 = svmla_f32_x(svptrue_b32(), d42, s0, w2);
                    if (M > 5) s0 = svdup_n_f32(src1[off4]), d50 = svmla_f32_x(svptrue_b32(), d50, s0, w0), d51 = svmla_f32_x(svptrue_b32(), d51, s0, w1), d52 = svmla_f32_x(svptrue_b32(), d52, s0, w2);
                    if (M > 6) s0 = svdup_n_f32(src2[off4]), d60 = svmla_f32_x(svptrue_b32(), d60, s0, w0), d61 = svmla_f32_x(svptrue_b32(), d61, s0, w1), d62 = svmla_f32_x(svptrue_b32(), d62, s0, w2);
                    if (M > 7) s0 = svdup_n_f32(src3[off4]), d70 = svmla_f32_x(svptrue_b32(), d70, s0, w0), d71 = svmla_f32_x(svptrue_b32(), d71, s0, w1), d72 = svmla_f32_x(svptrue_b32(), d72, s0, w2);
                }
                if (dstC == 3 * F)
                {
                    if (M > 0) Save3<term, type>(dst, d00, d01, d02, bias, params), dst += dD;
                    if (M > 1) Save3<term, type>(dst, d10, d11, d12, bias, params), dst += dD;
                    if (M > 2) Save3<term, type>(dst, d20, d21, d22, bias, params), dst += dD;
                    if (M > 3) Save3<term, type>(dst, d30, d31, d32, bias, params), dst += dD;
                    if (M > 4) Save3<term, type>(dst, d40, d41, d42, bias, params), dst += dD;
                    if (M > 5) Save3<term, type>(dst, d50, d51, d52, bias, params), dst += dD;
                    if (M > 6) Save3<term, type>(dst, d60, d61, d62, bias, params), dst += dD;
                    if (M > 7) Save3<term, type>(dst, d70, d71, d72, bias, params), dst += dD;
                }
                else
                {
                    dstC -= 2 * F;
                    if (M > 0) Save3<term, type>(dst, d00, d01, d02, bias, params, dstC), dst += dD;
                    if (M > 1) Save3<term, type>(dst, d10, d11, d12, bias, params, dstC), dst += dD;
                    if (M > 2) Save3<term, type>(dst, d20, d21, d22, bias, params, dstC), dst += dD;
                    if (M > 3) Save3<term, type>(dst, d30, d31, d32, bias, params, dstC), dst += dD;
                    if (M > 4) Save3<term, type>(dst, d40, d41, d42, bias, params, dstC), dst += dD;
                    if (M > 5) Save3<term, type>(dst, d50, d51, d52, bias, params, dstC), dst += dD;
                    if (M > 6) Save3<term, type>(dst, d60, d61, d62, bias, params, dstC), dst += dD;
                    if (M > 7) Save3<term, type>(dst, d70, d71, d72, bias, params, dstC), dst += dD;
                }
            }
            else if (dstC > F)
            {
                if (first)
                {
                    if (M > 0) d00 = svdup_n_f32(0.0f), d01 = svdup_n_f32(0.0f);
                    if (M > 1) d10 = svdup_n_f32(0.0f), d11 = svdup_n_f32(0.0f);
                    if (M > 2) d20 = svdup_n_f32(0.0f), d21 = svdup_n_f32(0.0f);
                    if (M > 3) d30 = svdup_n_f32(0.0f), d31 = svdup_n_f32(0.0f);
                    if (M > 4) d40 = svdup_n_f32(0.0f), d41 = svdup_n_f32(0.0f);
                    if (M > 5) d50 = svdup_n_f32(0.0f), d51 = svdup_n_f32(0.0f);
                    if (M > 6) d60 = svdup_n_f32(0.0f), d61 = svdup_n_f32(0.0f);
                    if (M > 7) d70 = svdup_n_f32(0.0f), d71 = svdup_n_f32(0.0f);
                }
                else
                {
                    const svbool_t tail = svwhilelt_b32(F, dstC);
                    if (M > 0) d00 = svld1_f32(svptrue_b32(), dst + 0 * dD + 0 * F), d01 = svld1_f32(tail, dst + 0 * dD + 1 * F);
                    if (M > 1) d10 = svld1_f32(svptrue_b32(), dst + 1 * dD + 0 * F), d11 = svld1_f32(tail, dst + 1 * dD + 1 * F);
                    if (M > 2) d20 = svld1_f32(svptrue_b32(), dst + 2 * dD + 0 * F), d21 = svld1_f32(tail, dst + 2 * dD + 1 * F);
                    if (M > 3) d30 = svld1_f32(svptrue_b32(), dst + 3 * dD + 0 * F), d31 = svld1_f32(tail, dst + 3 * dD + 1 * F);
                    if (M > 4) d40 = svld1_f32(svptrue_b32(), dst + 4 * dD + 0 * F), d41 = svld1_f32(tail, dst + 4 * dD + 1 * F);
                    if (M > 5) d50 = svld1_f32(svptrue_b32(), dst + 5 * dD + 0 * F), d51 = svld1_f32(tail, dst + 5 * dD + 1 * F);
                    if (M > 6) d60 = svld1_f32(svptrue_b32(), dst + 6 * dD + 0 * F), d61 = svld1_f32(tail, dst + 6 * dD + 1 * F);
                    if (M > 7) d70 = svld1_f32(svptrue_b32(), dst + 7 * dD + 0 * F), d71 = svld1_f32(tail, dst + 7 * dD + 1 * F);
                }
                for (size_t off0 = 0, off4 = 4 * dS, offw = 0; off0 < srcC; ++off0, ++off4, offw += F)
                {
                    w0 = svld1_f32(svptrue_b32(), weight0 + offw);
                    w1 = svld1_f32(svptrue_b32(), weight1 + offw);
                    if (M > 0) s0 = svdup_n_f32(src0[off0]), d00 = svmla_f32_x(svptrue_b32(), d00, s0, w0), d01 = svmla_f32_x(svptrue_b32(), d01, s0, w1);
                    if (M > 1) s0 = svdup_n_f32(src1[off0]), d10 = svmla_f32_x(svptrue_b32(), d10, s0, w0), d11 = svmla_f32_x(svptrue_b32(), d11, s0, w1);
                    if (M > 2) s0 = svdup_n_f32(src2[off0]), d20 = svmla_f32_x(svptrue_b32(), d20, s0, w0), d21 = svmla_f32_x(svptrue_b32(), d21, s0, w1);
                    if (M > 3) s0 = svdup_n_f32(src3[off0]), d30 = svmla_f32_x(svptrue_b32(), d30, s0, w0), d31 = svmla_f32_x(svptrue_b32(), d31, s0, w1);
                    if (M > 4) s0 = svdup_n_f32(src0[off4]), d40 = svmla_f32_x(svptrue_b32(), d40, s0, w0), d41 = svmla_f32_x(svptrue_b32(), d41, s0, w1);
                    if (M > 5) s0 = svdup_n_f32(src1[off4]), d50 = svmla_f32_x(svptrue_b32(), d50, s0, w0), d51 = svmla_f32_x(svptrue_b32(), d51, s0, w1);
                    if (M > 6) s0 = svdup_n_f32(src2[off4]), d60 = svmla_f32_x(svptrue_b32(), d60, s0, w0), d61 = svmla_f32_x(svptrue_b32(), d61, s0, w1);
                    if (M > 7) s0 = svdup_n_f32(src3[off4]), d70 = svmla_f32_x(svptrue_b32(), d70, s0, w0), d71 = svmla_f32_x(svptrue_b32(), d71, s0, w1);
                }
                if (dstC == DF)
                {
                    if (M > 0) Save2<term, type>(dst, d00, d01, bias, params), dst += dD;
                    if (M > 1) Save2<term, type>(dst, d10, d11, bias, params), dst += dD;
                    if (M > 2) Save2<term, type>(dst, d20, d21, bias, params), dst += dD;
                    if (M > 3) Save2<term, type>(dst, d30, d31, bias, params), dst += dD;
                    if (M > 4) Save2<term, type>(dst, d40, d41, bias, params), dst += dD;
                    if (M > 5) Save2<term, type>(dst, d50, d51, bias, params), dst += dD;
                    if (M > 6) Save2<term, type>(dst, d60, d61, bias, params), dst += dD;
                    if (M > 7) Save2<term, type>(dst, d70, d71, bias, params), dst += dD;
                }
                else
                {
                    dstC -= F;
                    if (M > 0) Save2<term, type>(dst, d00, d01, bias, params, dstC), dst += dD;
                    if (M > 1) Save2<term, type>(dst, d10, d11, bias, params, dstC), dst += dD;
                    if (M > 2) Save2<term, type>(dst, d20, d21, bias, params, dstC), dst += dD;
                    if (M > 3) Save2<term, type>(dst, d30, d31, bias, params, dstC), dst += dD;
                    if (M > 4) Save2<term, type>(dst, d40, d41, bias, params, dstC), dst += dD;
                    if (M > 5) Save2<term, type>(dst, d50, d51, bias, params, dstC), dst += dD;
                    if (M > 6) Save2<term, type>(dst, d60, d61, bias, params, dstC), dst += dD;
                    if (M > 7) Save2<term, type>(dst, d70, d71, bias, params, dstC), dst += dD;
                }
            }
            else
            {
                if (first)
                {
                    if (M > 0) d00 = svdup_n_f32(0.0f);
                    if (M > 1) d10 = svdup_n_f32(0.0f);
                    if (M > 2) d20 = svdup_n_f32(0.0f);
                    if (M > 3) d30 = svdup_n_f32(0.0f);
                    if (M > 4) d40 = svdup_n_f32(0.0f);
                    if (M > 5) d50 = svdup_n_f32(0.0f);
                    if (M > 6) d60 = svdup_n_f32(0.0f);
                    if (M > 7) d70 = svdup_n_f32(0.0f);
                }
                else
                {
                    const svbool_t tail = svwhilelt_b32((size_t)0, dstC);
                    if (M > 0) d00 = svld1_f32(tail, dst + 0 * dD + 0 * F);
                    if (M > 1) d10 = svld1_f32(tail, dst + 1 * dD + 0 * F);
                    if (M > 2) d20 = svld1_f32(tail, dst + 2 * dD + 0 * F);
                    if (M > 3) d30 = svld1_f32(tail, dst + 3 * dD + 0 * F);
                    if (M > 4) d40 = svld1_f32(tail, dst + 4 * dD + 0 * F);
                    if (M > 5) d50 = svld1_f32(tail, dst + 5 * dD + 0 * F);
                    if (M > 6) d60 = svld1_f32(tail, dst + 6 * dD + 0 * F);
                    if (M > 7) d70 = svld1_f32(tail, dst + 7 * dD + 0 * F);
                }
                for (size_t off0 = 0, off4 = 4 * dS, offw = 0; off0 < srcC; ++off0, ++off4, offw += F)
                {
                    w0 = svld1_f32(svptrue_b32(), weight0 + offw);
                    if (M > 0) s0 = svdup_n_f32(src0[off0]), d00 = svmla_f32_x(svptrue_b32(), d00, s0, w0);
                    if (M > 1) s0 = svdup_n_f32(src1[off0]), d10 = svmla_f32_x(svptrue_b32(), d10, s0, w0);
                    if (M > 2) s0 = svdup_n_f32(src2[off0]), d20 = svmla_f32_x(svptrue_b32(), d20, s0, w0);
                    if (M > 3) s0 = svdup_n_f32(src3[off0]), d30 = svmla_f32_x(svptrue_b32(), d30, s0, w0);
                    if (M > 4) s0 = svdup_n_f32(src0[off4]), d40 = svmla_f32_x(svptrue_b32(), d40, s0, w0);
                    if (M > 5) s0 = svdup_n_f32(src1[off4]), d50 = svmla_f32_x(svptrue_b32(), d50, s0, w0);
                    if (M > 6) s0 = svdup_n_f32(src2[off4]), d60 = svmla_f32_x(svptrue_b32(), d60, s0, w0);
                    if (M > 7) s0 = svdup_n_f32(src3[off4]), d70 = svmla_f32_x(svptrue_b32(), d70, s0, w0);
                }
                if (dstC == F)
                {
                    if (M > 0) Save1<term, type>(dst, d00, bias, params), dst += dD;
                    if (M > 1) Save1<term, type>(dst, d10, bias, params), dst += dD;
                    if (M > 2) Save1<term, type>(dst, d20, bias, params), dst += dD;
                    if (M > 3) Save1<term, type>(dst, d30, bias, params), dst += dD;
                    if (M > 4) Save1<term, type>(dst, d40, bias, params), dst += dD;
                    if (M > 5) Save1<term, type>(dst, d50, bias, params), dst += dD;
                    if (M > 6) Save1<term, type>(dst, d60, bias, params), dst += dD;
                    if (M > 7) Save1<term, type>(dst, d70, bias, params), dst += dD;
                }
                else
                {
                    if (M > 0) Save1<term, type>(dst, d00, bias, params, dstC), dst += dD;
                    if (M > 1) Save1<term, type>(dst, d10, bias, params, dstC), dst += dD;
                    if (M > 2) Save1<term, type>(dst, d20, bias, params, dstC), dst += dD;
                    if (M > 3) Save1<term, type>(dst, d30, bias, params, dstC), dst += dD;
                    if (M > 4) Save1<term, type>(dst, d40, bias, params, dstC), dst += dD;
                    if (M > 5) Save1<term, type>(dst, d50, bias, params, dstC), dst += dD;
                    if (M > 6) Save1<term, type>(dst, d60, bias, params, dstC), dst += dD;
                    if (M > 7) Save1<term, type>(dst, d70, bias, params, dstC), dst += dD;
                }
            }
        }

        template<TermType term, SimdConvolutionActivationType type> ConvolutionNhwcDirect1x1_NxM_Ptr GetConvolutionNhwcDirect1x1_3xM(size_t M)
        {
            switch (M)
            {
            case 0: return NULL;
            case 1: return ConvolutionNhwcDirect1x1_3xM<term, type, 1>;
            case 2: return ConvolutionNhwcDirect1x1_3xM<term, type, 2>;
            case 3: return ConvolutionNhwcDirect1x1_3xM<term, type, 3>;
            case 4: return ConvolutionNhwcDirect1x1_3xM<term, type, 4>;
            case 5: return ConvolutionNhwcDirect1x1_3xM<term, type, 5>;
            case 6: return ConvolutionNhwcDirect1x1_3xM<term, type, 6>;
            case 7: return ConvolutionNhwcDirect1x1_3xM<term, type, 7>;
            case 8: return ConvolutionNhwcDirect1x1_3xM<term, type, 8>;
            }
            assert(0);
            return NULL;
        }

        template<TermType term, SimdConvolutionActivationType type> void ConvolutionNhwcDirect1x1_3(const float* src, const ConvParam& p, const AlgParam& a,
            size_t dstC, size_t yBeg, size_t yEnd, size_t srcC, const float* weight, const float* bias, const float* params, float* dst, int first)
        {
            const size_t F = a.F;
            size_t n = 8, n1 = (yEnd - yBeg) * p.dstW, nn = AlignLoAny(n1, n), m = n1 - nn;
            ConvolutionNhwcDirect1x1_NxM_Ptr convolutionNhwcDirect1x1_3xN = GetConvolutionNhwcDirect1x1_3xM<term, type>(n);
            ConvolutionNhwcDirect1x1_NxM_Ptr convolutionNhwcDirect1x1_3xM = GetConvolutionNhwcDirect1x1_3xM<term, type>(m);
            for (size_t dc = 0; dc < dstC; dc += a.microD)
            {
                size_t dC = Simd::Min(a.microD, dstC - dc);
                const float* _bias = bias + dc;
                const float* _params = type == ::SimdConvolutionActivationPrelu ? params + dc : params;
                const float* ps = src + yBeg * p.srcW * p.srcC;
                float* pd = dst + dc + yBeg * p.dstW * p.dstC;
                size_t i = 0;
                for (; i < nn; i += n, ps += n * p.srcC, pd += n * p.dstC)
                    convolutionNhwcDirect1x1_3xN(ps, p, a, srcC, dC, weight, _bias, _params, pd, first);
                for (; i < n1; i += m, ps += m * p.srcC, pd += m * p.dstC)
                    convolutionNhwcDirect1x1_3xM(ps, p, a, srcC, dC, weight, _bias, _params, pd, first);
                weight += p.srcC * a.microD;
            }
        }

        //---------------------------------------------------------------------

        template <TermType term, SimdConvolutionActivationType type> static SIMD_INLINE void Set(const ConvParam& p, AlgParam& a)
        {
            a.convolutions[term] = p.Is1x1() ? ConvolutionNhwcDirect1x1_3<term, type> : ConvolutionNhwcDirect_3<term, type>;
        }

        template <SimdConvolutionActivationType type> static SIMD_INLINE void Set(const ConvParam& p, AlgParam& a)
        {
            Set<TermLast, type>(p, a);
            Set<TermInterim, SimdConvolutionActivationIdentity>(p, a);
        }

        bool SynetConvolution32fNhwcDirect::Set3r(const ConvParam& p, AlgParam& a)
        {
            assert(a.microD == 3 * a.F);
            switch (p.activation)
            {
            case SimdConvolutionActivationIdentity: Set<SimdConvolutionActivationRestrictRange>(p, a); break;
            case SimdConvolutionActivationRelu: Set<SimdConvolutionActivationRestrictRange>(p, a); break;
            case SimdConvolutionActivationLeakyRelu: Set<SimdConvolutionActivationPrelu>(p, a); break;
            case SimdConvolutionActivationRestrictRange: Set<SimdConvolutionActivationRestrictRange>(p, a); break;
            case SimdConvolutionActivationPrelu: Set<SimdConvolutionActivationPrelu>(p, a); break;
            case SimdConvolutionActivationElu: Set<SimdConvolutionActivationElu>(p, a); break;
            case SimdConvolutionActivationHswish: Set<SimdConvolutionActivationHswish>(p, a); break;
            case SimdConvolutionActivationMish: Set<SimdConvolutionActivationMish>(p, a); break;
            case SimdConvolutionActivationHardSigmoid: Set<SimdConvolutionActivationHardSigmoid>(p, a); break;
            case SimdConvolutionActivationSwish: Set<SimdConvolutionActivationSwish>(p, a); break;
            case SimdConvolutionActivationGelu: Set<SimdConvolutionActivationGelu>(p, a); break;
            default: assert(0);
            }
            return true;
        }
    }
#endif//SIMD_SVE2_ENABLE
}
