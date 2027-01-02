/*
* Tests for Simd Library (http://ermig1979.github.io/Simd).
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
#include "Test/TestCompare.h"
#include "Test/TestPerformance.h"
#include "Test/TestTensor.h"
#include "Test/TestSynetConvolutionParam.h"
#include "Test/TestRandom.h"
#include "Test/TestOptions.h"

#include "Simd/SimdSynetDeconvolution32f.h"

namespace Test
{
#if defined(SIMD_SYNET_ENABLE)
    namespace
    {
        typedef Test::SynetConvolutionParam<true> Param;

        struct FuncD
        {
            typedef void*(*FuncPtr)(size_t batch, const SimdConvolutionParameters * conv, SimdSynetCompatibilityType compatibility);

            FuncPtr func;
            String description;

            FuncD(const FuncPtr & f, const String & d) : func(f), description(d) {}

            void Update(const Param & p)
            {
                description = description + p.Decription();
            }

            void Call(const Param & p, const Tensor32f & weight, const Tensor32f & bias, const Tensor32f & params, const Tensor32f & src, Tensor32f & buf, Tensor32f & dst) const
            {
                void * context = func(p.batch, &p.conv, SimdSynetCompatibilityDefault);
                buf.Extend({ ::SimdSynetDeconvolution32fExternalBufferSize(context) });
                ::SimdSynetDeconvolution32fSetParams(context, weight.Data(), NULL, bias.Data(), params.Data());
                {
                    TEST_PERFORMANCE_TEST(description);
                    ::SimdSynetDeconvolution32fForward(context, src.Data(), buf.Data(), dst.Data());
                }
                ::SimdRelease(context);
            }
        };
    }

#define FUNC_D(function) \
    FuncD(function, std::string(#function))

    bool SynetDeconvolution32fForwardAutoTest(float eps, const Param & p, FuncD f1, FuncD f2)
    {
        bool result = true;


        f1.Update(p);
        f2.Update(p);

        TEST_LOG_SS(Info, "Test [" << f1.description << " & " << f2.description << "].");

        const SimdConvolutionParameters & c = p.conv;
        Tensor32f src({p.batch, p.trans ? c.srcH : c.srcC, p.trans ? c.srcW : c.srcH, p.trans ? c.srcC : c.srcW });
        FillRandom(src.Data(), src.Size(), -1.0, 1.0f);

        Tensor32f weight({ c.srcC, p.trans ? c.kernelY : c.dstC / c.group, p.trans ? c.kernelX : c.kernelY, p.trans ? c.dstC / c.group : c.kernelX });
        FillRandom(weight.Data(), weight.Size(), -1.0, 1.0f);

        Tensor32f bias({ c.dstC });
        FillRandom(bias.Data(), bias.Size(), -1.0, 1.0f);

        Tensor32f params({ c.dstC });
        FillRandom(params.Data(), params.Size(), 0.0f, 2.0f);

        if (p.conv.activation == ::SimdConvolutionActivationHswish)
        {
            params.Data()[0] = 3.0f;
            params.Data()[1] = 1.0f / 6.0f;
        }
        else if (p.conv.activation == ::SimdConvolutionActivationMish)
            params.Data()[0] = 20.0f;
        else if (p.conv.activation == ::SimdConvolutionActivationHardSigmoid)
        {
            params.Data()[0] = 1.0f / 6.0f;
            params.Data()[1] = 0.5f;
        }
        else
        {
            params.Data()[0] = 0.1f;
            params.Data()[1] = 1.1f;
        }

        Tensor32f buf;

        Tensor32f dst1({ p.batch, p.trans ? c.dstH : c.dstC, p.trans ? c.dstW : c.dstH, p.trans ? c.dstC : c.dstW });
        Tensor32f dst2({ p.batch, p.trans ? c.dstH : c.dstC, p.trans ? c.dstW : c.dstH, p.trans ? c.dstC : c.dstW });

        ::SimdFill32f(dst1.Data(), dst1.Size(), params.Data() + 0);
        ::SimdFill32f(dst2.Data(), dst2.Size(), params.Data() + 1);

        TEST_ALIGN(SIMD_ALIGN);

        TEST_EXECUTE_AT_LEAST_MIN_TIME(f1.Call(p, weight, bias, params, src, buf, dst1));

        TEST_EXECUTE_AT_LEAST_MIN_TIME(f2.Call(p, weight, bias, params, src, buf, dst2));

        result = result && Compare(dst1, dst2, eps, true, 64, DifferenceBoth);

        return result;
    }

    bool SynetDeconvolution32fForwardAutoTest(float eps, ::SimdConvolutionActivationType a, ::SimdBool t, const FuncD & f1, const FuncD & f2)
    {
        bool result = true;

        Size _0(0, 0), _1(1, 1), _2(2, 2), _3(3, 3), _4(4, 4), _5(5, 5), _7(7, 7);

#ifdef NDEBUG
#if 0
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 24, 11, 20, 24, _2, _1, _2, _0, _0, 1, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 24, 22, 40, 24, _2, _1, _2, _0, _0, 1, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 24, 44, 80, 24, _2, _1, _2, _0, _0, 1, a, t), f1, f2);
        //result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 32, 44, 80, 30, _2, _1, _2, _0, _0, 1, a, t), f1, f2);
#endif
#if 1
        //result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 720, 192, 256, 64, _4, _1, _2, _1, _1, 1, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 24, 11, 20, 24, _3, _1, _2, _1, _1, 1, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 1024, 2, 1200, 4, _2, _1, _2, _0, _0, 1, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 257, 7, 13, 29, _2, _1, _2, _0, _0, 1, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 256, 22, 40, 256, _2, _1, _2, _0, _0, 1, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 8, 5, 6, 12, _3, _1, _2, _1, _1, 4, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(2, 16, 4, 5, 16, _3, _1, _1, _1, _1, 16, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(2, 8, 3, 4, 12, _1, _1, _1, _0, _0, 4, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 8, 3, 4, 6, _2, _1, _2, _0, _0, 2, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 6, 4, 5, 9, _3, _2, _1, _2, _2, 3, a, t), f1, f2);
#endif
#else
        //result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 720, 192, 256, 64, _4, _1, _2, _1, _1, 1, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 24, 11, 20, 24, _3, _1, _2, _1, _1, 1, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 257, 7, 13, 29, _2, _1, _2, _0, _0, 1, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 256, 22, 40, 256, _2, _1, _2, _0, _0, 1, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 8, 5, 6, 12, _3, _1, _2, _1, _1, 4, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(2, 16, 4, 5, 16, _3, _1, _1, _1, _1, 16, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(2, 8, 3, 4, 12, _1, _1, _1, _0, _0, 4, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 8, 3, 4, 6, _2, _1, _2, _0, _0, 2, a, t), f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, Param(1, 6, 4, 5, 9, _3, _2, _1, _2, _2, 3, a, t), f1, f2);
#endif
        return result;
    }

    bool SynetDeconvolution32fForwardAutoTest(float eps, const FuncD & f1, const FuncD & f2)
    {
        bool result = true;

        //result = result && SynetDeconvolution32fForwardAutoTest(eps, ::SimdConvolutionActivationIdentity, ::SimdTrue, f1, f2);
        //result = result && SynetDeconvolution32fForwardAutoTest(eps, ::SimdConvolutionActivationRelu, ::SimdTrue, f1, f2);
        //result = result && SynetDeconvolution32fForwardAutoTest(eps, ::SimdConvolutionActivationLeakyRelu, ::SimdTrue, f1, f2);
        //result = result && SynetDeconvolution32fForwardAutoTest(eps, ::SimdConvolutionActivationRestrictRange, ::SimdTrue, f1, f2);
        result = result && SynetDeconvolution32fForwardAutoTest(eps, ::SimdConvolutionActivationPrelu, ::SimdTrue, f1, f2);
        //result = result && SynetDeconvolution32fForwardAutoTest(eps, ::SimdConvolutionActivationElu, ::SimdTrue, f1, f2);
        //result = result && SynetDeconvolution32fForwardAutoTest(eps, ::SimdConvolutionActivationHswish, ::SimdTrue, f1, f2);
        //result = result && SynetDeconvolution32fForwardAutoTest(eps, ::SimdConvolutionActivationMish, ::SimdTrue, f1, f2);
        //result = result && SynetDeconvolution32fForwardAutoTest(eps, ::SimdConvolutionActivationHardSigmoid, ::SimdTrue, f1, f2);
        //result = result && SynetDeconvolution32fForwardAutoTest(eps, ::SimdConvolutionActivationSwish, ::SimdTrue, f1, f2);
        //result = result && SynetDeconvolution32fForwardAutoTest(eps, ::SimdConvolutionActivationGelu, ::SimdTrue, f1, f2);

        return result;
    }

    void NchwToNhwc(const float * src, size_t n, size_t c, size_t h, size_t w, float * dst)
    {
        for (size_t ni = 0; ni < n; ++ni)
            for (size_t ci = 0; ci < c; ++ci)
                for (size_t hi = 0; hi < h; ++hi)
                    for (size_t wi = 0; wi < w; ++wi)
                        dst[((ni * h + hi) * w + wi) * c + ci] = src[((ni * c + ci) * h + hi) * w + wi];
    }

    void WeightNchwToNhwc(const float * src, size_t srcC, size_t dstCg, size_t kY, size_t kX, float * dst)
    {
        for (size_t sc = 0; sc < srcC; ++sc)
            for (size_t dc = 0; dc < dstCg; ++dc)
                for (size_t ky = 0; ky < kY; ++ky)
                    for (size_t kx = 0; kx < kX; ++kx)
                        dst[((sc * kY + ky) * kX + kx) * dstCg + dc] = src[((sc * dstCg + dc) * kY + ky) * kX + kx];
    }

    bool SynetDeconvolution32fRun(void* (*init)(size_t, const SimdConvolutionParameters*, SimdSynetCompatibilityType), const Param & p, const Tensor32f & weight, const Tensor32f & bias, const Tensor32f & params, const Tensor32f & src, Tensor32f & dst)
    {
        void* context = init(p.batch, &p.conv, SimdSynetCompatibilityDefault);
        if (context == NULL)
        {
            TEST_LOG_SS(Error, "SynetDeconvolution32f init failed for " << p.Decription() << ".");
            return false;
        }
        Tensor32f buf({ ::SimdSynetDeconvolution32fExternalBufferSize(context) });
        ::SimdSynetDeconvolution32fSetParams(context, weight.Data(), NULL, bias.Data(), params.Data());
        ::SimdSynetDeconvolution32fForward(context, src.Data(), buf.Data(), dst.Data());
        ::SimdRelease(context);
        return true;
    }

    bool SynetDeconvolution32fNhwcGroupCase(const Param & nhwc)
    {
        Param nchw = nhwc;
        nchw.trans = SimdFalse;
        nchw.conv.srcF = SimdTensorFormatNchw;
        nchw.conv.dstF = SimdTensorFormatNchw;
        const SimdConvolutionParameters & c = nhwc.conv;
        if (c.group <= 1 || c.srcC % c.group != 0 || c.dstC % c.group != 0)
            return false;

        Tensor32f srcNchw(nchw.SrcShape());
        Tensor32f weightNchw(nchw.WeightShape());
        FillRandom(srcNchw.Data(), srcNchw.Size(), -1.0, 1.0f);
        FillRandom(weightNchw.Data(), weightNchw.Size(), -1.0, 1.0f);

        Tensor32f bias({ c.dstC });
        Tensor32f params({ c.dstC });
        for (size_t i = 0; i < c.dstC; ++i)
        {
            bias.Data()[i] = 0.05f * float(i) - 0.2f;
            params.Data()[i] = 0.1f + 0.01f * float(i);
        }
        if (c.activation == ::SimdConvolutionActivationHswish)
        {
            params.Data()[0] = 3.0f;
            params.Data()[1] = 1.0f / 6.0f;
        }
        else if (c.activation == ::SimdConvolutionActivationHardSigmoid)
        {
            params.Data()[0] = 1.0f / 6.0f;
            params.Data()[1] = 0.5f;
        }

        Tensor32f srcNhwc(nhwc.SrcShape());
        Tensor32f weightNhwc(nhwc.WeightShape());
        NchwToNhwc(srcNchw.Data(), nhwc.batch, c.srcC, c.srcH, c.srcW, srcNhwc.Data());
        WeightNchwToNhwc(weightNchw.Data(), c.srcC, c.dstC / c.group, c.kernelY, c.kernelX, weightNhwc.Data());

        Tensor32f dstNchw(nchw.DstShape());
        Tensor32f dstNhwc(nhwc.DstShape());
        Tensor32f dstNhwcRef(nhwc.DstShape());
        if (!SynetDeconvolution32fRun(Simd::Base::SynetDeconvolution32fInit, nchw, weightNchw, bias, params, srcNchw, dstNchw))
            return false;
        NchwToNhwc(dstNchw.Data(), nhwc.batch, c.dstC, c.dstH, c.dstW, dstNhwcRef.Data());

        TEST_LOG_SS(Info, "Test [NHWC group " << nhwc.Decription() << "].");
        if (!SynetDeconvolution32fRun(Simd::Base::SynetDeconvolution32fInit, nhwc, weightNhwc, bias, params, srcNhwc, dstNhwc))
            return false;
        if (!Compare(dstNhwc, dstNhwcRef, EPS, true, 64, DifferenceBoth, " NHWC base vs NCHW."))
            return false;
        if (!SynetDeconvolution32fRun(SimdSynetDeconvolution32fInit, nhwc, weightNhwc, bias, params, srcNhwc, dstNhwc))
            return false;
        return Compare(dstNhwc, dstNhwcRef, EPS, true, 64, DifferenceBoth, " NHWC runtime vs NCHW.");
    }

    bool SynetDeconvolution32fNhwcGroupTest()
    {
        bool result = true;
        result = result && SynetDeconvolution32fNhwcGroupCase(Param(SimdTrue, 2, 8, 5, 6, 12, 3, 3, 1, 1, 2, 2, 1, 1, 1, 1, 4, SimdConvolutionActivationPrelu));
        result = result && SynetDeconvolution32fNhwcGroupCase(Param(SimdTrue, 1, 16, 4, 5, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 16, SimdConvolutionActivationIdentity));
        result = result && SynetDeconvolution32fNhwcGroupCase(Param(SimdTrue, 2, 8, 3, 4, 12, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 4, SimdConvolutionActivationPrelu));
        result = result && SynetDeconvolution32fNhwcGroupCase(Param(SimdTrue, 1, 8, 3, 4, 6, 2, 2, 1, 1, 2, 2, 0, 0, 0, 0, 2, SimdConvolutionActivationIdentity));
        result = result && SynetDeconvolution32fNhwcGroupCase(Param(SimdTrue, 1, 6, 4, 5, 9, 3, 3, 2, 2, 1, 1, 2, 2, 2, 2, 3, SimdConvolutionActivationPrelu));
        result = result && SynetDeconvolution32fNhwcGroupCase(Param(SimdTrue, 1, 8, 3, 5, 4, 3, 1, 1, 1, 1, 2, 1, 0, 2, 0, 2, SimdConvolutionActivationIdentity));
        result = result && SynetDeconvolution32fNhwcGroupCase(Param(SimdTrue, 1, 4, 2, 3, 8, 3, 3, 1, 1, 2, 1, 1, 0, 0, 1, 2, SimdConvolutionActivationRelu));
        result = result && SynetDeconvolution32fNhwcGroupCase(Param(SimdTrue, 1, 4, 3, 3, 6, 2, 2, 1, 1, 1, 2, 0, 0, 0, 0, 2, SimdConvolutionActivationIdentity));
        return result;
    }

    bool SynetDeconvolution32fForwardAutoTest(const Options & options)
    {
        for (SimdBool trans : { SimdFalse, SimdTrue })
        {
            Param p(trans, 1, 8, 3, 4, 12, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, SimdConvolutionActivationIdentity);
            for (size_t group : { 0, 3, 8 })
            {
                p.conv.group = group;
                void* context = SimdSynetDeconvolution32fInit(p.batch, &p.conv, SimdSynetCompatibilityDefault);
                if (context)
                {
                    SimdRelease(context);
                    TEST_LOG_SS(Error, "SynetDeconvolution32fInit accepted invalid group " << group << ", trans = " << trans);
                    return false;
                }
            }
        }

        bool result = true;

        result = result && SynetDeconvolution32fNhwcGroupTest();

        if (TestBase(options))
            result = result && SynetDeconvolution32fForwardAutoTest(EPS, FUNC_D(Simd::Base::SynetDeconvolution32fInit), FUNC_D(SimdSynetDeconvolution32fInit));

#ifdef SIMD_SSE41_ENABLE
        if (Simd::Sse41::Enable && TestSse41(options))
            result = result && SynetDeconvolution32fForwardAutoTest(EPS, FUNC_D(Simd::Sse41::SynetDeconvolution32fInit), FUNC_D(SimdSynetDeconvolution32fInit));
#endif 

#ifdef SIMD_AVX2_ENABLE
        if (Simd::Avx2::Enable && TestAvx2(options))
            result = result && SynetDeconvolution32fForwardAutoTest(EPS, FUNC_D(Simd::Avx2::SynetDeconvolution32fInit), FUNC_D(SimdSynetDeconvolution32fInit));
#endif

#ifdef SIMD_AVX512BW_ENABLE
        if (Simd::Avx512bw::Enable && TestAvx512bw(options))
            result = result && SynetDeconvolution32fForwardAutoTest(EPS, FUNC_D(Simd::Avx512bw::SynetDeconvolution32fInit), FUNC_D(SimdSynetDeconvolution32fInit));
#endif

#ifdef SIMD_NEON_ENABLE
        if (Simd::Neon::Enable && TestNeon(options))
            result = result && SynetDeconvolution32fForwardAutoTest(EPS, FUNC_D(Simd::Neon::SynetDeconvolution32fInit), FUNC_D(SimdSynetDeconvolution32fInit));
#endif

#ifdef SIMD_SVE2_ENABLE
        if (Simd::Sve2::Enable && TestSve2(options))
            result = result && SynetDeconvolution32fForwardAutoTest(EPS, FUNC_D(Simd::Sve2::SynetDeconvolution32fInit), FUNC_D(SimdSynetDeconvolution32fInit));
#endif

        return result;
    }
#endif
}
