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
#include "Test/TestUtils.h"
#include "Test/TestCompare.h"
#include "Test/TestPerformance.h"
#include "Test/TestTensor.h"
#include "Test/TestSynetConvolutionParam.h"
#include "Test/TestRandom.h"
#include "Test/TestOptions.h"

#include "Simd/SimdSynetConvolution16b.h"
#include "Simd/SimdSynetConvolution32f.h"
#include "Simd/SimdSynet.h"

namespace Test
{
#if defined(SIMD_SYNET_ENABLE)
    namespace
    {
        typedef Test::SynetConvolutionParam<false> Param;

        struct FuncC
        {
            typedef void*(*FuncPtr)(size_t batch, const SimdConvolutionParameters * conv, SimdSynetCompatibilityType compatibility);

            FuncPtr func;
            String desc;

            FuncC(const FuncPtr & f, const String & d) : func(f), desc(d) {}

            void Update(const Param & p, SimdSynetCompatibilityType c)
            {
                const char* afs[] = { "-id", "-re", "-lr", "-rr", "-pr", "-el", "-hs", "-mi", "-hi", "-sw", "-ge" };
                std::stringstream extra;
                extra << (p.conv.srcT == SimdTensorData32f ? "-f" : "-b");
                extra << (p.conv.dstT == SimdTensorData32f ? "f" : "b");
                extra << afs[p.conv.activation];
                desc = desc + p.Decription(extra.str());
            }

            void Call(void* context, const uint8_t* src, uint8_t* buf, uint8_t* dst) const
            {
                TEST_PERFORMANCE_TEST(desc);
                ::SimdSynetConvolution16bForward(context, src, buf, dst);
            }
        };
    }

#define FUNC_C(function) \
    FuncC(function, std::string(#function))

    bool SynetConvolution16bForwardAutoTest(float eps, const Param& p, SimdSynetCompatibilityType comp, FuncC f1, FuncC f2)
    {
        bool result = true;

        f1.Update(p, comp);
        f2.Update(p, comp);

        TEST_LOG_SS(Info, "Test [" << f1.desc << " & " << f2.desc << "].");

        const SimdConvolutionParameters& c = p.conv;
        srand(0);
        Tensor32f weight(p.WeightShape());
        FillRandom(weight.Data(), weight.Size(), -10.0, 10.0f);

        Tensor32f bias({ c.dstC });
        FillRandom(bias.Data(), bias.Size(), -1.0, 1.0f);

        Tensor32f params({ c.dstC });
        FillRandom(params.Data(), params.Size(), 0.0f, 1.0f);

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

        Tensor32f src32f(p.SrcShape(), p.conv.srcF), dst32f1(p.DstShape(), p.conv.dstF), dst32f2(p.DstShape(), p.conv.dstF), buf32f;
        Tensor16u src16u(p.SrcShape(), p.conv.srcF), dst16u1(p.DstShape(), p.conv.dstF), dst16u2(p.DstShape(), p.conv.dstF), buf16u;
        FillRandom(src32f.Data(), src32f.Size(), -1.0, 1.0f);

        SimdFloat32ToBFloat16(src32f.Data(), src32f.Size(), src16u.Data());

        const uint8_t* src = p.conv.srcT == SimdTensorData32f ? (uint8_t*)src32f.Data() : (uint8_t*)src16u.Data();
        uint8_t* dst1 = p.conv.dstT == SimdTensorData32f ? (uint8_t*)dst32f1.Data() : (uint8_t*)dst16u1.Data();
        uint8_t* dst2 = p.conv.dstT == SimdTensorData32f ? (uint8_t*)dst32f2.Data() : (uint8_t*)dst16u2.Data();

        Fill(dst32f1, 0.1f);
        Fill(dst32f2, 1.1f);

        SimdFloat32ToBFloat16(dst32f1.Data(), dst32f1.Size(), dst16u1.Data());
        SimdFloat32ToBFloat16(dst32f2.Data(), dst32f2.Size(), dst16u2.Data());

        void* context1 = f1.func(p.batch, &p.conv, comp);
        if (context1 == NULL)
        {
            TEST_LOG_SS(Info, f1.desc << " can't create context!.");
            return false;
        }
        void* context2 = f2.func(p.batch, &p.conv, comp);
        if (context2 == NULL)
        {
            TEST_LOG_SS(Info, f2.desc << " can't create context!.");
            return false;
        }

        Tensor8u buf8u1, buf8u2;
        buf8u1.Extend({ ::SimdSynetConvolution16bExternalBufferSize(context1) + EXTERNAL_BUFFER_GAP });
        buf8u2.Extend({ ::SimdSynetConvolution16bExternalBufferSize(context2) + EXTERNAL_BUFFER_GAP });
        Fill(buf8u1, uint8_t(1));
        Fill(buf8u2, uint8_t(-1));
        FillRandom(buf8u1);
        FillRandom(buf8u2);
        FillExternalBufferGap(buf8u1);
        FillExternalBufferGap(buf8u2);

        ::SimdSynetConvolution16bSetParams(context1, weight.Data(), bias.Data(), params.Data());
        ::SimdSynetConvolution16bSetParams(context2, weight.Data(), bias.Data(), params.Data());

        TEST_ALIGN(SIMD_ALIGN);

        TEST_EXECUTE_AT_LEAST_MIN_TIME(f1.Call(context1, src, buf8u1.Data(), dst1));

        TEST_EXECUTE_AT_LEAST_MIN_TIME(f2.Call(context2, src, buf8u2.Data(), dst2));

        ::SimdRelease(context1);
        ::SimdRelease(context2);

        if (p.conv.dstT == SimdTensorData16b)
            eps = eps * 8.0f;

        if (p.conv.dstT == SimdTensorData16b)
        {
            SimdBFloat16ToFloat32(dst16u1.Data(), dst16u1.Size(), dst32f1.Data());
            SimdBFloat16ToFloat32(dst16u2.Data(), dst16u2.Size(), dst32f2.Data());
        }
        result = result && CheckExternalBufferGap(buf8u1) && CheckExternalBufferGap(buf8u2);
        result = result && Compare(dst32f1, dst32f2, eps, true, 64, DifferenceBoth);

        if(0)
        {
            SimdConvolutionParameters c = p.conv;
            c.srcT = SimdTensorData32f;
            c.dstT = SimdTensorData32f;

            void* context3 = SimdSynetConvolution32fInit(p.batch, &c);

            Tensor32f dst32f3(p.DstShape(), p.conv.dstF), buf32f(Shp( ::SimdSynetConvolution32fExternalBufferSize(context3)));

            ::SimdSynetConvolution32fSetParams(context3, weight.Data(), NULL, bias.Data(), params.Data());

            ::SimdSynetConvolution32fForward(context3, src32f.Data(), buf32f.Data(), dst32f3.Data());

            ::SimdRelease(context3);

            result = result && Compare(dst32f1, dst32f3, 0.03, true, 64, DifferenceBoth, " Compare to SynetConvolution32f.");//0.129
        }

        return result;
    }

    bool SynetConvolution16bForwardAutoTest(float eps, const FuncC& f1, const FuncC& f2)
    {
        bool result = true;

        Size _0(0, 0), _1(1, 1), _2(2, 2), _3(3, 3), _4(4, 4), _5(5, 5), _6(6, 6), _7(7, 7);
        const SimdConvolutionActivationType aId = SimdConvolutionActivationIdentity, aRe = SimdConvolutionActivationRelu,
            aLr = SimdConvolutionActivationLeakyRelu, aRr = SimdConvolutionActivationRestrictRange, aPr = SimdConvolutionActivationPrelu,
            aEl = SimdConvolutionActivationElu, aHs = SimdConvolutionActivationHswish, aMi = SimdConvolutionActivationMish,
            aHi = SimdConvolutionActivationHardSigmoid, aSw = SimdConvolutionActivationSwish, aGe = SimdConvolutionActivationGelu;
        const SimdTensorDataType f32 = SimdTensorData32f, b16 = SimdTensorData16b;
        const SimdBool tF = SimdFalse, tT = SimdTrue;
        SimdSynetCompatibilityType c = (SimdSynetCompatibilityType)(SimdSynetCompatibilityFmaUse | SimdSynetCompatibility16bfSoft);

        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 4, 8, 512, _1, _1, _1, _0, _0, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 253, 4, 8, 256, _1, _1, _1, _0, _0, 1, aRe, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 32, 32, 768, _1, _1, _1, _0, _0, 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 384, 4, 8, 768, _1, _1, _1, _0, _0, 1, aPr, tT, f32, f32), c, f1, f2);

        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 8, 16, 128, _2, _1, _2, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 64, 7, 15, 256, _3, _1, _2, _1, _1, 1, aPr, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 64, 64, 512, _4, _1, _2, _1, _1, 1, aRe, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 15, 16, 16, 160, _5, _1, _2, _2, _2, 1, aPr, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 8, 8, 16, 256, _7, _1, _2, _3, _3, 1, aId, tT, b16, b16), c, f1, f2);
        // 28x28 positions require a tail even though the full batch is a multiple of 32.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 32, 56, 56, 512, _3, _1, _2, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);

        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 5, 9, 512, _2, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 64, 4, 8, 512, _3, _1, _1, _1, _1, 1, aPr, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 24, 8, 16, 512, _4, _1, _1, _1, _2, 1, aRe, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 12, 16, 16, 256, _5, _1, _1, _2, _2, 1, aPr, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 9, 16, 16, 256, _7, _1, _1, _3, _3, 1, aId, tT, b16, b16), c, f1, f2);
        // Keep NhwcSpec for wide 3x3 rows. A 5x5 batch can combine two partial images.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 2, 32, 512, _3, _1, _1, _1, _1, 1, aPr, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 16, 6, 8, 256, _5, _1, _1, _2, _2, 1, aId, tT, f32, b16), c, f1, f2);

        // Spatial tails below, at and above 16 positions, with and without a preceding full block.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 253, 1, 1, 256, _1, _1, _1, _0, _0, 1, aPr, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 384, 3, 5, 512, _1, _1, _1, _0, _0, 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 16, 4, 4, 256, _5, _1, _1, _2, _2, 1, aRe, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 9, 1, 17, 256, _7, _1, _1, _3, _3, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 13, 13, 256, _3, _1, _2, _1, _1, 1, aPr, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 20, 7, 9, 512, _4, _1, _1, _1, _2, 1, aId, tT, b16, f32), c, f1, f2);

        // Output channel tails on both sides of 16, including partial spatial blocks.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 253, 3, 5, 257, _1, _1, _1, _0, _0, 1, aPr, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 384, 8, 8, 527, _1, _1, _1, _0, _0, 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 64, 4, 8, 528, _3, _1, _1, _1, _1, 1, aPr, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 13, 13, 273, _3, _1, _2, _1, _1, 1, aPr, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 16, 7, 9, 287, _5, _1, _1, _2, _2, 1, aRe, tT, b16, b16), c, f1, f2);

        // Short K with partial and full AMX tiles.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 9, 3, 5, 513, _3, _1, _1, _1, _1, 1, aPr, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 9, 5, 5, 513, _3, _1, _1, _1, _1, 1, aPr, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 9, 4, 8, 513, _3, _1, _1, _1, _1, 1, aPr, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 3, 5, 257, _1, _1, _1, _0, _0, 1, aPr, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 192, 8, 8, 256, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        // Long K, including input tiles larger than L1 and partial output tiles.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 577, 7, 7, 257, _1, _1, _1, _0, _0, 1, aPr, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 96, 4, 4, 287, _3, _1, _1, _1, _1, 1, aPr, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 13, 13, 256, _3, _1, _2, _1, _1, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 24, 8, 8, 256, _5, _1, _1, _2, _2, 1, aRe, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 20, 7, 9, 257, _7, _1, _1, _3, _3, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 800, 32, 32, 256, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        // Split K with partial and full AMX tiles, including the half-L2 weight boundary.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 1537, 2, 4, 129, _1, _1, _1, _0, _0, 1, aPr, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 2048, 3, 5, 256, _1, _1, _1, _0, _0, 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 4096, 4, 4, 128, _1, _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 193, 5, 9, 177, _3, _1, _2, _1, _1, 1, aPr, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 224, 3, 7, 255, _3, _1, _2, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        // Multiple output channel blocks must reuse the entire converted input in GemmV2 and GemmV3.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 768, 22, 32, 1313, _1, _1, _1, _0, _0, 1, aPr, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 80, 47, 63, 1408, _3, _1, _2, _1, _1, 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 512, 14, 14, 1536, _1, _1, _1, _0, _0, 1, aPr, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 96, 27, 27, 929, _3, _1, _2, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(4, 24, 7, 7, 1313, _5, _1, _1, _2, _2, 1, aPr, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 16, 14, 15, 1345, _7, _1, _1, _3, _3, 1, aRe, tT, b16, f32), c, f1, f2);
        // Overlapping padded borders in GemmV2 and GemmV3.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 4, 1, 1, 128, _7, _1, _2, _3, _3, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 4, 1, 1, 128, _7, _1, _2, _3, _3, 1, aPr, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 4, 1, 1, 257, _7, _1, _2, _3, _3, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 4, 1, 1, 257, _7, _1, _2, _3, _3, 1, aPr, tT, f32, f32), c, f1, f2);
#ifdef NDEBUG
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 128, 128, 127, _1, _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 128, 128, 127, _1, _1, _1, _0, _0, 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 99, 101, 101, 128, _1, _1, _1, _0, _0, 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 512, 32, 32, 256, _1, _1, _1, _0, _0, 1, aId, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 768, 32, 32, 256, _1, _1, _1, _0, _0, 1, aLr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 99, 101, 101, 149, _1, _1, _1, _0, _0, 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 1255, 32, 32, 128, _1, _1, _1, _0, _0, 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 64, 64, 128, _3, _1, _2, _1, _1, 1, aPr, tF, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 32, 32, 128, _3, _1, _1, _1, _1, 1, aGe, tT, b16, b16), c, f1, f2); 
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 16, 16, 256, _5, _1, _1, _2, _2, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 32, 32, 256, _3, _1, _1, _1, _1, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 768, 16, 16, 256, _1, _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 16, 16, 256, Size(3, 4), _1, _1, _1, Size(1, 2), 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 48, 24, 24, 64, _3, _1, _1, _1, _1, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 3072, 24, 24, 256, _1, _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 600, 24, 24, 64, _1, _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 3072, 64, 64, 768, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 768, 64, 64, 768, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 768, 64, 64, 768, _1, _1, _1, _0, _0, 1, aId, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 64, 64, 256, _1, _1, _1, _0, _0, 1, aId, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 64, 64, 256, _1, _1, _1, _0, _0, 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 64, 64, 256, _1, _1, _1, _0, _0, 1, aId, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 64, 64, 256, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 64, 64, 256, _3, _1, _1, _1, _1, 1, aId, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 64, 64, 256, _3, _1, _1, _1, _1, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 64, 64, 256, _5, _1, _1, _2, _2, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 64, 64, 256, _5, _1, _1, _2, _2, 1, aId, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 64, 64, 256, _7, _1, _1, _3, _3, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 64, 64, 256, _7, _1, _1, _3, _3, 1, aId, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 128, 128, 256, _3, _1, _1, _1, _1, 1, aId, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 128, 128, 256, _3, _1, _1, _1, _1, 1, aId, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 48, 48, 256, _1, _1, _1, _0, _0, 1, aPr, tF, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 48, 48, 256, _1, _1, _1, _0, _0, 1, aPr, tF, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 48, 48, 256, _1, _1, _1, _0, _0, 1, aPr, tF, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 48, 48, 256, _1, _1, _1, _0, _0, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 48, 48, 256, _1, _1, _1, _0, _0, 1, aPr, tT, f32, f32), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 76, 64, 64, 76, _7, _1, _1, _3, _3, 76, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 76, 64, 64, 76, _7, _1, _1, _3, _3, 76, aPr, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 76, 64, 64, 76, _3, _1, _1, _1, _1, 76, aRe, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 152, 32, 32, 152, _7, _1, _1, _3, _3, 152, aPr, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 304, 16, 16, 304, _7, _1, _1, _3, _3, 304, aPr, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 304, 16, 16, 304, _3, _1, _1, _1, _1, 304, aRe, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 304, 17, 15, 304, _7, _1, _1, _3, _3, 304, aRe, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 608, 8, 8, 608, _7, _1, _1, _3, _3, 608, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 152, 32, 32, 152, _5, _1, _2, _2, _2, 152, aPr, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 1024, 7, 7, 1024, _1, _1, _1, _0, _0, 1, aRe, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 1024, 8, 8, 1536, _1, _1, _1, _0, _0, 1, aRe, tT, b16, f32), c, f1, f2);

        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 1024, 7, 7, 1536, _1, _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 1024, 7, 7, 1536, _1, _1, _1, _0, _0, 1, aRe, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 1024, 7, 7, 1536, _1, _1, _1, _0, _0, 1, aRe, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 1024, 7, 7, 1536, _1, _1, _1, _0, _0, 1, aRe, tT, f32, f32), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 16, 16, 256, _1, _1, _1, _0, _0, 1, aId, tF, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 16, 16, 256, _1, _1, _1, _0, _0, 1, aRe, tF, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 16, 16, 256, _1, _1, _1, _0, _0, 1, aPr, tF, f32, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 16, 16, 256, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 16, 16, 256, _1, _1, _1, _0, _0, 1, aRe, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 16, 16, 256, _1, _1, _1, _0, _0, 1, aPr, tT, f32, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 16, 16, 256, _1, _1, _1, _0, _0, 1, aRe, tF, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 16, 16, 256, _1, _1, _1, _0, _0, 1, aRe, tF, f32, f32), c, f1, f2);
#endif
#if 1
        // SpecV3: the last row has no gap for full padding. Keep srcC below the SpecV5 threshold.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 31, 5, 5, 65, _3, _1, _1, _2, _2, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 17, 7, 7, 33, _3, _1, _1, Size(2, 0), _2, 1, aPr, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 16, 15, 1022, 8, _3, _1, _1, _2, _2, 1, aRe, tT, b16, f32), c, f1, f2);
        // SpecV3 and SpecV5: BF16 tail, full spatial tile and packed batch.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 6, 6, 96, _3, _1, _1, _1, _1, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 2, 15, 96, _3, _1, _1, _1, _1, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(4, 32, 4, 4, 127, _3, _1, _1, _1, _1, 1, aPr, tT, f32, b16), c, f1, f2);
        // Short kernels: only the first batch saves over 20% of spatial positions with SpecV3.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 32, 4, 5, 97, Size(2, 1), _1, _1, _0, _0, 1, aPr, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 32, 4, 7, 97, Size(2, 1), _1, _1, _0, _0, 1, aRe, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 6, 7, 96, Size(2, 1), _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
        // SpecV4 and SpecV5: FP32 exception and the transition from 16 to 17 columns.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 32, 8, 16, 96, _5, _1, _1, _2, _2, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 32, 8, 16, 96, _5, _1, _1, _2, _2, 1, aRe, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 32, 8, 16, 96, _7, _1, _1, _3, _3, 1, aRe, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 32, 8, 17, 96, _7, _1, _1, _3, _3, 1, aRe, tT, f32, f32), c, f1, f2);
        // SpecV5: 2 through 9 K steps, multiple input blocks with dilation, and SpecV4 priority.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 1, 33, 97, Size(2, 1), _1, _1, _0, _0, 1, aPr, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 32, 17, 2, 96, Size(1, 3), _1, _1, Size(0, 1), Size(0, 1), 1, aRe, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 6, 8, 127, _2, _1, _1, _0, _1, 1, aGe, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 7, 9, 128, Size(5, 1), _1, _1, Size(2, 0), Size(2, 0), 1, aHs, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 63, 8, 11, 65, Size(3, 1), _1, _1, Size(1, 0), Size(1, 0), 1, aEl, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 11, 7, 96, Size(1, 7), _1, _1, Size(0, 3), Size(0, 3), 1, aSw, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 8, 13, 113, Size(4, 2), _1, _1, _0, _0, 1, aMi, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 95, 4, 8, 95, Size(3, 1), _1, _1, Size(1, 0), Size(1, 0), 1, aHi, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 129, 1, 232, 79, Size(2, 1), Size(200, 1), _1, _0, _0, 1, aPr, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 256, 8, 16, 128, Size(1, 3), _1, _1, Size(0, 1), Size(0, 1), 1, aRe, tT, b16, b16), c, f1, f2);
        // SpecV5 skips a quarter of the SpecV4 positions at width 24, but less at width 25.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 256, 8, 24, 96, Size(1, 3), _1, _1, Size(0, 1), Size(0, 1), 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 256, 8, 25, 96, Size(1, 3), _1, _1, Size(0, 1), Size(0, 1), 1, aRe, tT, b16, b16), c, f1, f2);
        // SpecV5: small channel counts without SpecV4, including channel tails.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 9, 9, 47, _5, _1, _1, _2, _2, 1, aPr, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 49, 7, 7, 32, _7, _1, _1, _3, _3, 1, aRe, tT, b16, b16), c, f1, f2);
        // SpecV3 packs short BF16 convolutions with 32 and 64 input channels.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 32, 8, 7, 192, Size(1, 2), _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(3, 64, 2, 20, 96, Size(2, 1), _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
        // SpecV4 saves less than 10% of the positions for these 5x5 and 7x7 kernels.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 64, 14, 32, 64, _5, _1, _1, _2, _2, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 64, 14, 30, 96, _7, _1, _1, _3, _3, 1, aRe, tT, f32, f32), c, f1, f2);
        // SpecV5 stays below the SpecV4 thresholds at K = 448 and K = 320, respectively.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 64, 3, 32, 96, Size(7, 1), _1, _1, Size(3, 0), Size(3, 0), 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 64, 3, 64, 96, Size(5, 1), _1, _1, Size(2, 0), Size(2, 0), 1, aRe, tT, b16, b16), c, f1, f2);
        // SpecV4: K = 480 at width 32, except for height 2 and FP32 input channel tails.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 96, 3, 32, 64, Size(5, 1), _1, _1, Size(2, 0), Size(2, 0), 1, aRe, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 96, 2, 32, 64, Size(5, 1), _1, _1, Size(2, 0), Size(2, 0), 1, aRe, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 95, 3, 32, 65, Size(5, 1), _1, _1, Size(2, 0), Size(2, 0), 1, aPr, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 95, 3, 32, 65, Size(5, 1), _1, _1, Size(2, 0), Size(2, 0), 1, aPr, tT, b16, f32), c, f1, f2);
        // SpecV4: K = 384 at width 64 requires at least two rows and 64 output channels.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 128, 2, 64, 64, Size(3, 1), _1, _1, Size(1, 0), Size(1, 0), 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 128, 1, 64, 64, Size(3, 1), _1, _1, Size(1, 0), Size(1, 0), 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 128, 2, 64, 63, Size(3, 1), _1, _1, Size(1, 0), Size(1, 0), 1, aRe, tT, b16, b16), c, f1, f2);
        // SpecV4: K = 576 with an FP32 tail for a single image and for two short rows.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 63, 5, 32, 96, _3, _1, _1, _1, _1, 1, aGe, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 191, 2, 32, 96, Size(3, 1), _1, _1, Size(1, 0), Size(1, 0), 1, aHs, tT, f32, b16), c, f1, f2);
        // SpecV4: single images with extra SpecV5 positions, equal work, and weights above 1.5 MiB.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 95, 7, 16, 65, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 6, 32, 97, _5, _1, _1, _2, _2, 1, aGe, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 5, 16, 32, _7, _1, _1, _3, _3, 1, aSw, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 96, 8, 14, 96, _3, _1, _1, Size(2, 1), Size(2, 1), 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 4, 32, 128, _7, _1, _1, _3, _3, 1, aRe, tT, b16, f32), c, f1, f2);
        // SpecV4: PReLU and GELU with full output blocks and tails of 16, 17 and 1 channels.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 64, 7, 15, 48, _5, _1, _1, _2, _2, 1, aPr, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 96, 7, 32, 81, _3, _1, _1, _1, _1, 1, aPr, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 96, 7, 32, 96, _3, _1, _1, _1, _1, 1, aGe, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 128, 3, 64, 97, Size(3, 1), _1, _1, Size(1, 0), Size(1, 0), 1, aGe, tT, f32, b16), c, f1, f2);
        // SpecV4: odd row pairs, partial tiles and a channel tail after two complete blocks.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 63, 7, 15, 47, _5, _1, _1, _2, _2, 1, aMi, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 96, 9, 31, 95, _7, _1, _1, _3, _3, 1, aHs, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 256, 4, 49, 79, Size(1, 3), _1, _1, Size(0, 1), Size(0, 1), 1, aPr, tT, b16, f32), c, f1, f2);
        // SpecV5: shared padding, dilated and rectangular kernels, and a single spatial tile above L2.
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 5, 5, 96, _3, _1, _1, _2, _2, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 65, 7, 9, 97, _5, _1, _1, _1, _3, 1, aPr, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 8, 8, 64, _7, _1, _1, _3, _3, 1, aRe, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 95, 8, 15, 96, _3, Size(2, 3), _1, Size(2, 3), Size(2, 3), 1, aPr, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 1, 32, 64, Size(9, 1), _1, _1, Size(4, 0), Size(4, 0), 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 2, 15, 512, _3, _1, _1, _1, _1, 1, aRe, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 4, 4, 64, _3, _1, _1, _1, _1, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 384, 8, 17, 95, _3, _1, _1, _1, _1, 1, aPr, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(2, 128, 8, 16, 128, _3, _1, _1, _1, _1, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 96, 16, 16, 96, _3, _1, _1, _0, _0, 1, aGe, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 95, 17, 33, 129, _3, _1, _1, _1, _1, 1, aPr, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 257, 13, 19, 257, _3, _1, _1, _1, _1, 1, aPr, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 511, 16, 16, 512, _3, _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 255, 16, 16, 256, _3, _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 4200, 9, 15, 300, _1, _1, _1, _0, _0, 1, aId, tF, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 300, 9, 15, 1200, _1, _1, _1, _0, _0, 1, aId, tF, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 127, 16, 16, 128, _3, _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 512, 16, 16, 511, _3, _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 16, 16, 145, _3, _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 16, 16, 136, _3, _1, _1, _0, _0, 1, aRe, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 16, 16, 145, _3, _1, _1, _0, _0, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 512, 32, 32, 1024, _1, _1, _1, _0, _0, 1, aId, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 130, 64, 16, Size(1, 15), _1, _1, Size(0, 7), Size(0, 7), 1, aId, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 130, 64, 16, Size(1, 15), _1, _1, Size(0, 7), Size(0, 7), 1, aId, tT, b16, f32), c, f1, f2);
        //result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 512, 32, 32, 512, _3, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        //result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 32, 32, 256, _3, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        //result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 32, 32, 128, _3, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 32, 32, 128, _7, _1, _1, _3, _3, 128, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 32, 32, 128, _7, _1, _1, _3, _3, 128, aPr, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 32, 32, 128, _5, _1, _1, _2, _2, 128, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 32, 32, 128, _5, _1, _1, _2, _2, 128, aPr, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 32, 32, 128, _3, _1, _1, _1, _1, 128, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 32, 32, 128, _3, _1, _1, _1, _1, 128, aPr, tT, f32, f32), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 27, 27, 384, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 384, 13, 13, 1152, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 448, 6, 6, 2048, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 80, 4, 10, 32, _3, _1, _1, _1, _1, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 112, 4, 10, 32, _3, _1, _1, _1, _1, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 112, 24, 24, 112, _3, _1, _1, _1, _1, 1, aPr, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 999, 6, 6, 999, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 125, 116, 116, 125, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 321, 321, 16, _2, _1, _1, _0, _0, 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 16, 320, 320, 32, _2, _1, _1, _0, _1, 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 112, 24, 24, 112, Size(1, 3), _1, _1, Size(0, 1), Size(0, 1), 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 112, 24, 24, 112, Size(3, 1), _1, _1, Size(1, 0), Size(1, 0), 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 112, 24, 24, 112, _3, _1, _1, _0, _0, 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 112, 24, 24, 112, _3, _1, _1, _1, _1, 1, aId, tT, b16, f32), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 56, 96, 96, 56, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 16, 16, 128, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 16, 16, 256, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 16, 16, 256, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 16, 16, 128, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 64, 48, 64, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 64, 64, 64, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 56, 64, 64, 64, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 64, 64, 56, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 3, 300, 300, 64, _7, _1, _2, _3, _3, 1, aRe, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 3, 300, 300, 64, _7, _1, _2, _3, _3, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 512, 10, 10, 512, _3, _1, _1, _1, _1, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 19, 19, 256, _3, _1, _1, _1, _1, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 38, 38, 128, _3, _1, _1, _1, _1, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 75, 75, 64, _3, _1, _1, _1, _1, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 576, 75, 75, 64, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 512, 512, 64, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 256, 256, 128, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 128, 128, 256, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 512, 64, 64, 512, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 1024, 32, 32, 1024, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 2048, 16, 16, 2048, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 513, 511, 64, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 257, 255, 128, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 129, 127, 256, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 512, 65, 63, 512, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 1024, 33, 31, 1024, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 2048, 17, 15, 2048, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 384, 32, 32, 768, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 512, 32, 32, 512, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 768, 32, 32, 384, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 1024, 32, 32, 256, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 32, 32, 256, _3, _1, _1, _1, _1, 1, aRe, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 99, 31, 33, 128, _1, _1, _1, _0, _0, 1, aId, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 32, 32, 127, _3, _1, _1, _1, _1, 1, aPr, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 16, 16, 256, Size(3, 4), _1, _1, _1, Size(1, 2), 1, aRe, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 48, 24, 24, 64, _3, _1, _1, _1, _1, 1, aRe, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 1255, 16, 16, 128, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 512, 6, 6, 512, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 512, 6, 6, 128, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 256, 12, 12, 256, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 24, 24, 112, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 32, 32, 128, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 16, 16, 128, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 24, 24, 64, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 48, 48, 32, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 56, 96, 96, 56, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 56, 48, 48, 56, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 112, 24, 24, 112, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 224, 12, 12, 224, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 224, 12, 12, 448, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 448, 6, 6, 448, _3, _1, _1, _1, _1, 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 255, 17, 17, 127, _3, _1, _1, _1, _1, 1, aId, tT, f32, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 16, 16, 64, _5, _1, _1, _2, _2, 1, aRe, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 99, 15, 15, 48, _3, _1, _1, _1, _1, 1, aPr, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 20, 20, 96, _3, _1, _1, _1, _1, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 80, 18, 18, 160, _3, _1, _1, _1, _1, 1, aId, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 192, 14, 14, 192, _5, _1, _1, _2, _2, 1, aPr, tT, b16, f32), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 57, 57, 64, Size(1, 7), _1, _1, Size(0, 3), Size(0, 3), 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 57, 57, 64, Size(7, 1), _1, _1, Size(3, 0), Size(3, 0), 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 13, 13, 160, Size(1, 7), _1, _1, Size(0, 3), Size(0, 3), 1, aPr, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 160, 13, 13, 192, Size(7, 1), _1, _1, Size(3, 0), Size(3, 0), 1, aPr, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 224, 12, 12, 448, _1, _1, _2, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 56, 96, 96, 56, _3, _1, _2, _1, _1, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 56, 48, 48, 112, _1, _1, _2, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 112, 48, 48, 112, _3, _1, _2, _1, _1, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 112, 24, 24, 224, _1, _1, _2, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 224, 24, 24, 224, _3, _1, _2, _1, _1, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 448, 12, 12, 448, _3, _1, _2, _1, _1, 1, aId, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 54, 54, 32, _3, _1, _2, _1, _1, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 32, 416, 416, 64, _3, _1, _2, _1, _1, 1, aRe, tT, f32, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 64, 208, 208, 128, _3, _1, _2, _1, _1, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 1152, 52, 52, 256, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 104, 104, 256, _3, _1, _2, _1, _1, 1, aId, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 96, 5, 5, 33, _1, _1, _1, _0, _0, 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 192, 40, 40, 48, _1, _1, _1, _0, _0, 1, aId, tT, f32, f32), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 832, 7, 7, 384, _1, _1, _1, _0, _0, 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 1024, 13, 13, 18, _1, _1, _1, _0, _0, 1, aId, tT, b16, f32), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 144, 56, 56, 48, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(10, 128, 5, 5, 128, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(5, 128, 32, 32, 128, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
#endif
#if 0
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 2048, 100, 100, 2048, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 2048, 5, 5, 2048, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 2048, 16, 16, 2048, _1, _1, _1, _0, _0, 1, aId, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 128, 128, 128, _1, _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 127, 129, 128, _1, _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 128, 64, 64, 128, _1, _1, _1, _0, _0, 1, aRe, tT, b16, b16), c, f1, f2);
#endif
#else
        result = result && SynetConvolution16bForwardAutoTest(eps, Param(1, 16, 64, 64, 32, _2, _1, _1, _0, _1, 1, aId, tT, b16, f32), c, f1, f2);
#endif

        return result;
    }

    bool SynetConvolution16bForwardAutoTest(const Options & options)
    {
        const float EPS = 0.001f;
        bool result = true;

        if(TestBase(options))
            result = result && SynetConvolution16bForwardAutoTest(EPS, FUNC_C(Simd::Base::SynetConvolution16bInit), FUNC_C(SimdSynetConvolution16bInit));

#ifdef SIMD_SSE41_ENABLE
        if (Simd::Sse41::Enable && TestSse41(options))
            result = result && SynetConvolution16bForwardAutoTest(EPS, FUNC_C(Simd::Sse41::SynetConvolution16bInit), FUNC_C(SimdSynetConvolution16bInit));
#endif 

#ifdef SIMD_AVX2_ENABLE
        if (Simd::Avx2::Enable && TestAvx2(options))
            result = result && SynetConvolution16bForwardAutoTest(EPS, FUNC_C(Simd::Avx2::SynetConvolution16bInit), FUNC_C(SimdSynetConvolution16bInit));
#endif

#ifdef SIMD_AVX512BW_ENABLE
        if (Simd::Avx512bw::Enable && TestAvx512bw(options))
            result = result && SynetConvolution16bForwardAutoTest(EPS, FUNC_C(Simd::Avx512bw::SynetConvolution16bInit), FUNC_C(SimdSynetConvolution16bInit));
#endif

#ifdef SIMD_AVX512BF16_ENABLE
        if (Simd::Avx512bf16::Enable && TestAvx512bf16(options))
            result = result && SynetConvolution16bForwardAutoTest(EPS, FUNC_C(Simd::Avx512bf16::SynetConvolution16bInit), FUNC_C(SimdSynetConvolution16bInit));
#endif

#if (defined(SIMD_AMXBF16_ENABLE) || (defined(SIMD_AVX512BW_ENABLE) && defined(SIMD_AMX_EMULATE)))
        if (Simd::AmxBf16::Enable && TestAmxBf16(options))
            result = result && SynetConvolution16bForwardAutoTest(EPS, FUNC_C(Simd::AmxBf16::SynetConvolution16bInit), FUNC_C(SimdSynetConvolution16bInit));
#endif

#ifdef SIMD_NEON_ENABLE
        if (Simd::Neon::Enable && TestNeon(options))
            result = result && SynetConvolution16bForwardAutoTest(EPS, FUNC_C(Simd::Neon::SynetConvolution16bInit), FUNC_C(SimdSynetConvolution16bInit));
#endif

#ifdef SIMD_SVE2_ENABLE
        if (Simd::Sve2::Enable && TestSve2(options))
            result = result && SynetConvolution16bForwardAutoTest(EPS, FUNC_C(Simd::Sve2::SynetConvolution16bInit), FUNC_C(SimdSynetConvolution16bInit));
#endif

        return result;
    }
#endif
}
