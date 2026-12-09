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
#include "Test/TestString.h"
#include "Test/TestRandom.h"
#include "Test/TestOptions.h"

#include "Simd/SimdSynetFloatScale.h"
#include "Simd/SimdSynet.h"
#include "Simd/SimdSve2.h"

namespace Test
{
#if defined(SIMD_SYNET_ENABLE)
    namespace
    {
        struct FuncScLF
        {
            typedef void(*FuncPtr)(const float* src, const float* scale, const float* bias, size_t channels, size_t height, size_t width, float* dst, SimdTensorFormatType format, SimdSynetCompatibilityType compatibility);

            FuncPtr func;
            String desc;

            FuncScLF(const FuncPtr & f, const String & d) : func(f), desc(d) {}

            void Update(SimdTensorFormatType format, int bias, int comp)
            {
                desc = desc + "[" + ToString(format) + "-" + ToString(bias) + "-" + ToString(comp) + "]";
            }

            void Call(const Tensor32f & src, const Tensor32f & scale, const Tensor32f & bias, size_t channels, size_t height, size_t width, SimdTensorFormatType format, int comp, Tensor32f & dst) const
            {
                TEST_PERFORMANCE_TEST(desc);
                func(src.Data(), scale.Data(), bias.Data(), channels, height, width, dst.Data(), format, (SimdSynetCompatibilityType)comp);
            }
        };
    }

#define FUNC_SCLF(function) FuncScLF(function, #function)

    bool SynetScaleLayerForwardAutoTest(size_t channels, size_t height, size_t width, SimdTensorFormatType format, int hasBias, int comp, FuncScLF f1, FuncScLF f2)
    {
        bool result = true;

        f1.Update(format, hasBias, comp);
        f2.Update(format, hasBias, comp);

        TEST_LOG_SS(Info, "Test " << f1.desc << " & " << f2.desc << " [" << channels << ", " << height << ", " << width << "].");

        Tensor32f src(ToShape(channels, height, width, format));
        Tensor32f scale(ToShape(channels, format));
        Tensor32f bias;
        Tensor32f dst1(ToShape(channels, height, width, format));
        Tensor32f dst2(ToShape(channels, height, width, format));

        FillRandom(src.Data(), src.Size(), -10.0, 10.0);
        FillRandom(scale.Data(), scale.Size(), -10.0, 10.0);
        if (hasBias)
        {
            bias.Reshape(ToShape(channels, format));
            FillRandom(bias.Data(), bias.Size(), -10.0, 10.0);
        }
        TEST_ALIGN(SIMD_ALIGN);

        TEST_EXECUTE_AT_LEAST_MIN_TIME(f1.Call(src, scale, bias, channels, height, width, format, comp, dst1));

        TEST_EXECUTE_AT_LEAST_MIN_TIME(f2.Call(src, scale, bias, channels, height, width, format, comp, dst2));

        result = result && Compare(dst1, dst2, EPS, true, 32, DifferenceBoth);

        return result;
    }

    bool SynetScaleLayerForwardAutoTest(const FuncScLF & f1, const FuncScLF & f2)
    {
        bool result = true;

        result = result && SynetScaleLayerForwardAutoTest(32, 9, 11, SimdTensorFormatNchw, 1, 0, f1, f2);

        for (SimdTensorFormatType format = SimdTensorFormatNchw; format <= SimdTensorFormatNhwc && result; format = (SimdTensorFormatType)((int)format + 1))
        {
            for (int hasBias = 0; hasBias <= 1; ++hasBias)
            {
                for (int comp = 0; comp <= 2; ++comp)
                {
                    result = result && SynetScaleLayerForwardAutoTest(C, (int)sqrt(H), (int)sqrt(W), format, hasBias, comp, f1, f2);
                    result = result && SynetScaleLayerForwardAutoTest(C - O, (int)sqrt(H) + O/2, (int)sqrt(W) + O/2, format, hasBias, comp, f1, f2);
                }
            }
        } 

        //result = result && SynetScaleLayerForwardAutoTest(3, W*W, SimdTensorFormatNhwc, true, f1, f2);

        return result;
    }

    bool SynetScaleLayerForwardAutoTest(const Options & options)
    {
        bool result = true;

        if (TestBase(options))
            result = result && SynetScaleLayerForwardAutoTest(FUNC_SCLF(Simd::Base::SynetScaleLayerForward), FUNC_SCLF(SimdSynetScaleLayerForward));

#ifdef SIMD_SSE41_ENABLE
        if (Simd::Sse41::Enable && TestSse41(options))
            result = result && SynetScaleLayerForwardAutoTest(FUNC_SCLF(Simd::Sse41::SynetScaleLayerForward), FUNC_SCLF(SimdSynetScaleLayerForward));
#endif 

#ifdef SIMD_AVX2_ENABLE
        if (Simd::Avx2::Enable && TestAvx2(options))
            result = result && SynetScaleLayerForwardAutoTest(FUNC_SCLF(Simd::Avx2::SynetScaleLayerForward), FUNC_SCLF(SimdSynetScaleLayerForward));
#endif

#ifdef SIMD_AVX512BW_ENABLE
        if (Simd::Avx512bw::Enable && TestAvx512bw(options))
            result = result && SynetScaleLayerForwardAutoTest(FUNC_SCLF(Simd::Avx512bw::SynetScaleLayerForward), FUNC_SCLF(SimdSynetScaleLayerForward));
#endif

#ifdef SIMD_NEON_ENABLE
        if (Simd::Neon::Enable && TestNeon(options))
            result = result && SynetScaleLayerForwardAutoTest(FUNC_SCLF(Simd::Neon::SynetScaleLayerForward), FUNC_SCLF(SimdSynetScaleLayerForward));
#endif 

#ifdef SIMD_SVE2_ENABLE
        if (Simd::Sve2::Enable && TestSve2(options))
            result = result && SynetScaleLayerForwardAutoTest(FUNC_SCLF(Simd::Sve2::SynetScaleLayerForward), FUNC_SCLF(SimdSynetScaleLayerForward));
#endif

        return result;
    }

    //-------------------------------------------------------------------------------------------------

    namespace
    {
        struct FuncFs
        {
            typedef void* (*FuncPtr)(size_t channels, size_t spatial, SimdTensorDataType srcType, SimdTensorDataType dstType, SimdTensorFormatType format, SimdBool norm, SimdBool bias);

            FuncPtr func;
            String desc;

            FuncFs(const FuncPtr& f, const String& d) : func(f), desc(d) {}

            void Update(size_t c, size_t s, SimdTensorDataType st, SimdTensorDataType dt, SimdTensorFormatType f, SimdBool n, SimdBool b)
            {
                desc = desc + "[" + ToString(c) + "x" + ToString(s) + "-" + ToChar(st) + ToChar(dt) + 
                    (f == SimdTensorFormatNhwc ? "1-" : "0-") + (n ? "1" : "0") + (b ? "1" : "0") + "]";
            }

            void Call(void* context, const uint8_t* src, const float * norm, const float* bias, uint8_t* dst) const
            {
                TEST_PERFORMANCE_TEST(desc);
                ::SimdSynetFloatScaleForward(context, src, norm, bias, dst);
            }
        };
    }

#define FUNC_FS(function) FuncFs(function, #function)

    bool SynetFloatScaleAutoTest(size_t channels, size_t spatial, SimdTensorDataType srcType, SimdTensorDataType dstType, SimdTensorFormatType format, SimdBool norm, SimdBool bias, FuncFs f1, FuncFs f2)
    {
        bool result = true;

        f1.Update(channels, spatial, srcType, dstType, format, norm, bias);
        f2.Update(channels, spatial, srcType, dstType, format, norm, bias);

        TEST_LOG_SS(Info, "Test " << f1.desc << " & " << f2.desc);

        Shape shape = ToShape(channels, spatial, format);
        Tensor32f src32f(shape), dst32f1(shape), dst32f2(shape), norm32f(Shp(channels)), bias32f(Shp(channels));
        Tensor16u src16b(shape), dst16b1(shape), dst16b2(shape);

        srand(0);
        FillRandom(src32f.Data(), src32f.Size(), -1.0, 1.0f);
        FillRandom(norm32f.Data(), norm32f.Size(), -1.0, 1.0f);
        FillRandom(bias32f.Data(), bias32f.Size(), -1.0, 1.0f);

        if (srcType == SimdTensorData16b)
            SimdFloat32ToBFloat16(src32f.Data(), src32f.Size(), src16b.Data());
        else if (srcType == SimdTensorData16f)
            SimdFloat32ToFloat16(src32f.Data(), src32f.Size(), src16b.Data());

        Fill(dst32f1, 1.0f);
        Fill(dst32f2, 2.0f);

        Fill(dst16b1.Data(), dst16b1.Size(), uint16_t(1));
        Fill(dst16b2.Data(), dst16b2.Size(), uint16_t(2));

        const uint8_t* src = srcType == SimdTensorData32f ? (uint8_t*)src32f.Data() : (uint8_t*)src16b.Data();
        const float* pn = norm ? norm32f.Data() : NULL;
        const float* pb = bias ? bias32f.Data() : NULL;
        uint8_t* dst1 = dstType == SimdTensorData32f ? (uint8_t*)dst32f1.Data() : (uint8_t*)dst16b1.Data();
        uint8_t* dst2 = dstType == SimdTensorData32f ? (uint8_t*)dst32f2.Data() : (uint8_t*)dst16b2.Data();

        void* context1 = f1.func(channels, spatial, srcType, dstType, format, norm, bias);
        void* context2 = f2.func(channels, spatial, srcType, dstType, format, norm, bias);

        if (context1 == NULL)
            return true;

        TEST_ALIGN(SIMD_ALIGN);

        TEST_EXECUTE_AT_LEAST_MIN_TIME(f1.Call(context1, src, pn, pb, dst1));

        TEST_EXECUTE_AT_LEAST_MIN_TIME(f2.Call(context2, src, pn, pb, dst2));

        ::SimdRelease(context1);
        ::SimdRelease(context2);

        float eps = EPS;
        if (dstType == SimdTensorData16b)
        {
            eps = eps * 7.8f;
            SimdBFloat16ToFloat32(dst16b1.Data(), dst16b1.Size(), dst32f1.Data());
            SimdBFloat16ToFloat32(dst16b2.Data(), dst16b2.Size(), dst32f2.Data());
        }
        else if (dstType == SimdTensorData16f)
        {
            eps = eps * 4.0f;
            SimdFloat16ToFloat32(dst16b1.Data(), dst16b1.Size(), dst32f1.Data());
            SimdFloat16ToFloat32(dst16b2.Data(), dst16b2.Size(), dst32f2.Data());
        }
        result = result && Compare(dst32f1, dst32f2, eps, true, 64, DifferenceBoth);

        return result;
    }

    bool SynetFloatScaleAutoTest(const FuncFs& f1, const FuncFs& f2)
    {
        bool result = true;

        const SimdTensorFormatType nchw = SimdTensorFormatNchw, nhwc = SimdTensorFormatNhwc;
        const SimdTensorDataType f32 = SimdTensorData32f, b16 = SimdTensorData16b, h16 = SimdTensorData16f;
        const SimdBool t = SimdTrue, f = SimdFalse;

#if 1
        result = result && SynetFloatScaleAutoTest(16, 28 * 24, b16, b16, nhwc, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(16, 28 * 24, f32, b16, nhwc, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(16, 28 * 24, b16, b16, nchw, t, t, f1, f2);

        result = result && SynetFloatScaleAutoTest(3, 112 * 96, b16, b16, nhwc, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(3, 112 * 96, b16, b16, nchw, t, t, f1, f2);

        result = result && SynetFloatScaleAutoTest(3, 112 * 96, f32, b16, nhwc, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(8, 112 * 96, b16, b16, nhwc, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(8, 56 * 48, b16, b16, nhwc, t, t, f1, f2);

        result = result && SynetFloatScaleAutoTest(3, 111 * 95, f32, b16, nhwc, t, t, f1, f2);

        result = result && SynetFloatScaleAutoTest(3, 112 * 96, f32, b16, nchw, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(8, 112 * 96, b16, b16, nchw, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(8, 56 * 48, b16, b16, nchw, t, t, f1, f2);

        result = result && SynetFloatScaleAutoTest(17, 29 * 23, b16, f32, nhwc, t, f, f1, f2);
        result = result && SynetFloatScaleAutoTest(17, 29 * 23, f32, b16, nhwc, f, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(17, 29 * 23, b16, f32, nchw, t, f, f1, f2);
        result = result && SynetFloatScaleAutoTest(17, 29 * 23, f32, b16, nchw, f, t, f1, f2);

        result = result && SynetFloatScaleAutoTest(16, 28 * 24, h16, h16, nhwc, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(16, 28 * 24, f32, h16, nhwc, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(16, 28 * 24, h16, f32, nhwc, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(16, 28 * 24, h16, b16, nhwc, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(16, 28 * 24, b16, h16, nchw, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(3, 112 * 96, h16, h16, nhwc, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(3, 111 * 95, h16, h16, nhwc, t, f, f1, f2);
        result = result && SynetFloatScaleAutoTest(8, 56 * 48, h16, h16, nhwc, f, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(16, 56 * 48, f32, h16, nchw, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(17, 29 * 23, h16, h16, nhwc, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(17, 29 * 23, h16, f32, nchw, f, t, f1, f2);

#endif

#if 0
        result = result && SynetFloatScaleAutoTest(224, 144, f32, f32, nhwc, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(224, 144, f32, b16, nhwc, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(224, 144, b16, f32, nhwc, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(224, 144, b16, b16, nhwc, t, t, f1, f2);

        result = result && SynetFloatScaleAutoTest(224, 144, f32, f32, nchw, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(224, 144, f32, b16, nchw, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(224, 144, b16, f32, nchw, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(224, 144, b16, b16, nchw, t, t, f1, f2);

        result = result && SynetFloatScaleAutoTest(333, 555, b16, b16, nhwc, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(333, 443, f32, b16, nchw, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(333, 443, b16, b16, nchw, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(333, 443, f32, b16, nhwc, t, t, f1, f2);
        result = result && SynetFloatScaleAutoTest(333, 225, b16, f32, nhwc, t, f, f1, f2);
        result = result && SynetFloatScaleAutoTest(333, 225, b16, f32, nhwc, f, t, f1, f2);
#endif

        return result;
    }

    bool SynetFloatScaleAutoTest(const Options & options)
    {
        bool result = true;

        if (TestBase(options))
            result = result && SynetFloatScaleAutoTest(FUNC_FS(Simd::Base::SynetFloatScaleInit), FUNC_FS(SimdSynetFloatScaleInit));

#ifdef SIMD_SSE41_ENABLE
        if (Simd::Sse41::Enable && TestSse41(options))
            result = result && SynetFloatScaleAutoTest(FUNC_FS(Simd::Sse41::SynetFloatScaleInit), FUNC_FS(SimdSynetFloatScaleInit));
#endif 

#ifdef SIMD_AVX2_ENABLE
        if (Simd::Avx2::Enable && TestAvx2(options))
            result = result && SynetFloatScaleAutoTest(FUNC_FS(Simd::Avx2::SynetFloatScaleInit), FUNC_FS(SimdSynetFloatScaleInit));
#endif 

#ifdef SIMD_AVX512BW_ENABLE
        if (Simd::Avx512bw::Enable && TestAvx512bw(options))
            result = result && SynetFloatScaleAutoTest(FUNC_FS(Simd::Avx512bw::SynetFloatScaleInit), FUNC_FS(SimdSynetFloatScaleInit));
#endif

#if defined(SIMD_AMXBF16_ENABLE) || (defined(SIMD_AVX512BW_ENABLE) && defined(SIMD_AMX_EMULATE))
        if (Simd::AmxBf16::Enable && TestAmxBf16(options))
            result = result && SynetFloatScaleAutoTest(FUNC_FS(Simd::AmxBf16::SynetFloatScaleInit), FUNC_FS(SimdSynetFloatScaleInit));
#endif

#ifdef SIMD_NEON_ENABLE
        if (Simd::Neon::Enable && TestNeon(options))
            result = result && SynetFloatScaleAutoTest(FUNC_FS(Simd::Neon::SynetFloatScaleInit), FUNC_FS(SimdSynetFloatScaleInit));
#endif

#ifdef SIMD_SVE2_ENABLE
        if (Simd::Sve2::Enable && TestSve2(options))
            result = result && SynetFloatScaleAutoTest(FUNC_FS(Simd::Sve2::SynetFloatScaleInit), FUNC_FS(SimdSynetFloatScaleInit));
#endif

        return result;
    }
#endif
}
