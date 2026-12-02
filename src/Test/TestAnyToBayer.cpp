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
#include "Test/TestString.h"
#include "Test/TestRandom.h"
#include "Test/TestOptions.h"

namespace Test
{
    namespace
    {
        struct Func
        {
            typedef void(*FuncPtr)(const uint8_t * src, size_t width, size_t height, size_t srcStride, uint8_t * bayer, size_t bayerStride, SimdPixelFormatType bayerFormat);
            FuncPtr func;
            String description;

            Func(const FuncPtr & f, const String & d) : func(f), description(d) {}

            void Call(const View & src, View & dst) const
            {
                TEST_PERFORMANCE_TEST(description);
                func(src.data, src.width, src.height, src.stride, dst.data, dst.stride, (SimdPixelFormatType)dst.format);
            }
        };
    }

#define FUNC(func) Func(func, #func)

    bool AnyToBayerAutoTest(int width, int height, View::Format srcType, View::Format dstType, const Func & f1, const Func & f2)
    {
        bool result = true;

        TEST_LOG_SS(Info, "Test " << f1.description << " & " << f2.description << " for size [" << width << "," << height << "] of " << FormatDescription(dstType) << ".");

        View src(width, height, srcType, NULL, TEST_ALIGN(width));
        FillRandom(src);

        View dst1(width, height, dstType, NULL, TEST_ALIGN(width));
        View dst2(width, height, dstType, NULL, TEST_ALIGN(width));

        TEST_EXECUTE_AT_LEAST_MIN_TIME(f1.Call(src, dst1));

        TEST_EXECUTE_AT_LEAST_MIN_TIME(f2.Call(src, dst2));

        result = result && Compare(dst1, dst2, 0, true, 64);

        return result;
    }

    bool AnyToBayerAutoTest(View::Format srcType, const Func & f1, const Func & f2)
    {
        bool result = true;

        for (View::Format dstType = View::BayerGrbg; dstType <= View::BayerBggr; dstType = View::Format(dstType + 1))
        {
            result = result && AnyToBayerAutoTest(W, H, srcType, dstType, f1, f2);
            result = result && AnyToBayerAutoTest(W + E, H - E, srcType, dstType, f1, f2);
        }

        return result;
    }

    bool ToMipiBayerAutoTest(bool alpha)
    {
        const size_t height = 4;
        const uint8_t guard = 0xA5;
        const struct { SimdMipiRawDepth depth; size_t groupPixels, groupBytes; } layouts[] =
        {
            { SimdMipiRaw10, 4, 5 }, { SimdMipiRaw12, 2, 3 }, { SimdMipiRaw14, 4, 7 }, { SimdMipiRaw20, 2, 5 }
        };
        for (const auto & layout : layouts)
        for (size_t width : { 32 - layout.groupPixels, size_t(32), size_t(64), 64 + layout.groupPixels })
        {
            const SimdMipiRawDepth depth = layout.depth;
            const size_t groupPixels = layout.groupPixels, groupBytes = layout.groupBytes;
            const size_t stride = width / groupPixels * groupBytes;
            const size_t pixelSize = alpha ? 4 : 3;
            View src(width, height, View::Bgr24);
            View bgr(width, height, alpha ? View::Bgra32 : View::Bgr24);
            View rgb(width + 1, height, alpha ? View::Rgba32 : View::Rgb24);
            FillRandom(src);
            FillRandom(bgr);
            FillRandom(rgb);
            for (size_t y = 0; y < height; ++y)
            for (size_t x = 0; x < width; ++x)
            for (size_t c = 0; c < 3; ++c)
            {
                uint8_t value = src.data[y * src.stride + 3 * x + c];
                bgr.data[y * bgr.stride + pixelSize * x + c] = value;
                rgb.data[y * rgb.stride + pixelSize * (x + 1) + 2 - c] = value;
            }
            for (View::Format format = View::BayerGrbg; format <= View::BayerBggr; format = View::Format(format + 1))
            {
                View raw8(width, height, format);
                if (alpha)
                    Simd::Base::BgraToBayer(bgr.data, width, height, bgr.stride, raw8.data, raw8.stride, SimdPixelFormatType(format));
                else
                    Simd::Base::BgrToBayer(src.data, width, height, src.stride, raw8.data, raw8.stride, SimdPixelFormatType(format));
                std::vector<uint8_t> expected(1 + stride * height + 32, guard), actual = expected;
                for (size_t row = 0; row < height; ++row)
                {
                    uint8_t * dst = expected.data() + 1 + row * stride;
                    for (size_t byte = 0; byte < stride; ++byte)
                        dst[byte] = 0;
                    for (size_t pixel = 0; pixel < width; ++pixel)
                    {
                        const size_t sampleOffset = pixel % groupPixels * (depth == SimdMipiRaw20 ? 2 : 1);
                        dst[pixel / groupPixels * groupBytes + sampleOffset] = raw8.data[row * raw8.stride + pixel];
                    }
                }
                for (SimdRgbOrderType order : { SimdBgr, SimdRgb })
                {
                    const View & input = order == SimdBgr ? bgr : rgb;
                    const uint8_t * data = input.data + (order == SimdRgb ? pixelSize : 0);
                    std::fill(actual.begin(), actual.end(), guard);
                    if (alpha)
                        SimdBgraToMipiBayer(data, width, height, input.stride, actual.data() + 1, SimdPixelFormatType(format), depth, order);
                    else
                        SimdBgrToMipiBayer(data, width, height, input.stride, actual.data() + 1, SimdPixelFormatType(format), depth, order);
                    if (actual != expected)
                    {
                        TEST_LOG_SS(Error, "Packed RAW" << depth << " mismatch for " << FormatDescription(format)
                            << " with " << FormatDescription(input.format) << " input at width " << width << ".");
                        return false;
                    }
                }
            }
        }
        return true;
    }

    bool BgrToBayerAutoTest(const Options & options)
    {
        bool result = true;

        if (TestBase(options))
            result = result && ToMipiBayerAutoTest(false) && AnyToBayerAutoTest(View::Bgr24, FUNC(Simd::Base::BgrToBayer), FUNC(SimdBgrToBayer));

#ifdef SIMD_SSE41_ENABLE
        if (Simd::Sse41::Enable && TestSse41(options) && W >= Simd::Sse41::A)
            result = result && AnyToBayerAutoTest(View::Bgr24, FUNC(Simd::Sse41::BgrToBayer), FUNC(SimdBgrToBayer));
#endif 

#ifdef SIMD_AVX2_ENABLE
        if (Simd::Avx2::Enable && TestAvx2(options) && W >= Simd::Avx2::A)
            result = result && AnyToBayerAutoTest(View::Bgr24, FUNC(Simd::Avx2::BgrToBayer), FUNC(SimdBgrToBayer));
#endif

#ifdef SIMD_AVX512BW_ENABLE
        if (Simd::Avx512bw::Enable && TestAvx512bw(options))
            result = result && AnyToBayerAutoTest(View::Bgr24, FUNC(Simd::Avx512bw::BgrToBayer), FUNC(SimdBgrToBayer));
#endif 

#ifdef SIMD_SVE2_ENABLE
        if (Simd::Sve2::Enable && TestSve2(options))
            result = result && AnyToBayerAutoTest(View::Bgr24, FUNC(Simd::Sve2::BgrToBayer), FUNC(SimdBgrToBayer));
#endif

#ifdef SIMD_NEON_ENABLE
        if (Simd::Neon::Enable && TestNeon(options) && W >= Simd::Neon::A)
            result = result && AnyToBayerAutoTest(View::Bgr24, FUNC(Simd::Neon::BgrToBayer), FUNC(SimdBgrToBayer));
#endif

        return result;
    }

    bool BgraToBayerAutoTest(const Options & options)
    {
        bool result = true;

        if (TestBase(options))
            result = result && ToMipiBayerAutoTest(true) && AnyToBayerAutoTest(View::Bgra32, FUNC(Simd::Base::BgraToBayer), FUNC(SimdBgraToBayer));

#ifdef SIMD_SSE41_ENABLE
        if (Simd::Sse41::Enable && TestSse41(options) && W >= Simd::Sse41::A)
            result = result && AnyToBayerAutoTest(View::Bgra32, FUNC(Simd::Sse41::BgraToBayer), FUNC(SimdBgraToBayer));
#endif 

#ifdef SIMD_AVX2_ENABLE
        if (Simd::Avx2::Enable && TestAvx2(options) && W >= Simd::Avx2::A)
            result = result && AnyToBayerAutoTest(View::Bgra32, FUNC(Simd::Avx2::BgraToBayer), FUNC(SimdBgraToBayer));
#endif

#ifdef SIMD_AVX512BW_ENABLE
        if (Simd::Avx512bw::Enable && TestAvx512bw(options))
            result = result && AnyToBayerAutoTest(View::Bgra32, FUNC(Simd::Avx512bw::BgraToBayer), FUNC(SimdBgraToBayer));
#endif 

#ifdef SIMD_SVE2_ENABLE
        if (Simd::Sve2::Enable && TestSve2(options))
            result = result && AnyToBayerAutoTest(View::Bgra32, FUNC(Simd::Sve2::BgraToBayer), FUNC(SimdBgraToBayer));
#endif

#ifdef SIMD_NEON_ENABLE
        if (Simd::Neon::Enable && TestNeon(options) && W >= Simd::Neon::A)
            result = result && AnyToBayerAutoTest(View::Bgra32, FUNC(Simd::Neon::BgraToBayer), FUNC(SimdBgraToBayer));
#endif

        return result;
    }
}
