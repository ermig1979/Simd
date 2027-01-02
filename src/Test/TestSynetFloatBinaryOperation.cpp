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

#include "Simd/SimdSynetFloatBinaryOperation.h"
#include "Simd/SimdShape.h"
#include "Simd/SimdBFloat16.h"
#include "Simd/SimdFloat16.h"

namespace Test
{
#if defined(SIMD_SYNET_ENABLE)
    static String OpName(SimdSynetFloatBinaryOperationType op)
    {
        switch (op)
        {
        case SimdSynetFloatBinaryOperationAdd: return "Add";
        case SimdSynetFloatBinaryOperationMul: return "Mul";
        case SimdSynetFloatBinaryOperationSub: return "Sub";
        case SimdSynetFloatBinaryOperationDiv: return "Div";
        default: return "?";
        }
    }

    namespace
    {
        struct FuncFBO
        {
            typedef void* (*FuncPtr)(SimdSynetFloatBinaryOperationType operation, const size_t* aShape, size_t aCount, SimdTensorDataType aType,
                const size_t* bShape, size_t bCount, SimdTensorDataType bType, SimdTensorDataType dstType);

            FuncPtr func;
            String desc;

            FuncFBO(const FuncPtr& f, const String& d) : func(f), desc(d) {}

            void Update(SimdSynetFloatBinaryOperationType op, const Shape& as, SimdTensorDataType at, const Shape& bs, SimdTensorDataType bt, SimdTensorDataType dt)
            {
                desc = desc + "[" + ToString(as) + "-" + ToString(bs) + "-" + OpName(op) + "-" + ToChar(at) + ToChar(bt) + ToChar(dt) + "]";
            }

            void Call(void* context, const uint8_t* A, const uint8_t* B, uint8_t* dst) const
            {
                TEST_PERFORMANCE_TEST(desc);
                ::SimdSynetFloatBinaryOperationForward(context, A, B, dst);
            }
        };
    }

#define FUNC_FBO(function) FuncFBO(function, #function)

    static void FloatTo(SimdTensorDataType type, const Tensor32f& src, Tensor16u& dst)
    {
        if (type == SimdTensorData16b)
            SimdFloat32ToBFloat16(src.Data(), src.Size(), dst.Data());
        else if (type == SimdTensorData16f)
            SimdFloat32ToFloat16(src.Data(), src.Size(), dst.Data());
    }

    static void ToFloat(SimdTensorDataType type, const Tensor16u& src, Tensor32f& dst)
    {
        if (type == SimdTensorData16b)
            SimdBFloat16ToFloat32(src.Data(), src.Size(), dst.Data());
        else if (type == SimdTensorData16f)
            SimdFloat16ToFloat32(src.Data(), src.Size(), dst.Data());
    }

    bool SynetFloatBinaryOperationAutoTest(SimdSynetFloatBinaryOperationType op, const Shape& aShape, SimdTensorDataType aType, const Shape& bShape, SimdTensorDataType bType, SimdTensorDataType dstType, FuncFBO f1, FuncFBO f2)
    {
        bool result = true;

        f1.Update(op, aShape, aType, bShape, bType, dstType);
        f2.Update(op, aShape, aType, bShape, bType, dstType);

        TEST_LOG_SS(Info, "Test " << f1.desc << " & " << f2.desc);

        Shape dstShape = OutputShape(aShape, bShape);
        Tensor32f Af(aShape), Bf(bShape), dst1f(dstShape), dst2f(dstShape);
        Tensor16u Ab(aShape), Bb(bShape), dst1b(dstShape), dst2b(dstShape);

        FillRandom(Af, -1.5f, 1.5f);
        FillRandom(Bf, 0.5f, 2.0f);
        for (size_t i = 0; i < Bf.Size(); i += 2)
            Bf.Data()[i] = -Bf.Data()[i];

        FloatTo(aType, Af, Ab);
        FloatTo(bType, Bf, Bb);

        Fill(dst1f, 123.0f);
        Fill(dst2f, 231.0f);
        Fill(dst1b.Data(), dst1b.Size(), uint16_t(1));
        Fill(dst2b.Data(), dst2b.Size(), uint16_t(2));

        const uint8_t* A = aType == SimdTensorData32f ? (uint8_t*)Af.Data() : (uint8_t*)Ab.Data();
        const uint8_t* B = bType == SimdTensorData32f ? (uint8_t*)Bf.Data() : (uint8_t*)Bb.Data();
        uint8_t* dst1 = dstType == SimdTensorData32f ? (uint8_t*)dst1f.Data() : (uint8_t*)dst1b.Data();
        uint8_t* dst2 = dstType == SimdTensorData32f ? (uint8_t*)dst2f.Data() : (uint8_t*)dst2b.Data();

        void* context1 = f1.func(op, aShape.data(), aShape.size(), aType, bShape.data(), bShape.size(), bType, dstType);
        void* context2 = f2.func(op, aShape.data(), aShape.size(), aType, bShape.data(), bShape.size(), bType, dstType);

        if (context1 == NULL || context2 == NULL)
        {
            if (context1)
                ::SimdRelease(context1);
            if (context2)
                ::SimdRelease(context2);
            TEST_LOG_SS(Error, "Can't create " << f1.desc << " or " << f2.desc << ".");
            return false;
        }

        TEST_ALIGN(SIMD_ALIGN);

        TEST_EXECUTE_AT_LEAST_MIN_TIME(f1.Call(context1, A, B, dst1));

        TEST_EXECUTE_AT_LEAST_MIN_TIME(f2.Call(context2, A, B, dst2));

        ::SimdRelease(context1);
        ::SimdRelease(context2);

        ToFloat(dstType, dst1b, dst1f);
        ToFloat(dstType, dst2b, dst2f);

        result = result && Compare(dst1f, dst2f, EPS, true, 64, DifferenceBoth);

        return result;
    }

    static bool ExpectNull(const String& name, FuncFBO f, SimdSynetFloatBinaryOperationType op, const Shape& aShape, SimdTensorDataType aType, const Shape& bShape, SimdTensorDataType bType, SimdTensorDataType dstType)
    {
        f.Update(op, aShape, aType, bShape, bType, dstType);
        void* context = f.func(op, aShape.data(), aShape.size(), aType, bShape.data(), bShape.size(), bType, dstType);
        if (context)
        {
            ::SimdRelease(context);
            TEST_LOG_SS(Error, "Context must be NULL for " << name << " in test " << f.desc << ".");
            return false;
        }
        return true;
    }

    bool SynetFloatBinaryOperationAutoTest(const FuncFBO& f1, const FuncFBO& f2)
    {
        bool result = true;

        const SimdTensorDataType f32 = SimdTensorData32f, b16 = SimdTensorData16b, h16 = SimdTensorData16f;
        const SimdSynetFloatBinaryOperationType add = SimdSynetFloatBinaryOperationAdd;
        const SimdSynetFloatBinaryOperationType mul = SimdSynetFloatBinaryOperationMul;
        const SimdSynetFloatBinaryOperationType sub = SimdSynetFloatBinaryOperationSub;
        const SimdSynetFloatBinaryOperationType div = SimdSynetFloatBinaryOperationDiv;
        const SimdSynetFloatBinaryOperationType ops[4] = { add, mul, sub, div };
        const SimdTensorDataType types[3] = { f32, b16, h16 };

        result = result && ExpectNull("incompatible", f1, add, Shp(2, 3), f32, Shp(4), f32, b16);
        result = result && ExpectNull("bad-type", f1, add, Shp(2), SimdTensorData32i, Shp(2), f32, f32);
        result = result && ExpectNull("bad-op", f1, (SimdSynetFloatBinaryOperationType)100, Shp(2), f32, Shp(2), b16, f32);
        result = result && ExpectNull("empty-shape", f1, add, Shp(), f32, Shp(2), f32, f32);
        result = result && ExpectNull("null-size", f1, add, Shp(0, 1, 2, 3, 4), f32, Shp(0, 1, 2, 3, 4), f32, f32);


        result = result && SynetFloatBinaryOperationAutoTest(add, Shp(1), f32, Shp(11, 333, 222), f32, f32, f1, f2);
        result = result && SynetFloatBinaryOperationAutoTest(mul, Shp(5, 6, 7, 8, 9, 10), b16, Shp(5, 6, 7, 8, 9, 10), f32, h16, f1, f2);
        result = result && SynetFloatBinaryOperationAutoTest(sub, Shp(9, 99, 1), h16, Shp(9, 99, 66), b16, h16, f1, f2);
        result = result && SynetFloatBinaryOperationAutoTest(div, Shp(1, 7, 88, 99), h16, Shp(6, 1, 88, 1), b16, b16, f1, f2);
        result = result && SynetFloatBinaryOperationAutoTest(add, Shp(1, 5, 1, 7, 88, 33), b16, Shp(4, 5, 6, 1, 88, 1), h16, f32, f1, f2);
        result = result && SynetFloatBinaryOperationAutoTest(mul, Shp(33, 88, 99), h16, Shp(33, 1, 99), h16, h16, f1, f2);
        result = result && SynetFloatBinaryOperationAutoTest(add, Shp(100), h16, Shp(100), h16, h16, f1, f2);
        result = result && SynetFloatBinaryOperationAutoTest(sub, Shp(1), h16, Shp(3, 70), h16, h16, f1, f2);
        result = result && SynetFloatBinaryOperationAutoTest(div, Shp(8, 100), h16, Shp(8, 1), h16, h16, f1, f2);

        return result;
    }

    bool SynetFloatBinaryOperationAutoTest(const Options & options)
    {
        bool result = true;

        if (TestBase(options))
            result = result && SynetFloatBinaryOperationAutoTest(FUNC_FBO(Simd::Base::SynetFloatBinaryOperationInit), FUNC_FBO(SimdSynetFloatBinaryOperationInit));

#ifdef SIMD_SSE41_ENABLE
        if (Simd::Sse41::Enable && TestSse41(options))
            result = result && SynetFloatBinaryOperationAutoTest(FUNC_FBO(Simd::Sse41::SynetFloatBinaryOperationInit), FUNC_FBO(SimdSynetFloatBinaryOperationInit));
#endif

#ifdef SIMD_AVX2_ENABLE
        if (Simd::Avx2::Enable && TestAvx2(options))
            result = result && SynetFloatBinaryOperationAutoTest(FUNC_FBO(Simd::Avx2::SynetFloatBinaryOperationInit), FUNC_FBO(SimdSynetFloatBinaryOperationInit));
#endif

#ifdef SIMD_AVX512BW_ENABLE
        if (Simd::Avx512bw::Enable && TestAvx512bw(options))
            result = result && SynetFloatBinaryOperationAutoTest(FUNC_FBO(Simd::Avx512bw::SynetFloatBinaryOperationInit), FUNC_FBO(SimdSynetFloatBinaryOperationInit));
#endif

#if defined(SIMD_AMXBF16_ENABLE) || (defined(SIMD_AVX512BW_ENABLE) && defined(SIMD_AMX_EMULATE))
        if (Simd::AmxBf16::Enable && TestAmxBf16(options))
            result = result && SynetFloatBinaryOperationAutoTest(FUNC_FBO(Simd::AmxBf16::SynetFloatBinaryOperationInit), FUNC_FBO(SimdSynetFloatBinaryOperationInit));
#endif

#ifdef SIMD_SVE2_ENABLE
        if (Simd::Sve2::Enable && TestSve2(options))
            result = result && SynetFloatBinaryOperationAutoTest(FUNC_FBO(Simd::Sve2::SynetFloatBinaryOperationInit), FUNC_FBO(SimdSynetFloatBinaryOperationInit));
#endif

#ifdef SIMD_NEON_ENABLE
        if (Simd::Neon::Enable && TestNeon(options))
            result = result && SynetFloatBinaryOperationAutoTest(FUNC_FBO(Simd::Neon::SynetFloatBinaryOperationInit), FUNC_FBO(SimdSynetFloatBinaryOperationInit));
#endif

        return result;
    }
#endif
}
