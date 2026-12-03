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
            typedef void* (*FuncPtr)(SimdSynetFloatBinaryOperationType op, const size_t* aShape, size_t aCount, SimdTensorDataType aType,
                const size_t* bShape, size_t bCount, SimdTensorDataType bType, SimdTensorDataType dstType, SimdTensorFormatType format);

            FuncPtr func;
            String desc;

            FuncFBO(const FuncPtr& f, const String& d) : func(f), desc(d) {}

            void Update(SimdSynetFloatBinaryOperationType op, const Shape& as, SimdTensorDataType at, const Shape& bs, SimdTensorDataType bt, SimdTensorDataType dt)
            {
                desc = desc + "[" + OpName(op) + "-" + ToString(as) + "," + ToString(bs) + "-" + ToChar(at) + ToChar(bt) + ToChar(dt) + "]";
            }

            void Call(void* context, const uint8_t* A, const uint8_t* B, uint8_t* dst) const
            {
                TEST_PERFORMANCE_TEST(desc);
                ::SimdSynetFloatBinaryOperationForward(context, A, B, dst);
            }
        };
    }

#define FUNC_FBO(function) FuncFBO(function, #function)

    static void PackFbo(SimdTensorDataType type, const Tensor32f& src, Tensor16u& dst)
    {
        if (type == SimdTensorData16b)
            SimdFloat32ToBFloat16(src.Data(), src.Size(), dst.Data());
        else if (type == SimdTensorData16f)
            SimdFloat32ToFloat16(src.Data(), src.Size(), dst.Data());
    }

    static void UnpackFbo(SimdTensorDataType type, const Tensor16u& src, Tensor32f& dst)
    {
        if (type == SimdTensorData16b)
            SimdBFloat16ToFloat32(src.Data(), src.Size(), dst.Data());
        else if (type == SimdTensorData16f)
            SimdFloat16ToFloat32(src.Data(), src.Size(), dst.Data());
    }

    static float LoadFboRef(SimdTensorDataType type, const Tensor32f& f, const Tensor16u& h, size_t i)
    {
        if (type == SimdTensorData16b)
            return Simd::Base::BFloat16ToFloat32(h.Data()[i]);
        if (type == SimdTensorData16f)
            return Simd::Base::Float16ToFloat32(h.Data()[i]);
        return f.Data()[i];
    }

    static float SaveFboRef(SimdTensorDataType type, float value)
    {
        if (type == SimdTensorData16b)
            return Simd::Base::BFloat16ToFloat32(Simd::Base::Float32ToBFloat16(value));
        if (type == SimdTensorData16f)
            return Simd::Base::Float16ToFloat32(Simd::Base::Float32ToFloat16(value));
        return value;
    }

    static float ApplyFboRef(SimdSynetFloatBinaryOperationType op, float a, float b)
    {
        switch (op)
        {
        case SimdSynetFloatBinaryOperationAdd: return a + b;
        case SimdSynetFloatBinaryOperationMul: return a * b;
        case SimdSynetFloatBinaryOperationSub: return a - b;
        case SimdSynetFloatBinaryOperationDiv: return a / b;
        default: return 0.0f;
        }
    }

    static size_t VolumeFbo(const Shape& shape)
    {
        size_t size = 1;
        for (size_t i = 0; i < shape.size(); ++i)
        {
            if (shape[i] == 0)
                return 0;
            size *= shape[i];
        }
        return size;
    }

    static void DecodeFbo(size_t linear, const Shape& shape, Shape& index)
    {
        for (ptrdiff_t i = (ptrdiff_t)shape.size() - 1; i >= 0; --i)
        {
            index[i] = linear % shape[i];
            linear /= shape[i];
        }
    }

    static size_t SrcOffsetFbo(const Shape& src, const Shape& dstIndex)
    {
        if (src.empty())
            return 0;
        size_t shift = dstIndex.size() - src.size();
        size_t offset = 0;
        for (size_t i = 0; i < src.size(); ++i)
        {
            size_t coord = src[i] == 1 ? 0 : dstIndex[i + shift];
            offset = offset * src[i] + coord;
        }
        return offset;
    }

    bool SynetFloatBinaryOperationAutoTest(SimdSynetFloatBinaryOperationType op, const Shape& aShape, SimdTensorDataType aType, const Shape& bShape, SimdTensorDataType bType, SimdTensorDataType dstType, SimdTensorFormatType format, FuncFBO f1, FuncFBO f2)
    {
        bool result = true;

        f1.Update(op, aShape, aType, bShape, bType, dstType);
        f2.Update(op, aShape, aType, bShape, bType, dstType);

        TEST_LOG_SS(Info, "Test " << f1.desc << " & " << f2.desc);

        Shape dstShape = OutputShape(aShape, bShape);
        Tensor32f Af(aShape), Bf(bShape), dst1f(dstShape), dst2f(dstShape), ref(dstShape);
        Tensor16u Ab(aShape), Bb(bShape), dst1b(dstShape), dst2b(dstShape);

        FillRandom(Af, -1.5f, 1.5f);
        FillRandom(Bf, 0.5f, 2.0f);
        for (size_t i = 0; i < Bf.Size(); i += 2)
            Bf.Data()[i] = -Bf.Data()[i];

        PackFbo(aType, Af, Ab);
        PackFbo(bType, Bf, Bb);

        Fill(dst1f, 123.0f);
        Fill(dst2f, 231.0f);
        Fill(dst1b.Data(), dst1b.Size(), uint16_t(1));
        Fill(dst2b.Data(), dst2b.Size(), uint16_t(2));

        const uint8_t* A = aType == SimdTensorData32f ? (uint8_t*)Af.Data() : (uint8_t*)Ab.Data();
        const uint8_t* B = bType == SimdTensorData32f ? (uint8_t*)Bf.Data() : (uint8_t*)Bb.Data();
        uint8_t* dst1 = dstType == SimdTensorData32f ? (uint8_t*)dst1f.Data() : (uint8_t*)dst1b.Data();
        uint8_t* dst2 = dstType == SimdTensorData32f ? (uint8_t*)dst2f.Data() : (uint8_t*)dst2b.Data();

        void* context1 = f1.func(op, aShape.data(), aShape.size(), aType, bShape.data(), bShape.size(), bType, dstType, format);
        void* context2 = f2.func(op, aShape.data(), aShape.size(), aType, bShape.data(), bShape.size(), bType, dstType, format);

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

        if (dstType == SimdTensorData16b || dstType == SimdTensorData16f)
        {
            UnpackFbo(dstType, dst1b, dst1f);
            UnpackFbo(dstType, dst2b, dst2f);
        }

        size_t dstSize = VolumeFbo(dstShape);
        if (dstShape.empty())
        {
            float value = SaveFboRef(dstType, ApplyFboRef(op, LoadFboRef(aType, Af, Ab, 0), LoadFboRef(bType, Bf, Bb, 0)));
            ref.Data()[0] = value;
        }
        else if (dstSize)
        {
            Shape index(dstShape.size(), 0);
            for (size_t i = 0; i < dstSize; ++i)
            {
                DecodeFbo(i, dstShape, index);
                float a = LoadFboRef(aType, Af, Ab, SrcOffsetFbo(aShape, index));
                float b = LoadFboRef(bType, Bf, Bb, SrcOffsetFbo(bShape, index));
                ref.Data()[i] = SaveFboRef(dstType, ApplyFboRef(op, a, b));
            }
        }

        result = result && Compare(dst1f, dst2f, EPS, true, 64, DifferenceBoth);
        result = result && Compare(dst1f, ref, EPS, true, 64, DifferenceBoth);

        return result;
    }

    static bool ExpectNull(const String& name, const FuncFBO& f, SimdSynetFloatBinaryOperationType op, const size_t* aShape, size_t aCount, SimdTensorDataType aType, const size_t* bShape, size_t bCount, SimdTensorDataType bType, SimdTensorDataType dstType, SimdTensorFormatType format)
    {
        void* context = f.func(op, aShape, aCount, aType, bShape, bCount, bType, dstType, format);
        if (context)
        {
            ::SimdRelease(context);
            TEST_LOG_SS(Error, "Context must be NULL for " << name << ".");
            return false;
        }
        return true;
    }

    bool SynetFloatBinaryOperationAutoTest(const FuncFBO& f1, const FuncFBO& f2)
    {
        bool result = true;

        const SimdTensorFormatType nchw = SimdTensorFormatNchw, nhwc = SimdTensorFormatNhwc, unk = SimdTensorFormatUnknown;
        const SimdTensorDataType f32 = SimdTensorData32f, b16 = SimdTensorData16b, h16 = SimdTensorData16f;
        const SimdSynetFloatBinaryOperationType add = SimdSynetFloatBinaryOperationAdd;
        const SimdSynetFloatBinaryOperationType mul = SimdSynetFloatBinaryOperationMul;
        const SimdSynetFloatBinaryOperationType sub = SimdSynetFloatBinaryOperationSub;
        const SimdSynetFloatBinaryOperationType div = SimdSynetFloatBinaryOperationDiv;
        const SimdSynetFloatBinaryOperationType ops[4] = { add, mul, sub, div };
        const SimdTensorDataType types[3] = { f32, b16, h16 };

        result = result && ExpectNull("incompatible", f1, add, Shp(2, 3).data(), 2, f32, Shp(4).data(), 1, f32, f32, unk);
        result = result && ExpectNull("bad-type", f1, add, Shp(2).data(), 1, SimdTensorData32i, Shp(2).data(), 1, f32, f32, unk);
        result = result && ExpectNull("bad-op", f1, (SimdSynetFloatBinaryOperationType)100, Shp(2).data(), 1, f32, Shp(2).data(), 1, f32, f32, unk);
        result = result && ExpectNull("bad-format", f1, add, Shp(2).data(), 1, f32, Shp(2).data(), 1, f32, f32, (SimdTensorFormatType)9);
        result = result && ExpectNull("null-shape", f1, add, NULL, 2, f32, Shp(2).data(), 1, f32, f32, unk);
        result = result && ExpectNull("incompatible-b", f2, mul, Shp(2, 3).data(), 2, f32, Shp(4).data(), 1, f32, f32, nhwc);

        for (int o = 0; o < 4 && result; ++o)
        {
            for (int ia = 0; ia < 3 && result; ++ia)
            {
                for (int ib = 0; ib < 3 && result; ++ib)
                {
                    for (int id = 0; id < 3 && result; ++id)
                        result = result && SynetFloatBinaryOperationAutoTest(ops[o], Shp(2, 1, 5), types[ia], Shp(5), types[ib], types[id], nhwc, f1, f2);
                }
            }
            result = result && SynetFloatBinaryOperationAutoTest(ops[o], Shp(2, 16, 9, 7), f32, Shp(2, 16, 9, 7), f32, f32, nchw, f1, f2);
            result = result && SynetFloatBinaryOperationAutoTest(ops[o], Shp(2, 1, 3, 1, 2, 4), b16, Shp(2, 3, 1, 2, 1, 1), f32, h16, unk, f1, f2);
            result = result && SynetFloatBinaryOperationAutoTest(ops[o], Shp(3), f32, Shp(2, 1), f32, f32, unk, f1, f2);
            result = result && SynetFloatBinaryOperationAutoTest(ops[o], Shp(4, 5), f32, Shp(1), b16, f32, nhwc, f1, f2);
            result = result && SynetFloatBinaryOperationAutoTest(ops[o], Shp(), f32, Shp(3, 4), b16, f32, unk, f1, f2);
        }

        result = result && SynetFloatBinaryOperationAutoTest(mul, Shp(), h16, Shp(), h16, b16, unk, f1, f2);
        result = result && SynetFloatBinaryOperationAutoTest(sub, Shp(2, 0, 3), f32, Shp(1, 0, 1), f32, f32, unk, f1, f2);
        result = result && SynetFloatBinaryOperationAutoTest(div, Shp(1, 8, 1, 1), h16, Shp(2, 1, 6, 5), f32, b16, nchw, f1, f2);

        return result;
    }

    bool SynetFloatBinaryOperationAutoTest(const Options & options)
    {
        bool result = true;

        if (TestBase(options))
            result = result && SynetFloatBinaryOperationAutoTest(FUNC_FBO(Simd::Base::SynetFloatBinaryOperationInit), FUNC_FBO(SimdSynetFloatBinaryOperationInit));

        return result;
    }
#endif
}
