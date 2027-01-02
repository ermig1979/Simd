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
#include "Simd/SimdSynetFloatBinaryOperation.h"
#include "Simd/SimdSynetConvertFloat.h"

namespace Simd
{
#if defined(SIMD_SYNET_ENABLE)
    namespace Base
    {
        template<SimdSynetFloatBinaryOperationType O> SIMD_INLINE float SynetFloatBinary(float a, float b);

        template<> SIMD_INLINE float SynetFloatBinary<SimdSynetFloatBinaryOperationAdd>(float a, float b)
        {
            return a + b;
        }

        template<> SIMD_INLINE float SynetFloatBinary<SimdSynetFloatBinaryOperationMul>(float a, float b)
        {
            return a * b;
        }

        template<> SIMD_INLINE float SynetFloatBinary<SimdSynetFloatBinaryOperationSub>(float a, float b)
        {
            return a - b;
        }

        template<> SIMD_INLINE float SynetFloatBinary<SimdSynetFloatBinaryOperationDiv>(float a, float b)
        {
            return a / b;
        }

        template<SimdSynetFloatBinaryOperationType O, typename A, typename B, typename D> SIMD_INLINE void SynetFloatBinary(const A& a, const B& b, D& dst)
        {
            float _a = ConvertFloat<A, float>(a);
            float _b = ConvertFloat<B, float>(b);
            dst = ConvertFloat<float, D>(SynetFloatBinary<O>(_a, _b));
        }

        //-------------------------------------------------------------------------------------------------

        template<SimdSynetFloatBinaryOperationType O, typename A, typename B, typename D, UniversalType U> SIMD_INLINE void SynetFloatBinaryLast(const A* a, const B* b, size_t size, D* dst)
        {
            if (U == UniversalNN)
            {
                for (size_t i = 0; i < size; ++i)
                    SynetFloatBinary<O, A, B, D>(a[i], b[i], dst[i]);
            } 
            else if (U == UniversalN1)
            {
                B b0 = b[0];
                for (size_t i = 0; i < size; ++i)
                    SynetFloatBinary<O, A, B, D>(a[i], b0, dst[i]);
            }
            else if (U == Universal1N)
            {
                A a0 = a[0];
                for (size_t i = 0; i < size; ++i)
                    SynetFloatBinary<O, A, B, D>(a0, b[i], dst[i]);
            }
        }

        template<SimdSynetFloatBinaryOperationType O, typename A, typename B, typename D, UniversalType U> 
        static void SynetFloatBinaryAny(const A* a, const size_t *aSteps, const B* b, const size_t* bSteps, D* dst, const size_t* dstSteps, const size_t* dstShape, size_t count)
        {
            if (count == 1)
            {
                SynetFloatBinaryLast<O, A, B, D, U>(a, b, dstShape[0], dst);
            }
            else
            {
                size_t size = dstShape[0], aStep = aSteps[0], bStep = bSteps[0], dstStep = dstSteps[0];
                for (size_t i = 0; i < size; ++i)
                {
                    SynetFloatBinaryAny<O, A, B, D, U>(a, aSteps + 1, b, bSteps + 1, dst, dstSteps + 1, dstShape + 1, count - 1);
                    a += aStep;
                    b += bStep;
                    dst += dstStep;
                }
            }
        }

        template<SimdSynetFloatBinaryOperationType O, typename A, typename B, typename D, UniversalType U>
        static void SynetFloatBinaryUniversal(const uint8_t* a, const size_t* aSteps, const uint8_t* b, const size_t* bSteps, uint8_t* dst, const size_t* dstSteps, const size_t* dstShape, size_t count)
        {
            SynetFloatBinaryAny<O, A, B, D, U>((const A*)a, aSteps, (const B*)b, bSteps, (D*)dst, dstSteps, dstShape, count);
        }

        //-------------------------------------------------------------------------------------------------

        template<SimdSynetFloatBinaryOperationType O, class A, class B, UniversalType U> static SynetFloatBinaryOperationUniversal::UniversalPtr GetUniversal(SimdTensorDataType dType)
        {
            switch (dType)
            {
            case SimdTensorData32f: return SynetFloatBinaryUniversal<O, A, B, float, U>;
            case SimdTensorData16b: return SynetFloatBinaryUniversal<O, A, B, uint16_t, U>;
            case SimdTensorData16f: return SynetFloatBinaryUniversal<O, A, B, int16_t, U>;
            default:
                return NULL;
            }
        }

        template<SimdSynetFloatBinaryOperationType O, class A, UniversalType U> static SynetFloatBinaryOperationUniversal::UniversalPtr GetUniversal(SimdTensorDataType bType, SimdTensorDataType dType)
        {
            switch (bType)
            {
            case SimdTensorData32f: return GetUniversal<O, A, float, U>(dType);
            case SimdTensorData16b: return GetUniversal<O, A, uint16_t, U>(dType);
            case SimdTensorData16f: return GetUniversal<O, A, int16_t, U>(dType);
            default:
                return NULL;
            }
        }

        template<SimdSynetFloatBinaryOperationType O, UniversalType U> static SynetFloatBinaryOperationUniversal::UniversalPtr GetUniversal(SimdTensorDataType aType, SimdTensorDataType bType, SimdTensorDataType dType)
        {
            switch (aType)
            {
            case SimdTensorData32f: return GetUniversal<O, float, U>(bType, dType);
            case SimdTensorData16b: return GetUniversal<O, uint16_t, U>(bType, dType);
            case SimdTensorData16f: return GetUniversal<O, int16_t, U>(bType, dType);
            default:
                return NULL;
            }
        }

        template<UniversalType U> static SynetFloatBinaryOperationUniversal::UniversalPtr GetUniversal(SimdSynetFloatBinaryOperationType op, SimdTensorDataType aType, SimdTensorDataType bType, SimdTensorDataType dType)
        {
            switch (op)
            {
            case SimdSynetFloatBinaryOperationAdd: return GetUniversal<SimdSynetFloatBinaryOperationAdd, U>(aType, bType, dType);
            case SimdSynetFloatBinaryOperationMul: return GetUniversal<SimdSynetFloatBinaryOperationMul, U>(aType, bType, dType);
            case SimdSynetFloatBinaryOperationSub: return GetUniversal<SimdSynetFloatBinaryOperationSub, U>(aType, bType, dType);
            case SimdSynetFloatBinaryOperationDiv: return GetUniversal<SimdSynetFloatBinaryOperationDiv, U>(aType, bType, dType);
            default:
                return NULL;
            }
        }

        //-------------------------------------------------------------------------------------------------

        SynetFloatBinaryOperationUniversal::SynetFloatBinaryOperationUniversal(const FloatBinaryOperationParam& p)
            : SynetFloatBinaryOperation(p)
            , _universal(NULL)
        {
            Shape dst = OutputShape(p.aShape, p.bShape);
            if (!dst.empty())
            {
                Shape a = p.aShape, b = p.bShape;
                CompactShapes(a, b, dst);
                _aSteps = SourceSteps(a, dst);
                _bSteps = SourceSteps(b, dst);
                _dstSteps = SourceSteps(dst, dst);
                _dstShape = dst;
            }
            if(_aSteps.back() == 0)
                _universal = GetUniversal<Universal1N>(p.op, p.aType, p.bType, p.dType);
            else if (_bSteps.back() == 0)
                _universal = GetUniversal<UniversalN1>(p.op, p.aType, p.bType, p.dType);
            else
                _universal = GetUniversal<UniversalNN>(p.op, p.aType, p.bType, p.dType);
            assert(_universal && (_aSteps.back() + _bSteps.back()));
        }

        void SynetFloatBinaryOperationUniversal::Forward(const uint8_t* a, const uint8_t* b, uint8_t* dst)
        {
            assert(_aSteps.size() == _dstShape.size() && _bSteps.size() == _dstShape.size());
            _universal(a, _aSteps.data(), b, _bSteps.data(), dst, _dstSteps.data(), _dstShape.data(), _dstShape.size());
        }

        //-------------------------------------------------------------------------------------------------

        void* SynetFloatBinaryOperationInit(SimdSynetFloatBinaryOperationType op, const size_t* aShape, size_t aCount, SimdTensorDataType aType, const size_t* bShape, size_t bCount, SimdTensorDataType bType, SimdTensorDataType dstType)
        {
            if ((aCount && aShape == NULL) || (bCount && bShape == NULL))
                return NULL;
            FloatBinaryOperationParam param(op, aShape, aCount, aType, bShape, bCount, bType, dstType);
            if (!param.Valid())
                return NULL;
            return new SynetFloatBinaryOperationUniversal(param);
        }
    }
#endif
}
