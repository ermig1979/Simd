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
#include "Simd/SimdSynetAdd16bCommon.h"

namespace Simd
{
#if defined(SIMD_SYNET_ENABLE)
    namespace Base
    {
        SynetFloatBinaryOperation::SynetFloatBinaryOperation(const FloatBinaryOperationParam& p)
            : _param(p)
        {
        }

        //-------------------------------------------------------------------------------------------------

        template<SimdSynetFloatBinaryOperationType O> SIMD_INLINE float FloatBinaryOp(float a, float b);

        template<> SIMD_INLINE float FloatBinaryOp<SimdSynetFloatBinaryOperationAdd>(float a, float b)
        {
            return a + b;
        }

        template<> SIMD_INLINE float FloatBinaryOp<SimdSynetFloatBinaryOperationMul>(float a, float b)
        {
            return a * b;
        }

        template<> SIMD_INLINE float FloatBinaryOp<SimdSynetFloatBinaryOperationSub>(float a, float b)
        {
            return a - b;
        }

        template<> SIMD_INLINE float FloatBinaryOp<SimdSynetFloatBinaryOperationDiv>(float a, float b)
        {
            return a / b;
        }

        template<SimdSynetFloatBinaryOperationType O, typename A, typename B, typename D> SIMD_INLINE void ApplyFloatBinary(const A& a, const B& b, D& dst)
        {
            float _a = Convert16b<A, float>(a);
            float _b = Convert16b<B, float>(b);
            dst = Convert16b<float, D>(FloatBinaryOp<O>(_a, _b));
        }

        static size_t Volume(const Shape& shape)
        {
            size_t size = 1;
            for (size_t i = 0, n = shape.size(); i < n; ++i)
            {
                if (shape[i] == 0)
                    return 0;
                size *= shape[i];
            }
            return size;
        }

        //-------------------------------------------------------------------------------------------------

        template<SimdSynetFloatBinaryOperationType O, typename A, typename B, typename D> static void RunUniform(const uint8_t* a8, const uint8_t* b8, size_t size, uint8_t* dst8)
        {
            const A* a = (const A*)a8;
            const B* b = (const B*)b8;
            D* dst = (D*)dst8;
            for (size_t i = 0; i < size; ++i)
                ApplyFloatBinary<O>(a[i], b[i], dst[i]);
        }

        template<SimdSynetFloatBinaryOperationType O, class A, class B> static SynetFloatBinaryOperationUniform::UniformPtr GetUniform(SimdTensorDataType dType)
        {
            switch (dType)
            {
            case SimdTensorData32f: return RunUniform<O, A, B, float>;
            case SimdTensorData16b: return RunUniform<O, A, B, uint16_t>;
            case SimdTensorData16f: return RunUniform<O, A, B, Float16>;
            default:
                return NULL;
            }
        }

        template<SimdSynetFloatBinaryOperationType O, class A> static SynetFloatBinaryOperationUniform::UniformPtr GetUniform(SimdTensorDataType bType, SimdTensorDataType dType)
        {
            switch (bType)
            {
            case SimdTensorData32f: return GetUniform<O, A, float>(dType);
            case SimdTensorData16b: return GetUniform<O, A, uint16_t>(dType);
            case SimdTensorData16f: return GetUniform<O, A, Float16>(dType);
            default:
                return NULL;
            }
        }

        template<SimdSynetFloatBinaryOperationType O> static SynetFloatBinaryOperationUniform::UniformPtr GetUniform(SimdTensorDataType aType, SimdTensorDataType bType, SimdTensorDataType dType)
        {
            switch (aType)
            {
            case SimdTensorData32f: return GetUniform<O, float>(bType, dType);
            case SimdTensorData16b: return GetUniform<O, uint16_t>(bType, dType);
            case SimdTensorData16f: return GetUniform<O, Float16>(bType, dType);
            default:
                return NULL;
            }
        }

        static SynetFloatBinaryOperationUniform::UniformPtr GetUniform(SimdSynetFloatBinaryOperationType op, SimdTensorDataType aType, SimdTensorDataType bType, SimdTensorDataType dType)
        {
            switch (op)
            {
            case SimdSynetFloatBinaryOperationAdd: return GetUniform<SimdSynetFloatBinaryOperationAdd>(aType, bType, dType);
            case SimdSynetFloatBinaryOperationMul: return GetUniform<SimdSynetFloatBinaryOperationMul>(aType, bType, dType);
            case SimdSynetFloatBinaryOperationSub: return GetUniform<SimdSynetFloatBinaryOperationSub>(aType, bType, dType);
            case SimdSynetFloatBinaryOperationDiv: return GetUniform<SimdSynetFloatBinaryOperationDiv>(aType, bType, dType);
            default:
                return NULL;
            }
        }

        //-------------------------------------------------------------------------------------------------

        template<SimdSynetFloatBinaryOperationType O, typename A, typename B, typename D> static void RunUniversal(const uint8_t* a8, const Shape& aSteps, const uint8_t* b8, const Shape& bSteps, uint8_t* dst8, const Shape& dstShape)
        {
            const A* a = (const A*)a8;
            const B* b = (const B*)b8;
            D* dst = (D*)dst8;
            const size_t dim = dstShape.size();
            if (dim == 0)
            {
                ApplyFloatBinary<O>(*a, *b, *dst);
                return;
            }
            size_t size = 1;
            for (size_t i = 0; i < dim; ++i)
            {
                if (dstShape[i] == 0)
                    return;
                size *= dstShape[i];
            }
            Shape index(dim, 0);
            size_t aOff = 0, bOff = 0;
            for (size_t n = 0; n < size; ++n)
            {
                ApplyFloatBinary<O>(a[aOff], b[bOff], dst[n]);
                for (ptrdiff_t axis = (ptrdiff_t)dim - 1; axis >= 0; --axis)
                {
                    index[axis]++;
                    aOff += aSteps[axis];
                    bOff += bSteps[axis];
                    if (index[axis] < dstShape[axis])
                        break;
                    aOff -= aSteps[axis] * dstShape[axis];
                    bOff -= bSteps[axis] * dstShape[axis];
                    index[axis] = 0;
                }
            }
        }

        template<SimdSynetFloatBinaryOperationType O, class A, class B> static SynetFloatBinaryOperationUniversal::UniversalPtr GetUniversal(SimdTensorDataType dType)
        {
            switch (dType)
            {
            case SimdTensorData32f: return RunUniversal<O, A, B, float>;
            case SimdTensorData16b: return RunUniversal<O, A, B, uint16_t>;
            case SimdTensorData16f: return RunUniversal<O, A, B, Float16>;
            default:
                return NULL;
            }
        }

        template<SimdSynetFloatBinaryOperationType O, class A> static SynetFloatBinaryOperationUniversal::UniversalPtr GetUniversal(SimdTensorDataType bType, SimdTensorDataType dType)
        {
            switch (bType)
            {
            case SimdTensorData32f: return GetUniversal<O, A, float>(dType);
            case SimdTensorData16b: return GetUniversal<O, A, uint16_t>(dType);
            case SimdTensorData16f: return GetUniversal<O, A, Float16>(dType);
            default:
                return NULL;
            }
        }

        template<SimdSynetFloatBinaryOperationType O> static SynetFloatBinaryOperationUniversal::UniversalPtr GetUniversal(SimdTensorDataType aType, SimdTensorDataType bType, SimdTensorDataType dType)
        {
            switch (aType)
            {
            case SimdTensorData32f: return GetUniversal<O, float>(bType, dType);
            case SimdTensorData16b: return GetUniversal<O, uint16_t>(bType, dType);
            case SimdTensorData16f: return GetUniversal<O, Float16>(bType, dType);
            default:
                return NULL;
            }
        }

        static SynetFloatBinaryOperationUniversal::UniversalPtr GetUniversal(SimdSynetFloatBinaryOperationType op, SimdTensorDataType aType, SimdTensorDataType bType, SimdTensorDataType dType)
        {
            switch (op)
            {
            case SimdSynetFloatBinaryOperationAdd: return GetUniversal<SimdSynetFloatBinaryOperationAdd>(aType, bType, dType);
            case SimdSynetFloatBinaryOperationMul: return GetUniversal<SimdSynetFloatBinaryOperationMul>(aType, bType, dType);
            case SimdSynetFloatBinaryOperationSub: return GetUniversal<SimdSynetFloatBinaryOperationSub>(aType, bType, dType);
            case SimdSynetFloatBinaryOperationDiv: return GetUniversal<SimdSynetFloatBinaryOperationDiv>(aType, bType, dType);
            default:
                return NULL;
            }
        }

        //-------------------------------------------------------------------------------------------------

        SynetFloatBinaryOperationUniform::SynetFloatBinaryOperationUniform(const FloatBinaryOperationParam& p)
            : SynetFloatBinaryOperation(p)
            , _size(0)
            , _uniform(NULL)
        {
            assert(p.aShape == p.bShape);
            _size = Volume(p.aShape);
            _uniform = GetUniform(p.op, p.aType, p.bType, p.dType);
            assert(_uniform);
        }

        bool SynetFloatBinaryOperationUniform::Preferable(const FloatBinaryOperationParam& p)
        {
            return p.aShape == p.bShape;
        }

        void SynetFloatBinaryOperationUniform::Forward(const uint8_t* a, const uint8_t* b, uint8_t* dst)
        {
            _uniform(a, b, _size, dst);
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
                _dstShape = dst;
            }
            _universal = GetUniversal(p.op, p.aType, p.bType, p.dType);
            assert(_universal);
        }

        void SynetFloatBinaryOperationUniversal::Forward(const uint8_t* a, const uint8_t* b, uint8_t* dst)
        {
            assert(_aSteps.size() == _dstShape.size() && _bSteps.size() == _dstShape.size());
            _universal(a, _aSteps, b, _bSteps, dst, _dstShape);
        }

        //-------------------------------------------------------------------------------------------------

        void* SynetFloatBinaryOperationInit(SimdSynetFloatBinaryOperationType op, const size_t* aShape, size_t aCount, SimdTensorDataType aType, const size_t* bShape, size_t bCount, SimdTensorDataType bType, SimdTensorDataType dstType, SimdTensorFormatType format)
        {
            if ((aCount && aShape == NULL) || (bCount && bShape == NULL))
                return NULL;
            FloatBinaryOperationParam param(op, aShape, aCount, aType, bShape, bCount, bType, dstType, format);
            if (!param.Valid())
                return NULL;
            if (SynetFloatBinaryOperationUniform::Preferable(param))
                return new SynetFloatBinaryOperationUniform(param);
            return new SynetFloatBinaryOperationUniversal(param);
        }
    }
#endif
}
