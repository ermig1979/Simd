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
#ifndef __SimdSynetFloatBinaryOperation_h__
#define __SimdSynetFloatBinaryOperation_h__

#include "Simd/SimdMemory.h"
#include "Simd/SimdShape.h"

namespace Simd
{
    struct FloatBinaryOperationParam
    {
        SimdSynetFloatBinaryOperationType op;
        Shape aShape, bShape;
        SimdTensorDataType aType, bType, dType;
        SimdTensorFormatType format;

        FloatBinaryOperationParam(SimdSynetFloatBinaryOperationType o, const size_t* as, size_t ac, SimdTensorDataType at, const size_t* bs, size_t bc, SimdTensorDataType bt, SimdTensorDataType dt, SimdTensorFormatType f)
            : op(o)
            , aShape(ac ? Shape(as, as + ac) : Shape())
            , bShape(bc ? Shape(bs, bs + bc) : Shape())
            , aType(at)
            , bType(bt)
            , dType(dt)
            , format(f)
        {
        }

        bool Valid() const
        {
            return
                (op == SimdSynetFloatBinaryOperationAdd || op == SimdSynetFloatBinaryOperationMul || op == SimdSynetFloatBinaryOperationSub || op == SimdSynetFloatBinaryOperationDiv) &&
                (format == SimdTensorFormatUnknown || format == SimdTensorFormatNhwc || format == SimdTensorFormatNchw) &&
                (aType == SimdTensorData32f || aType == SimdTensorData16b || aType == SimdTensorData16f) &&
                (bType == SimdTensorData32f || bType == SimdTensorData16b || bType == SimdTensorData16f) &&
                (dType == SimdTensorData32f || dType == SimdTensorData16b || dType == SimdTensorData16f) &&
                IsCompatible(aShape, bShape);
        }
    };

    //-------------------------------------------------------------------------------------------------

    namespace Base
    {
        class SynetFloatBinaryOperation : public Deletable
        {
        public:
            SynetFloatBinaryOperation(const FloatBinaryOperationParam& p);

            virtual void Forward(const uint8_t* a, const uint8_t* b, uint8_t* dst) = 0;

        protected:
            FloatBinaryOperationParam _param;
        };

        //-------------------------------------------------------------------------------------------------

        class SynetFloatBinaryOperationUniform : public SynetFloatBinaryOperation
        {
        public:
            SynetFloatBinaryOperationUniform(const FloatBinaryOperationParam& p);

            static bool Preferable(const FloatBinaryOperationParam& p);

            virtual void Forward(const uint8_t* a, const uint8_t* b, uint8_t* dst);

            typedef void(*UniformPtr)(const uint8_t* a, const uint8_t* b, size_t size, uint8_t* dst);

        protected:
            size_t _size;
            UniformPtr _uniform;
        };

        //-------------------------------------------------------------------------------------------------

        class SynetFloatBinaryOperationUniversal : public SynetFloatBinaryOperation
        {
        public:
            SynetFloatBinaryOperationUniversal(const FloatBinaryOperationParam& p);

            virtual void Forward(const uint8_t* a, const uint8_t* b, uint8_t* dst);

            typedef void(*UniversalPtr)(const uint8_t* a, const Shape& aSteps, const uint8_t* b, const Shape& bSteps, uint8_t* dst, const Shape& dstShape);

        protected:
            Shape _aSteps, _bSteps, _dstShape;
            UniversalPtr _universal;
        };

        //-------------------------------------------------------------------------------------------------

        void* SynetFloatBinaryOperationInit(SimdSynetFloatBinaryOperationType op, const size_t* aShape, size_t aCount, SimdTensorDataType aType, const size_t* bShape, size_t bCount, SimdTensorDataType bType, SimdTensorDataType dstType, SimdTensorFormatType format);
    }
}

#endif
