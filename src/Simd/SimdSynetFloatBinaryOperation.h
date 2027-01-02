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

        FloatBinaryOperationParam(SimdSynetFloatBinaryOperationType o, const size_t* as, size_t ac, SimdTensorDataType at, const size_t* bs, size_t bc, SimdTensorDataType bt, SimdTensorDataType dt)
            : op(o)
            , aShape(ac ? Shape(as, as + ac) : Shape())
            , bShape(bc ? Shape(bs, bs + bc) : Shape())
            , aType(at)
            , bType(bt)
            , dType(dt)
        {
        }

        bool Valid() const
        {
            return
                (op == SimdSynetFloatBinaryOperationAdd || op == SimdSynetFloatBinaryOperationMul || op == SimdSynetFloatBinaryOperationSub || op == SimdSynetFloatBinaryOperationDiv) &&
                (aType == SimdTensorData32f || aType == SimdTensorData16b || aType == SimdTensorData16f) &&
                (bType == SimdTensorData32f || bType == SimdTensorData16b || bType == SimdTensorData16f) &&
                (dType == SimdTensorData32f || dType == SimdTensorData16b || dType == SimdTensorData16f) &&
                IsCompatible(aShape, bShape);
        }
    };

    //-------------------------------------------------------------------------------------------------

    enum UniversalType
    {
        UniversalNN,
        UniversalN1,
        Universal1N,
    };

    //-------------------------------------------------------------------------------------------------

    namespace Base
    {
        class SynetFloatBinaryOperation : public Deletable
        {
        public:
            SynetFloatBinaryOperation(const FloatBinaryOperationParam& p)
                : _param(p)
            {
            }

            virtual void Forward(const uint8_t* a, const uint8_t* b, uint8_t* dst) = 0;

        protected:
            FloatBinaryOperationParam _param;
        };

        //-------------------------------------------------------------------------------------------------

        class SynetFloatBinaryOperationUniversal : public SynetFloatBinaryOperation
        {
        public:
            SynetFloatBinaryOperationUniversal(const FloatBinaryOperationParam& p);

            virtual void Forward(const uint8_t* a, const uint8_t* b, uint8_t* dst);

            typedef void(*UniversalPtr)(const uint8_t* a, const size_t* aSteps, const uint8_t* b, const size_t* bSteps, uint8_t* dst, const size_t* dstSteps, const size_t* dstShape, size_t count);

        protected:
            Shape _aSteps, _bSteps, _dstShape, _dstSteps;
            UniversalPtr _universal;
        };

        //-------------------------------------------------------------------------------------------------

        void* SynetFloatBinaryOperationInit(SimdSynetFloatBinaryOperationType op, const size_t* aShape, size_t aCount, SimdTensorDataType aType, const size_t* bShape, size_t bCount, SimdTensorDataType bType, SimdTensorDataType dstType);
    }

#ifdef SIMD_NEON_ENABLE
    namespace Neon
    {
        class SynetFloatBinaryOperationUniversal : public Base::SynetFloatBinaryOperationUniversal
        {
        public:
            SynetFloatBinaryOperationUniversal(const FloatBinaryOperationParam& p);
        };

        //-------------------------------------------------------------------------------------------------

        void* SynetFloatBinaryOperationInit(SimdSynetFloatBinaryOperationType op, const size_t* aShape, size_t aCount, SimdTensorDataType aType, const size_t* bShape, size_t bCount, SimdTensorDataType bType, SimdTensorDataType dstType);
    }
#endif

#ifdef SIMD_SVE2_ENABLE
    namespace Sve2
    {
        class SynetFloatBinaryOperationUniversal : public Base::SynetFloatBinaryOperationUniversal
        {
        public:
            SynetFloatBinaryOperationUniversal(const FloatBinaryOperationParam& p);
        };

        //-------------------------------------------------------------------------------------------------

        void* SynetFloatBinaryOperationInit(SimdSynetFloatBinaryOperationType op, const size_t* aShape, size_t aCount, SimdTensorDataType aType, const size_t* bShape, size_t bCount, SimdTensorDataType bType, SimdTensorDataType dstType);
    }
#endif

#ifdef SIMD_SSE41_ENABLE
    namespace Sse41
    {
        class SynetFloatBinaryOperationUniversal : public Base::SynetFloatBinaryOperationUniversal
        {
        public:
            SynetFloatBinaryOperationUniversal(const FloatBinaryOperationParam& p);
        };

        //-------------------------------------------------------------------------------------------------

        void* SynetFloatBinaryOperationInit(SimdSynetFloatBinaryOperationType op, const size_t* aShape, size_t aCount, SimdTensorDataType aType, const size_t* bShape, size_t bCount, SimdTensorDataType bType, SimdTensorDataType dstType);
    }
#endif

#ifdef SIMD_AVX2_ENABLE
    namespace Avx2
    {
        class SynetFloatBinaryOperationUniversal : public Base::SynetFloatBinaryOperationUniversal
        {
        public:
            SynetFloatBinaryOperationUniversal(const FloatBinaryOperationParam& p);
        };

        //-------------------------------------------------------------------------------------------------

        void* SynetFloatBinaryOperationInit(SimdSynetFloatBinaryOperationType op, const size_t* aShape, size_t aCount, SimdTensorDataType aType, const size_t* bShape, size_t bCount, SimdTensorDataType bType, SimdTensorDataType dstType);
    }
#endif

#ifdef SIMD_AVX512BW_ENABLE
    namespace Avx512bw
    {
        class SynetFloatBinaryOperationUniversal : public Base::SynetFloatBinaryOperationUniversal
        {
        public:
            SynetFloatBinaryOperationUniversal(const FloatBinaryOperationParam& p);
        };

        //-------------------------------------------------------------------------------------------------

        void* SynetFloatBinaryOperationInit(SimdSynetFloatBinaryOperationType op, const size_t* aShape, size_t aCount, SimdTensorDataType aType, const size_t* bShape, size_t bCount, SimdTensorDataType bType, SimdTensorDataType dstType);
    }
#endif

#if defined(SIMD_AMXBF16_ENABLE) || (defined(SIMD_AVX512BW_ENABLE) && defined(SIMD_AMX_EMULATE))
    namespace AmxBf16
    {
        class SynetFloatBinaryOperationUniversal : public Avx512bw::SynetFloatBinaryOperationUniversal
        {
        public:
            SynetFloatBinaryOperationUniversal(const FloatBinaryOperationParam& p);
        };

        //-------------------------------------------------------------------------------------------------

        void* SynetFloatBinaryOperationInit(SimdSynetFloatBinaryOperationType op, const size_t* aShape, size_t aCount, SimdTensorDataType aType, const size_t* bShape, size_t bCount, SimdTensorDataType bType, SimdTensorDataType dstType);
    }
#endif
}

#endif
