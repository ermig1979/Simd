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
#if defined(SIMD_SSE41_ENABLE) && defined(SIMD_SYNET_ENABLE)
    namespace Sse41
    {
        template<SimdSynetFloatBinaryOperationType O> SIMD_INLINE __m128 SynetFloatBinary(__m128 a, __m128 b);

        template<> SIMD_INLINE __m128 SynetFloatBinary<SimdSynetFloatBinaryOperationAdd>(__m128 a, __m128 b)
        {
            return _mm_add_ps(a, b);
        }

        template<> SIMD_INLINE __m128 SynetFloatBinary<SimdSynetFloatBinaryOperationMul>(__m128 a, __m128 b)
        {
            return _mm_mul_ps(a, b);
        }

        template<> SIMD_INLINE __m128 SynetFloatBinary<SimdSynetFloatBinaryOperationSub>(__m128 a, __m128 b)
        {
            return _mm_sub_ps(a, b);
        }

        template<> SIMD_INLINE __m128 SynetFloatBinary<SimdSynetFloatBinaryOperationDiv>(__m128 a, __m128 b)
        {
            return _mm_div_ps(a, b);
        }

        //-------------------------------------------------------------------------------------------------

        template<typename T> SIMD_INLINE void Load8(const T* src, __m128& d0, __m128& d1);

        template<> SIMD_INLINE void Load8(const float* src, __m128& d0, __m128& d1)
        {
            d0 = _mm_loadu_ps(src + 0);
            d1 = _mm_loadu_ps(src + F);
        }

        template<> SIMD_INLINE void Load8(const uint16_t* src, __m128& d0, __m128& d1)
        {
            __m128i v = _mm_loadu_si128((const __m128i*)src);
            d0 = BFloat16ToFloat32<0>(v);
            d1 = BFloat16ToFloat32<1>(v);
        }

        template<> SIMD_INLINE void Load8(const int16_t* src, __m128& d0, __m128& d1)
        {
            __m128i v = _mm_loadu_si128((const __m128i*)src);
            d0 = Float16ToFloat32(UnpackU16<0>(v));
            d1 = Float16ToFloat32(UnpackU16<1>(v));
        }

        template<typename T> SIMD_INLINE void Load4(const T* src, __m128& d0);

        template<> SIMD_INLINE void Load4(const float* src, __m128& d0)
        {
            d0 = _mm_loadu_ps(src);
        }

        template<> SIMD_INLINE void Load4(const uint16_t* src, __m128& d0)
        {
            d0 = BFloat16ToFloat32<0>(_mm_loadl_epi64((const __m128i*)src));
        }

        template<> SIMD_INLINE void Load4(const int16_t* src, __m128& d0)
        {
            d0 = Float16ToFloat32(UnpackU16<0>(_mm_loadl_epi64((const __m128i*)src)));
        }

        template<typename T> SIMD_INLINE __m128 Load1(const T* src);

        template<> SIMD_INLINE __m128 Load1(const float* src)
        {
            return _mm_set1_ps(src[0]);
        }

        template<> SIMD_INLINE __m128 Load1(const uint16_t* src)
        {
            return _mm_set1_ps(Base::BFloat16ToFloat32(src[0]));
        }

        template<> SIMD_INLINE __m128 Load1(const int16_t* src)
        {
            return _mm_set1_ps(Base::Float16ToFloat32((uint16_t)src[0]));
        }

        template<typename T> SIMD_INLINE void Store8(T* dst, __m128 d0, __m128 d1);

        template<> SIMD_INLINE void Store8(float* dst, __m128 d0, __m128 d1)
        {
            _mm_storeu_ps(dst + 0, d0);
            _mm_storeu_ps(dst + F, d1);
        }

        template<> SIMD_INLINE void Store8(uint16_t* dst, __m128 d0, __m128 d1)
        {
            _mm_storeu_si128((__m128i*)dst, Float32ToBFloat16(d0, d1));
        }

        template<> SIMD_INLINE void Store8(int16_t* dst, __m128 d0, __m128 d1)
        {
            _mm_storeu_si128((__m128i*)dst, _mm_packus_epi32(Float32ToFloat16(d0), Float32ToFloat16(d1)));
        }

        template<typename T> SIMD_INLINE void Store4(T* dst, __m128 d0);

        template<> SIMD_INLINE void Store4(float* dst, __m128 d0)
        {
            _mm_storeu_ps(dst, d0);
        }

        template<> SIMD_INLINE void Store4(uint16_t* dst, __m128 d0)
        {
            _mm_storel_epi64((__m128i*)dst, _mm_packus_epi32(Float32ToBFloat16(d0), K_ZERO));
        }

        template<> SIMD_INLINE void Store4(int16_t* dst, __m128 d0)
        {
            _mm_storel_epi64((__m128i*)dst, _mm_packus_epi32(Float32ToFloat16(d0), K_ZERO));
        }

        template<typename T> SIMD_INLINE __m128 Load(const T* src, size_t size);

        template<> SIMD_INLINE __m128 Load<float>(const float* src, size_t size)
        {
            return Load(src, size);
        }

        template<> SIMD_INLINE __m128 Load<uint16_t>(const uint16_t* src, size_t size)
        {
            return BFloat16ToFloat32<0>(LoadHalf(src, size));
        }

        template<> SIMD_INLINE __m128 Load<int16_t>(const int16_t* src, size_t size)
        {
            return Float16ToFloat32(UnpackU16<0>(LoadHalf((const uint16_t*)src, size)));
        }

        template<typename T> SIMD_INLINE void Store(T* dst, __m128 value, size_t size);

        template<> SIMD_INLINE void Store<float>(float* dst, __m128 value, size_t size)
        {
            Store(dst, value, size);
        }

        template<> SIMD_INLINE void Store<uint16_t>(uint16_t* dst, __m128 value, size_t size)
        {
            Store(dst, _mm_packus_epi32(Float32ToBFloat16(value), K_ZERO), size);
        }

        template<> SIMD_INLINE void Store<int16_t>(int16_t* dst, __m128 value, size_t size)
        {
            Store((uint16_t*)dst, _mm_packus_epi32(Float32ToFloat16(value), K_ZERO), size);
        }

        //-------------------------------------------------------------------------------------------------

        template<SimdSynetFloatBinaryOperationType O, typename A, typename B, typename D, UniversalType U> SIMD_INLINE void SynetFloatBinaryLast(const A* a, const B* b, size_t size, D* dst)
        {
            size_t sizeDF = AlignLo(size, DF), sizeF = AlignLo(size, F), i = 0;
            if (U == UniversalNN)
            {
                for (; i < sizeDF; i += DF)
                {
                    __m128 a0, a1, b0, b1;
                    Load8(a + i, a0, a1);
                    Load8(b + i, b0, b1);
                    Store8(dst + i, SynetFloatBinary<O>(a0, b0), SynetFloatBinary<O>(a1, b1));
                }
                for (; i < sizeF; i += F)
                {
                    __m128 a0, b0;
                    Load4(a + i, a0);
                    Load4(b + i, b0);
                    Store4(dst + i, SynetFloatBinary<O>(a0, b0));
                }
                if (i < size)
                {
                    size_t tail = size - i;
                    Store<D>(dst + i, SynetFloatBinary<O>(Load<A>(a + i, tail), Load<B>(b + i, tail)), tail);
                }
            }
            else if (U == UniversalN1)
            {
                __m128 b0 = Load1(b);
                for (; i < sizeDF; i += DF)
                {
                    __m128 a0, a1;
                    Load8(a + i, a0, a1);
                    Store8(dst + i, SynetFloatBinary<O>(a0, b0), SynetFloatBinary<O>(a1, b0));
                }
                for (; i < sizeF; i += F)
                {
                    __m128 a0;
                    Load4(a + i, a0);
                    Store4(dst + i, SynetFloatBinary<O>(a0, b0));
                }
                if (i < size)
                {
                    size_t tail = size - i;
                    Store<D>(dst + i, SynetFloatBinary<O>(Load<A>(a + i, tail), b0), tail);
                }
            }
            else if (U == Universal1N)
            {
                __m128 a0 = Load1(a);
                for (; i < sizeDF; i += DF)
                {
                    __m128 b0, b1;
                    Load8(b + i, b0, b1);
                    Store8(dst + i, SynetFloatBinary<O>(a0, b0), SynetFloatBinary<O>(a0, b1));
                }
                for (; i < sizeF; i += F)
                {
                    __m128 b0;
                    Load4(b + i, b0);
                    Store4(dst + i, SynetFloatBinary<O>(a0, b0));
                }
                if (i < size)
                {
                    size_t tail = size - i;
                    Store<D>(dst + i, SynetFloatBinary<O>(a0, Load<B>(b + i, tail)), tail);
                }
            }
        }

        template<SimdSynetFloatBinaryOperationType O, typename A, typename B, typename D, UniversalType U>
        static void SynetFloatBinaryAny(const A* a, const size_t* aSteps, const B* b, const size_t* bSteps, D* dst, const size_t* dstSteps, const size_t* dstShape, size_t count)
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
            : Base::SynetFloatBinaryOperationUniversal(p)
        {
            UniversalPtr universal = NULL;
            if (_aSteps.back() == 0)
                universal = GetUniversal<Universal1N>(p.op, p.aType, p.bType, p.dType);
            else if (_bSteps.back() == 0)
                universal = GetUniversal<UniversalN1>(p.op, p.aType, p.bType, p.dType);
            else
                universal = GetUniversal<UniversalNN>(p.op, p.aType, p.bType, p.dType);
            if (universal)
                _universal = universal;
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
