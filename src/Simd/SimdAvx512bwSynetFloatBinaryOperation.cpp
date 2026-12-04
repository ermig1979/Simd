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
#if defined(SIMD_AVX512BW_ENABLE) && defined(SIMD_SYNET_ENABLE)
    namespace Avx512bw
    {
        template<SimdSynetFloatBinaryOperationType O> SIMD_INLINE __m512 SynetFloatBinary(__m512 a, __m512 b);

        template<> SIMD_INLINE __m512 SynetFloatBinary<SimdSynetFloatBinaryOperationAdd>(__m512 a, __m512 b)
        {
            return _mm512_add_ps(a, b);
        }

        template<> SIMD_INLINE __m512 SynetFloatBinary<SimdSynetFloatBinaryOperationMul>(__m512 a, __m512 b)
        {
            return _mm512_mul_ps(a, b);
        }

        template<> SIMD_INLINE __m512 SynetFloatBinary<SimdSynetFloatBinaryOperationSub>(__m512 a, __m512 b)
        {
            return _mm512_sub_ps(a, b);
        }

        template<> SIMD_INLINE __m512 SynetFloatBinary<SimdSynetFloatBinaryOperationDiv>(__m512 a, __m512 b)
        {
            return _mm512_div_ps(a, b);
        }

        template<SimdSynetFloatBinaryOperationType O> SIMD_INLINE __m512 SynetFloatBinary(__mmask16 mask, __m512 a, __m512 b);

        template<> SIMD_INLINE __m512 SynetFloatBinary<SimdSynetFloatBinaryOperationAdd>(__mmask16 mask, __m512 a, __m512 b)
        {
            return _mm512_maskz_add_ps(mask, a, b);
        }

        template<> SIMD_INLINE __m512 SynetFloatBinary<SimdSynetFloatBinaryOperationMul>(__mmask16 mask, __m512 a, __m512 b)
        {
            return _mm512_maskz_mul_ps(mask, a, b);
        }

        template<> SIMD_INLINE __m512 SynetFloatBinary<SimdSynetFloatBinaryOperationSub>(__mmask16 mask, __m512 a, __m512 b)
        {
            return _mm512_maskz_sub_ps(mask, a, b);
        }

        template<> SIMD_INLINE __m512 SynetFloatBinary<SimdSynetFloatBinaryOperationDiv>(__mmask16 mask, __m512 a, __m512 b)
        {
            return _mm512_maskz_div_ps(mask, a, b);
        }

        //-------------------------------------------------------------------------------------------------

        template<typename T> SIMD_INLINE void Load32(const T* src, __m512& d0, __m512& d1);

        template<> SIMD_INLINE void Load32(const float* src, __m512& d0, __m512& d1)
        {
            d0 = _mm512_loadu_ps(src + 0);
            d1 = _mm512_loadu_ps(src + F);
        }

        template<> SIMD_INLINE void Load32(const uint16_t* src, __m512& d0, __m512& d1)
        {
            __m512i v = _mm512_loadu_si512(src);
            d0 = BFloat16ToFloat32<0>(v);
            d1 = BFloat16ToFloat32<1>(v);
        }

        template<> SIMD_INLINE void Load32(const int16_t* src, __m512& d0, __m512& d1)
        {
            __m512i v = _mm512_loadu_si512(src);
            d0 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(v, 0));
            d1 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(v, 1));
        }

        template<typename T> SIMD_INLINE void Load16(const T* src, __m512& d0);

        template<> SIMD_INLINE void Load16(const float* src, __m512& d0)
        {
            d0 = _mm512_loadu_ps(src);
        }

        template<> SIMD_INLINE void Load16(const uint16_t* src, __m512& d0)
        {
            d0 = BFloat16ToFloat32(_mm256_loadu_si256((const __m256i*)src));
        }

        template<> SIMD_INLINE void Load16(const int16_t* src, __m512& d0)
        {
            d0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)src));
        }

        template<typename T> SIMD_INLINE __m512 LoadMask(const T* src, __mmask16 tail);

        template<> SIMD_INLINE __m512 LoadMask(const float* src, __mmask16 tail)
        {
            return _mm512_maskz_loadu_ps(tail, src);
        }

        template<> SIMD_INLINE __m512 LoadMask(const uint16_t* src, __mmask16 tail)
        {
            return BFloat16ToFloat32(_mm256_maskz_loadu_epi16(tail, src));
        }

        template<> SIMD_INLINE __m512 LoadMask(const int16_t* src, __mmask16 tail)
        {
            return _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(tail, (const uint16_t*)src));
        }

        template<typename T> SIMD_INLINE __m512 Load1(const T* src);

        template<> SIMD_INLINE __m512 Load1(const float* src)
        {
            return _mm512_set1_ps(src[0]);
        }

        template<> SIMD_INLINE __m512 Load1(const uint16_t* src)
        {
            return _mm512_set1_ps(Base::BFloat16ToFloat32(src[0]));
        }

        template<> SIMD_INLINE __m512 Load1(const int16_t* src)
        {
            return _mm512_set1_ps(Base::Float16ToFloat32((uint16_t)src[0]));
        }

        template<typename T> SIMD_INLINE void Store32(T* dst, __m512 d0, __m512 d1);

        template<> SIMD_INLINE void Store32(float* dst, __m512 d0, __m512 d1)
        {
            _mm512_storeu_ps(dst + 0, d0);
            _mm512_storeu_ps(dst + F, d1);
        }

        template<> SIMD_INLINE void Store32(uint16_t* dst, __m512 d0, __m512 d1)
        {
            _mm512_storeu_si512(dst, Float32ToBFloat16(d0, d1));
        }

        template<> SIMD_INLINE void Store32(int16_t* dst, __m512 d0, __m512 d1)
        {
            __m256i lo = _mm512_cvtps_ph(d0, 0);
            __m256i hi = _mm512_cvtps_ph(d1, 0);
            _mm512_storeu_si512(dst, _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1));
        }

        template<typename T> SIMD_INLINE void Store16(T* dst, __m512 d0);

        template<> SIMD_INLINE void Store16(float* dst, __m512 d0)
        {
            _mm512_storeu_ps(dst, d0);
        }

        template<> SIMD_INLINE void Store16(uint16_t* dst, __m512 d0)
        {
            _mm256_storeu_si256((__m256i*)dst, PackFloat32ToBFloat16(d0));
        }

        template<> SIMD_INLINE void Store16(int16_t* dst, __m512 d0)
        {
            _mm256_storeu_si256((__m256i*)dst, _mm512_cvtps_ph(d0, 0));
        }

        template<typename T> SIMD_INLINE void StoreMask(T* dst, __m512 value, __mmask16 tail);

        template<> SIMD_INLINE void StoreMask(float* dst, __m512 value, __mmask16 tail)
        {
            _mm512_mask_storeu_ps(dst, tail, value);
        }

        template<> SIMD_INLINE void StoreMask(uint16_t* dst, __m512 value, __mmask16 tail)
        {
            _mm256_mask_storeu_epi16(dst, tail, PackFloat32ToBFloat16(value));
        }

        template<> SIMD_INLINE void StoreMask(int16_t* dst, __m512 value, __mmask16 tail)
        {
            _mm256_mask_storeu_epi16((uint16_t*)dst, tail, _mm512_cvtps_ph(value, 0));
        }

        //-------------------------------------------------------------------------------------------------

        template<SimdSynetFloatBinaryOperationType O, typename A, typename B, typename D, UniversalType U> SIMD_INLINE void SynetFloatBinaryLast(const A* a, const B* b, size_t size, D* dst)
        {
            size_t sizeDF = AlignLo(size, DF), sizeF = AlignLo(size, F), i = 0;
            if (U == UniversalNN)
            {
                for (; i < sizeDF; i += DF)
                {
                    __m512 a0, a1, b0, b1;
                    Load32(a + i, a0, a1);
                    Load32(b + i, b0, b1);
                    Store32(dst + i, SynetFloatBinary<O>(a0, b0), SynetFloatBinary<O>(a1, b1));
                }
                for (; i < sizeF; i += F)
                {
                    __m512 a0, b0;
                    Load16(a + i, a0);
                    Load16(b + i, b0);
                    Store16(dst + i, SynetFloatBinary<O>(a0, b0));
                }
                if (i < size)
                {
                    __mmask16 tail = TailMask16(size - i);
                    StoreMask(dst + i, SynetFloatBinary<O>(tail, LoadMask(a + i, tail), LoadMask(b + i, tail)), tail);
                }
            }
            else if (U == UniversalN1)
            {
                __m512 b0 = Load1(b);
                for (; i < sizeDF; i += DF)
                {
                    __m512 a0, a1;
                    Load32(a + i, a0, a1);
                    Store32(dst + i, SynetFloatBinary<O>(a0, b0), SynetFloatBinary<O>(a1, b0));
                }
                for (; i < sizeF; i += F)
                {
                    __m512 a0;
                    Load16(a + i, a0);
                    Store16(dst + i, SynetFloatBinary<O>(a0, b0));
                }
                if (i < size)
                {
                    __mmask16 tail = TailMask16(size - i);
                    StoreMask(dst + i, SynetFloatBinary<O>(tail, LoadMask(a + i, tail), b0), tail);
                }
            }
            else if (U == Universal1N)
            {
                __m512 a0 = Load1(a);
                for (; i < sizeDF; i += DF)
                {
                    __m512 b0, b1;
                    Load32(b + i, b0, b1);
                    Store32(dst + i, SynetFloatBinary<O>(a0, b0), SynetFloatBinary<O>(a0, b1));
                }
                for (; i < sizeF; i += F)
                {
                    __m512 b0;
                    Load16(b + i, b0);
                    Store16(dst + i, SynetFloatBinary<O>(a0, b0));
                }
                if (i < size)
                {
                    __mmask16 tail = TailMask16(size - i);
                    StoreMask(dst + i, SynetFloatBinary<O>(tail, a0, LoadMask(b + i, tail)), tail);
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
