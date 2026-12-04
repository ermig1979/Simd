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
#if defined(_MSC_VER) && !defined(__clang__) && !defined(__AVX512FP16__) && _MSC_VER >= 1933
#define __AVX512FP16__
#endif

#include "Simd/SimdSynetFloatBinaryOperation.h"
#include "Simd/SimdCpu.h"

namespace Simd
{
#if (defined(SIMD_AMXBF16_ENABLE) || (defined(SIMD_AVX512BW_ENABLE) && defined(SIMD_AMX_EMULATE))) && defined(SIMD_SYNET_ENABLE)
    namespace AmxBf16
    {
#if defined(__AVX512FP16__)
        template<SimdSynetFloatBinaryOperationType O> SIMD_INLINE __m512h SynetFloatBinary(__m512h a, __m512h b);

        template<> SIMD_INLINE __m512h SynetFloatBinary<SimdSynetFloatBinaryOperationAdd>(__m512h a, __m512h b)
        {
            return _mm512_add_ph(a, b);
        }

        template<> SIMD_INLINE __m512h SynetFloatBinary<SimdSynetFloatBinaryOperationMul>(__m512h a, __m512h b)
        {
            return _mm512_mul_ph(a, b);
        }

        template<> SIMD_INLINE __m512h SynetFloatBinary<SimdSynetFloatBinaryOperationSub>(__m512h a, __m512h b)
        {
            return _mm512_sub_ph(a, b);
        }

        template<> SIMD_INLINE __m512h SynetFloatBinary<SimdSynetFloatBinaryOperationDiv>(__m512h a, __m512h b)
        {
            return _mm512_div_ph(a, b);
        }

        template<SimdSynetFloatBinaryOperationType O> SIMD_INLINE __m512h SynetFloatBinary(__mmask32 mask, __m512h a, __m512h b);

        template<> SIMD_INLINE __m512h SynetFloatBinary<SimdSynetFloatBinaryOperationAdd>(__mmask32 mask, __m512h a, __m512h b)
        {
            return _mm512_maskz_add_ph(mask, a, b);
        }

        template<> SIMD_INLINE __m512h SynetFloatBinary<SimdSynetFloatBinaryOperationMul>(__mmask32 mask, __m512h a, __m512h b)
        {
            return _mm512_maskz_mul_ph(mask, a, b);
        }

        template<> SIMD_INLINE __m512h SynetFloatBinary<SimdSynetFloatBinaryOperationSub>(__mmask32 mask, __m512h a, __m512h b)
        {
            return _mm512_maskz_sub_ph(mask, a, b);
        }

        template<> SIMD_INLINE __m512h SynetFloatBinary<SimdSynetFloatBinaryOperationDiv>(__mmask32 mask, __m512h a, __m512h b)
        {
            return _mm512_maskz_div_ph(mask, a, b);
        }

        SIMD_INLINE __m512h Load(const int16_t* src)
        {
            return _mm512_loadu_ph(src);
        }

        SIMD_INLINE __m512h LoadMask(const int16_t* src, __mmask32 tail)
        {
            return _mm512_castsi512_ph(_mm512_maskz_loadu_epi16(tail, src));
        }

        SIMD_INLINE __m512h Load1(const int16_t* src)
        {
            return _mm512_castsi512_ph(_mm512_set1_epi16(src[0]));
        }

        SIMD_INLINE void Store(int16_t* dst, __m512h value)
        {
            _mm512_storeu_ph(dst, value);
        }

        SIMD_INLINE void StoreMask(int16_t* dst, __m512h value, __mmask32 tail)
        {
            _mm512_mask_storeu_epi16(dst, tail, _mm512_castph_si512(value));
        }

        //-------------------------------------------------------------------------------------------------

        template<SimdSynetFloatBinaryOperationType O, UniversalType U> SIMD_INLINE void SynetFloatBinaryLast(const int16_t* a, const int16_t* b, size_t size, int16_t* dst)
        {
            size_t sizeQF = AlignLo(size, QF), sizeDF = AlignLo(size, DF), i = 0;
            if (U == UniversalNN)
            {
                for (; i < sizeQF; i += QF)
                {
                    Store(dst + i, SynetFloatBinary<O>(Load(a + i), Load(b + i)));
                    Store(dst + i + DF, SynetFloatBinary<O>(Load(a + i + DF), Load(b + i + DF)));
                }
                for (; i < sizeDF; i += DF)
                    Store(dst + i, SynetFloatBinary<O>(Load(a + i), Load(b + i)));
                if (i < size)
                {
                    __mmask32 tail = TailMask32(size - i);
                    StoreMask(dst + i, SynetFloatBinary<O>(tail, LoadMask(a + i, tail), LoadMask(b + i, tail)), tail);
                }
            }
            else if (U == UniversalN1)
            {
                __m512h b0 = Load1(b);
                for (; i < sizeQF; i += QF)
                {
                    Store(dst + i, SynetFloatBinary<O>(Load(a + i), b0));
                    Store(dst + i + DF, SynetFloatBinary<O>(Load(a + i + DF), b0));
                }
                for (; i < sizeDF; i += DF)
                    Store(dst + i, SynetFloatBinary<O>(Load(a + i), b0));
                if (i < size)
                {
                    __mmask32 tail = TailMask32(size - i);
                    StoreMask(dst + i, SynetFloatBinary<O>(tail, LoadMask(a + i, tail), b0), tail);
                }
            }
            else if (U == Universal1N)
            {
                __m512h a0 = Load1(a);
                for (; i < sizeQF; i += QF)
                {
                    Store(dst + i, SynetFloatBinary<O>(a0, Load(b + i)));
                    Store(dst + i + DF, SynetFloatBinary<O>(a0, Load(b + i + DF)));
                }
                for (; i < sizeDF; i += DF)
                    Store(dst + i, SynetFloatBinary<O>(a0, Load(b + i)));
                if (i < size)
                {
                    __mmask32 tail = TailMask32(size - i);
                    StoreMask(dst + i, SynetFloatBinary<O>(tail, a0, LoadMask(b + i, tail)), tail);
                }
            }
        }

        template<SimdSynetFloatBinaryOperationType O, UniversalType U>
        static void SynetFloatBinaryAny(const int16_t* a, const size_t* aSteps, const int16_t* b, const size_t* bSteps, int16_t* dst, const size_t* dstSteps, const size_t* dstShape, size_t count)
        {
            if (count == 1)
            {
                SynetFloatBinaryLast<O, U>(a, b, dstShape[0], dst);
            }
            else
            {
                size_t size = dstShape[0], aStep = aSteps[0], bStep = bSteps[0], dstStep = dstSteps[0];
                for (size_t i = 0; i < size; ++i)
                {
                    SynetFloatBinaryAny<O, U>(a, aSteps + 1, b, bSteps + 1, dst, dstSteps + 1, dstShape + 1, count - 1);
                    a += aStep;
                    b += bStep;
                    dst += dstStep;
                }
            }
        }

        template<SimdSynetFloatBinaryOperationType O, UniversalType U>
        static void SynetFloatBinaryUniversal(const uint8_t* a, const size_t* aSteps, const uint8_t* b, const size_t* bSteps, uint8_t* dst, const size_t* dstSteps, const size_t* dstShape, size_t count)
        {
            SynetFloatBinaryAny<O, U>((const int16_t*)a, aSteps, (const int16_t*)b, bSteps, (int16_t*)dst, dstSteps, dstShape, count);
        }

        template<UniversalType U> static SynetFloatBinaryOperationUniversal::UniversalPtr GetUniversal(SimdSynetFloatBinaryOperationType op)
        {
            switch (op)
            {
            case SimdSynetFloatBinaryOperationAdd: return SynetFloatBinaryUniversal<SimdSynetFloatBinaryOperationAdd, U>;
            case SimdSynetFloatBinaryOperationMul: return SynetFloatBinaryUniversal<SimdSynetFloatBinaryOperationMul, U>;
            case SimdSynetFloatBinaryOperationSub: return SynetFloatBinaryUniversal<SimdSynetFloatBinaryOperationSub, U>;
            case SimdSynetFloatBinaryOperationDiv: return SynetFloatBinaryUniversal<SimdSynetFloatBinaryOperationDiv, U>;
            default:
                return NULL;
            }
        }

        static bool SynetFloatBinaryUseFp16()
        {
#if defined(SIMD_AMX_EMULATE)
            return Base::CheckBit(7, 0, Cpuid::Edx, Cpuid::AVX512_FP16);
#else
            return true;
#endif
        }
#endif

        //-------------------------------------------------------------------------------------------------

        SynetFloatBinaryOperationUniversal::SynetFloatBinaryOperationUniversal(const FloatBinaryOperationParam& p)
            : Avx512bw::SynetFloatBinaryOperationUniversal(p)
        {
#if defined(__AVX512FP16__)
            if (SynetFloatBinaryUseFp16() && p.aType == SimdTensorData16f && p.bType == SimdTensorData16f && p.dType == SimdTensorData16f)
            {
                UniversalPtr universal = NULL;
                if (_aSteps.back() == 0)
                    universal = GetUniversal<Universal1N>(p.op);
                else if (_bSteps.back() == 0)
                    universal = GetUniversal<UniversalN1>(p.op);
                else
                    universal = GetUniversal<UniversalNN>(p.op);
                if (universal)
                    _universal = universal;
            }
#endif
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
