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
#if defined(SIMD_SVE2_ENABLE) && defined(SIMD_SYNET_ENABLE)
    namespace Sve2
    {
        template<SimdSynetFloatBinaryOperationType O> SIMD_INLINE svfloat32_t SynetFloatBinary(const svbool_t& mask, svfloat32_t a, svfloat32_t b);

        template<> SIMD_INLINE svfloat32_t SynetFloatBinary<SimdSynetFloatBinaryOperationAdd>(const svbool_t& mask, svfloat32_t a, svfloat32_t b)
        {
            return svadd_f32_x(mask, a, b);
        }

        template<> SIMD_INLINE svfloat32_t SynetFloatBinary<SimdSynetFloatBinaryOperationMul>(const svbool_t& mask, svfloat32_t a, svfloat32_t b)
        {
            return svmul_f32_x(mask, a, b);
        }

        template<> SIMD_INLINE svfloat32_t SynetFloatBinary<SimdSynetFloatBinaryOperationSub>(const svbool_t& mask, svfloat32_t a, svfloat32_t b)
        {
            return svsub_f32_x(mask, a, b);
        }

        template<> SIMD_INLINE svfloat32_t SynetFloatBinary<SimdSynetFloatBinaryOperationDiv>(const svbool_t& mask, svfloat32_t a, svfloat32_t b)
        {
            return svdiv_f32_x(mask, a, b);
        }

        //-------------------------------------------------------------------------------------------------

        SIMD_INLINE svuint32_t Float32ToBFloat16(svfloat32_t value, const svbool_t& mask)
        {
            svuint32_t bits = svreinterpret_u32_f32(value);
            svuint32_t round = svadd_n_u32_x(mask, svand_n_u32_x(mask, svlsr_n_u32_x(mask, bits, Base::Bf16::SHIFT), 1), Base::Bf16::ROUND);
            return svlsr_n_u32_x(mask, svadd_u32_x(mask, bits, round), Base::Bf16::SHIFT);
        }

        SIMD_INLINE svfloat32_t BFloat16ToFloat32(svuint32_t value, const svbool_t& mask)
        {
            return svreinterpret_f32_u32(svlsl_n_u32_x(mask, value, Base::Bf16::SHIFT));
        }

        //-------------------------------------------------------------------------------------------------

        template<typename T> SIMD_INLINE svfloat32_t LoadF(const T* src, const svbool_t& mask);

        template<> SIMD_INLINE svfloat32_t LoadF(const float* src, const svbool_t& mask)
        {
            return svld1_f32(mask, src);
        }

        template<> SIMD_INLINE svfloat32_t LoadF(const uint16_t* src, const svbool_t& mask)
        {
            return BFloat16ToFloat32(svld1uh_u32(mask, src), mask);
        }

        template<> SIMD_INLINE svfloat32_t LoadF(const int16_t* src, const svbool_t& mask)
        {
#if defined(SIMD_NEON_FP16_ENABLE)
            svuint32_t bits = svld1uh_u32(mask, (const uint16_t*)src);
            return svcvt_f32_f16_x(mask, svreinterpret_f16_u32(bits));
#else
            float tmp[64];
            size_t n = svcntp_b32(svptrue_b32(), mask);
            for (size_t i = 0; i < n; ++i)
                tmp[i] = Base::Float16ToFloat32((uint16_t)src[i]);
            return svld1_f32(mask, tmp);
#endif
        }

        template<typename T> SIMD_INLINE void StoreF(T* dst, const svbool_t& mask, svfloat32_t value);

        template<> SIMD_INLINE void StoreF(float* dst, const svbool_t& mask, svfloat32_t value)
        {
            svst1_f32(mask, dst, value);
        }

        template<> SIMD_INLINE void StoreF(uint16_t* dst, const svbool_t& mask, svfloat32_t value)
        {
            svst1h_u32(mask, dst, Float32ToBFloat16(value, mask));
        }

        template<> SIMD_INLINE void StoreF(int16_t* dst, const svbool_t& mask, svfloat32_t value)
        {
#if defined(SIMD_NEON_FP16_ENABLE)
            svst1h_u32(mask, (uint16_t*)dst, svreinterpret_u32_f16(svcvt_f16_f32_x(mask, value)));
#else
            float tmp[64];
            uint16_t half[64];
            svst1_f32(mask, tmp, value);
            size_t n = svcntp_b32(svptrue_b32(), mask);
            for (size_t i = 0; i < n; ++i)
                half[i] = Base::Float32ToFloat16(tmp[i]);
            svst1h_u32(mask, (uint16_t*)dst, svld1uh_u32(mask, half));
#endif
        }

        template<typename T> SIMD_INLINE svfloat32_t Load1(const T* src);

        template<> SIMD_INLINE svfloat32_t Load1(const float* src)
        {
            return svdup_n_f32(src[0]);
        }

        template<> SIMD_INLINE svfloat32_t Load1(const uint16_t* src)
        {
            return svdup_n_f32(Base::BFloat16ToFloat32(src[0]));
        }

        template<> SIMD_INLINE svfloat32_t Load1(const int16_t* src)
        {
#if defined(SIMD_NEON_FP16_ENABLE)
            return svcvt_f32_f16_x(svptrue_b32(), svreinterpret_f16_u16(svdup_n_u16((uint16_t)src[0])));
#else
            return svdup_n_f32(Base::Float16ToFloat32((uint16_t)src[0]));
#endif
        }

        //-------------------------------------------------------------------------------------------------

        template<typename T> SIMD_INLINE void LoadH(const T* src, svfloat32_t& d0, svfloat32_t& d1);

        template<> SIMD_INLINE void LoadH(const float* src, svfloat32_t& d0, svfloat32_t& d1)
        {
            size_t F = svcntw();
            const svbool_t body = svptrue_b32();
            d0 = svld1_f32(body, src + 0);
            d1 = svld1_f32(body, src + F);
        }

        template<> SIMD_INLINE void LoadH(const uint16_t* src, svfloat32_t& d0, svfloat32_t& d1)
        {
            svuint16_t v = svld1_u16(svptrue_b16(), src);
            svuint16_t zero = svdup_n_u16(0);
            d0 = svreinterpret_f32_u16(svzip1_u16(zero, v));
            d1 = svreinterpret_f32_u16(svzip2_u16(zero, v));
        }

        template<> SIMD_INLINE void LoadH(const int16_t* src, svfloat32_t& d0, svfloat32_t& d1)
        {
#if defined(SIMD_NEON_FP16_ENABLE)
            const svbool_t body = svptrue_b32();
            svfloat16_t v = svreinterpret_f16_u16(svld1_u16(svptrue_b16(), (const uint16_t*)src));
            svfloat32_t even = svcvt_f32_f16_x(body, v);
            svfloat32_t odd = svcvtlt_f32_f16_x(body, v);
            d0 = svzip1_f32(even, odd);
            d1 = svzip2_f32(even, odd);
#else
            size_t F = svcntw();
            const svbool_t body = svptrue_b32();
            d0 = LoadF(src + 0, body);
            d1 = LoadF(src + F, body);
#endif
        }

        template<typename T> SIMD_INLINE void StoreH(T* dst, svfloat32_t d0, svfloat32_t d1);

        template<> SIMD_INLINE void StoreH(float* dst, svfloat32_t d0, svfloat32_t d1)
        {
            size_t F = svcntw();
            const svbool_t body = svptrue_b32();
            svst1_f32(body, dst + 0, d0);
            svst1_f32(body, dst + F, d1);
        }

        template<> SIMD_INLINE void StoreH(uint16_t* dst, svfloat32_t d0, svfloat32_t d1)
        {
            const svbool_t body = svptrue_b32();
            svuint16_t lo = svreinterpret_u16_u32(Float32ToBFloat16(d0, body));
            svuint16_t hi = svreinterpret_u16_u32(Float32ToBFloat16(d1, body));
            svst1_u16(svptrue_b16(), dst, svuzp1_u16(lo, hi));
        }

        template<> SIMD_INLINE void StoreH(int16_t* dst, svfloat32_t d0, svfloat32_t d1)
        {
#if defined(SIMD_NEON_FP16_ENABLE)
            const svbool_t body = svptrue_b32();
            svuint16_t lo = svreinterpret_u16_f16(svcvt_f16_f32_x(body, d0));
            svuint16_t hi = svreinterpret_u16_f16(svcvt_f16_f32_x(body, d1));
            svst1_u16(svptrue_b16(), (uint16_t*)dst, svuzp1_u16(lo, hi));
#else
            size_t F = svcntw();
            const svbool_t body = svptrue_b32();
            StoreF(dst + 0, body, d0);
            StoreF(dst + F, body, d1);
#endif
        }

        //-------------------------------------------------------------------------------------------------

        template<SimdSynetFloatBinaryOperationType O, typename A, typename B, typename D, UniversalType U>
        SIMD_INLINE void SynetFloatBinaryH(const A* a, const B* b, D* dst, svfloat32_t broadcast)
        {
            const svbool_t body = svptrue_b32();
            svfloat32_t a0, a1, b0, b1;
            if (U == Universal1N)
                a0 = a1 = broadcast;
            else
                LoadH(a, a0, a1);
            if (U == UniversalN1)
                b0 = b1 = broadcast;
            else
                LoadH(b, b0, b1);
            StoreH(dst, SynetFloatBinary<O>(body, a0, b0), SynetFloatBinary<O>(body, a1, b1));
        }

        template<SimdSynetFloatBinaryOperationType O, typename A, typename B, typename D, UniversalType U>
        SIMD_INLINE void SynetFloatBinaryF(const A* a, const B* b, D* dst, const svbool_t& mask, svfloat32_t broadcast)
        {
            svfloat32_t va = U == Universal1N ? broadcast : LoadF(a, mask);
            svfloat32_t vb = U == UniversalN1 ? broadcast : LoadF(b, mask);
            StoreF(dst, mask, SynetFloatBinary<O>(mask, va, vb));
        }

        template<SimdSynetFloatBinaryOperationType O, typename A, typename B, typename D, UniversalType U> SIMD_INLINE void SynetFloatBinaryLast(const A* a, const B* b, size_t size, D* dst)
        {
            size_t F = svcntw(), H = 2 * F, DH = 2 * H, i = 0;
            svfloat32_t broadcast = svdup_n_f32(0.0f);
            if (U == UniversalN1)
                broadcast = Load1(b);
            else if (U == Universal1N)
                broadcast = Load1(a);
            for (; i + DH <= size; i += DH)
            {
                SynetFloatBinaryH<O, A, B, D, U>(a + i + 0 * H, b + i + 0 * H, dst + i + 0 * H, broadcast);
                SynetFloatBinaryH<O, A, B, D, U>(a + i + 1 * H, b + i + 1 * H, dst + i + 1 * H, broadcast);
            }
            for (; i + H <= size; i += H)
                SynetFloatBinaryH<O, A, B, D, U>(a + i, b + i, dst + i, broadcast);
            for (; i < size; i += F)
                SynetFloatBinaryF<O, A, B, D, U>(a + i, b + i, dst + i, svwhilelt_b32(i, size), broadcast);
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
