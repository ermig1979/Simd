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
#if defined(SIMD_NEON_ENABLE) && defined(SIMD_SYNET_ENABLE)
    namespace Neon
    {
        template<SimdSynetFloatBinaryOperationType O> SIMD_INLINE float32x4_t SynetFloatBinary(float32x4_t a, float32x4_t b);

        template<> SIMD_INLINE float32x4_t SynetFloatBinary<SimdSynetFloatBinaryOperationAdd>(float32x4_t a, float32x4_t b)
        {
            return vaddq_f32(a, b);
        }

        template<> SIMD_INLINE float32x4_t SynetFloatBinary<SimdSynetFloatBinaryOperationMul>(float32x4_t a, float32x4_t b)
        {
            return vmulq_f32(a, b);
        }

        template<> SIMD_INLINE float32x4_t SynetFloatBinary<SimdSynetFloatBinaryOperationSub>(float32x4_t a, float32x4_t b)
        {
            return vsubq_f32(a, b);
        }

        template<> SIMD_INLINE float32x4_t SynetFloatBinary<SimdSynetFloatBinaryOperationDiv>(float32x4_t a, float32x4_t b)
        {
#ifdef SIMD_ARM64_ENABLE
            return vdivq_f32(a, b);
#else
            return Div<SIMD_NEON_RCP_ITER>(a, b);
#endif
        }

        //-------------------------------------------------------------------------------------------------

        SIMD_INLINE float32x4_t BFloat16ToFloat32(uint16x4_t value)
        {
            return BFloat16ToFloat32(vmovl_u16(value));
        }

        SIMD_INLINE uint16x8_t Float32ToBFloat16(float32x4_t lo, float32x4_t hi)
        {
            return vcombine_u16(vmovn_u32(Float32ToBFloat16(lo)), vmovn_u32(Float32ToBFloat16(hi)));
        }

        SIMD_INLINE float32x4_t Float16ToFloat32(uint16x4_t value)
        {
#if defined(SIMD_NEON_FP16_ENABLE)
            return vcvt_f32_f16(vreinterpret_f16_u16(value));
#else
            float d[4];
            d[0] = Base::Float16ToFloat32(vget_lane_u16(value, 0));
            d[1] = Base::Float16ToFloat32(vget_lane_u16(value, 1));
            d[2] = Base::Float16ToFloat32(vget_lane_u16(value, 2));
            d[3] = Base::Float16ToFloat32(vget_lane_u16(value, 3));
            return vld1q_f32(d);
#endif
        }

        SIMD_INLINE uint16x4_t Float32ToFloat16(float32x4_t value)
        {
#if defined(SIMD_NEON_FP16_ENABLE)
            return vreinterpret_u16_f16(vcvt_f16_f32(value));
#else
            float s[4];
            uint16_t d[4];
            vst1q_f32(s, value);
            d[0] = Base::Float32ToFloat16(s[0]);
            d[1] = Base::Float32ToFloat16(s[1]);
            d[2] = Base::Float32ToFloat16(s[2]);
            d[3] = Base::Float32ToFloat16(s[3]);
            return vld1_u16(d);
#endif
        }

        SIMD_INLINE uint16x8_t Float32ToFloat16(float32x4_t lo, float32x4_t hi)
        {
            return vcombine_u16(Float32ToFloat16(lo), Float32ToFloat16(hi));
        }

        //-------------------------------------------------------------------------------------------------

        template<typename T> SIMD_INLINE void Load8(const T* src, float32x4_t& d0, float32x4_t& d1);

        template<> SIMD_INLINE void Load8(const float* src, float32x4_t& d0, float32x4_t& d1)
        {
            d0 = vld1q_f32(src + 0);
            d1 = vld1q_f32(src + F);
        }

        template<> SIMD_INLINE void Load8(const uint16_t* src, float32x4_t& d0, float32x4_t& d1)
        {
            uint16x8_t v = vld1q_u16(src);
            d0 = BFloat16ToFloat32(vget_low_u16(v));
            d1 = BFloat16ToFloat32(vget_high_u16(v));
        }

        template<> SIMD_INLINE void Load8(const int16_t* src, float32x4_t& d0, float32x4_t& d1)
        {
            uint16x8_t v = vld1q_u16((const uint16_t*)src);
            d0 = Float16ToFloat32(vget_low_u16(v));
            d1 = Float16ToFloat32(vget_high_u16(v));
        }

        template<typename T> SIMD_INLINE void Load4(const T* src, float32x4_t& d0);

        template<> SIMD_INLINE void Load4(const float* src, float32x4_t& d0)
        {
            d0 = vld1q_f32(src);
        }

        template<> SIMD_INLINE void Load4(const uint16_t* src, float32x4_t& d0)
        {
            d0 = BFloat16ToFloat32(vld1_u16(src));
        }

        template<> SIMD_INLINE void Load4(const int16_t* src, float32x4_t& d0)
        {
            d0 = Float16ToFloat32(vld1_u16((const uint16_t*)src));
        }

        template<typename T> SIMD_INLINE float32x4_t Load1(const T* src);

        template<> SIMD_INLINE float32x4_t Load1(const float* src)
        {
            return vld1q_dup_f32(src);
        }

        template<> SIMD_INLINE float32x4_t Load1(const uint16_t* src)
        {
            return vdupq_n_f32(Base::BFloat16ToFloat32(src[0]));
        }

        template<> SIMD_INLINE float32x4_t Load1(const int16_t* src)
        {
#if defined(SIMD_NEON_FP16_ENABLE)
            return vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16((uint16_t)src[0])));
#else
            return vdupq_n_f32(Base::Float16ToFloat32((uint16_t)src[0]));
#endif
        }

        template<typename T> SIMD_INLINE void Store8(T* dst, float32x4_t d0, float32x4_t d1);

        template<> SIMD_INLINE void Store8(float* dst, float32x4_t d0, float32x4_t d1)
        {
            vst1q_f32(dst + 0, d0);
            vst1q_f32(dst + F, d1);
        }

        template<> SIMD_INLINE void Store8(uint16_t* dst, float32x4_t d0, float32x4_t d1)
        {
            vst1q_u16(dst, Float32ToBFloat16(d0, d1));
        }

        template<> SIMD_INLINE void Store8(int16_t* dst, float32x4_t d0, float32x4_t d1)
        {
            vst1q_u16((uint16_t*)dst, Float32ToFloat16(d0, d1));
        }

        template<typename T> SIMD_INLINE void Store4(T* dst, float32x4_t d0);

        template<> SIMD_INLINE void Store4(float* dst, float32x4_t d0)
        {
            vst1q_f32(dst, d0);
        }

        template<> SIMD_INLINE void Store4(uint16_t* dst, float32x4_t d0)
        {
            vst1_u16(dst, vmovn_u32(Float32ToBFloat16(d0)));
        }

        template<> SIMD_INLINE void Store4(int16_t* dst, float32x4_t d0)
        {
            vst1_u16((uint16_t*)dst, Float32ToFloat16(d0));
        }

        template<typename T> SIMD_INLINE float32x4_t Load(const T* src, size_t size);

        template<> SIMD_INLINE float32x4_t Load<float>(const float* src, size_t size)
        {
            return Load(src, size);
        }

        template<> SIMD_INLINE float32x4_t Load<uint16_t>(const uint16_t* src, size_t size)
        {
            return BFloat16ToFloat32(LoadHalf(src, size));
        }

        template<> SIMD_INLINE float32x4_t Load<int16_t>(const int16_t* src, size_t size)
        {
            return Float16ToFloat32(LoadHalf((const uint16_t*)src, size));
        }

        template<typename T> SIMD_INLINE void Store(T* dst, float32x4_t value, size_t size);

        template<> SIMD_INLINE void Store<float>(float* dst, float32x4_t value, size_t size)
        {
            Store(dst, value, size);
        }

        template<> SIMD_INLINE void Store<uint16_t>(uint16_t* dst, float32x4_t value, size_t size)
        {
            Store(dst, vmovn_u32(Float32ToBFloat16(value)), size);
        }

        template<> SIMD_INLINE void Store<int16_t>(int16_t* dst, float32x4_t value, size_t size)
        {
            Store((uint16_t*)dst, Float32ToFloat16(value), size);
        }

        //-------------------------------------------------------------------------------------------------

        template<SimdSynetFloatBinaryOperationType O, typename A, typename B, typename D, UniversalType U> SIMD_INLINE void SynetFloatBinaryLast(const A* a, const B* b, size_t size, D* dst)
        {
            size_t sizeDF = AlignLo(size, DF), sizeF = AlignLo(size, F), i = 0;
            if (U == UniversalNN)
            {
                for (; i < sizeDF; i += DF)
                {
                    float32x4_t a0, a1, b0, b1;
                    Load8(a + i, a0, a1);
                    Load8(b + i, b0, b1);
                    Store8(dst + i, SynetFloatBinary<O>(a0, b0), SynetFloatBinary<O>(a1, b1));
                }
                for (; i < sizeF; i += F)
                {
                    float32x4_t a0, b0;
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
                float32x4_t b0 = Load1(b);
                for (; i < sizeDF; i += DF)
                {
                    float32x4_t a0, a1;
                    Load8(a + i, a0, a1);
                    Store8(dst + i, SynetFloatBinary<O>(a0, b0), SynetFloatBinary<O>(a1, b0));
                }
                for (; i < sizeF; i += F)
                {
                    float32x4_t a0;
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
                float32x4_t a0 = Load1(a);
                for (; i < sizeDF; i += DF)
                {
                    float32x4_t b0, b1;
                    Load8(b + i, b0, b1);
                    Store8(dst + i, SynetFloatBinary<O>(a0, b0), SynetFloatBinary<O>(a0, b1));
                }
                for (; i < sizeF; i += F)
                {
                    float32x4_t b0;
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
