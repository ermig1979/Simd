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
#include "Simd/SimdSynetFloatScale.h"
#include "Simd/SimdSynetAdd16bCommon.h"

namespace Simd
{
#if defined(SIMD_AVX2_ENABLE) && defined(SIMD_SYNET_ENABLE) 
    namespace Avx2
    {
        template<class T> SIMD_INLINE void LoadDF(const T* src, __m256& d0, __m256& d1);

        template<> SIMD_INLINE void LoadDF(const float* src, __m256& d0, __m256& d1)
        {
            d0 = _mm256_loadu_ps(src + 0);
            d1 = _mm256_loadu_ps(src + F);
        }

        template<> SIMD_INLINE void LoadDF(const uint16_t* src, __m256& d0, __m256& d1)
        {
            __m256i v = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i*)src), 0xD8);
            d0 = BFloat16ToFloat32<0>(v);
            d1 = BFloat16ToFloat32<1>(v);
        }

        template<> SIMD_INLINE void LoadDF(const int16_t* src, __m256& d0, __m256& d1)
        {
            d0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)src));
            d1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(src + F)));
        }

        template<class T> SIMD_INLINE void StoreDF(T* dst, __m256 d0, __m256 d1);

        template<> SIMD_INLINE void StoreDF(float* dst, __m256 d0, __m256 d1)
        {
            _mm256_storeu_ps(dst + 0, d0);
            _mm256_storeu_ps(dst + F, d1);
        }

        template<> SIMD_INLINE void StoreDF(uint16_t* dst, __m256 d0, __m256 d1)
        {
            _mm256_storeu_si256((__m256i*)dst, Float32ToBFloat16(d0, d1));
        }

        template<> SIMD_INLINE void StoreDF(int16_t* dst, __m256 d0, __m256 d1)
        {
            _mm_storeu_si128((__m128i*)dst, _mm256_cvtps_ph(d0, 0));
            _mm_storeu_si128((__m128i*)(dst + F), _mm256_cvtps_ph(d1, 0));
        }

        //-------------------------------------------------------------------------------------------------

        template <typename S, typename D> SIMD_INLINE void NormBias16bDF(const S* src, const float* norm, const float* bias, D* dst)
        {
            __m256 s0, s1, n0, n1, b0, b1;
            LoadDF(src, s0, s1);
            LoadDF(norm, n0, n1);
            LoadDF(bias, b0, b1);
            StoreDF(dst, _mm256_fmadd_ps(s0, n0, b0), _mm256_fmadd_ps(s1, n1, b1));
        }

        template <> SIMD_INLINE void NormBias16bDF(const float* src, const float* norm, const float* bias, float* dst)
        {
            _mm256_storeu_ps(dst + 0, _mm256_fmadd_ps(_mm256_loadu_ps(src + 0), _mm256_loadu_ps(norm + 0), _mm256_loadu_ps(bias + 0)));
            _mm256_storeu_ps(dst + F, _mm256_fmadd_ps(_mm256_loadu_ps(src + F), _mm256_loadu_ps(norm + F), _mm256_loadu_ps(bias + F)));
        }

        template <> SIMD_INLINE void NormBias16bDF(const uint16_t* src, const float* norm, const float* bias, float* dst)
        {
            __m256i _src = _mm256_permute4x64_epi64(_mm256_loadu_si256((__m256i*)src), 0xD8);
            _mm256_storeu_ps(dst + 0, _mm256_fmadd_ps(BFloat16ToFloat32<0>(_src), _mm256_loadu_ps(norm + 0), _mm256_loadu_ps(bias + 0)));
            _mm256_storeu_ps(dst + F, _mm256_fmadd_ps(BFloat16ToFloat32<1>(_src), _mm256_loadu_ps(norm + F), _mm256_loadu_ps(bias + F)));
        }

        template <> SIMD_INLINE void NormBias16bDF(const float* src, const float* norm, const float* bias, uint16_t* dst)
        {
            __m256 dst0 = _mm256_fmadd_ps(_mm256_loadu_ps(src + 0), _mm256_loadu_ps(norm + 0), _mm256_loadu_ps(bias + 0));
            __m256 dst1 = _mm256_fmadd_ps(_mm256_loadu_ps(src + F), _mm256_loadu_ps(norm + F), _mm256_loadu_ps(bias + F));
            _mm256_storeu_si256((__m256i*)dst, Float32ToBFloat16(dst0, dst1));
        }

        template <> SIMD_INLINE void NormBias16bDF(const uint16_t* src, const float* norm, const float* bias, uint16_t* dst)
        {
            __m256i _src = _mm256_permute4x64_epi64(_mm256_loadu_si256((__m256i*)src), 0xD8);
            __m256 dst0 = _mm256_fmadd_ps(BFloat16ToFloat32<0>(_src), _mm256_loadu_ps(norm + 0), _mm256_loadu_ps(bias + 0));
            __m256 dst1 = _mm256_fmadd_ps(BFloat16ToFloat32<1>(_src), _mm256_loadu_ps(norm + F), _mm256_loadu_ps(bias + F));
            _mm256_storeu_si256((__m256i*)dst, Float32ToBFloat16(dst0, dst1));
        }

        template <typename S, typename D> SIMD_INLINE void NormBias16bDF(const S* src, __m256 norm, __m256 bias, D* dst)
        {
            __m256 s0, s1;
            LoadDF(src, s0, s1);
            StoreDF(dst, _mm256_fmadd_ps(s0, norm, bias), _mm256_fmadd_ps(s1, norm, bias));
        }

        template <> SIMD_INLINE void NormBias16bDF(const float* src, __m256 norm, __m256 bias, float* dst)
        {
            _mm256_storeu_ps(dst + 0, _mm256_fmadd_ps(_mm256_loadu_ps(src + 0), norm, bias));
            _mm256_storeu_ps(dst + F, _mm256_fmadd_ps(_mm256_loadu_ps(src + F), norm, bias));
        }

        template <> SIMD_INLINE void NormBias16bDF(const uint16_t* src, __m256 norm, __m256 bias, float* dst)
        {
            __m256i _src = _mm256_permute4x64_epi64(_mm256_loadu_si256((__m256i*)src), 0xD8);
            _mm256_storeu_ps(dst + 0, _mm256_fmadd_ps(BFloat16ToFloat32<0>(_src), norm, bias));
            _mm256_storeu_ps(dst + F, _mm256_fmadd_ps(BFloat16ToFloat32<1>(_src), norm, bias));
        }

        template <> SIMD_INLINE void NormBias16bDF(const float* src, __m256 norm, __m256 bias, uint16_t* dst)
        {
            __m256 dst0 = _mm256_fmadd_ps(_mm256_loadu_ps(src + 0), norm, bias);
            __m256 dst1 = _mm256_fmadd_ps(_mm256_loadu_ps(src + F), norm, bias);
            _mm256_storeu_si256((__m256i*)dst, Float32ToBFloat16(dst0, dst1));
        }

        template <> SIMD_INLINE void NormBias16bDF(const uint16_t* src, __m256 norm, __m256 bias, uint16_t* dst)
        {
            __m256i _src = _mm256_loadu_si256((__m256i*)src);
            __m256 dstE = _mm256_fmadd_ps(BFloat16ToFloat32Even(_src), norm, bias);
            __m256 dstO = _mm256_fmadd_ps(BFloat16ToFloat32Odd(_src), norm, bias);
            _mm256_storeu_si256((__m256i*)dst, Float32ToBFloat16Interlived(dstE, dstO));
        }

        template <typename S, typename D> SIMD_INLINE void NormBias16bDF(const S* src, const __m256& norm0, const __m256& bias0, const __m256& norm1, const __m256& bias1, D* dst)
        {
            __m256 s0, s1;
            LoadDF(src, s0, s1);
            StoreDF(dst, _mm256_fmadd_ps(s0, norm0, bias0), _mm256_fmadd_ps(s1, norm1, bias1));
        }

        template <> SIMD_INLINE void NormBias16bDF(const float* src, const __m256& norm0, const __m256& bias0, const __m256& norm1, const __m256& bias1, float* dst)
        {
            _mm256_storeu_ps(dst + 0, _mm256_fmadd_ps(_mm256_loadu_ps(src + 0), norm0, bias0));
            _mm256_storeu_ps(dst + F, _mm256_fmadd_ps(_mm256_loadu_ps(src + F), norm1, bias1));
        }

        template <> SIMD_INLINE void NormBias16bDF(const uint16_t* src, const __m256& norm0, const __m256& bias0, const __m256& norm1, const __m256& bias1, float* dst)
        {
            __m256i _src = _mm256_permute4x64_epi64(_mm256_loadu_si256((__m256i*)src), 0xD8);
            _mm256_storeu_ps(dst + 0, _mm256_fmadd_ps(BFloat16ToFloat32<0>(_src), norm0, bias0));
            _mm256_storeu_ps(dst + F, _mm256_fmadd_ps(BFloat16ToFloat32<1>(_src), norm1, bias1));
        }

        template <> SIMD_INLINE void NormBias16bDF(const float* src, const __m256& norm0, const __m256& bias0, const __m256& norm1, const __m256& bias1, uint16_t* dst)
        {
            __m256 dst0 = _mm256_fmadd_ps(_mm256_loadu_ps(src + 0), norm0, bias0);
            __m256 dst1 = _mm256_fmadd_ps(_mm256_loadu_ps(src + F), norm1, bias1);
            _mm256_storeu_si256((__m256i*)dst, Float32ToBFloat16(dst0, dst1));
        }

        template <> SIMD_INLINE void NormBias16bDF(const uint16_t* src, const __m256& norm0, const __m256& bias0, const __m256& norm1, const __m256& bias1, uint16_t* dst)
        {
            __m256i _src = _mm256_permute4x64_epi64(_mm256_loadu_si256((__m256i*)src), 0xD8);
            __m256 dst0 = _mm256_fmadd_ps(BFloat16ToFloat32<0>(_src), norm0, bias0);
            __m256 dst1 = _mm256_fmadd_ps(BFloat16ToFloat32<1>(_src), norm1, bias1);
            _mm256_storeu_si256((__m256i*)dst, Float32ToBFloat16(dst0, dst1));
        }

        template<class S, class D> void SynetNormBias16b(const uint8_t* src8, size_t channels, size_t spatial, SimdTensorFormatType format, const float* norm, const float* bias, uint8_t* dst8)
        {
            const S* src = (const S*)src8;
            D* dst = (D*)dst8;
            if (format == SimdTensorFormatNchw)
            {
                size_t spatialDF = AlignLo(spatial, DF);
                for (size_t c = 0; c < channels; ++c)
                {
                    __m256 _norm = _mm256_set1_ps(norm[c]);
                    __m256 _bias = _mm256_set1_ps(bias[c]);
                    size_t s = 0;
                    for (; s < spatialDF; s += DF)
                        NormBias16bDF<S, D>(src + s, _norm, _bias, dst + s);
                    for (; s < spatial; ++s)
                        Base::NormBias16b<S, D>(src[s], norm[c], bias[c], dst[s]);
                    src += spatial;
                    dst += spatial;
                }
            }
            else if (format == SimdTensorFormatNhwc)
            {
                if (channels == 3)
                {
                    size_t spatialDF = AlignLo(spatial, DF) * 3;
                    spatial *= 3;
                    __m256 _norm[3];
                    _norm[0] = _mm256_setr_ps(norm[0], norm[1], norm[2], norm[0], norm[1], norm[2], norm[0], norm[1]);
                    _norm[1] = _mm256_setr_ps(norm[2], norm[0], norm[1], norm[2], norm[0], norm[1], norm[2], norm[0]);
                    _norm[2] = _mm256_setr_ps(norm[1], norm[2], norm[0], norm[1], norm[2], norm[0], norm[1], norm[2]);
                    __m256 _bias[3];
                    _bias[0] = _mm256_setr_ps(bias[0], bias[1], bias[2], bias[0], bias[1], bias[2], bias[0], bias[1]);
                    _bias[1] = _mm256_setr_ps(bias[2], bias[0], bias[1], bias[2], bias[0], bias[1], bias[2], bias[0]);
                    _bias[2] = _mm256_setr_ps(bias[1], bias[2], bias[0], bias[1], bias[2], bias[0], bias[1], bias[2]);
                    size_t s = 0;
                    for (; s < spatialDF; s += 3 * DF)
                    {
                        NormBias16bDF<S, D>(src + s + 0 * DF, _norm[0], _bias[0], _norm[1], _bias[1], dst + s + 0 * DF);
                        NormBias16bDF<S, D>(src + s + 1 * DF, _norm[2], _bias[2], _norm[0], _bias[0], dst + s + 1 * DF);
                        NormBias16bDF<S, D>(src + s + 2 * DF, _norm[1], _bias[1], _norm[2], _bias[2], dst + s + 2 * DF);
                    }
                    for (; s < spatial; s += 3)
                    {
                        Base::NormBias16b<S, D>(src[s + 0], norm[0], bias[0], dst[s + 0]);
                        Base::NormBias16b<S, D>(src[s + 1], norm[1], bias[1], dst[s + 1]);
                        Base::NormBias16b<S, D>(src[s + 2], norm[2], bias[2], dst[s + 2]);
                    }
                }
                else if (channels == 8)
                {
                    spatial *= 8;
                    size_t spatialDF = AlignLo(spatial, DF);
                    __m256 _norm = _mm256_loadu_ps(norm);
                    __m256 _bias = _mm256_loadu_ps(bias);
                    size_t s = 0;
                    for (; s < spatialDF; s += DF)
                        NormBias16bDF<S, D>(src + s, _norm, _bias, _norm, _bias, dst + s);
                    for (size_t t = 0; s < spatial; s += 1, t += 1)
                        Base::NormBias16b<S, D>(src[s], norm[t], bias[t], dst[s]);
                }
                else
                {
                    size_t channelsDF = AlignLo(channels, DF);
                    for (size_t s = 0; s < spatial; ++s)
                    {
                        size_t c = 0;
                        for (; c < channelsDF; c += DF)
                            NormBias16bDF<S, D>(src + c, norm + c, bias + c, dst + c);
                        for (; c < channels; ++c)
                            Base::NormBias16b<S, D>(src[c], norm[c], bias[c], dst[c]);
                        src += channels;
                        dst += channels;
                    }
                }
            }
            else
                assert(0);
        }

        //-------------------------------------------------------------------------------------------------

        template <typename S, typename D> SIMD_INLINE void Norm16bDF(const S* src, const float* norm, D* dst)
        {
            __m256 s0, s1, n0, n1;
            LoadDF(src, s0, s1);
            LoadDF(norm, n0, n1);
            StoreDF(dst, _mm256_mul_ps(s0, n0), _mm256_mul_ps(s1, n1));
        }

        template <> SIMD_INLINE void Norm16bDF(const float* src, const float* norm, float* dst)
        {
            _mm256_storeu_ps(dst + 0, _mm256_mul_ps(_mm256_loadu_ps(src + 0), _mm256_loadu_ps(norm + 0)));
            _mm256_storeu_ps(dst + F, _mm256_mul_ps(_mm256_loadu_ps(src + F), _mm256_loadu_ps(norm + F)));
        }

        template <> SIMD_INLINE void Norm16bDF(const uint16_t* src, const float* norm, float* dst)
        {
            __m256i _src = _mm256_permute4x64_epi64(_mm256_loadu_si256((__m256i*)src), 0xD8);
            _mm256_storeu_ps(dst + 0, _mm256_mul_ps(BFloat16ToFloat32<0>(_src), _mm256_loadu_ps(norm + 0)));
            _mm256_storeu_ps(dst + F, _mm256_mul_ps(BFloat16ToFloat32<1>(_src), _mm256_loadu_ps(norm + F)));
        }

        template <> SIMD_INLINE void Norm16bDF(const float* src, const float* norm, uint16_t* dst)
        {
            __m256 dst0 = _mm256_mul_ps(_mm256_loadu_ps(src + 0), _mm256_loadu_ps(norm + 0));
            __m256 dst1 = _mm256_mul_ps(_mm256_loadu_ps(src + F), _mm256_loadu_ps(norm + F));
            _mm256_storeu_si256((__m256i*)dst, Float32ToBFloat16(dst0, dst1));
        }

        template <> SIMD_INLINE void Norm16bDF(const uint16_t* src, const float* norm, uint16_t* dst)
        {
            __m256i _src = _mm256_permute4x64_epi64(_mm256_loadu_si256((__m256i*)src), 0xD8);
            __m256 dst0 = _mm256_mul_ps(BFloat16ToFloat32<0>(_src), _mm256_loadu_ps(norm + 0));
            __m256 dst1 = _mm256_mul_ps(BFloat16ToFloat32<1>(_src), _mm256_loadu_ps(norm + F));
            _mm256_storeu_si256((__m256i*)dst, Float32ToBFloat16(dst0, dst1));
        }

        template <typename S, typename D> SIMD_INLINE void Norm16bDF(const S* src, __m256 norm, D* dst)
        {
            __m256 s0, s1;
            LoadDF(src, s0, s1);
            StoreDF(dst, _mm256_mul_ps(s0, norm), _mm256_mul_ps(s1, norm));
        }

        template <> SIMD_INLINE void Norm16bDF(const float* src, __m256 norm, float* dst)
        {
            _mm256_storeu_ps(dst + 0, _mm256_mul_ps(_mm256_loadu_ps(src + 0), norm));
            _mm256_storeu_ps(dst + F, _mm256_mul_ps(_mm256_loadu_ps(src + F), norm));
        }

        template <> SIMD_INLINE void Norm16bDF(const uint16_t* src, __m256 norm, float* dst)
        {
            __m256i _src = _mm256_permute4x64_epi64(_mm256_loadu_si256((__m256i*)src), 0xD8);
            _mm256_storeu_ps(dst + 0, _mm256_mul_ps(BFloat16ToFloat32<0>(_src), norm));
            _mm256_storeu_ps(dst + F, _mm256_mul_ps(BFloat16ToFloat32<1>(_src), norm));
        }

        template <> SIMD_INLINE void Norm16bDF(const float* src, __m256 norm, uint16_t* dst)
        {
            __m256 dst0 = _mm256_mul_ps(_mm256_loadu_ps(src + 0), norm);
            __m256 dst1 = _mm256_mul_ps(_mm256_loadu_ps(src + F), norm);
            _mm256_storeu_si256((__m256i*)dst, Float32ToBFloat16(dst0, dst1));
        }

        template <> SIMD_INLINE void Norm16bDF(const uint16_t* src, __m256 norm, uint16_t* dst)
        {
            __m256i _src = _mm256_loadu_si256((__m256i*)src);
            __m256 dstE = _mm256_mul_ps(BFloat16ToFloat32Even(_src), norm);
            __m256 dstO = _mm256_mul_ps(BFloat16ToFloat32Odd(_src), norm);
            _mm256_storeu_si256((__m256i*)dst, Float32ToBFloat16Interlived(dstE, dstO));
        }

        template<class S, class D> void SynetNorm16b(const uint8_t* src8, size_t channels, size_t spatial, SimdTensorFormatType format, const float* norm, const float* bias, uint8_t* dst8)
        {
            const S* src = (const S*)src8;
            D* dst = (D*)dst8;
            if (format == SimdTensorFormatNchw)
            {
                size_t spatialDF = AlignLo(spatial, DF);
                for (size_t c = 0; c < channels; ++c)
                {
                    __m256 _norm = _mm256_set1_ps(norm[c]);
                    size_t s = 0;
                    for (; s < spatialDF; s += DF)
                        Norm16bDF<S, D>(src + s, _norm, dst + s);
                    for (; s < spatial; ++s)
                        Base::Norm16b<S, D>(src[s], norm[c], dst[s]);
                    src += spatial;
                    dst += spatial;
                }
            }
            else if (format == SimdTensorFormatNhwc)
            {
                size_t channelsDF = AlignLo(channels, DF);
                for (size_t s = 0; s < spatial; ++s)
                {
                    size_t c = 0;
                    for (; c < channelsDF; c += DF)
                        Norm16bDF<S, D>(src + c, norm + c, dst + c);
                    for (; c < channels; ++c)
                        Base::Norm16b<S, D>(src[c], norm[c], dst[c]);
                    src += channels;
                    dst += channels;
                }
            }
            else
                assert(0);
        }

        //-------------------------------------------------------------------------------------------------

        template <typename S, typename D> SIMD_INLINE void Bias16bDF(const S* src, const float* bias, D* dst)
        {
            __m256 s0, s1, b0, b1;
            LoadDF(src, s0, s1);
            LoadDF(bias, b0, b1);
            StoreDF(dst, _mm256_add_ps(s0, b0), _mm256_add_ps(s1, b1));
        }

        template <> SIMD_INLINE void Bias16bDF(const float* src, const float* bias, float* dst)
        {
            _mm256_storeu_ps(dst + 0, _mm256_add_ps(_mm256_loadu_ps(src + 0), _mm256_loadu_ps(bias + 0)));
            _mm256_storeu_ps(dst + F, _mm256_add_ps(_mm256_loadu_ps(src + F), _mm256_loadu_ps(bias + F)));
        }

        template <> SIMD_INLINE void Bias16bDF(const uint16_t* src, const float* bias, float* dst)
        {
            __m256i _src = _mm256_permute4x64_epi64(_mm256_loadu_si256((__m256i*)src), 0xD8);
            _mm256_storeu_ps(dst + 0, _mm256_add_ps(BFloat16ToFloat32<0>(_src), _mm256_loadu_ps(bias + 0)));
            _mm256_storeu_ps(dst + F, _mm256_add_ps(BFloat16ToFloat32<1>(_src), _mm256_loadu_ps(bias + F)));
        }

        template <> SIMD_INLINE void Bias16bDF(const float* src, const float* bias, uint16_t* dst)
        {
            __m256 dst0 = _mm256_add_ps(_mm256_loadu_ps(src + 0), _mm256_loadu_ps(bias + 0));
            __m256 dst1 = _mm256_add_ps(_mm256_loadu_ps(src + F), _mm256_loadu_ps(bias + F));
            _mm256_storeu_si256((__m256i*)dst, Float32ToBFloat16(dst0, dst1));
        }

        template <> SIMD_INLINE void Bias16bDF(const uint16_t* src, const float* bias, uint16_t* dst)
        {
            __m256i _src = _mm256_permute4x64_epi64(_mm256_loadu_si256((__m256i*)src), 0xD8);
            __m256 dst0 = _mm256_add_ps(BFloat16ToFloat32<0>(_src), _mm256_loadu_ps(bias + 0));
            __m256 dst1 = _mm256_add_ps(BFloat16ToFloat32<1>(_src),  _mm256_loadu_ps(bias + F));
            _mm256_storeu_si256((__m256i*)dst, Float32ToBFloat16(dst0, dst1));
        }

        template <typename S, typename D> SIMD_INLINE void Bias16bDF(const S* src, __m256 bias, D* dst)
        {
            __m256 s0, s1;
            LoadDF(src, s0, s1);
            StoreDF(dst, _mm256_add_ps(s0, bias), _mm256_add_ps(s1, bias));
        }

        template <> SIMD_INLINE void Bias16bDF(const float* src, __m256 bias, float* dst)
        {
            _mm256_storeu_ps(dst + 0, _mm256_add_ps(_mm256_loadu_ps(src + 0), bias));
            _mm256_storeu_ps(dst + F, _mm256_add_ps(_mm256_loadu_ps(src + F), bias));
        }

        template <> SIMD_INLINE void Bias16bDF(const uint16_t* src, __m256 bias, float* dst)
        {
            __m256i _src = _mm256_permute4x64_epi64(_mm256_loadu_si256((__m256i*)src), 0xD8);
            _mm256_storeu_ps(dst + 0, _mm256_add_ps(BFloat16ToFloat32<0>(_src), bias));
            _mm256_storeu_ps(dst + F, _mm256_add_ps(BFloat16ToFloat32<1>(_src), bias));
        }

        template <> SIMD_INLINE void Bias16bDF(const float* src, __m256 bias, uint16_t* dst)
        {
            __m256 dst0 = _mm256_add_ps(_mm256_loadu_ps(src + 0), bias);
            __m256 dst1 = _mm256_add_ps(_mm256_loadu_ps(src + F), bias);
            _mm256_storeu_si256((__m256i*)dst, Float32ToBFloat16(dst0, dst1));
        }

        template <> SIMD_INLINE void Bias16bDF(const uint16_t* src, __m256 bias, uint16_t* dst)
        {
            __m256i _src = _mm256_loadu_si256((__m256i*)src);
            __m256 dstE = _mm256_add_ps(BFloat16ToFloat32Even(_src), bias);
            __m256 dstO = _mm256_add_ps(BFloat16ToFloat32Odd(_src), bias);
            _mm256_storeu_si256((__m256i*)dst, Float32ToBFloat16Interlived(dstE, dstO));
        }

        template<class S, class D> void SynetBias16b(const uint8_t* src8, size_t channels, size_t spatial, SimdTensorFormatType format, const float* norm, const float* bias, uint8_t* dst8)
        {
            const S* src = (const S*)src8;
            D* dst = (D*)dst8;
            if (format == SimdTensorFormatNchw)
            {
                size_t spatialDF = AlignLo(spatial, DF);
                for (size_t c = 0; c < channels; ++c)
                {
                    __m256 _bias = _mm256_set1_ps(bias[c]);
                    size_t s = 0;
                    for (; s < spatialDF; s += DF)
                        Bias16bDF<S, D>(src + s, _bias, dst + s);
                    for (; s < spatial; ++s)
                        Base::Bias16b<S, D>(src[s], bias[c], dst[s]);
                    src += spatial;
                    dst += spatial;
                }
            }
            else if (format == SimdTensorFormatNhwc)
            {
                size_t channelsDF = AlignLo(channels, DF);
                for (size_t s = 0; s < spatial; ++s)
                {
                    size_t c = 0;
                    for (; c < channelsDF; c += DF)
                        Bias16bDF<S, D>(src + c, bias + c, dst + c);
                    for (; c < channels; ++c)
                        Base::Bias16b<S, D>(src[c], bias[c], dst[c]);
                    src += channels;
                    dst += channels;
                }
            }
            else
                assert(0);
        }

        //-------------------------------------------------------------------------------------------------

        template<class S, class D> static SynetFloatScale::WorkerPtr GetFloatScaleWorker(SimdBool norm, SimdBool bias)
        {
            if (norm)
                return bias ? SynetNormBias16b<S, D> : SynetNorm16b<S, D>;
            else
                return bias ? SynetBias16b<S, D> : NULL;
        }

        template<class S> static SynetFloatScale::WorkerPtr GetFloatScaleWorker(SimdTensorDataType dType, SimdBool norm, SimdBool bias)
        {
            switch (dType)
            {
            case SimdTensorData32f: return GetFloatScaleWorker<S, float>(norm, bias);
            case SimdTensorData16b: return GetFloatScaleWorker<S, uint16_t>(norm, bias);
            case SimdTensorData16f: return GetFloatScaleWorker<S, int16_t>(norm, bias);
            default:
                return NULL;
            }
        }

        static SynetFloatScale::WorkerPtr GetFloatScaleWorker(SimdTensorDataType sType, SimdTensorDataType dType, SimdBool norm, SimdBool bias)
        {
            switch (sType)
            {
            case SimdTensorData32f: return GetFloatScaleWorker<float>(dType, norm, bias);
            case SimdTensorData16b: return GetFloatScaleWorker<uint16_t>(dType, norm, bias);
            case SimdTensorData16f: return GetFloatScaleWorker<int16_t>(dType, norm, bias);
            default:
                return NULL;
            }
        }

        //-------------------------------------------------------------------------------------------------

        SynetFloatScale::SynetFloatScale(const FloatScaleParam& p)
            : Sse41::SynetFloatScale(p)
        {
            _worker = GetFloatScaleWorker(p.sType, p.dType, p.norm, p.bias);
        }

        //-------------------------------------------------------------------------------------------------

        void* SynetFloatScaleInit(size_t channels, size_t spatial, SimdTensorDataType srcType, SimdTensorDataType dstType, SimdTensorFormatType format, SimdBool norm, SimdBool bias)
        {
            FloatScaleParam param(channels, spatial, srcType, dstType, format, norm, bias);
            if (!param.Valid())
                return NULL;
            if (SynetFloatScale::Preferable(param))
                return new SynetFloatScale(param);
            return NULL;
        }
    }
#endif
}
