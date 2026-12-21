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
#include "Simd/SimdImageLoad.h"
#include "Simd/SimdImageLoadJpeg.h"
#include "Simd/SimdArray.h"
#include "Simd/SimdBase.h"
#include "Simd/SimdAvx2.h"
#include "Simd/SimdAvx512bw.h"
#include "Simd/SimdSet.h"
#include "Simd/SimdStore.h"
#include "Simd/SimdYuvToBgr.h"
#include "Simd/SimdInterleave.h"

namespace Simd
{
#ifdef SIMD_AVX512BW_ENABLE
    namespace Avx512bw
    {
        struct JpegIdct32
        {
            __m512i lo;
            __m512i hi;
        };

        struct JpegIdctRot
        {
            JpegIdct32 out0;
            JpegIdct32 out1;
        };

        struct JpegIdctRotConst
        {
            __m512i rot00;
            __m512i rot01;
            __m512i rot10;
            __m512i rot11;
            __m512i rot20;
            __m512i rot21;
            __m512i rot30;
            __m512i rot31;
        };

        SIMD_INLINE JpegIdctRot JpegIdctRotate(__m512i x, __m512i y, __m512i c0, __m512i c1)
        {
            __m512i lo = _mm512_unpacklo_epi16(x, y);
            __m512i hi = _mm512_unpackhi_epi16(x, y);
            JpegIdctRot rot;
            rot.out0.lo = _mm512_madd_epi16(lo, c0);
            rot.out0.hi = _mm512_madd_epi16(hi, c0);
            rot.out1.lo = _mm512_madd_epi16(lo, c1);
            rot.out1.hi = _mm512_madd_epi16(hi, c1);
            return rot;
        }

        SIMD_INLINE JpegIdct32 JpegIdctWiden(__m512i in)
        {
            __m512i zero = _mm512_setzero_si512();
            JpegIdct32 out;
            out.lo = _mm512_srai_epi32(_mm512_unpacklo_epi16(zero, in), 4);
            out.hi = _mm512_srai_epi32(_mm512_unpackhi_epi16(zero, in), 4);
            return out;
        }

        SIMD_INLINE JpegIdct32 JpegIdctAdd(JpegIdct32 a, JpegIdct32 b)
        {
            JpegIdct32 out;
            out.lo = _mm512_add_epi32(a.lo, b.lo);
            out.hi = _mm512_add_epi32(a.hi, b.hi);
            return out;
        }

        SIMD_INLINE JpegIdct32 JpegIdctSub(JpegIdct32 a, JpegIdct32 b)
        {
            JpegIdct32 out;
            out.lo = _mm512_sub_epi32(a.lo, b.lo);
            out.hi = _mm512_sub_epi32(a.hi, b.hi);
            return out;
        }

        template<int shift> SIMD_INLINE void JpegIdctButterfly(__m512i& dst0, __m512i& dst1, JpegIdct32 a, JpegIdct32 b, __m512i bias)
        {
            JpegIdct32 biased;
            biased.lo = _mm512_add_epi32(a.lo, bias);
            biased.hi = _mm512_add_epi32(a.hi, bias);
            JpegIdct32 sum = JpegIdctAdd(biased, b);
            JpegIdct32 dif = JpegIdctSub(biased, b);
            dst0 = _mm512_packs_epi32(_mm512_srai_epi32(sum.lo, shift), _mm512_srai_epi32(sum.hi, shift));
            dst1 = _mm512_packs_epi32(_mm512_srai_epi32(dif.lo, shift), _mm512_srai_epi32(dif.hi, shift));
        }

        template<int shift> SIMD_INLINE void JpegIdctPass(__m512i& row0, __m512i& row1, __m512i& row2, __m512i& row3,
            __m512i& row4, __m512i& row5, __m512i& row6, __m512i& row7, const JpegIdctRotConst& rot, __m512i bias)
        {
            JpegIdctRot rot26 = JpegIdctRotate(row2, row6, rot.rot00, rot.rot01);
            JpegIdct32 t2e = rot26.out0;
            JpegIdct32 t3e = rot26.out1;
            __m512i sum04 = _mm512_add_epi16(row0, row4);
            __m512i dif04 = _mm512_sub_epi16(row0, row4);
            JpegIdct32 t0e = JpegIdctWiden(sum04);
            JpegIdct32 t1e = JpegIdctWiden(dif04);
            JpegIdct32 x0 = JpegIdctAdd(t0e, t3e);
            JpegIdct32 x3 = JpegIdctSub(t0e, t3e);
            JpegIdct32 x1 = JpegIdctAdd(t1e, t2e);
            JpegIdct32 x2 = JpegIdctSub(t1e, t2e);
            JpegIdctRot rot73 = JpegIdctRotate(row7, row3, rot.rot20, rot.rot21);
            JpegIdct32 y0o = rot73.out0;
            JpegIdct32 y2o = rot73.out1;
            JpegIdctRot rot51 = JpegIdctRotate(row5, row1, rot.rot30, rot.rot31);
            JpegIdct32 y1o = rot51.out0;
            JpegIdct32 y3o = rot51.out1;
            __m512i sum17 = _mm512_add_epi16(row1, row7);
            __m512i sum35 = _mm512_add_epi16(row3, row5);
            JpegIdctRot rot45 = JpegIdctRotate(sum17, sum35, rot.rot10, rot.rot11);
            JpegIdct32 y4o = rot45.out0;
            JpegIdct32 y5o = rot45.out1;
            JpegIdct32 x4 = JpegIdctAdd(y0o, y4o);
            JpegIdct32 x5 = JpegIdctAdd(y1o, y5o);
            JpegIdct32 x6 = JpegIdctAdd(y2o, y5o);
            JpegIdct32 x7 = JpegIdctAdd(y3o, y4o);
            JpegIdctButterfly<shift>(row0, row7, x0, x7, bias);
            JpegIdctButterfly<shift>(row1, row6, x1, x6, bias);
            JpegIdctButterfly<shift>(row2, row5, x2, x5, bias);
            JpegIdctButterfly<shift>(row3, row4, x3, x4, bias);
        }

        SIMD_INLINE void JpegIdctInterleave16(__m512i& a, __m512i& b)
        {
            __m512i t = a;
            a = _mm512_unpacklo_epi16(a, b);
            b = _mm512_unpackhi_epi16(t, b);
        }

        SIMD_INLINE void JpegIdctInterleave8(__m512i& a, __m512i& b)
        {
            __m512i t = a;
            a = _mm512_unpacklo_epi8(a, b);
            b = _mm512_unpackhi_epi8(t, b);
        }

        SIMD_INLINE __m512i JpegIdctLoadRow4(const int16_t* src, int row)
        {
            __m512i out = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)(src + 0 * 64 + row * 8)));
            out = _mm512_inserti32x4(out, _mm_loadu_si128((const __m128i*)(src + 1 * 64 + row * 8)), 1);
            out = _mm512_inserti32x4(out, _mm_loadu_si128((const __m128i*)(src + 2 * 64 + row * 8)), 2);
            out = _mm512_inserti32x4(out, _mm_loadu_si128((const __m128i*)(src + 3 * 64 + row * 8)), 3);
            return out;
        }

        const __m512i K64_JPEG_IDCT_STORE = SIMD_MM512_SETR_EPI64(0, 2, 4, 6, 1, 3, 5, 7);

        static void JpegIdctBlock4(const int16_t* src, uint8_t* dst, int stride)
        {
            JpegIdctRotConst rot;
            rot.rot00 = SetInt16(Base::JpegIdctK00, Base::JpegIdctK00 + Base::JpegIdctK01);
            rot.rot01 = SetInt16(Base::JpegIdctK00 + Base::JpegIdctK02, Base::JpegIdctK00);
            rot.rot10 = SetInt16(Base::JpegIdctK03 + Base::JpegIdctK08, Base::JpegIdctK03);
            rot.rot11 = SetInt16(Base::JpegIdctK03, Base::JpegIdctK03 + Base::JpegIdctK09);
            rot.rot20 = SetInt16(Base::JpegIdctK10 + Base::JpegIdctK04, Base::JpegIdctK10);
            rot.rot21 = SetInt16(Base::JpegIdctK10, Base::JpegIdctK10 + Base::JpegIdctK06);
            rot.rot30 = SetInt16(Base::JpegIdctK11 + Base::JpegIdctK05, Base::JpegIdctK11);
            rot.rot31 = SetInt16(Base::JpegIdctK11, Base::JpegIdctK11 + Base::JpegIdctK07);
            __m512i bias0 = _mm512_set1_epi32(512);
            __m512i bias1 = _mm512_set1_epi32(65536 + (128 << 17));
            __m512i row0 = JpegIdctLoadRow4(src, 0);
            __m512i row1 = JpegIdctLoadRow4(src, 1);
            __m512i row2 = JpegIdctLoadRow4(src, 2);
            __m512i row3 = JpegIdctLoadRow4(src, 3);
            __m512i row4 = JpegIdctLoadRow4(src, 4);
            __m512i row5 = JpegIdctLoadRow4(src, 5);
            __m512i row6 = JpegIdctLoadRow4(src, 6);
            __m512i row7 = JpegIdctLoadRow4(src, 7);
            JpegIdctPass<10>(row0, row1, row2, row3, row4, row5, row6, row7, rot, bias0);

            JpegIdctInterleave16(row0, row4);
            JpegIdctInterleave16(row1, row5);
            JpegIdctInterleave16(row2, row6);
            JpegIdctInterleave16(row3, row7);

            JpegIdctInterleave16(row0, row2);
            JpegIdctInterleave16(row1, row3);
            JpegIdctInterleave16(row4, row6);
            JpegIdctInterleave16(row5, row7);

            JpegIdctInterleave16(row0, row1);
            JpegIdctInterleave16(row2, row3);
            JpegIdctInterleave16(row4, row5);
            JpegIdctInterleave16(row6, row7);

            JpegIdctPass<17>(row0, row1, row2, row3, row4, row5, row6, row7, rot, bias1);

            __m512i p0 = _mm512_packus_epi16(row0, row1);
            __m512i p1 = _mm512_packus_epi16(row2, row3);
            __m512i p2 = _mm512_packus_epi16(row4, row5);
            __m512i p3 = _mm512_packus_epi16(row6, row7);

            JpegIdctInterleave8(p0, p2);
            JpegIdctInterleave8(p1, p3);

            JpegIdctInterleave8(p0, p1);
            JpegIdctInterleave8(p2, p3);

            JpegIdctInterleave8(p0, p2);
            JpegIdctInterleave8(p1, p3);

            p0 = _mm512_permutexvar_epi64(K64_JPEG_IDCT_STORE, p0);
            p1 = _mm512_permutexvar_epi64(K64_JPEG_IDCT_STORE, p1);
            p2 = _mm512_permutexvar_epi64(K64_JPEG_IDCT_STORE, p2);
            p3 = _mm512_permutexvar_epi64(K64_JPEG_IDCT_STORE, p3);
            _mm256_storeu_si256((__m256i*)(dst + 0 * stride), _mm512_castsi512_si256(p0));
            _mm256_storeu_si256((__m256i*)(dst + 1 * stride), _mm512_extracti64x4_epi64(p0, 1));
            _mm256_storeu_si256((__m256i*)(dst + 2 * stride), _mm512_castsi512_si256(p2));
            _mm256_storeu_si256((__m256i*)(dst + 3 * stride), _mm512_extracti64x4_epi64(p2, 1));
            _mm256_storeu_si256((__m256i*)(dst + 4 * stride), _mm512_castsi512_si256(p1));
            _mm256_storeu_si256((__m256i*)(dst + 5 * stride), _mm512_extracti64x4_epi64(p1, 1));
            _mm256_storeu_si256((__m256i*)(dst + 6 * stride), _mm512_castsi512_si256(p3));
            _mm256_storeu_si256((__m256i*)(dst + 7 * stride), _mm512_extracti64x4_epi64(p3, 1));
        }

        //-------------------------------------------------------------------------------------------------

        SIMD_INLINE uint8_t JpegDiv4(int value)
        {
            return (uint8_t)(value >> 2);
        }

        SIMD_INLINE uint8_t JpegDiv16(int value)
        {
            return (uint8_t)(value >> 4);
        }

        SIMD_INLINE __m256i JpegShiftLeft16Avx2(__m256i value)
        {
            __m256i left = _mm256_slli_si256(value, 2);
            __m256i carry = _mm256_srli_si256(_mm256_permute2x128_si256(value, value, 0x08), 14);
            return _mm256_or_si256(left, carry);
        }

        SIMD_INLINE __m256i JpegShiftRight16Avx2(__m256i value)
        {
            __m256i right = _mm256_srli_si256(value, 2);
            __m256i carry = _mm256_slli_si256(_mm256_permute2x128_si256(value, value, 0x81), 14);
            return _mm256_or_si256(right, carry);
        }

        SIMD_INLINE __m256i JpegUnpack16Avx2(const uint8_t* src)
        {
            return _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)src));
        }

        const __m512i K16_JPEG_SHIFT_LEFT = SIMD_MM512_SETR_EPI16(
            0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
            15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30);
        const __m512i K16_JPEG_SHIFT_RIGHT = SIMD_MM512_SETR_EPI16(
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
            17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 31);

        SIMD_INLINE __m512i JpegShiftLeft16(__m512i value)
        {
            return _mm512_permutexvar_epi16(K16_JPEG_SHIFT_LEFT, value);
        }

        SIMD_INLINE __m512i JpegShiftRight16(__m512i value)
        {
            return _mm512_permutexvar_epi16(K16_JPEG_SHIFT_RIGHT, value);
        }

        SIMD_INLINE __m512i JpegUnpack16(const uint8_t* src)
        {
            return _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)src));
        }

        static uint8_t* JpegResampleRowHv2(uint8_t* out, const uint8_t* inNear, const uint8_t* inFar, int w, int)
        {
            if (w == 1)
            {
                out[0] = out[1] = JpegDiv4(3 * inNear[0] + inFar[0] + 2);
                return out;
            }
            int t1 = 3 * inNear[0] + inFar[0];
            __m512i bias = _mm512_set1_epi16(8);
            int i = 0;
            for (; i < ((w - 1) & ~31); i += 32)
            {
                __m512i far16 = JpegUnpack16(inFar + i);
                __m512i near16 = JpegUnpack16(inNear + i);
                __m512i diff = _mm512_sub_epi16(far16, near16);
                __m512i curr = _mm512_add_epi16(_mm512_slli_epi16(near16, 2), diff);
                __m512i prev = _mm512_mask_set1_epi16(JpegShiftLeft16(curr), 0x1, (short)t1);
                __m512i next = _mm512_mask_set1_epi16(JpegShiftRight16(curr), 0x80000000, (short)(3 * inNear[i + 32] + inFar[i + 32]));
                __m512i curr4 = _mm512_slli_epi16(curr, 2);
                __m512i currBias = _mm512_add_epi16(curr4, bias);
                __m512i even = _mm512_add_epi16(_mm512_sub_epi16(prev, curr), currBias);
                __m512i odd = _mm512_add_epi16(_mm512_sub_epi16(next, curr), currBias);
                __m512i lo = _mm512_srli_epi16(_mm512_unpacklo_epi16(even, odd), 4);
                __m512i hi = _mm512_srli_epi16(_mm512_unpackhi_epi16(even, odd), 4);
                _mm512_storeu_si512((__m512i*)(out + i * 2), _mm512_packus_epi16(lo, hi));
                t1 = 3 * inNear[i + 31] + inFar[i + 31];
            }
            __m256i bias16 = _mm256_set1_epi16(8);
            for (; i < ((w - 1) & ~15); i += 16)
            {
                __m256i far16 = JpegUnpack16Avx2(inFar + i);
                __m256i near16 = JpegUnpack16Avx2(inNear + i);
                __m256i diff = _mm256_sub_epi16(far16, near16);
                __m256i curr = _mm256_add_epi16(_mm256_slli_epi16(near16, 2), diff);
                __m256i prev = _mm256_insert_epi16(JpegShiftLeft16Avx2(curr), t1, 0);
                __m256i next = JpegShiftRight16Avx2(curr);
                __m128i nextHi = _mm_insert_epi16(_mm256_extracti128_si256(next, 1), 3 * inNear[i + 16] + inFar[i + 16], 7);
                next = _mm256_inserti128_si256(next, nextHi, 1);
                __m256i curr4 = _mm256_slli_epi16(curr, 2);
                __m256i currBias = _mm256_add_epi16(curr4, bias16);
                __m256i even = _mm256_add_epi16(_mm256_sub_epi16(prev, curr), currBias);
                __m256i odd = _mm256_add_epi16(_mm256_sub_epi16(next, curr), currBias);
                __m256i lo = _mm256_srli_epi16(_mm256_unpacklo_epi16(even, odd), 4);
                __m256i hi = _mm256_srli_epi16(_mm256_unpackhi_epi16(even, odd), 4);
                _mm256_storeu_si256((__m256i*)(out + i * 2), _mm256_packus_epi16(lo, hi));
                t1 = 3 * inNear[i + 15] + inFar[i + 15];
            }
            __m128i bias8 = _mm_set1_epi16(8);
            __m128i zero = _mm_setzero_si128();
            for (; i < ((w - 1) & ~7); i += 8)
            {
                __m128i far16 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(inFar + i)), zero);
                __m128i near16 = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(inNear + i)), zero);
                __m128i diff = _mm_sub_epi16(far16, near16);
                __m128i curr = _mm_add_epi16(_mm_slli_epi16(near16, 2), diff);
                __m128i prev = _mm_insert_epi16(_mm_slli_si128(curr, 2), t1, 0);
                __m128i next = _mm_insert_epi16(_mm_srli_si128(curr, 2), 3 * inNear[i + 8] + inFar[i + 8], 7);
                __m128i currBias = _mm_add_epi16(_mm_slli_epi16(curr, 2), bias8);
                __m128i even = _mm_add_epi16(_mm_sub_epi16(prev, curr), currBias);
                __m128i odd = _mm_add_epi16(_mm_sub_epi16(next, curr), currBias);
                __m128i lo = _mm_srli_epi16(_mm_unpacklo_epi16(even, odd), 4);
                __m128i hi = _mm_srli_epi16(_mm_unpackhi_epi16(even, odd), 4);
                _mm_storeu_si128((__m128i*)(out + i * 2), _mm_packus_epi16(lo, hi));
                t1 = 3 * inNear[i + 7] + inFar[i + 7];
            }
            int t0 = t1;
            t1 = 3 * inNear[i] + inFar[i];
            out[i * 2] = JpegDiv16(3 * t1 + t0 + 8);
            for (++i; i < w; ++i)
            {
                t0 = t1;
                t1 = 3 * inNear[i] + inFar[i];
                out[i * 2 - 1] = JpegDiv16(3 * t0 + t1 + 8);
                out[i * 2] = JpegDiv16(3 * t1 + t0 + 8);
            }
            out[w * 2 - 1] = JpegDiv4(t1 + 2);
            return out;
        }

        //-------------------------------------------------------------------------------------------------

        SIMD_INLINE void YuvToBgrAvx2(const uint8_t* y, const uint8_t* u, const uint8_t* v, uint8_t* bgr)
        {
            __m256i y8 = _mm256_loadu_si256((const __m256i*)y);
            __m256i u8 = _mm256_loadu_si256((const __m256i*)u);
            __m256i v8 = _mm256_loadu_si256((const __m256i*)v);
            __m256i blue = Avx2::YuvToBlue<Base::Trect871>(y8, u8);
            __m256i green = Avx2::YuvToGreen<Base::Trect871>(y8, u8, v8);
            __m256i red = Avx2::YuvToRed<Base::Trect871>(y8, v8);
            _mm256_storeu_si256((__m256i*)bgr + 0, Avx2::InterleaveBgr<0>(blue, green, red));
            _mm256_storeu_si256((__m256i*)bgr + 1, Avx2::InterleaveBgr<1>(blue, green, red));
            _mm256_storeu_si256((__m256i*)bgr + 2, Avx2::InterleaveBgr<2>(blue, green, red));
        }

        SIMD_INLINE void YuvToBgr(const uint8_t* y, const uint8_t* u, const uint8_t* v, uint8_t* bgr)
        {
            __m512i y8 = _mm512_loadu_si512((const __m512i*)y);
            __m512i u8 = _mm512_loadu_si512((const __m512i*)u);
            __m512i v8 = _mm512_loadu_si512((const __m512i*)v);
            __m512i blue = YuvToBlue<Base::Trect871>(y8, u8);
            __m512i green = YuvToGreen<Base::Trect871>(y8, u8, v8);
            __m512i red = YuvToRed<Base::Trect871>(y8, v8);
            _mm512_storeu_si512((__m512i*)bgr + 0, InterleaveBgr<0>(blue, green, red));
            _mm512_storeu_si512((__m512i*)bgr + 1, InterleaveBgr<1>(blue, green, red));
            _mm512_storeu_si512((__m512i*)bgr + 2, InterleaveBgr<2>(blue, green, red));
        }

        void JpegYuv420pToBgr(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* bgr, size_t bgrStride, SimdYuvType)
        {
            size_t hL = height - 1, w2 = (width + 1) / 2, wA = AlignLo(width, A), wH = AlignLo(width, Avx2::A);
            Array8u buf(width * 2 + 6);
            uint8_t* bu = buf.data, * bv = buf.data + width + 3;
            for (size_t row = 0; row < height; ++row)
            {
                int odd = row & 1;
                JpegResampleRowHv2(bu, u, odd ? (row == hL ? u : u + uStride) : (row == 0 ? u : u - uStride), (int)w2, 0);
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + uStride) : (row == 0 ? v : v - uStride), (int)w2, 0);
                size_t col = 0;
                for (; col < wA; col += A)
                    YuvToBgr(y + col, bu + col, bv + col, bgr + col * 3);
                for (; col < wH; col += Avx2::A)
                    YuvToBgrAvx2(y + col, bu + col, bv + col, bgr + col * 3);
                for (; col < width; ++col)
                    Base::YuvToBgr<Base::Trect871>(y[col], bu[col], bv[col], bgr + col * 3);
                y += yStride;
                bgr += bgrStride;
                if (odd)
                {
                    u += uStride;
                    v += vStride;
                }
            }
        }

        //-------------------------------------------------------------------------------------------------

        SIMD_INLINE void YuvToRgbAvx2(const uint8_t* y, const uint8_t* u, const uint8_t* v, uint8_t* rgb)
        {
            __m256i y8 = _mm256_loadu_si256((const __m256i*)y);
            __m256i u8 = _mm256_loadu_si256((const __m256i*)u);
            __m256i v8 = _mm256_loadu_si256((const __m256i*)v);
            __m256i blue = Avx2::YuvToBlue<Base::Trect871>(y8, u8);
            __m256i green = Avx2::YuvToGreen<Base::Trect871>(y8, u8, v8);
            __m256i red = Avx2::YuvToRed<Base::Trect871>(y8, v8);
            _mm256_storeu_si256((__m256i*)rgb + 0, Avx2::InterleaveBgr<0>(red, green, blue));
            _mm256_storeu_si256((__m256i*)rgb + 1, Avx2::InterleaveBgr<1>(red, green, blue));
            _mm256_storeu_si256((__m256i*)rgb + 2, Avx2::InterleaveBgr<2>(red, green, blue));
        }

        SIMD_INLINE void YuvToRgb(const uint8_t* y, const uint8_t* u, const uint8_t* v, uint8_t* rgb)
        {
            __m512i y8 = _mm512_loadu_si512((const __m512i*)y);
            __m512i u8 = _mm512_loadu_si512((const __m512i*)u);
            __m512i v8 = _mm512_loadu_si512((const __m512i*)v);
            __m512i blue = YuvToBlue<Base::Trect871>(y8, u8);
            __m512i green = YuvToGreen<Base::Trect871>(y8, u8, v8);
            __m512i red = YuvToRed<Base::Trect871>(y8, v8);
            _mm512_storeu_si512((__m512i*)rgb + 0, InterleaveBgr<0>(red, green, blue));
            _mm512_storeu_si512((__m512i*)rgb + 1, InterleaveBgr<1>(red, green, blue));
            _mm512_storeu_si512((__m512i*)rgb + 2, InterleaveBgr<2>(red, green, blue));
        }

        void JpegYuv420pToRgb(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* rgb, size_t rgbStride, SimdYuvType)
        {
            size_t hL = height - 1, w2 = (width + 1) / 2, wA = AlignLo(width, A), wH = AlignLo(width, Avx2::A);
            Array8u buf(width * 2 + 6);
            uint8_t* bu = buf.data, * bv = buf.data + width + 3;
            for (size_t row = 0; row < height; ++row)
            {
                int odd = row & 1;
                JpegResampleRowHv2(bu, u, odd ? (row == hL ? u : u + uStride) : (row == 0 ? u : u - uStride), (int)w2, 0);
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + uStride) : (row == 0 ? v : v - uStride), (int)w2, 0);
                size_t col = 0;
                for (; col < wA; col += A)
                    YuvToRgb(y + col, bu + col, bv + col, rgb + col * 3);
                for (; col < wH; col += Avx2::A)
                    YuvToRgbAvx2(y + col, bu + col, bv + col, rgb + col * 3);
                for (; col < width; ++col)
                    Base::YuvToRgb<Base::Trect871>(y[col], bu[col], bv[col], rgb + col * 3);
                y += yStride;
                rgb += rgbStride;
                if (odd)
                {
                    u += uStride;
                    v += vStride;
                }
            }
        }

        //-------------------------------------------------------------------------------------------------

        SIMD_INLINE void YuvToBgraAvx2(__m256i y16, __m256i u16, __m256i v16, const __m256i& a0, __m256i* bgra)
        {
            const __m256i b16 = Avx2::YuvToBlue16<Base::Trect871>(y16, u16);
            const __m256i g16 = Avx2::YuvToGreen16<Base::Trect871>(y16, u16, v16);
            const __m256i r16 = Avx2::YuvToRed16<Base::Trect871>(y16, v16);
            const __m256i bg8 = _mm256_or_si256(b16, _mm256_slli_si256(g16, 1));
            const __m256i ra8 = _mm256_or_si256(r16, a0);
            __m256i bgra0 = _mm256_unpacklo_epi16(bg8, ra8);
            __m256i bgra1 = _mm256_unpackhi_epi16(bg8, ra8);
            Avx2::Permute2x128(bgra0, bgra1);
            _mm256_storeu_si256(bgra + 0, bgra0);
            _mm256_storeu_si256(bgra + 1, bgra1);
        }

        SIMD_INLINE void YuvToBgraAvx2(const uint8_t* y, const uint8_t* u, const uint8_t* v, const __m256i& a0, uint8_t* bgra)
        {
            __m256i y8 = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i*)y), 0xD8);
            __m256i u8 = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i*)u), 0xD8);
            __m256i v8 = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i*)v), 0xD8);
            YuvToBgraAvx2(Avx2::UnpackY<Base::Trect871, 0>(y8), Avx2::UnpackUV<Base::Trect871, 0>(u8), Avx2::UnpackUV<Base::Trect871, 0>(v8), a0, (__m256i*)bgra + 0);
            YuvToBgraAvx2(Avx2::UnpackY<Base::Trect871, 1>(y8), Avx2::UnpackUV<Base::Trect871, 1>(u8), Avx2::UnpackUV<Base::Trect871, 1>(v8), a0, (__m256i*)bgra + 2);
        }

        SIMD_INLINE void YuvToBgra(const uint8_t* y, const uint8_t* u, const uint8_t* v, const __m512i& a, uint8_t* bgra)
        {
            YuvToBgra<false, false, Base::Trect871>(_mm512_loadu_si512((const __m512i*)y),
                _mm512_loadu_si512((const __m512i*)u), _mm512_loadu_si512((const __m512i*)v), a, bgra, NULL);
        }

        void JpegYuv420pToBgra(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* bgra, size_t bgraStride, uint8_t alpha, SimdYuvType)
        {
            size_t hL = height - 1, w2 = (width + 1) / 2, wA = AlignLo(width, A), wH = AlignLo(width, Avx2::A);
            Array8u buf(width * 2 + 6);
            uint8_t* bu = buf.data, * bv = buf.data + width + 3;
            __m512i a = _mm512_set1_epi8(alpha);
            __m256i a0 = _mm256_slli_si256(_mm256_set1_epi16(alpha), 1);
            for (size_t row = 0; row < height; ++row)
            {
                int odd = row & 1;
                JpegResampleRowHv2(bu, u, odd ? (row == hL ? u : u + uStride) : (row == 0 ? u : u - uStride), (int)w2, 0);
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + uStride) : (row == 0 ? v : v - uStride), (int)w2, 0);
                size_t col = 0;
                for (; col < wA; col += A)
                    YuvToBgra(y + col, bu + col, bv + col, a, bgra + col * 4);
                for (; col < wH; col += Avx2::A)
                    YuvToBgraAvx2(y + col, bu + col, bv + col, a0, bgra + col * 4);
                for (; col < width; ++col)
                    Base::YuvToBgra<Base::Trect871>(y[col], bu[col], bv[col], alpha, bgra + col * 4);
                y += yStride;
                bgra += bgraStride;
                if (odd)
                {
                    u += uStride;
                    v += vStride;
                }
            }
        }

        //-------------------------------------------------------------------------------------------------

        SIMD_INLINE void YuvToRgbaAvx2(__m256i y16, __m256i u16, __m256i v16, const __m256i& a0, __m256i* rgba)
        {
            const __m256i b16 = Avx2::YuvToBlue16<Base::Trect871>(y16, u16);
            const __m256i g16 = Avx2::YuvToGreen16<Base::Trect871>(y16, u16, v16);
            const __m256i r16 = Avx2::YuvToRed16<Base::Trect871>(y16, v16);
            const __m256i rg8 = _mm256_or_si256(r16, _mm256_slli_si256(g16, 1));
            const __m256i ba8 = _mm256_or_si256(b16, a0);
            __m256i rgba0 = _mm256_unpacklo_epi16(rg8, ba8);
            __m256i rgba1 = _mm256_unpackhi_epi16(rg8, ba8);
            Avx2::Permute2x128(rgba0, rgba1);
            _mm256_storeu_si256(rgba + 0, rgba0);
            _mm256_storeu_si256(rgba + 1, rgba1);
        }

        SIMD_INLINE void YuvToRgbaAvx2(const uint8_t* y, const uint8_t* u, const uint8_t* v, const __m256i& a0, uint8_t* rgba)
        {
            __m256i y8 = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i*)y), 0xD8);
            __m256i u8 = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i*)u), 0xD8);
            __m256i v8 = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i*)v), 0xD8);
            YuvToRgbaAvx2(Avx2::UnpackY<Base::Trect871, 0>(y8), Avx2::UnpackUV<Base::Trect871, 0>(u8), Avx2::UnpackUV<Base::Trect871, 0>(v8), a0, (__m256i*)rgba + 0);
            YuvToRgbaAvx2(Avx2::UnpackY<Base::Trect871, 1>(y8), Avx2::UnpackUV<Base::Trect871, 1>(u8), Avx2::UnpackUV<Base::Trect871, 1>(v8), a0, (__m256i*)rgba + 2);
        }

        template <bool align, bool mask, class T> SIMD_INLINE void YuvToRgba(const __m512i& y, const __m512i& u,
            const __m512i& v, const __m512i& a, uint8_t* rgba, const __mmask64* tails)
        {
            __m512i b = _mm512_permutexvar_epi32(K32_PERMUTE_FOR_TWO_UNPACK, YuvToBlue<T>(y, u));
            __m512i g = _mm512_permutexvar_epi32(K32_PERMUTE_FOR_TWO_UNPACK, YuvToGreen<T>(y, u, v));
            __m512i r = _mm512_permutexvar_epi32(K32_PERMUTE_FOR_TWO_UNPACK, YuvToRed<T>(y, v));
            __m512i rg0 = UnpackU8<0>(r, g);
            __m512i rg1 = UnpackU8<1>(r, g);
            __m512i ba0 = UnpackU8<0>(b, a);
            __m512i ba1 = UnpackU8<1>(b, a);
            Store<align, mask>(rgba + 0 * A, UnpackU16<0>(rg0, ba0), tails[0]);
            Store<align, mask>(rgba + 1 * A, UnpackU16<1>(rg0, ba0), tails[1]);
            Store<align, mask>(rgba + 2 * A, UnpackU16<0>(rg1, ba1), tails[2]);
            Store<align, mask>(rgba + 3 * A, UnpackU16<1>(rg1, ba1), tails[3]);
        }

        SIMD_INLINE void YuvToRgba(const uint8_t* y, const uint8_t* u, const uint8_t* v, const __m512i& a, uint8_t* rgba)
        {
            YuvToRgba<false, false, Base::Trect871>(_mm512_loadu_si512((const __m512i*)y),
                _mm512_loadu_si512((const __m512i*)u), _mm512_loadu_si512((const __m512i*)v), a, rgba, NULL);
        }

        void JpegYuv420pToRgba(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* rgba, size_t rgbaStride, uint8_t alpha, SimdYuvType)
        {
            size_t hL = height - 1, w2 = (width + 1) / 2, wA = AlignLo(width, A), wH = AlignLo(width, Avx2::A);
            Array8u buf(width * 2 + 6);
            uint8_t* bu = buf.data, * bv = buf.data + width + 3;
            __m512i a = _mm512_set1_epi8(alpha);
            __m256i a0 = _mm256_slli_si256(_mm256_set1_epi16(alpha), 1);
            for (size_t row = 0; row < height; ++row)
            {
                int odd = row & 1;
                JpegResampleRowHv2(bu, u, odd ? (row == hL ? u : u + uStride) : (row == 0 ? u : u - uStride), (int)w2, 0);
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + uStride) : (row == 0 ? v : v - uStride), (int)w2, 0);
                size_t col = 0;
                for (; col < wA; col += A)
                    YuvToRgba(y + col, bu + col, bv + col, a, rgba + col * 4);
                for (; col < wH; col += Avx2::A)
                    YuvToRgbaAvx2(y + col, bu + col, bv + col, a0, rgba + col * 4);
                for (; col < width; ++col)
                    Base::YuvToRgba<Base::Trect871>(y[col], bu[col], bv[col], alpha, rgba + col * 4);
                y += yStride;
                rgba += rgbaStride;
                if (odd)
                {
                    u += uStride;
                    v += vStride;
                }
            }
        }

        //-------------------------------------------------------------------------------------------------

        static void JpegYuv444pToBgr(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* bgr, size_t bgrStride, SimdYuvType yuvType)
        {
            if (width < Avx2::A)
                Base::Yuv444pToBgrV2(y, yStride, u, uStride, v, vStride, width, height, bgr, bgrStride, yuvType);
            else
                Yuv444pToBgrV2(y, yStride, u, uStride, v, vStride, width, height, bgr, bgrStride, yuvType);
        }

        static void JpegYuv444pToRgb(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* rgb, size_t rgbStride, SimdYuvType yuvType)
        {
            if (width < Avx2::A)
                Base::Yuv444pToRgbV2(y, yStride, u, uStride, v, vStride, width, height, rgb, rgbStride, yuvType);
            else
                Yuv444pToRgbV2(y, yStride, u, uStride, v, vStride, width, height, rgb, rgbStride, yuvType);
        }

        static void JpegYuv444pToBgra(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* bgra, size_t bgraStride, uint8_t alpha, SimdYuvType yuvType)
        {
            if (width < Avx2::A)
                Base::Yuv444pToBgraV2(y, yStride, u, uStride, v, vStride, width, height, bgra, bgraStride, alpha, yuvType);
            else if (width < A)
                Avx2::Yuv444pToBgraV2(y, yStride, u, uStride, v, vStride, width, height, bgra, bgraStride, alpha, yuvType);
            else
                Yuv444pToBgraV2(y, yStride, u, uStride, v, vStride, width, height, bgra, bgraStride, alpha, yuvType);
        }

        static void JpegYuv444pToRgba(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* rgba, size_t rgbaStride, uint8_t alpha, SimdYuvType yuvType)
        {
            if (width < Avx2::A)
            {
                Base::Yuv444pToRgbaV2(y, yStride, u, uStride, v, vStride, width, height, rgba, rgbaStride, alpha, yuvType);
                return;
            }
            if (width < A)
            {
                Avx2::Yuv444pToRgbaV2(y, yStride, u, uStride, v, vStride, width, height, rgba, rgbaStride, alpha, yuvType);
                return;
            }
            __m512i a = _mm512_set1_epi8(alpha);
            size_t alignedWidth = AlignLo(width, A);
            size_t tail = width - alignedWidth;
            __mmask64 tailMasks[5];
            tailMasks[0] = TailMask64(tail);
            for (size_t i = 0; i < 4; ++i)
                tailMasks[1 + i] = TailMask64(tail * 4 - A * i);
            for (size_t row = 0; row < height; ++row)
            {
                size_t col = 0;
                for (; col < alignedWidth; col += A)
                    YuvToRgba(y + col, u + col, v + col, a, rgba + col * 4);
                if (col < width)
                {
                    YuvToRgba<false, true, Base::Trect871>(
                        _mm512_maskz_loadu_epi8(tailMasks[0], y + col),
                        _mm512_maskz_loadu_epi8(tailMasks[0], u + col),
                        _mm512_maskz_loadu_epi8(tailMasks[0], v + col),
                        a, rgba + col * 4, tailMasks + 1);
                }
                y += yStride;
                u += uStride;
                v += vStride;
                rgba += rgbaStride;
            }
        }

        //-------------------------------------------------------------------------------------------------

        static void JpegYuvToRgbRow(uint8_t* out, const uint8_t* y, const uint8_t* u, const uint8_t* v, int count, int step)
        {
            if (step == 4)
            {
                __m512i a = _mm512_set1_epi8(0xFF);
                __m256i a0 = _mm256_slli_si256(_mm256_set1_epi16(0xFF), 1);
                int col = 0;
                for (; col <= count - (int)A; col += (int)A)
                    YuvToRgba(y + col, u + col, v + col, a, out + col * 4);
                for (; col <= count - (int)Avx2::A; col += (int)Avx2::A)
                    YuvToRgbaAvx2(y + col, u + col, v + col, a0, out + col * 4);
                for (; col < count; ++col)
                    Base::YuvToRgba<Base::Trect871>(y[col], u[col], v[col], 0xFF, out + col * 4);
                return;
            }
            for (int i = 0; i < count; ++i)
            {
                Base::YuvToRgb<Base::Trect871>(y[i], u[i], v[i], out);
                out[3] = 255;
                out += step;
            }
        }

        //-------------------------------------------------------------------------------------------------

        ImageJpegLoader::ImageJpegLoader(const ImageLoaderParam& param)
            : Avx2::ImageJpegLoader(param)
        {
            _context->idctBlock4 = JpegIdctBlock4;
            _context->resampleRowHv2 = JpegResampleRowHv2;
            _context->yuvToRgbRow = JpegYuvToRgbRow;
            switch (_param.format)
            {
            case SimdPixelFormatGray8:
                _context->rgbaToAny = Avx512bw::RgbaToGray;
                break;
            case SimdPixelFormatBgr24:
                _context->yuv444pToBgr = JpegYuv444pToBgr;
                _context->yuv420pToBgr = JpegYuv420pToBgr;
                _context->rgbaToAny = Avx512bw::BgraToRgb;
                break;
            case SimdPixelFormatBgra32:
                _context->yuv444pToBgra = JpegYuv444pToBgra;
                _context->yuv420pToBgra = JpegYuv420pToBgra;
                _context->rgbaToAny = Avx512bw::BgraToRgba;
                break;
            case SimdPixelFormatRgb24:
                _context->yuv444pToBgr = JpegYuv444pToRgb;
                _context->yuv420pToBgr = JpegYuv420pToRgb;
                _context->rgbaToAny = Avx512bw::BgraToBgr;
                break;
            case SimdPixelFormatRgba32:
                _context->yuv444pToBgra = JpegYuv444pToRgba;
                _context->yuv420pToBgra = JpegYuv420pToRgba;
                break;
            default:
                break;
            }
        }
    }
#endif
}
