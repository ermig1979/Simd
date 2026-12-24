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
#include "Simd/SimdEnable.h"
#include "Simd/SimdYuvToBgr.h"
#include "Simd/SimdInterleave.h"
#include "Simd/SimdSet.h"
#include "Simd/SimdStore.h"

namespace Simd
{
#ifdef SIMD_AVX2_ENABLE
    namespace Avx2
    {
        struct JpegIdct32
        {
            __m256i lo;
            __m256i hi;
        };

        struct JpegIdctRot
        {
            JpegIdct32 out0;
            JpegIdct32 out1;
        };

        struct JpegIdctRotConst
        {
            __m256i rot00;
            __m256i rot01;
            __m256i rot10;
            __m256i rot11;
            __m256i rot20;
            __m256i rot21;
            __m256i rot30;
            __m256i rot31;
        };

        SIMD_INLINE JpegIdctRot JpegIdctRotate(__m256i x, __m256i y, __m256i c0, __m256i c1)
        {
            __m256i lo = _mm256_unpacklo_epi16(x, y);
            __m256i hi = _mm256_unpackhi_epi16(x, y);
            JpegIdctRot rot;
            rot.out0.lo = _mm256_madd_epi16(lo, c0);
            rot.out0.hi = _mm256_madd_epi16(hi, c0);
            rot.out1.lo = _mm256_madd_epi16(lo, c1);
            rot.out1.hi = _mm256_madd_epi16(hi, c1);
            return rot;
        }

        SIMD_INLINE JpegIdct32 JpegIdctWiden(__m256i in)
        {
            __m256i zero = _mm256_setzero_si256();
            JpegIdct32 out;
            out.lo = _mm256_srai_epi32(_mm256_unpacklo_epi16(zero, in), 4);
            out.hi = _mm256_srai_epi32(_mm256_unpackhi_epi16(zero, in), 4);
            return out;
        }

        SIMD_INLINE JpegIdct32 JpegIdctAdd(JpegIdct32 a, JpegIdct32 b)
        {
            JpegIdct32 out;
            out.lo = _mm256_add_epi32(a.lo, b.lo);
            out.hi = _mm256_add_epi32(a.hi, b.hi);
            return out;
        }

        SIMD_INLINE JpegIdct32 JpegIdctSub(JpegIdct32 a, JpegIdct32 b)
        {
            JpegIdct32 out;
            out.lo = _mm256_sub_epi32(a.lo, b.lo);
            out.hi = _mm256_sub_epi32(a.hi, b.hi);
            return out;
        }

        template<int shift> SIMD_INLINE void JpegIdctButterfly(__m256i& dst0, __m256i& dst1, JpegIdct32 a, JpegIdct32 b, __m256i bias)
        {
            JpegIdct32 biased;
            biased.lo = _mm256_add_epi32(a.lo, bias);
            biased.hi = _mm256_add_epi32(a.hi, bias);
            JpegIdct32 sum = JpegIdctAdd(biased, b);
            JpegIdct32 dif = JpegIdctSub(biased, b);
            dst0 = _mm256_packs_epi32(_mm256_srai_epi32(sum.lo, shift), _mm256_srai_epi32(sum.hi, shift));
            dst1 = _mm256_packs_epi32(_mm256_srai_epi32(dif.lo, shift), _mm256_srai_epi32(dif.hi, shift));
        }

        template<int shift> SIMD_INLINE void JpegIdctPass(__m256i& row0, __m256i& row1, __m256i& row2, __m256i& row3,
            __m256i& row4, __m256i& row5, __m256i& row6, __m256i& row7, const JpegIdctRotConst& rot, __m256i bias)
        {
            JpegIdctRot rot26 = JpegIdctRotate(row2, row6, rot.rot00, rot.rot01);
            JpegIdct32 t2e = rot26.out0;
            JpegIdct32 t3e = rot26.out1;
            __m256i sum04 = _mm256_add_epi16(row0, row4);
            __m256i dif04 = _mm256_sub_epi16(row0, row4);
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
            __m256i sum17 = _mm256_add_epi16(row1, row7);
            __m256i sum35 = _mm256_add_epi16(row3, row5);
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

        SIMD_INLINE void JpegIdctInterleave16(__m256i& a, __m256i& b)
        {
            __m256i t = a;
            a = _mm256_unpacklo_epi16(a, b);
            b = _mm256_unpackhi_epi16(t, b);
        }

        SIMD_INLINE void JpegIdctInterleave8(__m256i& a, __m256i& b)
        {
            __m256i t = a;
            a = _mm256_unpacklo_epi8(a, b);
            b = _mm256_unpackhi_epi8(t, b);
        }

        SIMD_INLINE __m256i JpegIdctLoadRow2(const int16_t* src0, const int16_t* src1)
        {
            return Set(_mm_loadu_si128((const __m128i*)src0), _mm_loadu_si128((const __m128i*)src1));
        }

        SIMD_INLINE __m256i JpegAcOr(const int16_t* src)
        {
            const __m256i* p = (const __m256i*)src;
            // Clear only the DC coefficient of the first row.
            __m256i ac = _mm256_insert_epi16(_mm256_loadu_si256(p), 0, 0);
            for (int i = 1; i < 4; ++i)
                ac = _mm256_or_si256(ac, _mm256_loadu_si256(p + i));
            return ac;
        }

        static void JpegIdctBlock2(const int16_t* src, uint8_t* dst, int stride, int acMask)
        {
            if (acMask == 1 || acMask == 2)
                return Sse41::JpegIdctBlock2(src, dst, stride, acMask);
            if (acMask < 0)
            {
                __m256i ac = _mm256_or_si256(JpegAcOr(src), JpegAcOr(src + 64));
                acMask = !_mm256_testz_si256(ac, ac);
            }
            if (!acMask)
            {
                __m128i lo = _mm_set1_epi16(((src[0] + 4) >> 3) + 128);
                __m128i hi = _mm_set1_epi16(((src[64] + 4) >> 3) + 128);
                __m128i pixels = _mm_packus_epi16(lo, hi);
                for (int row = 0; row < 8; ++row, dst += stride)
                    _mm_storeu_si128((__m128i*)dst, pixels);
                return;
            }
            JpegIdctRotConst rot;
            rot.rot00 = SetInt16(Base::JpegIdctK00, Base::JpegIdctK00 + Base::JpegIdctK01);
            rot.rot01 = SetInt16(Base::JpegIdctK00 + Base::JpegIdctK02, Base::JpegIdctK00);
            rot.rot10 = SetInt16(Base::JpegIdctK03 + Base::JpegIdctK08, Base::JpegIdctK03);
            rot.rot11 = SetInt16(Base::JpegIdctK03, Base::JpegIdctK03 + Base::JpegIdctK09);
            rot.rot20 = SetInt16(Base::JpegIdctK10 + Base::JpegIdctK04, Base::JpegIdctK10);
            rot.rot21 = SetInt16(Base::JpegIdctK10, Base::JpegIdctK10 + Base::JpegIdctK06);
            rot.rot30 = SetInt16(Base::JpegIdctK11 + Base::JpegIdctK05, Base::JpegIdctK11);
            rot.rot31 = SetInt16(Base::JpegIdctK11, Base::JpegIdctK11 + Base::JpegIdctK07);
            __m256i bias0 = _mm256_set1_epi32(512);
            __m256i bias1 = _mm256_set1_epi32(65536 + (128 << 17));
            const int16_t* src1 = src + 64;
            __m256i row0 = JpegIdctLoadRow2(src + 0 * 8, src1 + 0 * 8);
            __m256i row1 = JpegIdctLoadRow2(src + 1 * 8, src1 + 1 * 8);
            __m256i row2 = JpegIdctLoadRow2(src + 2 * 8, src1 + 2 * 8);
            __m256i row3 = JpegIdctLoadRow2(src + 3 * 8, src1 + 3 * 8);
            __m256i row4 = JpegIdctLoadRow2(src + 4 * 8, src1 + 4 * 8);
            __m256i row5 = JpegIdctLoadRow2(src + 5 * 8, src1 + 5 * 8);
            __m256i row6 = JpegIdctLoadRow2(src + 6 * 8, src1 + 6 * 8);
            __m256i row7 = JpegIdctLoadRow2(src + 7 * 8, src1 + 7 * 8);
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

            __m256i p0 = _mm256_packus_epi16(row0, row1);
            __m256i p1 = _mm256_packus_epi16(row2, row3);
            __m256i p2 = _mm256_packus_epi16(row4, row5);
            __m256i p3 = _mm256_packus_epi16(row6, row7);

            JpegIdctInterleave8(p0, p2);
            JpegIdctInterleave8(p1, p3);

            JpegIdctInterleave8(p0, p1);
            JpegIdctInterleave8(p2, p3);

            JpegIdctInterleave8(p0, p2);
            JpegIdctInterleave8(p1, p3);

            p0 = _mm256_permute4x64_epi64(p0, 0xD8);
            p1 = _mm256_permute4x64_epi64(p1, 0xD8);
            p2 = _mm256_permute4x64_epi64(p2, 0xD8);
            p3 = _mm256_permute4x64_epi64(p3, 0xD8);
            _mm_storeu_si128((__m128i*)(dst + 0 * stride), _mm256_castsi256_si128(p0));
            _mm_storeu_si128((__m128i*)(dst + 1 * stride), _mm256_extracti128_si256(p0, 1));
            _mm_storeu_si128((__m128i*)(dst + 2 * stride), _mm256_castsi256_si128(p2));
            _mm_storeu_si128((__m128i*)(dst + 3 * stride), _mm256_extracti128_si256(p2, 1));
            _mm_storeu_si128((__m128i*)(dst + 4 * stride), _mm256_castsi256_si128(p1));
            _mm_storeu_si128((__m128i*)(dst + 5 * stride), _mm256_extracti128_si256(p1, 1));
            _mm_storeu_si128((__m128i*)(dst + 6 * stride), _mm256_castsi256_si128(p3));
            _mm_storeu_si128((__m128i*)(dst + 7 * stride), _mm256_extracti128_si256(p3, 1));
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

        static uint8_t* JpegResampleRowHv2(uint8_t* out, const uint8_t* inNear, const uint8_t* inFar, int w, int)
        {
            if (w == 1)
            {
                out[0] = out[1] = JpegDiv4(3 * inNear[0] + inFar[0] + 2);
                return out;
            }
            int t1 = 3 * inNear[0] + inFar[0];
            __m256i bias = _mm256_set1_epi16(8);
            int i = 0;
            for (; i < ((w - 1) & ~15); i += 16)
            {
                __m128i n = _mm_loadu_si128((const __m128i*)(inNear + i));
                __m128i f = _mm_loadu_si128((const __m128i*)(inFar + i));
                __m256i pairs = _mm256_set_m128i(_mm_unpackhi_epi8(n, f), _mm_unpacklo_epi8(n, f));
                __m256i curr = _mm256_maddubs_epi16(pairs, _mm256_set1_epi16(0x0103));
                __m256i swap = _mm256_permute2x128_si256(curr, curr, 0x01);
                __m256i prev = _mm256_alignr_epi8(curr, _mm256_insert_epi16(swap, t1, 7), 14);
                int t2 = 3 * inNear[i + 16] + inFar[i + 16];
                __m256i next = _mm256_alignr_epi8(_mm256_insert_epi16(swap, t2, 8), curr, 2);
                __m256i curr4 = _mm256_slli_epi16(curr, 2);
                __m256i currBias = _mm256_add_epi16(curr4, bias);
                __m256i even = _mm256_add_epi16(_mm256_sub_epi16(prev, curr), currBias);
                __m256i odd = _mm256_add_epi16(_mm256_sub_epi16(next, curr), currBias);
                __m256i lo = _mm256_srli_epi16(_mm256_unpacklo_epi16(even, odd), 4);
                __m256i hi = _mm256_srli_epi16(_mm256_unpackhi_epi16(even, odd), 4);
                _mm256_storeu_si256((__m256i*)(out + i * 2), _mm256_packus_epi16(lo, hi));
                t1 = 3 * inNear[i + 15] + inFar[i + 15];
            }
            __m128i bias8 = _mm_set1_epi16(8);
            for (; i < ((w - 1) & ~7); i += 8)
            {
                __m128i n = _mm_loadl_epi64((const __m128i*)(inNear + i));
                __m128i f = _mm_loadl_epi64((const __m128i*)(inFar + i));
                __m128i curr = _mm_maddubs_epi16(_mm_unpacklo_epi8(n, f), _mm_set1_epi16(0x0103));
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

        SIMD_INLINE void YuvToBgr(const uint8_t* y, const uint8_t* u, const uint8_t* v, uint8_t* bgr)
        {
            __m256i y8 = _mm256_loadu_si256((const __m256i*)y);
            __m256i u8 = _mm256_loadu_si256((const __m256i*)u);
            __m256i v8 = _mm256_loadu_si256((const __m256i*)v);
            __m256i blue = YuvToBlue<Base::Trect871>(y8, u8);
            __m256i green = YuvToGreen<Base::Trect871>(y8, u8, v8);
            __m256i red = YuvToRed<Base::Trect871>(y8, v8);
            _mm256_storeu_si256((__m256i*)bgr + 0, InterleaveBgr<0>(blue, green, red));
            _mm256_storeu_si256((__m256i*)bgr + 1, InterleaveBgr<1>(blue, green, red));
            _mm256_storeu_si256((__m256i*)bgr + 2, InterleaveBgr<2>(blue, green, red));
        }

        void JpegYuv420pToBgr(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* bgr, size_t bgrStride, SimdYuvType)
        {
            size_t hL = height - 1, w2 = (width + 1) / 2, wA = AlignLo(width, A);
            Array8u buf(width * 2 + 6);
            uint8_t* bu = buf.data, * bv = buf.data + width + 3;
            for (size_t row = 0; row < height; ++row)
            {
                int odd = row & 1;
                JpegResampleRowHv2(bu, u, odd ? (row == hL ? u : u + uStride) : (row == 0 ? u : u - uStride), (int)w2, 0);
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + vStride) : (row == 0 ? v : v - vStride), (int)w2, 0);
                for (size_t col = 0; col < wA; col += A)
                    YuvToBgr(y + col, bu + col, bv + col, bgr + col * 3);
                for (size_t col = wA; col < width; ++col)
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

        SIMD_INLINE void YuvToRgb(const uint8_t* y, const uint8_t* u, const uint8_t* v, uint8_t* rgb)
        {
            __m256i y8 = _mm256_loadu_si256((const __m256i*)y);
            __m256i u8 = _mm256_loadu_si256((const __m256i*)u);
            __m256i v8 = _mm256_loadu_si256((const __m256i*)v);
            __m256i blue = YuvToBlue<Base::Trect871>(y8, u8);
            __m256i green = YuvToGreen<Base::Trect871>(y8, u8, v8);
            __m256i red = YuvToRed<Base::Trect871>(y8, v8);
            _mm256_storeu_si256((__m256i*)rgb + 0, InterleaveBgr<0>(red, green, blue));
            _mm256_storeu_si256((__m256i*)rgb + 1, InterleaveBgr<1>(red, green, blue));
            _mm256_storeu_si256((__m256i*)rgb + 2, InterleaveBgr<2>(red, green, blue));
        }

        void JpegYuv420pToRgb(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* rgb, size_t rgbStride, SimdYuvType)
        {
            size_t hL = height - 1, w2 = (width + 1) / 2, wA = AlignLo(width, A);
            Array8u buf(width * 2 + 6);
            uint8_t* bu = buf.data, * bv = buf.data + width + 3;
            for (size_t row = 0; row < height; ++row)
            {
                int odd = row & 1;
                JpegResampleRowHv2(bu, u, odd ? (row == hL ? u : u + uStride) : (row == 0 ? u : u - uStride), (int)w2, 0);
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + vStride) : (row == 0 ? v : v - vStride), (int)w2, 0);
                for (size_t col = 0; col < wA; col += A)
                    YuvToRgb(y + col, bu + col, bv + col, rgb + col * 3);
                for (size_t col = wA; col < width; ++col)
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

        SIMD_INLINE void YuvToBgra16(__m256i y16, __m256i u16, __m256i v16, const __m256i& a0, __m256i* bgra)
        {
            const __m256i b16 = YuvToBlue16<Base::Trect871>(y16, u16);
            const __m256i g16 = YuvToGreen16<Base::Trect871>(y16, u16, v16);
            const __m256i r16 = YuvToRed16<Base::Trect871>(y16, v16);
            const __m256i bg8 = _mm256_or_si256(b16, _mm256_slli_si256(g16, 1));
            const __m256i ra8 = _mm256_or_si256(r16, a0);
            __m256i bgra0 = _mm256_unpacklo_epi16(bg8, ra8);
            __m256i bgra1 = _mm256_unpackhi_epi16(bg8, ra8);
            Permute2x128(bgra0, bgra1);
            _mm256_storeu_si256(bgra + 0, bgra0);
            _mm256_storeu_si256(bgra + 1, bgra1);
        }

        SIMD_INLINE void YuvToBgra(const uint8_t* y, const uint8_t* u, const uint8_t* v, const __m256i& a0, uint8_t* bgra)
        {
            __m256i y8 = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i*)y), 0xD8);
            __m256i u8 = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i*)u), 0xD8);
            __m256i v8 = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i*)v), 0xD8);
            YuvToBgra16(UnpackY<Base::Trect871, 0>(y8), UnpackUV<Base::Trect871, 0>(u8), UnpackUV<Base::Trect871, 0>(v8), a0, (__m256i*)bgra + 0);
            YuvToBgra16(UnpackY<Base::Trect871, 1>(y8), UnpackUV<Base::Trect871, 1>(u8), UnpackUV<Base::Trect871, 1>(v8), a0, (__m256i*)bgra + 2);
        }

        void JpegYuv420pToBgra(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* bgra, size_t bgraStride, uint8_t alpha, SimdYuvType)
        {
            size_t hL = height - 1, w2 = (width + 1) / 2, wA = AlignLo(width, A);
            Array8u buf(width * 2 + 6);
            uint8_t* bu = buf.data, * bv = buf.data + width + 3;
            __m256i a0 = _mm256_slli_si256(_mm256_set1_epi16(alpha), 1);
            for (size_t row = 0; row < height; ++row)
            {
                int odd = row & 1;
                JpegResampleRowHv2(bu, u, odd ? (row == hL ? u : u + uStride) : (row == 0 ? u : u - uStride), (int)w2, 0);
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + vStride) : (row == 0 ? v : v - vStride), (int)w2, 0);
                for (size_t col = 0; col < wA; col += A)
                    YuvToBgra(y + col, bu + col, bv + col, a0, bgra + col * 4);
                for (size_t col = wA; col < width; ++col)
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

        SIMD_INLINE void YuvToRgba16(__m256i y16, __m256i u16, __m256i v16, const __m256i& a0, __m256i* rgba)
        {
            const __m256i b16 = YuvToBlue16<Base::Trect871>(y16, u16);
            const __m256i g16 = YuvToGreen16<Base::Trect871>(y16, u16, v16);
            const __m256i r16 = YuvToRed16<Base::Trect871>(y16, v16);
            const __m256i rg8 = _mm256_or_si256(r16, _mm256_slli_si256(g16, 1));
            const __m256i ba8 = _mm256_or_si256(b16, a0);
            __m256i rgba0 = _mm256_unpacklo_epi16(rg8, ba8);
            __m256i rgba1 = _mm256_unpackhi_epi16(rg8, ba8);
            Permute2x128(rgba0, rgba1);
            _mm256_storeu_si256(rgba + 0, rgba0);
            _mm256_storeu_si256(rgba + 1, rgba1);
        }

        SIMD_INLINE void YuvToRgba(const uint8_t* y, const uint8_t* u, const uint8_t* v, const __m256i& a0, uint8_t* rgba)
        {
            __m256i y8 = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i*)y), 0xD8);
            __m256i u8 = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i*)u), 0xD8);
            __m256i v8 = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i*)v), 0xD8);
            YuvToRgba16(UnpackY<Base::Trect871, 0>(y8), UnpackUV<Base::Trect871, 0>(u8), UnpackUV<Base::Trect871, 0>(v8), a0, (__m256i*)rgba + 0);
            YuvToRgba16(UnpackY<Base::Trect871, 1>(y8), UnpackUV<Base::Trect871, 1>(u8), UnpackUV<Base::Trect871, 1>(v8), a0, (__m256i*)rgba + 2);
        }

        void JpegYuv420pToRgba(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* rgba, size_t rgbaStride, uint8_t alpha, SimdYuvType)
        {
            size_t hL = height - 1, w2 = (width + 1) / 2, wA = AlignLo(width, A);
            Array8u buf(width * 2 + 6);
            uint8_t* bu = buf.data, * bv = buf.data + width + 3;
            __m256i a0 = _mm256_slli_si256(_mm256_set1_epi16(alpha), 1);
            for (size_t row = 0; row < height; ++row)
            {
                int odd = row & 1;
                JpegResampleRowHv2(bu, u, odd ? (row == hL ? u : u + uStride) : (row == 0 ? u : u - uStride), (int)w2, 0);
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + vStride) : (row == 0 ? v : v - vStride), (int)w2, 0);
                for (size_t col = 0; col < wA; col += A)
                    YuvToRgba(y + col, bu + col, bv + col, a0, rgba + col * 4);
                for (size_t col = wA; col < width; ++col)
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
            if (width < A)
                Base::Yuv444pToBgrV2(y, yStride, u, uStride, v, vStride, width, height, bgr, bgrStride, yuvType);
            else
                Yuv444pToBgrV2(y, yStride, u, uStride, v, vStride, width, height, bgr, bgrStride, yuvType);
        }

        static void JpegYuv444pToRgb(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* rgb, size_t rgbStride, SimdYuvType yuvType)
        {
            if (width < A)
                Base::Yuv444pToRgbV2(y, yStride, u, uStride, v, vStride, width, height, rgb, rgbStride, yuvType);
            else
                Yuv444pToRgbV2(y, yStride, u, uStride, v, vStride, width, height, rgb, rgbStride, yuvType);
        }

        static void JpegYuv444pToBgra(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* bgra, size_t bgraStride, uint8_t alpha, SimdYuvType yuvType)
        {
            if (width < A)
                Base::Yuv444pToBgraV2(y, yStride, u, uStride, v, vStride, width, height, bgra, bgraStride, alpha, yuvType);
            else
                Yuv444pToBgraV2(y, yStride, u, uStride, v, vStride, width, height, bgra, bgraStride, alpha, yuvType);
        }

        static void JpegYuv444pToRgba(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* rgba, size_t rgbaStride, uint8_t alpha, SimdYuvType yuvType)
        {
            if (width < A)
                Base::Yuv444pToRgbaV2(y, yStride, u, uStride, v, vStride, width, height, rgba, rgbaStride, alpha, yuvType);
            else
                Yuv444pToRgbaV2(y, yStride, u, uStride, v, vStride, width, height, rgba, rgbaStride, alpha, yuvType);
        }

        //-------------------------------------------------------------------------------------------------

        static void JpegYuvToRgbRow(uint8_t* out, const uint8_t* y, const uint8_t* u, const uint8_t* v, int count, int step)
        {
            if (step == 4)
            {
                __m256i a0 = _mm256_slli_si256(_mm256_set1_epi16(0xFF), 1);
                int col = 0;
                for (; col <= count - (int)A; col += (int)A)
                    YuvToRgba(y + col, u + col, v + col, a0, out + col * 4);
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

        struct JpegAmplitude
        {
            static SIMD_INLINE void ClearAc(short* data)
            {
                // StoreDc clears coefficients 1..15 together with the DC store.
                for (int i = 16; i < 64; i += 16)
                    _mm256_storeu_si256((__m256i*)(data + i), _mm256_setzero_si256());
            }

            static SIMD_INLINE void StoreDc(short* data, int dc)
            {
                // Keep the sign bit of DC without sign-extending it into the first AC coefficient.
                __m128i value = _mm_cvtsi32_si128(uint16_t(dc));
                _mm256_storeu_si256((__m256i*)data, _mm256_zextsi128_si256(value));
            }

            static SIMD_INLINE int Extend(int value, int sign, int bits)
            {
                // A zero leading bit requires subtracting (1 << bits) - 1.
                return value - int(_bzhi_u32(~unsigned(sign), bits));
            }
        };

        ImageJpegLoader::ImageJpegLoader(const ImageLoaderParam& param)
            : Sse41::ImageJpegLoader(param)
        {
            if (Avx2::Enable)
                _context->getDecodeBlock = Base::JpegGetDecodeBlock<JpegAmplitude>;
            _context->idctBlock2 = JpegIdctBlock2;
            _context->resampleRowHv2 = JpegResampleRowHv2;
            _context->yuvToRgbRow = JpegYuvToRgbRow;
            switch (_param.format)
            {
            case SimdPixelFormatGray8:
                _context->rgbaToAny = Avx2::RgbaToGray;
                break;
            case SimdPixelFormatBgr24:
                _context->yuv444pToBgr = JpegYuv444pToBgr;
                _context->yuv420pToBgr = JpegYuv420pToBgr;
                _context->rgbaToAny = Avx2::BgraToRgb;
                break;
            case SimdPixelFormatBgra32:
                _context->yuv444pToBgra = JpegYuv444pToBgra;
                _context->yuv420pToBgra = JpegYuv420pToBgra;
                _context->rgbaToAny = Avx2::BgraToRgba;
                break;
            case SimdPixelFormatRgb24:
                _context->yuv444pToBgr = JpegYuv444pToRgb;
                _context->yuv420pToBgr = JpegYuv420pToRgb;
                _context->rgbaToAny = Avx2::BgraToBgr;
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
