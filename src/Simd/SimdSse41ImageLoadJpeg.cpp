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
#include "Simd/SimdCpu.h"
#include "Simd/SimdBase.h"
#include "Simd/SimdSse41.h"
#include "Simd/SimdYuvToBgr.h"
#include "Simd/SimdInterleave.h"
#include "Simd/SimdSet.h"
#include "Simd/SimdStore.h"

namespace Simd
{
#ifdef SIMD_SSE41_ENABLE
    namespace Sse41
    {
        struct JpegIdct32
        {
            __m128i lo;
            __m128i hi;
        };

        struct JpegIdctRot
        {
            JpegIdct32 out0;
            JpegIdct32 out1;
        };

        struct JpegIdctRotConst
        {
            __m128i rot00;
            __m128i rot01;
            __m128i rot10;
            __m128i rot11;
            __m128i rot20;
            __m128i rot21;
            __m128i rot30;
            __m128i rot31;
        };

        SIMD_INLINE JpegIdctRot JpegIdctRotate(__m128i x, __m128i y, __m128i c0, __m128i c1)
        {
            __m128i lo = _mm_unpacklo_epi16(x, y);
            __m128i hi = _mm_unpackhi_epi16(x, y);
            JpegIdctRot rot;
            rot.out0.lo = _mm_madd_epi16(lo, c0);
            rot.out0.hi = _mm_madd_epi16(hi, c0);
            rot.out1.lo = _mm_madd_epi16(lo, c1);
            rot.out1.hi = _mm_madd_epi16(hi, c1);
            return rot;
        }

        SIMD_INLINE JpegIdct32 JpegIdctWiden(__m128i in)
        {
            __m128i zero = _mm_setzero_si128();
            JpegIdct32 out;
            out.lo = _mm_srai_epi32(_mm_unpacklo_epi16(zero, in), 4);
            out.hi = _mm_srai_epi32(_mm_unpackhi_epi16(zero, in), 4);
            return out;
        }

        SIMD_INLINE JpegIdct32 JpegIdctAdd(JpegIdct32 a, JpegIdct32 b)
        {
            JpegIdct32 out;
            out.lo = _mm_add_epi32(a.lo, b.lo);
            out.hi = _mm_add_epi32(a.hi, b.hi);
            return out;
        }

        SIMD_INLINE JpegIdct32 JpegIdctSub(JpegIdct32 a, JpegIdct32 b)
        {
            JpegIdct32 out;
            out.lo = _mm_sub_epi32(a.lo, b.lo);
            out.hi = _mm_sub_epi32(a.hi, b.hi);
            return out;
        }

        template<int shift> SIMD_INLINE void JpegIdctButterfly(__m128i& dst0, __m128i& dst1, JpegIdct32 a, JpegIdct32 b, __m128i bias)
        {
            JpegIdct32 biased;
            biased.lo = _mm_add_epi32(a.lo, bias);
            biased.hi = _mm_add_epi32(a.hi, bias);
            JpegIdct32 sum = JpegIdctAdd(biased, b);
            JpegIdct32 dif = JpegIdctSub(biased, b);
            dst0 = _mm_packs_epi32(_mm_srai_epi32(sum.lo, shift), _mm_srai_epi32(sum.hi, shift));
            dst1 = _mm_packs_epi32(_mm_srai_epi32(dif.lo, shift), _mm_srai_epi32(dif.hi, shift));
        }

        template<int shift> SIMD_INLINE void JpegIdctPass(__m128i& row0, __m128i& row1, __m128i& row2, __m128i& row3,
            __m128i& row4, __m128i& row5, __m128i& row6, __m128i& row7, const JpegIdctRotConst& rot, __m128i bias)
        {
            JpegIdctRot rot26 = JpegIdctRotate(row2, row6, rot.rot00, rot.rot01);
            JpegIdct32 t2e = rot26.out0;
            JpegIdct32 t3e = rot26.out1;
            __m128i sum04 = _mm_add_epi16(row0, row4);
            __m128i dif04 = _mm_sub_epi16(row0, row4);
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
            __m128i sum17 = _mm_add_epi16(row1, row7);
            __m128i sum35 = _mm_add_epi16(row3, row5);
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

        SIMD_INLINE void JpegIdctInterleave16(__m128i& a, __m128i& b)
        {
            __m128i t = a;
            a = _mm_unpacklo_epi16(a, b);
            b = _mm_unpackhi_epi16(t, b);
        }

        SIMD_INLINE void JpegIdctInterleave8(__m128i& a, __m128i& b)
        {
            __m128i t = a;
            a = _mm_unpacklo_epi8(a, b);
            b = _mm_unpackhi_epi8(t, b);
        }

        SIMD_INLINE bool JpegIdctIsDcOnly(const int16_t* src)
        {
            __m128i ac = _mm_srli_si128(_mm_loadu_si128((const __m128i*)src), 2);
            for (int i = 8; i < 64; i += 8)
                ac = _mm_or_si128(ac, _mm_loadu_si128((const __m128i*)(src + i)));
            return _mm_testz_si128(ac, ac) != 0;
        }

        SIMD_INLINE void JpegIdctStoreDc(const int16_t* src, uint8_t* dst, int stride)
        {
            // Match the fixed-point rounding in Base::JpegIdct<int, uint8_t, 1>.
            int value = (src[0] * 16384 + 65536 + (128 << 17)) >> 17;
            value = value < 0 ? 0 : value > 255 ? 255 : value;
            __m128i pixels = _mm_set1_epi8((char)value);
            for (int row = 0; row < 8; ++row, dst += stride)
                _mm_storel_epi64((__m128i*)dst, pixels);
        }

        // With coefficients 4..7 zero, fold the rotations into four even and four odd dot products.
        template<int shift> SIMD_INLINE void JpegIdctPass4(__m128i& row0, __m128i& row1, __m128i& row2, __m128i& row3,
            __m128i& row4, __m128i& row5, __m128i& row6, __m128i& row7, __m128i bias)
        {
            const int a = Base::JpegIdctK03 + Base::JpegIdctK08;
            const int b = Base::JpegIdctK03 + Base::JpegIdctK09;
            const int c = Base::JpegIdctK00 + Base::JpegIdctK02;
            JpegIdctRot e01 = JpegIdctRotate(row0, row2, SetInt16(4096, c), SetInt16(4096, Base::JpegIdctK00));
            JpegIdctRot e23 = JpegIdctRotate(row0, row2, SetInt16(4096, -Base::JpegIdctK00), SetInt16(4096, -c));
            JpegIdctRot o01 = JpegIdctRotate(row1, row3, SetInt16(a + Base::JpegIdctK11 + Base::JpegIdctK07, Base::JpegIdctK03),
                SetInt16(Base::JpegIdctK03, b + Base::JpegIdctK10 + Base::JpegIdctK06));
            JpegIdctRot o23 = JpegIdctRotate(row1, row3, SetInt16(Base::JpegIdctK03 + Base::JpegIdctK11, b),
                SetInt16(a, Base::JpegIdctK03 + Base::JpegIdctK10));
            JpegIdctButterfly<shift>(row0, row7, e01.out0, o01.out0, bias);
            JpegIdctButterfly<shift>(row1, row6, e01.out1, o01.out1, bias);
            JpegIdctButterfly<shift>(row2, row5, e23.out0, o23.out0, bias);
            JpegIdctButterfly<shift>(row3, row4, e23.out1, o23.out1, bias);
        }

        template<bool sparse> static void JpegIdctBlock(const int16_t* src, uint8_t* dst, int stride)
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
            __m128i bias0 = _mm_set1_epi32(512);
            __m128i bias1 = _mm_set1_epi32(65536 + (128 << 17));
            __m128i row0 = sparse ? _mm_loadl_epi64((const __m128i*)(src + 0 * 8)) : _mm_loadu_si128((const __m128i*)(src + 0 * 8));
            __m128i row1 = sparse ? _mm_loadl_epi64((const __m128i*)(src + 1 * 8)) : _mm_loadu_si128((const __m128i*)(src + 1 * 8));
            __m128i row2 = sparse ? _mm_loadl_epi64((const __m128i*)(src + 2 * 8)) : _mm_loadu_si128((const __m128i*)(src + 2 * 8));
            __m128i row3 = sparse ? _mm_loadl_epi64((const __m128i*)(src + 3 * 8)) : _mm_loadu_si128((const __m128i*)(src + 3 * 8));
            __m128i row4 = sparse ? _mm_setzero_si128() : _mm_loadu_si128((const __m128i*)(src + 4 * 8));
            __m128i row5 = sparse ? _mm_setzero_si128() : _mm_loadu_si128((const __m128i*)(src + 5 * 8));
            __m128i row6 = sparse ? _mm_setzero_si128() : _mm_loadu_si128((const __m128i*)(src + 6 * 8));
            __m128i row7 = sparse ? _mm_setzero_si128() : _mm_loadu_si128((const __m128i*)(src + 7 * 8));
            if (sparse)
                JpegIdctPass4<10>(row0, row1, row2, row3, row4, row5, row6, row7, bias0);
            else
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

            if (sparse)
                JpegIdctPass4<17>(row0, row1, row2, row3, row4, row5, row6, row7, bias1);
            else
                JpegIdctPass<17>(row0, row1, row2, row3, row4, row5, row6, row7, rot, bias1);

            __m128i p0 = _mm_packus_epi16(row0, row1);
            __m128i p1 = _mm_packus_epi16(row2, row3);
            __m128i p2 = _mm_packus_epi16(row4, row5);
            __m128i p3 = _mm_packus_epi16(row6, row7);

            JpegIdctInterleave8(p0, p2);
            JpegIdctInterleave8(p1, p3);

            JpegIdctInterleave8(p0, p1);
            JpegIdctInterleave8(p2, p3);

            JpegIdctInterleave8(p0, p2);
            JpegIdctInterleave8(p1, p3);

            StoreHalf<0>((__m128i*)(dst + 0 * stride), p0);
            StoreHalf<1>((__m128i*)(dst + 1 * stride), p0);
            StoreHalf<0>((__m128i*)(dst + 2 * stride), p2);
            StoreHalf<1>((__m128i*)(dst + 3 * stride), p2);
            StoreHalf<0>((__m128i*)(dst + 4 * stride), p1);
            StoreHalf<1>((__m128i*)(dst + 5 * stride), p1);
            StoreHalf<0>((__m128i*)(dst + 6 * stride), p3);
            StoreHalf<1>((__m128i*)(dst + 7 * stride), p3);
        }

        static void JpegIdctBlock(const int16_t* src, uint8_t* dst, int stride, int last)
        {
            if (last == 0 || (last < 0 && JpegIdctIsDcOnly(src)))
                JpegIdctStoreDc(src, dst, stride);
            else if (last > 0 && last < 10)
                JpegIdctBlock<true>(src, dst, stride);
            else
                JpegIdctBlock<false>(src, dst, stride);
        }

        SIMD_INLINE void JpegIdctLoadConstants(JpegIdctRotConst& rot, __m128i& bias0, __m128i& bias1)
        {
            rot.rot00 = SetInt16(Base::JpegIdctK00, Base::JpegIdctK00 + Base::JpegIdctK01);
            rot.rot01 = SetInt16(Base::JpegIdctK00 + Base::JpegIdctK02, Base::JpegIdctK00);
            rot.rot10 = SetInt16(Base::JpegIdctK03 + Base::JpegIdctK08, Base::JpegIdctK03);
            rot.rot11 = SetInt16(Base::JpegIdctK03, Base::JpegIdctK03 + Base::JpegIdctK09);
            rot.rot20 = SetInt16(Base::JpegIdctK10 + Base::JpegIdctK04, Base::JpegIdctK10);
            rot.rot21 = SetInt16(Base::JpegIdctK10, Base::JpegIdctK10 + Base::JpegIdctK06);
            rot.rot30 = SetInt16(Base::JpegIdctK11 + Base::JpegIdctK05, Base::JpegIdctK11);
            rot.rot31 = SetInt16(Base::JpegIdctK11, Base::JpegIdctK11 + Base::JpegIdctK07);
            bias0 = _mm_set1_epi32(512);
            bias1 = _mm_set1_epi32(65536 + (128 << 17));
        }

        SIMD_INLINE void JpegIdctLoadRows(const int16_t* src, __m128i& row0, __m128i& row1, __m128i& row2, __m128i& row3,
            __m128i& row4, __m128i& row5, __m128i& row6, __m128i& row7)
        {
            row0 = _mm_loadu_si128((const __m128i*)(src + 0 * 8));
            row1 = _mm_loadu_si128((const __m128i*)(src + 1 * 8));
            row2 = _mm_loadu_si128((const __m128i*)(src + 2 * 8));
            row3 = _mm_loadu_si128((const __m128i*)(src + 3 * 8));
            row4 = _mm_loadu_si128((const __m128i*)(src + 4 * 8));
            row5 = _mm_loadu_si128((const __m128i*)(src + 5 * 8));
            row6 = _mm_loadu_si128((const __m128i*)(src + 6 * 8));
            row7 = _mm_loadu_si128((const __m128i*)(src + 7 * 8));
        }

        SIMD_INLINE void JpegIdctStore(uint8_t* dst, int stride, __m128i row0, __m128i row1, __m128i row2, __m128i row3,
            __m128i row4, __m128i row5, __m128i row6, __m128i row7)
        {
            __m128i p0 = _mm_packus_epi16(row0, row1);
            __m128i p1 = _mm_packus_epi16(row2, row3);
            __m128i p2 = _mm_packus_epi16(row4, row5);
            __m128i p3 = _mm_packus_epi16(row6, row7);

            JpegIdctInterleave8(p0, p2);
            JpegIdctInterleave8(p1, p3);

            JpegIdctInterleave8(p0, p1);
            JpegIdctInterleave8(p2, p3);

            JpegIdctInterleave8(p0, p2);
            JpegIdctInterleave8(p1, p3);

            _mm_storel_epi64((__m128i*)(dst + 0 * stride), p0);
            _mm_storel_epi64((__m128i*)(dst + 1 * stride), _mm_srli_si128(p0, 8));
            _mm_storel_epi64((__m128i*)(dst + 2 * stride), p2);
            _mm_storel_epi64((__m128i*)(dst + 3 * stride), _mm_srli_si128(p2, 8));
            _mm_storel_epi64((__m128i*)(dst + 4 * stride), p1);
            _mm_storel_epi64((__m128i*)(dst + 5 * stride), _mm_srli_si128(p1, 8));
            _mm_storel_epi64((__m128i*)(dst + 6 * stride), p3);
            _mm_storel_epi64((__m128i*)(dst + 7 * stride), _mm_srli_si128(p3, 8));
        }

        template<int shift> SIMD_INLINE void JpegIdctPass2(
            __m128i& a0, __m128i& a1, __m128i& a2, __m128i& a3, __m128i& a4, __m128i& a5, __m128i& a6, __m128i& a7,
            __m128i& b0, __m128i& b1, __m128i& b2, __m128i& b3, __m128i& b4, __m128i& b5, __m128i& b6, __m128i& b7,
            const JpegIdctRotConst& rot, __m128i bias)
        {
            JpegIdctRot aRot26 = JpegIdctRotate(a2, a6, rot.rot00, rot.rot01);
            JpegIdctRot bRot26 = JpegIdctRotate(b2, b6, rot.rot00, rot.rot01);
            JpegIdct32 aT2e = aRot26.out0;
            JpegIdct32 aT3e = aRot26.out1;
            JpegIdct32 bT2e = bRot26.out0;
            JpegIdct32 bT3e = bRot26.out1;
            __m128i aSum04 = _mm_add_epi16(a0, a4);
            __m128i bSum04 = _mm_add_epi16(b0, b4);
            __m128i aDif04 = _mm_sub_epi16(a0, a4);
            __m128i bDif04 = _mm_sub_epi16(b0, b4);
            JpegIdct32 aT0e = JpegIdctWiden(aSum04);
            JpegIdct32 bT0e = JpegIdctWiden(bSum04);
            JpegIdct32 aT1e = JpegIdctWiden(aDif04);
            JpegIdct32 bT1e = JpegIdctWiden(bDif04);
            JpegIdct32 aX0 = JpegIdctAdd(aT0e, aT3e);
            JpegIdct32 bX0 = JpegIdctAdd(bT0e, bT3e);
            JpegIdct32 aX3 = JpegIdctSub(aT0e, aT3e);
            JpegIdct32 bX3 = JpegIdctSub(bT0e, bT3e);
            JpegIdct32 aX1 = JpegIdctAdd(aT1e, aT2e);
            JpegIdct32 bX1 = JpegIdctAdd(bT1e, bT2e);
            JpegIdct32 aX2 = JpegIdctSub(aT1e, aT2e);
            JpegIdct32 bX2 = JpegIdctSub(bT1e, bT2e);
            JpegIdctRot aRot73 = JpegIdctRotate(a7, a3, rot.rot20, rot.rot21);
            JpegIdctRot bRot73 = JpegIdctRotate(b7, b3, rot.rot20, rot.rot21);
            JpegIdct32 aY0o = aRot73.out0;
            JpegIdct32 aY2o = aRot73.out1;
            JpegIdct32 bY0o = bRot73.out0;
            JpegIdct32 bY2o = bRot73.out1;
            JpegIdctRot aRot51 = JpegIdctRotate(a5, a1, rot.rot30, rot.rot31);
            JpegIdctRot bRot51 = JpegIdctRotate(b5, b1, rot.rot30, rot.rot31);
            JpegIdct32 aY1o = aRot51.out0;
            JpegIdct32 aY3o = aRot51.out1;
            JpegIdct32 bY1o = bRot51.out0;
            JpegIdct32 bY3o = bRot51.out1;
            __m128i aSum17 = _mm_add_epi16(a1, a7);
            __m128i bSum17 = _mm_add_epi16(b1, b7);
            __m128i aSum35 = _mm_add_epi16(a3, a5);
            __m128i bSum35 = _mm_add_epi16(b3, b5);
            JpegIdctRot aRot45 = JpegIdctRotate(aSum17, aSum35, rot.rot10, rot.rot11);
            JpegIdctRot bRot45 = JpegIdctRotate(bSum17, bSum35, rot.rot10, rot.rot11);
            JpegIdct32 aY4o = aRot45.out0;
            JpegIdct32 aY5o = aRot45.out1;
            JpegIdct32 bY4o = bRot45.out0;
            JpegIdct32 bY5o = bRot45.out1;
            JpegIdct32 aX4 = JpegIdctAdd(aY0o, aY4o);
            JpegIdct32 bX4 = JpegIdctAdd(bY0o, bY4o);
            JpegIdct32 aX5 = JpegIdctAdd(aY1o, aY5o);
            JpegIdct32 bX5 = JpegIdctAdd(bY1o, bY5o);
            JpegIdct32 aX6 = JpegIdctAdd(aY2o, aY5o);
            JpegIdct32 bX6 = JpegIdctAdd(bY2o, bY5o);
            JpegIdct32 aX7 = JpegIdctAdd(aY3o, aY4o);
            JpegIdct32 bX7 = JpegIdctAdd(bY3o, bY4o);
            JpegIdctButterfly<shift>(a0, a7, aX0, aX7, bias);
            JpegIdctButterfly<shift>(b0, b7, bX0, bX7, bias);
            JpegIdctButterfly<shift>(a1, a6, aX1, aX6, bias);
            JpegIdctButterfly<shift>(b1, b6, bX1, bX6, bias);
            JpegIdctButterfly<shift>(a2, a5, aX2, aX5, bias);
            JpegIdctButterfly<shift>(b2, b5, bX2, bX5, bias);
            JpegIdctButterfly<shift>(a3, a4, aX3, aX4, bias);
            JpegIdctButterfly<shift>(b3, b4, bX3, bX4, bias);
        }

        SIMD_INLINE void JpegIdctTranspose16Pair(
            __m128i& a0, __m128i& a1, __m128i& a2, __m128i& a3, __m128i& a4, __m128i& a5, __m128i& a6, __m128i& a7,
            __m128i& b0, __m128i& b1, __m128i& b2, __m128i& b3, __m128i& b4, __m128i& b5, __m128i& b6, __m128i& b7)
        {
            JpegIdctInterleave16(a0, a4);
            JpegIdctInterleave16(b0, b4);
            JpegIdctInterleave16(a1, a5);
            JpegIdctInterleave16(b1, b5);
            JpegIdctInterleave16(a2, a6);
            JpegIdctInterleave16(b2, b6);
            JpegIdctInterleave16(a3, a7);
            JpegIdctInterleave16(b3, b7);

            JpegIdctInterleave16(a0, a2);
            JpegIdctInterleave16(b0, b2);
            JpegIdctInterleave16(a1, a3);
            JpegIdctInterleave16(b1, b3);
            JpegIdctInterleave16(a4, a6);
            JpegIdctInterleave16(b4, b6);
            JpegIdctInterleave16(a5, a7);
            JpegIdctInterleave16(b5, b7);

            JpegIdctInterleave16(a0, a1);
            JpegIdctInterleave16(b0, b1);
            JpegIdctInterleave16(a2, a3);
            JpegIdctInterleave16(b2, b3);
            JpegIdctInterleave16(a4, a5);
            JpegIdctInterleave16(b4, b5);
            JpegIdctInterleave16(a6, a7);
            JpegIdctInterleave16(b6, b7);
        }

        void JpegIdctBlock2(const int16_t* src, uint8_t* dst, int stride, int acMask)
        {
            if (acMask < 0)
                acMask = int(!JpegIdctIsDcOnly(src)) | (int(!JpegIdctIsDcOnly(src + 64)) << 1);
            if (acMask != 3)
            {
                JpegIdctBlock(src, dst, stride, (acMask & 1) * 63);
                JpegIdctBlock(src + 64, dst + 8, stride, (acMask >> 1) * 63);
                return;
            }
            JpegIdctRotConst rot;
            __m128i bias0, bias1;
            JpegIdctLoadConstants(rot, bias0, bias1);

            __m128i a0, a1, a2, a3, a4, a5, a6, a7;
            __m128i b0, b1, b2, b3, b4, b5, b6, b7;
            JpegIdctLoadRows(src + 0 * 64, a0, a1, a2, a3, a4, a5, a6, a7);
            JpegIdctLoadRows(src + 1 * 64, b0, b1, b2, b3, b4, b5, b6, b7);
            JpegIdctPass2<10>(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7, rot, bias0);
            JpegIdctTranspose16Pair(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7);
            JpegIdctPass2<17>(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7, rot, bias1);
            JpegIdctStore(dst + 0 * 8, stride, a0, a1, a2, a3, a4, a5, a6, a7);
            JpegIdctStore(dst + 1 * 8, stride, b0, b1, b2, b3, b4, b5, b6, b7);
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

        SIMD_INLINE __m128i JpegResampleVertical(const uint8_t* nearRow, const uint8_t* farRow)
        {
            __m128i n = _mm_loadl_epi64((const __m128i*)nearRow);
            __m128i f = _mm_loadl_epi64((const __m128i*)farRow);
            return _mm_maddubs_epi16(_mm_unpacklo_epi8(n, f), _mm_set1_epi16(0x0103));
        }

        SIMD_INLINE void JpegResampleStore(uint8_t* dst, __m128i prev, __m128i curr, __m128i next)
        {
            __m128i center = _mm_add_epi16(_mm_add_epi16(curr, _mm_slli_epi16(curr, 1)), _mm_set1_epi16(8));
            __m128i even = _mm_srli_epi16(_mm_add_epi16(center, _mm_alignr_epi8(curr, prev, 14)), 4);
            __m128i odd = _mm_srli_epi16(_mm_add_epi16(center, _mm_alignr_epi8(next, curr, 2)), 4);
            _mm_storeu_si128((__m128i*)dst, _mm_packus_epi16(_mm_unpacklo_epi16(even, odd), _mm_unpackhi_epi16(even, odd)));
        }

        static uint8_t* JpegResampleRowHv2(uint8_t* out, const uint8_t* inNear, const uint8_t* inFar, int w, int)
        {
            int t1 = 3 * inNear[0] + inFar[0];
            int i = 0;
            if (w >= 8)
            {
                __m128i prev = _mm_set1_epi16((short)t1);
                __m128i curr = JpegResampleVertical(inNear, inFar);
                for (; i <= w - 16; i += 8)
                {
                    __m128i next = JpegResampleVertical(inNear + i + 8, inFar + i + 8);
                    JpegResampleStore(out + 2 * i, prev, curr, next);
                    prev = curr;
                    curr = next;
                }
                // Only one right neighbor is needed for the last vector. Replicate the edge if there is no tail.
                t1 = _mm_extract_epi16(curr, 7);
                int right = i + 8 < w ? 3 * inNear[i + 8] + inFar[i + 8] : t1;
                JpegResampleStore(out + 2 * i, prev, curr, _mm_cvtsi32_si128(right));
                i += 8;
                if (i == w)
                    return out;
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
            __m128i y8 = _mm_loadu_si128((__m128i*)y);
            __m128i u8 = _mm_loadu_si128((__m128i*)u);
            __m128i v8 = _mm_loadu_si128((__m128i*)v);
            __m128i blue = YuvToBlue<Base::Trect871>(y8, u8);
            __m128i green = YuvToGreen<Base::Trect871>(y8, u8, v8);
            __m128i red = YuvToRed<Base::Trect871>(y8, v8);
            _mm_storeu_si128((__m128i*)bgr + 0, InterleaveBgr<0>(blue, green, red));
            _mm_storeu_si128((__m128i*)bgr + 1, InterleaveBgr<1>(blue, green, red));
            _mm_storeu_si128((__m128i*)bgr + 2, InterleaveBgr<2>(blue, green, red));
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
            __m128i y8 = _mm_loadu_si128((__m128i*)y);
            __m128i u8 = _mm_loadu_si128((__m128i*)u);
            __m128i v8 = _mm_loadu_si128((__m128i*)v);
            __m128i blue = YuvToBlue<Base::Trect871>(y8, u8);
            __m128i green = YuvToGreen<Base::Trect871>(y8, u8, v8);
            __m128i red = YuvToRed<Base::Trect871>(y8, v8);
            _mm_storeu_si128((__m128i*)rgb + 0, InterleaveBgr<0>(red, green, blue));
            _mm_storeu_si128((__m128i*)rgb + 1, InterleaveBgr<1>(red, green, blue));
            _mm_storeu_si128((__m128i*)rgb + 2, InterleaveBgr<2>(red, green, blue));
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

        SIMD_INLINE void YuvToBgra16(__m128i y16, __m128i u16, __m128i v16, const __m128i& a_0, __m128i* bgra)
        {
            const __m128i b16 = YuvToBlue16<Base::Trect871>(y16, u16);
            const __m128i g16 = YuvToGreen16<Base::Trect871>(y16, u16, v16);
            const __m128i r16 = YuvToRed16<Base::Trect871>(y16, v16);
            const __m128i bg8 = _mm_or_si128(b16, _mm_slli_si128(g16, 1));
            const __m128i ra8 = _mm_or_si128(r16, a_0);
            _mm_storeu_si128(bgra + 0, _mm_unpacklo_epi16(bg8, ra8));
            _mm_storeu_si128(bgra + 1, _mm_unpackhi_epi16(bg8, ra8));
        }

        SIMD_INLINE void YuvToBgra(const uint8_t* y, const uint8_t* u, const uint8_t* v, const __m128i& a_0, uint8_t* bgra)
        {
            __m128i y8 = _mm_loadu_si128((__m128i*)y);
            __m128i u8 = _mm_loadu_si128((__m128i*)u);
            __m128i v8 = _mm_loadu_si128((__m128i*)v);
            YuvToBgra16(UnpackY<Base::Trect871, 0>(y8), UnpackUV<Base::Trect871, 0>(u8), UnpackUV<Base::Trect871, 0>(v8), a_0, (__m128i*)bgra + 0);
            YuvToBgra16(UnpackY<Base::Trect871, 1>(y8), UnpackUV<Base::Trect871, 1>(u8), UnpackUV<Base::Trect871, 1>(v8), a_0, (__m128i*)bgra + 2);
        }

        void JpegYuv420pToBgra(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* bgra, size_t bgraStride, uint8_t alpha, SimdYuvType)
        {
            size_t hL = height - 1, w2 = (width + 1) / 2, wA = AlignLo(width, A);
            Array8u buf(width * 2 + 6);
            uint8_t* bu = buf.data, * bv = buf.data + width + 3;
            __m128i a_0 = _mm_slli_si128(_mm_set1_epi16(alpha), 1);
            for (size_t row = 0; row < height; ++row)
            {
                int odd = row & 1;
                JpegResampleRowHv2(bu, u, odd ? (row == hL ? u : u + uStride) : (row == 0 ? u : u - uStride), (int)w2, 0);
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + vStride) : (row == 0 ? v : v - vStride), (int)w2, 0);
                for (size_t col = 0; col < wA; col += A)
                    YuvToBgra(y + col, bu + col, bv + col, a_0, bgra + col * 4);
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

        SIMD_INLINE void YuvToRgba16(__m128i y16, __m128i u16, __m128i v16, const __m128i& a_0, __m128i* rgba)
        {
            const __m128i b16 = YuvToBlue16<Base::Trect871>(y16, u16);
            const __m128i g16 = YuvToGreen16<Base::Trect871>(y16, u16, v16);
            const __m128i r16 = YuvToRed16<Base::Trect871>(y16, v16);
            const __m128i rg8 = _mm_or_si128(r16, _mm_slli_si128(g16, 1));
            const __m128i ba8 = _mm_or_si128(b16, a_0);
            _mm_storeu_si128(rgba + 0, _mm_unpacklo_epi16(rg8, ba8));
            _mm_storeu_si128(rgba + 1, _mm_unpackhi_epi16(rg8, ba8));
        }

        SIMD_INLINE void YuvToRgba(const uint8_t* y, const uint8_t* u, const uint8_t* v, const __m128i& a_0, uint8_t* rgba)
        {
            __m128i y8 = _mm_loadu_si128((__m128i*)y);
            __m128i u8 = _mm_loadu_si128((__m128i*)u);
            __m128i v8 = _mm_loadu_si128((__m128i*)v);
            YuvToRgba16(UnpackY<Base::Trect871, 0>(y8), UnpackUV<Base::Trect871, 0>(u8), UnpackUV<Base::Trect871, 0>(v8), a_0, (__m128i*)rgba + 0);
            YuvToRgba16(UnpackY<Base::Trect871, 1>(y8), UnpackUV<Base::Trect871, 1>(u8), UnpackUV<Base::Trect871, 1>(v8), a_0, (__m128i*)rgba + 2);
        }

        static void JpegYuvToRgbRow(uint8_t* out, const uint8_t* y, const uint8_t* u, const uint8_t* v, int count, int step)
        {
            int i = 0;
            if (step == 4)
            {
                const __m128i a_0 = _mm_set1_epi16(-256);
                for (; i <= count - 16; i += 16, out += 64)
                    YuvToRgba(y + i, u + i, v + i, a_0, out);
            }
            for (; i < count; ++i, out += step)
                Base::YuvToRgba<Base::Trect871>(y[i], u[i], v[i], 255, out);
        }

        void JpegYuv420pToRgba(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* rgba, size_t rgbaStride, uint8_t alpha, SimdYuvType)
        {
            size_t hL = height - 1, w2 = (width + 1) / 2, wA = AlignLo(width, A);
            Array8u buf(width * 2 + 6);
            uint8_t* bu = buf.data, * bv = buf.data + width + 3;
            __m128i a_0 = _mm_slli_si128(_mm_set1_epi16(alpha), 1);
            for (size_t row = 0; row < height; ++row)
            {
                int odd = row & 1;
                JpegResampleRowHv2(bu, u, odd ? (row == hL ? u : u + uStride) : (row == 0 ? u : u - uStride), (int)w2, 0);
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + vStride) : (row == 0 ? v : v - vStride), (int)w2, 0);
                for (size_t col = 0; col < wA; col += A)
                    YuvToRgba(y + col, bu + col, bv + col, a_0, rgba + col * 4);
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

        ImageJpegLoader::ImageJpegLoader(const ImageLoaderParam& param)
            : Base::ImageJpegLoader(param)
        {
            _context->idctBlock = JpegIdctBlock;
            _context->idctBlock2 = JpegIdctBlock2;
            _context->resampleRowHv2 = JpegResampleRowHv2;
            _context->yuvToRgbRow = JpegYuvToRgbRow;
            switch (_param.format)
            {
            case SimdPixelFormatGray8:
                _context->rgbaToAny = Sse41::RgbaToGray;
                break;
            case SimdPixelFormatBgr24:
                _context->yuv444pToBgr = Sse41::Yuv444pToBgrV2;
                _context->yuv420pToBgr = Sse41::JpegYuv420pToBgr;
                _context->rgbaToAny = Sse41::BgraToRgb;
                break;
            case SimdPixelFormatBgra32:
                _context->yuv444pToBgra = Sse41::Yuv444pToBgraV2;
                _context->yuv420pToBgra = Sse41::JpegYuv420pToBgra;
                _context->rgbaToAny = Sse41::BgraToRgba;
                break;
            case SimdPixelFormatRgb24:
                _context->yuv444pToBgr = Sse41::Yuv444pToRgbV2;
                _context->yuv420pToBgr = Sse41::JpegYuv420pToRgb;
                _context->rgbaToAny = Sse41::BgraToBgr;
                break;
            case SimdPixelFormatRgba32:
                _context->yuv444pToBgra = Sse41::Yuv444pToRgbaV2;
                _context->yuv420pToBgra = Sse41::JpegYuv420pToRgba;
                break;
            default:
                break;
            }
        }
    }
#endif
}
