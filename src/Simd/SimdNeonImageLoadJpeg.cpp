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
#include "Simd/SimdNeon.h"
#include "Simd/SimdYuvToBgr.h"
#include "Simd/SimdLoad.h"
#include "Simd/SimdStore.h"
#include "Simd/SimdMath.h"
#include "Simd/SimdConst.h"

namespace Simd
{
#ifdef SIMD_NEON_ENABLE
    namespace Neon
    {
        struct JpegIdct32
        {
            int32x4_t lo;
            int32x4_t hi;
        };

        struct JpegIdctRot
        {
            JpegIdct32 out0;
            JpegIdct32 out1;
        };

        struct JpegIdctRotConst
        {
            int16x8_t rot00;
            int16x8_t rot01;
            int16x8_t rot10;
            int16x8_t rot11;
            int16x8_t rot20;
            int16x8_t rot21;
            int16x8_t rot30;
            int16x8_t rot31;
        };

        SIMD_INLINE int16x8_t JpegIdctSetInt16(short a0, short a1)
        {
            const int16x8_t value = SIMD_VEC_SET2_EPI16(a0, a1);
            return value;
        }

        SIMD_INLINE int32x4_t JpegIdctMadd(int16x8_t a, int16x8_t b)
        {
            int32x4_t lo = vmull_s16(Half<0>(a), Half<0>(b));
            int32x4_t hi = vmull_s16(Half<1>(a), Half<1>(b));
#if defined(__aarch64__)
            return vpaddq_s32(lo, hi);
#else
            return vcombine_s32(
                vpadd_s32(Half<0>(lo), Half<1>(lo)),
                vpadd_s32(Half<0>(hi), Half<1>(hi)));
#endif
        }

        SIMD_INLINE int16x8_t JpegIdctPackSaturatedI32(int32x4_t lo, int32x4_t hi)
        {
            return vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
        }

        SIMD_INLINE JpegIdctRot JpegIdctRotate(int16x8_t x, int16x8_t y, int16x8_t c0, int16x8_t c1)
        {
            int16x8x2_t zip = vzipq_s16(x, y);
            JpegIdctRot rot;
            rot.out0.lo = JpegIdctMadd(zip.val[0], c0);
            rot.out0.hi = JpegIdctMadd(zip.val[1], c0);
            rot.out1.lo = JpegIdctMadd(zip.val[0], c1);
            rot.out1.hi = JpegIdctMadd(zip.val[1], c1);
            return rot;
        }

        SIMD_INLINE JpegIdct32 JpegIdctWiden(int16x8_t in)
        {
            JpegIdct32 out;
            out.lo = vshlq_n_s32(vmovl_s16(Half<0>(in)), 12);
            out.hi = vshlq_n_s32(vmovl_s16(Half<1>(in)), 12);
            return out;
        }

        SIMD_INLINE JpegIdct32 JpegIdctAdd(JpegIdct32 a, JpegIdct32 b)
        {
            JpegIdct32 out;
            out.lo = vaddq_s32(a.lo, b.lo);
            out.hi = vaddq_s32(a.hi, b.hi);
            return out;
        }

        SIMD_INLINE JpegIdct32 JpegIdctSub(JpegIdct32 a, JpegIdct32 b)
        {
            JpegIdct32 out;
            out.lo = vsubq_s32(a.lo, b.lo);
            out.hi = vsubq_s32(a.hi, b.hi);
            return out;
        }

        template<int shift> SIMD_INLINE void JpegIdctButterfly(int16x8_t& dst0, int16x8_t& dst1, JpegIdct32 a, JpegIdct32 b, int32x4_t bias)
        {
            JpegIdct32 biased;
            biased.lo = vaddq_s32(a.lo, bias);
            biased.hi = vaddq_s32(a.hi, bias);
            JpegIdct32 sum = JpegIdctAdd(biased, b);
            JpegIdct32 dif = JpegIdctSub(biased, b);
            dst0 = JpegIdctPackSaturatedI32(vshrq_n_s32(sum.lo, shift), vshrq_n_s32(sum.hi, shift));
            dst1 = JpegIdctPackSaturatedI32(vshrq_n_s32(dif.lo, shift), vshrq_n_s32(dif.hi, shift));
        }

        template<int lane> SIMD_INLINE JpegIdctRot JpegIdctRotateSingle(int16x8_t x, int16x8_t c0, int16x8_t c1)
        {
            JpegIdctRot rot;
            rot.out0.lo = vmull_lane_s16(Half<0>(x), Half<0>(c0), lane);
            rot.out0.hi = vmull_lane_s16(Half<1>(x), Half<0>(c0), lane);
            rot.out1.lo = vmull_lane_s16(Half<0>(x), Half<0>(c1), lane);
            rot.out1.hi = vmull_lane_s16(Half<1>(x), Half<0>(c1), lane);
            return rot;
        }

        template<int shift, bool sparse = false> SIMD_INLINE void JpegIdctPass(int16x8_t& row0, int16x8_t& row1, int16x8_t& row2, int16x8_t& row3,
            int16x8_t& row4, int16x8_t& row5, int16x8_t& row6, int16x8_t& row7, const JpegIdctRotConst& rot, int32x4_t bias)
        {
            JpegIdctRot rot26 = sparse ? JpegIdctRotateSingle<0>(row2, rot.rot00, rot.rot01) : JpegIdctRotate(row2, row6, rot.rot00, rot.rot01);
            JpegIdct32 t2e = rot26.out0;
            JpegIdct32 t3e = rot26.out1;
            int16x8_t sum04 = vaddq_s16(row0, row4);
            int16x8_t dif04 = vsubq_s16(row0, row4);
            JpegIdct32 t0e = JpegIdctWiden(sum04);
            JpegIdct32 t1e = JpegIdctWiden(dif04);
            JpegIdct32 x0 = JpegIdctAdd(t0e, t3e);
            JpegIdct32 x3 = JpegIdctSub(t0e, t3e);
            JpegIdct32 x1 = JpegIdctAdd(t1e, t2e);
            JpegIdct32 x2 = JpegIdctSub(t1e, t2e);
            JpegIdctRot rot73 = sparse ? JpegIdctRotateSingle<1>(row3, rot.rot20, rot.rot21) : JpegIdctRotate(row7, row3, rot.rot20, rot.rot21);
            JpegIdct32 y0o = rot73.out0;
            JpegIdct32 y2o = rot73.out1;
            JpegIdctRot rot51 = sparse ? JpegIdctRotateSingle<1>(row1, rot.rot30, rot.rot31) : JpegIdctRotate(row5, row1, rot.rot30, rot.rot31);
            JpegIdct32 y1o = rot51.out0;
            JpegIdct32 y3o = rot51.out1;
            int16x8_t sum17 = vaddq_s16(row1, row7);
            int16x8_t sum35 = vaddq_s16(row3, row5);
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

        SIMD_INLINE bool JpegIdctRowZero(int16x8_t ac)
        {
            uint64x2_t bits = vreinterpretq_u64_s16(ac);
            return (vgetq_lane_u64(bits, 0) | vgetq_lane_u64(bits, 1)) == 0;
        }

        SIMD_INLINE void JpegIdctStoreDc(int dc, uint8_t* dst, int stride)
        {
            int value = ((dc + 4) >> 3) + 128;
            uint8x8_t pixels = vdup_n_u8((uint8_t)(value < 0 ? 0 : value > 255 ? 255 : value));
            for (int row = 0; row < 8; ++row, dst += stride)
                vst1_u8(dst, pixels);
        }

        SIMD_INLINE bool JpegIdctAcRowsZero(int16x8_t row1, int16x8_t row2, int16x8_t row3, int16x8_t row4,
            int16x8_t row5, int16x8_t row6, int16x8_t row7)
        {
            int16x8_t ac = vorrq_s16(vorrq_s16(vorrq_s16(row1, row2), vorrq_s16(row3, row4)), vorrq_s16(vorrq_s16(row5, row6), row7));
            return JpegIdctRowZero(ac);
        }

        SIMD_INLINE void JpegIdctFirstPassDc(int16x8_t& row0, int16x8_t& row1, int16x8_t& row2, int16x8_t& row3,
            int16x8_t& row4, int16x8_t& row5, int16x8_t& row6, int16x8_t& row7)
        {
            int16x8_t dc = vshlq_n_s16(row0, 2);
            row0 = dc;
            row1 = dc;
            row2 = dc;
            row3 = dc;
            row4 = dc;
            row5 = dc;
            row6 = dc;
            row7 = dc;
        }

        SIMD_INLINE void JpegIdctInterleave16(int16x8_t& a, int16x8_t& b)
        {
            int16x8x2_t zip = vzipq_s16(a, b);
            a = zip.val[0];
            b = zip.val[1];
        }

        SIMD_INLINE void JpegIdctInterleave8(uint8x16_t& a, uint8x16_t& b)
        {
            uint8x16x2_t zip = vzipq_u8(a, b);
            a = zip.val[0];
            b = zip.val[1];
        }

        template<bool sparse> static void JpegIdctBlock(const int16_t* src, uint8_t* dst, int stride, int last)
        {
            JpegIdctRotConst rot;
            rot.rot00 = JpegIdctSetInt16(Base::JpegIdctK00, Base::JpegIdctK00 + Base::JpegIdctK01);
            rot.rot01 = JpegIdctSetInt16(Base::JpegIdctK00 + Base::JpegIdctK02, Base::JpegIdctK00);
            rot.rot10 = JpegIdctSetInt16(Base::JpegIdctK03 + Base::JpegIdctK08, Base::JpegIdctK03);
            rot.rot11 = JpegIdctSetInt16(Base::JpegIdctK03, Base::JpegIdctK03 + Base::JpegIdctK09);
            rot.rot20 = JpegIdctSetInt16(Base::JpegIdctK10 + Base::JpegIdctK04, Base::JpegIdctK10);
            rot.rot21 = JpegIdctSetInt16(Base::JpegIdctK10, Base::JpegIdctK10 + Base::JpegIdctK06);
            rot.rot30 = JpegIdctSetInt16(Base::JpegIdctK11 + Base::JpegIdctK05, Base::JpegIdctK11);
            rot.rot31 = JpegIdctSetInt16(Base::JpegIdctK11, Base::JpegIdctK11 + Base::JpegIdctK07);
            int32x4_t bias0 = vdupq_n_s32(512);
            int32x4_t bias1 = vdupq_n_s32(65536 + (128 << 17));
            int16x8_t row0 = Load<true>(src + 0 * 8);
            int16x8_t row1 = Load<true>(src + 1 * 8);
            int16x8_t row2 = Load<true>(src + 2 * 8);
            int16x8_t row3 = Load<true>(src + 3 * 8);
            int16x8_t row4 = sparse ? vdupq_n_s16(0) : Load<true>(src + 4 * 8);
            int16x8_t row5 = sparse ? vdupq_n_s16(0) : Load<true>(src + 5 * 8);
            int16x8_t row6 = sparse ? vdupq_n_s16(0) : Load<true>(src + 6 * 8);
            int16x8_t row7 = sparse ? vdupq_n_s16(0) : Load<true>(src + 7 * 8);
            if (!sparse && JpegIdctAcRowsZero(row1, row2, row3, row4, row5, row6, row7))
            {
                if (last < 0 && JpegIdctRowZero(vsetq_lane_s16(0, row0, 0)))
                    return JpegIdctStoreDc(src[0], dst, stride);
                JpegIdctFirstPassDc(row0, row1, row2, row3, row4, row5, row6, row7);
            }
            else
                JpegIdctPass<10, sparse>(row0, row1, row2, row3, row4, row5, row6, row7, rot, bias0);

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

            JpegIdctPass<17, sparse>(row0, row1, row2, row3, row4, row5, row6, row7, rot, bias1);

            uint8x16_t p0 = PackSaturatedI16(row0, row1);
            uint8x16_t p1 = PackSaturatedI16(row2, row3);
            uint8x16_t p2 = PackSaturatedI16(row4, row5);
            uint8x16_t p3 = PackSaturatedI16(row6, row7);

            JpegIdctInterleave8(p0, p2);
            JpegIdctInterleave8(p1, p3);

            JpegIdctInterleave8(p0, p1);
            JpegIdctInterleave8(p2, p3);

            JpegIdctInterleave8(p0, p2);
            JpegIdctInterleave8(p1, p3);

            vst1_u8(dst + 0 * stride, Half<0>(p0));
            vst1_u8(dst + 1 * stride, Half<1>(p0));
            vst1_u8(dst + 2 * stride, Half<0>(p2));
            vst1_u8(dst + 3 * stride, Half<1>(p2));
            vst1_u8(dst + 4 * stride, Half<0>(p1));
            vst1_u8(dst + 5 * stride, Half<1>(p1));
            vst1_u8(dst + 6 * stride, Half<0>(p3));
            vst1_u8(dst + 7 * stride, Half<1>(p3));
        }

        static void JpegIdctBlock(const int16_t* src, uint8_t* dst, int stride, int last)
        {
            // Zigzag positions 0..9 fit into the top-left 4x4 region.
            if (last == 0)
                JpegIdctStoreDc(src[0], dst, stride);
            else if (last > 0 && last < 10)
                JpegIdctBlock<true>(src, dst, stride, last);
            else
                JpegIdctBlock<false>(src, dst, stride, last);
        }

        SIMD_INLINE void JpegIdctLoadConstants(JpegIdctRotConst& rot, int32x4_t& bias0, int32x4_t& bias1)
        {
            rot.rot00 = JpegIdctSetInt16(Base::JpegIdctK00, Base::JpegIdctK00 + Base::JpegIdctK01);
            rot.rot01 = JpegIdctSetInt16(Base::JpegIdctK00 + Base::JpegIdctK02, Base::JpegIdctK00);
            rot.rot10 = JpegIdctSetInt16(Base::JpegIdctK03 + Base::JpegIdctK08, Base::JpegIdctK03);
            rot.rot11 = JpegIdctSetInt16(Base::JpegIdctK03, Base::JpegIdctK03 + Base::JpegIdctK09);
            rot.rot20 = JpegIdctSetInt16(Base::JpegIdctK10 + Base::JpegIdctK04, Base::JpegIdctK10);
            rot.rot21 = JpegIdctSetInt16(Base::JpegIdctK10, Base::JpegIdctK10 + Base::JpegIdctK06);
            rot.rot30 = JpegIdctSetInt16(Base::JpegIdctK11 + Base::JpegIdctK05, Base::JpegIdctK11);
            rot.rot31 = JpegIdctSetInt16(Base::JpegIdctK11, Base::JpegIdctK11 + Base::JpegIdctK07);
            bias0 = vdupq_n_s32(512);
            bias1 = vdupq_n_s32(65536 + (128 << 17));
        }

        SIMD_INLINE void JpegIdctLoadRows(const int16_t* src, int16x8_t& row0, int16x8_t& row1, int16x8_t& row2, int16x8_t& row3,
            int16x8_t& row4, int16x8_t& row5, int16x8_t& row6, int16x8_t& row7)
        {
            row0 = Load<false>(src + 0 * 8);
            row1 = Load<false>(src + 1 * 8);
            row2 = Load<false>(src + 2 * 8);
            row3 = Load<false>(src + 3 * 8);
            row4 = Load<false>(src + 4 * 8);
            row5 = Load<false>(src + 5 * 8);
            row6 = Load<false>(src + 6 * 8);
            row7 = Load<false>(src + 7 * 8);
        }

        SIMD_INLINE void JpegIdctStore(uint8_t* dst, int stride, int16x8_t row0, int16x8_t row1, int16x8_t row2, int16x8_t row3,
            int16x8_t row4, int16x8_t row5, int16x8_t row6, int16x8_t row7)
        {
            uint8x16_t p0 = PackSaturatedI16(row0, row1);
            uint8x16_t p1 = PackSaturatedI16(row2, row3);
            uint8x16_t p2 = PackSaturatedI16(row4, row5);
            uint8x16_t p3 = PackSaturatedI16(row6, row7);

            JpegIdctInterleave8(p0, p2);
            JpegIdctInterleave8(p1, p3);

            JpegIdctInterleave8(p0, p1);
            JpegIdctInterleave8(p2, p3);

            JpegIdctInterleave8(p0, p2);
            JpegIdctInterleave8(p1, p3);

            vst1_u8(dst + 0 * stride, Half<0>(p0));
            vst1_u8(dst + 1 * stride, Half<1>(p0));
            vst1_u8(dst + 2 * stride, Half<0>(p2));
            vst1_u8(dst + 3 * stride, Half<1>(p2));
            vst1_u8(dst + 4 * stride, Half<0>(p1));
            vst1_u8(dst + 5 * stride, Half<1>(p1));
            vst1_u8(dst + 6 * stride, Half<0>(p3));
            vst1_u8(dst + 7 * stride, Half<1>(p3));
        }

        template<int shift> SIMD_INLINE void JpegIdctPass2(
            int16x8_t& a0, int16x8_t& a1, int16x8_t& a2, int16x8_t& a3, int16x8_t& a4, int16x8_t& a5, int16x8_t& a6, int16x8_t& a7,
            int16x8_t& b0, int16x8_t& b1, int16x8_t& b2, int16x8_t& b3, int16x8_t& b4, int16x8_t& b5, int16x8_t& b6, int16x8_t& b7,
            const JpegIdctRotConst& rot, int32x4_t bias)
        {
            JpegIdctRot aRot26 = JpegIdctRotate(a2, a6, rot.rot00, rot.rot01);
            JpegIdctRot bRot26 = JpegIdctRotate(b2, b6, rot.rot00, rot.rot01);
            JpegIdct32 aT2e = aRot26.out0;
            JpegIdct32 aT3e = aRot26.out1;
            JpegIdct32 bT2e = bRot26.out0;
            JpegIdct32 bT3e = bRot26.out1;
            int16x8_t aSum04 = vaddq_s16(a0, a4);
            int16x8_t bSum04 = vaddq_s16(b0, b4);
            int16x8_t aDif04 = vsubq_s16(a0, a4);
            int16x8_t bDif04 = vsubq_s16(b0, b4);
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
            int16x8_t aSum17 = vaddq_s16(a1, a7);
            int16x8_t bSum17 = vaddq_s16(b1, b7);
            int16x8_t aSum35 = vaddq_s16(a3, a5);
            int16x8_t bSum35 = vaddq_s16(b3, b5);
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
            int16x8_t& a0, int16x8_t& a1, int16x8_t& a2, int16x8_t& a3, int16x8_t& a4, int16x8_t& a5, int16x8_t& a6, int16x8_t& a7,
            int16x8_t& b0, int16x8_t& b1, int16x8_t& b2, int16x8_t& b3, int16x8_t& b4, int16x8_t& b5, int16x8_t& b6, int16x8_t& b7)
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

        static void JpegIdctBlock2(const int16_t* src, uint8_t* dst, int stride, int acMask)
        {
            if (acMask >= 0 && acMask != 3)
            {
                JpegIdctBlock(src, dst, stride, (acMask & 1) ? 63 : 0);
                JpegIdctBlock(src + 64, dst + 8, stride, (acMask & 2) ? 63 : 0);
                return;
            }

            JpegIdctRotConst rot;
            int32x4_t bias0, bias1;
            JpegIdctLoadConstants(rot, bias0, bias1);

            int16x8_t a0, a1, a2, a3, a4, a5, a6, a7;
            int16x8_t b0, b1, b2, b3, b4, b5, b6, b7;
            JpegIdctLoadRows(src + 0 * 64, a0, a1, a2, a3, a4, a5, a6, a7);
            JpegIdctLoadRows(src + 1 * 64, b0, b1, b2, b3, b4, b5, b6, b7);
            bool aDc = JpegIdctAcRowsZero(a1, a2, a3, a4, a5, a6, a7);
            bool bDc = JpegIdctAcRowsZero(b1, b2, b3, b4, b5, b6, b7);
            if (acMask < 0 && aDc && bDc && JpegIdctRowZero(vsetq_lane_s16(0, vorrq_s16(a0, b0), 0)))
            {
                JpegIdctStoreDc(src[0], dst, stride);
                JpegIdctStoreDc(src[64], dst + 8, stride);
                return;
            }
            if (aDc)
                JpegIdctFirstPassDc(a0, a1, a2, a3, a4, a5, a6, a7);
            if (bDc)
                JpegIdctFirstPassDc(b0, b1, b2, b3, b4, b5, b6, b7);
            if (!aDc && !bDc)
                JpegIdctPass2<10>(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7, rot, bias0);
            else
            {
                if (!aDc)
                    JpegIdctPass<10>(a0, a1, a2, a3, a4, a5, a6, a7, rot, bias0);
                if (!bDc)
                    JpegIdctPass<10>(b0, b1, b2, b3, b4, b5, b6, b7, rot, bias0);
            }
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

        static uint8_t* JpegResampleRowHv2(uint8_t* out, const uint8_t* inNear, const uint8_t* inFar, int w, int)
        {
            if (w == 1)
            {
                out[0] = out[1] = JpegDiv4(3 * inNear[0] + inFar[0] + 2);
                return out;
            }
            int t1 = 3 * inNear[0] + inFar[0];
            uint8x8_t three = vdup_n_u8(3);
            int16x8_t zero = vdupq_n_s16(0);
            int i = 0;
            for (; i < ((w - 1) & ~7); i += 8)
            {
                uint16x8_t far16 = vmovl_u8(vld1_u8(inFar + i));
                int16x8_t curr = vreinterpretq_s16_u16(vmlal_u8(far16, vld1_u8(inNear + i), three));
                int16x8_t prevShift = vextq_s16(zero, curr, 7);
                int16x8_t nextShift = vextq_s16(curr, zero, 1);
                int16x8_t prev = vsetq_lane_s16((int16_t)t1, prevShift, 0);
                int16x8_t next = vsetq_lane_s16((int16_t)(3 * inNear[i + 8] + inFar[i + 8]), nextShift, 7);
                int16x8_t even = vmlaq_n_s16(prev, curr, 3);
                int16x8_t odd = vmlaq_n_s16(next, curr, 3);
                uint8x8x2_t pixels;
                pixels.val[0] = vrshrn_n_u16(vreinterpretq_u16_s16(even), 4);
                pixels.val[1] = vrshrn_n_u16(vreinterpretq_u16_s16(odd), 4);
                vst2_u8(out + i * 2, pixels);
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

        SIMD_INLINE void JpegYuvToBgr16(const uint8_t* y, const uint8_t* u, const uint8_t* v, uint8_t* bgr)
        {
            uint8x16x3_t _bgr;
            YuvToBgr<Base::Trect871>(Load<false>(y), Load<false>(u), Load<false>(v), _bgr);
            Store3<false>(bgr, _bgr);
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
                    JpegYuvToBgr16(y + col, bu + col, bv + col, bgr + col * 3);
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

        SIMD_INLINE void JpegYuvToRgb16(const uint8_t* y, const uint8_t* u, const uint8_t* v, uint8_t* rgb)
        {
            uint8x16x3_t _rgb;
            YuvToRgb<Base::Trect871>(Load<false>(y), Load<false>(u), Load<false>(v), _rgb);
            Store3<false>(rgb, _rgb);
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
                    JpegYuvToRgb16(y + col, bu + col, bv + col, rgb + col * 3);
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

        SIMD_INLINE void JpegYuvToBgra16(const uint8_t* y, const uint8_t* u, const uint8_t* v, uint8x16_t alpha, uint8_t* bgra)
        {
            uint8x16x4_t _bgra;
            YuvToBgra<Base::Trect871>(Load<false>(y), Load<false>(u), Load<false>(v), alpha, _bgra);
            Store4<false>(bgra, _bgra);
        }

        void JpegYuv420pToBgra(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* bgra, size_t bgraStride, uint8_t alpha, SimdYuvType)
        {
            size_t hL = height - 1, w2 = (width + 1) / 2, wA = AlignLo(width, A);
            Array8u buf(width * 2 + 6);
            uint8_t* bu = buf.data, * bv = buf.data + width + 3;
            uint8x16_t a = vdupq_n_u8(alpha);
            for (size_t row = 0; row < height; ++row)
            {
                int odd = row & 1;
                JpegResampleRowHv2(bu, u, odd ? (row == hL ? u : u + uStride) : (row == 0 ? u : u - uStride), (int)w2, 0);
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + vStride) : (row == 0 ? v : v - vStride), (int)w2, 0);
                for (size_t col = 0; col < wA; col += A)
                    JpegYuvToBgra16(y + col, bu + col, bv + col, a, bgra + col * 4);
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

        SIMD_INLINE void JpegYuvToRgba16(const uint8_t* y, const uint8_t* u, const uint8_t* v, uint8x16_t alpha, uint8_t* rgba)
        {
            uint8x16x4_t _rgba;
            YuvToRgba<Base::Trect871>(Load<false>(y), Load<false>(u), Load<false>(v), alpha, _rgba);
            Store4<false>(rgba, _rgba);
        }

        static void JpegYuvToRgbRow(uint8_t* out, const uint8_t* y, const uint8_t* u, const uint8_t* v, int count, int step)
        {
            int i = 0;
            if (step == 4)
            {
                uint8x16_t alpha = vdupq_n_u8(255);
                for (; i <= count - 16; i += 16, out += 64)
                    JpegYuvToRgba16(y + i, u + i, v + i, alpha, out);
            }
            for (; i < count; ++i, out += step)
                Base::YuvToRgba<Base::Trect871>(y[i], u[i], v[i], 255, out);
        }

        void JpegYuv420pToRgba(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* rgba, size_t rgbaStride, uint8_t alpha, SimdYuvType)
        {
            size_t hL = height - 1, w2 = (width + 1) / 2, wA = AlignLo(width, A);
            Array8u buf(width * 2 + 6);
            uint8_t* bu = buf.data, * bv = buf.data + width + 3;
            uint8x16_t a = vdupq_n_u8(alpha);
            for (size_t row = 0; row < height; ++row)
            {
                int odd = row & 1;
                JpegResampleRowHv2(bu, u, odd ? (row == hL ? u : u + uStride) : (row == 0 ? u : u - uStride), (int)w2, 0);
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + vStride) : (row == 0 ? v : v - vStride), (int)w2, 0);
                for (size_t col = 0; col < wA; col += A)
                    JpegYuvToRgba16(y + col, bu + col, bv + col, a, rgba + col * 4);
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
                _context->rgbaToAny = Neon::RgbaToGray;
                break;
            case SimdPixelFormatBgr24:
                _context->yuv444pToBgr = Neon::Yuv444pToBgrV2;
                _context->yuv420pToBgr = Neon::JpegYuv420pToBgr;
                _context->rgbaToAny = Neon::BgraToRgb;
                break;
            case SimdPixelFormatBgra32:
                _context->yuv444pToBgra = Neon::Yuv444pToBgraV2;
                _context->yuv420pToBgra = Neon::JpegYuv420pToBgra;
                _context->rgbaToAny = Neon::BgraToRgba;
                break;
            case SimdPixelFormatRgb24:
                _context->yuv444pToBgr = Neon::Yuv444pToRgbV2;
                _context->yuv420pToBgr = Neon::JpegYuv420pToRgb;
                _context->rgbaToAny = Neon::BgraToBgr;
                break;
            case SimdPixelFormatRgba32:
                _context->yuv444pToBgra = Neon::Yuv444pToRgbaV2;
                _context->yuv420pToBgra = Neon::JpegYuv420pToRgba;
                break;
            default:
                break;
            }
        }
    }
#endif
}
