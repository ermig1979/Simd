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
#include "Simd/SimdImageSavePng.h"
#include "Simd/SimdArray.h"
#include "Simd/SimdCpu.h"
#include "Simd/SimdBase.h"
#include "Simd/SimdNeon.h"
#include "Simd/SimdMemory.h"
#include "Simd/SimdLoad.h"
#include "Simd/SimdStore.h"
#include "Simd/SimdShuffle.h"

namespace Simd
{
#if defined(SIMD_NEON_ENABLE)
    namespace Neon
    {
        template<size_t pixelSize> SIMD_INLINE void Copy(const uint8_t* src, size_t width, size_t height, size_t srcStride, uint8_t* dst, size_t dstStride)
        {
            Base::Copy(src, srcStride, width, height, pixelSize, dst, dstStride);
        }

        SIMD_INLINE void GrayToBgra(const uint8_t* src, size_t width, size_t height, size_t srcStride, uint8_t* dst, size_t dstStride)
        {
            GrayToBgra(src, width, height, srcStride, dst, dstStride, 0xFF);
        }

        SIMD_INLINE void BgrToBgra(const uint8_t* src, size_t width, size_t height, size_t srcStride, uint8_t* dst, size_t dstStride)
        {
            BgrToBgra(src, width, height, srcStride, dst, dstStride, 0xFF);
        }

        SIMD_INLINE void RgbToBgra(const uint8_t* src, size_t width, size_t height, size_t srcStride, uint8_t* dst, size_t dstStride)
        {
            RgbToBgra(src, width, height, srcStride, dst, dstStride, 0xFF);
        }

        //-------------------------------------------------------------------------------------------------

        SIMD_INLINE void FillExtra(uint8_t* dst, int srcN, int dstN)
        {
            for (int i = srcN; i < dstN; ++i)
                dst[i] = 0xFF;
        }

        const uint8x16_t K8_SHUF_RGB_TO_RGBA = SIMD_VEC_SETR_EPI8(0, 1, 2, 0xFF, 3, 4, 5, 0xFF, 6, 7, 8, 0xFF, 9, 10, 11, 0xFF);
        const uint32x4_t K32_FFFF0000 = SIMD_VEC_SET1_EPI32(0xFFFF0000);

        enum PngOp
        {
            PngNone = 0,
            PngSub = 1,
            PngUp = 2,
            PngAvg = 3,
            PngPaeth = 4,
            PngAvg0 = 5
        };

        template<int n> SIMD_INLINE uint8x16_t ShiftLeftBytes(uint8x16_t x)
        {
            return vextq_u8(K8_00, x, 16 - n);
        }

        template<> SIMD_INLINE uint8x16_t ShiftLeftBytes<0>(uint8x16_t x)
        {
            return x;
        }

        template<int n> SIMD_INLINE uint8x16_t ShiftRightBytes(uint8x16_t x)
        {
            return vextq_u8(x, K8_00, n);
        }

        template<> SIMD_INLINE uint8x16_t ShiftRightBytes<0>(uint8x16_t x)
        {
            return x;
        }

        template<int n> SIMD_INLINE uint8x16_t PrefixSum(uint8x16_t x);

        template<> SIMD_INLINE uint8x16_t PrefixSum<1>(uint8x16_t x)
        {
            x = vaddq_u8(x, ShiftLeftBytes<1>(x));
            x = vaddq_u8(x, ShiftLeftBytes<2>(x));
            x = vaddq_u8(x, ShiftLeftBytes<4>(x));
            x = vaddq_u8(x, ShiftLeftBytes<8>(x));
            return x;
        }

        template<> SIMD_INLINE uint8x16_t PrefixSum<2>(uint8x16_t x)
        {
            x = vaddq_u8(x, ShiftLeftBytes<2>(x));
            x = vaddq_u8(x, ShiftLeftBytes<4>(x));
            x = vaddq_u8(x, ShiftLeftBytes<8>(x));
            return x;
        }

        template<> SIMD_INLINE uint8x16_t PrefixSum<3>(uint8x16_t x)
        {
            x = vaddq_u8(x, ShiftLeftBytes<3>(x));
            x = vaddq_u8(x, ShiftLeftBytes<6>(x));
            x = vaddq_u8(x, ShiftLeftBytes<12>(x));
            return x;
        }

        template<> SIMD_INLINE uint8x16_t PrefixSum<4>(uint8x16_t x)
        {
            x = vaddq_u8(x, ShiftLeftBytes<4>(x));
            x = vaddq_u8(x, ShiftLeftBytes<8>(x));
            return x;
        }

        template<> SIMD_INLINE uint8x16_t PrefixSum<6>(uint8x16_t x)
        {
            x = vaddq_u8(x, ShiftLeftBytes<6>(x));
            x = vaddq_u8(x, ShiftLeftBytes<12>(x));
            return x;
        }

        template<> SIMD_INLINE uint8x16_t PrefixSum<8>(uint8x16_t x)
        {
            return vaddq_u8(x, ShiftLeftBytes<8>(x));
        }

        template<int n> SIMD_INLINE uint8x16_t FirstN()
        {
            return ShiftRightBytes<16 - n>(K8_FF);
        }

        SIMD_INLINE uint8x16_t Average(uint8x16_t a, uint8x16_t b)
        {
            return vhaddq_u8(a, b);
        }

        SIMD_INLINE uint16x8_t Paeth16(uint16x8_t a, uint16x8_t b, uint16x8_t c)
        {
            int16x8_t pa = vsubq_s16(vreinterpretq_s16_u16(b), vreinterpretq_s16_u16(c));
            int16x8_t pb = vsubq_s16(vreinterpretq_s16_u16(a), vreinterpretq_s16_u16(c));
            int16x8_t pc = vaddq_s16(pa, pb);
            pa = vabsq_s16(pa);
            pb = vabsq_s16(pb);
            pc = vabsq_s16(pc);
            uint16x8_t mbc = vorrq_u16(vcgtq_s16(pa, pb), vcgtq_s16(pa, pc));
            uint16x8_t mc = vcgtq_s16(pb, pc);
            return vbslq_u16(mbc, vbslq_u16(mc, c, b), a);
        }

        template<int n> SIMD_INLINE uint8x16_t SubVector(uint8x16_t curr, uint8x16_t& carry)
        {
            enum { step = n * (16 / n) };
            uint8x16_t x = PrefixSum<n>(vaddq_u8(curr, carry));
            carry = vandq_u8(ShiftRightBytes<step - n>(x), FirstN<n>());
            return x;
        }

        template<int n, int shift, int step> struct RunAvg;

        template<int n, int step> struct RunAvg<n, step, step>
        {
            static SIMD_INLINE void Run(uint8x16_t, uint8x16_t, uint8x16_t&, uint8x16_t&)
            {
            }
        };

        template<int n, int shift, int step> struct RunAvg
        {
            static SIMD_INLINE void Run(uint8x16_t curr, uint8x16_t prev, uint8x16_t& left, uint8x16_t& dst)
            {
                uint8x16_t pix = vandq_u8(vaddq_u8(ShiftRightBytes<shift>(curr), Average(ShiftRightBytes<shift>(prev), left)), FirstN<n>());
                dst = vorrq_u8(dst, ShiftLeftBytes<shift>(pix));
                left = pix;
                RunAvg<n, shift + n, step>::Run(curr, prev, left, dst);
            }
        };

        template<int n> SIMD_INLINE uint8x16_t AvgVector(uint8x16_t curr, uint8x16_t prev, uint8x16_t& left)
        {
            enum { step = n * (16 / n) };
            uint8x16_t dst = K8_00;
            RunAvg<n, 0, step>::Run(curr, prev, left, dst);
            return dst;
        }

        // Byte predictor. Ties prefer a, then b, then c. pa = |b - c| does not depend on a.
        SIMD_INLINE int PaethPred(int a, int b, int c)
        {
            int db = b - c;
            int da = a - c;
            int pa = db < 0 ? -db : db;
            int pb = da < 0 ? -da : da;
            int pc = db + da;
            pc = pc < 0 ? -pc : pc;
            int pred = a;
            if (pb < pa)
            {
                pa = pb;
                pred = b;
            }
            if (pc < pa)
                pred = c;
            return pred;
        }

        // Byte add wraps each lane. The carried predictor stays unpacked, so the 0x00FF mask is not on that chain.
        SIMD_INLINE uint16x8_t PaethAdd(uint16x8_t b, uint16x8_t d, uint16x8_t& a, uint16x8_t& c)
        {
            a = vreinterpretq_u16_u8(vaddq_u8(vreinterpretq_u8_u16(d), vreinterpretq_u8_u16(Paeth16(a, b, c))));
            c = b;
            return a;
        }

        SIMD_INLINE uint8x16_t PackPaeth4(uint16x8_t s0, uint16x8_t s1, uint16x8_t s2, uint16x8_t s3)
        {
            uint8x8_t p0 = vmovn_u16(s0);
            uint8x8_t p1 = vmovn_u16(s1);
            uint8x8_t p2 = vmovn_u16(s2);
            uint8x8_t p3 = vmovn_u16(s3);
            uint8x8_t lo = vreinterpret_u8_u32(vzip_u32(vreinterpret_u32_u8(p0), vreinterpret_u32_u8(p1)).val[0]);
            uint8x8_t hi = vreinterpret_u8_u32(vzip_u32(vreinterpret_u32_u8(p2), vreinterpret_u32_u8(p3)).val[0]);
            return vcombine_u8(lo, hi);
        }

        SIMD_INLINE uint8x16_t Paeth4(uint8x16_t curr, uint8x16_t prev, uint16x8_t& a, uint16x8_t& c)
        {
            uint16x8_t b = UnpackU8<0>(prev);
            uint16x8_t d = UnpackU8<0>(curr);
            uint16x8_t s0 = PaethAdd(b, d, a, c);
            b = UnpackU8<0>(ShiftRightBytes<4>(prev));
            d = UnpackU8<0>(ShiftRightBytes<4>(curr));
            uint16x8_t s1 = PaethAdd(b, d, a, c);
            b = UnpackU8<0>(ShiftRightBytes<8>(prev));
            d = UnpackU8<0>(ShiftRightBytes<8>(curr));
            uint16x8_t s2 = PaethAdd(b, d, a, c);
            b = UnpackU8<0>(ShiftRightBytes<12>(prev));
            d = UnpackU8<0>(ShiftRightBytes<12>(curr));
            uint16x8_t s3 = PaethAdd(b, d, a, c);
            return PackPaeth4(s0, s1, s2, s3);
        }

        SIMD_INLINE uint8x16_t Paeth8(uint8x16_t curr, uint8x16_t prev, uint16x8_t& a, uint16x8_t& c)
        {
            uint16x8_t b0 = UnpackU8<0>(prev);
            uint16x8_t d0 = UnpackU8<0>(curr);
            uint16x8_t s0 = PaethAdd(b0, d0, a, c);
            uint16x8_t b1 = UnpackU8<0>(ShiftRightBytes<8>(prev));
            uint16x8_t d1 = UnpackU8<0>(ShiftRightBytes<8>(curr));
            uint16x8_t s1 = PaethAdd(b1, d1, a, c);
            return PackU16(s0, s1);
        }

        template<int n> SIMD_INLINE uint8x16_t PaethVector(uint8x16_t curr, uint8x16_t prev, uint16x8_t& a, uint16x8_t& c);

        template<int shift> SIMD_INLINE void Paeth2Step(uint8x16_t curr, uint8x16_t prev, uint16x8_t& a, uint16x8_t& c, uint8x16_t& dst)
        {
            uint16x8_t b = UnpackU8<0>(ShiftRightBytes<shift>(prev));
            uint16x8_t d = UnpackU8<0>(ShiftRightBytes<shift>(curr));
            uint16x8_t y = PaethAdd(b, d, a, c);
            uint8x16_t pix = vandq_u8(vcombine_u8(vmovn_u16(y), vmovn_u16(y)), FirstN<2>());
            dst = vorrq_u8(dst, ShiftLeftBytes<shift>(pix));
        }

        template<> SIMD_INLINE uint8x16_t PaethVector<2>(uint8x16_t curr, uint8x16_t prev, uint16x8_t& a, uint16x8_t& c)
        {
            uint8x16_t dst = K8_00;
            Paeth2Step<0>(curr, prev, a, c, dst);
            Paeth2Step<2>(curr, prev, a, c, dst);
            Paeth2Step<4>(curr, prev, a, c, dst);
            Paeth2Step<6>(curr, prev, a, c, dst);
            Paeth2Step<8>(curr, prev, a, c, dst);
            Paeth2Step<10>(curr, prev, a, c, dst);
            Paeth2Step<12>(curr, prev, a, c, dst);
            Paeth2Step<14>(curr, prev, a, c, dst);
            return dst;
        }

        template<> SIMD_INLINE uint8x16_t PaethVector<4>(uint8x16_t curr, uint8x16_t prev, uint16x8_t& a, uint16x8_t& c)
        {
            return Paeth4(curr, prev, a, c);
        }

        template<> SIMD_INLINE uint8x16_t PaethVector<8>(uint8x16_t curr, uint8x16_t prev, uint16x8_t& a, uint16x8_t& c)
        {
            return Paeth8(curr, prev, a, c);
        }

        template<int n> void DecodeSubRow(const uint8_t* curr, int width, uint8_t* dst)
        {
            enum { step = n * (16 / n) };
            int size = width * n, i = 0;
            uint8x16_t carry = K8_00;
            for (; i + 16 <= size; i += step)
            {
                uint8x16_t x = SubVector<n>(Load<false>(curr + i), carry);
                Store<false>(dst + i, x);
            }
            if (i == 0)
            {
                for (; i < n && i < size; ++i)
                    dst[i] = curr[i];
            }
            for (; i < size; ++i)
                dst[i] = curr[i] + dst[i - n];
        }

        template<int n, bool usePrev> void DecodeAvgRow(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            enum { step = n * (16 / n) };
            int size = width * n, i = 0;
            uint8x16_t left = K8_00;
            for (; i + 16 <= size; i += step)
            {
                uint8x16_t cv = Load<false>(curr + i);
                uint8x16_t pv = usePrev ? Load<false>(prev + i) : K8_00;
                Store<false>(dst + i, AvgVector<n>(cv, pv, left));
            }
            if (i == 0)
            {
                for (; i < n && i < size; ++i)
                    dst[i] = curr[i] + (usePrev ? (prev[i] >> 1) : 0);
            }
            for (; i < size; ++i)
            {
                int up = usePrev ? prev[i] : 0;
                dst[i] = curr[i] + ((up + dst[i - n]) >> 1);
            }
        }

        // 1-byte and 2-byte pixels stay scalar: the predictor chain is one byte long, and a whole register is slower.
        void DecodePaeth1(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            int a = 0, c = 0;
            for (int i = 0; i < width; ++i)
            {
                int b = prev[i];
                a = (uint8_t)(curr[i] + PaethPred(a, b, c));
                dst[i] = (uint8_t)a;
                c = b;
            }
        }

        void DecodePaeth2(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            int a0 = 0, a1 = 0, c0 = 0, c1 = 0;
            for (int x = 0; x < width; ++x)
            {
                int i = x * 2;
                int b0 = prev[i];
                int b1 = prev[i + 1];
                a0 = (uint8_t)(curr[i] + PaethPred(a0, b0, c0));
                a1 = (uint8_t)(curr[i + 1] + PaethPred(a1, b1, c1));
                dst[i] = (uint8_t)a0;
                dst[i + 1] = (uint8_t)a1;
                c0 = b0;
                c1 = b1;
            }
        }

        SIMD_INLINE uint16x8_t Load3(const uint8_t* p)
        {
            uint32_t v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
            return vmovl_u8(vreinterpret_u8_u32(vcreate_u32(v)));
        }

        SIMD_INLINE void Store3(uint8_t* p, uint16x8_t a)
        {
            uint8x8_t packed = vmovn_u16(a);
            p[0] = vget_lane_u8(packed, 0);
            p[1] = vget_lane_u8(packed, 1);
            p[2] = vget_lane_u8(packed, 2);
        }

        void DecodePaeth3(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            uint16x8_t a = vdupq_n_u16(0);
            uint16x8_t c = vdupq_n_u16(0);
            for (int x = 0; x < width; ++x)
            {
                int i = x * 3;
                uint16x8_t b = Load3(prev + i);
                uint16x8_t d = Load3(curr + i);
                a = PaethAdd(b, d, a, c);
                Store3(dst + i, a);
            }
        }

        SIMD_INLINE void Store6(uint8_t* p, uint16x8_t a)
        {
            uint8x8_t packed = vmovn_u16(a);
            *(uint32_t*)p = vget_lane_u32(vreinterpret_u32_u8(packed), 0);
            *(uint16_t*)(p + 4) = vget_lane_u16(vreinterpret_u16_u8(packed), 2);
        }

        void DecodePaeth6(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            int size = width * 6, i = 0;
            uint16x8_t a = vdupq_n_u16(0);
            uint16x8_t c = vdupq_n_u16(0);
            for (; i + 16 <= size; i += 12)
            {
                uint8x16_t cv = Load<false>(curr + i);
                uint8x16_t pv = Load<false>(prev + i);
                a = PaethAdd(UnpackU8<0>(pv), UnpackU8<0>(cv), a, c);
                Store6(dst + i, a);
                a = PaethAdd(UnpackU8<0>(ShiftRightBytes<6>(pv)), UnpackU8<0>(ShiftRightBytes<6>(cv)), a, c);
                Store6(dst + i + 6, a);
            }
            if (i == 0)
            {
                for (; i < 6 && i < size; ++i)
                    dst[i] = (uint8_t)(curr[i] + PaethPred(0, prev[i], 0));
            }
            for (; i < size; ++i)
                dst[i] = (uint8_t)(curr[i] + PaethPred(dst[i - 6], prev[i], prev[i - 6]));
        }

        // Gray expanded to gray+alpha. Alpha is not a filter input of the gray byte, so it is stored as 0xFF.
        void DecodePaethExpand1to2(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            int a = 0, c = 0;
            for (int x = 0; x < width; ++x)
            {
                int b = prev[2 * x];
                a = (uint8_t)(curr[x] + PaethPred(a, b, c));
                dst[2 * x] = (uint8_t)a;
                dst[2 * x + 1] = 0xFF;
                c = b;
            }
        }

        template<int n> void DecodePaethRow(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            enum { step = n * (16 / n) };
            int size = width * n, i = 0;
            uint16x8_t a = vdupq_n_u16(0);
            uint16x8_t c = vdupq_n_u16(0);
            for (; i + 16 <= size; i += step)
            {
                uint8x16_t cv = Load<false>(curr + i);
                uint8x16_t pv = Load<false>(prev + i);
                Store<false>(dst + i, PaethVector<n>(cv, pv, a, c));
            }
            if (i == 0)
            {
                for (; i < n && i < size; ++i)
                    dst[i] = (uint8_t)(curr[i] + PaethPred(0, prev[i], 0));
            }
            for (; i < size; ++i)
                dst[i] = (uint8_t)(curr[i] + PaethPred(dst[i - n], prev[i], prev[i - n]));
        }

        static void ScalarLine(int op, const uint8_t* curr, const uint8_t* prev, int x, int width, int srcN, int dstN, uint8_t* dst)
        {
            for (; x < width; ++x)
            {
                int i = 0;
                for (; i < srcN; ++i)
                {
                    int left = x ? dst[i - dstN] : 0;
                    int up = 0, ul = 0;
                    if (op == PngUp || op == PngAvg || op == PngPaeth)
                        up = prev[i];
                    if (op == PngPaeth && x)
                        ul = prev[i - dstN];
                    int add = 0;
                    if (op == PngSub)
                        add = left;
                    else if (op == PngUp)
                        add = up;
                    else if (op == PngAvg)
                        add = (up + left) >> 1;
                    else if (op == PngPaeth)
                        add = Base::Paeth(left, up, ul);
                    else if (op == PngAvg0)
                        add = left >> 1;
                    dst[i] = curr[i] + add;
                }
                FillExtra(dst, srcN, dstN);
                curr += srcN;
                dst += dstN;
                if (op == PngUp || op == PngAvg || op == PngPaeth)
                    prev += dstN;
            }
        }

        // kind 0: 8-bit gray -> gray+alpha (1->2), kind 1: 8-bit rgb -> rgba (3->4), kind 2: 16-bit gray -> gray+alpha (2->4).
        // Value bytes are filtered as dstN-wide pixels of source expanded with zeros; the extra channel is then set to 0xFF.
        template<int kind> SIMD_INLINE uint8x16_t ExpandSrc(const uint8_t* p);

        template<> SIMD_INLINE uint8x16_t ExpandSrc<0>(const uint8_t* p)
        {
            uint8x8x2_t z = vzip_u8(vld1_u8(p), vdup_n_u8(0));
            return vcombine_u8(z.val[0], z.val[1]);
        }

        template<> SIMD_INLINE uint8x16_t ExpandSrc<1>(const uint8_t* p)
        {
            uint8x8_t lo = vld1_u8(p);
            uint32x2_t hi = vdup_n_u32(0);
            hi = vld1_lane_u32((const uint32_t*)(p + 8), hi, 0);
#if defined(SIMD_ARM64_ENABLE)
            return vqtbl1q_u8(vcombine_u8(lo, vreinterpret_u8_u32(hi)), K8_SHUF_RGB_TO_RGBA);
#else
            return Shuffle(vcombine_u8(lo, vreinterpret_u8_u32(hi)), K8_SHUF_RGB_TO_RGBA);
#endif
        }

        template<> SIMD_INLINE uint8x16_t ExpandSrc<2>(const uint8_t* p)
        {
            uint16x4x2_t z = vzip_u16(vld1_u16((const uint16_t*)p), vdup_n_u16(0));
            return vreinterpretq_u8_u16(vcombine_u16(z.val[0], z.val[1]));
        }

        template<int kind> SIMD_INLINE uint8x16_t AlphaMask();

        template<> SIMD_INLINE uint8x16_t AlphaMask<0>()
        {
            return vreinterpretq_u8_u16(K16_FF00);
        }

        template<> SIMD_INLINE uint8x16_t AlphaMask<1>()
        {
            return vreinterpretq_u8_u32(K32_FF000000);
        }

        template<> SIMD_INLINE uint8x16_t AlphaMask<2>()
        {
            return vreinterpretq_u8_u32(K32_FFFF0000);
        }

        template<int op, int kind> void DecodeExpand(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            const int srcN = kind == 0 ? 1 : (kind == 1 ? 3 : 2);
            const int dstN = kind == 0 ? 2 : 4;
            const int group = kind == 0 ? 8 : 4;
            const bool readPrev = (op == PngUp || op == PngAvg || op == PngPaeth);
            int x = 0;
            uint8x16_t a8 = K8_00;
            uint16x8_t a16 = vdupq_n_u16(0);
            uint16x8_t c16 = vdupq_n_u16(0);
            for (; x + group <= width; x += group)
            {
                uint8x16_t cv = ExpandSrc<kind>(curr + x * srcN);
                uint8x16_t pv = readPrev ? Load<false>(prev + x * dstN) : K8_00;
                uint8x16_t y;
                if (op == PngNone)
                    y = cv;
                else if (op == PngSub)
                    y = SubVector<dstN>(cv, a8);
                else if (op == PngUp)
                    y = vaddq_u8(cv, pv);
                else if (op == PngAvg || op == PngAvg0)
                    y = AvgVector<dstN>(cv, op == PngAvg ? pv : K8_00, a8);
                else
                    y = PaethVector<dstN>(cv, pv, a16, c16);
                Store<false>(dst + x * dstN, vorrq_u8(y, AlphaMask<kind>()));
            }
            ScalarLine(op, curr + x * srcN, readPrev ? prev + x * dstN : NULL, x, width, srcN, dstN, dst + x * dstN);
        }

        //-------------------------------------------------------------------------------------------------

        void DecodeLine0(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            if (srcN == dstN)
            {
                int size = width * srcN, i = 0, sizeA = (int)AlignLo(size, A);
                for (; i < sizeA; i += (int)A)
                    Store<false>(dst + i, Load<false>(curr + i));
                for (; i < size; ++i)
                    dst[i] = curr[i];
            }
            else if (srcN == 1 && dstN == 2)
                DecodeExpand<PngNone, 0>(curr, prev, width, dst);
            else if (srcN == 3 && dstN == 4)
                DecodeExpand<PngNone, 1>(curr, prev, width, dst);
            else if (srcN == 2 && dstN == 4)
                DecodeExpand<PngNone, 2>(curr, prev, width, dst);
            else
                ScalarLine(PngNone, curr, NULL, 0, width, srcN, dstN, dst);
        }

        void DecodeLine1(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            if (srcN == dstN)
            {
                switch (srcN)
                {
                case 1: DecodeSubRow<1>(curr, width, dst); break;
                case 2: DecodeSubRow<2>(curr, width, dst); break;
                case 3: DecodeSubRow<3>(curr, width, dst); break;
                case 4: DecodeSubRow<4>(curr, width, dst); break;
                case 6: DecodeSubRow<6>(curr, width, dst); break;
                case 8: DecodeSubRow<8>(curr, width, dst); break;
                default:
                    for (int i = 0; i < srcN; ++i)
                        dst[i] = curr[i];
                    for (int i = srcN, n = srcN * width; i < n; ++i)
                        dst[i] = curr[i] + dst[i - dstN];
                    break;
                }
            }
            else if (srcN == 1 && dstN == 2)
                DecodeExpand<PngSub, 0>(curr, prev, width, dst);
            else if (srcN == 3 && dstN == 4)
                DecodeExpand<PngSub, 1>(curr, prev, width, dst);
            else if (srcN == 2 && dstN == 4)
                DecodeExpand<PngSub, 2>(curr, prev, width, dst);
            else
                ScalarLine(PngSub, curr, NULL, 0, width, srcN, dstN, dst);
        }

        void DecodeLine2(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            if (srcN == dstN)
            {
                int size = width * srcN, i = 0, sizeA = (int)AlignLo(size, A);
                for (; i < sizeA; i += (int)A)
                {
                    uint8x16_t _curr = Load<false>(curr + i);
                    uint8x16_t _prev = Load<false>(prev + i);
                    Store<false>(dst + i, vaddq_u8(_curr, _prev));
                }
                for (; i < size; ++i)
                    dst[i] = curr[i] + prev[i];
            }
            else if (srcN == 1 && dstN == 2)
                DecodeExpand<PngUp, 0>(curr, prev, width, dst);
            else if (srcN == 3 && dstN == 4)
                DecodeExpand<PngUp, 1>(curr, prev, width, dst);
            else if (srcN == 2 && dstN == 4)
                DecodeExpand<PngUp, 2>(curr, prev, width, dst);
            else
                ScalarLine(PngUp, curr, prev, 0, width, srcN, dstN, dst);
        }

        void DecodeLine3(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            if (srcN == dstN)
            {
                switch (srcN)
                {
                case 2: DecodeAvgRow<2, true>(curr, prev, width, dst); break;
                case 3: DecodeAvgRow<3, true>(curr, prev, width, dst); break;
                case 4: DecodeAvgRow<4, true>(curr, prev, width, dst); break;
                case 6: DecodeAvgRow<6, true>(curr, prev, width, dst); break;
                case 8: DecodeAvgRow<8, true>(curr, prev, width, dst); break;
                default:
                    for (int i = 0; i < srcN; ++i)
                        dst[i] = curr[i] + (prev[i] >> 1);
                    for (int i = srcN, n = srcN * width; i < n; ++i)
                        dst[i] = curr[i] + ((prev[i] + dst[i - dstN]) >> 1);
                    break;
                }
            }
            else if (srcN == 1 && dstN == 2)
                DecodeExpand<PngAvg, 0>(curr, prev, width, dst);
            else if (srcN == 3 && dstN == 4)
                DecodeExpand<PngAvg, 1>(curr, prev, width, dst);
            else if (srcN == 2 && dstN == 4)
                DecodeExpand<PngAvg, 2>(curr, prev, width, dst);
            else
                ScalarLine(PngAvg, curr, prev, 0, width, srcN, dstN, dst);
        }

        void DecodeLine4(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            if (srcN == dstN)
            {
                switch (srcN)
                {
                case 1: DecodePaeth1(curr, prev, width, dst); break;
                case 2: DecodePaeth2(curr, prev, width, dst); break;
                case 3: DecodePaeth3(curr, prev, width, dst); break;
                case 4: DecodePaethRow<4>(curr, prev, width, dst); break;
                case 6: DecodePaeth6(curr, prev, width, dst); break;
                case 8: DecodePaethRow<8>(curr, prev, width, dst); break;
                default:
                    for (int i = 0; i < srcN; ++i)
                        dst[i] = (uint8_t)(curr[i] + PaethPred(0, prev[i], 0));
                    for (int i = srcN, n = srcN * width; i < n; ++i)
                        dst[i] = (uint8_t)(curr[i] + PaethPred(dst[i - dstN], prev[i], prev[i - dstN]));
                    break;
                }
            }
            else if (srcN == 1 && dstN == 2)
                DecodePaethExpand1to2(curr, prev, width, dst);
            else if (srcN == 3 && dstN == 4)
                DecodeExpand<PngPaeth, 1>(curr, prev, width, dst);
            else if (srcN == 2 && dstN == 4)
                DecodeExpand<PngPaeth, 2>(curr, prev, width, dst);
            else
                ScalarLine(PngPaeth, curr, prev, 0, width, srcN, dstN, dst);
        }

        void DecodeLine5(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            if (srcN == dstN)
            {
                switch (srcN)
                {
                case 2: DecodeAvgRow<2, false>(curr, prev, width, dst); break;
                case 3: DecodeAvgRow<3, false>(curr, prev, width, dst); break;
                case 4: DecodeAvgRow<4, false>(curr, prev, width, dst); break;
                case 6: DecodeAvgRow<6, false>(curr, prev, width, dst); break;
                case 8: DecodeAvgRow<8, false>(curr, prev, width, dst); break;
                default:
                    for (int i = 0; i < srcN; ++i)
                        dst[i] = curr[i];
                    for (int i = srcN, n = srcN * width; i < n; ++i)
                        dst[i] = curr[i] + (dst[i - dstN] >> 1);
                    break;
                }
            }
            else if (srcN == 1 && dstN == 2)
                DecodeExpand<PngAvg0, 0>(curr, prev, width, dst);
            else if (srcN == 3 && dstN == 4)
                DecodeExpand<PngAvg0, 1>(curr, prev, width, dst);
            else if (srcN == 2 && dstN == 4)
                DecodeExpand<PngAvg0, 2>(curr, prev, width, dst);
            else
                ScalarLine(PngAvg0, curr, NULL, 0, width, srcN, dstN, dst);
        }

        void DecodeLine6(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            DecodeLine1(curr, prev, width, srcN, dstN, dst);
        }

        //-------------------------------------------------------------------------------------------------

        ImagePngLoader::ImagePngLoader(const ImageLoaderParam& param)
            : Base::ImagePngLoader(param)
        {
            if (_param.format == SimdPixelFormatNone)
                _param.format = SimdPixelFormatRgb24;
        }

        void ImagePngLoader::SetHandlers()
        {
            Base::ImagePngLoader::SetHandlers();
            if (_width >= A)
            {
                _decodeLine[0] = DecodeLine0;
                _decodeLine[1] = DecodeLine1;
                _decodeLine[2] = DecodeLine2;
                _decodeLine[3] = DecodeLine3;
                _decodeLine[4] = DecodeLine4;
                _decodeLine[5] = DecodeLine5;
                _decodeLine[6] = DecodeLine6;
                if (_depth <= 8)
                {
                    size_t channels = _paletteChannels ? _paletteChannels : _outN;
                    if (channels == 1)
                    {
                        switch (_param.format)
                        {
                        case SimdPixelFormatGray8: _converter = Copy<1>; break;
                        case SimdPixelFormatBgr24: _converter = GrayToBgr; break;
                        case SimdPixelFormatRgb24: _converter = GrayToBgr; break;
                        case SimdPixelFormatBgra32: _converter = GrayToBgra; break;
                        case SimdPixelFormatRgba32: _converter = GrayToBgra; break;
                        }
                    }
                    else if (channels == 3)
                    {
                        switch (_param.format)
                        {
                        case SimdPixelFormatGray8: _converter = RgbToGray; break;
                        case SimdPixelFormatBgr24: _converter = BgrToRgb; break;
                        case SimdPixelFormatRgb24: _converter = Copy<3>; break;
                        case SimdPixelFormatBgra32: _converter = RgbToBgra; break;
                        case SimdPixelFormatRgba32: _converter = BgrToBgra; break;
                        }
                    }
                    else if (channels == 4)
                    {
                        switch (_param.format)
                        {
                        case SimdPixelFormatGray8: _converter = RgbaToGray; break;
                        case SimdPixelFormatBgr24: _converter = BgraToRgb; break;
                        case SimdPixelFormatRgb24: _converter = BgraToBgr; break;
                        case SimdPixelFormatBgra32: _converter = BgraToRgba; break;
                        case SimdPixelFormatRgba32: _converter = Copy<4>; break;
                        }
                    }
                }
            }
        }
    }
#endif
}
