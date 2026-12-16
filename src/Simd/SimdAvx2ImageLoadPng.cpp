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
#include "Simd/SimdSse41.h"
#include "Simd/SimdAvx2.h"
#include "Simd/SimdMemory.h"

namespace Simd
{
#if defined(SIMD_AVX2_ENABLE)
    namespace Avx2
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

        const __m128i K8_SHUF_RGB_TO_RGBA = SIMD_MM_SETR_EPI8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
        const __m128i K8_PACK3 = SIMD_MM_SETR_EPI8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
        const __m128i K16_MADD_3C = SIMD_MM_SET1_EPI16(0xFF03);
        const __m128i K8_7F = SIMD_MM_SET1_EPI8(0x7F);
        const __m128i K8_SHUF_RGB1 = SIMD_MM_SETR_EPI8(0, 1, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m128i K32_FF000000_128 = SIMD_MM_SET1_EPI32(0xFF000000);
        const __m128i K32_FFFF0000_128 = SIMD_MM_SET1_EPI32(0xFFFF0000);
        const __m256i K32_FFFF0000 = SIMD_MM256_SET1_EPI32(0xFFFF0000);

        enum PngOp
        {
            PngNone = 0,
            PngSub = 1,
            PngUp = 2,
            PngAvg = 3,
            PngPaeth = 4,
            PngAvg0 = 5
        };

        SIMD_INLINE __m256i Combine(const __m128i& lo, const __m128i& hi)
        {
            return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        }

        //-------------------------------------------------------------------------------------------------
        // 128-bit reconstruction, matching Sse41. Used for pixel sizes that do not divide 16
        // and for the serial Average / Paeth steps (each pixel depends on the previous one).

        template<int n> SIMD_INLINE __m128i PrefixSum128(__m128i x);

        template<> SIMD_INLINE __m128i PrefixSum128<1>(__m128i x)
        {
            x = _mm_add_epi8(x, _mm_slli_si128(x, 1));
            x = _mm_add_epi8(x, _mm_slli_si128(x, 2));
            x = _mm_add_epi8(x, _mm_slli_si128(x, 4));
            x = _mm_add_epi8(x, _mm_slli_si128(x, 8));
            return x;
        }

        template<> SIMD_INLINE __m128i PrefixSum128<2>(__m128i x)
        {
            x = _mm_add_epi8(x, _mm_slli_si128(x, 2));
            x = _mm_add_epi8(x, _mm_slli_si128(x, 4));
            x = _mm_add_epi8(x, _mm_slli_si128(x, 8));
            return x;
        }

        template<> SIMD_INLINE __m128i PrefixSum128<3>(__m128i x)
        {
            x = _mm_add_epi8(x, _mm_slli_si128(x, 3));
            x = _mm_add_epi8(x, _mm_slli_si128(x, 6));
            x = _mm_add_epi8(x, _mm_slli_si128(x, 12));
            return x;
        }

        template<> SIMD_INLINE __m128i PrefixSum128<4>(__m128i x)
        {
            x = _mm_add_epi8(x, _mm_slli_si128(x, 4));
            x = _mm_add_epi8(x, _mm_slli_si128(x, 8));
            return x;
        }

        template<> SIMD_INLINE __m128i PrefixSum128<6>(__m128i x)
        {
            x = _mm_add_epi8(x, _mm_slli_si128(x, 6));
            x = _mm_add_epi8(x, _mm_slli_si128(x, 12));
            return x;
        }

        template<> SIMD_INLINE __m128i PrefixSum128<8>(__m128i x)
        {
            return _mm_add_epi8(x, _mm_slli_si128(x, 8));
        }

        template<int n> SIMD_INLINE __m128i FirstN128()
        {
            return _mm_srli_si128(Sse41::K_INV_ZERO, 16 - n);
        }


        template<int n> SIMD_INLINE __m128i SubVector128(__m128i curr, __m128i& carry)
        {
            enum { step = n * (16 / n) };
            __m128i x = PrefixSum128<n>(_mm_add_epi8(curr, carry));
            carry = _mm_and_si128(_mm_srli_si128(x, step - n), FirstN128<n>());
            return x;
        }


        //-------------------------------------------------------------------------------------------------
        // 256-bit Sub. _mm256_slli_si256 stays inside a 16-byte lane, so both lanes are prefix-summed
        // together and the low lane's last pixel (the running total of each channel) is then added
        // to every byte of the high lane.

        SIMD_INLINE __m256i SubVector1(__m256i curr, __m256i& carry)
        {
            __m256i x = _mm256_add_epi8(curr, carry);
            x = _mm256_add_epi8(x, _mm256_slli_si256(x, 1));
            x = _mm256_add_epi8(x, _mm256_slli_si256(x, 2));
            x = _mm256_add_epi8(x, _mm256_slli_si256(x, 4));
            x = _mm256_add_epi8(x, _mm256_slli_si256(x, 8));
            __m128i last = _mm_shuffle_epi8(_mm_srli_si128(_mm256_castsi256_si128(x), 15), _mm_setzero_si128());
            x = _mm256_add_epi8(x, _mm256_inserti128_si256(_mm256_setzero_si256(), last, 1));
            __m128i next = _mm_and_si128(_mm_srli_si128(_mm256_extracti128_si256(x, 1), 15), FirstN128<1>());
            carry = _mm256_inserti128_si256(_mm256_setzero_si256(), next, 0);
            return x;
        }


        //-------------------------------------------------------------------------------------------------

        SIMD_INLINE void TailSub(const uint8_t* curr, int n, int i, int size, uint8_t* dst)
        {
            if (i == 0)
            {
                for (; i < n && i < size; ++i)
                    dst[i] = curr[i];
            }
            for (; i < size; ++i)
                dst[i] = curr[i] + dst[i - n];
        }

        template<int n> void DecodeSubRowNarrow(const uint8_t* curr, int width, uint8_t* dst)
        {
            enum { step = n * (16 / n) };
            int size = width * n, i = 0;
            __m128i carry = _mm_setzero_si128();
            for (; i + 16 <= size; i += step)
            {
                __m128i x = SubVector128<n>(_mm_loadu_si128((__m128i*)(curr + i)), carry);
                _mm_storeu_si128((__m128i*)(dst + i), x);
            }
            TailSub(curr, n, i, size, dst);
        }

        void DecodeSubRowWide1(const uint8_t* curr, int width, uint8_t* dst)
        {
            int size = width, i = 0;
            __m256i carry = _mm256_setzero_si256();
            for (; i + 32 <= size; i += 32)
            {
                __m256i x = SubVector1(_mm256_loadu_si256((__m256i*)(curr + i)), carry);
                _mm256_storeu_si256((__m256i*)(dst + i), x);
            }
            if (i + 16 <= size)
            {
                __m128i c = _mm256_castsi256_si128(carry);
                _mm_storeu_si128((__m128i*)(dst + i), SubVector128<1>(_mm_loadu_si128((__m128i*)(curr + i)), c));
                i += 16;
            }
            TailSub(curr, 1, i, size, dst);
        }

        template<int n> void DecodeSubRow(const uint8_t* curr, int width, uint8_t* dst)
        {
            DecodeSubRowNarrow<n>(curr, width, dst);
        }

        template<> void DecodeSubRow<1>(const uint8_t* curr, int width, uint8_t* dst)
        {
            DecodeSubRowWide1(curr, width, dst);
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
        template<int kind> SIMD_INLINE __m256i ExpandSrc(const uint8_t* p);

        template<> SIMD_INLINE __m256i ExpandSrc<0>(const uint8_t* p)
        {
            return _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)p));
        }

        template<> SIMD_INLINE __m256i ExpandSrc<1>(const uint8_t* p)
        {
            __m128i x0 = _mm_loadl_epi64((const __m128i*)p);
            x0 = _mm_insert_epi32(x0, *(int*)(p + 8), 2);
            __m128i x1 = _mm_loadl_epi64((const __m128i*)(p + 12));
            x1 = _mm_insert_epi32(x1, *(int*)(p + 20), 2);
            return Combine(_mm_shuffle_epi8(x0, K8_SHUF_RGB_TO_RGBA), _mm_shuffle_epi8(x1, K8_SHUF_RGB_TO_RGBA));
        }

        template<> SIMD_INLINE __m256i ExpandSrc<2>(const uint8_t* p)
        {
            return _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)p));
        }

        template<int kind> SIMD_INLINE __m256i AlphaMask();

        template<> SIMD_INLINE __m256i AlphaMask<0>()
        {
            return K16_FF00;
        }

        template<> SIMD_INLINE __m256i AlphaMask<1>()
        {
            return K32_FF000000;
        }

        template<> SIMD_INLINE __m256i AlphaMask<2>()
        {
            return K32_FFFF0000;
        }

        template<int op, int kind> void DecodeExpand(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            const int srcN = kind == 0 ? 1 : (kind == 1 ? 3 : 2);
            const int dstN = kind == 0 ? 2 : 4;
            const int group = kind == 0 ? 16 : 8;
            const bool readPrev = (op == PngUp);
            int x = 0;
            __m128i sub = _mm_setzero_si128();
            for (; x + group <= width; x += group)
            {
                __m256i cv = ExpandSrc<kind>(curr + x * srcN);
                __m256i pv = readPrev ? _mm256_loadu_si256((__m256i*)(prev + x * dstN)) : K_ZERO;
                __m256i y;
                if (op == PngNone)
                    y = cv;
                else if (op == PngSub)
                {
                    __m128i lo = SubVector128<dstN>(_mm256_castsi256_si128(cv), sub);
                    __m128i hi = SubVector128<dstN>(_mm256_extracti128_si256(cv, 1), sub);
                    y = Combine(lo, hi);
                }
                else
                    y = _mm256_add_epi8(cv, pv);
                _mm256_storeu_si256((__m256i*)(dst + x * dstN), _mm256_or_si256(y, AlphaMask<kind>()));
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
                    _mm256_storeu_si256((__m256i*)(dst + i), _mm256_loadu_si256((__m256i*)(curr + i)));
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
                    __m256i _curr = _mm256_loadu_si256((__m256i*)(curr + i));
                    __m256i _prev = _mm256_loadu_si256((__m256i*)(prev + i));
                    _mm256_storeu_si256((__m256i*)(dst + i), _mm256_add_epi8(_curr, _prev));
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


        // d = 3*c - b does not depend on a. The reconstructed pixel is the next a, so the last blend is the carry.
        SIMD_INLINE __m128i PaethReconstruct(__m128i a, __m128i b, __m128i diag, __m128i d, __m128i filt)
        {
            __m128i lo = _mm_min_epi16(a, b);
            __m128i hi = _mm_max_epi16(a, b);
            __m128i thr = _mm_sub_epi16(d, a);
            __m128i mid = _mm_blendv_epi8(_mm_add_epi8(lo, filt), diag, _mm_cmpgt_epi16(hi, thr));
            return _mm_blendv_epi8(_mm_add_epi8(hi, filt), mid, _mm_cmpgt_epi16(thr, lo));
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

        // Four 4-byte pixels. The left pixel is four channels, so the blend stays in an xmm.
        SIMD_INLINE __m128i PaethRun4(__m128i above, __m128i filtered, __m128i& a, __m128i prevTail)
        {
            __m128i aboveLeft = _mm_alignr_epi8(above, prevTail, 12);
            __m128i diagonal = _mm_add_epi8(aboveLeft, filtered);
            __m128i b0 = _mm_cvtepu8_epi16(above);
            __m128i b1 = _mm_cvtepu8_epi16(_mm_srli_si128(above, 8));
            __m128i d0 = _mm_maddubs_epi16(_mm_unpacklo_epi8(aboveLeft, above), K16_MADD_3C);
            __m128i d1 = _mm_maddubs_epi16(_mm_unpackhi_epi8(aboveLeft, above), K16_MADD_3C);
            __m128i g0 = _mm_cvtepu8_epi16(diagonal);
            __m128i g1 = _mm_cvtepu8_epi16(_mm_srli_si128(diagonal, 8));
            __m128i f0 = _mm_cvtepu8_epi16(filtered);
            __m128i f1 = _mm_cvtepu8_epi16(_mm_srli_si128(filtered, 8));
            __m128i p0 = PaethReconstruct(a, b0, g0, d0, f0);
            __m128i p1 = PaethReconstruct(p0, _mm_srli_si128(b0, 8), _mm_srli_si128(g0, 8), _mm_srli_si128(d0, 8), _mm_srli_si128(f0, 8));
            __m128i p2 = PaethReconstruct(p1, b1, g1, d1, f1);
            a = PaethReconstruct(p2, _mm_srli_si128(b1, 8), _mm_srli_si128(g1, 8), _mm_srli_si128(d1, 8), _mm_srli_si128(f1, 8));
            return _mm_packus_epi16(_mm_unpacklo_epi64(p0, p1), _mm_unpacklo_epi64(p2, a));
        }

        SIMD_INLINE __m128i PaethRun8(__m128i above, __m128i filtered, __m128i& a, __m128i prevTail)
        {
            __m128i aboveLeft = _mm_alignr_epi8(above, prevTail, 8);
            __m128i diagonal = _mm_add_epi8(aboveLeft, filtered);
            __m128i b0 = _mm_cvtepu8_epi16(above);
            __m128i b1 = _mm_cvtepu8_epi16(_mm_srli_si128(above, 8));
            __m128i d0 = _mm_maddubs_epi16(_mm_unpacklo_epi8(aboveLeft, above), K16_MADD_3C);
            __m128i d1 = _mm_maddubs_epi16(_mm_unpackhi_epi8(aboveLeft, above), K16_MADD_3C);
            __m128i g0 = _mm_cvtepu8_epi16(diagonal);
            __m128i g1 = _mm_cvtepu8_epi16(_mm_srli_si128(diagonal, 8));
            __m128i f0 = _mm_cvtepu8_epi16(filtered);
            __m128i f1 = _mm_cvtepu8_epi16(_mm_srli_si128(filtered, 8));
            __m128i p0 = PaethReconstruct(a, b0, g0, d0, f0);
            a = PaethReconstruct(p0, b1, g1, d1, f1);
            return _mm_packus_epi16(p0, a);
        }

        SIMD_INLINE void Store6(__m128i a, uint8_t* p)
        {
            __m128i packed = _mm_packus_epi16(a, a);
            *(uint32_t*)p = (uint32_t)_mm_cvtsi128_si32(packed);
            *(uint16_t*)(p + 4) = (uint16_t)_mm_extract_epi16(packed, 2);
        }

        // 1-byte and 2-byte pixels stay scalar: the predictor chain is one or two bytes, and a register is slower.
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

        void DecodePaeth3(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            int size = width * 3, i = 0;
            __m128i a = _mm_setzero_si128();
            __m128i c = _mm_setzero_si128();
            for (; i + 16 <= size; i += 12)
            {
                __m128i above = _mm_loadu_si128((const __m128i*)(prev + i));
                __m128i filtered = _mm_loadu_si128((const __m128i*)(curr + i));
                __m128i b = _mm_cvtepu8_epi16(above);
                __m128i f = _mm_cvtepu8_epi16(filtered);
                __m128i d = _mm_sub_epi16(_mm_add_epi16(c, _mm_add_epi16(c, c)), b);
                __m128i p0 = PaethReconstruct(a, b, _mm_add_epi8(c, f), d, f);
                c = b;
                b = _mm_cvtepu8_epi16(_mm_srli_si128(above, 3));
                f = _mm_cvtepu8_epi16(_mm_srli_si128(filtered, 3));
                d = _mm_sub_epi16(_mm_add_epi16(c, _mm_add_epi16(c, c)), b);
                __m128i p1 = PaethReconstruct(p0, b, _mm_add_epi8(c, f), d, f);
                c = b;
                b = _mm_cvtepu8_epi16(_mm_srli_si128(above, 6));
                f = _mm_cvtepu8_epi16(_mm_srli_si128(filtered, 6));
                d = _mm_sub_epi16(_mm_add_epi16(c, _mm_add_epi16(c, c)), b);
                __m128i p2 = PaethReconstruct(p1, b, _mm_add_epi8(c, f), d, f);
                c = b;
                b = _mm_cvtepu8_epi16(_mm_srli_si128(above, 9));
                f = _mm_cvtepu8_epi16(_mm_srli_si128(filtered, 9));
                d = _mm_sub_epi16(_mm_add_epi16(c, _mm_add_epi16(c, c)), b);
                a = PaethReconstruct(p2, b, _mm_add_epi8(c, f), d, f);
                c = b;
                __m128i packed = _mm_shuffle_epi8(_mm_packus_epi16(_mm_unpacklo_epi64(p0, p1), _mm_unpacklo_epi64(p2, a)), K8_PACK3);
                _mm_storel_epi64((__m128i*)(dst + i), packed);
                *(uint32_t*)(dst + i + 8) = (uint32_t)_mm_extract_epi32(packed, 2);
            }
            if (i < size)
                ScalarLine(PngPaeth, curr + i, prev + i, i / 3, width, 3, 3, dst + i);
        }

        void DecodePaeth4(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            int size = width * 4, i = 0;
            __m128i a = _mm_setzero_si128();
            __m128i prevTail = _mm_setzero_si128();
            for (; i + 16 <= size; i += 16)
            {
                __m128i above = _mm_loadu_si128((const __m128i*)(prev + i));
                __m128i filtered = _mm_loadu_si128((const __m128i*)(curr + i));
                _mm_storeu_si128((__m128i*)(dst + i), PaethRun4(above, filtered, a, prevTail));
                prevTail = above;
            }
            if (i < size)
                ScalarLine(PngPaeth, curr + i, prev + i, i / 4, width, 4, 4, dst + i);
        }

        void DecodePaeth6(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            int size = width * 6, i = 0;
            __m128i a = _mm_setzero_si128();
            __m128i c = _mm_setzero_si128();
            for (; i + 16 <= size; i += 12)
            {
                __m128i above = _mm_loadu_si128((const __m128i*)(prev + i));
                __m128i filtered = _mm_loadu_si128((const __m128i*)(curr + i));
                __m128i b = _mm_cvtepu8_epi16(above);
                __m128i f = _mm_cvtepu8_epi16(filtered);
                __m128i d = _mm_sub_epi16(_mm_add_epi16(c, _mm_add_epi16(c, c)), b);
                a = PaethReconstruct(a, b, _mm_add_epi8(c, f), d, f);
                Store6(a, dst + i);
                c = b;
                b = _mm_cvtepu8_epi16(_mm_srli_si128(above, 6));
                f = _mm_cvtepu8_epi16(_mm_srli_si128(filtered, 6));
                d = _mm_sub_epi16(_mm_add_epi16(c, _mm_add_epi16(c, c)), b);
                a = PaethReconstruct(a, b, _mm_add_epi8(c, f), d, f);
                Store6(a, dst + i + 6);
                c = b;
            }
            if (i < size)
                ScalarLine(PngPaeth, curr + i, prev + i, i / 6, width, 6, 6, dst + i);
        }

        void DecodePaeth8(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            int size = width * 8, i = 0;
            __m128i a = _mm_setzero_si128();
            __m128i prevTail = _mm_setzero_si128();
            for (; i + 16 <= size; i += 16)
            {
                __m128i above = _mm_loadu_si128((const __m128i*)(prev + i));
                __m128i filtered = _mm_loadu_si128((const __m128i*)(curr + i));
                _mm_storeu_si128((__m128i*)(dst + i), PaethRun8(above, filtered, a, prevTail));
                prevTail = above;
            }
            if (i < size)
                ScalarLine(PngPaeth, curr + i, prev + i, i / 8, width, 8, 8, dst + i);
        }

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

        SIMD_INLINE __m128i ExpandRgb4(const uint8_t* p)
        {
            __m128i x = _mm_loadl_epi64((const __m128i*)p);
            x = _mm_insert_epi32(x, *(int*)(p + 8), 2);
            return _mm_shuffle_epi8(x, K8_SHUF_RGB_TO_RGBA);
        }

        void DecodePaethExpand3to4(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            int x = 0;
            __m128i a = _mm_setzero_si128();
            __m128i prevTail = _mm_setzero_si128();
            for (; x + 4 <= width; x += 4)
            {
                __m128i above = _mm_loadu_si128((const __m128i*)(prev + x * 4));
                __m128i filtered = ExpandRgb4(curr + x * 3);
                _mm_storeu_si128((__m128i*)(dst + x * 4), _mm_or_si128(PaethRun4(above, filtered, a, prevTail), K32_FF000000_128));
                prevTail = above;
            }
            if (x < width)
                ScalarLine(PngPaeth, curr + x * 3, prev + x * 4, x, width, 3, 4, dst + x * 4);
        }

        void DecodePaethExpand2to4(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            int x = 0;
            __m128i a = _mm_setzero_si128();
            __m128i prevTail = _mm_setzero_si128();
            for (; x + 4 <= width; x += 4)
            {
                __m128i above = _mm_loadu_si128((const __m128i*)(prev + x * 4));
                __m128i filtered = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(curr + x * 2)));
                _mm_storeu_si128((__m128i*)(dst + x * 4), _mm_or_si128(PaethRun4(above, filtered, a, prevTail), K32_FFFF0000_128));
                prevTail = above;
            }
            if (x < width)
                ScalarLine(PngPaeth, curr + x * 2, prev + x * 4, x, width, 2, 4, dst + x * 4);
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
                case 4: DecodePaeth4(curr, prev, width, dst); break;
                case 6: DecodePaeth6(curr, prev, width, dst); break;
                case 8: DecodePaeth8(curr, prev, width, dst); break;
                default:
                    ScalarLine(PngPaeth, curr, prev, 0, width, srcN, dstN, dst);
                    break;
                }
            }
            else if (srcN == 1 && dstN == 2)
                DecodePaethExpand1to2(curr, prev, width, dst);
            else if (srcN == 3 && dstN == 4)
                DecodePaethExpand3to4(curr, prev, width, dst);
            else if (srcN == 2 && dstN == 4)
                DecodePaethExpand2to4(curr, prev, width, dst);
            else
                ScalarLine(PngPaeth, curr, prev, 0, width, srcN, dstN, dst);
        }

        // floor((left + above) / 2) + filt, per byte. The filtered-byte add overlaps the round-down
        // correction, so the next pixel is three dependent ops away. Upper bytes are not part of the carry.
        SIMD_INLINE __m128i AvgAdd(__m128i left, __m128i above, __m128i filt)
        {
            return _mm_sub_epi8(_mm_add_epi8(filt, _mm_avg_epu8(left, above)),
                _mm_and_si128(_mm_xor_si128(left, above), Sse41::K8_01));
        }

        // First row of Average: above is zero, so the predictor is left >> 1. srli_epi16 pulls in the
        // next byte's low bit; 0x7F in every byte drops it, which is a byte shift.
        SIMD_INLINE __m128i HalfAdd(__m128i left, __m128i filt)
        {
            return _mm_add_epi8(filt, _mm_and_si128(_mm_srli_epi16(left, 1), K8_7F));
        }

        template<int n> SIMD_INLINE __m128i LoadPixel(const uint8_t* p);
        template<int n> SIMD_INLINE void StorePixel(__m128i v, uint8_t* p);

        template<> SIMD_INLINE __m128i LoadPixel<2>(const uint8_t* p)
        {
            return _mm_cvtsi32_si128(*(const uint16_t*)p);
        }

        template<> SIMD_INLINE void StorePixel<2>(__m128i v, uint8_t* p)
        {
            *(uint16_t*)p = (uint16_t)_mm_cvtsi128_si32(v);
        }

        template<> SIMD_INLINE __m128i LoadPixel<4>(const uint8_t* p)
        {
            return _mm_cvtsi32_si128(*(const uint32_t*)p);
        }

        template<> SIMD_INLINE void StorePixel<4>(__m128i v, uint8_t* p)
        {
            *(uint32_t*)p = (uint32_t)_mm_cvtsi128_si32(v);
        }

        template<> SIMD_INLINE __m128i LoadPixel<8>(const uint8_t* p)
        {
            return _mm_loadl_epi64((const __m128i*)p);
        }

        template<> SIMD_INLINE void StorePixel<8>(__m128i v, uint8_t* p)
        {
            _mm_storel_epi64((__m128i*)p, v);
        }

        // One pixel per step. Channels of a pixel are independent and fit in an xmm; the next pixel
        // depends on this one, so a 256-bit register does not shorten the chain.
        template<int n, bool usePrev> void DecodeAvgExact(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            int size = width * n, i = 0;
            __m128i left = _mm_setzero_si128();
            for (; i < size; i += n)
            {
                __m128i filt = LoadPixel<n>(curr + i);
                __m128i pix = usePrev ? AvgAdd(left, LoadPixel<n>(prev + i), filt) : HalfAdd(left, filt);
                left = pix;
                StorePixel<n>(pix, dst + i);
            }
        }

        template<bool usePrev> void AvgTail(const uint8_t* curr, const uint8_t* prev, int n, int i, int size, uint8_t* dst)
        {
            if (i == 0)
            {
                for (; i < n && i < size; ++i)
                    dst[i] = (uint8_t)(curr[i] + (usePrev ? (prev[i] >> 1) : 0));
            }
            for (; i < size; ++i)
            {
                int up = usePrev ? prev[i] : 0;
                int pred = usePrev ? ((up + dst[i - n]) >> 1) : (dst[i - n] >> 1);
                dst[i] = (uint8_t)(curr[i] + pred);
            }
        }

        // 3-byte pixels. A 4-byte load is in range until the last pixel.
        template<bool usePrev> void DecodeAvg3(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            int size = width * 3, i = 0;
            __m128i left = _mm_setzero_si128();
            for (; i + 4 <= size; i += 3)
            {
                __m128i filt = _mm_cvtsi32_si128(*(const uint32_t*)(curr + i));
                __m128i pix = usePrev ? AvgAdd(left, _mm_cvtsi32_si128(*(const uint32_t*)(prev + i)), filt) : HalfAdd(left, filt);
                left = pix;
                *(uint16_t*)(dst + i) = (uint16_t)_mm_cvtsi128_si32(pix);
                dst[i + 2] = (uint8_t)_mm_extract_epi8(pix, 2);
            }
            AvgTail<usePrev>(curr, prev, 3, i, size, dst);
        }

        // 6-byte pixels. An 8-byte load is in range while two bytes remain past the pixel.
        template<bool usePrev> void DecodeAvg6(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            int size = width * 6, i = 0;
            __m128i left = _mm_setzero_si128();
            for (; i + 8 <= size; i += 6)
            {
                __m128i filt = _mm_loadl_epi64((const __m128i*)(curr + i));
                __m128i pix = usePrev ? AvgAdd(left, _mm_loadl_epi64((const __m128i*)(prev + i)), filt) : HalfAdd(left, filt);
                left = pix;
                *(uint32_t*)(dst + i) = (uint32_t)_mm_cvtsi128_si32(pix);
                *(uint16_t*)(dst + i + 4) = (uint16_t)_mm_extract_epi16(pix, 2);
            }
            AvgTail<usePrev>(curr, prev, 6, i, size, dst);
        }

        // Gray stays in a register. Reading the stored byte back adds a store-forward to every pixel.
        template<bool usePrev> void DecodeAvg1(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            int a = 0;
            if (usePrev)
            {
                for (int i = 0; i < width; ++i)
                {
                    a = (uint8_t)(curr[i] + ((a + prev[i]) >> 1));
                    dst[i] = (uint8_t)a;
                }
            }
            else
            {
                for (int i = 0; i < width; ++i)
                {
                    a = (uint8_t)(curr[i] + (a >> 1));
                    dst[i] = (uint8_t)a;
                }
            }
        }

        // 8-bit gray -> gray+alpha. The source byte is the low byte; the stored alpha is 0xFF.
        template<bool usePrev> void DecodeAvgExpand1to2(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            __m128i left = _mm_setzero_si128();
            for (int x = 0; x < width; ++x)
            {
                __m128i filt = _mm_cvtsi32_si128(curr[x]);
                __m128i pix = usePrev ? AvgAdd(left, _mm_cvtsi32_si128(*(const uint16_t*)(prev + x * 2)), filt) : HalfAdd(left, filt);
                left = pix;
                *(uint16_t*)(dst + x * 2) = (uint16_t)(_mm_cvtsi128_si32(pix) | 0xFF00);
            }
        }

        // 8-bit rgb -> rgba. Filtered alpha is zero; the stored alpha is 0xFF. The last pixel has no spare source byte.
        template<bool usePrev> void DecodeAvgExpand3to4(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            int x = 0;
            __m128i left = _mm_setzero_si128();
            for (; x + 1 < width; ++x)
            {
                __m128i filt = _mm_shuffle_epi8(_mm_cvtsi32_si128(*(const uint32_t*)(curr + x * 3)), K8_SHUF_RGB1);
                __m128i pix = usePrev ? AvgAdd(left, _mm_cvtsi32_si128(*(const uint32_t*)(prev + x * 4)), filt) : HalfAdd(left, filt);
                left = pix;
                *(uint32_t*)(dst + x * 4) = (uint32_t)_mm_cvtsi128_si32(pix) | 0xFF000000;
            }
            ScalarLine(usePrev ? PngAvg : PngAvg0, curr + x * 3, usePrev ? prev + x * 4 : NULL, x, width, 3, 4, dst + x * 4);
        }

        // 16-bit gray -> gray+alpha. A 2-byte load zero-extends, which is the filtered alpha of zero.
        template<bool usePrev> void DecodeAvgExpand2to4(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            __m128i left = _mm_setzero_si128();
            for (int x = 0; x < width; ++x)
            {
                __m128i filt = _mm_cvtsi32_si128(*(const uint16_t*)(curr + x * 2));
                __m128i pix = usePrev ? AvgAdd(left, _mm_cvtsi32_si128(*(const uint32_t*)(prev + x * 4)), filt) : HalfAdd(left, filt);
                left = pix;
                *(uint32_t*)(dst + x * 4) = (uint32_t)_mm_cvtsi128_si32(pix) | 0xFFFF0000;
            }
        }

        void DecodeLine3(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            if (srcN == dstN)
            {
                switch (srcN)
                {
                case 1: DecodeAvg1<true>(curr, prev, width, dst); break;
                case 2: DecodeAvgExact<2, true>(curr, prev, width, dst); break;
                case 3: DecodeAvg3<true>(curr, prev, width, dst); break;
                case 4: DecodeAvgExact<4, true>(curr, prev, width, dst); break;
                case 6: DecodeAvg6<true>(curr, prev, width, dst); break;
                case 8: DecodeAvgExact<8, true>(curr, prev, width, dst); break;
                default:
                    for (int i = 0; i < srcN; ++i)
                        dst[i] = curr[i] + (prev[i] >> 1);
                    for (int i = srcN, n = srcN * width; i < n; ++i)
                        dst[i] = curr[i] + ((prev[i] + dst[i - dstN]) >> 1);
                    break;
                }
            }
            else if (srcN == 1 && dstN == 2)
                DecodeAvgExpand1to2<true>(curr, prev, width, dst);
            else if (srcN == 3 && dstN == 4)
                DecodeAvgExpand3to4<true>(curr, prev, width, dst);
            else if (srcN == 2 && dstN == 4)
                DecodeAvgExpand2to4<true>(curr, prev, width, dst);
            else
                ScalarLine(PngAvg, curr, prev, 0, width, srcN, dstN, dst);
        }

        void DecodeLine5(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            if (srcN == dstN)
            {
                switch (srcN)
                {
                case 1: DecodeAvg1<false>(curr, prev, width, dst); break;
                case 2: DecodeAvgExact<2, false>(curr, prev, width, dst); break;
                case 3: DecodeAvg3<false>(curr, prev, width, dst); break;
                case 4: DecodeAvgExact<4, false>(curr, prev, width, dst); break;
                case 6: DecodeAvg6<false>(curr, prev, width, dst); break;
                case 8: DecodeAvgExact<8, false>(curr, prev, width, dst); break;
                default:
                    for (int i = 0; i < srcN; ++i)
                        dst[i] = curr[i];
                    for (int i = srcN, n = srcN * width; i < n; ++i)
                        dst[i] = curr[i] + (dst[i - dstN] >> 1);
                    break;
                }
            }
            else if (srcN == 1 && dstN == 2)
                DecodeAvgExpand1to2<false>(curr, prev, width, dst);
            else if (srcN == 3 && dstN == 4)
                DecodeAvgExpand3to4<false>(curr, prev, width, dst);
            else if (srcN == 2 && dstN == 4)
                DecodeAvgExpand2to4<false>(curr, prev, width, dst);
            else
                ScalarLine(PngAvg0, curr, NULL, 0, width, srcN, dstN, dst);
        }

        void DecodeLine6(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            DecodeLine1(curr, prev, width, srcN, dstN, dst);
        }

        //-------------------------------------------------------------------------------------------------

        ImagePngLoader::ImagePngLoader(const ImageLoaderParam& param)
            : Sse41::ImagePngLoader(param)
        {
        }

        void ImagePngLoader::SetHandlers()
        {
            Sse41::ImagePngLoader::SetHandlers();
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
