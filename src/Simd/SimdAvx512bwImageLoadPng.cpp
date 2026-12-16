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
#include "Simd/SimdBase.h"
#include "Simd/SimdAvx512bw.h"
#include "Simd/SimdMemory.h"

namespace Simd
{
#if defined(SIMD_AVX512BW_ENABLE)
    namespace Avx512bw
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

        const __m128i K8_REP3 = SIMD_MM_SETR_EPI8(0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0);
        const __m128i K8_REP6 = SIMD_MM_SETR_EPI8(0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3);
        const __m512i K8_SHUF_RGB_TO_RGBA = SIMD_MM512_SETR_EPI8(
            0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1,
            0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1,
            0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1,
            0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
        const __m512i K32_RGB_TO_LANE = SIMD_MM512_SETR_EPI32(0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10, 11, 0);
        const __m512i K32_FFFF0000 = SIMD_MM512_SET1_EPI32(0xFFFF0000);
        const __mmask64 K48 = 0x0000FFFFFFFFFFFFULL;
        const __mmask64 K_LANE1 = 0x00000000FFFF0000ULL;
        const __mmask64 K_LANE2 = 0x0000FFFF00000000ULL;
        const __mmask64 K_LANE3 = 0xFFFF000000000000ULL;

        enum PngOp
        {
            PngNone = 0,
            PngSub = 1,
            PngUp = 2,
            PngAvg = 3,
            PngPaeth = 4,
            PngAvg0 = 5
        };

        //-------------------------------------------------------------------------------------------------
        // _mm512_bslli_epi128 stays inside a 16-byte lane. Each lane is prefix-summed, then the last
        // pixel of a lane (the running total of every channel) is added to every byte of the next lane.

        template<int n> SIMD_INLINE __m512i LanePrefix(__m512i x);

        template<> SIMD_INLINE __m512i LanePrefix<1>(__m512i x)
        {
            x = _mm512_add_epi8(x, _mm512_bslli_epi128(x, 1));
            x = _mm512_add_epi8(x, _mm512_bslli_epi128(x, 2));
            x = _mm512_add_epi8(x, _mm512_bslli_epi128(x, 4));
            x = _mm512_add_epi8(x, _mm512_bslli_epi128(x, 8));
            return x;
        }

        template<> SIMD_INLINE __m512i LanePrefix<2>(__m512i x)
        {
            x = _mm512_add_epi8(x, _mm512_bslli_epi128(x, 2));
            x = _mm512_add_epi8(x, _mm512_bslli_epi128(x, 4));
            x = _mm512_add_epi8(x, _mm512_bslli_epi128(x, 8));
            return x;
        }

        template<> SIMD_INLINE __m512i LanePrefix<4>(__m512i x)
        {
            x = _mm512_add_epi8(x, _mm512_bslli_epi128(x, 4));
            x = _mm512_add_epi8(x, _mm512_bslli_epi128(x, 8));
            return x;
        }

        template<> SIMD_INLINE __m512i LanePrefix<8>(__m512i x)
        {
            return _mm512_add_epi8(x, _mm512_bslli_epi128(x, 8));
        }

        template<int n> SIMD_INLINE __m512i BroadcastPixel(__m128i lane);

        template<> SIMD_INLINE __m512i BroadcastPixel<1>(__m128i lane)
        {
            return _mm512_broadcastb_epi8(_mm_srli_si128(lane, 15));
        }

        template<> SIMD_INLINE __m512i BroadcastPixel<2>(__m128i lane)
        {
            return _mm512_broadcastw_epi16(_mm_srli_si128(lane, 14));
        }

        template<> SIMD_INLINE __m512i BroadcastPixel<4>(__m128i lane)
        {
            return _mm512_broadcastd_epi32(_mm_srli_si128(lane, 12));
        }

        template<> SIMD_INLINE __m512i BroadcastPixel<8>(__m128i lane)
        {
            return _mm512_broadcastq_epi64(_mm_srli_si128(lane, 8));
        }

        template<int n> SIMD_INLINE __m128i FirstN128()
        {
            return _mm_srli_si128(_mm_set1_epi8(-1), 16 - n);
        }

        template<int n> SIMD_INLINE __m512i SubVector(__m512i curr, __m512i& carry)
        {
            __m512i x = LanePrefix<n>(_mm512_add_epi8(curr, carry));
            x = _mm512_mask_add_epi8(x, K_LANE1, x, BroadcastPixel<n>(_mm512_castsi512_si128(x)));
            x = _mm512_mask_add_epi8(x, K_LANE2, x, BroadcastPixel<n>(_mm512_extracti64x2_epi64(x, 1)));
            x = _mm512_mask_add_epi8(x, K_LANE3, x, BroadcastPixel<n>(_mm512_extracti64x2_epi64(x, 2)));
            __m128i next = _mm_and_si128(_mm_srli_si128(_mm512_extracti64x2_epi64(x, 3), 16 - n), FirstN128<n>());
            carry = _mm512_zextsi128_si512(next);
            return x;
        }

        // Pixel sizes 1, 2, 4 and 8 divide a 16-byte lane, so one 64-byte prefix covers the row.
        // A short tail is a masked load of zeros past the last byte. Those zeros sit above the
        // live bytes, and a left shift never moves them back down, so the stored prefix is exact.
        template<int n> void DecodeSubRow(const uint8_t* curr, int width, uint8_t* dst)
        {
            int size = width * n, i = 0;
            __m512i carry = _mm512_setzero_si512();
            for (; i + 64 <= size; i += 64)
            {
                __m512i x = SubVector<n>(_mm512_loadu_si512((const __m512i*)(curr + i)), carry);
                _mm512_storeu_si512((__m512i*)(dst + i), x);
            }
            if (i < size)
            {
                __mmask64 tail = TailMask64(size - i);
                __m512i x = SubVector<n>(_mm512_maskz_loadu_epi8(tail, curr + i), carry);
                _mm512_mask_storeu_epi8(dst + i, tail, x);
            }
        }

        //-------------------------------------------------------------------------------------------------
        // 3-byte and 6-byte pixels cross a 16-byte lane. Four lane prefix sums do not depend on each
        // other until the last pixel of a chunk is added to the next chunk.

        template<int n> SIMD_INLINE __m128i PrefixSum128(__m128i x);

        template<> SIMD_INLINE __m128i PrefixSum128<3>(__m128i x)
        {
            x = _mm_add_epi8(x, _mm_slli_si128(x, 3));
            x = _mm_add_epi8(x, _mm_slli_si128(x, 6));
            x = _mm_add_epi8(x, _mm_slli_si128(x, 12));
            return x;
        }

        template<> SIMD_INLINE __m128i PrefixSum128<6>(__m128i x)
        {
            x = _mm_add_epi8(x, _mm_slli_si128(x, 6));
            x = _mm_add_epi8(x, _mm_slli_si128(x, 12));
            return x;
        }

        template<int n> SIMD_INLINE __m128i SubVector128(__m128i curr, __m128i& carry)
        {
            enum { step = n * (16 / n) };
            __m128i x = PrefixSum128<n>(_mm_add_epi8(curr, carry));
            carry = _mm_and_si128(_mm_srli_si128(x, step - n), FirstN128<n>());
            return x;
        }

        template<int n> SIMD_INLINE __m128i BroadcastChunk(__m128i pixel);

        template<> SIMD_INLINE __m128i BroadcastChunk<3>(__m128i pixel)
        {
            return _mm_shuffle_epi8(pixel, K8_REP3);
        }

        template<> SIMD_INLINE __m128i BroadcastChunk<6>(__m128i pixel)
        {
            return _mm_shuffle_epi8(pixel, K8_REP6);
        }

        template<int n> void DecodeSubQuad(const uint8_t* curr, int size, int& i, __m128i& carry, uint8_t* dst)
        {
            enum { step = n * (16 / n), quad = step * 4, need = step * 3 + 16 };
            const __mmask16 store = __mmask16((1 << step) - 1);
            for (; i + need <= size; i += quad)
            {
                __m128i p0 = PrefixSum128<n>(_mm_add_epi8(_mm_loadu_si128((const __m128i*)(curr + i)), carry));
                __m128i p1 = PrefixSum128<n>(_mm_loadu_si128((const __m128i*)(curr + i + step)));
                __m128i p2 = PrefixSum128<n>(_mm_loadu_si128((const __m128i*)(curr + i + 2 * step)));
                __m128i p3 = PrefixSum128<n>(_mm_loadu_si128((const __m128i*)(curr + i + 3 * step)));
                p1 = _mm_add_epi8(p1, BroadcastChunk<n>(_mm_and_si128(_mm_srli_si128(p0, step - n), FirstN128<n>())));
                p2 = _mm_add_epi8(p2, BroadcastChunk<n>(_mm_and_si128(_mm_srli_si128(p1, step - n), FirstN128<n>())));
                p3 = _mm_add_epi8(p3, BroadcastChunk<n>(_mm_and_si128(_mm_srli_si128(p2, step - n), FirstN128<n>())));
                carry = _mm_and_si128(_mm_srli_si128(p3, step - n), FirstN128<n>());
                _mm_mask_storeu_epi8(dst + i, store, p0);
                _mm_mask_storeu_epi8(dst + i + step, store, p1);
                _mm_mask_storeu_epi8(dst + i + 2 * step, store, p2);
                _mm_mask_storeu_epi8(dst + i + 3 * step, store, p3);
            }
        }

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
            DecodeSubQuad<n>(curr, size, i, carry, dst);
            for (; i + 16 <= size; i += step)
            {
                __m128i x = SubVector128<n>(_mm_loadu_si128((const __m128i*)(curr + i)), carry);
                _mm_storeu_si128((__m128i*)(dst + i), x);
            }
            TailSub(curr, n, i, size, dst);
        }

        //-------------------------------------------------------------------------------------------------

        SIMD_INLINE void CopyRow(const uint8_t* src, int size, uint8_t* dst)
        {
            int i = 0;
            for (; i + 64 <= size; i += 64)
                _mm512_storeu_si512((__m512i*)(dst + i), _mm512_loadu_si512((const __m512i*)(src + i)));
            if (i < size)
            {
                __mmask64 tail = TailMask64(size - i);
                _mm512_mask_storeu_epi8(dst + i, tail, _mm512_maskz_loadu_epi8(tail, src + i));
            }
        }

        SIMD_INLINE void AddRow(const uint8_t* curr, const uint8_t* prev, int size, uint8_t* dst)
        {
            int i = 0;
            for (; i + 64 <= size; i += 64)
            {
                __m512i c = _mm512_loadu_si512((const __m512i*)(curr + i));
                __m512i p = _mm512_loadu_si512((const __m512i*)(prev + i));
                _mm512_storeu_si512((__m512i*)(dst + i), _mm512_add_epi8(c, p));
            }
            if (i < size)
            {
                __mmask64 tail = TailMask64(size - i);
                __m512i c = _mm512_maskz_loadu_epi8(tail, curr + i);
                __m512i p = _mm512_maskz_loadu_epi8(tail, prev + i);
                _mm512_mask_storeu_epi8(dst + i, tail, _mm512_add_epi8(c, p));
            }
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
        // Filtered bytes are expanded with a zero alpha, reconstructed as dstN-wide pixels, then the extra channel is set to 0xFF.
        template<int kind> SIMD_INLINE __m512i ExpandSrc(const uint8_t* p);

        template<> SIMD_INLINE __m512i ExpandSrc<0>(const uint8_t* p)
        {
            return _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)p));
        }

        template<> SIMD_INLINE __m512i ExpandSrc<1>(const uint8_t* p)
        {
            __m512i raw = _mm512_maskz_loadu_epi8(K48, p);
            return _mm512_shuffle_epi8(_mm512_permutexvar_epi32(K32_RGB_TO_LANE, raw), K8_SHUF_RGB_TO_RGBA);
        }

        template<> SIMD_INLINE __m512i ExpandSrc<2>(const uint8_t* p)
        {
            return _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p));
        }

        template<int kind> SIMD_INLINE __m512i AlphaMask();

        template<> SIMD_INLINE __m512i AlphaMask<0>()
        {
            return K16_FF00;
        }

        template<> SIMD_INLINE __m512i AlphaMask<1>()
        {
            return K32_FF000000;
        }

        template<> SIMD_INLINE __m512i AlphaMask<2>()
        {
            return K32_FFFF0000;
        }

        template<int op, int kind> void DecodeExpand(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            const int srcN = kind == 0 ? 1 : (kind == 1 ? 3 : 2);
            const int dstN = kind == 0 ? 2 : 4;
            // kind 0 expands 32 gray bytes to 64. kind 1 expands 48 rgb bytes (16 pixels) to 64.
            // kind 2 expands 32 bytes of 16-bit gray (16 pixels) to 64.
            const int group = kind == 0 ? 32 : 16;
            const bool readPrev = (op == PngUp);
            int x = 0;
            __m512i sub = _mm512_setzero_si512();
            for (; x + group <= width; x += group)
            {
                __m512i cv = ExpandSrc<kind>(curr + x * srcN);
                __m512i y;
                if (op == PngNone)
                    y = cv;
                else if (op == PngSub)
                    y = SubVector<dstN>(cv, sub);
                else
                    y = _mm512_add_epi8(cv, _mm512_loadu_si512((const __m512i*)(prev + x * dstN)));
                _mm512_storeu_si512((__m512i*)(dst + x * dstN), _mm512_or_si512(y, AlphaMask<kind>()));
            }
            ScalarLine(op, curr + x * srcN, readPrev ? prev + x * dstN : NULL, x, width, srcN, dstN, dst + x * dstN);
        }

        //-------------------------------------------------------------------------------------------------

        void DecodeLine0(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            if (srcN == dstN)
                CopyRow(curr, width * srcN, dst);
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
                case 3: DecodeSubRowNarrow<3>(curr, width, dst); break;
                case 4: DecodeSubRow<4>(curr, width, dst); break;
                case 6: DecodeSubRowNarrow<6>(curr, width, dst); break;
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
                AddRow(curr, prev, width * srcN, dst);
            else if (srcN == 1 && dstN == 2)
                DecodeExpand<PngUp, 0>(curr, prev, width, dst);
            else if (srcN == 3 && dstN == 4)
                DecodeExpand<PngUp, 1>(curr, prev, width, dst);
            else if (srcN == 2 && dstN == 4)
                DecodeExpand<PngUp, 2>(curr, prev, width, dst);
            else
                ScalarLine(PngUp, curr, prev, 0, width, srcN, dstN, dst);
        }

        //-------------------------------------------------------------------------------------------------

        ImagePngLoader::ImagePngLoader(const ImageLoaderParam& param)
            : Avx2::ImagePngLoader(param)
        {
        }

        void ImagePngLoader::SetHandlers()
        {
            Avx2::ImagePngLoader::SetHandlers();
            // Average and Paeth stay on the AVX2 handlers. Each pixel's predictor is the previous
            // pixel, so a 512-bit register does not shorten that chain. The AVX2 steps already run
            // in an xmm for the same reason. None, Sub and Up do not have that chain.
            if (_width >= A)
            {
                _decodeLine[0] = DecodeLine0;
                _decodeLine[1] = DecodeLine1;
                _decodeLine[2] = DecodeLine2;
                _decodeLine[6] = DecodeLine1;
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
