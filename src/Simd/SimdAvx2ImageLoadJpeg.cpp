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
#include "Simd/SimdYuvToBgr.h"
#include "Simd/SimdInterleave.h"
#include "Simd/SimdStore.h"

namespace Simd
{
#ifdef SIMD_AVX2_ENABLE
    namespace Avx2
    {
        SIMD_INLINE uint8_t JpegDiv4(int value)
        {
            return (uint8_t)(value >> 2);
        }

        SIMD_INLINE uint8_t JpegDiv16(int value)
        {
            return (uint8_t)(value >> 4);
        }

        SIMD_INLINE __m256i JpegShiftLeft16(__m256i value)
        {
            __m256i left = _mm256_slli_si256(value, 2);
            __m256i carry = _mm256_srli_si256(_mm256_permute2x128_si256(value, value, 0x08), 14);
            return _mm256_or_si256(left, carry);
        }

        SIMD_INLINE __m256i JpegShiftRight16(__m256i value)
        {
            __m256i right = _mm256_srli_si256(value, 2);
            __m256i carry = _mm256_slli_si256(_mm256_permute2x128_si256(value, value, 0x81), 14);
            return _mm256_or_si256(right, carry);
        }

        SIMD_INLINE __m256i JpegUnpack16(const uint8_t* src)
        {
            return _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)src));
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
                __m256i far16 = JpegUnpack16(inFar + i);
                __m256i near16 = JpegUnpack16(inNear + i);
                __m256i diff = _mm256_sub_epi16(far16, near16);
                __m256i curr = _mm256_add_epi16(_mm256_slli_epi16(near16, 2), diff);
                __m256i prev = _mm256_insert_epi16(JpegShiftLeft16(curr), t1, 0);
                __m256i next = JpegShiftRight16(curr);
                __m128i nextHi = _mm_insert_epi16(_mm256_extracti128_si256(next, 1), 3 * inNear[i + 16] + inFar[i + 16], 7);
                next = _mm256_inserti128_si256(next, nextHi, 1);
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
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + uStride) : (row == 0 ? v : v - uStride), (int)w2, 0);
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
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + uStride) : (row == 0 ? v : v - uStride), (int)w2, 0);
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
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + uStride) : (row == 0 ? v : v - uStride), (int)w2, 0);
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
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + uStride) : (row == 0 ? v : v - uStride), (int)w2, 0);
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

        ImageJpegLoader::ImageJpegLoader(const ImageLoaderParam& param)
            : Sse41::ImageJpegLoader(param)
        {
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
