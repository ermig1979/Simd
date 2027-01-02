/*
* Simd Library (http://ermig1979.github.io/Simd).
*
* Copyright (c) 2011-2023 Yermalayeu Ihar.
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
#ifndef __SimdImageLoadPng_h__
#define __SimdImageLoadPng_h__

#include "Simd/SimdImageLoad.h"

namespace Simd
{
    namespace Base
    {
        // Gray stays in a register. Reading the stored byte back adds a store-forward to every pixel.
        template<bool usePrev> SIMD_INLINE void DecodeAvg1(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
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

        // At either threshold the corresponding endpoint wins a tie with c.
        SIMD_INLINE int PngPaeth(int a, int b, int c)
        {
            int lo = Min(a, b), hi = Max(a, b);
            int threshold = 3 * c - a - b;
            return threshold <= lo ? hi : (threshold >= hi ? lo : c);
        }

        SIMD_INLINE int PngLoadError(const char* text, const char* type)
        {
            std::cout << "PNG load error: " << text << ", " << type << "!" << std::endl;
            return 0;
        }

        SIMD_INLINE int CorruptPngError(const char* text)
        {
            return PngLoadError(text, "Corrupt PNG");
        }
    }

#ifdef SIMD_SSE41_ENABLE    
    namespace Sse41
    {
        // Repeat the last complete pixel of a 16-byte lane, including 3- and 6-byte pixels.
        template<int n> SIMD_INLINE __m128i PngLastPixel()
        {
            const __m128i channels = _mm_setr_epi8(0, 1 % n, 2 % n, 3 % n, 4 % n, 5 % n, 6 % n, 7 % n,
                8 % n, 9 % n, 10 % n, 11 % n, 12 % n, 13 % n, 14 % n, 15 % n);
            return _mm_add_epi8(channels, _mm_set1_epi8(16 / n * n - n));
        }

        // Scan each block independently. Only the sum of the broadcast last pixels crosses iterations.
        template<int n> SIMD_INLINE __m128i PngSubVector(__m128i x, __m128i& carry)
        {
            x = _mm_add_epi8(x, _mm_slli_si128(x, n));
            if (n * 2 < 16)
                x = _mm_add_epi8(x, _mm_slli_si128(x, n * 2));
            if (n * 4 < 16)
                x = _mm_add_epi8(x, _mm_slli_si128(x, n * 4));
            if (n * 8 < 16)
                x = _mm_add_epi8(x, _mm_slli_si128(x, n * 8));
            __m128i result = _mm_add_epi8(x, carry);
            carry = _mm_add_epi8(carry, _mm_shuffle_epi8(x, PngLastPixel<n>()));
            return result;
        }

        template<int n> SIMD_INLINE void PngSubTail(const uint8_t* src, int i, int size, uint8_t* dst)
        {
            if (i == 0)
                for (; i < n && i < size; ++i)
                    dst[i] = src[i];
            for (; i < size; ++i)
                dst[i] = src[i] + dst[i - n];
        }

        template<int n> static void PngSubRow(const uint8_t* src, int width, uint8_t* dst)
        {
            int size = width * n, i = 0;
            __m128i carry = _mm_setzero_si128();
            for (; i + 16 <= size; i += 16 / n * n)
            {
                __m128i x = PngSubVector<n>(_mm_loadu_si128((const __m128i*)(src + i)), carry);
                _mm_storeu_si128((__m128i*)(dst + i), x);
            }
            PngSubTail<n>(src, i, size, dst);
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
    }
#endif

#ifdef SIMD_AVX2_ENABLE    
    namespace Avx2
    {
    }
#endif

#ifdef SIMD_AVX512BW_ENABLE    
    namespace Avx512bw
    {
    }
#endif

#ifdef SIMD_NEON_ENABLE    
    namespace Neon
    {
    }
#endif
}

#endif//__SimdImageLoadPng_h__
