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
