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
#include "Simd/SimdMemory.h"

namespace Simd
{
#ifdef SIMD_SSE41_ENABLE    
    namespace Sse41
    {
        SIMD_INLINE __m128i AbsGradientSaturatedSum(const uint8_t * src, size_t stride)
        {
            const __m128i s10 = _mm_loadu_si128((__m128i*)(src - 1));
            const __m128i s12 = _mm_loadu_si128((__m128i*)(src + 1));
            const __m128i s01 = _mm_loadu_si128((__m128i*)(src - stride));
            const __m128i s21 = _mm_loadu_si128((__m128i*)(src + stride));
            const __m128i dx = AbsDifferenceU8(s10, s12);
            const __m128i dy = AbsDifferenceU8(s01, s21);
            return _mm_adds_epu8(dx, dy);
        }

        void AbsGradientSaturatedSum(const uint8_t * src, size_t srcStride, size_t width, size_t height, uint8_t * dst, size_t dstStride)
        {
            size_t alignedWidth = AlignLo(width, A);
            if (height == 0)
                return;
            memset(dst, 0, width);
            if (height == 1)
                return;
            src += srcStride;
            dst += dstStride;
            for (size_t row = 2; row < height; ++row)
            {
                for (size_t col = 0; col < alignedWidth; col += A)
                    _mm_storeu_si128((__m128i*)(dst + col), AbsGradientSaturatedSum(src + col, srcStride));
                if (width != alignedWidth)
                    _mm_storeu_si128((__m128i*)(dst + width - A), AbsGradientSaturatedSum(src + width - A, srcStride));

                dst[0] = 0;
                dst[width - 1] = 0;

                src += srcStride;
                dst += dstStride;
            }
            memset(dst, 0, width);
        }
    }
#endif
}
