/*
* Simd Library (http://ermig1979.github.io/Simd).
*
* Copyright (c) 2011-2022 Yermalayeu Ihar.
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
#include "Simd/SimdLoadBlock.h"
#include "Simd/SimdStore.h"
#include "Simd/SimdUnpack.h"
#include "Simd/SimdArray.h"

namespace Simd
{
#ifdef SIMD_SSE41_ENABLE    
    namespace Sse41
    {
        template<int part> SIMD_INLINE __m128i SumCol(__m128i a[3])
        {
            return _mm_add_epi16(UnpackU8<part>(a[0]), _mm_maddubs_epi16(UnpackU8<part>(a[1], a[2]), K8_01));
        }

        SIMD_INLINE void SumCol(__m128i a[3], uint16_t * b)
        {
            _mm_storeu_si128((__m128i*)b + 0, SumCol<0>(a));
            _mm_storeu_si128((__m128i*)b + 1, SumCol<1>(a));
        }

        SIMD_INLINE __m128i AverageRow16(const uint16_t * src0, const uint16_t * src1, const uint16_t * src2, size_t offset)
        {
            return _mm_mulhi_epu16(K16_DIVISION_BY_9_FACTOR, _mm_add_epi16(
                _mm_add_epi16(K16_0005, _mm_loadu_si128((__m128i*)(src0 + offset))),
                _mm_add_epi16(_mm_loadu_si128((__m128i*)(src1 + offset)), _mm_loadu_si128((__m128i*)(src2 + offset)))));
        }

        SIMD_INLINE __m128i AverageRow(const uint16_t * src0, const uint16_t * src1, const uint16_t * src2, size_t offset)
        {
            return _mm_packus_epi16(AverageRow16(src0, src1, src2, offset), AverageRow16(src0, src1, src2, offset + HA));
        }

        template <size_t step> void MeanFilter3x3(
            const uint8_t * src, size_t srcStride, size_t width, size_t height, uint8_t * dst, size_t dstStride)
        {
            assert(step*width >= A);

            __m128i a[3];

            size_t size = step*width;
            size_t bodySize = Simd::AlignHi(size, A) - A;

            const size_t bufferWidth = Simd::AlignHi(size, A);
            Array16u buffer(3 * bufferWidth);
            uint16_t * src0 = buffer.data;
            uint16_t * src1 = src0 + bufferWidth;
            uint16_t * src2 = src1 + bufferWidth;

            LoadNose3<step>(src + 0, a);
            SumCol(a, src0 + 0);
            for (size_t col = A; col < bodySize; col += A)
            {
                size_t pos = col + A + step > size ? size - A - step : col;
                LoadBody3<step>(src + pos, a);
                SumCol(a, src0 + pos);
            }
            LoadTail3<step>(src + size - A, a);
            SumCol(a, src0 + size - A);

            memcpy(src1, src0, sizeof(uint16_t)*size);

            for (size_t row = 0; row < height; ++row, dst += dstStride)
            {
                const uint8_t * s2 = src + srcStride*(row + 1);
                if (row + 2 >= height)
                    s2 = src + srcStride*(height - 1);

                LoadNose3<step>(s2 + 0, a);
                SumCol(a, src2 + 0);
                for (size_t col = A; col < bodySize; col += A)
                {
                    size_t pos = col + A + step > size ? size - A - step : col;
                    LoadBody3<step>(s2 + pos, a);
                    SumCol(a, src2 + pos);
                }
                LoadTail3<step>(s2 + size - A, a);
                SumCol(a, src2 + size - A);

                for (size_t col = 0; col < bodySize; col += A)
                {
                    size_t pos = col > step && size > A + step && col + A + step > size ? size - A - step : col;
                    _mm_storeu_si128((__m128i*)(dst + pos), AverageRow(src0, src1, src2, pos));
                }
                _mm_storeu_si128((__m128i*)(dst + size - A), AverageRow(src0, src1, src2, size - A));

                Swap(src0, src2);
                Swap(src0, src1);
            }
        }

        void MeanFilter3x3(const uint8_t * src, size_t srcStride, size_t width, size_t height,
            size_t channelCount, uint8_t * dst, size_t dstStride)
        {
            assert(channelCount > 0 && channelCount <= 4);

            switch (channelCount)
            {
            case 1: MeanFilter3x3<1>(src, srcStride, width, height, dst, dstStride); break;
            case 2: MeanFilter3x3<2>(src, srcStride, width, height, dst, dstStride); break;
            case 3: MeanFilter3x3<3>(src, srcStride, width, height, dst, dstStride); break;
            case 4: MeanFilter3x3<4>(src, srcStride, width, height, dst, dstStride); break;
            }
        }
    }
#endif
}
