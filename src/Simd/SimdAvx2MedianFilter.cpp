/*
* Simd Library (http://ermig1979.github.io/Simd).
*
* Copyright (c) 2011-2021 Yermalayeu Ihar,
*               2020-2020 Andrey Turkin.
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

namespace Simd
{
#ifdef SIMD_AVX2_ENABLE    
    namespace Avx2
    {
        template <size_t step> SIMD_INLINE void LoadNoseRhomb3x3(const uint8_t* y[3], size_t offset, __m256i a[5])
        {
            a[0] = _mm256_loadu_si256((__m256i*)(y[0] + offset));
            LoadNose3<step>(y[1] + offset, a + 1);
            a[4] = _mm256_loadu_si256((__m256i*)(y[2] + offset));
        }

        template <size_t step> SIMD_INLINE void LoadBodyRhomb3x3(const uint8_t* y[3], size_t offset, __m256i a[5])
        {
            a[0] = _mm256_loadu_si256((__m256i*)(y[0] + offset));
            LoadBody3<step>(y[1] + offset, a + 1);
            a[4] = _mm256_loadu_si256((__m256i*)(y[2] + offset));
        }

        template <size_t step> SIMD_INLINE void LoadTailRhomb3x3(const uint8_t* y[3], size_t offset, __m256i a[5])
        {
            a[0] = _mm256_loadu_si256((__m256i*)(y[0] + offset));
            LoadTail3<step>(y[1] + offset, a + 1);
            a[4] = _mm256_loadu_si256((__m256i*)(y[2] + offset));
        }

        SIMD_INLINE void PartialSort5(__m256i a[5])
        {
            SortU8(a[2], a[3]);
            SortU8(a[1], a[2]);
            SortU8(a[2], a[3]);
            a[4] = _mm256_max_epu8(a[1], a[4]);
            a[0] = _mm256_min_epu8(a[0], a[3]);
            SortU8(a[2], a[0]);
            a[2] = _mm256_max_epu8(a[4], a[2]);
            a[2] = _mm256_min_epu8(a[2], a[0]);
        }

        template <size_t step> void MedianFilterRhomb3x3(
            const uint8_t * src, size_t srcStride, size_t width, size_t height, uint8_t * dst, size_t dstStride)
        {
            assert(step*(width - 1) >= A);

            const uint8_t * y[3];
            __m256i a[5];

            size_t size = step*width;
            size_t bodySize = Simd::AlignHi(size, A) - A;

            for (size_t row = 0; row < height; ++row, dst += dstStride)
            {
                y[0] = src + srcStride*(row - 1);
                y[1] = y[0] + srcStride;
                y[2] = y[1] + srcStride;
                if (row < 1)
                    y[0] = y[1];
                if (row >= height - 1)
                    y[2] = y[1];

                LoadNoseRhomb3x3<step>(y, 0, a);
                PartialSort5(a);
                _mm256_storeu_si256((__m256i*)(dst), a[2]);

                for (size_t col = A; col < bodySize; col += A)
                {
                    size_t pos = Simd::Min(col, size - A - step);
                    LoadBodyRhomb3x3<step>(y, pos, a);
                    PartialSort5(a);
                    _mm256_storeu_si256((__m256i*)(dst + pos), a[2]);
                }

                size_t col = size - A;
                LoadTailRhomb3x3<step>(y, col, a);
                PartialSort5(a);
                _mm256_storeu_si256((__m256i*)(dst + col), a[2]);
            }
        }

        void MedianFilterRhomb3x3(const uint8_t * src, size_t srcStride, size_t width, size_t height,
            size_t channelCount, uint8_t * dst, size_t dstStride)
        {
            assert(channelCount > 0 && channelCount <= 4);

            switch (channelCount)
            {
            case 1: MedianFilterRhomb3x3<1>(src, srcStride, width, height, dst, dstStride); break;
            case 2: MedianFilterRhomb3x3<2>(src, srcStride, width, height, dst, dstStride); break;
            case 3: MedianFilterRhomb3x3<3>(src, srcStride, width, height, dst, dstStride); break;
            case 4: MedianFilterRhomb3x3<4>(src, srcStride, width, height, dst, dstStride); break;
            }
        }

        template <size_t step> SIMD_INLINE void LoadNoseSquare3x3(const uint8_t* y[3], size_t offset, __m256i a[9])
        {
            LoadNose3<step>(y[0] + offset, a + 0);
            LoadNose3<step>(y[1] + offset, a + 3);
            LoadNose3<step>(y[2] + offset, a + 6);
        }

        template <size_t step> SIMD_INLINE void LoadBodySquare3x3(const uint8_t* y[3], size_t offset, __m256i a[9])
        {
            LoadBody3<step>(y[0] + offset, a + 0);
            LoadBody3<step>(y[1] + offset, a + 3);
            LoadBody3<step>(y[2] + offset, a + 6);
        }

        template <size_t step> SIMD_INLINE void LoadTailSquare3x3(const uint8_t* y[3], size_t offset, __m256i a[9])
        {
            LoadTail3<step>(y[0] + offset, a + 0);
            LoadTail3<step>(y[1] + offset, a + 3);
            LoadTail3<step>(y[2] + offset, a + 6);
        }

        SIMD_INLINE void PartialSort9(__m256i a[9])
        {
            SortU8(a[1], a[2]); SortU8(a[4], a[5]); SortU8(a[7], a[8]);
            SortU8(a[0], a[1]); SortU8(a[3], a[4]); SortU8(a[6], a[7]);
            SortU8(a[1], a[2]); SortU8(a[4], a[5]); SortU8(a[7], a[8]);
            a[3] = _mm256_max_epu8(a[0], a[3]);
            a[5] = _mm256_min_epu8(a[5], a[8]);
            SortU8(a[4], a[7]);
            a[6] = _mm256_max_epu8(a[3], a[6]);
            a[4] = _mm256_max_epu8(a[1], a[4]);
            a[2] = _mm256_min_epu8(a[2], a[5]);
            a[4] = _mm256_min_epu8(a[4], a[7]);
            SortU8(a[4], a[2]);
            a[4] = _mm256_max_epu8(a[6], a[4]);
            a[4] = _mm256_min_epu8(a[4], a[2]);
        }

        template <size_t step> void MedianFilterSquare3x3(
            const uint8_t * src, size_t srcStride, size_t width, size_t height, uint8_t * dst, size_t dstStride)
        {
            assert(step*(width - 1) >= A);

            const uint8_t * y[3];
            __m256i a[9];

            size_t size = step*width;
            size_t bodySize = Simd::AlignHi(size, A) - A;

            for (size_t row = 0; row < height; ++row, dst += dstStride)
            {
                y[0] = src + srcStride*(row - 1);
                y[1] = y[0] + srcStride;
                y[2] = y[1] + srcStride;
                if (row < 1)
                    y[0] = y[1];
                if (row >= height - 1)
                    y[2] = y[1];

                LoadNoseSquare3x3<step>(y, 0, a);
                PartialSort9(a);
                _mm256_storeu_si256((__m256i*)(dst), a[4]);

                for (size_t col = A; col < bodySize; col += A)
                {
                    size_t pos = Simd::Min(col, size - A - step);
                    LoadBodySquare3x3<step>(y, pos, a);
                    PartialSort9(a);
                    _mm256_storeu_si256((__m256i*)(dst + pos), a[4]);
                }

                size_t col = size - A;
                LoadTailSquare3x3<step>(y, col, a);
                PartialSort9(a);
                _mm256_storeu_si256((__m256i*)(dst + col), a[4]);
            }
        }

        void MedianFilterSquare3x3(const uint8_t * src, size_t srcStride, size_t width, size_t height,
            size_t channelCount, uint8_t * dst, size_t dstStride)
        {
            assert(channelCount > 0 && channelCount <= 4);

            switch (channelCount)
            {
            case 1: MedianFilterSquare3x3<1>(src, srcStride, width, height, dst, dstStride); break;
            case 2: MedianFilterSquare3x3<2>(src, srcStride, width, height, dst, dstStride); break;
            case 3: MedianFilterSquare3x3<3>(src, srcStride, width, height, dst, dstStride); break;
            case 4: MedianFilterSquare3x3<4>(src, srcStride, width, height, dst, dstStride); break;
            }
        }

        template <size_t step> SIMD_INLINE void LoadNoseRhomb5x5(const uint8_t* y[5], size_t offset, __m256i a[13])
        {
            a[0] = _mm256_loadu_si256((__m256i*)(y[0] + offset));
            LoadNose3<step>(y[1] + offset, a + 1);
            LoadNose5<step>(y[2] + offset, a + 4);
            LoadNose3<step>(y[3] + offset, a + 9);
            a[12] = _mm256_loadu_si256((__m256i*)(y[4] + offset));
        }

        template <size_t step> SIMD_INLINE void LoadBodyRhomb5x5(const uint8_t* y[5], size_t offset, __m256i a[13])
        {
            a[0] = _mm256_loadu_si256((__m256i*)(y[0] + offset));
            LoadBody3<step>(y[1] + offset, a + 1);
            LoadBody5<step>(y[2] + offset, a + 4);
            LoadBody3<step>(y[3] + offset, a + 9);
            a[12] = _mm256_loadu_si256((__m256i*)(y[4] + offset));
        }

        template <size_t step> SIMD_INLINE void LoadTailRhomb5x5(const uint8_t* y[5], size_t offset, __m256i a[13])
        {
            a[0] = _mm256_loadu_si256((__m256i*)(y[0] + offset));
            LoadTail3<step>(y[1] + offset, a + 1);
            LoadTail5<step>(y[2] + offset, a + 4);
            LoadTail3<step>(y[3] + offset, a + 9);
            a[12] = _mm256_loadu_si256((__m256i*)(y[4] + offset));
        }

        SIMD_INLINE void PartialSort13(__m256i a[13])
        {
            SortU8(a[0], a[1]); SortU8(a[3], a[4]); SortU8(a[2], a[4]);
            SortU8(a[2], a[3]); SortU8(a[6], a[7]); SortU8(a[5], a[7]);
            SortU8(a[5], a[6]); SortU8(a[9], a[10]); SortU8(a[8], a[10]);
            SortU8(a[8], a[9]); SortU8(a[11], a[12]); SortU8(a[5], a[8]);
            SortU8(a[2], a[8]); SortU8(a[2], a[5]); SortU8(a[6], a[9]);
            SortU8(a[3], a[9]); SortU8(a[3], a[6]); SortU8(a[7], a[10]);
            SortU8(a[4], a[10]); SortU8(a[4], a[7]); SortU8(a[3], a[12]);
            SortU8(a[0], a[9]);
            a[1] = _mm256_min_epu8(a[1], a[10]);
            a[1] = _mm256_min_epu8(a[1], a[7]);
            a[1] = _mm256_min_epu8(a[1], a[9]);
            a[11] = _mm256_max_epu8(a[5], a[11]);
            a[11] = _mm256_max_epu8(a[3], a[11]);
            a[11] = _mm256_max_epu8(a[2], a[11]);
            SortU8(a[0], a[6]); SortU8(a[1], a[8]); SortU8(a[6], a[8]);
            a[4] = _mm256_min_epu8(a[4], a[8]);
            SortU8(a[0], a[1]); SortU8(a[4], a[6]); SortU8(a[0], a[4]);
            a[11] = _mm256_max_epu8(a[0], a[11]);
            SortU8(a[6], a[11]);
            a[1] = _mm256_min_epu8(a[1], a[11]);
            SortU8(a[1], a[4]); SortU8(a[6], a[12]);
            a[6] = _mm256_max_epu8(a[1], a[6]);
            a[4] = _mm256_min_epu8(a[4], a[12]);
            a[6] = _mm256_max_epu8(a[4], a[6]);
        }

        template <size_t step> void MedianFilterRhomb5x5(
            const uint8_t * src, size_t srcStride, size_t width, size_t height, uint8_t * dst, size_t dstStride)
        {
            assert(step*(width - 2) >= A);

            const uint8_t * y[5];
            __m256i a[13];

            size_t size = step*width;
            size_t bodySize = Simd::AlignHi(size, A) - A;

            for (size_t row = 0; row < height; ++row, dst += dstStride)
            {
                y[0] = src + srcStride*(row - 2);
                y[1] = y[0] + srcStride;
                y[2] = y[1] + srcStride;
                y[3] = y[2] + srcStride;
                y[4] = y[3] + srcStride;
                if (row < 2)
                {
                    if (row < 1)
                        y[1] = y[2];
                    y[0] = y[1];
                }
                if (row + 2 >= height)
                {
                    if (row >= height - 1)
                        y[3] = y[2];
                    y[4] = y[3];
                }

                LoadNoseRhomb5x5<step>(y, 0, a);
                PartialSort13(a);
                _mm256_storeu_si256((__m256i*)(dst), a[6]);

                for (size_t col = A; col < bodySize; col += A)
                {
                    size_t pos = Simd::Min(col, size - A - 2 * step);
                    LoadBodyRhomb5x5<step>(y, pos, a);
                    PartialSort13(a);
                    _mm256_storeu_si256((__m256i*)(dst + pos), a[6]);
                }

                size_t col = size - A;
                LoadTailRhomb5x5<step>(y, col, a);
                PartialSort13(a);
                _mm256_storeu_si256((__m256i*)(dst + col), a[6]);
            }
        }

        void MedianFilterRhomb5x5(const uint8_t * src, size_t srcStride, size_t width, size_t height,
            size_t channelCount, uint8_t * dst, size_t dstStride)
        {
            assert(channelCount > 0 && channelCount <= 4);

            switch (channelCount)
            {
            case 1: MedianFilterRhomb5x5<1>(src, srcStride, width, height, dst, dstStride); break;
            case 2: MedianFilterRhomb5x5<2>(src, srcStride, width, height, dst, dstStride); break;
            case 3: MedianFilterRhomb5x5<3>(src, srcStride, width, height, dst, dstStride); break;
            case 4: MedianFilterRhomb5x5<4>(src, srcStride, width, height, dst, dstStride); break;
            }
        }

        template <size_t step> SIMD_INLINE void LoadNoseSquare5x5(const uint8_t* y[5], size_t offset, __m256i a[25])
        {
            LoadNose5<step>(y[0] + offset, a + 0);
            LoadNose5<step>(y[1] + offset, a + 5);
            LoadNose5<step>(y[2] + offset, a + 10);
            LoadNose5<step>(y[3] + offset, a + 15);
            LoadNose5<step>(y[4] + offset, a + 20);
        }

        template <size_t step> SIMD_INLINE void LoadBodySquare5x5(const uint8_t* y[5], size_t offset, __m256i a[25])
        {
            LoadBody5<step>(y[0] + offset, a + 0);
            LoadBody5<step>(y[1] + offset, a + 5);
            LoadBody5<step>(y[2] + offset, a + 10);
            LoadBody5<step>(y[3] + offset, a + 15);
            LoadBody5<step>(y[4] + offset, a + 20);
        }

        template <size_t step> SIMD_INLINE void LoadTailSquare5x5(const uint8_t* y[5], size_t offset, __m256i a[25])
        {
            LoadTail5<step>(y[0] + offset, a + 0);
            LoadTail5<step>(y[1] + offset, a + 5);
            LoadTail5<step>(y[2] + offset, a + 10);
            LoadTail5<step>(y[3] + offset, a + 15);
            LoadTail5<step>(y[4] + offset, a + 20);
        }

        template <size_t step> SIMD_INLINE void LoadNoseSquare5x6(const uint8_t* y[6], size_t offset, __m256i a[30])
        {
            LoadNose5<step>(y[0] + offset, a + 0);
            LoadNose5<step>(y[1] + offset, a + 5);
            LoadNose5<step>(y[2] + offset, a + 10);
            LoadNose5<step>(y[3] + offset, a + 15);
            LoadNose5<step>(y[4] + offset, a + 20);
            LoadNose5<step>(y[5] + offset, a + 25);
        }

        template <size_t step> SIMD_INLINE void LoadBodySquare5x6(const uint8_t* y[6], size_t offset, __m256i a[30])
        {
            LoadBody5<step>(y[0] + offset, a + 0);
            LoadBody5<step>(y[1] + offset, a + 5);
            LoadBody5<step>(y[2] + offset, a + 10);
            LoadBody5<step>(y[3] + offset, a + 15);
            LoadBody5<step>(y[4] + offset, a + 20);
            LoadBody5<step>(y[5] + offset, a + 25);
        }

        template <size_t step> SIMD_INLINE void LoadTailSquare5x6(const uint8_t* y[6], size_t offset, __m256i a[30])
        {
            LoadTail5<step>(y[0] + offset, a + 0);
            LoadTail5<step>(y[1] + offset, a + 5);
            LoadTail5<step>(y[2] + offset, a + 10);
            LoadTail5<step>(y[3] + offset, a + 15);
            LoadTail5<step>(y[4] + offset, a + 20);
            LoadTail5<step>(y[5] + offset, a + 25);
        }

        SIMD_INLINE void PartialSort25(__m256i a[25])
        {
            SortU8(a[0], a[1]); SortU8(a[3], a[4]); SortU8(a[2], a[4]);
            SortU8(a[2], a[3]); SortU8(a[6], a[7]); SortU8(a[5], a[7]);
            SortU8(a[5], a[6]); SortU8(a[9], a[10]); SortU8(a[8], a[10]);
            SortU8(a[8], a[9]); SortU8(a[12], a[13]); SortU8(a[11], a[13]);
            SortU8(a[11], a[12]); SortU8(a[15], a[16]); SortU8(a[14], a[16]);
            SortU8(a[14], a[15]); SortU8(a[18], a[19]); SortU8(a[17], a[19]);
            SortU8(a[17], a[18]); SortU8(a[21], a[22]); SortU8(a[20], a[22]);
            SortU8(a[20], a[21]); SortU8(a[23], a[24]); SortU8(a[2], a[5]);
            SortU8(a[3], a[6]); SortU8(a[0], a[6]); SortU8(a[0], a[3]);
            SortU8(a[4], a[7]); SortU8(a[1], a[7]); SortU8(a[1], a[4]);
            SortU8(a[11], a[14]); SortU8(a[8], a[14]); SortU8(a[8], a[11]);
            SortU8(a[12], a[15]); SortU8(a[9], a[15]); SortU8(a[9], a[12]);
            SortU8(a[13], a[16]); SortU8(a[10], a[16]); SortU8(a[10], a[13]);
            SortU8(a[20], a[23]); SortU8(a[17], a[23]); SortU8(a[17], a[20]);
            SortU8(a[21], a[24]); SortU8(a[18], a[24]); SortU8(a[18], a[21]);
            SortU8(a[19], a[22]); SortU8(a[9], a[18]); SortU8(a[0], a[18]);
            a[17] = _mm256_max_epu8(a[8], a[17]);
            a[9] = _mm256_max_epu8(a[0], a[9]);
            SortU8(a[10], a[19]); SortU8(a[1], a[19]); SortU8(a[1], a[10]);
            SortU8(a[11], a[20]); SortU8(a[2], a[20]); SortU8(a[12], a[21]);
            a[11] = _mm256_max_epu8(a[2], a[11]);
            SortU8(a[3], a[21]); SortU8(a[3], a[12]); SortU8(a[13], a[22]);
            a[4] = _mm256_min_epu8(a[4], a[22]);
            SortU8(a[4], a[13]); SortU8(a[14], a[23]);
            SortU8(a[5], a[23]); SortU8(a[5], a[14]); SortU8(a[15], a[24]);
            a[6] = _mm256_min_epu8(a[6], a[24]);
            SortU8(a[6], a[15]);
            a[7] = _mm256_min_epu8(a[7], a[16]);
            a[7] = _mm256_min_epu8(a[7], a[19]);
            a[13] = _mm256_min_epu8(a[13], a[21]);
            a[15] = _mm256_min_epu8(a[15], a[23]);
            a[7] = _mm256_min_epu8(a[7], a[13]);
            a[7] = _mm256_min_epu8(a[7], a[15]);
            a[9] = _mm256_max_epu8(a[1], a[9]);
            a[11] = _mm256_max_epu8(a[3], a[11]);
            a[17] = _mm256_max_epu8(a[5], a[17]);
            a[17] = _mm256_max_epu8(a[11], a[17]);
            a[17] = _mm256_max_epu8(a[9], a[17]);
            SortU8(a[4], a[10]);
            SortU8(a[6], a[12]); SortU8(a[7], a[14]); SortU8(a[4], a[6]);
            a[7] = _mm256_max_epu8(a[4], a[7]);
            SortU8(a[12], a[14]);
            a[10] = _mm256_min_epu8(a[10], a[14]);
            SortU8(a[6], a[7]); SortU8(a[10], a[12]); SortU8(a[6], a[10]);
            a[17] = _mm256_max_epu8(a[6], a[17]);
            SortU8(a[12], a[17]);
            a[7] = _mm256_min_epu8(a[7], a[17]);
            SortU8(a[7], a[10]); SortU8(a[12], a[18]);
            a[12] = _mm256_max_epu8(a[7], a[12]);
            a[10] = _mm256_min_epu8(a[10], a[18]);
            SortU8(a[12], a[20]);
            a[10] = _mm256_min_epu8(a[10], a[20]);
            a[12] = _mm256_max_epu8(a[10], a[12]);
        }

        SIMD_INLINE void Sort5(__m256i a[5])
        {
            SortU8(a[0], a[3]); SortU8(a[1], a[4]);
            SortU8(a[0], a[2]); SortU8(a[1], a[3]);
            SortU8(a[0], a[1]); SortU8(a[2], a[4]);
            SortU8(a[1], a[2]); SortU8(a[3], a[4]);
            SortU8(a[2], a[3]);
        }

        SIMD_INLINE void PartialSort20(__m256i* a)
        {
            SortU8(a[0], a[3]); SortU8(a[1], a[7]); SortU8(a[2], a[5]);
            SortU8(a[4], a[8]); SortU8(a[6], a[9]); SortU8(a[10], a[13]);
            SortU8(a[11], a[15]); SortU8(a[12], a[18]); SortU8(a[14], a[17]);
            SortU8(a[16], a[19]); SortU8(a[0], a[14]); SortU8(a[1], a[11]);
            SortU8(a[2], a[16]); SortU8(a[3], a[17]); SortU8(a[4], a[12]);
            SortU8(a[5], a[19]); SortU8(a[6], a[10]); SortU8(a[7], a[15]);
            SortU8(a[8], a[18]); SortU8(a[9], a[13]); SortU8(a[0], a[4]);
            SortU8(a[1], a[2]); SortU8(a[3], a[8]); SortU8(a[5], a[7]);
            SortU8(a[11], a[16]); SortU8(a[12], a[14]); SortU8(a[15], a[19]);
            SortU8(a[17], a[18]); SortU8(a[1], a[6]); SortU8(a[2], a[12]);
            SortU8(a[3], a[5]); SortU8(a[4], a[11]); SortU8(a[7], a[17]);
            SortU8(a[8], a[15]); SortU8(a[13], a[18]); SortU8(a[14], a[16]);
            a[1] = _mm256_max_epu8(a[0], a[1]); SortU8(a[2], a[6]);
            SortU8(a[7], a[10]); SortU8(a[9], a[12]); SortU8(a[13], a[17]);
            a[18] = _mm256_min_epu8(a[18], a[19]); SortU8(a[1], a[6]);
            SortU8(a[5], a[9]); SortU8(a[7], a[11]); SortU8(a[8], a[12]);
            SortU8(a[10], a[14]); SortU8(a[13], a[18]); SortU8(a[3], a[5]);
            SortU8(a[4], a[7]); SortU8(a[8], a[10]); SortU8(a[9], a[11]);
            SortU8(a[12], a[15]); SortU8(a[14], a[16]);
            a[3] = _mm256_max_epu8(a[1], a[3]); a[4] = _mm256_max_epu8(a[2], a[4]);
            SortU8(a[5], a[7]); SortU8(a[6], a[10]); SortU8(a[9], a[13]);
            SortU8(a[12], a[14]); a[15] = _mm256_min_epu8(a[15], a[17]);
            a[16] = _mm256_min_epu8(a[16], a[18]); a[4] = _mm256_max_epu8(a[3], a[4]);
            SortU8(a[6], a[7]); SortU8(a[8], a[9]); SortU8(a[10], a[11]);
            SortU8(a[12], a[13]); a[15] = _mm256_min_epu8(a[15], a[16]);
            a[6] = _mm256_max_epu8(a[4], a[6]); a[8] = _mm256_max_epu8(a[5], a[8]);
            SortU8(a[7], a[9]); SortU8(a[10], a[12]);
            a[11] = _mm256_min_epu8(a[11], a[14]); a[13] = _mm256_min_epu8(a[13], a[15]);
            a[8] = _mm256_max_epu8(a[6], a[8]); SortU8(a[7], a[10]);
            SortU8(a[9], a[12]); a[11] = _mm256_min_epu8(a[11], a[13]);
            SortU8(a[7], a[8]); SortU8(a[9], a[10]); SortU8(a[11], a[12]);
        }

        SIMD_INLINE void Sort25x2(__m256i a[30])
        {
            __m256i* X1 = a + 0;
            __m256i* Y = a + 5;
            __m256i* X2 = a + 25;

            Sort5(X1);
            Sort5(X2);

            PartialSort20(Y);

            X1[0] = _mm256_min_epu8(X1[0], Y[12]);
            X1[0] = _mm256_max_epu8(X1[0], Y[11]);
            X1[0] = _mm256_min_epu8(X1[0], _mm256_max_epu8(X1[1], Y[10]));
            X1[0] = _mm256_min_epu8(X1[0], _mm256_max_epu8(X1[2], Y[9]));
            X1[0] = _mm256_min_epu8(X1[0], _mm256_max_epu8(X1[3], Y[8]));
            X1[0] = _mm256_min_epu8(X1[0], _mm256_max_epu8(X1[4], Y[7]));

            X1[1] = _mm256_min_epu8(X2[0], Y[12]);
            X1[1] = _mm256_max_epu8(X1[1], Y[11]);
            X1[1] = _mm256_min_epu8(X1[1], _mm256_max_epu8(X2[1], Y[10]));
            X1[1] = _mm256_min_epu8(X1[1], _mm256_max_epu8(X2[2], Y[9]));
            X1[1] = _mm256_min_epu8(X1[1], _mm256_max_epu8(X2[3], Y[8]));
            X1[1] = _mm256_min_epu8(X1[1], _mm256_max_epu8(X2[4], Y[7]));
        }

        template <size_t step> void MedianFilterSquare5x5(
            const uint8_t* src, size_t srcStride, size_t width, size_t height, uint8_t* dst, size_t dstStride)
        {
            assert(step * (width - 2) >= A);

            const uint8_t* y[6];
            __m256i a[30];

            size_t size = step * width;
            size_t bodySize = Simd::AlignHi(size, A) - A;

            size_t row = 0;
            for (row = 0; row < height - 1; row += 2, dst += dstStride * 2)
            {
                y[0] = src + srcStride * (row - 2);
                y[1] = y[0] + srcStride;
                y[2] = y[1] + srcStride;
                y[3] = y[2] + srcStride;
                y[4] = y[3] + srcStride;
                y[5] = y[4] + srcStride;
                if (row < 2)
                {
                    y[0] = y[1] = y[2];
                }
                if (row + 3 >= height)
                {
                    if (row + 2 >= height)
                        y[4] = y[3];
                    y[5] = y[4];
                }

                LoadNoseSquare5x6<step>(y, 0, a);
                Sort25x2(a);
                _mm256_storeu_si256((__m256i*)dst, a[0]);
                _mm256_storeu_si256((__m256i*)(dst + dstStride), a[1]);

                for (size_t col = A; col < bodySize; col += A)
                {
                    size_t pos = Simd::Min(col, size - A - 2 * step);
                    LoadBodySquare5x6<step>(y, pos, a);
                    Sort25x2(a);
                    _mm256_storeu_si256((__m256i*)(dst + pos), a[0]);
                    _mm256_storeu_si256((__m256i*)(dst + dstStride + pos), a[1]);
                }

                size_t col = size - A;
                LoadTailSquare5x6<step>(y, col, a);
                Sort25x2(a);
                _mm256_storeu_si256((__m256i*)(dst + col), a[0]);
                _mm256_storeu_si256((__m256i*)(dst + dstStride + col), a[1]);
            }

            for (; row < height; ++row, dst += dstStride)
            {
                y[0] = src + srcStride * (row - 2);
                y[1] = y[0] + srcStride;
                y[2] = y[1] + srcStride;
                y[3] = y[2] + srcStride;
                y[4] = y[3] + srcStride;
                if (row < 2)
                {
                    if (row < 1)
                        y[1] = y[2];
                    y[0] = y[1];
                }
                if (row + 2 >= height)
                {
                    if (row >= height - 1)
                        y[3] = y[2];
                    y[4] = y[3];
                }

                LoadNoseSquare5x5<step>(y, 0, a);
                PartialSort25(a);
                _mm256_storeu_si256((__m256i*)dst, a[12]);

                for (size_t col = A; col < bodySize; col += A)
                {
                    size_t pos = Simd::Min(col, size - A - 2 * step);
                    LoadBodySquare5x5<step>(y, pos, a);
                    PartialSort25(a);
                    _mm256_storeu_si256((__m256i*)(dst + pos), a[12]);
                }

                size_t col = size - A;
                LoadTailSquare5x5<step>(y, col, a);
                PartialSort25(a);
                _mm256_storeu_si256((__m256i*)(dst + col), a[12]);
            }
        }

        void MedianFilterSquare5x5(const uint8_t * src, size_t srcStride, size_t width, size_t height,
            size_t channelCount, uint8_t * dst, size_t dstStride)
        {
            assert(channelCount > 0 && channelCount <= 4);

            switch (channelCount)
            {
            case 1: MedianFilterSquare5x5<1>(src, srcStride, width, height, dst, dstStride); break;
            case 2: MedianFilterSquare5x5<2>(src, srcStride, width, height, dst, dstStride); break;
            case 3: MedianFilterSquare5x5<3>(src, srcStride, width, height, dst, dstStride); break;
            case 4: MedianFilterSquare5x5<4>(src, srcStride, width, height, dst, dstStride); break;
            }
        }
    }
#endif// SIMD_AVX2_ENABLE
}
