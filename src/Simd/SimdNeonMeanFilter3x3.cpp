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
#include "Simd/SimdMemory.h"
#include "Simd/SimdLoadBlock.h"
#include "Simd/SimdStore.h"
#include "Simd/SimdArray.h"

namespace Simd
{
#ifdef SIMD_NEON_ENABLE    
    namespace Neon
    {
        template<int part> SIMD_INLINE uint16x8_t SumCol(uint8x16_t a[3])
        {
            return vaddw_u8(vaddl_u8(Half<part>(a[0]), Half<part>(a[1])), Half<part>(a[2]));
        }

        template<bool align> SIMD_INLINE void SumCol(uint8x16_t a[3], uint16_t * b)
        {
            Store<align>(b + 0, SumCol<0>(a));
            Store<align>(b + HA, SumCol<1>(a));
        }

        const uint16x4_t K16_DIVISION_BY_9_FACTOR = SIMD_VEC_SET1_PI16(Base::DIVISION_BY_9_FACTOR);

        SIMD_INLINE uint16x8_t DivBy9(uint16x8_t value)
        {
            uint32x4_t lo = vshrq_n_u32(vmull_u16(Half<0>(value), K16_DIVISION_BY_9_FACTOR), Base::DIVISION_BY_9_SHIFT);
            uint32x4_t hi = vshrq_n_u32(vmull_u16(Half<1>(value), K16_DIVISION_BY_9_FACTOR), Base::DIVISION_BY_9_SHIFT);
            return PackU32(lo, hi);
        }

        template<bool align> SIMD_INLINE uint16x8_t AverageRow16(const uint16_t * src0, const uint16_t * src1, const uint16_t * src2, size_t offset)
        {
            return DivBy9(vaddq_u16(vaddq_u16(K16_0005, Load<align>(src0 + offset)),
                vaddq_u16(Load<align>(src1 + offset), Load<align>(src2 + offset))));
        }

        template<bool align> SIMD_INLINE uint8x16_t AverageRow(const uint16_t * src0, const uint16_t * src1, const uint16_t * src2, size_t offset)
        {
            return PackU16(AverageRow16<align>(src0, src1, src2, offset), AverageRow16<align>(src0, src1, src2, offset + HA));
        }

        template <bool align, size_t step> void MeanFilter3x3(
            const uint8_t * src, size_t srcStride, size_t width, size_t height, uint8_t * dst, size_t dstStride)
        {
            assert(step*(width - 1) >= A);
            if (align)
                assert(Aligned(src) && Aligned(srcStride) && Aligned(step*width) && Aligned(dst) && Aligned(dstStride));

            uint8x16_t a[3];

            size_t size = step*width;
            size_t bodySize = Simd::AlignHi(size, A) - A;

            const size_t bufferWidth = Simd::AlignHi(size, A);
            Array16u buffer(3 * bufferWidth);
            uint16_t * src0 = buffer.data;
            uint16_t * src1 = src0 + bufferWidth;
            uint16_t * src2 = src1 + bufferWidth;

            LoadNose3<align, step>(src + 0, a);
            SumCol<true>(a, src0 + 0);
            for (size_t col = A; col < bodySize; col += A)
            {
                size_t pos = col + A + step > size ? size - A - step : col;
                LoadBody3<align, step>(src + pos, a);
                SumCol<false>(a, src0 + pos);
            }
            LoadTail3<align, step>(src + size - A, a);
            SumCol<align>(a, src0 + size - A);

            memcpy(src1, src0, sizeof(uint16_t)*size);

            for (size_t row = 0; row < height; ++row, dst += dstStride)
            {
                const uint8_t * s2 = src + srcStride*(row + 1);
                if (row + 2 >= height)
                    s2 = src + srcStride*(height - 1);

                LoadNose3<align, step>(s2 + 0, a);
                SumCol<true>(a, src2 + 0);
                for (size_t col = A; col < bodySize; col += A)
                {
                    size_t pos = col + A + step > size ? size - A - step : col;
                    LoadBody3<align, step>(s2 + pos, a);
                    SumCol<false>(a, src2 + pos);
                }
                LoadTail3<align, step>(s2 + size - A, a);
                SumCol<align>(a, src2 + size - A);

                for (size_t col = 0; col < bodySize; col += A)
                {
                    size_t pos = col > step && size > A + step && col + A + step > size ? size - A - step : col;
                    Store<false>(dst + pos, AverageRow<false>(src0, src1, src2, pos));
                }
                Store<align>(dst + size - A, AverageRow<align>(src0, src1, src2, size - A));

                Swap(src0, src2);
                Swap(src0, src1);
            }
        }

        template <bool align> void MeanFilter3x3(const uint8_t * src, size_t srcStride, size_t width, size_t height,
            size_t channelCount, uint8_t * dst, size_t dstStride)
        {
            assert(channelCount > 0 && channelCount <= 4);

            switch (channelCount)
            {
            case 1: MeanFilter3x3<align, 1>(src, srcStride, width, height, dst, dstStride); break;
            case 2: MeanFilter3x3<align, 2>(src, srcStride, width, height, dst, dstStride); break;
            case 3: MeanFilter3x3<align, 3>(src, srcStride, width, height, dst, dstStride); break;
            case 4: MeanFilter3x3<align, 4>(src, srcStride, width, height, dst, dstStride); break;
            }
        }

        void MeanFilter3x3(const uint8_t * src, size_t srcStride, size_t width, size_t height,
            size_t channelCount, uint8_t * dst, size_t dstStride)
        {
            if (Aligned(src) && Aligned(srcStride) && Aligned(channelCount*width) && Aligned(dst) && Aligned(dstStride))
                MeanFilter3x3<true>(src, srcStride, width, height, channelCount, dst, dstStride);
            else
                MeanFilter3x3<false>(src, srcStride, width, height, channelCount, dst, dstStride);
        }
    }
#endif// SIMD_NEON_ENABLE
}
