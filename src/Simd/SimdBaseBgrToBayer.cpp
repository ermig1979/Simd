/*
* Simd Library (http://ermig1979.github.io/Simd).
*
* Copyright (c) 2011-2017 Yermalayeu Ihar.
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
#include "Simd/SimdDefs.h"

namespace Simd
{
    namespace Base
    {
        template <SimdPixelFormatType bayerFormat, size_t pixelSize = 3>
        SIMD_INLINE void BgrToBayer(const uint8_t * bgr0, const uint8_t * bgr1, uint8_t * bayer0, uint8_t * bayer1)
        {
            const bool greenFirst = bayerFormat == SimdPixelFormatBayerGrbg || bayerFormat == SimdPixelFormatBayerGbrg;
            const size_t first = bayerFormat == SimdPixelFormatBayerGrbg || bayerFormat == SimdPixelFormatBayerRggb ? 2 : 0;
            const size_t second = 2 - first;
            bayer0[0] = bgr0[greenFirst ? 1 : first];
            bayer0[1] = bgr0[pixelSize + (greenFirst ? first : 1)];
            bayer1[0] = bgr1[greenFirst ? second : 1];
            bayer1[1] = bgr1[pixelSize + (greenFirst ? 1 : second)];
        }

        template <SimdPixelFormatType bayerFormat> SIMD_INLINE void BgrToBayer(const uint8_t * bgr, size_t bgrStride, uint8_t * bayer, size_t bayerStride)
        {
            BgrToBayer<bayerFormat>(bgr, bgr + bgrStride, bayer, bayer + bayerStride);
        }

        template <SimdPixelFormatType bayerFormat> void BgrToBayer(const uint8_t * bgr, size_t width, size_t height, size_t bgrStride, uint8_t * bayer, size_t bayerStride)
        {
            for (size_t row = 0; row < height; row += 2)
            {
                for (size_t col = 0, offset = 0; col < width; col += 2, offset += 6)
                    BgrToBayer<bayerFormat>(bgr + offset, bgrStride, bayer + col, bayerStride);
                bgr += 2 * bgrStride;
                bayer += 2 * bayerStride;
            }
        }

        void BgrToBayer(const uint8_t * bgr, size_t width, size_t height, size_t bgrStride, uint8_t * bayer, size_t bayerStride, SimdPixelFormatType bayerFormat)
        {
            assert((width % 2 == 0) && (height % 2 == 0));

            switch (bayerFormat)
            {
            case SimdPixelFormatBayerGrbg:
                BgrToBayer<SimdPixelFormatBayerGrbg>(bgr, width, height, bgrStride, bayer, bayerStride);
                break;
            case SimdPixelFormatBayerGbrg:
                BgrToBayer<SimdPixelFormatBayerGbrg>(bgr, width, height, bgrStride, bayer, bayerStride);
                break;
            case SimdPixelFormatBayerRggb:
                BgrToBayer<SimdPixelFormatBayerRggb>(bgr, width, height, bgrStride, bayer, bayerStride);
                break;
            case SimdPixelFormatBayerBggr:
                BgrToBayer<SimdPixelFormatBayerBggr>(bgr, width, height, bgrStride, bayer, bayerStride);
                break;
            default:
                assert(0);
            }
        }

        template <size_t pixelSize, SimdMipiRawDepth depth, SimdPixelFormatType bayerFormat>
        void BgrToMipiBayer(const uint8_t * bgr, size_t width, size_t height, size_t bgrStride, uint8_t * bayer)
        {
            const size_t groupPixels = depth == SimdMipiRaw10 || depth == SimdMipiRaw14 ? 4 : 2;
            const size_t groupBytes = groupPixels * depth / 8;
            const size_t groups = width / groupPixels;
            const size_t bayerStride = groups * groupBytes;
            assert((width % groupPixels == 0) && (height % 2 == 0));
            for (size_t row = 0; row < height; row += 2)
            {
                const uint8_t * src0 = bgr + row * bgrStride;
                const uint8_t * src1 = src0 + bgrStride;
                uint8_t * dst0 = bayer + row * bayerStride;
                uint8_t * dst1 = dst0 + bayerStride;
                for (size_t group = 0; group < groups; ++group)
                {
                    for (size_t pixel = 0; pixel < groupPixels; pixel += 2)
                        BgrToBayer<bayerFormat, pixelSize>(src0 + pixelSize * pixel, src1 + pixelSize * pixel, dst0 + pixel, dst1 + pixel);
                    for (size_t byte = groupPixels; byte < groupBytes; ++byte)
                        dst0[byte] = dst1[byte] = 0;
                    if (depth == SimdMipiRaw20)
                    {
                        dst0[2] = dst0[1];
                        dst1[2] = dst1[1];
                        dst0[1] = dst1[1] = 0;
                    }
                    src0 += pixelSize * groupPixels;
                    src1 += pixelSize * groupPixels;
                    dst0 += groupBytes;
                    dst1 += groupBytes;
                }
            }
        }

        template <size_t pixelSize, SimdMipiRawDepth depth>
        void BgrToMipiBayer(const uint8_t * bgr, size_t width, size_t height, size_t bgrStride, uint8_t * bayer, SimdPixelFormatType bayerFormat)
        {
            switch (bayerFormat)
            {
            case SimdPixelFormatBayerGrbg:
                return BgrToMipiBayer<pixelSize, depth, SimdPixelFormatBayerGrbg>(bgr, width, height, bgrStride, bayer);
            case SimdPixelFormatBayerGbrg:
                return BgrToMipiBayer<pixelSize, depth, SimdPixelFormatBayerGbrg>(bgr, width, height, bgrStride, bayer);
            case SimdPixelFormatBayerRggb:
                return BgrToMipiBayer<pixelSize, depth, SimdPixelFormatBayerRggb>(bgr, width, height, bgrStride, bayer);
            case SimdPixelFormatBayerBggr:
                return BgrToMipiBayer<pixelSize, depth, SimdPixelFormatBayerBggr>(bgr, width, height, bgrStride, bayer);
            default:
                assert(0);
            }
        }

        template <size_t pixelSize>
        void BgrToMipiBayer(const uint8_t * bgr, size_t width, size_t height, size_t bgrStride, uint8_t * bayer, SimdPixelFormatType bayerFormat, SimdMipiRawDepth depth)
        {
            switch (depth)
            {
            case SimdMipiRaw10: return BgrToMipiBayer<pixelSize, SimdMipiRaw10>(bgr, width, height, bgrStride, bayer, bayerFormat);
            case SimdMipiRaw12: return BgrToMipiBayer<pixelSize, SimdMipiRaw12>(bgr, width, height, bgrStride, bayer, bayerFormat);
            case SimdMipiRaw14: return BgrToMipiBayer<pixelSize, SimdMipiRaw14>(bgr, width, height, bgrStride, bayer, bayerFormat);
            case SimdMipiRaw20: return BgrToMipiBayer<pixelSize, SimdMipiRaw20>(bgr, width, height, bgrStride, bayer, bayerFormat);
            default:
                assert(0);
            }
        }

        void BgrToMipiBayer(const uint8_t * bgr, size_t width, size_t height, size_t bgrStride, uint8_t * bayer, SimdPixelFormatType bayerFormat, SimdMipiRawDepth depth)
        {
            BgrToMipiBayer<3>(bgr, width, height, bgrStride, bayer, bayerFormat, depth);
        }

        void BgraToMipiBayer(const uint8_t * bgra, size_t width, size_t height, size_t bgraStride, uint8_t * bayer, SimdPixelFormatType bayerFormat, SimdMipiRawDepth depth)
        {
            BgrToMipiBayer<4>(bgra, width, height, bgraStride, bayer, bayerFormat, depth);
        }
    }
}
