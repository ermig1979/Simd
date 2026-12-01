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
#include "Simd/SimdStore.h"

namespace Simd
{
#ifdef SIMD_AVX2_ENABLE
    namespace Avx2
    {
        // Shuffle masks selecting Bayer bytes from a 16-byte BGR chunk.
        // Three masks per pattern cover the three possible BGR-chunk offsets (mod 3).
        // Offset 0: chunk starts at B component (B0 G0 R0 B1 G1 R1 ...)
        // Offset 1: chunk starts at G component (G5 R5 B6 G6 R6 ...)
        // Offset 2: chunk starts at R component (R10 B11 G11 R11 ...)

        const __m128i K8_SHUFFLE_GR_0 = SIMD_MM_SETR_EPI8(0x1, 0x5, 0x7, 0xB, 0xD, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m128i K8_SHUFFLE_GR_1 = SIMD_MM_SETR_EPI8(-1, -1, -1, -1, -1, 0x1, 0x3, 0x7, 0x9, 0xD, 0xF, -1, -1, -1, -1, -1);
        const __m128i K8_SHUFFLE_GR_2 = SIMD_MM_SETR_EPI8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0x3, 0x5, 0x9, 0xB, 0xF);

        const __m128i K8_SHUFFLE_BG_0 = SIMD_MM_SETR_EPI8(0x0, 0x4, 0x6, 0xA, 0xC, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m128i K8_SHUFFLE_BG_1 = SIMD_MM_SETR_EPI8(-1, -1, -1, -1, -1, 0x0, 0x2, 0x6, 0x8, 0xC, 0xE, -1, -1, -1, -1, -1);
        const __m128i K8_SHUFFLE_BG_2 = SIMD_MM_SETR_EPI8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0x2, 0x4, 0x8, 0xA, 0xE);

        const __m128i K8_SHUFFLE_GB_0 = SIMD_MM_SETR_EPI8(0x1, 0x3, 0x7, 0x9, 0xD, 0xF, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m128i K8_SHUFFLE_GB_1 = SIMD_MM_SETR_EPI8(-1, -1, -1, -1, -1, -1, 0x3, 0x5, 0x9, 0xB, 0xF, -1, -1, -1, -1, -1);
        const __m128i K8_SHUFFLE_GB_2 = SIMD_MM_SETR_EPI8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0x1, 0x5, 0x7, 0xB, 0xD);

        const __m128i K8_SHUFFLE_RG_0 = SIMD_MM_SETR_EPI8(0x2, 0x4, 0x8, 0xA, 0xE, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m128i K8_SHUFFLE_RG_1 = SIMD_MM_SETR_EPI8(-1, -1, -1, -1, -1, 0x0, 0x4, 0x6, 0xA, 0xC, -1, -1, -1, -1, -1, -1);
        const __m128i K8_SHUFFLE_RG_2 = SIMD_MM_SETR_EPI8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0x0, 0x2, 0x6, 0x8, 0xC, 0xE);

        // Packs 32 Bayer bytes (one per pixel) into A * depth / 8 bytes of MIPI RAW.
        // Each 32-byte output chunk is built by gathering the needed pixel dwords for both
        // of its 16-byte halves (_mm256_permutevar8x32_epi32) and then placing bytes and
        // zero padding with an in-lane _mm256_shuffle_epi8. Every chunk is written with one
        // full-width store except the last, which may be 8, 16 or 24 bytes.
        template<int depth> struct MipiBayerPack
        {
            enum
            {
                Pixels = depth == SimdMipiRaw10 || depth == SimdMipiRaw14 ? 4 : 2,
                Bytes = Pixels * depth / 8,
                Total = A * depth / 8,
                Full = Total / A,
                Tail = Total % A,
                MaskCount = 2 * (Full + (Tail != 0)),
            };

            static constexpr int Pixel(int offset)
            {
                return offset >= Total ? -1
                    : depth == SimdMipiRaw20 ? (offset % Bytes == 0 || offset % Bytes == 2 ? offset / Bytes * Pixels + offset % Bytes / 2 : -1)
                    : (offset % Bytes < Pixels ? offset / Bytes * Pixels + offset % Bytes : -1);
            }

            static constexpr int FirstPixel(int offset, int end)
            {
                return offset == end ? -1 : Pixel(offset) >= 0 ? Pixel(offset) : FirstPixel(offset + 1, end);
            }

            static constexpr int Dword(int pixel)
            {
                return pixel < 0 ? 0 : pixel / 4 > 4 ? 4 : pixel / 4;
            }

            static constexpr int8_t ShuffleIndex(int offset, int dword)
            {
                return Pixel(offset) < 0 ? -1 : int8_t(Pixel(offset) - 4 * dword);
            }

            static constexpr bool FitsLane(int offset, int end, int dword)
            {
                return offset == end || ((Pixel(offset) < 0 || (ShuffleIndex(offset, dword) >= 0 && ShuffleIndex(offset, dword) < 16))
                    && FitsLane(offset + 1, end, dword));
            }

            template<int chunk> static SIMD_INLINE void LoadMasks(__m256i* masks)
            {
                constexpr int lo = chunk * A, hi = lo + 16;
                constexpr int d0 = Dword(FirstPixel(lo, hi)), d1 = Dword(FirstPixel(hi, hi + 16));
                static_assert(FitsLane(lo, hi, d0) && FitsLane(hi, hi + 16, d1), "MIPI Bayer shuffle must stay within each lane");

                // Use scalar constexpr data: AVX2 intrinsics are not constexpr.
                alignas(32) static constexpr int32_t permute[8] = { d0, d0 + 1, d0 + 2, d0 + 3, d1, d1 + 1, d1 + 2, d1 + 3 };
                alignas(32) static constexpr int8_t shuffle[32] = {
                    ShuffleIndex(lo + 0, d0), ShuffleIndex(lo + 1, d0), ShuffleIndex(lo + 2, d0), ShuffleIndex(lo + 3, d0),
                    ShuffleIndex(lo + 4, d0), ShuffleIndex(lo + 5, d0), ShuffleIndex(lo + 6, d0), ShuffleIndex(lo + 7, d0),
                    ShuffleIndex(lo + 8, d0), ShuffleIndex(lo + 9, d0), ShuffleIndex(lo + 10, d0), ShuffleIndex(lo + 11, d0),
                    ShuffleIndex(lo + 12, d0), ShuffleIndex(lo + 13, d0), ShuffleIndex(lo + 14, d0), ShuffleIndex(lo + 15, d0),
                    ShuffleIndex(hi + 0, d1), ShuffleIndex(hi + 1, d1), ShuffleIndex(hi + 2, d1), ShuffleIndex(hi + 3, d1),
                    ShuffleIndex(hi + 4, d1), ShuffleIndex(hi + 5, d1), ShuffleIndex(hi + 6, d1), ShuffleIndex(hi + 7, d1),
                    ShuffleIndex(hi + 8, d1), ShuffleIndex(hi + 9, d1), ShuffleIndex(hi + 10, d1), ShuffleIndex(hi + 11, d1),
                    ShuffleIndex(hi + 12, d1), ShuffleIndex(hi + 13, d1), ShuffleIndex(hi + 14, d1), ShuffleIndex(hi + 15, d1),
                };
                masks[2 * chunk + 0] = _mm256_load_si256((const __m256i*)permute);
                masks[2 * chunk + 1] = _mm256_load_si256((const __m256i*)shuffle);
            }

            static SIMD_INLINE void LoadMasks(__m256i* masks)
            {
                LoadMasks<0>(masks);
                if (Full == 2)
                    LoadMasks<1>(masks);
                if (Tail)
                    LoadMasks<Full>(masks);
            }

            static SIMD_INLINE __m256i Chunk(__m256i bayer, const __m256i* masks, int chunk)
            {
                return _mm256_shuffle_epi8(_mm256_permutevar8x32_epi32(bayer, masks[2 * chunk + 0]), masks[2 * chunk + 1]);
            }

            static SIMD_INLINE void Store(uint8_t* dst, __m256i bayer, const __m256i* masks)
            {
                for (int chunk = 0; chunk < Full; ++chunk)
                    _mm256_storeu_si256((__m256i*)(dst + chunk * A), Chunk(bayer, masks, chunk));
                if (Tail)
                {
                    const __m256i last = Chunk(bayer, masks, Full);
                    uint8_t* tail = dst + Full * A;
                    if (Tail >= 16)
                        _mm_storeu_si128((__m128i*)tail, _mm256_castsi256_si128(last));
                    else
                        _mm_storel_epi64((__m128i*)tail, _mm256_castsi256_si128(last));
                    if (Tail == 24)
                        _mm_storel_epi64((__m128i*)(tail + 16), _mm256_extracti128_si256(last, 1));
                }
            }
        };

        template<int depth, bool align> SIMD_INLINE void StoreBayer(uint8_t* dst, __m256i bayer, const __m256i* pack)
        {
            if (depth == 8)
                Store<align>((__m256i*)dst, bayer);
            else
                MipiBayerPack<depth>::Store(dst, bayer, pack);
        }

        // Process one row of 32 Bayer pixels from 96 bytes of BGR input.
        //
        // The algorithm rearranges the three 32-byte source registers so that both
        // 128-bit lanes within each rearranged register have the same BGR offset
        // (mod 3), then applies the same shuffle mask to both lanes simultaneously.
        //
        // The three source registers cover bytes [0..31], [32..63], [64..95]:
        //   bgr0 lane0 (bytes  0..15): offset 0  (starts with B)
        //   bgr0 lane1 (bytes 16..31): offset 1  (starts with G)
        //   bgr1 lane0 (bytes 32..47): offset 2  (starts with R)
        //   bgr1 lane1 (bytes 48..63): offset 0  (starts with B)
        //   bgr2 lane0 (bytes 64..79): offset 1  (starts with G)
        //   bgr2 lane1 (bytes 80..95): offset 2  (starts with R)
        //
        // We group by offset:
        //   vec0 = { bgr0 lane0, bgr1 lane1 }  (both offset 0)
        //   vec1 = { bgr0 lane1, bgr2 lane0 }  (both offset 1)
        //   vec2 = { bgr1 lane0, bgr2 lane1 }  (both offset 2)
        //
        // vec0 and vec2 keep each lane in place, so a cheap dword blend is enough;
        // only vec1 needs a cross-lane permute.
        //
        // Each vec_k produces non-zero values at specific output positions in both
        // the lower and upper output lanes, and the three results are OR'd together.
        template <int format, int row, bool align, int depth>
        SIMD_INLINE void BgrToBayer(const uint8_t* bgr, uint8_t* bayer, const __m256i shuffle[4][2][3], const __m256i* pack)
        {
            const __m256i bgr0 = Load<align>((__m256i*)bgr + 0);
            const __m256i bgr1 = Load<align>((__m256i*)bgr + 1);
            const __m256i bgr2 = Load<align>((__m256i*)bgr + 2);

            const __m256i vec0 = _mm256_blend_epi32(bgr0, bgr1, 0xF0);
            const __m256i vec1 = _mm256_permute2x128_si256(bgr0, bgr2, 0x21);
            const __m256i vec2 = _mm256_blend_epi32(bgr1, bgr2, 0xF0);

            const __m256i bayer0 = _mm256_shuffle_epi8(vec0, shuffle[format][row][0]);
            const __m256i bayer1 = _mm256_shuffle_epi8(vec1, shuffle[format][row][1]);
            const __m256i bayer2 = _mm256_shuffle_epi8(vec2, shuffle[format][row][2]);

            StoreBayer<depth, align>(bayer, _mm256_or_si256(_mm256_or_si256(bayer0, bayer1), bayer2), pack);
        }

        template <int format, bool align, int depth>
        void BgrToBayer(const uint8_t* bgr, size_t width, size_t height, size_t bgrStride, uint8_t* bayer, size_t bayerStride)
        {
            assert(width >= A);
            if (align)
                assert(Aligned(bgr) && Aligned(bgrStride) && (depth != 8 || (Aligned(bayer) && Aligned(bayerStride))));

            size_t alignedWidth = AlignLo(width, A);

            const __m256i shuffle[4][2][3] =
            {
                {
                    { _mm256_broadcastsi128_si256(K8_SHUFFLE_GR_0), _mm256_broadcastsi128_si256(K8_SHUFFLE_GR_1), _mm256_broadcastsi128_si256(K8_SHUFFLE_GR_2) },
                    { _mm256_broadcastsi128_si256(K8_SHUFFLE_BG_0), _mm256_broadcastsi128_si256(K8_SHUFFLE_BG_1), _mm256_broadcastsi128_si256(K8_SHUFFLE_BG_2) }
                },
                {
                    { _mm256_broadcastsi128_si256(K8_SHUFFLE_GB_0), _mm256_broadcastsi128_si256(K8_SHUFFLE_GB_1), _mm256_broadcastsi128_si256(K8_SHUFFLE_GB_2) },
                    { _mm256_broadcastsi128_si256(K8_SHUFFLE_RG_0), _mm256_broadcastsi128_si256(K8_SHUFFLE_RG_1), _mm256_broadcastsi128_si256(K8_SHUFFLE_RG_2) }
                },
                {
                    { _mm256_broadcastsi128_si256(K8_SHUFFLE_RG_0), _mm256_broadcastsi128_si256(K8_SHUFFLE_RG_1), _mm256_broadcastsi128_si256(K8_SHUFFLE_RG_2) },
                    { _mm256_broadcastsi128_si256(K8_SHUFFLE_GB_0), _mm256_broadcastsi128_si256(K8_SHUFFLE_GB_1), _mm256_broadcastsi128_si256(K8_SHUFFLE_GB_2) }
                },
                {
                    { _mm256_broadcastsi128_si256(K8_SHUFFLE_BG_0), _mm256_broadcastsi128_si256(K8_SHUFFLE_BG_1), _mm256_broadcastsi128_si256(K8_SHUFFLE_BG_2) },
                    { _mm256_broadcastsi128_si256(K8_SHUFFLE_GR_0), _mm256_broadcastsi128_si256(K8_SHUFFLE_GR_1), _mm256_broadcastsi128_si256(K8_SHUFFLE_GR_2) }
                }
            };

            __m256i pack[MipiBayerPack<depth>::MaskCount];
            if (depth != 8)
                MipiBayerPack<depth>::LoadMasks(pack);

            for (size_t row = 0; row < height; row += 2)
            {
                for (size_t col = 0, offset = 0; col < alignedWidth; col += A, offset += 3 * A)
                    BgrToBayer<format, 0, align, depth>(bgr + offset, bayer + col * depth / 8, shuffle, pack);
                if (alignedWidth != width)
                    BgrToBayer<format, 0, false, depth>(bgr + 3 * (width - A), bayer + (width - A) * depth / 8, shuffle, pack);
                bgr += bgrStride;
                bayer += bayerStride;

                for (size_t col = 0, offset = 0; col < alignedWidth; col += A, offset += 3 * A)
                    BgrToBayer<format, 1, align, depth>(bgr + offset, bayer + col * depth / 8, shuffle, pack);
                if (alignedWidth != width)
                    BgrToBayer<format, 1, false, depth>(bgr + 3 * (width - A), bayer + (width - A) * depth / 8, shuffle, pack);
                bgr += bgrStride;
                bayer += bayerStride;
            }
        }

        template<bool align, int depth = 8>
        void BgrToBayer(const uint8_t* bgr, size_t width, size_t height, size_t bgrStride, uint8_t* bayer, size_t bayerStride, SimdPixelFormatType bayerFormat)
        {
            assert((width % 2 == 0) && (height % 2 == 0));

            switch (bayerFormat)
            {
            case SimdPixelFormatBayerGrbg:
                BgrToBayer<0, align, depth>(bgr, width, height, bgrStride, bayer, bayerStride);
                break;
            case SimdPixelFormatBayerGbrg:
                BgrToBayer<1, align, depth>(bgr, width, height, bgrStride, bayer, bayerStride);
                break;
            case SimdPixelFormatBayerRggb:
                BgrToBayer<2, align, depth>(bgr, width, height, bgrStride, bayer, bayerStride);
                break;
            case SimdPixelFormatBayerBggr:
                BgrToBayer<3, align, depth>(bgr, width, height, bgrStride, bayer, bayerStride);
                break;
            default:
                assert(0);
            }
        }

        void BgrToBayer(const uint8_t* bgr, size_t width, size_t height, size_t bgrStride, uint8_t* bayer, size_t bayerStride, SimdPixelFormatType bayerFormat)
        {
            if (Aligned(bgr) && Aligned(bgrStride) && Aligned(bayer) && Aligned(bayerStride))
                BgrToBayer<true>(bgr, width, height, bgrStride, bayer, bayerStride, bayerFormat);
            else
                BgrToBayer<false>(bgr, width, height, bgrStride, bayer, bayerStride, bayerFormat);
        }

        template<int depth> void BgrToMipiBayer(const uint8_t* bgr, size_t width, size_t height, size_t bgrStride, uint8_t* bayer, SimdPixelFormatType bayerFormat)
        {
            typedef MipiBayerPack<depth> Pack;
            assert(width % Pack::Pixels == 0);
            const size_t bayerStride = width / Pack::Pixels * Pack::Bytes;
            if (Aligned(bgr) && Aligned(bgrStride))
                BgrToBayer<true, depth>(bgr, width, height, bgrStride, bayer, bayerStride, bayerFormat);
            else
                BgrToBayer<false, depth>(bgr, width, height, bgrStride, bayer, bayerStride, bayerFormat);
        }

        void BgrToMipiBayer(const uint8_t* bgr, size_t width, size_t height, size_t bgrStride, uint8_t* bayer, SimdPixelFormatType bayerFormat, SimdMipiRawDepth depth)
        {
            switch (depth)
            {
            case SimdMipiRaw10: return BgrToMipiBayer<SimdMipiRaw10>(bgr, width, height, bgrStride, bayer, bayerFormat);
            case SimdMipiRaw12: return BgrToMipiBayer<SimdMipiRaw12>(bgr, width, height, bgrStride, bayer, bayerFormat);
            case SimdMipiRaw14: return BgrToMipiBayer<SimdMipiRaw14>(bgr, width, height, bgrStride, bayer, bayerFormat);
            case SimdMipiRaw20: return BgrToMipiBayer<SimdMipiRaw20>(bgr, width, height, bgrStride, bayer, bayerFormat);
            default: assert(0);
            }
        }
    }
#endif// SIMD_AVX2_ENABLE
}
