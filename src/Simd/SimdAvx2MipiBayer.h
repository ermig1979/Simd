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
#ifndef __SimdAvx2MipiBayer_h__
#define __SimdAvx2MipiBayer_h__

#include "Simd/SimdStore.h"

#ifdef SIMD_AVX2_ENABLE
namespace Simd
{
    namespace Avx2
    {
        // Gather the needed pixel dwords into each 128-bit lane, then place samples
        // and zero padding with a lane-local byte shuffle.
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
    }
}
#endif
#endif
