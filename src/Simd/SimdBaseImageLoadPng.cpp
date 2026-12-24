/*
* Simd Library (http://ermig1979.github.io/Simd).
*
* Copyright (c) 2011-2026 Yermalayeu Ihar,
*               2022-2022 Fabien Spindler,
*               2025-2025 Ger Hobbelt.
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
#include "Simd/SimdImageLoadPng.h"
#include "Simd/SimdImageSavePng.h"
#include "Simd/SimdArray.h"
#include "Simd/SimdCpu.h"
#include "Simd/SimdBase.h"
#include "Simd/SimdConversion.h"

namespace Simd
{
    namespace Base
    {
        namespace Zlib
        {
            const size_t ZFAST_BITS = 9;
            const size_t ZFAST_SIZE = 1 << ZFAST_BITS;
            const size_t ZFAST_MASK = ZFAST_SIZE - 1;

            enum CodeType { CodeLengths, Literals, Distances };
            const uint32_t PairFlag = 1 << 24;
            const uint32_t MatchFlag = 1 << 25;

            // Bits 0..3 store the code length, 4..7 the extra bit count, 8..23 the value.
            static uint32_t PackCode(CodeType type, int symbol, int length)
            {
                static const int zlengthBase[31] = { 3,4,5,6,7,8,9,10,11,13, 15,17,19,23,27,31,35,43,51,59, 67,83,99,115,131,163,195,227,258,0,0 };
                static const int zlengthExtra[31] = { 0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0,0,0 };
                static const int zdistBase[32] = { 1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193, 257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577,0,0 };
                static const int zdistExtra[32] = { 0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13 };

                if (type == Distances)
                    return (zdistBase[symbol] << 8) | (zdistExtra[symbol] << 4) | length;
                if (type == Literals && symbol > 256)
                    return MatchFlag | (zlengthBase[symbol - 257] << 8) | (zlengthExtra[symbol - 257] << 4) | length;
                return (symbol << 8) | length;
            }

            struct Zhuffman
            {
                uint32_t fast[ZFAST_SIZE];
                uint16_t firstCode[16];
                int maxCode[17];
                uint16_t firstSymbol[16];
                uint8_t  size[288];
                uint32_t value[288];

                bool Build(const uint8_t* sizelist, int num, CodeType type)
                {
                    int i, k = 0;
                    int code, nextCode[16], sizes[17];

                    memset(sizes, 0, sizeof(sizes));
                    memset(fast, 0, sizeof(fast));
                    for (i = 0; i < num; ++i)
                        ++sizes[sizelist[i]];
                    sizes[0] = 0;
                    for (i = 1; i < 16; ++i)
                        if (sizes[i] > (1 << i))
                            return static_cast<bool>(CorruptPngError("bad sizes"));
                    code = 0;
                    for (i = 1; i < 16; ++i)
                    {
                        nextCode[i] = code;
                        firstCode[i] = (uint16_t)code;
                        firstSymbol[i] = (uint16_t)k;
                        code = (code + sizes[i]);
                        if (sizes[i] && code - 1 >= (1 << i))
                            return static_cast<bool>(CorruptPngError("bad codelengths"));
                        maxCode[i] = code << (16 - i);
                        code <<= 1;
                        k += sizes[i];
                    }
                    maxCode[16] = 0x10000;
                    for (i = 0; i < num; ++i)
                    {
                        int s = sizelist[i];
                        if (s)
                        {
                            int c = nextCode[s] - firstCode[s] + firstSymbol[s];
                            uint32_t fastv = PackCode(type, i, s);
                            size[c] = (uint8_t)s;
                            value[c] = fastv;
                            if (s <= (int)ZFAST_BITS)
                            {
                                int j = ZlibBitRev(nextCode[s], s);
                                while (j < (1 << ZFAST_BITS))
                                {
                                    fast[j] = fastv;
                                    j += (1 << s);
                                }
                            }
                            ++nextCode[s];
                        }
                    }
                    // Two codes can fit in nine bits only if at least one uses four bits or fewer.
                    // Descend so the suffix lookup still refers to a single symbol.
                    if (type == Literals && firstSymbol[5])
                    {
                        for (size_t j = ZFAST_SIZE; j-- > 0;)
                        {
                            uint32_t a = fast[j];
                            if (!a || a >= (256 << 8))
                                continue;
                            uint32_t b = fast[j >> (a & 15)];
                            if (b && b < (256 << 8) && (a & 15) + (b & 15) <= ZFAST_BITS)
                                fast[j] = (a & 0xFF00) | ((b & 0xFF00) << 8) | PairFlag | ((a & 15) + (b & 15));
                        }
                    }
                    return 1;
                }
            };

            static SIMD_INLINE int BitRev16(int n)
            {
                n = ((n & 0xAAAA) >> 1) | ((n & 0x5555) << 1);
                n = ((n & 0xCCCC) >> 2) | ((n & 0x3333) << 2);
                n = ((n & 0xF0F0) >> 4) | ((n & 0x0F0F) << 4);
                n = ((n & 0xFF00) >> 8) | ((n & 0x00FF) << 8);
                return n;
            }

            struct ZBits
            {
                const uint8_t* src;
                const uint8_t* end;
                size_t bits, count;

                ZBits(const InputMemoryStream& is)
                    : src(is.Current()), end(is.Data() + is.Size()), bits(0), count(0)
                {
                }

                // Called with fewer than 16 bits. Keep the final partial word within the input.
                SIMD_INLINE void Fill()
                {
#if !defined(SIMD_BIG_ENDIAN)
                    if (sizeof(size_t) == 8 && end - src >= 4)
                    {
                        uint32_t word;
                        memcpy(&word, src, 4);
                        bits |= size_t(word) << count;
                        src += 4;
                        count += 32;
                        return;
                    }
#endif
                    while (count < 16 && src < end)
                    {
                        bits |= size_t(*src++) << count;
                        count += 8;
                    }
                }

                SIMD_INLINE int Read(size_t n)
                {
                    if (count < n)
                    {
                        Fill();
                        if (count < n)
                            return -1;
                    }
                    int value = int(bits & ((size_t(1) << n) - 1));
                    bits >>= n;
                    count -= n;
                    return value;
                }

                SIMD_INLINE int Decode(const Zhuffman& z)
                {
                    if (count < 15)
                        Fill();
                    int entry = z.fast[bits & ZFAST_MASK];
                    size_t length = entry & 15;
                    if (!entry)
                    {
                        int k = BitRev16((int)bits);
                        for (length = ZFAST_BITS + 1; k >= z.maxCode[length]; ++length);
                        if (length >= 16)
                            return -1;
                        int index = (k >> (16 - length)) - z.firstCode[length] + z.firstSymbol[length];
                        if (index < 0 || index >= (int)sizeof(z.size) || z.size[index] != length)
                            return -1;
                        entry = z.value[index];
                    }
                    if (count < length)
                        return -1;
                    bits >>= length;
                    count -= length;
                    return entry;
                }
            };

            static int ParseHuffmanBlock(ZBits& is, const Zhuffman& zLength, const Zhuffman& zDistance, OutputMemoryStream& os, size_t limit)
            {
                SIMD_PERF_FUNC();

                uint8_t* beg = os.Data(), * dst = os.Current(), * end = beg + limit;
                for (;;)
                {
#if !defined(SIMD_BIG_ENDIAN)
                    if (sizeof(size_t) == 8 && is.count < 48 && is.end - is.src >= 8)
                    {
                        uint64_t word;
                        memcpy(&word, is.src, 8);
                        is.bits |= size_t(word) << is.count;
                        // Consume whole bytes only. The next refill overlaps the high partial byte.
                        is.src += 7 - is.count / 8;
                        is.count |= 56;
                    }
#endif
                    int entry = is.Decode(zLength);
                    if (entry < 0)
                        return CorruptPngError("bad huffman code");
                    if (entry < (256 << 8))
                    {
                        if (dst == end)
                            return CorruptPngError("too many pixels");
                        *dst++ = uint8_t(entry >> 8);
                    }
                    else if (entry & PairFlag)
                    {
                        if (end - dst < 2)
                            return CorruptPngError("too many pixels");
                        *dst++ = uint8_t(entry >> 8);
                        *dst++ = uint8_t(entry >> 16);
                    }
                    else if (!(entry & MatchFlag))
                    {
                        os.Seek(dst - beg);
                        return 1;
                    }
                    else
                    {
                        int extra = is.Read((entry >> 4) & 15);
                        int len = (entry >> 8) & 65535;
                        if (!len || extra < 0)
                            return CorruptPngError("bad length");
                        len += extra;
                        entry = is.Decode(zDistance);
                        if (entry < 256)
                            return CorruptPngError("bad distance");
                        extra = is.Read((entry >> 4) & 15);
                        if (extra < 0)
                            return CorruptPngError("bad distance");
                        int dist = (entry >> 8) + extra;
                        if (dst - beg < dist)
                            return CorruptPngError("bad dist");
                        if (end - dst < len)
                            return CorruptPngError("too many pixels");
                        if (dist == 1)
                            memset(dst, dst[-1], len);
                        else if (len < 16)
                        {
                            while (len--)
                            {
                                *dst = dst[-dist];
                                ++dst;
                            }
                            continue;
                        }
                        else if (dist >= len)
                            memcpy(dst, dst - dist, len);
                        else if (dist == 3 || dist == 6)
                        {
                            // Repeat four RGB8 or two RGB16 pixels without a load from the preceding store.
                            uint8_t pattern[12];
                            if (dist == 3)
                            {
                                memcpy(pattern, dst - 3, 3);
                                memcpy(pattern + 3, pattern, 3);
                            }
                            else
                                memcpy(pattern, dst - 6, 6);
                            memcpy(pattern + 6, pattern, 6);
                            while (len >= 12)
                            {
                                memcpy(dst, pattern, 12);
                                dst += 12;
                                len -= 12;
                            }
                            memcpy(dst, pattern, len);
                        }
                        else
                        {
                            // Extend the repeating pattern until a full block can be copied without overlap.
                            int step = dist;
                            while (step < 16 && step < len)
                            {
                                memcpy(dst, dst - step, step);
                                dst += step;
                                len -= step;
                                step *= 2;
                            }
                            while (len >= 16)
                            {
                                memcpy(dst, dst - step, 16);
                                dst += 16;
                                len -= 16;
                            }
                            memcpy(dst, dst - step, len);
                        }
                        dst += len;
                    }
                }
            }

            static int ComputeHuffmanCodes(ZBits& is, Zhuffman& zLength, Zhuffman& zDistance)
            {
                SIMD_PERF_FUNC();
                static const uint8_t length_dezigzag[19] = { 16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15 };
                Zhuffman z_codelength;
                uint8_t lencodes[286 + 32];
                uint8_t codelength_sizes[19];
                int i, n;

                int hlit = is.Read(5) + 257;
                int hdist = is.Read(5) + 1;
                int hclen = is.Read(4) + 4;
                if (hlit < 257 || hlit > 286 || hdist < 1 || hclen < 4)
                    return CorruptPngError("bad huffman header");
                int ntot = hlit + hdist;

                memset(codelength_sizes, 0, sizeof(codelength_sizes));
                for (i = 0; i < hclen; ++i)
                {
                    int s = is.Read(3);
                    if (s < 0)
                        return CorruptPngError("missing code length");
                    codelength_sizes[length_dezigzag[i]] = (uint8_t)s;
                }
                if (!z_codelength.Build(codelength_sizes, 19, CodeLengths))
                    return 0;
                n = 0;
                while (n < ntot)
                {
                    int entry = is.Decode(z_codelength);
                    if (entry < 0)
                        return CorruptPngError("bad codelengths");
                    int c = entry >> 8;
                    if (c < 16)
                        lencodes[n++] = (uint8_t)c;
                    else
                    {
                        uint8_t fill = 0;
                        int repeat = is.Read(c == 16 ? 2 : c == 17 ? 3 : 7);
                        if (repeat < 0 || (c == 16 && n == 0))
                            return CorruptPngError("bad codelengths");
                        if (c == 16)
                            fill = lencodes[n - 1];
                        c = repeat + (c == 18 ? 11 : 3);
                        if (ntot - n < c)
                            return CorruptPngError("bad codelengths");
                        memset(lencodes + n, fill, c);
                        n += c;
                    }
                }
                if (n != ntot || !lencodes[256])
                    return CorruptPngError("bad codelengths");
                if (!zLength.Build(lencodes, hlit, Literals))
                    return 0;
                if (!zDistance.Build(lencodes + hlit, hdist, Distances))
                    return 0;
                return 1;
            }

            static int ParseUncompressedBlock(InputMemoryStream& is, OutputMemoryStream& os, size_t limit)
            {
                uint16_t len, nlen;
                if (!is.Read16u(len) || !is.Read16u(nlen) || nlen != (len ^ 0xffff))
                    return CorruptPngError("zlib corrupt");
                if (len > limit - os.Pos() || !os.Write(is, len))
                    return CorruptPngError("read past buffer");
                return 1;
            }

            static int ParseHeader(InputMemoryStream& is)
            {
                uint8_t cmf, flg;
                if (!(is.Read8u(cmf) && is.Read8u(flg)))
                    return CorruptPngError("bad zlib header");
                if ((int(cmf) * 256 + flg) % 31 != 0)
                    return CorruptPngError("bad zlib header");
                if (flg & 32)
                    return CorruptPngError("no preset dict");
                if ((cmf & 15) != 8)
                    return CorruptPngError("bad compression");
                return 1;
            }

            bool Decode(InputMemoryStream& is, OutputMemoryStream& os, bool parseHeader, size_t limit)
            {
                SIMD_PERF_FUNC();
                static const uint8_t ZdefaultLength[288] = {
                   8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8, 8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,
                   8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8, 8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,
                   8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8, 8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,
                   8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8, 8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,
                   8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8, 9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,
                   9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9, 9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,
                   9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9, 9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,
                   9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9, 9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,
                   7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7, 7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8
                };
                static const uint8_t ZdefaultDistance[32] = {
                   5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5
                };

                Zhuffman zLength, zDistance;
                int final, type;
                if (parseHeader)
                {
                    if (!ParseHeader(is))
                        return false;
                }
                ZBits input(is);
                do
                {
                    int header = input.Read(3);
                    if (header < 0)
                        return false;
                    final = header & 1;
                    type = header >> 1;
                    if (type == 0)
                    {
                        // Return prefetched whole bytes and discard padding to the next byte boundary.
                        is.Seek(input.src - is.Data() - input.count / 8);
                        if (!ParseUncompressedBlock(is, os, limit))
                            return false;
                        input = ZBits(is);
                    }
                    else if (type == 1)
                    {
                        struct FixedCodes
                        {
                            Zhuffman length, distance;

                            FixedCodes()
                            {
                                length.Build(ZdefaultLength, 288, Literals);
                                distance.Build(ZdefaultDistance, 32, Distances);
                            }
                        };
                        static const FixedCodes fixed;
                        if (!ParseHuffmanBlock(input, fixed.length, fixed.distance, os, limit))
                            return false;
                    }
                    else if (type == 2)
                    {
                        if (!ComputeHuffmanCodes(input, zLength, zDistance))
                            return false;
                        if (!ParseHuffmanBlock(input, zLength, zDistance, os, limit))
                            return false;
                    }
                    else
                        return false;
                } while (!final);
                return os.Size() == limit;
            }
        }

        //-------------------------------------------------------------------------------------------------

        static const uint8_t DepthScaleTable[9] = { 0, 0xff, 0x55, 0, 0x11, 0,0,0, 0x01 };

        static void DecodeLine0(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            SIMD_PERF_FUNC();

            if (srcN == dstN)
                memcpy(dst, curr, width * srcN);
            else
            {
                for (int x = 0; x < width; ++x)
                {
                    int i = 0;
                    for (; i < srcN; ++i)
                        dst[i] = curr[i];
                    for (; i < dstN; ++i)
                        dst[i] = 0xFF;
                    curr += srcN;
                    dst += dstN;
                }
            }
        }

        static void DecodeLine1(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            SIMD_PERF_FUNC();

            if (srcN == dstN)
            {
                for (int i = 0; i < srcN; ++i)
                    dst[i] = curr[i];
                for (int i = srcN, n = srcN * width; i < n; ++i)
                    dst[i] = curr[i] + dst[i - dstN];
            }
            else
            {
                int i = 0;
                for (; i < srcN; ++i)
                    dst[i] = curr[i];
                for (; i < dstN; ++i)
                    dst[i] = 0xFF;
                curr += srcN;
                dst += dstN;
                for (int x = 1; x < width; ++x)
                {
                    int i = 0;
                    for (; i < srcN; ++i)
                        dst[i] = curr[i] + dst[i - dstN];
                    for (; i < dstN; ++i)
                        dst[i] = 0xFF;
                    curr += srcN;
                    dst += dstN;
                }
            }
        }

        static void DecodeLine2(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            SIMD_PERF_FUNC();

            if (srcN == dstN)
            {
                for (int i = 0, n = srcN * width; i < n; ++i)
                    dst[i] = curr[i] + prev[i];
            }
            else
            {
                for (int x = 0; x < width; ++x)
                {
                    int i = 0;
                    for (; i < srcN; ++i)
                        dst[i] = curr[i] + prev[i];
                    for (; i < dstN; ++i)
                        dst[i] = 0xFF;
                    curr += srcN;
                    prev += dstN;
                    dst += dstN;
                }
            }
        }

        template<int srcN, int dstN> static void DecodeAverage(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            uint8_t left[srcN] = { 0 };
            for (int x = 0; x < width; ++x)
            {
                for (int i = 0; i < srcN; ++i)
                    dst[i] = left[i] = uint8_t(curr[i] + ((left[i] + prev[i]) >> 1));
                if (srcN < dstN)
                    dst[srcN] = 0xFF;
                curr += srcN;
                prev += dstN;
                dst += dstN;
            }
        }

        static void DecodeLine3(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            SIMD_PERF_FUNC();

            if (srcN == 1 && dstN == 1)
                DecodeAvg1<true>(curr, prev, width, dst);
            else if (srcN == 3 && dstN == 3)
                DecodeAverage<3, 3>(curr, prev, width, dst);
            else if (srcN == 3 && dstN == 4)
                DecodeAverage<3, 4>(curr, prev, width, dst);
            else if (srcN == 4 && dstN == 4)
                DecodeAverage<4, 4>(curr, prev, width, dst);
            else if (srcN == dstN)
            {
                for (int i = 0; i < srcN; ++i)
                    dst[i] = curr[i] + (prev[i] >> 1);
                for (int i = srcN, n = srcN * width; i < n; ++i)
                    dst[i] = curr[i] + ((prev[i] + dst[i - dstN]) >> 1);
            }
            else
            {
                int i = 0;
                for (; i < srcN; ++i)
                    dst[i] = curr[i] + (prev[i] >> 1);
                for (; i < dstN; ++i)
                    dst[i] = 0xFF;
                curr += srcN;
                prev += dstN;
                dst += dstN;
                for (int x = 1; x < width; ++x)
                {
                    int i = 0;
                    for (; i < srcN; ++i)
                        dst[i] = curr[i] + ((prev[i] + dst[i - dstN]) >> 1);
                    for (; i < dstN; ++i)
                        dst[i] = 0xFF;
                    curr += srcN;
                    prev += dstN;                    
                    dst += dstN;
                }
            }
        }

        static void DecodeLine4(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            SIMD_PERF_FUNC();

            if (srcN == dstN)
            {
                for (int i = 0; i < srcN; ++i)
                    dst[i] = curr[i] + PngPaeth(0, prev[i], 0);
                for (int i = srcN, n = srcN * width; i < n; ++i)
                    dst[i] = curr[i] + PngPaeth(dst[i - dstN], prev[i], prev[i - dstN]);
            }
            else
            {
                int i = 0;
                for (; i < srcN; ++i)
                    dst[i] = curr[i] + PngPaeth(0, prev[i], 0);
                for (; i < dstN; ++i)
                    dst[i] = 0xFF;
                curr += srcN;
                prev += dstN;
                dst += dstN;
                for (int x = 1; x < width; ++x)
                {
                    int i = 0;
                    for (; i < srcN; ++i)
                        dst[i] = curr[i] + PngPaeth(dst[i - dstN], prev[i], prev[i - dstN]);
                    for (; i < dstN; ++i)
                        dst[i] = 0xFF;
                    curr += srcN;
                    prev += dstN;
                    dst += dstN;
                }
            }
        }

        static void DecodeLine5(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            SIMD_PERF_FUNC();

            if (srcN == 1 && dstN == 1)
                DecodeAvg1<false>(curr, prev, width, dst);
            else if (srcN == dstN)
            {
                for (int i = 0; i < srcN; ++i)
                    dst[i] = curr[i];
                for (int i = srcN, n = srcN * width; i < n; ++i)
                    dst[i] = curr[i] + (dst[i - dstN] >> 1);
            }
            else
            {
                int i = 0;
                for (; i < srcN; ++i)
                    dst[i] = curr[i];
                for (; i < dstN; ++i)
                    dst[i] = 0xFF;
                curr += srcN;
                dst += dstN;
                for (int x = 1; x < width; ++x)
                {
                    int i = 0;
                    for (; i < srcN; ++i)
                        dst[i] = curr[i] + (dst[i - dstN] >> 1);;
                    for (; i < dstN; ++i)
                        dst[i] = 0xFF;
                    curr += srcN;
                    dst += dstN;
                }
            }
        }

        static void DecodeLine6(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            SIMD_PERF_FUNC();

            if (srcN == dstN)
            {
                for (int i = 0; i < srcN; ++i)
                    dst[i] = curr[i];
                for (int i = srcN, n = srcN * width; i < n; ++i)
                    dst[i] = curr[i] + PngPaeth(dst[i - dstN], 0, 0);
            }
            else
            {
                int i = 0;
                for (; i < srcN; ++i)
                    dst[i] = curr[i];
                for (; i < dstN; ++i)
                    dst[i] = 0xFF;
                curr += srcN;
                dst += dstN;
                for (int x = 1; x < width; ++x)
                {
                    int i = 0;
                    for (; i < srcN; ++i)
                        dst[i] = curr[i] + PngPaeth(dst[i - dstN], 0, 0);
                    for (; i < dstN; ++i)
                        dst[i] = 0xFF;
                    curr += srcN;
                    dst += dstN;
                }
            }
        }

        //-------------------------------------------------------------------------------------------------

        template<class T> void ComputeTransparency(uint8_t* dst8, size_t size, size_t outN, const uint8_t* tc8)
        {
            T* dst = (T*)dst8;
            const T* tc = (const T*)tc8;
            if (outN == 2)
            {
                for (size_t i = 0; i < size; ++i)
                {
                    dst[1] = (dst[0] == tc[0] ? 0 : std::numeric_limits<T>::max());
                    dst += 2;
                }
            }
            else if (outN == 4)
            {
                for (size_t i = 0; i < size; ++i)
                {
                    if (dst[0] == tc[0] && dst[1] == tc[1] && dst[2] == tc[2])
                        dst[3] = 0;
                    dst += 4;
                }
            }
            else
                assert(0);
        }

        //-------------------------------------------------------------------------------------------------

        static void ExpandPalette(const uint8_t* src, size_t size, int outN, const uint8_t* palette, uint8_t* dst)
        {
            if (outN == 3)
            {
                for (size_t i = 0; i < size; ++i)
                {
                    int n = src[i] * 4;
                    dst[0] = palette[n];
                    dst[1] = palette[n + 1];
                    dst[2] = palette[n + 2];
                    dst += 3;
                }
            }
            else if (outN == 4)
            {
                for (size_t i = 0; i < size; ++i)
                {
                    int n = src[i] * 4;
                    dst[0] = palette[n];
                    dst[1] = palette[n + 1];
                    dst[2] = palette[n + 2];
                    dst[3] = palette[n + 3];
                    dst += 4;
                }
            }
            else
                assert(0);
        }

        //-------------------------------------------------------------------------------------------------

        template<class T> SIMD_INLINE uint8_t Convert(int r, int g, int b)
        {
            if (sizeof(T) == 1)
                return Base::BgrToGray(b, g, r);
            return (uint8_t)(((r * 77) + (g * 150) + (29 * b)) >> (sizeof(T) * 8));
        };

        template<class T> uint8_t Convert(int g);

        template<> SIMD_INLINE uint8_t Convert<uint8_t>(int g)
        {
            return (uint8_t)(g);
        };

        template<> SIMD_INLINE uint8_t Convert<uint16_t>(int g)
        {
            return (uint8_t)(g >> 8);
        };

        template<class T, int channels, SimdPixelFormatType format> SIMD_INLINE void ConvertPixel(const T* src, uint8_t* dst)
        {
            if ((channels == 1 || channels == 2) && format == SimdPixelFormatGray8) 
            { 
                dst[0] = Convert<T>(src[0]); 
            }
            else if ((channels == 1 || channels == 2) && (format == SimdPixelFormatBgr24 || format == SimdPixelFormatRgb24))
            {
                uint8_t gray = Convert<T>(src[0]);
                dst[0] = gray;
                dst[1] = gray;
                dst[2] = gray;
            }
            else if (channels == 1 && (format == SimdPixelFormatBgra32 || format == SimdPixelFormatRgba32))
            {
                uint8_t gray = Convert<T>(src[0]);
                dst[0] = Convert<T>(src[0]);
                dst[1] = gray;
                dst[2] = gray;
                dst[3] = 0xFF;
            }
            else if (channels == 2 && (format == SimdPixelFormatBgra32 || format == SimdPixelFormatRgba32))
            {
                uint8_t gray = Convert<T>(src[0]);
                dst[0] = Convert<T>(src[0]);
                dst[1] = gray;
                dst[2] = gray;
                dst[3] = Convert<T>(src[1]);
            }
            else if ((channels == 3 || channels == 4) && format == SimdPixelFormatGray8)
            {
                dst[0] = Convert<T>(src[0], src[1], src[2]);
            }
            else if ((channels == 3 || channels == 4) && format == SimdPixelFormatBgr24)
            {
                dst[0] = Convert<T>(src[2]);
                dst[1] = Convert<T>(src[1]);
                dst[2] = Convert<T>(src[0]);
            }
            else if ((channels == 3 || channels == 4) && format == SimdPixelFormatRgb24)
            {
                dst[0] = Convert<T>(src[0]);
                dst[1] = Convert<T>(src[1]);
                dst[2] = Convert<T>(src[2]);
            }
            else if (channels == 3 && format == SimdPixelFormatBgra32)
            {
                dst[0] = Convert<T>(src[2]);
                dst[1] = Convert<T>(src[1]);
                dst[2] = Convert<T>(src[0]);
                dst[3] = 0xFF;
            }
            else if (channels == 3 && format == SimdPixelFormatRgba32)
            {
                dst[0] = Convert<T>(src[0]);
                dst[1] = Convert<T>(src[1]);
                dst[2] = Convert<T>(src[2]);
                dst[3] = 0xFF;
            }
            else if (channels == 4 && format == SimdPixelFormatBgra32)
            {
                dst[0] = Convert<T>(src[2]);
                dst[1] = Convert<T>(src[1]);
                dst[2] = Convert<T>(src[0]);
                dst[3] = Convert<T>(src[3]);
            }
            else if (channels == 4 && format == SimdPixelFormatRgba32)
            {
                dst[0] = Convert<T>(src[0]);
                dst[1] = Convert<T>(src[1]);
                dst[2] = Convert<T>(src[2]);
                dst[3] = Convert<T>(src[3]);
            }
            else 
                assert(0);
        }

        template<class T, int channels, SimdPixelFormatType format> void ConvertFormat(const T* src, size_t width, size_t height, size_t srcStride, uint8_t* dst, size_t dstStride)
        {
            typedef Simd::View<Simd::Allocator> Image;
            size_t count = Image::ChannelCount((Image::Format)format);
            size_t srcGap = srcStride - channels * width;
            size_t dstGap = dstStride - count * width;
            for (size_t y = 0; y < height; ++y)
            {
                for (size_t x = 0; x < width; ++x)
                {
                    ConvertPixel<T, channels, format>(src, dst);
                    src += channels;
                    dst += count;
                }
                src += srcGap;
                dst += dstGap;
            }
        }

        template<class T, int channels> ImagePngLoader::ConverterPtr GetConverter(SimdPixelFormatType format)
        {
            switch (format)
            {
            case SimdPixelFormatGray8: return (ImagePngLoader::ConverterPtr)ConvertFormat<T, channels, SimdPixelFormatGray8>;
            case SimdPixelFormatBgr24: return (ImagePngLoader::ConverterPtr)ConvertFormat<T, channels, SimdPixelFormatBgr24>;
            case SimdPixelFormatBgra32: return (ImagePngLoader::ConverterPtr)ConvertFormat<T, channels, SimdPixelFormatBgra32>;
            case SimdPixelFormatRgb24: return (ImagePngLoader::ConverterPtr)ConvertFormat<T, channels, SimdPixelFormatRgb24>;
            case SimdPixelFormatRgba32: return (ImagePngLoader::ConverterPtr)ConvertFormat<T, channels, SimdPixelFormatRgba32>;
            default:
                assert(0);
                return NULL;
            }
        }

        template<class T> ImagePngLoader::ConverterPtr GetConverter(int channels, SimdPixelFormatType format)
        {
            switch (channels)
            {
            case 1: return GetConverter<T, 1>(format);
            case 2: return GetConverter<T, 2>(format);
            case 3: return GetConverter<T, 3>(format);
            case 4: return GetConverter<T, 4>(format);
            default:
                assert(0);
                return NULL;
            }
        }

        static ImagePngLoader::ConverterPtr GetConverter(int depth, int channels, SimdPixelFormatType format)
        {
            if (depth <= 8)
                return GetConverter<uint8_t>(channels, format);
            else if(depth == 16)
                return GetConverter<uint16_t>(channels, format);
            assert(0);
            return NULL;
        }

        //-------------------------------------------------------------------------------------------------

        ImagePngLoader::ImagePngLoader(const ImageLoaderParam& param)
            : ImageLoader(param)
        {
            if (_param.format == SimdPixelFormatNone)
                _param.format = SimdPixelFormatRgba32;
            _decodeLine[0] = NULL;
            _decodeLine[1] = NULL;
            _decodeLine[2] = NULL;
            _decodeLine[3] = NULL;
            _decodeLine[4] = NULL;
            _decodeLine[5] = NULL;
            _decodeLine[6] = NULL;
            _expandPalette = NULL;
            _computeTransparency[0] = NULL;
            _computeTransparency[1] = NULL;
            _converter = NULL;
        }

        void ImagePngLoader::SetHandlers()
        {
            _decodeLine[0] = Base::DecodeLine0;
            _decodeLine[1] = Base::DecodeLine1;
            _decodeLine[2] = Base::DecodeLine2;
            _decodeLine[3] = Base::DecodeLine3;
            _decodeLine[4] = Base::DecodeLine4;
            _decodeLine[5] = Base::DecodeLine5;
            _decodeLine[6] = Base::DecodeLine6;
            _expandPalette = Base::ExpandPalette;
            _computeTransparency[0] = ComputeTransparency<uint8_t>;
            _computeTransparency[1] = ComputeTransparency<uint16_t>;
            size_t channels = _paletteChannels ? _paletteChannels : _outN;
            _converter = GetConverter(_depth, channels, _param.format);
        }

#ifdef SIMD_CPP_2011_ENABLE
        SIMD_INLINE constexpr uint32_t ChunkType(char a, char b, char c, char d)
#else
        SIMD_INLINE uint32_t ChunkType(char a, char b, char c, char d)
#endif
        {
            return ((uint32_t(a) << 24) + (uint32_t(b) << 16) + (uint32_t(c) << 8) + uint32_t(d));
        }

        struct PngPass
        {
            uint32_t x, y, dx, dy;

            uint32_t Width(uint32_t w) const { return (w + dx - 1 - x) / dx; }
            uint32_t Height(uint32_t h) const { return (h + dy - 1 - y) / dy; }
        };

        static const PngPass Adam7[7] = {
            { 0, 0, 8, 8 }, { 4, 0, 8, 8 }, { 0, 4, 4, 8 }, { 2, 0, 4, 4 },
            { 0, 2, 2, 4 }, { 1, 0, 2, 2 }, { 0, 1, 1, 2 }
        };

        static uint64_t RawSize(uint32_t width, uint32_t height, uint32_t bits)
        {
            return width ? ((uint64_t(width) * bits + 7) / 8 + 1) * height : 0;
        }

        static bool DirectOutput(int depth, int channels, SimdPixelFormatType format)
        {
            return depth == 8 && ((channels == 1 && format == SimdPixelFormatGray8) ||
                (channels == 3 && format == SimdPixelFormatRgb24) ||
                (channels == 4 && format == SimdPixelFormatRgba32));
        }

        bool ImagePngLoader::FromStream()
        {
            SIMD_PERF_FUNC();

            if (!ParseFile())
                return false;

            SetHandlers();

            uint32_t bits = _depth * _channels;
            uint64_t size = 0;
            if (_interlace)
            {
                for (int p = 0; p < 7; ++p)
                    size += RawSize(Adam7[p].Width(_width), Adam7[p].Height(_height), bits);
            }
            else
                size = RawSize(_width, _height, bits);
            if (size > INT_MAX || uint64_t(_width) * _height * _outN * (_depth == 16 ? 2 : 1) > INT_MAX)
                return false;

            InputMemoryStream zSrc = MergedDataStream();
            OutputMemoryStream zDst((size_t)size);
            if (!zDst.Data() || !Zlib::Decode(zSrc, zDst, !_iPhone, (size_t)size))
                return false;

            if (!CreateImage(zDst.Data(), zDst.Size()))
                return false;

            if (_image.data) // Rows were reconstructed directly in the requested format.
                return true;

            if (_hasTrans)
            {
                if (_depth == 16)
                    _computeTransparency[1](_buffer.data, _width * _height, _outN, (uint8_t*)_tc16);
                else
                    _computeTransparency[0](_buffer.data, _width * _height, _outN, _tc);
            }

            if (!ExpandPalette())
                return false;

            ConvertImage();

            return true;
        }

        bool ImagePngLoader::ParseFile()
        {
            SIMD_PERF_FUNC();
            _first = true, _iPhone = false, _hasTrans = false;
            if (!CheckHeader())
                return false;
            for (bool run = true; run;)
            {
                Chunk chunk;
                if (!ReadChunk(chunk))
                    return 0;
                if (chunk.type == ChunkType('C', 'g', 'B', 'I'))
                {
                    _iPhone = true;
                    _stream.Skip(chunk.size);
                }
                else if (chunk.type == ChunkType('I', 'H', 'D', 'R'))
                {
                    if (!ReadHeader(chunk))
                        return false;
                }
                else if (chunk.type == ChunkType('P', 'L', 'T', 'E'))
                {
                    if (!ReadPalette(chunk))
                        return false;
                }
                else if (chunk.type == ChunkType('t', 'R', 'N', 'S'))
                {
                    if (!ReadTransparency(chunk))
                        return false;
                }
                else if (chunk.type == ChunkType('I', 'D', 'A', 'T'))
                {
                    if (!ReadData(chunk))
                        return false;
                }
                else if (chunk.type == ChunkType('I', 'E', 'N', 'D'))
                {
                    if (_first)
                        return false;
                    run = false;
                }
                else
                {
                    if (_first || (chunk.type & (1 << 29)) == 0)
                        return false;
                    _stream.Skip(chunk.size);
                }
                uint32_t crc32;
                if (!_stream.ReadBe32u(crc32))
                    return false;
            }
            int reqN = 4;
            if (Image::ChannelCount((Image::Format)_param.format) == _channels && _depth != 16)
                reqN = _channels;
            else
                reqN = 4;
            if ((reqN == _channels + 1 && reqN != 3 && !_paletteChannels) || _hasTrans)
                _outN = _channels + 1;
            else
                _outN = _channels;
            return _idats.size() != 0;
        }

        bool ImagePngLoader::CheckHeader()
        {
            const size_t size = 8;
            const uint8_t control[size] = { 137, 80, 78, 71, 13, 10, 26, 10 };
            uint8_t buffer[size];
            return _stream.Read(size, buffer) == size && memcmp(buffer, control, size) == 0;
        }

        SIMD_INLINE bool ImagePngLoader::ReadChunk(Chunk& chunk)
        {
            if (_stream.ReadBe32u(chunk.size) && _stream.ReadBe32u(chunk.type))
            {
                chunk.offs = (uint32_t)_stream.Pos();
                return true;
            }
            return false;
        }

        bool ImagePngLoader::ReadHeader(const Chunk& chunk)
        {
            const int MAX_SIZE = 1 << 24;
            if (!_first)
                return false;
            _first = false;
            if (!(chunk.size == 13 && _stream.CanRead(13)))
                return false;
            uint8_t comp, filter;
            if (!(_stream.ReadBe32u(_width) && _stream.ReadBe32u(_height) &&
                _stream.Read8u(_depth) && _stream.Read8u(_color) && _stream.Read8u(comp) &&
                _stream.Read8u(filter) && _stream.Read8u(_interlace)))
                return false;
            if (_width == 0 || _width > MAX_SIZE || _height == 0 || _height > MAX_SIZE)
                return false;
            if (_depth != 1 && _depth != 2 && _depth != 4 && _depth != 8 && _depth != 16)
                return false;
            if (_color > 6 || (_color == 3 && _depth == 16))
                return false;
            _paletteChannels = 0;
            if (_color == 3)
                _paletteChannels = 3;
            else if (_color & 1)
                return false;
            if (comp != 0 || filter != 0 || _interlace > 1)
                return false;
            if (!_paletteChannels)
            {
                _channels = (_color & 2 ? 3 : 1) + (_color & 4 ? 1 : 0);
                if ((1 << 30) / _width / _channels < _height)
                    return false;
            }
            else
            {
                _channels = 1;
                if ((1 << 30) / _width / 4 < _height)
                    return false;
            }
            return true;
        }

        bool ImagePngLoader::ReadPalette(const Chunk& chunk)
        {
            if (_first || chunk.size > 256 * 3)
                return false;
            size_t length = chunk.size / 3;
            if (length == 0 || length * 3 != chunk.size)
                return false;
            if (_stream.CanRead(chunk.size))
            {
                _palette.Resize(length * 4);
                BgrToBgra(_stream.Current(), length, 1, length, _palette.data, _palette.size, 0xFF);
                _stream.Skip(chunk.size);
                return true;
            }
            else
                return false;
        }

        bool ImagePngLoader::ReadTransparency(const Chunk& chunk)
        {
            if (_first)
                return false;
            if (_idats.size())
                return false;
            if (_paletteChannels)
            {
                if (_palette.size == 0 || chunk.size > _palette.size / 4 || !_stream.CanRead(chunk.size))
                    return false;
                _paletteChannels = 4;
                for (size_t i = 0; i < chunk.size; ++i)
                    _palette.data[i * 4 + 3] = _stream.Current()[i];
                _stream.Skip(chunk.size);
            }
            else
            {
                if (!(_channels & 1) || chunk.size != _channels * 2)
                    return false;
                _hasTrans = true;
                for (size_t k = 0; k < _channels; ++k)
                    if (!_stream.ReadBe16u(_tc16[k]))
                        return false;
                if (_depth != 16)
                {
                    for (size_t k = 0; k < _channels; ++k)
                        _tc[k] = uint8_t(_tc16[k]) * DepthScaleTable[_depth];
                }
            }
            return true;
        }

        bool ImagePngLoader::ReadData(const Chunk& chunk)
        {
            if (_first)
                return false;
            if (_paletteChannels && !_palette.size)
                return false;
            if (!_stream.CanRead(chunk.size))
                return false;
            _idats.push_back(chunk);
            _stream.Skip(chunk.size);
            return true;
        }

        InputMemoryStream ImagePngLoader::MergedDataStream()
        {
            SIMD_PERF_FUNC();
            if (_idats.size() == 1)
                return InputMemoryStream((uint8_t*)_stream.Data() + _idats[0].offs, _idats[0].size);
            else
            {
                size_t size = 0;
                for (size_t i = 0; i < _idats.size(); ++i)
                    size += _idats[i].size;
                _idat.Resize(size);
                for (size_t i = 0, offset = 0; i < _idats.size(); ++i)
                {
                    memcpy(_idat.data + offset, _stream.Data() + _idats[i].offs, _idats[i].size);
                    offset += _idats[i].size;
                }
                return InputMemoryStream(_idat.data, _idat.size);
            }
        }

        bool ImagePngLoader::CreateImage(const uint8_t* data, size_t size)
        {
            SIMD_PERF_FUNC();

            int outS = _outN * (_depth == 16 ? 2 : 1);
            if (!_interlace)
                return CreateImageRaw(data, (int)size, _width, _height);
            Array8u buf(_width * _height * outS);
            if (buf.Empty())
                return false;
            for (int p = 0; p < 7; ++p)
            {
                const PngPass& pass = Adam7[p];
                uint32_t x = pass.Width(_width), y = pass.Height(_height);
                if (x && y)
                {
                    uint32_t img_len = (uint32_t)RawSize(x, y, _channels * _depth);
                    if (!CreateImageRaw(data, (int)size, x, y))
                        return false;
                    for (uint32_t j = 0; j < y; ++j)
                    {
                        for (uint32_t i = 0; i < x; ++i)
                        {
                            int out_y = j * pass.dy + pass.y;
                            int out_x = i * pass.dx + pass.x;
                            memcpy(buf.data + out_y * _width * outS + out_x * outS, _buffer.data + (j * x + i) * outS, outS);
                        }
                    }
                    data += img_len;
                    size -= img_len;
                }
            }
            _buffer.Swap(buf);
            return true;
        }

        bool ImagePngLoader::CreateImageRaw(const uint8_t* data, uint32_t size, uint32_t width, uint32_t height)
        {
            SIMD_PERF_FUNC();
            static const uint8_t FirstRowFilter[5] = { 0, 1, 0, 5, 6 };
            int bytes = (_depth == 16 ? 2 : 1);
            uint32_t i, j, stride = width * _outN * bytes;
            uint32_t img_len, img_width_bytes;
            int k;
            int width_ = width;

            int output_bytes = _outN * bytes;
            int filter_bytes = _channels * bytes;

            assert(_outN == _channels || _outN == _channels + 1);

            img_width_bytes = (_channels * width * _depth + 7) >> 3;
            img_len = (img_width_bytes + 1) * height;
            if (size < img_len)
                return static_cast<bool>(CorruptPngError("not enough pixels"));

            uint8_t* pixels;
            if (!_interlace && !_paletteChannels && !_hasTrans && DirectOutput(_depth, _channels, _param.format))
            {
                _image.Recreate(width, height, (Image::Format)_param.format);
                stride = (uint32_t)_image.stride;
                pixels = _image.data;
            }
            else
            {
                _buffer.Resize(width * height * output_bytes);
                pixels = _buffer.data;
            }
            if (!pixels)
                return false;

            for (j = 0; j < height; ++j)
            {
                uint8_t* cur = pixels + size_t(stride) * j;
                int filter = *data++;

                if (filter > 4)
                    return static_cast<bool>(CorruptPngError("invalid filter"));

                if (_depth < 8)
                {
                    if (img_width_bytes > width)
                        return static_cast<bool>(CorruptPngError("invalid width"));
                    cur += width * _outN - img_width_bytes;
                    filter_bytes = 1;
                    width_ = img_width_bytes;
                }
                if (j == 0)
                    filter = FirstRowFilter[filter];

                int size = (_depth < 8 || _channels == _outN ? width_ : width);
                int dstN = _depth < 8 || _channels == _outN ? filter_bytes : output_bytes;
                // With zero residuals the reconstructed left equals the upper left, so Paeth selects above.
                if (filter == 4 && data[0] == 0 && memcmp(data, data + 1, img_width_bytes - 1) == 0)
                    memcpy(cur, cur - stride, size_t(size) * dstN);
                else
                    _decodeLine[filter](data, j ? cur - stride : cur, size, filter_bytes, dstN, cur);
                data += size * filter_bytes;
            }
            if (_depth < 8)
            {
                for (j = 0; j < height; ++j)
                {
                    uint8_t* cur = _buffer.data + stride * j;
                    const uint8_t* in = _buffer.data + stride * j + width * _outN - img_width_bytes;
                    uint8_t scale = (_color == 0) ? DepthScaleTable[_depth] : 1;
                    if (_depth == 4)
                    {
                        for (k = width * _channels; k >= 2; k -= 2, ++in)
                        {
                            *cur++ = scale * ((*in >> 4));
                            *cur++ = scale * ((*in) & 0x0f);
                        }
                        if (k > 0)
                            *cur++ = scale * ((*in >> 4));
                    }
                    else if (_depth == 2)
                    {
                        for (k = width * _channels; k >= 4; k -= 4, ++in)
                        {
                            *cur++ = scale * ((*in >> 6));
                            *cur++ = scale * ((*in >> 4) & 0x03);
                            *cur++ = scale * ((*in >> 2) & 0x03);
                            *cur++ = scale * ((*in) & 0x03);
                        }
                        if (k > 0)
                            *cur++ = scale * ((*in >> 6));
                        if (k > 1)
                            *cur++ = scale * ((*in >> 4) & 0x03);
                        if (k > 2)
                            *cur++ = scale * ((*in >> 2) & 0x03);
                    }
                    else if (_depth == 1)
                    {
                        for (k = width * _channels; k >= 8; k -= 8, ++in)
                        {
                            *cur++ = scale * ((*in >> 7));
                            *cur++ = scale * ((*in >> 6) & 0x01);
                            *cur++ = scale * ((*in >> 5) & 0x01);
                            *cur++ = scale * ((*in >> 4) & 0x01);
                            *cur++ = scale * ((*in >> 3) & 0x01);
                            *cur++ = scale * ((*in >> 2) & 0x01);
                            *cur++ = scale * ((*in >> 1) & 0x01);
                            *cur++ = scale * ((*in) & 0x01);
                        }
                        if (k > 0) *cur++ = scale * ((*in >> 7));
                        if (k > 1) *cur++ = scale * ((*in >> 6) & 0x01);
                        if (k > 2) *cur++ = scale * ((*in >> 5) & 0x01);
                        if (k > 3) *cur++ = scale * ((*in >> 4) & 0x01);
                        if (k > 4) *cur++ = scale * ((*in >> 3) & 0x01);
                        if (k > 5) *cur++ = scale * ((*in >> 2) & 0x01);
                        if (k > 6) *cur++ = scale * ((*in >> 1) & 0x01);
                    }
                    if (_channels != _outN)
                    {
                        int q;
                        cur = _buffer.data + stride * j;
                        if (_channels == 1)
                        {
                            for (q = width - 1; q >= 0; --q)
                            {
                                cur[q * 2 + 1] = 255;
                                cur[q * 2 + 0] = cur[q];
                            }
                        }
                        else
                        {
                            assert(_channels == 3);
                            for (q = width - 1; q >= 0; --q)
                            {
                                cur[q * 4 + 3] = 255;
                                cur[q * 4 + 2] = cur[q * 3 + 2];
                                cur[q * 4 + 1] = cur[q * 3 + 1];
                                cur[q * 4 + 0] = cur[q * 3 + 0];
                            }
                        }
                    }
                }
            }
            else if (_depth == 16)
            {
                uint8_t* cur = _buffer.data;
                uint16_t* cur16 = (uint16_t*)cur;
                for (i = 0; i < width * height * _outN; ++i, cur16++, cur += 2)
                    *cur16 = (cur[0] << 8) | cur[1];
            }
            return 1;
        }

        bool ImagePngLoader::ExpandPalette()
        {
            SIMD_PERF_FUNC();
            if (_paletteChannels)
            {
                size_t length = _palette.size / 4, size = size_t(_width) * _height;
                for (size_t i = 0; i < size; ++i)
                    if (_buffer.data[i] >= length)
                        return static_cast<bool>(CorruptPngError("bad palette index"));
                _outN = Max(_paletteChannels, _outN);
                Array8u buf(_width * _height * _outN);
                _expandPalette(_buffer.data, _width * _height, _outN, _palette.data, buf.data);
                _buffer.Swap(buf);
            }
            return true;
        }

        void ImagePngLoader::ConvertImage()
        {
            SIMD_PERF_FUNC();
            _image.Recreate(_width, _height, (Image::Format)_param.format);
            _converter(_buffer.data, _width, _height, _width * _outN, _image.data, _image.stride);
        }
    }
}
