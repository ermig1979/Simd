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
#ifndef __SimdImageLoadJpeg_h__
#define __SimdImageLoadJpeg_h__

#include "Simd/SimdImageLoad.h"

namespace Simd
{
    namespace Base
    {
        const int JpegFastBits = 9;
        const int JpegFastAcBits = 11;
        const int JpegPairAcBits = 13;
        const int JpegMaxDimensions = 1 << 24;

        const int JpegMarkerNone = 0xFF;
        const int JpegMarkerSoi = 0xD8;
        const int JpegMarkerEoi = 0xD9;
        const int JpegMarkerSos = 0xDA;
        const int JpegMarkerDnl = 0xDC;

        extern const uint8_t JpegDeZigZag[80];

        //-------------------------------------------------------------------------------------------------

        struct JpegHuffman
        {
            uint8_t  fast[1 << JpegFastBits];
            uint16_t code[256];
            uint8_t  values[256];
            uint8_t  size[257];
            unsigned int maxcode[18];
            int delta[17];

            int Build(const int* count);
        };

        struct JpegContext;
        struct JpegAcHuffman;
        typedef int (*JpegDecodeBlockPtr)(JpegContext*, short*, JpegHuffman*, const JpegAcHuffman*, int, uint16_t*);

        struct JpegAcHuffman : public JpegHuffman
        {
            int16_t fast_ac[1 << JpegFastAcBits];
            uint32_t* pairs;
            JpegDecodeBlockPtr decode;
            int bits;

            template<class T> void BuildFastAc(T* table, bool progressive);
            void BuildFastAc(int width, bool progressive);
        };

        //-------------------------------------------------------------------------------------------------

        struct JpegImgComp
        {
            int id;
            int h, v;
            int tq;
            int hd, ha;
            int dc_pred;
            int x, y, w2, h2;
            Array8u bufD, bufL;
            uint8_t* data;
            Array16i bufC;
            short* coeff;
            int coeffW, coeffH;
        };

        //-------------------------------------------------------------------------------------------------

        typedef void (*IdctBlockPtr)(const int16_t* src, uint8_t* dst, int stride, int acMask);
        typedef uint8_t* (*ResampleRowPtr)(uint8_t* out, const uint8_t* in0, const uint8_t* in1, int w, int hs);
        typedef void (*YuvToRgbRowPtr)(uint8_t* out, const uint8_t* y, const uint8_t* pcb, const uint8_t* pcr, int count, int step);
        typedef void (*YuvToBgrPtr)(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* bgr, size_t bgrStride, SimdYuvType yuvType);
        typedef void (*YuvToBgraPtr)(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* bgr, size_t bgrStride, uint8_t alpha, SimdYuvType yuvType);
        typedef void (*AnyToAnyPtr)(const uint8_t* src, size_t width, size_t height, size_t srcStride, uint8_t* dst, size_t dstStride);

        //-------------------------------------------------------------------------------------------------

        struct JpegContext
        {
            InputMemoryStream* stream;
            uint32_t img_x, img_y;
            int img_n, img_out_n;
            JpegHuffman huff_dc[4];
            JpegAcHuffman huff_ac[4];
            bool huffDcDefined[4], huffAcDefined[4];
            uint16_t dequant[4][64];
            bool dequantDefined[4];

            int img_h_max, img_v_max;
            int img_mcu_x, img_mcu_y;
            int img_mcu_w, img_mcu_h;

            JpegImgComp img_comp[4];

            uint64_t code_buffer;
            int code_bits;
            uint8_t marker;
            int nomore;

            int progressive;
            int spec_start;
            int spec_end;
            int succ_high;
            int succ_low;
            int eob_run;
            int jfif;
            int app14_color_transform;
            int rgb;

            int scan_n, order[4];
            int restart_interval, todo;

            Array8u out;

            JpegDecodeBlockPtr (*getDecodeBlock)(int bits);
            IdctBlockPtr idctBlock;
            IdctBlockPtr idctBlock2;
            IdctBlockPtr idctBlock4;
            ResampleRowPtr resampleRowHv2;
            YuvToRgbRowPtr yuvToRgbRow;

            YuvToBgrPtr yuv444pToBgr, yuv420pToBgr;
            YuvToBgraPtr yuv444pToBgra, yuv420pToBgra;
            AnyToAnyPtr rgbaToAny;

            // The common luminance and chrominance tables share the context allocation.
            uint32_t pairStorage[2][1 << JpegPairAcBits];

            JpegContext(InputMemoryStream* s);
            void Reset();

            SIMD_INLINE bool NeedRestart() const
            {
                return marker >= 0xd0 && marker <= 0xd7;
            }
        };

        //-------------------------------------------------------------------------------------------------

        SIMD_INLINE int JpegIdctConst(float value)
        {
            return int(value * 4096.0f + 0.5f);
        }

        const int JpegIdctK00 = JpegIdctConst(0.5411961f);
        const int JpegIdctK01 = JpegIdctConst(-1.847759065f);
        const int JpegIdctK02 = JpegIdctConst(0.765366865f);
        const int JpegIdctK03 = JpegIdctConst(1.175875602f);
        const int JpegIdctK04 = JpegIdctConst(0.298631336f);
        const int JpegIdctK05 = JpegIdctConst(2.053119869f);
        const int JpegIdctK06 = JpegIdctConst(3.072711026f);
        const int JpegIdctK07 = JpegIdctConst(1.501321110f);
        const int JpegIdctK08 = JpegIdctConst(-0.899976223f);
        const int JpegIdctK09 = JpegIdctConst(-2.562915447f);
        const int JpegIdctK10 = JpegIdctConst(-1.961570560f);
        const int JpegIdctK11 = JpegIdctConst(-0.390180644f);

        //-------------------------------------------------------------------------------------------------

        SIMD_INLINE int JpegLoadError(const char* text, const char* type)
        {
            std::cout << "JPEG load error: " << text << ", " << type << "!" << std::endl;
            return 0;
        }

        static inline void JpegGrowBufferSlow(JpegContext* j)
        {
            do
            {
                unsigned int b = j->nomore ? 0 : j->stream->Get8u();
                if (b == 0xff)
                {
                    int c = j->stream->Get8u();
                    while (c == 0xff)
                        c = j->stream->Get8u();
                    if (c != 0)
                    {
                        j->marker = (uint8_t)c;
                        j->nomore = 1;
                        return;
                    }
                }
                j->code_buffer |= uint64_t(b) << (56 - j->code_bits);
                j->code_bits += 8;
            } while (j->code_bits <= 56);
        }

        static SIMD_INLINE void JpegGrowBufferUnsafe(JpegContext* j)
        {
            // Read only within the stream and consume six bytes, leaving room for up to 16 bits.
            if (!j->nomore && j->code_bits <= 16 && j->stream->CanRead(8))
            {
                uint64_t word;
                memcpy(&word, j->stream->Current(), sizeof(word));
                // A zero byte in the complement indicates a stuffed byte or a marker.
                uint64_t inv = ~word;
                if (!((inv - 0x0101010101010101ULL) & word & 0x8080808080808080ULL))
                {
#if !defined(SIMD_BIG_ENDIAN)
#if defined(_MSC_VER)
                    word = _byteswap_uint64(word);
#else
                    word = __builtin_bswap64(word);
#endif
#endif
                    j->code_buffer |= (word >> 16) << (16 - j->code_bits);
                    j->code_bits += 48;
                    j->stream->Skip(6);
                    return;
                }
            }
            JpegGrowBufferSlow(j);
        }

        static SIMD_INLINE int JpegHuffmanDecode(JpegContext* j, const JpegHuffman* h)
        {
            if (j->code_bits < 16)
                JpegGrowBufferUnsafe(j);
            int c = int(j->code_buffer >> (64 - JpegFastBits));
            int k = h->fast[c];
            if (k < 255)
            {
                int s = h->size[k];
                if (s > j->code_bits)
                    return -1;
                j->code_buffer <<= s;
                j->code_bits -= s;
                return h->values[k];
            }
            unsigned int temp = unsigned(j->code_buffer >> 48);
            for (k = JpegFastBits + 1; ; ++k)
                if (temp < h->maxcode[k])
                    break;
            if (k == 17)
            {
                j->code_bits -= 16;
                return -1;
            }
            if (k > j->code_bits)
                return -1;
            c = int(j->code_buffer >> (64 - k)) + h->delta[k];
            assert((j->code_buffer >> (64 - h->size[c])) == h->code[c]);
            j->code_bits -= k;
            j->code_buffer <<= k;
            return h->values[c];
        }

        struct JpegAmplitude
        {
            static SIMD_INLINE void ClearAc(short* data)
            {
                memset(data, 0, 64 * sizeof(data[0]));
            }

            static SIMD_INLINE void StoreDc(short* data, int dc)
            {
                data[0] = (short)dc;
            }

            static SIMD_INLINE int Extend(int value, int sign, int bits)
            {
                static const int bias[16] = { 0, -1, -3, -7, -15, -31, -63, -127, -255, -511, -1023, -2047, -4095, -8191, -16383, -32767 };
                return value + (bias[bits] & ~sign);
            }
        };

        template<class A> static SIMD_INLINE int JpegExtendReceive(JpegContext* j, int n)
        {
            if (n <= 0 || n >= 16)
                return 0;
            if (j->code_bits < n)
                JpegGrowBufferUnsafe(j);
            if (n > j->code_bits)
                return 0;
            int sgn = -int(j->code_buffer >> 63);
            int k = int(j->code_buffer >> (64 - n));
            j->code_buffer <<= n;
            j->code_bits -= n;
            return A::Extend(k, sgn, n);
        }

        template<int bits, class A> static int JpegDecodeBlock(JpegContext* j, short data[64], JpegHuffman* hdc, const JpegAcHuffman* hac, int b, uint16_t* dequant)
        {
            if (j->code_bits < 16)
                JpegGrowBufferUnsafe(j);
            int t = JpegHuffmanDecode(j, hdc);
            if (t < 0)
                return JpegLoadError("bad huffman code", "Corrupt JPEG");
            A::ClearAc(data);
            int diff = t ? JpegExtendReceive<A>(j, t) : 0;
            int dc = j->img_comp[b].dc_pred + diff;
            j->img_comp[b].dc_pred = dc;
            A::StoreDc(data, dc * dequant[0]);
            // Keep the fast AC loop local. Synchronize only for refills and general Huffman codes.
            uint64_t buffer = j->code_buffer;
            int left = j->code_bits;
            int k = 1;
            do
            {
                unsigned int zig;
                int c, r, s;
                if (left < 16)
                {
                    j->code_buffer = buffer;
                    j->code_bits = left;
                    JpegGrowBufferUnsafe(j);
                    buffer = j->code_buffer;
                    left = j->code_bits;
                }
                c = int(buffer >> (64 - bits));
                uint32_t entry = bits == JpegPairAcBits ? hac->pairs[c] : uint16_t(hac->fast_ac[c]);
                if (entry)
                {
                    int first = k + ((entry >> 4) & 15);
                    // A prefix ending at coefficient 63 may already contain the next block's DC code.
                    bool usePair = bits == JpegPairAcBits && first < 63;
                    s = (usePair ? entry >> 16 : entry) & 15;
                    if (s > left)
                        return JpegLoadError("bad AC code", "Corrupt JPEG");
                    buffer <<= s;
                    left -= s;
                    if (uint16_t(entry) < 16)
                        break;
                    zig = Base::JpegDeZigZag[first];
                    data[zig] = (short)(int8_t(entry >> 8) * dequant[zig]);
                    if (usePair)
                    {
                        k += (entry >> 20) & 15;
                        zig = Base::JpegDeZigZag[k++];
                        data[zig] = (short)(int8_t(entry >> 24) * dequant[zig]);
                    }
                    else
                        k = first + 1;
                }
                else
                {
                    j->code_buffer = buffer;
                    j->code_bits = left;
                    int rs = JpegHuffmanDecode(j, hac);
                    if (rs < 0)
                        return JpegLoadError("bad huffman code", "Corrupt JPEG");
                    s = rs & 15;
                    r = rs >> 4;
                    if (s == 0)
                    {
                        if (rs != 0xf0)
                            return k;
                        k += 16;
                    }
                    else
                    {
                        k += r;
                        zig = Base::JpegDeZigZag[k++];
                        data[zig] = (short)(JpegExtendReceive<A>(j, s) * dequant[zig]);
                    }
                    buffer = j->code_buffer;
                    left = j->code_bits;
                }
            } while (k < 64);
            j->code_buffer = buffer;
            j->code_bits = left;
            // Return one past the last zigzag index. Zero signals a decoding error.
            return k;
        }

        template<class A> static JpegDecodeBlockPtr JpegGetDecodeBlock(int bits)
        {
            return bits == JpegPairAcBits ? JpegDecodeBlock<JpegPairAcBits, A> :
                bits == JpegFastAcBits ? JpegDecodeBlock<JpegFastAcBits, A> : JpegDecodeBlock<JpegFastBits, A>;
        }
    }

#ifdef SIMD_SSE41_ENABLE    
    namespace Sse41
    {
        void JpegIdctBlock2(const int16_t* src, uint8_t* dst, int stride, int acMask);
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

#endif
