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
#include "Simd/SimdImageLoad.h"
#include "Simd/SimdImageSavePng.h"
#include "Simd/SimdBase.h"
#include "Simd/SimdSve2.h"
#include "Simd/SimdMemory.h"

namespace Simd
{
#if defined(SIMD_SVE2_ENABLE)
    namespace Sve2
    {
        template<size_t pixelSize> SIMD_INLINE void Copy(const uint8_t* src, size_t width, size_t height, size_t srcStride, uint8_t* dst, size_t dstStride)
        {
            Base::Copy(src, srcStride, width, height, pixelSize, dst, dstStride);
        }

        SIMD_INLINE void GrayToBgra(const uint8_t* src, size_t width, size_t height, size_t srcStride, uint8_t* dst, size_t dstStride)
        {
            GrayToBgra(src, width, height, srcStride, dst, dstStride, 0xFF);
        }

        SIMD_INLINE void BgrToBgra(const uint8_t* src, size_t width, size_t height, size_t srcStride, uint8_t* dst, size_t dstStride)
        {
            BgrToBgra(src, width, height, srcStride, dst, dstStride, 0xFF);
        }

        SIMD_INLINE void RgbToBgra(const uint8_t* src, size_t width, size_t height, size_t srcStride, uint8_t* dst, size_t dstStride)
        {
            RgbToBgra(src, width, height, srcStride, dst, dstStride, 0xFF);
        }

        //-------------------------------------------------------------------------------------------------

        SIMD_INLINE void FillExtra(uint8_t* dst, int srcN, int dstN)
        {
            for (int i = srcN; i < dstN; ++i)
                dst[i] = 0xFF;
        }

        enum PngOp
        {
            PngNone = 0,
            PngSub = 1,
            PngUp = 2,
            PngAvg = 3,
            PngPaeth = 4,
            PngAvg0 = 5
        };

        SIMD_INLINE void CopyRow(const uint8_t* src, int size, uint8_t* dst)
        {
            const size_t A = svcntb();
            const svbool_t body = svptrue_b8();
            int i = 0;
            for (; i + (int)A <= size; i += (int)A)
                svst1_u8(body, dst + i, svld1_u8(body, src + i));
            if (i < size)
            {
                svbool_t tail = svwhilelt_b8((uint64_t)i, (uint64_t)size);
                svst1_u8(tail, dst + i, svld1_u8(tail, src + i));
            }
        }

        SIMD_INLINE void AddRow(const uint8_t* curr, const uint8_t* prev, int size, uint8_t* dst)
        {
            const size_t A = svcntb();
            const svbool_t body = svptrue_b8();
            int i = 0;
            for (; i + (int)A <= size; i += (int)A)
            {
                svuint8_t c = svld1_u8(body, curr + i);
                svuint8_t p = svld1_u8(body, prev + i);
                svst1_u8(body, dst + i, svadd_u8_x(body, c, p));
            }
            if (i < size)
            {
                svbool_t tail = svwhilelt_b8((uint64_t)i, (uint64_t)size);
                svuint8_t c = svld1_u8(tail, curr + i);
                svuint8_t p = svld1_u8(tail, prev + i);
                svst1_u8(tail, dst + i, svadd_u8_x(tail, c, p));
            }
        }

        // Byte shift by a runtime amount. svext needs a constant, and SVE VL is not known at compile time.
        SIMD_INLINE svuint8_t ShiftLeftBytes(svuint8_t x, int n, const svbool_t& body)
        {
            svuint8_t idx = svindex_u8(0, 1);
            svbool_t ge = svcmpge_n_u8(body, idx, (uint8_t)n);
            svuint8_t srcIdx = svsub_n_u8_z(ge, idx, (uint8_t)n);
            return svsel_u8(ge, svtbl_u8(x, srcIdx), svdup_n_u8(0));
        }

        SIMD_INLINE svuint8_t PrefixSum(svuint8_t x, int n, int step, const svbool_t& body)
        {
            for (int shift = n; shift < step; shift += shift)
                x = svadd_u8_x(body, x, ShiftLeftBytes(x, shift, body));
            return x;
        }

        SIMD_INLINE svuint8_t LastPixel(svuint8_t x, int step, int n, const svbool_t& body)
        {
            svuint8_t idx = svadd_n_u8_x(body, svindex_u8(0, 1), (uint8_t)(step - n));
            svuint8_t pix = svtbl_u8(x, idx);
            return svsel_u8(svwhilelt_b8((uint64_t)0, (uint64_t)n), pix, svdup_n_u8(0));
        }

        SIMD_INLINE svuint8_t FirstPixel(svuint8_t carry, int n)
        {
            return svsel_u8(svwhilelt_b8((uint64_t)0, (uint64_t)n), carry, svdup_n_u8(0));
        }

        template<int n> SIMD_INLINE svuint8_t SubVector(svuint8_t curr, svuint8_t& carry, int step, const svbool_t& body)
        {
            svuint8_t x = PrefixSum(svadd_u8_x(body, curr, FirstPixel(carry, n)), n, step, body);
            carry = LastPixel(x, step, n, body);
            return x;
        }

        static void ScalarLine(int op, const uint8_t* curr, const uint8_t* prev, int x, int width, int srcN, int dstN, uint8_t* dst)
        {
            for (; x < width; ++x)
            {
                int i = 0;
                for (; i < srcN; ++i)
                {
                    int left = x ? dst[i - dstN] : 0;
                    int up = 0, ul = 0;
                    if (op == PngUp || op == PngAvg || op == PngPaeth)
                        up = prev[i];
                    if (op == PngPaeth && x)
                        ul = prev[i - dstN];
                    int add = 0;
                    if (op == PngSub)
                        add = left;
                    else if (op == PngUp)
                        add = up;
                    else if (op == PngAvg)
                        add = (up + left) >> 1;
                    else if (op == PngPaeth)
                        add = Base::Paeth(left, up, ul);
                    else if (op == PngAvg0)
                        add = left >> 1;
                    dst[i] = curr[i] + add;
                }
                FillExtra(dst, srcN, dstN);
                curr += srcN;
                dst += dstN;
                if (op == PngUp || op == PngAvg || op == PngPaeth)
                    prev += dstN;
            }
        }

        template<int n> void DecodeSubRow(const uint8_t* curr, int width, uint8_t* dst)
        {
            const int A = (int)svcntb();
            const int step = n * (A / n);
            const svbool_t body = svptrue_b8();
            const svbool_t live = svwhilelt_b8((uint64_t)0, (uint64_t)step);
            int size = width * n, i = 0;
            svuint8_t carry = svdup_n_u8(0);
            for (; i + step <= size; i += step)
            {
                svuint8_t x = SubVector<n>(svld1_u8(live, curr + i), carry, step, body);
                svst1_u8(live, dst + i, x);
            }
            if (i == 0)
            {
                for (; i < n && i < size; ++i)
                    dst[i] = curr[i];
            }
            for (; i < size; ++i)
                dst[i] = curr[i] + dst[i - n];
        }

        // kind 0: 8-bit gray -> gray+alpha (1->2), kind 1: 8-bit rgb -> rgba (3->4), kind 2: 16-bit gray -> gray+alpha (2->4).
        // Value bytes are filtered as dstN-wide pixels of source expanded with zeros; the extra channel is then set to 0xFF.
        template<int kind> SIMD_INLINE svuint8_t ExpandSrc(const uint8_t* p, int bytes, const svbool_t& body);

        template<> SIMD_INLINE svuint8_t ExpandSrc<0>(const uint8_t* p, int bytes, const svbool_t& body)
        {
            svuint8_t raw = svld1_u8(svwhilelt_b8((uint64_t)0, (uint64_t)bytes), p);
            svuint8_t idx = svlsr_n_u8_x(body, svindex_u8(0, 1), 1);
            svbool_t even = svcmpeq_n_u8(body, svand_n_u8_x(body, svindex_u8(0, 1), 1), 0);
            return svsel_u8(even, svtbl_u8(raw, idx), svdup_n_u8(0));
        }

        template<> SIMD_INLINE svuint8_t ExpandSrc<1>(const uint8_t* p, int bytes, const svbool_t& body)
        {
            svuint8_t raw = svld1_u8(svwhilelt_b8((uint64_t)0, (uint64_t)bytes), p);
            svuint8_t i = svindex_u8(0, 1);
            svuint8_t pix = svlsr_n_u8_x(body, i, 2);
            svuint8_t chan = svand_n_u8_x(body, i, 3);
            svuint8_t srcIdx = svadd_u8_x(body, svmul_n_u8_x(body, pix, 3), chan);
            svbool_t rgb = svcmpne_n_u8(body, chan, 3);
            return svsel_u8(rgb, svtbl_u8(raw, srcIdx), svdup_n_u8(0));
        }

        template<> SIMD_INLINE svuint8_t ExpandSrc<2>(const uint8_t* p, int bytes, const svbool_t& body)
        {
            svuint8_t raw = svld1_u8(svwhilelt_b8((uint64_t)0, (uint64_t)bytes), p);
            svuint8_t i = svindex_u8(0, 1);
            svuint8_t pix = svlsr_n_u8_x(body, i, 2);
            svuint8_t chan = svand_n_u8_x(body, i, 3);
            svuint8_t srcIdx = svadd_u8_x(body, svmul_n_u8_x(body, pix, 2), chan);
            svbool_t gray = svcmplt_n_u8(body, chan, 2);
            return svsel_u8(gray, svtbl_u8(raw, srcIdx), svdup_n_u8(0));
        }

        template<int kind> SIMD_INLINE svuint8_t AlphaMask(const svbool_t& body);

        template<> SIMD_INLINE svuint8_t AlphaMask<0>(const svbool_t& body)
        {
            svbool_t odd = svcmpeq_n_u8(body, svand_n_u8_x(body, svindex_u8(0, 1), 1), 1);
            return svsel_u8(odd, svdup_n_u8(0xFF), svdup_n_u8(0));
        }

        template<> SIMD_INLINE svuint8_t AlphaMask<1>(const svbool_t& body)
        {
            svbool_t alpha = svcmpeq_n_u8(body, svand_n_u8_x(body, svindex_u8(0, 1), 3), 3);
            return svsel_u8(alpha, svdup_n_u8(0xFF), svdup_n_u8(0));
        }

        template<> SIMD_INLINE svuint8_t AlphaMask<2>(const svbool_t& body)
        {
            svbool_t alpha = svcmpge_n_u8(body, svand_n_u8_x(body, svindex_u8(0, 1), 3), 2);
            return svsel_u8(alpha, svdup_n_u8(0xFF), svdup_n_u8(0));
        }

        template<int op, int kind> void DecodeExpand(const uint8_t* curr, const uint8_t* prev, int width, uint8_t* dst)
        {
            const int srcN = kind == 0 ? 1 : (kind == 1 ? 3 : 2);
            const int dstN = kind == 0 ? 2 : 4;
            const int A = (int)svcntb();
            const int group = A / dstN;
            const int step = dstN * group;
            const bool readPrev = (op == PngUp);
            const svbool_t body = svptrue_b8();
            const svbool_t live = svwhilelt_b8((uint64_t)0, (uint64_t)step);
            const svuint8_t alpha = AlphaMask<kind>(body);
            int x = 0;
            svuint8_t carry = svdup_n_u8(0);
            for (; x + group <= width; x += group)
            {
                svuint8_t cv = ExpandSrc<kind>(curr + x * srcN, group * srcN, body);
                svuint8_t y;
                if (op == PngNone)
                    y = cv;
                else if (op == PngSub)
                    y = SubVector<dstN>(cv, carry, step, body);
                else
                    y = svadd_u8_x(body, cv, svld1_u8(live, prev + x * dstN));
                svst1_u8(live, dst + x * dstN, svorr_u8_x(body, y, alpha));
            }
            ScalarLine(op, curr + x * srcN, readPrev ? prev + x * dstN : NULL, x, width, srcN, dstN, dst + x * dstN);
        }

        //-------------------------------------------------------------------------------------------------

        void DecodeLine0(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            if (srcN == dstN)
                CopyRow(curr, width * srcN, dst);
            else if (srcN == 1 && dstN == 2)
                DecodeExpand<PngNone, 0>(curr, prev, width, dst);
            else if (srcN == 3 && dstN == 4)
                DecodeExpand<PngNone, 1>(curr, prev, width, dst);
            else if (srcN == 2 && dstN == 4)
                DecodeExpand<PngNone, 2>(curr, prev, width, dst);
            else
                ScalarLine(PngNone, curr, NULL, 0, width, srcN, dstN, dst);
        }

        void DecodeLine1(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            if (srcN == dstN)
            {
                switch (srcN)
                {
                case 1: DecodeSubRow<1>(curr, width, dst); break;
                case 2: DecodeSubRow<2>(curr, width, dst); break;
                case 3: DecodeSubRow<3>(curr, width, dst); break;
                case 4: DecodeSubRow<4>(curr, width, dst); break;
                case 6: DecodeSubRow<6>(curr, width, dst); break;
                case 8: DecodeSubRow<8>(curr, width, dst); break;
                default:
                    for (int i = 0; i < srcN; ++i)
                        dst[i] = curr[i];
                    for (int i = srcN, n = srcN * width; i < n; ++i)
                        dst[i] = curr[i] + dst[i - dstN];
                    break;
                }
            }
            else if (srcN == 1 && dstN == 2)
                DecodeExpand<PngSub, 0>(curr, prev, width, dst);
            else if (srcN == 3 && dstN == 4)
                DecodeExpand<PngSub, 1>(curr, prev, width, dst);
            else if (srcN == 2 && dstN == 4)
                DecodeExpand<PngSub, 2>(curr, prev, width, dst);
            else
                ScalarLine(PngSub, curr, NULL, 0, width, srcN, dstN, dst);
        }

        void DecodeLine2(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            if (srcN == dstN)
                AddRow(curr, prev, width * srcN, dst);
            else if (srcN == 1 && dstN == 2)
                DecodeExpand<PngUp, 0>(curr, prev, width, dst);
            else if (srcN == 3 && dstN == 4)
                DecodeExpand<PngUp, 1>(curr, prev, width, dst);
            else if (srcN == 2 && dstN == 4)
                DecodeExpand<PngUp, 2>(curr, prev, width, dst);
            else
                ScalarLine(PngUp, curr, prev, 0, width, srcN, dstN, dst);
        }

        void DecodeLine6(const uint8_t* curr, const uint8_t* prev, int width, int srcN, int dstN, uint8_t* dst)
        {
            DecodeLine1(curr, prev, width, srcN, dstN, dst);
        }

        //-------------------------------------------------------------------------------------------------

        ImagePngLoader::ImagePngLoader(const ImageLoaderParam& param)
            : Neon::ImagePngLoader(param)
        {
        }

        void ImagePngLoader::SetHandlers()
        {
            Neon::ImagePngLoader::SetHandlers();
            // Average and Paeth stay on the NEON handlers. Each pixel's predictor is the previous
            // pixel, so a wider SVE register does not shorten that chain. None, Sub and Up do not
            // have that chain.
            const size_t A = svcntb();
            if (_width >= A)
            {
                _decodeLine[0] = DecodeLine0;
                _decodeLine[1] = DecodeLine1;
                _decodeLine[2] = DecodeLine2;
                _decodeLine[6] = DecodeLine6;
                // SVE2 format converters are used for vector lengths of 16, 32, and 64 bytes.
                if (_depth <= 8 && (A == 16 || A == 32 || A == 64))
                {
                    size_t channels = _paletteChannels ? _paletteChannels : _outN;
                    if (channels == 1)
                    {
                        switch (_param.format)
                        {
                        case SimdPixelFormatGray8: _converter = Copy<1>; break;
                        case SimdPixelFormatBgr24: _converter = GrayToBgr; break;
                        case SimdPixelFormatRgb24: _converter = GrayToBgr; break;
                        case SimdPixelFormatBgra32: _converter = GrayToBgra; break;
                        case SimdPixelFormatRgba32: _converter = GrayToBgra; break;
                        }
                    }
                    else if (channels == 3)
                    {
                        switch (_param.format)
                        {
                        case SimdPixelFormatGray8: _converter = RgbToGray; break;
                        case SimdPixelFormatBgr24: _converter = BgrToRgb; break;
                        case SimdPixelFormatRgb24: _converter = Copy<3>; break;
                        case SimdPixelFormatBgra32: _converter = RgbToBgra; break;
                        case SimdPixelFormatRgba32: _converter = BgrToBgra; break;
                        }
                    }
                    else if (channels == 4)
                    {
                        switch (_param.format)
                        {
                        case SimdPixelFormatGray8: _converter = RgbaToGray; break;
                        case SimdPixelFormatBgr24: _converter = BgraToRgb; break;
                        case SimdPixelFormatRgb24: _converter = BgraToBgr; break;
                        case SimdPixelFormatBgra32: _converter = BgraToRgba; break;
                        case SimdPixelFormatRgba32: _converter = Copy<4>; break;
                        }
                    }
                }
            }
        }
    }
#endif
}
