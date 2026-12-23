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
#include "Simd/SimdImageLoadJpeg.h"
#include "Simd/SimdArray.h"
#include "Simd/SimdBase.h"
#include "Simd/SimdSve2.h"
#include "Simd/SimdYuvToBgr.h"
#include "Simd/SimdPack.h"
#include "Simd/SimdMemory.h"

namespace Simd
{
#ifdef SIMD_SVE2_ENABLE
    namespace Sve2
    {
        static uint8_t* JpegResampleRowHv2(uint8_t* out, const uint8_t* inNear, const uint8_t* inFar, int w, int)
        {
            const int H = (int)svcnth();
            uint16_t left = 3 * inNear[0] + inFar[0];
            for (int i = 0; i < w; i += H)
            {
                int count = Min(H, w - i);
                svbool_t active = svwhilelt_b16(0, count);
                svuint16_t near16 = svld1ub_u16(active, inNear + i);
                svuint16_t far16 = svld1ub_u16(active, inFar + i);
                svuint16_t curr = svmla_n_u16_x(active, far16, near16, 3);
                svuint16_t prev = svinsr_n_u16(curr, left);
                left = svlastb_u16(active, curr);
                uint16_t right = i + H < w ? 3 * inNear[i + H] + inFar[i + H] : left;
                svuint16_t next = svsel_u16(svwhilelt_b16(0, count - 1), svext_u16(curr, curr, 1), svdup_n_u16(right));
                svuint16_t even = svmla_n_u16_x(active, prev, curr, 3);
                svuint16_t odd = svmla_n_u16_x(active, next, curr, 3);
                // Round and interleave the two output samples for each input pixel.
                svuint8_t pixels = svrshrnt_n_u16(svrshrnb_n_u16(even, 4), odd, 4);
                svst1_u8(svwhilelt_b8(0, 2 * count), out + 2 * i, pixels);
            }
            return out;
        }

        //-------------------------------------------------------------------------------------------------

        template<class T> SIMD_INLINE svuint8_t JpegYuvToBlue(const svuint8_t& y, const svuint8_t& u)
        {
            return PackSatIntI16ToU8(
                YuvToBlue16<T>(AdjustYLo<T>(y), AdjustUVLo<T>(u)),
                YuvToBlue16<T>(AdjustYHi<T>(y), AdjustUVHi<T>(u)));
        }

        template<class T> SIMD_INLINE svuint8_t JpegYuvToGreen(const svuint8_t& y, const svuint8_t& u, const svuint8_t& v)
        {
            return PackSatIntI16ToU8(
                YuvToGreen16<T>(AdjustYLo<T>(y), AdjustUVLo<T>(u), AdjustUVLo<T>(v)),
                YuvToGreen16<T>(AdjustYHi<T>(y), AdjustUVHi<T>(u), AdjustUVHi<T>(v)));
        }

        template<class T> SIMD_INLINE svuint8_t JpegYuvToRed(const svuint8_t& y, const svuint8_t& v)
        {
            return PackSatIntI16ToU8(
                YuvToRed16<T>(AdjustYLo<T>(y), AdjustUVLo<T>(v)),
                YuvToRed16<T>(AdjustYHi<T>(y), AdjustUVHi<T>(v)));
        }

        SIMD_INLINE void JpegYuvToBgr(const uint8_t* y, const uint8_t* u, const uint8_t* v, uint8_t* bgr)
        {
            const svbool_t body = svptrue_b8();
            const size_t A = svcntb();
            svuint8_t _y = svld1_u8(body, y);
            svuint8_t _u = svld1_u8(body, u);
            svuint8_t _v = svld1_u8(body, v);
            svuint8_t blue = JpegYuvToBlue<Base::Trect871>(_y, _u);
            svuint8_t green = JpegYuvToGreen<Base::Trect871>(_y, _u, _v);
            svuint8_t red = JpegYuvToRed<Base::Trect871>(_y, _v);
            svst3_u8(body, bgr, svcreate3_u8(blue, green, red));
            (void)A;
        }

        SIMD_INLINE void JpegYuvToRgb(const uint8_t* y, const uint8_t* u, const uint8_t* v, uint8_t* rgb)
        {
            const svbool_t body = svptrue_b8();
            svuint8_t _y = svld1_u8(body, y);
            svuint8_t _u = svld1_u8(body, u);
            svuint8_t _v = svld1_u8(body, v);
            svuint8_t blue = JpegYuvToBlue<Base::Trect871>(_y, _u);
            svuint8_t green = JpegYuvToGreen<Base::Trect871>(_y, _u, _v);
            svuint8_t red = JpegYuvToRed<Base::Trect871>(_y, _v);
            svst3_u8(body, rgb, svcreate3_u8(red, green, blue));
        }

        SIMD_INLINE void JpegYuvToBgra(const uint8_t* y, const uint8_t* u, const uint8_t* v, svuint8_t alpha, uint8_t* bgra)
        {
            const svbool_t body = svptrue_b8();
            svuint8_t _y = svld1_u8(body, y);
            svuint8_t _u = svld1_u8(body, u);
            svuint8_t _v = svld1_u8(body, v);
            svuint8_t blue = JpegYuvToBlue<Base::Trect871>(_y, _u);
            svuint8_t green = JpegYuvToGreen<Base::Trect871>(_y, _u, _v);
            svuint8_t red = JpegYuvToRed<Base::Trect871>(_y, _v);
            svst4_u8(body, bgra, svcreate4_u8(blue, green, red, alpha));
        }

        SIMD_INLINE void JpegYuvToRgba(const uint8_t* y, const uint8_t* u, const uint8_t* v, svuint8_t alpha, uint8_t* rgba, svbool_t body)
        {
            svuint8_t _y = svld1_u8(body, y);
            svuint8_t _u = svld1_u8(body, u);
            svuint8_t _v = svld1_u8(body, v);
            svuint8_t blue = JpegYuvToBlue<Base::Trect871>(_y, _u);
            svuint8_t green = JpegYuvToGreen<Base::Trect871>(_y, _u, _v);
            svuint8_t red = JpegYuvToRed<Base::Trect871>(_y, _v);
            svst4_u8(body, rgba, svcreate4_u8(red, green, blue, alpha));
        }

        static void JpegYuvToRgbRow(uint8_t* out, const uint8_t* y, const uint8_t* u, const uint8_t* v, int count, int step)
        {
            if (step == 4)
            {
                svuint8_t alpha = svdup_n_u8(255);
                for (int i = 0; i < count; i += (int)svcntb())
                    JpegYuvToRgba(y + i, u + i, v + i, alpha, out + 4 * i, svwhilelt_b8(i, count));
            }
            else
            {
                for (int i = 0; i < count; ++i, out += step)
                    Base::YuvToRgba<Base::Trect871>(y[i], u[i], v[i], 255, out);
            }
        }

        void JpegYuv420pToBgr(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* bgr, size_t bgrStride, SimdYuvType)
        {
            size_t hL = height - 1, w2 = (width + 1) / 2, A = svcntb(), wA = AlignLoAny(width, A);
            Array8u buf(width * 2 + 6);
            uint8_t* bu = buf.data, * bv = buf.data + width + 3;
            for (size_t row = 0; row < height; ++row)
            {
                int odd = row & 1;
                JpegResampleRowHv2(bu, u, odd ? (row == hL ? u : u + uStride) : (row == 0 ? u : u - uStride), (int)w2, 0);
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + vStride) : (row == 0 ? v : v - vStride), (int)w2, 0);
                for (size_t col = 0; col < wA; col += A)
                    JpegYuvToBgr(y + col, bu + col, bv + col, bgr + col * 3);
                for (size_t col = wA; col < width; ++col)
                    Base::YuvToBgr<Base::Trect871>(y[col], bu[col], bv[col], bgr + col * 3);
                y += yStride;
                bgr += bgrStride;
                if (odd)
                {
                    u += uStride;
                    v += vStride;
                }
            }
        }

        void JpegYuv420pToRgb(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* rgb, size_t rgbStride, SimdYuvType)
        {
            size_t hL = height - 1, w2 = (width + 1) / 2, A = svcntb(), wA = AlignLoAny(width, A);
            Array8u buf(width * 2 + 6);
            uint8_t* bu = buf.data, * bv = buf.data + width + 3;
            for (size_t row = 0; row < height; ++row)
            {
                int odd = row & 1;
                JpegResampleRowHv2(bu, u, odd ? (row == hL ? u : u + uStride) : (row == 0 ? u : u - uStride), (int)w2, 0);
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + vStride) : (row == 0 ? v : v - vStride), (int)w2, 0);
                for (size_t col = 0; col < wA; col += A)
                    JpegYuvToRgb(y + col, bu + col, bv + col, rgb + col * 3);
                for (size_t col = wA; col < width; ++col)
                    Base::YuvToRgb<Base::Trect871>(y[col], bu[col], bv[col], rgb + col * 3);
                y += yStride;
                rgb += rgbStride;
                if (odd)
                {
                    u += uStride;
                    v += vStride;
                }
            }
        }

        void JpegYuv420pToBgra(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* bgra, size_t bgraStride, uint8_t alpha, SimdYuvType)
        {
            size_t hL = height - 1, w2 = (width + 1) / 2, A = svcntb(), wA = AlignLoAny(width, A);
            Array8u buf(width * 2 + 6);
            uint8_t* bu = buf.data, * bv = buf.data + width + 3;
            svuint8_t a = svdup_n_u8(alpha);
            for (size_t row = 0; row < height; ++row)
            {
                int odd = row & 1;
                JpegResampleRowHv2(bu, u, odd ? (row == hL ? u : u + uStride) : (row == 0 ? u : u - uStride), (int)w2, 0);
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + vStride) : (row == 0 ? v : v - vStride), (int)w2, 0);
                for (size_t col = 0; col < wA; col += A)
                    JpegYuvToBgra(y + col, bu + col, bv + col, a, bgra + col * 4);
                for (size_t col = wA; col < width; ++col)
                    Base::YuvToBgra<Base::Trect871>(y[col], bu[col], bv[col], alpha, bgra + col * 4);
                y += yStride;
                bgra += bgraStride;
                if (odd)
                {
                    u += uStride;
                    v += vStride;
                }
            }
        }

        void JpegYuv420pToRgba(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride, size_t width, size_t height, uint8_t* rgba, size_t rgbaStride, uint8_t alpha, SimdYuvType)
        {
            size_t hL = height - 1, w2 = (width + 1) / 2, A = svcntb(), wA = AlignLoAny(width, A);
            Array8u buf(width * 2 + 6);
            uint8_t* bu = buf.data, * bv = buf.data + width + 3;
            svuint8_t a = svdup_n_u8(alpha);
            for (size_t row = 0; row < height; ++row)
            {
                int odd = row & 1;
                JpegResampleRowHv2(bu, u, odd ? (row == hL ? u : u + uStride) : (row == 0 ? u : u - uStride), (int)w2, 0);
                JpegResampleRowHv2(bv, v, odd ? (row == hL ? v : v + vStride) : (row == 0 ? v : v - vStride), (int)w2, 0);
                for (size_t col = 0; col < wA; col += A)
                    JpegYuvToRgba(y + col, bu + col, bv + col, a, rgba + col * 4, svptrue_b8());
                for (size_t col = wA; col < width; ++col)
                    Base::YuvToRgba<Base::Trect871>(y[col], bu[col], bv[col], alpha, rgba + col * 4);
                y += yStride;
                rgba += rgbaStride;
                if (odd)
                {
                    u += uStride;
                    v += vStride;
                }
            }
        }

        //-------------------------------------------------------------------------------------------------

        ImageJpegLoader::ImageJpegLoader(const ImageLoaderParam& param)
            : Neon::ImageJpegLoader(param)
        {
            if (svcntb() <= 16)
                return;
            _context->resampleRowHv2 = JpegResampleRowHv2;
            _context->yuvToRgbRow = JpegYuvToRgbRow;
            switch (_param.format)
            {
            case SimdPixelFormatGray8:
                _context->rgbaToAny = Sve2::RgbaToGray;
                break;
            case SimdPixelFormatBgr24:
                _context->yuv444pToBgr = Sve2::Yuv444pToBgrV2;
                _context->yuv420pToBgr = Sve2::JpegYuv420pToBgr;
                _context->rgbaToAny = Sve2::BgraToRgb;
                break;
            case SimdPixelFormatBgra32:
                _context->yuv444pToBgra = Sve2::Yuv444pToBgraV2;
                _context->yuv420pToBgra = Sve2::JpegYuv420pToBgra;
                _context->rgbaToAny = Sve2::BgraToRgba;
                break;
            case SimdPixelFormatRgb24:
                _context->yuv444pToBgr = Sve2::Yuv444pToRgbV2;
                _context->yuv420pToBgr = Sve2::JpegYuv420pToRgb;
                _context->rgbaToAny = Sve2::BgraToBgr;
                break;
            case SimdPixelFormatRgba32:
                _context->yuv444pToBgra = Sve2::Yuv444pToRgbaV2;
                _context->yuv420pToBgra = Sve2::JpegYuv420pToRgba;
                break;
            default:
                break;
            }
        }
    }
#endif
}
