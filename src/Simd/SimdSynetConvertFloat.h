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
#ifndef __SimdSynetConvertFloat_h__
#define __SimdSynetConvertFloat_h__

#include "Simd/SimdBFloat16.h"
#include "Simd/SimdFloat16.h"

namespace Simd
{
    namespace Base
    {
        template <class S, class D> SIMD_INLINE D ConvertFloat(const S& src)
        {
            return (D)src;
        }

        template <> SIMD_INLINE float ConvertFloat(const uint16_t& src)
        {
            return BFloat16ToFloat32(src);
        }

        template <> SIMD_INLINE uint16_t ConvertFloat(const float& src)
        {
            return Float32ToBFloat16(src);
        }

        template <> SIMD_INLINE float ConvertFloat(const int16_t& src)
        {
            return Float16ToFloat32((uint16_t)src);
        }

        template <> SIMD_INLINE int16_t ConvertFloat(const float& src)
        {
            return (int16_t)Float32ToFloat16(src);
        }
    }
}

#endif
