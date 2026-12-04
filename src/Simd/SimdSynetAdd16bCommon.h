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
#ifndef __SimdSynetAdd16bCommon_h__
#define __SimdSynetAdd16bCommon_h__

#include "Simd/SimdSynetConvertFloat.h"

namespace Simd
{
    namespace Base
    {
        template <typename A, typename B, typename D> void Add16b(const A& a, const B& b, D& dst)
        {
            float _a = ConvertFloat<A, float>(a);
            float _b = ConvertFloat<B, float>(b);
            dst = ConvertFloat<float, D>(_a + _b);
        }

        template <typename S, typename D> void NormBias16b(const S& src, float norm, float bias, D& dst)
        {
            float _src = ConvertFloat<S, float>(src);
            dst = ConvertFloat<float, D>(_src * norm + bias);
        }

        template <typename S, typename D> void Norm16b(const S& src, float norm, D& dst)
        {
            float _src = ConvertFloat<S, float>(src);
            dst = ConvertFloat<float, D>(_src * norm);
        }

        template <typename S, typename D> void Bias16b(const S& src, float bias, D& dst)
        {
            float _src = ConvertFloat<S, float>(src);
            dst = ConvertFloat<float, D>(_src + bias);
        }
    }
}

#endif
