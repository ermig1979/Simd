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
#include "Simd/SimdSynetConvolution16b.h"

namespace Simd
{
#if (defined(SIMD_AMXBF16_ENABLE) || (defined(SIMD_AVX512BW_ENABLE) && defined(SIMD_AMX_EMULATE)))
    namespace AmxBf16
    {
        void* SynetConvolution16bInit(size_t batch, const SimdConvolutionParameters* conv, SimdSynetCompatibilityType compatibility)
        {
            ConvParam param(batch, conv, compatibility);
            if (!param.Valid(SimdTensorData32f, SimdTensorData16b))
                return NULL;
            if (SynetConvolution16bNhwcGemmV3::Preferable(param))
                return new AmxBf16::SynetConvolution16bNhwcGemmV3(param);
            if (SynetConvolution16bNhwcSpecV5::Preferable(param))
                return new AmxBf16::SynetConvolution16bNhwcSpecV5(param);
            if (SynetConvolution16bNhwcSpecV4::Preferable(param))
                return new AmxBf16::SynetConvolution16bNhwcSpecV4(param);
            if (SynetConvolution16bNhwcSpecV3::Preferable(param))
                return new AmxBf16::SynetConvolution16bNhwcSpecV3(param);
            if (SynetConvolution16bNhwcSpecV0::Preferable(param))
                return new AmxBf16::SynetConvolution16bNhwcSpecV0(param);
            if (SynetConvolution16bNhwcGemmV2::Preferable(param))
                return new AmxBf16::SynetConvolution16bNhwcGemmV2(param);
            if (SynetConvolution16bNhwcGemmV1::Preferable(param))
                return new AmxBf16::SynetConvolution16bNhwcGemmV1(param);
            if (Base::SynetConvolution16bNhwcGemmV0::Preferable(param))
                return new Avx512bw::SynetConvolution16bNhwcGemmV0(param);
            if (SynetConvolution16bNchwGemm::Preferable(param))
                return new AmxBf16::SynetConvolution16bNchwGemm(param);
            if (Base::SynetConvolution16bNhwcDepthwise::Preferable(param))
                return new Avx512bw::SynetConvolution16bNhwcDepthwise(param);
            return new Base::SynetConvolution16bGemm(param);
        }
    }
#endif
}
