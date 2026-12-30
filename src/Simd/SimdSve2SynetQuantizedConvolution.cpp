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
#include "Simd/SimdSynetQuantizedConvolution.h"
#include "Simd/SimdSynetQuantizeLinear.h"
#include "Simd/SimdSynetConvolution8iCommon.h"
#include "Simd/SimdSynet.h"
#include "Simd/SimdMath.h"
#include "Simd/SimdBase.h"
#include "Simd/SimdCpu.h"
#include "Simd/SimdLog.h"

namespace Simd
{
#if defined(SIMD_SVE2_ENABLE) && defined(SIMD_SYNET_ENABLE)
    namespace Sve2
    {
        void* SynetQuantizedConvolutionInit(size_t batch, const SimdConvolutionParameters* conv)
        {
            ConvParam param(batch, conv);
            if (!ValidQuantized(param))
                return NULL;
            else if (SynetQuantizedConvolutionNhwcDepthwiseV3::Preferable(param, svcntw()))
                return new SynetQuantizedConvolutionNhwcDepthwiseV3(param);
            else if (SynetQuantizedConvolutionNhwcDepthwiseV2::Preferable(param, svcntw()))
                return new SynetQuantizedConvolutionNhwcDepthwiseV2(param);
            else if (SynetQuantizedConvolutionNhwcDepthwiseV1::Preferable(param, svcntw()))
                return new SynetQuantizedConvolutionNhwcDepthwiseV1(param);
            else if (SynetQuantizedConvolutionNhwcDepthwiseV0::Preferable(param, svcntw()))
                return new SynetQuantizedConvolutionNhwcDepthwiseV0(param);
            else if (Base::SynetQuantizedConvolutionNhwcGroup::Preferable(param))
                return Base::SynetQuantizedConvolutionNhwcGroup::Create<SynetQuantizedConvolutionNhwcSpecV0, SynetQuantizedConvolutionNhwcGemmV0>(param, svcntw());
            else if (SynetQuantizedConvolutionNhwcSpecV0::Preferable(param))
                return new SynetQuantizedConvolutionNhwcSpecV0(param);
            else if (SynetQuantizedConvolutionNhwcGemmV0::Preferable(param))
                return new SynetQuantizedConvolutionNhwcGemmV0(param);
            else if (SynetQuantizedConvolutionNchwGemm::Preferable(param))
                return new SynetQuantizedConvolutionNchwGemm(param);
#if defined(SIMD_NEON_ENABLE)
            else
                return Neon::SynetQuantizedConvolutionInit(batch, conv);
#else
            else
                return Base::SynetQuantizedConvolutionInit(batch, conv);
#endif
        }
    }
#endif
}
