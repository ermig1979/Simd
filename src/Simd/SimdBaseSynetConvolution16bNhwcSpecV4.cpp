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
#include "Simd/SimdSynet.h"
#include "Simd/SimdBFloat16.h"

namespace Simd
{
#if defined(SIMD_SYNET_ENABLE)
    namespace Base
    {
        SynetConvolution16bNhwcSpecV4::SynetConvolution16bNhwcSpecV4(const ConvParam& p)
            : SynetConvolution16b(p)
        {
            _preprocess = 0;
            _convolution = 0;
        }

        String SynetConvolution16bNhwcSpecV4::Desc() const
        {
            std::stringstream desc;
            desc << Ext() << "::NhwcSpecV4";
            if (_param.dstW < 32)
                desc << "-n";
            return desc.str();
        }

        void SynetConvolution16bNhwcSpecV4::SetAlgParam()
        {
            const ConvParam& p = _param;
            AlgParam& a = _alg;

            a.srcH = p.srcH + p.padY + p.padH;
            a.srcW = p.srcW + p.padX + p.padW;
            a.srcC = AlignHi(p.srcC, 32);
            a.bufS = a.srcH * a.srcW * a.srcC;
            a.srcOffs.Resize(p.kernelY * p.kernelX * (a.srcC / 32));
            for (size_t y = 0, i = 0; y < p.kernelY; ++y)
                for (size_t x = 0; x < p.kernelX; ++x)
                    for (size_t c = 0; c < a.srcC; c += 32)
                        a.srcOffs[i++] = (y * a.srcW + x) * a.srcC + c;
            a.weightStep = a.srcOffs.size * 1024;
            a.elem = _elemD;

            _stepS = p.srcH * p.srcW * p.srcC * _elemS;
            _stepD = p.dstH * p.dstW * p.dstC * _elemD;
        }

        size_t SynetConvolution16bNhwcSpecV4::ExternalBufferSize() const
        {
            return _alg.bufS * sizeof(uint16_t);
        }

        size_t SynetConvolution16bNhwcSpecV4::InternalBufferSize() const
        {
            return SynetConvolution16b::InternalBufferSize() + _alg.srcOffs.RawSize();
        }

        void SynetConvolution16bNhwcSpecV4::SetParams(const float* weight, const float* bias, const float* params)
        {
            SetWeight(weight);
            SynetConvolution16b::SetBias(bias, 32);
            SynetConvolution16b::SetParams(params, 32);
        }

        void SynetConvolution16bNhwcSpecV4::SetWeight(const float* weight)
        {
            const ConvParam& p = _param;
            const AlgParam& a = _alg;
            _weight.Resize(a.weightStep * (AlignHi(p.dstC, 32) / 32), true);
            uint16_t* dst = _weight.data;
            for (size_t oc0 = 0; oc0 < p.dstC; oc0 += 32)
            {
                for (size_t y = 0; y < p.kernelY; ++y)
                {
                    for (size_t x = 0; x < p.kernelX; ++x)
                    {
                        for (size_t ic0 = 0; ic0 < a.srcC; ic0 += 32)
                        {
                            for (size_t tile = 0; tile < 2; ++tile)
                            {
                                for (size_t pair = 0; pair < 16; ++pair)
                                {
                                    for (size_t n = 0; n < 16; ++n)
                                    {
                                        size_t c0 = ic0 + pair * 2;
                                        size_t o = oc0 + tile * 16 + n;
                                        size_t kc = (y * p.kernelX + x) * p.srcC;
                                        if (c0 < p.srcC && o < p.dstC)
                                            *dst++ = Float32ToBFloat16(weight[(kc + c0) * p.dstC + o]);
                                        else
                                            *dst++ = 0;
                                        if (c0 + 1 < p.srcC && o < p.dstC)
                                            *dst++ = Float32ToBFloat16(weight[(kc + c0 + 1) * p.dstC + o]);
                                        else
                                            *dst++ = 0;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        void SynetConvolution16bNhwcSpecV4::Forward(const uint8_t* src, uint8_t* buf8, uint8_t* dst)
        {
            const ConvParam& p = _param;
            const AlgParam& a = _alg;
            buf8 = Buffer(buf8);
            uint16_t* buf = Allocate<uint16_t>(buf8, a.bufS);
            for (size_t b = 0; b < p.batch; ++b)
            {
                _preprocess(src, p, a, buf);
                _convolution(buf, p, a, _weight.data, _bias.data, _params.data, dst);
                src += _stepS;
                dst += _stepD;
            }
        }

        bool SynetConvolution16bNhwcSpecV4::Preferable(const ConvParam& p)
        {
            if (p.trans == 0 || p.group != 1 || !p.IsDilation(1) || !p.IsStride(1) || p.IsKernel(1) || p.srcC < 32 || p.dstC < 32)
                return false;
            const size_t srcC = AlignHi(p.srcC, 32);
            const size_t dstC = AlignHi(p.dstC, 32);
            const size_t K = p.kernelY * p.kernelX * srcC;
            if (K < 768)
            {
                // Xeon Gold 5412U: full 32-position tiles save 8-9% with at least two rows and 64 outputs.
                if ((p.dstW != 32 && p.dstW != 64) || p.dstH < 2 || p.dstC < 64)
                    return false;
                // FP32 channel tails and two short rows need more K steps to amortize preprocessing.
                const bool tail32f = p.srcT == SimdTensorData32f && p.srcC != srcC;
                const bool shortRows = p.dstW == 32 && p.dstH == 2;
                const size_t minK = tail32f || shortRows ? 576 : (p.dstW == 32 ? 480 : 384);
                if (K < minK)
                    return false;
            }
            if (p.batch == 1)
            {
                // Xeon Gold 5412U: at widths 16 and 32 SpecV4 saves 9% when SpecV5 computes extra positions.
                if ((p.dstW != 16 && p.dstW != 32) || !(p.IsKernel(3) || p.IsKernel(5) || p.IsKernel(7)))
                    return false;
                const size_t srcW = p.srcW + Simd::Max(p.padX, p.padW);
                const size_t work5 = AlignHi((p.dstH - 1) * srcW + p.dstW, 32);
                return p.dstH * p.dstW < work5 && dstC <= (768 * 1024) / K;
            }
            // Wide rows reload the weight panel, so keep BF16 weights within 1.5 MiB.
            if (p.dstW < 32)
                return p.dstW >= 10 && K <= 16 * 1024;
            return dstC <= (768 * 1024) / K;
        }
    }
#endif
}
