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
#include "Simd/SimdBase.h"
#include "Simd/SimdBFloat16.h"
#include "Simd/SimdCpu.h"

namespace Simd
{
#if defined(SIMD_SYNET_ENABLE)
    namespace Base
    {
        SynetConvolution16bNhwcSpecV5::SynetConvolution16bNhwcSpecV5(const ConvParam& p)
            : SynetConvolution16b(p)
        {
            _preprocess = 0;
            _bodyConv = 0;
            _lastConv = 0;
            SetAlgParam();
        }

        void SynetConvolution16bNhwcSpecV5::SetAlgParam()
        {
            const ConvParam& p = _param;
            AlgParam& a = _alg;

            a.F = 16;
            a.microD = 32;
            a.microS = 32;
            a.microC = 32;
            a.srcC = AlignHi(p.srcC, a.microC);
            a.padV = Simd::Max(p.padY, p.padH);
            a.padH = Simd::Max(p.padX, p.padW);
            a.srcH = p.srcH + a.padV;
            a.srcW = p.srcW + a.padH;
            a.dstC = AlignHi(p.dstC, a.microD);
            a.kA = p.kernelX * p.kernelY;
            a.K = a.srcC * a.kA;
            a.padE = a.srcW * a.padV + a.padH * Simd::Max<size_t>(1, a.padV);

            // Consecutive kernel columns overlap. Count distinct input positions for 32 outputs.
            size_t span = a.microS + (p.kernelX - 1) * p.dilationX;
            size_t window = span + (p.kernelY - 1) * Simd::Min(span, a.srcW * p.dilationY);
            size_t budget = Base::AlgCacheL1() * 3 / 4;
            a.macroC = Simd::RestrictRange(AlignLo(budget / window / sizeof(uint16_t), a.microC), a.microC, a.srcC);
            // Only one spatial tile of partial sums is live across input channel blocks.
            a.bufD = a.microS * (a.macroC < a.srcC ? a.dstC : a.microD);
            a.elem = _elemD;
            a.bufS = (a.srcH * a.srcW + a.padE + a.microS) * a.srcC;

            _stepS = p.srcH * p.srcW * p.srcC * _elemS;
            _stepD = p.dstH * p.dstW * p.dstC * _elemD;

            int dX = (int)a.microC, dY = (int)a.srcW * dX, dC = int(a.srcH * a.srcW + a.padE) * dX;
            _srcOffs.Resize(DivHi(a.K, a.microC));
            for (size_t c = 0, offsS = 0, i = 0; c < a.srcC; c += dX, offsS += dC)
                for (size_t y = 0, offsY = offsS; y < p.kernelY; y += 1, offsY += dY * p.dilationY)
                    for (size_t offsX = offsY, endX = offsY + p.kernelX * dX * p.dilationX; offsX < endX; offsX += dX * p.dilationX, i++)
                        _srcOffs[i] = (int)offsX;

            size_t dstS = (p.dstH - 1) * a.srcW + p.dstW;
            _dstMask.Resize(AlignHi(dstS, a.microS), true);
            for (size_t y = 0; y < p.dstH; ++y)
                for (size_t x = 0; x < p.dstW; ++x)
                    _dstMask[y * a.srcW + x] = -1;

            _nK.Resize(DivHi(a.srcC, a.macroC));
            for (size_t o = 0, c = 0; o < _nK.size; o++, c += a.macroC)
            {
                size_t macroC = Simd::Min(a.srcC, c + a.macroC) - c;
                _nK[o] = int(DivHi(macroC, a.microC) * a.kA);
            }
            if (_nK.size > 1 && _nK[_nK.size - 1] < _nK[_nK.size - 2])
                Simd::Swap(_nK[_nK.size - 1], _nK[_nK.size - 2]);

            _miDstOffs.Resize(_dstMask.size / a.microS);
            _miDstOffs[0] = 0;
            for (size_t i = 1; i < _miDstOffs.size; ++i)
            {
                _miDstOffs[i] = _miDstOffs[i - 1];
                for (size_t j = (i - 1) * a.microS, m = i * a.microS; j < m; ++j)
                    if (_dstMask[j])
                        _miDstOffs[i]++;
            }
        }

        size_t SynetConvolution16bNhwcSpecV5::ExternalBufferSize() const
        {
            const AlgParam& a = _alg;
            return a.bufS * sizeof(uint16_t) + a.bufD * sizeof(float);
        }

        void SynetConvolution16bNhwcSpecV5::SetParams(const float* weight, const float* bias, const float* params)
        {
            SetWeight(weight);
            SynetConvolution16b::SetBias(bias, _alg.microD);
            SynetConvolution16b::SetParams(params, _alg.microD);
        }

        void SynetConvolution16bNhwcSpecV5::SetWeight(const float* weight)
        {
            const ConvParam& p = _param;
            const AlgParam& a = _alg;
            _weight.Resize(a.K * a.dstC, true);
            uint16_t* dst = _weight.data;
            const size_t microC = a.microC, F = a.F;
            for (size_t mad = 0; mad < p.dstC; mad += F)
            {
                for (size_t mac = 0; mac < p.srcC; mac += microC)
                {
                    for (size_t k = 0; k < a.kA; k++)
                    {
                        for (size_t c = 0; c < microC; c += 2)
                        {
                            size_t offset = (k * p.srcC + mac + c) * p.dstC + mad;
                            for (size_t d = 0; d < F; ++d)
                            {
                                for (size_t i = 0; i < 2; ++i)
                                {
                                    if (mad + d < p.dstC && mac + c + i < p.srcC)
                                        *(dst++) = Float32ToBFloat16(weight[offset + i * p.dstC + d]);
                                    else
                                        *(dst++) = 0;
                                }
                            }
                        }
                    }
                }
            }
        }

        void SynetConvolution16bNhwcSpecV5::Forward(const uint8_t* src, uint8_t* buf8, uint8_t* dst)
        {
            const ConvParam& p = _param;
            const AlgParam& a = _alg;
            buf8 = Buffer(buf8);
            uint16_t* tmp = Allocate<uint16_t>(buf8, a.bufS);
            float* sum = Allocate<float>(buf8, a.bufD);
            size_t start = (a.padV - p.padY) * a.srcW + a.padH - p.padX;
            for (size_t b = 0; b < p.batch; ++b)
            {
                _preprocess(src, p, a, tmp);
                for (size_t i = 0; i < _dstMask.size; i += a.microS)
                {
                    const uint16_t* input = tmp + (start + i) * a.microC;
                    const uint16_t* weight = _weight.data;
                    const int* offs = _srcOffs.data;
                    for (size_t k = 0; k < _nK.size; ++k)
                    {
                        size_t nK = _nK[k];
                        if (k + 1 == _nK.size)
                        {
                            const int* out = _miDstOffs.data + i / a.microS;
                            _lastConv(input, p, a, offs, nK, k == 0, weight, sum, _bias.data,
                                _params.data, _dstMask.data + i, dst + *out * p.dstC * a.elem);
                        }
                        else
                            _bodyConv(input, p, a, offs, nK, k == 0, weight, sum);
                        offs += nK;
                        weight += nK * a.microC * a.F;
                    }
                }
                src += _stepS;
                dst += _stepD;
            }
        }

        bool SynetConvolution16bNhwcSpecV5::Preferable(const ConvParam& p)
        {
            // The short epilogue needs at least two K steps per input channel block.
            if (p.trans == 0 || p.group != 1 || !p.IsStride(1) || p.IsKernel(1) ||
                p.dstH * p.dstW < 16 || p.srcC < 32 || p.dstC < 32)
                return false;
            // Adjacent rows share their horizontal padding. Output rows must not overlap.
            const size_t srcW = p.srcW + Simd::Max(p.padX, p.padW);
            if (p.dstW > srcW)
                return false;
            const size_t srcC = AlignHi(p.srcC, 32);
            const size_t dstC = AlignHi(p.dstC, 32);
            const size_t area = p.kernelY * p.kernelX;
            const bool spec4 = SynetConvolution16bNhwcSpecV4::Preferable(p);
            if (p.batch == 1 && spec4)
                return false;
            // Xeon Gold 5412U: even one output block pays off for 5x5 and 7x7 against SpecV3.
            if ((srcC == 32 && dstC < 96) || (srcC == 64 && dstC < 64))
            {
                if (spec4 || !(p.IsKernel(5) || p.IsKernel(7)))
                    return false;
            }
            const size_t dstS = (p.dstH - 1) * srcW + p.dstW;
            const size_t work5 = AlignHi(dstS, 32);
            const bool bf16 = p.srcT == SimdTensorData16b && p.dstT == SimdTensorData16b;
            const bool shortBf16 = bf16 && area <= 3;
            if (dstS <= 96 && ((srcC == 32 && (p.IsKernel(3) || area < 9)) ||
                (srcC == 64 && shortBf16 && p.batch > 1)) && SynetConvolution16bNhwcSpecV3::Preferable(p))
            {
                // Xeon Gold 5412U: SpecV3 saves 12% on BF16 by finishing with a 16-position tail.
                if (p.IsKernel(3) && p.batch == 1 && dstC <= 128 && bf16 && dstS > 32 && dstS <= 48)
                    return false;
                if (p.batch > 1)
                {
                    const size_t srcH = p.srcH + Simd::Max(p.padY, p.padH);
                    const size_t image = srcH * srcW;
                    // SpecV3 packs the full batch in half of L2. On Xeon Gold 5412U short BF16 kernels
                    // need over 10% fewer positions for 32 inputs and over 30% fewer for 64 inputs.
                    if (p.batch <= Base::AlgCacheL2() / 2 / sizeof(uint16_t) / srcC / image)
                    {
                        const size_t work3 = AlignHi((p.batch - 1) * image + dstS, 16);
                        const size_t threshold = shortBf16 ? (srcC == 32 ? 9 : 7) : 8;
                        if (10 * work3 < threshold * p.batch * work5)
                            return false;
                    }
                }
            }
            if (spec4)
            {
                const size_t work4 = AlignHi(p.dstW, 16) * p.dstH;
                // Xeon Gold 5412U: short kernels save 24% when SpecV5 skips at least a quarter of the work.
                if (area < 9 && (p.dstW >= 32 || 4 * work5 > 3 * work4))
                    return false;
                if (srcC >= 96 && (p.dstW == 16 || p.dstW == 32))
                    return false;
                // SpecV4 wins with fewer positions for 7x7 and for 5x5 with at least 64 inputs.
                if (p.dstW <= 32 && work4 < work5)
                {
                    if (p.IsKernel(7) || (p.IsKernel(5) && srcC >= 64))
                        return false;
                    if (p.IsKernel(5) && p.srcT != SimdTensorData32f && 10 * work4 <= 9 * work5)
                        return false;
                }
            }
            // Xeon Gold 5412U: one spatial tile scans weights only once (15-20% faster even above L2).
            if (dstS <= 32)
                return true;
            // Repeated weight scans slow down above 3/4 of L2, or 1/2 for large input panels.
            const size_t limit = Base::AlgCacheL2() * (srcC > 320 ? 2 : 3) / 4;
            return dstC <= limit / sizeof(uint16_t) / (srcC * area);
        }
    }
#endif
}
