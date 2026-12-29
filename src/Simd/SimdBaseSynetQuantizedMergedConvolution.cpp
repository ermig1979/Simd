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
#include "Simd/SimdSynetQuantizedMergedConvolution.h"
#include "Simd/SimdSynetQuantizeLinear.h"
#include "Simd/SimdSynetConvolution8iCommon.h"
#include "Simd/SimdSynetQuantizedAddCommon.h"
#include "Simd/SimdFmadd.h"
#include "Simd/SimdSynet.h"
#include "Simd/SimdMath.h"
#include "Simd/SimdBase.h"
#include "Simd/SimdCpu.h"
#include "Simd/SimdLog.h"

namespace Simd
{
#if defined(SIMD_SYNET_ENABLE)
    SynetQuantizedMergedConvolutionInt::SynetQuantizedMergedConvolutionInt(const MergConvParam& p)
        : _param(p)
#if defined(SIMD_PERFORMANCE_STATISTIC) && (defined(NDEBUG) || defined(SIMD_PERF_STAT_IN_DEBUG))
        , _perf(NULL)
#endif
    {
        _count = p.count;
        _batch = p.conv[0].batch;
        _merge = 1;
        const ConvParam& beg = p.conv[0], &end = p.conv[p.count - 1];
        _sizeS = beg.srcC * beg.srcH * beg.srcW;
        _sizeD = end.dstC * end.dstH * end.dstW;
    }

    uint8_t* SynetQuantizedMergedConvolutionInt::Buffer(uint8_t* buffer)
    {
        if (buffer)
            return buffer;
        else
        {
            _buffer.Resize(ExternalBufferSize());
            return _buffer.data;
        }
    }

    size_t SynetQuantizedMergedConvolutionInt::ExternalBufferSize() const
    {
        size_t size = SIMD_ALIGN;
        return size;
    }

    size_t SynetQuantizedMergedConvolutionInt::InternalBufferSize() const
    {
        size_t size = _buffer.RawSize() + _dwSrcZero.RawSize();
        for(size_t c = 0; c < _count; ++c)
            size += _weight[c].RawSize() + _bias[c].RawSize() + _norm[c].RawSize();
        return size;
    }

    void SynetQuantizedMergedConvolutionInt::SetParams(const float* ioScale, const uint8_t* ioZero, const int8_t* const* weight, const float* const* weightScale, const int32_t* const* bias)
    {
        const MergConvParam& p = _param;
        for (size_t i = 0, n = p.count + (p.add ? 1 : 0); i <= n; ++i)
        {
            _ioScale[i] = ioScale[i];
            _ioZero[i] = ioZero[i];
        }
        for (size_t c = 0; c < p.count; ++c)
        {
            if (p.conv[c].IsDepthwise())
            {
                SetDepthwise(weight[c], p.conv[c], _weight[c]);
                SetZero(ioZero[c], p.conv[c], _dwSrcZero);
            }
            else
            {
                if(c == 0)
                    SetInput(weight[c], p.conv[c], _weight[c]);
                else
                    SetOutput(weight[c], p.conv[c], _weight[c]);
            }

            SetBias(weight[c], bias[c], ioZero[c], p.conv[c], _bias[c]);

            SetNorm(weightScale[c], ioScale[c], ioScale[c + 1], p.conv[c], _norm[c]);
        }
        if (p.add)
        {
            assert(p.count == 3 && p.conv[0].srcC == p.conv[2].dstC && p.conv[0].srcH == p.conv[2].dstH && p.conv[0].srcW == p.conv[2].dstW);
            int a = p.add == 1 ? 3 : 0, b = 3 - a;
            _aNorm = ioScale[a] / ioScale[4];
            _bNorm = ioScale[b] / ioScale[4];
            _term = float(ioZero[4]) - Base::Fmadd<false>(_aNorm, float(ioZero[a]), _bNorm * float(ioZero[b]));
        }
    }

    void SynetQuantizedMergedConvolutionInt::SetBias(const int8_t* weight, const int32_t* bias, int32_t zero, const ConvParam& p, Array32i& dst)
    {
        if (bias)
            dst.Assign(bias, p.dstC);
        else
            dst.Resize(p.dstC, true);
        size_t K = p.kernelY * p.kernelX * p.srcC / p.group, D = p.dstC;
        for (size_t d = 0; d < D; ++d)
            for (size_t k = 0; k < K; ++k)
                dst[d] -= weight[k * D + d] * zero;
    }

    void SynetQuantizedMergedConvolutionInt::SetNorm(const float* weightScale, float srcScale, float dstScale, const ConvParam& p, Array32f& dst)
    {
        size_t D = p.dstC;
        dst.Resize(D);
        for (size_t d = 0; d < D; ++d)
            dst[d] = srcScale * weightScale[d] / dstScale;
    }

#if defined(SIMD_PERFORMANCE_STATISTIC) && (defined(NDEBUG) || defined(SIMD_PERF_STAT_IN_DEBUG))
    Base::PerformanceMeasurer * SynetQuantizedMergedConvolutionInt::Perf(const char* func)
    {
        if (_perf == NULL)
            _perf = Simd::Base::PerformanceMeasurerStorage::s_storage.Get(func, Param().Info(false) + " " + Desc(), Param().Flop());
        return _perf;
    }
#endif

    //------------------------------------------------------------------------------------------------

    namespace Base
    {
        SynetQuantizedMergedConvolutionRef::SynetQuantizedMergedConvolutionRef(const MergConvParam& p)
            : Simd::SynetQuantizedMergedConvolutionInt(p)
        {
            _sizeB = 0;
            for (size_t c = 0; c < _param.count; ++c)
            {
                const ConvParam& p = _param.conv[c];
                _sizeB = Simd::Max(_sizeB, p.dstC * p.dstH * p.dstW);
            }
        }

        size_t SynetQuantizedMergedConvolutionRef::ExternalBufferSize() const
        {
            return _sizeB * 5 + SIMD_ALIGN;
        }

        void SynetQuantizedMergedConvolutionRef::SetInput(const int8_t* weight, const ConvParam& p, Array8i& dst)
        {
            dst.Resize(p.kernelY * p.kernelX * p.srcC / p.group * p.dstC);
            dst.Assign(weight, dst.size);
        }

        void SynetQuantizedMergedConvolutionRef::SetDepthwise(const int8_t* weight, const ConvParam& p, Array8i& dst)
        {
            dst.Resize(p.kernelY * p.kernelX * p.srcC / p.group * p.dstC);
            dst.Assign(weight, dst.size);
        }

        void SynetQuantizedMergedConvolutionRef::SetOutput(const int8_t* weight, const ConvParam& p, Array8i& dst)
        {
            dst.Resize(p.kernelY * p.kernelX * p.srcC / p.group * p.dstC);
            dst.Assign(weight, dst.size);
        }

        void SynetQuantizedMergedConvolutionRef::SetZero(uint8_t zero, const ConvParam& p, Array8u& dst)
        {
            dst.Resize(p.group);
            memset(dst.data, zero, p.group);
        }

        void SynetQuantizedMergedConvolutionRef::Forward(const uint8_t* src, uint8_t* buf8, uint8_t* dst)
        {
            buf8 = Buffer(buf8);
            int32_t* sum = Allocate<int32_t>(buf8, _sizeB);
            uint8_t* buf = Allocate<uint8_t>(buf8, _sizeB);
#if defined(__MINGW32__) || defined(__MINGW64__)
            bool overflow = true;
#else
            bool overflow = (SimdCpuInfo(SimdCpuInfoAvx512vnni) == 0 && SimdCpuInfo(SimdCpuInfoSve2) == 0);
#endif
            for (size_t b = 0; b < _batch; b += 1)
            {
                for (size_t c = 0; c < _count; ++c)
                {
                    const ConvParam& p = _param.conv[c];
                    const uint8_t* ps = c ? buf : src;
                    const int8_t* pw = _weight[c].data;
                    uint8_t* pd = c + 1 < _count ? buf : dst;
                    if (p.IsDepthwise())
                        Depthwise(ps, _dwSrcZero.data, p, pw, sum);
                    else
                        GemmNhwc(p.dstH * p.dstW, p.dstC, 1, p.srcC, ps, p.srcC, pw, p.dstC, sum, p.dstC, overflow);
                    QuantizeSumLinear(sum, 1, p.dstC, p.dstH, p.dstW, p.dstF, _bias[c].data, _norm[c].data, _ioZero[c + 1], pd);
                }
                if (_param.add == 1)
                    Add(dst, src, dst);
                else if (_param.add == 2)
                    Add(src, dst, dst);
                src += _sizeS;
                dst += _sizeD;
            }
        }

        void SynetQuantizedMergedConvolutionRef::Depthwise(const uint8_t* src, const uint8_t* zero, const ConvParam& p, const int8_t* weight, int32_t* dst)
        {
            size_t C = p.srcC;
            for (size_t dy = 0; dy < p.dstH; ++dy)
            {
                for (size_t dx = 0; dx < p.dstW; ++dx)
                {
                    for (size_t c = 0; c < C; ++c)
                        dst[c] = 0;
                    for (size_t ky = 0; ky < p.kernelY; ++ky)
                    {
                        size_t sy = dy * p.strideY + ky - p.padY;
                        for (size_t kx = 0; kx < p.kernelX; ++kx)
                        {                        
                            size_t sx = dx * p.strideX + kx - p.padX;
                            const int8_t* pw = weight + (ky * p.kernelX + kx) * C;
                            if (sy < p.srcH && sx < p.srcW)
                            {
                                const uint8_t* ps = src + (sy * p.srcW + sx) * C;
                                for (size_t c = 0; c < C; ++c)
                                    dst[c] += ps[c] * pw[c];
                            }
                            else
                            {
                                for (size_t c = 0; c < C; ++c)
                                    dst[c] += zero[c] * pw[c];
                            }
                        }
                    }
                    dst += C;
                }
            }
        }

        void SynetQuantizedMergedConvolutionRef::Add(const uint8_t* a, const uint8_t* b, uint8_t* dst)
        {
            for (size_t i = 0; i < _sizeS; ++i)
                QuantizedAdd(a[i], _aNorm, b[i], _bNorm, _term, dst[i]);
        }

        //-------------------------------------------------------------------------------------------------

        SynetQuantizedMergedConvolution::SynetQuantizedMergedConvolution(const MergConvParam& p)
            : Simd::SynetQuantizedMergedConvolutionInt(p)
            , _inputPreprocess(NULL)
            , _inputConvolution(NULL)
            , _depthwisePreprocess(NULL)
            , _depthwiseConvolution(NULL)
            , _outputConvolution{NULL, NULL}
            , _addInputToOutput(NULL)
        {
            memset(&_alg, 0, sizeof(_alg));
        }

        size_t SynetQuantizedMergedConvolution::ExternalBufferSize() const
        {
            const AlgParam& a = _alg;
            return AlignHi(a.isB, SIMD_ALIGN) + AlignHi(a.idB * 4, SIMD_ALIGN) + AlignHi(a.dsB, SIMD_ALIGN) +
                AlignHi(a.dbB, SIMD_ALIGN) + AlignHi(a.ddB, SIMD_ALIGN) + AlignHi(a.odB * 4, SIMD_ALIGN) + SIMD_ALIGN * 3;
        }

        void SynetQuantizedMergedConvolution::SetInput(const int8_t* src, const ConvParam& p, Array8i& dst)
        {
            assert(Is1x1(p));
            size_t F = _alg.miC, C = AlignHi(p.srcC, _alg.miK), D = DivHi(p.dstC, F);
            dst.Resize(C * D * F, true);
            int8_t* pd = dst.data;
            for (size_t d = 0; d < D; d++)
            {
                for (size_t c = 0; c < C; c += 4)
                {
                    const int8_t* ps = src + c * p.dstC + d * F;
                    for (size_t f = 0; f < F; ++f)
                    {
                        for (size_t i = 0; i < 4; ++i)
                        {
                            if (d * F + f < p.dstC && c + i < p.srcC)
                                *(pd++) = ps[i * p.dstC];
                            else
                                *(pd++) = 0;
                        }
                        if (c < p.srcC)
                            ps++;
                    }
                }
            }
        }

        void SynetQuantizedMergedConvolution::SetDepthwise(const int8_t* src, const ConvParam& p, Array8i& dst)
        {
            assert(IsDepthwise(p));
            const AlgParam& a = _alg;
            size_t Y = p.kernelY, X = p.kernelX, C = p.srcC, F = a.miC, B = AlignHi(p.srcC, a.miC);
            dst.Resize(a.dwSize * 2 * a.dbE);
            if (a.dbE == 2)
            {
                int16_t* dstE = (int16_t*)dst.data, * dstO = dstE + a.dwSize;
                for (size_t c = 0; c < C; c += F)
                {
                    for (size_t y = 0; y < Y + 1; y += 2)
                    {
                        const int8_t* src0 = src + (y - 1) * X * C + c;
                        const int8_t* src1 = src + (y + 0) * X * C + c;
                        const int8_t* src2 = src + (y + 1) * X * C + c;
                        for (size_t x = 0; x < X; ++x)
                        {
                            for (size_t i = 0; i < F; ++i)
                            {
                                *dstE++ = (i + c < C) ? src1[i] : 0;
                                *dstE++ = (i + c < C && y + 1 < Y) ? src2[i] : 0;
                                *dstO++ = (i + c < C && y > 0) ? src0[i] : 0;
                                *dstO++ = (i + c < C && y < Y) ? src1[i] : 0;
                            }
                            src0 += C;
                            src1 += C;
                            src2 += C;
                        }
                    }
                }
            }
            else
            {
                int8_t* dstE = dst.data, * dstO = dstE + a.dwSize;
                for (size_t c = 0; c < C; c += F)
                {
                    for (size_t y = 0; y < Y + 1; y += 4)
                    {
                        const int8_t* src0 = src + (y - 1) * X * C + c;
                        const int8_t* src1 = src + (y + 0) * X * C + c;
                        const int8_t* src2 = src + (y + 1) * X * C + c;
                        const int8_t* src3 = src + (y + 2) * X * C + c;
                        const int8_t* src4 = src + (y + 3) * X * C + c;
                        for (size_t x = 0; x < X; ++x)
                        {
                            for (size_t i = 0; i < F; ++i)
                            {
                                *dstE++ = (i + c < C) ? src1[i] : 0;
                                *dstE++ = (i + c < C && y + 1 < Y) ? src2[i] : 0;
                                *dstE++ = (i + c < C && y + 2 < Y) ? src3[i] : 0;
                                *dstE++ = (i + c < C && y + 3 < Y) ? src4[i] : 0;
                                *dstO++ = (i + c < C && y > 0) ? src0[i] : 0;
                                *dstO++ = (i + c < C && y + 0 < Y) ? src1[i] : 0;
                                *dstO++ = (i + c < C && y + 1 < Y) ? src2[i] : 0;
                                *dstO++ = (i + c < C && y + 2 < Y) ? src3[i] : 0;
                            }
                            src0 += C;
                            src1 += C;
                            src2 += C;
                            src3 += C;
                            src4 += C;
                        }
                    }
                }
            }
        }

        void SynetQuantizedMergedConvolution::SetOutput(const int8_t* src, const ConvParam& p, Array8i& dst)
        {
            size_t F = _alg.miC, C = DivHi(AlignHi(p.srcC, _alg.miK), 4), D = DivHi(p.dstC, F), M = DivHi(_alg.maC, 4);
            dst.Resize(C * D * F * 4, true);
            int8_t* pd = dst.data;
            for (size_t cB = 0; cB < C; cB += M)
            {
                size_t cE = Simd::Min(C, cB + M);
                for (size_t d = 0; d < D; d++)
                {
                    for (size_t c = cB; c < cE; ++c)
                    {
                        const int8_t* ps = src + c * 4 * p.dstC + d * F;
                        for (size_t f = 0; f < F; ++f)
                        {
                            for (size_t i = 0; i < 4; ++i)
                            {
                                if (d * F + f < p.dstC && c * 4 + i < p.srcC)
                                    *(pd++) = ps[i * p.dstC];
                                else
                                    *(pd++) = 0;
                            }
                            if (c * 4 < p.srcC)
                                ps++;
                        }
                    }
                }
            }
        }

        void SynetQuantizedMergedConvolution::SetZero(uint8_t zero, const ConvParam& p, Array8u& dst)
        {
            const AlgParam& a = _alg;
            dst.Resize(a.dbW * AlignHi(p.dstC, 16));
            memset(dst.data, zero, dst.size);
        }

        //-------------------------------------------------------------------------------------------------

        SynetQuantizedMergedConvolutionCdc::SynetQuantizedMergedConvolutionCdc(const MergConvParam& p)
            : SynetQuantizedMergedConvolution(p)
        {
        }

        bool SynetQuantizedMergedConvolutionCdc::Preferable(const MergConvParam& p)
        {
            return p.count == 3 && Is1x1(p.conv[0]);
        }

        void SynetQuantizedMergedConvolutionCdc::SetSize(size_t miC, size_t miK, size_t dbE)
        {
            const size_t L1 = Base::AlgCacheL1(), L2 = Base::AlgCacheL2(), L3 = Base::AlgCacheL3();
            const MergConvParam& p = _param;
            const ConvParam& c0 = p.conv[0];
            const ConvParam& c1 = p.conv[1];
            const ConvParam& c2 = p.conv[2];
            AlgParam& a = _alg;

            a.miC = miC;
            a.miK = miK;
            a.dbE = dbE;

            a.iwStep = AlignHi(c0.srcC, a.miK);
            a.dwC = AlignHi(c1.srcC, a.miC);
            a.dbStep = 2 / c1.strideY;
            a.dbH = Pow2Hi(AlignHi(c1.kernelY, 4 / a.dbE));
            a.dbW = c1.srcW + c1.padX + c1.padW;
            a.dwStep = c1.kernelX * AlignHi(c1.kernelY + 1, 4 / a.dbE);
            a.dwSize = a.dwStep * a.dwC;
            a.owStep = AlignHi(c2.dstC, a.miC);

            size_t size = 0;
            for (size_t i = 0; i < 3; ++i)
            {
                const ConvParam& c = p.conv[i];
                if (c.group == 1)
                    size += AlignHi(c.srcC, a.miK) * AlignHi(c.dstC, a.miC * 2);
                else
                    size += a.dwSize * a.dbE * 2;
            }
            size_t count = size / (L3 / 2) + 1;
            a.maC = AlignHi(AlignHi(c0.dstC / count, 2 * a.miC), a.miK);
            for (size_t yStep = c1.dstH; yStep >= 1; yStep--)
            {
                a.ddStep = Simd::Min(AlignHi(Simd::Max<size_t>(1, yStep), a.dbStep), c1.dstH);
                a.ddH = Pow2Hi(a.ddStep);

                a.dsStep = a.ddStep * c1.strideY;
                a.dsStart = Simd::Min(AlignHi((a.ddStep - 1) * c1.strideY + c1.kernelY + (2 - a.dbE) + (c1.padY == 0 && c1.strideY == 2 ? 1 : 0), c1.strideY), c1.srcH);
                a.dsH = Pow2Hi(Simd::Max((a.ddStep - 1) * c1.strideY + c1.kernelY, a.dsStart));

                a.isH = (Aligned(c0.srcC, a.miK) || a.miK == 4) ? 0 : a.dsH;

                a.isB = (Aligned(c0.srcC, a.miK) || a.miK == 4) ? 0 : AlignHi(a.isH * c0.srcW, a.miC) * AlignHi(c0.srcC, a.miK);
                a.dsB = a.dsH * c1.srcW * a.maC;
                a.dbB = a.dbH * a.dbW * a.maC * 2;
                a.ddB = a.ddH * c1.dstW * a.maC;
                if (a.isB + a.dsB + a.dbB + a.ddB <= L2)
                    break;
            }
            a.idB = a.miK == 64 ? 4 * 16 * 16 : 0;
            if (a.miK == 64)
            {
                bool aligned = Aligned(c2.dstC, a.miC) && Aligned(c2.dstH * c2.dstW, a.miC) && Aligned((c2.dstH % a.ddStep) * c2.dstW, a.miC);
                if (count > 1 || !aligned)
                {
                    a.obStep = a.owStep;
                    a.odB = a.owStep * AlignHi(c1.dstH * c1.dstW + a.miC, a.miC);
                }
                else
                {
                    a.obStep = 0;
                    a.odB = 4 * 16 * 16 + a.maC;
                }
            }
            else
            {
                a.obStep = a.owStep;
                a.odB = count > 1 ? a.owStep * c2.dstH * c2.dstW : 0;
            }
        }

        void SynetQuantizedMergedConvolutionCdc::Forward(const uint8_t* src, uint8_t* buf, uint8_t* dst)
        {
            const MergConvParam& p = _param;
            const ConvParam& c0 = p.conv[0];
            const ConvParam& c1 = p.conv[1];
            const ConvParam& c2 = p.conv[2];
            const AlgParam& a = _alg;

            buf = Buffer(buf);
            uint8_t* isBuf = Allocate<uint8_t>(buf, a.isB);
            SetGap(buf);
            int32_t* idBuf = Allocate<int32_t>(buf, a.idB);
            uint8_t* dsBuf = Allocate<uint8_t>(buf, a.dsB);
            SetGap(buf);
            uint8_t* dbBuf = Allocate<uint8_t>(buf, a.dbB);
            uint8_t* ddBuf = Allocate<uint8_t>(buf, a.ddB);
            SetGap(buf);
            int32_t* odBuf = Allocate<int32_t>(buf, a.odB);

            for (size_t b = 0; b < c0.batch; ++b)
            {
                for (size_t c = 0, C = c1.dstC; c < C; c += a.maC)
                {
                    size_t maC = Simd::Min(C, c + a.maC) - c;
                    for (size_t dyBeg = 0, syBeg = 0; dyBeg < c1.dstH;)
                    {
                        size_t dyEnd = Simd::RestrictRange(dyBeg + a.ddStep, a.ddStep, c1.dstH);
                        size_t syEnd = Simd::RestrictRange(syBeg + a.dsStep, a.dsStart, c1.srcH);

                        if (_inputPreprocess && isBuf)
                            _inputPreprocess(src, c0, a, syBeg, syEnd, isBuf);

                        const uint8_t* isPtr = (_inputPreprocess && isBuf) ? isBuf : src;
                        _inputConvolution(isPtr, c0, a, maC, syBeg, syEnd, _weight[0].data + c * a.iwStep,
                            _bias[0].data + c, _norm[0].data + c, _ioZero[1], idBuf, dsBuf);

                        for (size_t byBeg = dyBeg; byBeg < dyEnd;)
                        {
                            size_t byEnd = Simd::Min(byBeg + a.dbStep, dyEnd);

                            _depthwisePreprocess(dsBuf, _dwSrcZero.data, c1, a, maC, byBeg, byEnd, dbBuf);

                            _depthwiseConvolution(dbBuf, c1, a, maC, byBeg, byEnd, _weight[1].data + c * a.dwStep * a.dbE,
                                _bias[1].data + c, _norm[1].data + c, _ioZero[2], ddBuf);

                            byBeg = byEnd;
                        }

                        if (c + maC == C)
                            _outputConvolution[1](ddBuf, c2, a, maC, dyBeg, dyEnd, maC != C ? 1 : 0,
                                _weight[2].data + c * a.owStep, _bias[2].data, _norm[2].data, _ioZero[3], odBuf, dst);
                        else
                            _outputConvolution[0](ddBuf, c2, a, maC, dyBeg, dyEnd, c != 0 ? 1 : 0,
                                _weight[2].data + c * a.owStep, _bias[2].data, _norm[2].data, _ioZero[3], odBuf, dst);
                         
                        if (p.add == 1 && c + maC == C)
                            _addInputToOutput(dst, _aNorm, src, _bNorm, c2, dyBeg, dyEnd, _term, dst);
                        else if (p.add == 2 && c + maC == C)
                            _addInputToOutput(src, _aNorm, dst, _bNorm, c2, dyBeg, dyEnd, _term, dst);

                        dyBeg = dyEnd;
                        syBeg = syEnd;
                    }
                }
                src += _sizeS;
                dst += _sizeD;
            }
        }

        //-------------------------------------------------------------------------------------------------

        SynetQuantizedMergedConvolutionCd::SynetQuantizedMergedConvolutionCd(const MergConvParam& p)
            : SynetQuantizedMergedConvolution(p)
        {
        }

        bool SynetQuantizedMergedConvolutionCd::Preferable(const MergConvParam& p)
        {
            return p.count == 2 && p.conv[0].group == 1 && Is1x1(p.conv[0]);
        }

        void SynetQuantizedMergedConvolutionCd::SetSize(size_t miC, size_t miK, size_t dbE)
        {
            const size_t L1 = Base::AlgCacheL1(), L2 = Base::AlgCacheL2(), L3 = Base::AlgCacheL3();
            const MergConvParam& p = _param;
            const ConvParam& c0 = p.conv[0];
            const ConvParam& c1 = p.conv[1];
            AlgParam& a = _alg;

            a.miC = miC;
            a.miK = miK;
            a.dbE = dbE;

            a.iwStep = AlignHi(c0.srcC, a.miK);
            a.dwC = AlignHi(c1.srcC, a.miC);
            a.dbStep = 2 / c1.strideY;
            a.dbH = Pow2Hi(AlignHi(c1.kernelY, 4 / a.dbE));
            a.dbW = c1.srcW + c1.padX + c1.padW;
            a.dwStep = c1.kernelX * AlignHi(c1.kernelY + 1, 4 / a.dbE);
            a.dwSize = a.dwStep * a.dwC;
            a.owStep = 0;

            size_t size = 0;
            for (size_t i = 0; i < 2; ++i)
            {
                const ConvParam& c = p.conv[i];
                if (c.group == 1)
                    size += AlignHi(c.srcC, a.miK) * AlignHi(c.dstC, a.miC * 2);
                else
                    size += a.dwSize * a.dbE * 2;
            }
            size_t count = size / (L3 / 2) + 1;
            a.maC = AlignHi(AlignHi(c0.dstC / count, 2 * a.miC), a.miK);
            for (size_t yStep = c1.dstH; yStep >= 1; yStep--)
            {
                a.ddStep = Simd::Min(AlignHi(Simd::Max<size_t>(1, yStep), a.dbStep), c1.dstH);
                a.ddH = Pow2Hi(a.ddStep);

                a.dsStep = a.ddStep * c1.strideY;
                a.dsStart = Simd::Min(AlignHi((a.ddStep - 1) * c1.strideY + c1.kernelY + (2 - a.dbE), c1.strideY), c1.srcH);
                a.dsH = Pow2Hi(Simd::Max((a.ddStep - 1) * c1.strideY + c1.kernelY, a.dsStart));

                a.isH = (Aligned(c0.srcC, a.miK) || a.miK == 4) ? 0 : a.dsH;

                a.isB = (Aligned(c0.srcC, a.miK) || a.miK == 4) ? 0 : AlignHi(a.isH * c0.srcW, a.miC) * AlignHi(c0.srcC, a.miK);
                a.dsB = a.dsH * c1.srcW * a.maC;
                a.dbB = a.dbH * a.dbW * a.maC * 2;
                if (a.isB + a.dsB + a.dbB <= L2)
                    break;
            }
            if (a.miK == 64)
                a.idB = 4 * 16 * 16;
        }

        void SynetQuantizedMergedConvolutionCd::Forward(const uint8_t* src, uint8_t* buf, uint8_t* dst)
        {
            const MergConvParam& p = _param;
            const ConvParam& c0 = p.conv[0];
            const ConvParam& c1 = p.conv[1];
            const AlgParam& a = _alg;

            buf = Buffer(buf);
            uint8_t* isBuf = Allocate<uint8_t>(buf, a.isB);
            SetGap(buf);
            int32_t* idBuf = Allocate<int32_t>(buf, a.idB);
            uint8_t* dsBuf = Allocate<uint8_t>(buf, a.dsB);
            SetGap(buf);
            uint8_t* dbBuf = Allocate<uint8_t>(buf, a.dbB);

            for (size_t b = 0; b < c0.batch; ++b)
            {
                for (size_t c = 0, C = c1.dstC; c < C; c += a.maC)
                {
                    size_t maC = Simd::Min(C, c + a.maC) - c;
                    for (size_t dyBeg = 0, syBeg = 0; dyBeg < c1.dstH;)
                    {
                        size_t dyEnd = Simd::RestrictRange(dyBeg + a.ddStep, a.ddStep, c1.dstH);
                        size_t syEnd = Simd::RestrictRange(syBeg + a.dsStep, a.dsStart, c1.srcH);

                        if (_inputPreprocess && isBuf)
                            _inputPreprocess(src, c0, a, syBeg, syEnd, isBuf);

                        const uint8_t* isPtr = (_inputPreprocess && isBuf) ? isBuf : src;
                        _inputConvolution(isPtr, c0, a, maC, syBeg, syEnd, _weight[0].data + c * a.iwStep,
                            _bias[0].data + c, _norm[0].data + c, _ioZero[1], idBuf, dsBuf);

                        for (size_t byBeg = dyBeg; byBeg < dyEnd;)
                        {
                            size_t byEnd = Simd::Min(byBeg + a.dbStep, dyEnd);

                            _depthwisePreprocess(dsBuf, _dwSrcZero.data, c1, a, maC, byBeg, byEnd, dbBuf);

                            _depthwiseConvolution(dbBuf, c1, a, maC, byBeg, byEnd, _weight[1].data + c * a.dwStep * a.dbE,
                                _bias[1].data + c, _norm[1].data + c, _ioZero[2], dst + c);

                            byBeg = byEnd;
                        }

                        dyBeg = dyEnd;
                        syBeg = syEnd;
                    }
                }
                src += _sizeS;
                dst += _sizeD;
            }
        }
        //-------------------------------------------------------------------------------------------------

        SynetQuantizedMergedConvolutionDc::SynetQuantizedMergedConvolutionDc(const MergConvParam& p)
            : SynetQuantizedMergedConvolution(p)
        {
        }

        bool SynetQuantizedMergedConvolutionDc::Preferable(const MergConvParam& p)
        {
            return p.count == 2 && p.conv[0].IsDepthwise();
        }

        void SynetQuantizedMergedConvolutionDc::SetSize(size_t miC, size_t miK, size_t dbE)
        {
            const size_t L1 = Base::AlgCacheL1(), L2 = Base::AlgCacheL2(), L3 = Base::AlgCacheL3();
            const MergConvParam& p = _param;
            const ConvParam& c0 = p.conv[0];
            const ConvParam& c1 = p.conv[1];
            AlgParam& a = _alg;

            a.miC = miC;
            a.miK = miK;
            a.dbE = dbE;

            a.dwC = AlignHi(c0.srcC, a.miC);
            a.dbStep = 2 / c0.strideY;
            a.dbH = Pow2Hi(AlignHi(c0.kernelY, 4 / a.dbE));
            a.dbW = c0.srcW + c0.padX + c0.padW;
            a.dwStep = c0.kernelX * AlignHi(c0.kernelY + 1, 4 / a.dbE);
            a.dwSize = a.dwStep * a.dwC;
            a.owStep = AlignHi(c1.dstC, a.miC);

            size_t size = 0;
            for (size_t i = 0; i < 2; ++i)
            {
                const ConvParam& c = p.conv[i];
                if (c.group == 1)
                    size += AlignHi(c.srcC, a.miK) * AlignHi(c.dstC, a.miC * 2);
                else
                    size += a.dwSize * a.dbE * 2;
            }
            size_t count = size / (L3 / 2) + 1;
            a.maC = AlignHi(AlignHi(c0.srcC / count, 2 * a.miC), a.miK);
            for (size_t yStep = c0.dstH; yStep >= 1; yStep--)
            {
                a.ddStep = Simd::Min(AlignHi(Simd::Max<size_t>(1, yStep), a.dbStep), c0.dstH);
                a.ddH = Pow2Hi(a.ddStep);

                a.dsStep = a.ddStep * c0.strideY;
                a.dsStart = Simd::Min(AlignHi((a.ddStep - 1) * c0.strideY + c0.kernelY + (2 - a.dbE), c0.strideY), c0.srcH);

                a.dbB = a.dbH * a.dbW * a.maC * 2;
                a.ddB = a.ddH * c0.dstW * a.maC;
                if (a.dbB + a.ddB <= L2)
                    break;
            }
            if (a.miK == 64)
            {
                bool aligned = Aligned(c1.dstC, a.miC) && Aligned(c1.dstH * c1.dstW, a.miC) && Aligned((c1.dstH % a.ddStep) * c1.dstW, a.miC);
                if (count > 1 || !aligned)
                {
                    a.obStep = a.owStep;
                    a.odB = a.owStep * AlignHi(c1.dstH * c1.dstW + a.miC, a.miC);
                }
                else
                {
                    a.obStep = 0;
                    a.odB = 4 * 16 * 16 + a.maC;
                }
            }
            else
            {
                a.obStep = a.owStep;
                a.odB = count > 1 ? a.owStep * c1.dstH * c1.dstW : 0;
            }
        }

        void SynetQuantizedMergedConvolutionDc::Forward(const uint8_t* src, uint8_t* buf, uint8_t* dst)
        {
            const MergConvParam& p = _param;
            const ConvParam& c0 = p.conv[0];
            const ConvParam& c1 = p.conv[1];
            const AlgParam& a = _alg;

            buf = Buffer(buf);
            uint8_t* dbBuf = Allocate<uint8_t>(buf, a.dbB);
            uint8_t* ddBuf = Allocate<uint8_t>(buf, a.ddB);
            SetGap(buf);
            int32_t* odBuf = Allocate<int32_t>(buf, a.odB);

            for (size_t b = 0; b < c0.batch; ++b)
            {
                for (size_t c = 0, C = c0.dstC; c < C; c += a.maC)
                {
                    size_t maC = Simd::Min(C, c + a.maC) - c;
                    for (size_t dyBeg = 0, syBeg = 0; dyBeg < c0.dstH;)
                    {
                        size_t dyEnd = Simd::RestrictRange(dyBeg + a.ddStep, a.ddStep, c0.dstH);
                        size_t syEnd = Simd::RestrictRange(syBeg + a.dsStep, a.dsStart, c0.srcH);

                        for (size_t byBeg = dyBeg; byBeg < dyEnd;)
                        {
                            size_t byEnd = Simd::Min(byBeg + a.dbStep, dyEnd);

                            _depthwisePreprocess(src + c, _dwSrcZero.data, c0, a, maC, byBeg, byEnd, dbBuf);

                            _depthwiseConvolution(dbBuf, c0, a, maC, byBeg, byEnd, _weight[0].data + c * a.dwStep * a.dbE,
                                _bias[0].data + c, _norm[0].data + c, _ioZero[1], ddBuf);

                            byBeg = byEnd;
                        }

                        if (c + maC == C)
                            _outputConvolution[1](ddBuf, c1, a, maC, dyBeg, dyEnd, maC != C ? 1 : 0,
                                _weight[1].data + c * a.owStep, _bias[1].data, _norm[1].data, _ioZero[2], odBuf, dst);
                        else
                            _outputConvolution[0](ddBuf, c1, a, maC, dyBeg, dyEnd, c != 0 ? 1 : 0,
                                _weight[1].data + c * a.owStep, _bias[1].data, _norm[1].data, _ioZero[2], odBuf, dst);

                        dyBeg = dyEnd;
                        syBeg = syEnd;
                    }
                }
                src += _sizeS;
                dst += _sizeD;
            }
        }

        //-------------------------------------------------------------------------------------------------

        void* SynetQuantizedMergedConvolutionInit(size_t batch, const SimdConvolutionParameters* convs, size_t count, int add)
        {
            MergConvParam param(batch, convs, count, add);
            if (!param.Valid(SimdTensorData8u, SimdTensorData8u))
                return NULL;
            return new SynetQuantizedMergedConvolutionRef(param);
        }
    }
#endif
}
