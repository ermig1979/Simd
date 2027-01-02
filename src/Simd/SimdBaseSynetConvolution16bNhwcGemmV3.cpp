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
#include "Simd/SimdCpu.h"

namespace Simd
{
#if defined(SIMD_SYNET_ENABLE)
    namespace Base
    {
        SynetConvolution16bNhwcGemmV3::SynetConvolution16bNhwcGemmV3(const ConvParam& p)
            : SynetConvolution16bNhwcGemmV2(p)
        {
            SetAlgParam();
            if (_alg.bufK > 1536 && _alg.batch * _alg.M <= _alg.F)
            {
                // Balance K blocks for one spatial tile. Each partial sum occupies a full channel pair of tiles.
                const size_t blocks = DivHi(_alg.bufK, 768);
                _alg.macroK = AlignHi(DivHi(_alg.bufK, blocks), _alg.microK);
                _alg.macroD = _alg.bufD;
                _alg.sumBuf = 1;
                _alg.dB = _alg.bufD;
                return;
            }
            _alg.macroK = _alg.bufK;
            // Balance 32-channel panels so each block of packed weights fits in half of L2.
            const size_t maxD = Max(_alg.microD, AlignLo(AlgCacheL2() / 2 / sizeof(uint16_t) / _alg.bufK, _alg.microD));
            const size_t blocks = DivHi(p.dstC, maxD);
            _alg.macroD = blocks == 1 ? p.dstC : AlignHi(DivHi(p.dstC, blocks), _alg.microD);
            if (blocks > 1)
            {
                // Pack the input once and traverse all positions for each weight block.
                _alg.macroM = _alg.batch * _alg.M;
                _alg.macroH = _alg.batch * p.dstH;
            }
            _alg.sumBuf = 0;
            _alg.dB = p.dstC;
        }

        String SynetConvolution16bNhwcGemmV3::Desc() const
        {
            return Ext() + "::NhwcGemmV3" + (_alg.reorderType ? "-r" : "");
        }

        bool SynetConvolution16bNhwcGemmV3::Preferable(const ConvParam& p)
        {
            if (!p.trans || p.group != 1)
                return false;
            if (!p.IsDilation(1))
                return false;
            const size_t K = AlignHi(p.srcC * p.kernelY * p.kernelX, 32), M = p.batch * p.dstH * p.dstW;
            if (K < 96 || K > 4096)
                return false;
            const size_t weights = K * AlignHi(p.dstC, 32) * sizeof(uint16_t), L2 = AlgCacheL2();
            if (K > 1152)
            {
                // Xeon Gold 5412U: splitting K gains 10% over one pass and 24% over GemmV2 for 8-16 positions.
                return K > 1536 && M >= 8 && M <= 16 && p.dstC >= 128 && weights <= L2 / 2
                    && (p.Is1x1() || (p.IsKernel(3) && p.IsStride(2)));
            }
            if (weights > L2 / 2)
            {
                // Xeon Gold 5412U: balanced channel blocks gain 40% over dispatch for large weight sets.
                if (weights < L2 * 3 / 4 || M < 196)
                    return false;
                if (p.Is1x1() || (p.IsKernel(3) && p.IsStride(2)))
                    return K <= 576 || K > 768;
                return p.IsStride(1) && ((p.IsKernel(5) && K <= 768) || (p.IsKernel(7) && K <= 992));
            }
            if (K > 576)
            {
                if (p.dstC < 256)
                    return false;
                const bool spatial = p.IsKernel(2) || p.IsKernel(3) || p.IsKernel(4) || p.IsKernel(5) || p.IsKernel(7);
                // Xeon Gold 5412U: 22-23% faster on short outputs, 26% on large maps beyond the L1 limit.
                if (p.Is1x1() || (spatial && p.IsStride(2)))
                    return M <= 49 || (K > 768 && p.dstH * p.dstW >= 1024);
                if (!spatial || !p.IsStride(1))
                    return false;
                // Packing across kernel positions beats NhwcSpec by 1.58x (5x5) and 2.42x (7x7).
                if ((p.IsKernel(5) && K <= 608) || (p.IsKernel(7) && K <= 992))
                    return true;
                return M <= 32 && p.dstW <= 8;
            }
            if (K * 32 * 2 > AlgCacheL1())
                return false;
            // ForwardAny can split a batch at image boundaries, so check the spatial tail per image.
            const bool tail = !Aligned(p.dstH * p.dstW, 32);
            if (K < 256)
            {
                // Xeon Gold 5412U: packing across kernel positions pays off against NhwcSpec for wide outputs.
                if (p.IsKernel(1) ? !p.Is1x1() : !p.IsStride(1) && !p.IsStride(2))
                    return false;
                if (!p.IsKernel(1) && p.IsStride(1) && p.srcC > 8)
                    return (p.IsKernel(3) && p.dstC >= 512) || (p.IsKernel(4) && p.dstC >= 256);
                // Against GemmV2, a full spatial tile needs at least six K steps on short outputs.
                if (M <= 16 || (!tail && M <= 64 && K >= 192))
                    return p.dstC >= 256;
                return M >= 1024 && p.dstC >= 768;
            }
            if (!p.IsKernel(1))
            {
                // Xeon Gold 5412U: stride 2 gains 16-25% on short outputs, 17% on large maps with 512+ channels.
                if (p.IsStride(2))
                {
                    // With a tail, switching tile configurations can cost more than reuse saves at 128 outputs.
                    if (tail && M >= 32 && p.dstC < 256)
                        return false;
                    return M <= 64 ? p.dstC >= 128 : K <= 512 && M >= 1024 && p.dstC >= 512;
                }
                if (!p.IsStride(1))
                    return false;
                // Xeon Gold 5412U: packing K across kernel positions beats NhwcSpec by 2.18x (5x5) and 3.39x (7x7).
                if (p.IsKernel(5) || p.IsKernel(7))
                    return p.dstC >= 256;
                if (p.dstC < 512)
                    return false;
                // 4x4 gains 65% up to K = 384. Short, narrow outputs gain 61% across 2x2 to 4x4.
                if (p.IsKernel(4) && K <= 384)
                    return true;
                return !tail && M <= 64 && p.dstW <= 8 && (p.IsKernel(2) || p.IsKernel(3) || p.IsKernel(4));
            }
            if (!p.Is1x1() || K > 512)
                return false;
            // A second, partial spatial block needs at least 512 outputs to amortize tile reconfiguration.
            if (tail && M >= 32 && p.dstC < 512)
                return false;
            // Xeon Gold 5412U: 32-64 positions gain 16-27%. FP32 stores can lose at K <= 320.
            if (M <= 64)
                return p.dstT == SimdTensorData16b ? p.dstC >= 256 : K >= 384 && p.dstC >= 512;
            // Wide outputs gain over 20% at 1024+ positions. FP32-to-FP32 can lose 18% at K = 256.
            return M >= 1024 && p.dstC >= 768 && (p.srcT == SimdTensorData16b || p.dstT == SimdTensorData16b);
        }
    }
#endif
}
