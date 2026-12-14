# AGENTS.md

Guidance for AI agents working in this repository.

The rules below come from the library changes of June-December 2026 (about 1,200 commits on `dev`): new Synet kernels across the ISA set, removal of dead APIs, a switch to a single unaligned SIMD path, FP16 and BF16 work, and a series of out-of-bounds fixes in image code. Follow them when adding or editing an algorithm. The build and test commands for this environment are at the end.

## Change checklist

Ship these together. A kernel that exists only as a `.cpp` file is incomplete.

1. C declaration and Doxygen comment in `src/Simd/SimdLib.h`. Implementation and `SIMD_FUNCn` dispatch in `src/Simd/SimdLib.cpp`. `SIMD_EMPTY()` at the start of each public C function.
2. C++ wrapper, when the neighboring API has one, in `src/Simd/SimdSynet.hpp` or `src/Simd/SimdLib.hpp`, with a Doxygen comment and a short `@verbatim` example.
3. Scalar implementation in `namespace Base`, then the ISAs that the neighboring function already has. See the file prefixes below.
4. An auto test in `src/Test` that compares every enabled ISA with Base.
5. Visual Studio entries. CMake globs sources; `prj/vs2022` does not.
6. A bullet in the top section of `docs/2027.html` (currently version 8.1.169, `id="R169"`).
7. The Python binding in `py/SimdPy/Simd.py` when that file already wraps the function you changed. New Synet classes are not added there automatically.

`Init` returns `NULL` when the shape pointer is missing or `Param::Valid()` fails. `Forward` casts the context to the `Base` class and calls the virtual method. Callers release the context with `SimdRelease`.

## Layout and naming

| Prefix / place | Namespace | What it is |
| --- | --- | --- |
| `src/Simd/SimdBase*.cpp` | `Simd::Base` | Scalar reference. Always first. |
| `src/Simd/SimdSse41*.cpp` | `Simd::Sse41` | SSE4.1. Compiles on every CI compiler. |
| `src/Simd/SimdAvx2*.cpp` | `Simd::Avx2` | AVX2, FMA, F16C. |
| `src/Simd/SimdAvx512bw*.cpp` | `Simd::Avx512bw` | AVX-512F/BW/VL/DQ. GCC 5.5+ or Clang. |
| `src/Simd/SimdAvx512vnni*.cpp` | `Simd::Avx512vnni` | AVX-512VNNI. GCC 8+. |
| `src/Simd/SimdAvx512bf16*.cpp` | `Simd::Avx512bf16` | AVX-512BF16. GCC 10+ and binutils 2.34+. |
| `src/Simd/SimdAmxBf16*.cpp` | `Simd::AmxBf16` | AMX-INT8, AMX-BF16, and AVX-512FP16. GCC 13+ and binutils 2.34+. |
| `src/Simd/SimdNeon*.cpp` | `Simd::Neon` | NEON, including the ARM reference for SVE. |
| `src/Simd/SimdSve2*.cpp` | `Simd::Sve2` | SVE/SVE2. Vector length is runtime (`Sve2::SveSize`). |
| `src/Test/Test*.cpp` | `Test` | Correctness and performance tests. |
| `src/Fuzz/` | - | libFuzzer targets, listed in `prj/cmake/Fuzz.cmake`. |
| `prj/vs2022/<Isa>.vcxproj` | - | One MSVC project per ISA, plus `Simd.vcxproj` and `Test.vcxproj`. |

There is no `SimdAvx512fp16*.cpp`. AVX-512FP16 code lives in the AMX translation units, which CMake compiles with `-mavx512fp16`, inside `#if defined(__AVX512FP16__)`. MSVC 17.3+ (`_MSC_VER >= 1933`) does not define that macro by itself; the existing TUs define it before use.

Shared helpers used by several ISAs go in one header (`SimdSynetConvertFloat.h`, `SimdSynetConvolution16bCommon.h`, `SimdLoad.h`, `SimdStore.h`). `LoadBf16`, `PairBf16`, `Save1Bf`, and `Save2Bf` moved into the common header so each ISA would stop keeping its own copy.

Class names keep the algorithm version when more than one implementation stays (`SynetConvolution16bNhwcGemmV0`, `NhwcSpecV4`). A class that handles FP32, FP16, and BF16 is named `SynetFloat*` (`SynetFloatScale`, `SynetFloatBinaryOperation`). The `*16b` suffix stays on the BF16/FP16 convolution pipeline. The old `Convert16b` name is `ConvertFloat`.

The live numeric paths are FP32, FP16, BF16, and the quantized kernels. The `Neural*` API, the `Synet*8i` entry points, HVX, and RISC-V were removed in 2026. New work extends the live paths.

## SIMD implementation

### Dispatch

`src/Simd/SimdEnable.h` defines `SIMD_SSE41_FUNC`, `SIMD_AVX2_FUNC`, `SIMD_AVX512BW_FUNC`, `SIMD_AVX512VNNI_FUNC`, `SIMD_AVX512BF16_FUNC`, `SIMD_AMXBF16_FUNC`, `SIMD_NEON_FUNC`, and `SIMD_SVE2_FUNC`. Each macro expands to the ISA function when that ISA is both compiled in and enabled at runtime, and to nothing otherwise.

Wire a public function with `SIMD_FUNCn` in `SimdLib.cpp`. The first extension in the list wins. Put the fastest extension first and Base last:

```cpp
const static SimdFloat32ToBFloat16Ptr simdFloat32ToBFloat16 = SIMD_FUNC6(Float32ToBFloat16, SIMD_AVX512BF16_FUNC, SIMD_AVX512BW_FUNC, SIMD_AVX2_FUNC, SIMD_SSE41_FUNC, SIMD_SVE2_FUNC, SIMD_NEON_FUNC);
```

Guard the body with `SIMD_SYNET_ENABLE` when it is a Synet function, and with `SIMD_*_ENABLE` in the ISA `.cpp`. An ISA class derives from the `Base` class and replaces the function pointers or the virtual method. Add an ISA when it is faster than the one it would replace. `RecursiveBilateralFilter` has no AVX-512BW kernel; the dispatch line leaves that macro commented out on purpose.

### Unaligned memory

Use unaligned loads and stores (`_mm_loadu_ps`, `_mm256_storeu_ps`, `_mm512_storeu_ps`, `vld1q_f32`). SSE4.1, AVX2, and AVX-512BW each have one implementation per function. Pointer alignment is no longer a reason for a second code path.

`Aligned(n, F)` remains valid when a kernel truly requires a channel count or a width that is a multiple of the vector. That is a shape check, separate from pointer alignment.

On GCC, AVX2 files are compiled with `-mno-avx256-split-unaligned-load -mno-avx256-split-unaligned-store`. Leave those flags in place.

Buffer alignment inside the library uses the `SIMD_ALIGN` macro in `src/Simd/SimdDefs.h`: `SIMD_SVE2_VECTOR_SIZE_MAX` when SVE2 is enabled, and 64 otherwise. Use the macro. The C API `SimdAlignment()` still exists for external callers.

### Tails

A vector loop ends before the last partial vector. The tail must touch only the elements that exist.

- SSE4.1, AVX2, and NEON take a size: `Load(src, size)` and `Store(dst, value, size)`. The same pattern is `Load4` / `Store4` for a full vector and the sized overload for the remainder.
- AVX-512 uses a mask: `TailMask32` (or `__mmask16` for f32), `_mm512_maskz_loadu_ps` / `_mm512_maskz_loadu_epi16`, and `_mm512_mask_storeu_ps` / `_mm256_mask_storeu_epi16`. The predicate form of the arithmetic (`_mm512_maskz_add_ps`) runs under that mask too.
- A width equal to one vector is still a tail risk when the kernel reads the next column, as `GetAbsDxColSums` did. A row narrower than the vector is the same risk, as the SSE4.1 and AVX2 area resizers did.

### FP16, BF16, and naming

Storage types are fixed:

- FP32 is `float` (`SimdTensorData32f`).
- BF16 is `uint16_t` (`SimdTensorData16b`).
- FP16 is `int16_t` (`SimdTensorData16f`).

Conversions go through `Base::ConvertFloat` in `src/Simd/SimdSynetConvertFloat.h`. Specialize on those three types. A binary or scale kernel that accepts any combination of them is one class with `Load` / `Store` templates, as in `SynetFloatBinaryOperationUniversal` (`UniversalNN`, `UniversalN1`, `Universal1N` for the two broadcast shapes).

`Load1` of an FP16 value uses the hardware convert on ISAs that have one:

- AVX2 and AVX-512BW: `_mm256_cvtph_ps` / `_mm512_cvtph_ps`.
- NEON: `vcvt_f32_f16` under `SIMD_NEON_FP16_ENABLE`, and `Base::Float16ToFloat32` otherwise.
- SSE4.1 has no FP16 convert; it calls `Base::Float16ToFloat32`.
- BF16 `Load1` stays on `Base::BFloat16ToFloat32` except in an AVX-512BF16 translation unit.

AVX-512FP16 intrinsics (`_mm512_loadu_ph`, `__m512h`) belong only in `SimdAmxBf16*.cpp`. GCC 11, which CI still builds, does not implement AVX-512FP16, and the GCC 10/11 jobs compile with `SIMD_AMXBF16=OFF`. GCC 10 also fails on some AMX and FP16 constructs that GCC 13 accepts. Keep those constructs inside the GCC 13 TUs.

### Kernel selection

`Preferable(const ConvParam&)` is how a newer kernel is allowed to run. Select it on the shapes where it is faster, and write the measured reason next to the threshold. `SynetConvolution16bNhwcSpecV4::Preferable` is the pattern: NHWC, `group == 1`, dilation 1, stride 1, kernel larger than 1, channels at least 32, `K >= 768`, and `batch > 1`. For `dstW >= 32` the weight panel is reloaded, so the BF16 weight volume stays at or below 1.5 MB. SpecV4 is left unused for `batch <= 1`.

AMX preprocessing zeroes padding and the channel tail up to the next multiple of 32. A source or destination channel count that is not a multiple of 32 is a supported shape. Zero that tail; do not reject the shape.

A fast path that copies a non-overlapping window, such as `SynetDeconvolution32fGemmNN::RowToImg`, requires the kernel to equal both strides. NHWC Gemm deconvolution also runs for `group != 1`.

### SVE and SVE2

An SVE or SVE2 kernel that is slower than the NEON kernel needs a different instruction sequence, not a larger unroll. Load or store one vector and reorder with `svtbl_u8` or `svtbl2_u8`. Interleaved loads and stores such as `svld4_u8` and `svst4_u8` are the slower sequence on the cores this library targets.

SVE vector length is not a compile-time constant. Use `Sve2::SveSize` and predicates. `SIMD_ALIGN` follows `SIMD_SVE2_VECTOR_SIZE_MAX` in SVE2 builds.

### Bounds and rejected input

Image and tensor code is correct for height 1, height 2, width 1, width 2, odd widths, and width equal to the vector length. The last column and the last row are part of the image. A kernel that reads a neighbor clamps the index before the load.

These shapes failed in 2026 and are the ones to cover when touching the same code: Bayer conversion at width 2, `ReduceGray3x3` on an odd width, `ReduceGray4x4` and the filters on a 1-row or 2-row image, the last border row of a single-row image, sparse bicubic `RunS` at the edge columns, bilinear `WarpAffine`, `DrawLine` with large coordinates, `SynetGridSample2d` reflection padding, `SegmentationShrinkRegion` column search, and SSE4.1/AVX2 `RecursiveBilateralFilter` past the row.

Loaders and savers reject input they cannot read. `ImagePngLoader` rejects an empty PLTE chunk. `ImageSaverParam::Validate` rejects an unsupported pixel format. Return an error from the validator before any pixel loop.

## Tests

Every public function has an auto test. `./Test -m=a` runs each enabled ISA against Base and, in a Release build, records performance. Name the test so `-fi=` matches the function (`-fi=SynetFloatBinaryOperation`). The Python wrapper uses `-i` and `-e`, not `-fi` and `-fe`.

Cover, in the same test, the cases the kernel claims to support:

- sizes that are not a multiple of the vector, including a size smaller than one vector and a size equal to one vector;
- both broadcast shapes when the kernel has them;
- FP32, FP16, and BF16 inputs and outputs when `Valid()` allows them;
- `group != 1` when the kernel accepts it.

Compare through the public `Forward` (or the C function), the way `TestSynetFloatBinaryOperation.cpp` does. Fill the destination with a sentinel before the call so an untouched tail fails the compare.

Renaming a class renames its test and the filter string in the same change. Removing an API removes its tests in the same change. A compiler failure is fixed or wrapped with the version guard; leaving a test disabled needs a comment that names the compiler.

Fuzz targets live in `src/Fuzz` and are registered in `prj/cmake/Fuzz.cmake`. `SIMD_FUZZ` is off by default. Build them with one job (`--parallel 1`); an ASan plus libFuzzer link is large. New fuzzers added in this period cover image load, YUV, resizer, pooling, image save, GEMM, `SynetConvolution32f`, Gaussian blur, and recursive bilateral filter.

## Build and CI limits

CMake source globs are in `prj/cmake/x86.cmake` and `prj/cmake/arm.cmake`. A new `SimdSse41Foo.cpp` is picked up on Linux and missed by MSVC until it is added to `prj/vs2022/Sse41.vcxproj` and `Sse41.vcxproj.filters`. A header included by that `.cpp` is a `ClInclude` of the ISA project and of `Simd.vcxproj`. Test sources go in `Test.vcxproj` and `Test.vcxproj.filters`.

Compiler floors, from `prj/cmake/x86.cmake` and `.github/workflows/cmake.yml`:

- GCC 10 and GCC 11 jobs run Debug and Release with `SIMD_AMXBF16=OFF`. Code in Base, SSE4.1, AVX2, AVX-512BW, and AVX-512BF16 still has to compile there.
- AVX-512BF16 needs GCC 10+ and binutils 2.34+.
- AMX and AVX-512FP16 need GCC 13+ and binutils 2.34+. CI turns them on only in the GCC 13 job.
- A GCC 13 Debug (`-O0 -g`) compile of the AMX-BF16 dynamic quantized GEMM peaks near 19 GB and was OOM-killed on a 16 GB runner. Growing those TUs means checking that Debug job, keeping its debug info small, and building it with low parallelism.

MinGW `Test.exe` is compiled without `-mavx2` and without `-march=native`. `-mavx2` can `vmovaps`-fault on the 16-byte Windows stack, and `-march=native` can enable AVX-512 in the harness while those TUs are not linked. The link line sets `--stack,8388608`. Leave both as they are.

The Conan recipe hard-codes the C++ standard. `compiler.cppstd` is not part of `package_id`, and the CMake toolchain file does not inject the profile standard.

`SIMD_RUNTIME` is on by default: the binary picks the ISA at runtime from CPUID. Do not assume the machine that compiled the file is the machine that runs it.

## Public API, help, and release notes

Public comments are Doxygen on the declarations. The config is `prj/txt/DoxygenConfig.txt`; it reads `SimdLib.h`, the C++ headers, and `py/SimdPy/Simd.py`. Regenerate `docs/help` with `prj/cmd/GenerateHelp.cmd` (it needs `doxygen.exe`) when an API comment changes. Update the comment in the same commit either way.

Release notes for the current version are the first section of `docs/2027.html`. Add a bullet to the list that matches the change, in the same voice as the surrounding bullets. The lists are:

- Algorithms: New features, Improving, Bug fixing, Removing, Renaming.
- Infrastructure.
- Test framework: the same five lists, for tests.
- Documentation, for help text and this file.

Name the class or the C function and the ISAs. "Base implementation, SSE4.1, AVX2, AVX-512BW, NEON, SVE2 optimizations of class SynetFloatBinaryOperationUniversal" is the expected shape. A removal names each C function and the C++ wrapper. A rename names the old symbol and the new symbol. Leave the release date line as the maintainer wrote it.

## Source style

Match the file you are editing. New files follow `SimdSse41SynetFloatBinaryOperation.cpp`:

- The MIT header, copyright `2011-2026 Yermalayeu Ihar`, include guard `__SimdName_h__` on headers.
- 4-space indent, Allman braces, `namespace Simd` then the ISA namespace.
- `//-------------------------------------------------------------------------------------------------` between classes.
- `SIMD_INLINE` on the small `Load`, `Store`, and arithmetic helpers.
- A `Param` struct with `Valid()`, and a class that holds that param.

Do not reformat a whole older file to match. Some of them still use tabs.

## Cursor Cloud specific instructions

### What this repo is

The **Simd Library** is a native C/C++ image processing and ML library. There is no web app or long-running dev server. End-to-end validation is **CMake build → run `Test` (and optionally `Test.py`)** from `build/` with the repo root passed via `-r=..`.

### System packages (first-time / fresh VM)

Install before the first CMake configure:

```bash
sudo apt-get update
sudo apt-get install -y g++ libstdc++-13-dev build-essential cmake python3-numpy
```

The default `/usr/bin/c++` may be Clang without `libstdc++` linked; **use g++** for CMake (see configure below).

### Configure and build (from repo root)

```bash
cmake ./prj/cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_C_COMPILER=gcc \
  -DSIMD_TOOLCHAIN="g++" \
  -DSIMD_TARGET="" \
  -DSIMD_AVX512VNNI=ON \
  -DSIMD_AVX512BF16=ON \
  -DSIMD_AMXBF16=ON \
  -DSIMD_TEST_FLAGS="-march=native" \
  -DSIMD_SHARED=ON

cmake --build build --parallel$(nproc)
```

Artifacts: `build/Test`, `build/libSimd.so`, and (when `SIMD_PYTHON=ON`) `build/Test.py` / `build/Simd.py`.

CMake may refresh `src/Simd/SimdVersion.h` when the detected version changes; that is normal.

### Run tests

From `build/`:

```bash
export LD_LIBRARY_PATH="$(pwd):$LD_LIBRARY_PATH"   # required when SIMD_SHARED=ON
./Test "-r=.." -fi=Sobel -tt=1 -ts=1              # quick smoke (C++)
python3 ./Test.py -r=.. -i Sobel                  # Python wrapper (uses -i/-e, not -fi/-fe)
```

Full CI-style C++ run (slow):

```bash
./Test "-r=.." -m=a -tt=$(nproc) "-ot=log.txt" -ts=5 -mt=1 -w=640 -h=480 -c=256
```

See `README.md` (Test Framework) for filters (`-fi`, `-fe`), modes (`-m=a` / `-m=s`), and options.

### Lint / format

No in-repo linter or formatter is configured. Quality gate is **compile + `Test`**.

### Optional

- **OpenCV**: `-DSIMD_OPENCV=ON` (system OpenCV dev packages required).
- **Docker**: `make -C prj/docker run` (optional containerized build).
- **Static library** (default): omit `-DSIMD_SHARED=ON`; `LD_LIBRARY_PATH` not needed; Python wrapper needs shared `libSimd.so`.

### SVE/SVE2 optimization guide

- An SVE or SVE2 kernel that is slower than the NEON kernel needs a different approach. See [SVE and SVE2](#sve-and-sve2).
- Load or store one vector, then reorder with `svtbl_u8` or `svtbl2_u8`. Interleaved `svld4_u8` and `svst4_u8` are slower.
