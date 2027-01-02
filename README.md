Introduction
============

The [Simd Library](http://ermig1979.github.io/Simd) is a free open source image processing and machine learning library for C and C++ programmers.
It provides high-performance algorithms for pixel format conversion, image scaling and filtration, image statistics, motion detection, and neural network inference.

The algorithms are optimized with SIMD CPU extensions.
In particular, the library supports SSE, AVX, AVX-512, and AMX on x86/x64, and NEON, SVE, and SVE2 on ARM.

The library has a C API and C++ classes and functions that wrap it.
It supports dynamic and static linking, 32-bit and 64-bit Windows and Linux,
Microsoft Visual Studio, G++, and Clang, and both Visual Studio projects and CMake.

Library folder structure
========================

The Simd Library has the following folder structure:

* `simd/src/Simd/` - source code of the library.
* `simd/src/Test/` - test framework of the library.
* `simd/src/Fuzz/` - fuzzing targets.
* `simd/src/Use/` - examples of using the library.
* `simd/py/SimdPy/` - Python wrapper of the library.
* `simd/prj/vs2022/` - Microsoft Visual Studio 2022 project files.
* `simd/prj/cmd/` - scripts used to build the library on Windows.
* `simd/prj/cmake/` - CMake build files.
* `simd/prj/sh/` - scripts used to build the library on Linux.
* `simd/prj/txt/` - text files used to build the library.
* `simd/data/image/` - image samples.
* `simd/docs/` - documentation of the library.

Building the library for Windows
================================

To build the library and the test application for 32-bit or 64-bit Windows, use Microsoft Visual Studio 2022.
The project files are in the directory:

`simd/prj/vs2022/`

Visual Studio builds a DLL by default. CMake builds a static library unless `-DSIMD_SHARED=ON`.
To build a static library from Visual Studio, set the Configuration Type of the **Simd** project to Static Library and uncomment `#define SIMD_STATIC` in:

`simd/src/Simd/SimdConfig.h`

The same tree can be built with CMake and MinGW:

	mkdir build
	cd build
	cmake ..\prj\cmake -DSIMD_TOOLCHAIN="your_toolchain\bin\g++" -DSIMD_TARGET="x86_64" -DCMAKE_BUILD_TYPE="Release" -G "MinGW Makefiles"
	mingw32-make

Building the library for Linux
==============================

To build the library and the test application for 32-bit or 64-bit Linux, use CMake.
The CMake files are in the directory:

`simd/prj/cmake/`

The library can be built for x86/x64 and ARM (32/64) with G++ or Clang.
A native build with the current `g++` is:

	mkdir build
	cd build
	cmake ../prj/cmake -DSIMD_TOOLCHAIN="" -DSIMD_TARGET=""
	make

Cross-compilation uses `SIMD_TOOLCHAIN` and `SIMD_TARGET`.
For 32-bit ARM:

	mkdir build
	cd build
	cmake ../prj/cmake -DSIMD_TOOLCHAIN="/your_toolchain/usr/bin/arm-linux-gnueabihf-g++" -DSIMD_TARGET="arm" -DCMAKE_BUILD_TYPE="Release"
	make

For 64-bit ARM:

	mkdir build
	cd build
	cmake ../prj/cmake -DSIMD_TOOLCHAIN="/your_toolchain/usr/bin/aarch64-linux-gnu-g++" -DSIMD_TARGET="aarch64" -DCMAKE_BUILD_TYPE="Release"
	make

The library and the test application are written to the current directory.

Additional build parameters:

* `SIMD_AVX512` - Enables AVX-512F, AVX-512CD, AVX-512VL, AVX-512DQ, and AVX-512BW. On by default.
* `SIMD_AVX512VNNI` - Enables AVX-512-VNNI. On by default. Also turns `SIMD_AVX512` on.
* `SIMD_AVX512BF16` - Enables AVX-512-BF16. Off by default. Also turns `SIMD_AVX512VNNI` on. On Linux the sources are built with GCC 10 or newer and binutils 2.34 or newer.
* `SIMD_AMXBF16` - Enables AMX-BF16, AMX-INT8, and AVX-512FP16. Off by default. Also turns `SIMD_AVX512BF16` on. On Linux the sources are built with GCC 13 or newer and binutils 2.34 or newer.
* `SIMD_AMX_EMULATE` - Emulates AMX-BF16 algorithms with AVX-512BW. Off by default. On Linux this still compiles the AMX sources with GCC 13 or newer, without the binutils check used by `SIMD_AMXBF16`.
* `SIMD_SVE2` - Enables SVE and SVE2. Off by default.
* `SIMD_TEST` - Builds the test framework. On by default.
* `SIMD_FUZZ` - Builds fuzzing targets. Off by default. Requires `LIB_FUZZING_ENGINE`.
* `SIMD_INFO` - Prints build information. On by default.
* `SIMD_PERF` - Enables internal performance statistics. Off by default.
* `SIMD_SHARED` - Builds a shared library. Off by default. The Python wrapper loads `libSimd.so` or `Simd.dll`, so it needs this option.
* `SIMD_GET_VERSION` - Runs the script that writes the Simd Library version. On by default.
* `SIMD_SYNET` - Enables Synet optimizations. On by default.
* `SIMD_HIDE` - Hides internal functions of the library. Off by default. Ignored when the test framework is built, because the tests call those functions.
* `SIMD_RUNTIME` - Selects the fastest algorithm at run time. On by default.
* `SIMD_TEST_FLAGS` - Extra compiler flags for the test framework.
* `SIMD_OPENCV` - Uses OpenCV in the test framework. Off by default.
* `SIMD_INSTALL` - Enables the install target. On by default.
* `SIMD_UNINSTALL` - Enables the uninstall target. On by default.
* `SIMD_PYTHON` - Enables the Python wrapper. On by default.

Building fuzzing targets
========================

The `simd_load_fuzzer` target loads an in-memory image through `Simd::View::Load`
in Gray8, Bgr24, Bgra32, and Rgb24 formats. It exercises image decoding and the
associated pixel format conversions. The harness is shared with OSS-Fuzz.

To build locally on Linux with Clang and libFuzzer, run from the repository root:

```sh
CC=clang CXX=clang++ CFLAGS="-fsanitize=fuzzer-no-link,address" \
CXXFLAGS="-fsanitize=fuzzer-no-link,address" \
cmake -S prj/cmake -B build-fuzz \
	-DSIMD_FUZZ=ON -DSIMD_TEST=OFF \
	-DLIB_FUZZING_ENGINE="-fsanitize=fuzzer"
cmake --build build-fuzz --target simd_load_fuzzer --parallel 1
mkdir -p build-fuzz/corpus
./build-fuzz/simd_load_fuzzer build-fuzz/corpus data/image -max_total_time=60
```

`LIB_FUZZING_ENGINE` accepts linker flags or an engine library, either as a CMake
cache variable or as an environment variable. OSS-Fuzz supplies the compiler,
instrumentation flags, and engine through its environment, so the same target
can be built with libFuzzer, AFL, or Honggfuzz. Fuzzing does not require the
test executable. Building with one job limits peak memory use.

Using the library
=================

From C, include:

    #include "Simd/SimdLib.h"

From C++, include:

    #include "Simd/SimdLib.hpp"

To use [Simd::Motion](http://ermig1979.github.io/Simd/help/namespace_simd_1_1_motion.html), include:

    #include "Simd/SimdMotion.hpp"

The Python wrapper is `py/SimdPy/Simd.py`. Build the shared library (`-DSIMD_SHARED=ON`); CMake then copies the wrapper into the build directory. Call `Simd.Lib.Init()` before any other API. The Python tests take `-i` and `-e` filters, not the C++ `-fi` and `-fe` filters:

	python3 ./Test.py -r=.. -i Sobel

Package managers
================

You can download and install Simd with the [vcpkg](https://github.com/Microsoft/vcpkg) dependency manager:

    git clone https://github.com/Microsoft/vcpkg.git
    cd vcpkg
    ./bootstrap-vcpkg.sh
    ./vcpkg integrate install
    ./vcpkg install simd

The simd port in vcpkg is kept up to date by Microsoft team members and community contributors. If the version is out of date, please [create an issue or pull request](https://github.com/Microsoft/vcpkg) on the vcpkg repository.

Interaction with OpenCV
=======================

To convert between Simd and OpenCV types, define `SIMD_OPENCV_ENABLE` before the Simd headers:

    #include <opencv2/core/core.hpp>
    #define SIMD_OPENCV_ENABLE
    #include "Simd/SimdLib.hpp"

The following types can be converted:

* `cv::Point`, `cv::Size` <--> `Simd::Point`.
* `cv::Rect` <--> `Simd::Rectangle`.
* `cv::Mat` <--> `Simd::View`.

Test framework
==============

The test suite checks that the library is correct and measures its performance.
Every API function has a set of tests.
Run the test application from the build directory:

	./Test -m=a -tt=1 -fi=Sobel -ot=log.txt

The parameters in that example are:

* `-m=a` - automatic checking, including performance tests (Release builds only).
Implementations of each function are compared with each other
(a scalar implementation and implementations that use SIMD instructions such as SSE4.1, AVX2, and others).
`-m=s` runs the special tests instead.
* `-tt=1` - number of test threads. Use `-1` for every available thread and `-2` for half of them. A negative value divides the hardware thread count; a positive value is limited to that count. `0` runs the tests on the calling thread.
* `-fi=Sobel` - include filter. Only functions whose names contain `Sobel` are tested.
Omit this parameter to run the full suite.
Several filters can be passed; a function is included when its name matches at least one of them.
* `-ot=log.txt` - text report file. The report is also printed to the console.

Other parameters:

* `--help` or `-?` prints this help message.
* `-r=../..` sets the project root. The default is `..` on Linux and `../..` with Microsoft Visual C++.
* `-pa=1` prints alignment statistics.
* `-pi=1` prints internal performance statistics. The CMake option `SIMD_PERF` must be ON.
* `-c=512` is the number of channels in the performance-test image.
* `-h=1080` is the height of the performance-test image.
* `-w=1920` is the width of the performance-test image.
* `-oh=log.html` is the HTML report file.
* `-s=sample.avi` is the video source for the `Simd::Motion` test.
* `-o=output.avi` is the annotated video written by the `Simd::Motion` test.
* `-wt=1` is the number of threads used to parallelize algorithms. Values below 1 are raised to 1, and values above the hardware thread count are lowered to that count.
* `-fe=Abs` is an exclude filter.
* `-mt=100` is the minimum test execution time, in milliseconds.
* `-lc=1` fills the CPU cache between test runs so a later run does not reuse cached data.
* `-ri=city.jpg` is the name of a real image used by some tests. The file must be in the `data/image` directory under the project root.
* `-tr=2` is the number of times to repeat each test.
* `-ts=1` prints the execution time of each test that ran for at least this many seconds. `0` (the default) prints nothing.
* `-cc=1` checks the C++ API.
* `-de=2` disables SIMD extensions by bit flags: `1` - Base, `2` - SSE4.1/NEON, `4` - AVX2/SVE2, `8` - AVX-512BW, `16` - AVX-512VNNI, `32` - AVX-512BF16, `64` - AMX-BF16. Combine the bits to disable more than one extension.
* `-wu=100` is the CPU warm-up time, in milliseconds.
* `-pt=1` pins threads to CPU cores.
