/*
* Tests for Simd Library (http://ermig1979.github.io/Simd).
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
#include "Test/TestCompare.h"
#include "Test/TestFile.h"
#include "Test/TestPerformance.h"
#include "Test/TestString.h"
#include "Test/TestRandom.h"
#include "Test/TestOptions.h"

#include "Simd/SimdImageLoad.h"
#include "Simd/SimdImageSave.h"

#include "Simd/SimdDrawing.hpp"
#include "Simd/SimdFont.hpp"

namespace Test
{
    const int DebugImageSave = 1;

    SIMD_INLINE int GetMaxJpegError(int quality, const Options & options)
    {
        if (!options.realImage.empty())
            return 4;
#if defined(_WIN32)
#if !defined(NDEBUG)
        return quality <= 10 ? 32 : 18;
#else
        return quality <= 10 ? 32 : 18;
#endif
#else
        return 9;
#endif
    }

    //-------------------------------------------------------------------------------------------------

    bool GetTestImage(View& image, size_t width, size_t height, View::Format format, 
        const String& desc1, const String& desc2, SimdImageFileType file, int quality, uint8_t ** data, size_t *size, const Options & options)
    {
        bool result = true;
        String path;
        if (options.realImage.empty())
        {
            TEST_LOG_SS(Info, "Test " << desc1 << " & " << desc2 << " [" << width << ", " << height << "].");
            image.Recreate(width, height, format, NULL, TEST_ALIGN(width));
#if 0
            Srand(0);
            View buffer(image.Size(), image.format);
            FillRandom(buffer);
            Simd::MeanFilter3x3(buffer, image);
#else
            CreateTestImage(image, 10, 10);
#endif
        }
        else
        {
            path = options.rootPath + "/data/image/" + options.realImage;
            if (!image.Load(path, format))
            {
                TEST_LOG_SS(Error, "Can't load image from '" << path << "'!");
                return false;
            }
            TEST_LOG_SS(Info, "Test " << desc1 << " & " << desc2 << " at " << options.realImage << " [" << image.width << "x" << image.height << "].");
        }
        if (data && size)
        {
            if(ToLower(ExtensionByPath(path)) == ToExtension(file))
                result = FileLoad(path.c_str(), data, size);
            else
            {
                *data = SimdImageSaveToMemory(image.data, image.stride, image.width, image.height, (SimdPixelFormatType)image.format, file, quality, size);
                result = *data && *size;
            }
        }        
        TEST_ALIGN(SIMD_ALIGN);
        return result;
    }

    bool SaveTestImage(const View& image, SimdImageFileType file, int quality, const String & suffix = "")
    {
        if (file < SimdImageFilePpmBin)
            return true;
        std::stringstream ss;
        ss << ToString(image.format);
        if (file == SimdImageFilePpmBin)
            ss << suffix << ".ppm";
        else if (file == SimdImageFilePng)
            ss << suffix << ".png";
        else if (file == SimdImageFileBmp)
            ss << suffix << ".bmp";
        if (file == SimdImageFileJpeg)
            ss << "_" << ToString(quality) << suffix << ".jpg";
        const String dir = "_out";
        String path = MakePath(dir, ss.str());
        return CreatePathIfNotExist(dir, false) && image.Save(path, file, quality);
    }

    //-------------------------------------------------------------------------------------------------

    namespace
    {
        struct FuncSM
        {
            typedef Simd::ImageSaveToMemoryPtr FuncPtr;

            FuncPtr func;
            String desc;

            FuncSM(const FuncPtr& f, const String& d) : func(f), desc(d) {}

            void Update(View::Format format, SimdImageFileType file, int quality)
            {
                desc = desc + "[" + ToString(format) + "-" + ToString(file) + 
                    (file == SimdImageFileJpeg ? String("-") + ToString(quality) : String("")) + "]";
            }

            void Call(const View& src, SimdImageFileType file, int quality, uint8_t** data, size_t* size) const
            {
                TEST_PERFORMANCE_TEST(desc);
                *data = func(src.data, src.stride, src.width, src.height, (SimdPixelFormatType)src.format, file, quality, size);
            }
        };
    }

#define FUNC_SM(func) \
    FuncSM(func, std::string(#func))

    bool ImageSaveToMemoryAutoTest(size_t width, size_t height, View::Format format, SimdImageFileType file, int quality, FuncSM f1, FuncSM f2, const Options & options)
    {
        bool result = true;

        f1.Update(format, file, quality);
        f2.Update(format, file, quality);

        View src;
        if (!GetTestImage(src, width, height, format, f1.desc, f2.desc, file, quality, NULL, NULL, options))
            return false;

        uint8_t* data1 = NULL, * data2 = NULL;
        size_t size1 = 0, size2 = 0;

        TEST_EXECUTE_AT_LEAST_MIN_TIME(if (data1) Simd::Free(data1); f1.Call(src, file, quality, &data1, &size1));

        TEST_EXECUTE_AT_LEAST_MIN_TIME(if (data2) SimdFree(data2); f2.Call(src, file, quality, &data2, &size2));

        if (file == SimdImageFileJpeg)
        {
            View dst1, dst2;
            if (dst1.Load(data1, size1, format) && dst2.Load(data2, size2, format))
            {
                int differenceMax = GetMaxJpegError(quality, options);
                result = result && Compare(dst1, dst2, differenceMax, true, 64, 0, "dst1 & dst2");
                if (!result)
                {
                    SaveTestImage(dst1, file, quality, "_1");
                    SaveTestImage(dst2, file, quality, "_2");
                    SaveTestImage(src, SimdImageFilePpmBin, 100, "_error");
                }
            }
            else
            {
                TEST_LOG_SS(Error, "Can't load images from memory!");
                result = false;
            }
        }
        else
            result = result && Compare(data1, size1, data2, size2, 0, true, 64);

        if (data1)
            Simd::Free(data1);
        if (data2)
            SimdFree(data2);

        if(DebugImageSave)
            SaveTestImage(src, file, quality);

        return result;
    }

    bool ImageSaveToMemoryAutoTest(View::Format format, SimdImageFileType file, int quality, const FuncSM& f1, const FuncSM& f2, const Options & options)
    {
        bool result = true;

        result = result && ImageSaveToMemoryAutoTest(W, H, format, file, quality, f1, f2, options);
#if !defined(TEST_REAL_IMAGE)
        result = result && ImageSaveToMemoryAutoTest(W + O, H - O, format, file, quality, f1, f2, options);
#endif
        return result;
    }

    bool ImageSaveToMemoryAutoTest(const FuncSM & f1, const FuncSM& f2, const Options & options)
    {
        bool result = true;

        std::vector<View::Format> formats({ View::Gray8, View::Bgr24, View::Bgra32, View::Rgb24, View::Rgba32});
        for (int format = 0; format < (int)formats.size(); format++)
        {
            for (int file = (int)SimdImageFilePgmTxt; file <= (int)SimdImageFileBmp; file++)
            {
                if (file == SimdImageFileJpeg)
                {
                    result = result && ImageSaveToMemoryAutoTest(formats[format], (SimdImageFileType)file, 100, f1, f2, options);
                    //result = result && ImageSaveToMemoryAutoTest(formats[format], (SimdImageFileType)file, 95, f1, f2);
                    //result = result && ImageSaveToMemoryAutoTest(formats[format], (SimdImageFileType)file, 85, f1, f2);
                    result = result && ImageSaveToMemoryAutoTest(formats[format], (SimdImageFileType)file, 10, f1, f2, options);
                }
                result = result && ImageSaveToMemoryAutoTest(formats[format], (SimdImageFileType)file, 65, f1, f2, options);
            }
        }

        return result;
    }

    bool ImageSaveUnsupportedFormatAutoTest(View::Format format, SimdImageFileType file, const FuncSM& f)
    {
        TEST_LOG_SS(Info, "Test " << f.desc << " for unsupported " << ToString(format) << " and " << ToString(file) << ".");

        View src(W, H, format, NULL, TEST_ALIGN(W));
        Simd::Fill(src, 0);

        size_t size = 0;
        uint8_t* data = f.func(src.data, src.stride, src.width, src.height, (SimdPixelFormatType)format, file, 65, &size);
        if (data)
        {
            SimdFree(data);
            TEST_LOG_SS(Error, "No saver encodes " << ToString(format) << ", so it has to be rejected!");
            return false;
        }

        return true;
    }

    bool ImageSaveUnsupportedFormatAutoTest(const FuncSM& f)
    {
        bool result = true;

        std::vector<View::Format> formats({ View::Uv16, View::Int16, View::Int32, View::Int64, View::Float,
            View::Double, View::BayerGrbg, View::BayerGbrg, View::BayerRggb, View::BayerBggr, View::Hsv24, View::Hsl24 });
        for (int format = 0; format < (int)formats.size(); format++)
            for (int file = (int)SimdImageFilePgmTxt; file <= (int)SimdImageFileBmp; file++)
                result = result && ImageSaveUnsupportedFormatAutoTest(formats[format], (SimdImageFileType)file, f);

        return result;
    }

    bool ImageSaveToMemoryAutoTest(const Options & options)
    {
        bool result = true;

        if (TestBase(options))
        {
            result = result && ImageSaveToMemoryAutoTest(FUNC_SM(Simd::Base::ImageSaveToMemory), FUNC_SM(SimdImageSaveToMemory), options);
            result = result && ImageSaveUnsupportedFormatAutoTest(FUNC_SM(SimdImageSaveToMemory));
        }

#ifdef SIMD_SSE41_ENABLE
        if (Simd::Sse41::Enable && TestSse41(options))
            result = result && ImageSaveToMemoryAutoTest(FUNC_SM(Simd::Sse41::ImageSaveToMemory), FUNC_SM(SimdImageSaveToMemory), options);
#endif 

#ifdef SIMD_AVX2_ENABLE
        if (Simd::Avx2::Enable && TestAvx2(options))
            result = result && ImageSaveToMemoryAutoTest(FUNC_SM(Simd::Avx2::ImageSaveToMemory), FUNC_SM(SimdImageSaveToMemory), options);
#endif 

#ifdef SIMD_AVX512BW_ENABLE
        if (Simd::Avx512bw::Enable && TestAvx512bw(options))
            result = result && ImageSaveToMemoryAutoTest(FUNC_SM(Simd::Avx512bw::ImageSaveToMemory), FUNC_SM(SimdImageSaveToMemory), options);
#endif 

#ifdef SIMD_SVE2_ENABLE
        if (Simd::Sve2::Enable && TestSve2(options))
            result = result && ImageSaveToMemoryAutoTest(FUNC_SM(Simd::Sve2::ImageSaveToMemory), FUNC_SM(SimdImageSaveToMemory), options);
#endif

#ifdef SIMD_NEON_ENABLE
        if (Simd::Neon::Enable && TestNeon(options))
            result = result && ImageSaveToMemoryAutoTest(FUNC_SM(Simd::Neon::ImageSaveToMemory), FUNC_SM(SimdImageSaveToMemory), options);
#endif 

        return result;
    }

    //-------------------------------------------------------------------------------------------------

    namespace
    {
        struct FuncSNJM
        {
            typedef uint8_t* (*FuncPtr)(const uint8_t* y, size_t yStride, const uint8_t* uv, size_t uvStride,
                size_t width, size_t height, SimdYuvType yuvType, int quality, size_t* size);

            FuncPtr func;
            String desc;

            FuncSNJM(const FuncPtr& f, const String& d) : func(f), desc(d) {}

            void Update(int quality, SimdYuvType yuvType)
            {
                desc = desc + "[" + ToString(quality) + "]";
            }

            void Call(const View& y, const View& uv, SimdYuvType yuvType, int quality, uint8_t** data, size_t* size) const
            {
                TEST_PERFORMANCE_TEST(desc);
                *data = func(y.data, y.stride, uv.data, uv.stride, y.width, y.height, yuvType, quality, size);
            }
        };
    }

#define FUNC_SNJM(func) \
    FuncSNJM(func, std::string(#func))

    bool Nv12SaveAsJpegToMemoryAutoTest(size_t width, size_t height, SimdYuvType yuvType, int quality, FuncSNJM f1, FuncSNJM f2, const Options & options)
    {
        bool result = true;

        f1.Update(quality, yuvType);
        f2.Update(quality, yuvType);

        View bgra;
        if (!GetTestImage(bgra, width, height, View::Bgra32, f1.desc, f2.desc, SimdImageFileJpeg, quality, NULL, NULL, options))
            return false;

        View y(width, height, View::Gray8);
        View u(width / 2, height / 2, View::Gray8);
        View v(width / 2, height / 2, View::Gray8);
        SimdBgraToYuv420pV2(bgra.data, bgra.stride, bgra.width, bgra.height, y.data, y.stride, u.data, u.stride, v.data, v.stride, yuvType);

        View uv(width / 2, height / 2, View::Uv16);
        Simd::InterleaveUv(u, v, uv);

        uint8_t* data1 = NULL, * data2 = NULL;
        size_t size1 = 0, size2 = 0;

        TEST_EXECUTE_AT_LEAST_MIN_TIME(if (data1) Simd::Free(data1); f1.Call(y, uv, yuvType, quality, &data1, &size1));

        TEST_EXECUTE_AT_LEAST_MIN_TIME(if (data2) SimdFree(data2); f2.Call(y, uv, yuvType, quality, &data2, &size2));

        View dst1, dst2;
        if (dst1.Load(data1, size1, View::Bgra32) && dst2.Load(data2, size2, View::Bgra32))
        {
            int differenceMax = GetMaxJpegError(quality, options);
            result = result && Compare(dst1, dst2, differenceMax, true, 64, 0, "dst1 & dst2");
            if (!result)
            {
                const String dir = "_out";
                if (CreatePathIfNotExist(dir, false))
                {
                    FileSave(data1, size1, MakePath(dir, String("Bgra32_") + ToString(quality) + "_saved_1.jpg").c_str());
                    FileSave(data2, size2, MakePath(dir, String("Bgra32_") + ToString(quality) + "_saved_2.jpg").c_str());
                }
                SaveTestImage(dst1, SimdImageFileJpeg, quality, "_reload_1");
                SaveTestImage(dst2, SimdImageFileJpeg, quality, "_reload_2");
                SaveTestImage(bgra, SimdImageFilePpmBin, 100, "_src_error");
            }
        }
        else
        {
            TEST_LOG_SS(Error, "Can't load images from memory!");
            result = false;
        }

        if (data1)
        {
            if (DebugImageSave)
            {
                const String dir = "_out";
                if (CreatePathIfNotExist(dir, false))
                {
                    String path = MakePath(dir, String("Bgra32_") + ToString(quality) + "_nv12.jpg");
                    FileSave(data1, size1, path.c_str());
                }
            }
            Simd::Free(data1);
        }
        if (data2)
            SimdFree(data2);

        if(DebugImageSave)
            SaveTestImage(bgra, SimdImageFileJpeg, quality, "_src");

        return result;
    }

    bool Nv12SaveAsJpegToMemoryAutoTest(const FuncSNJM& f1, const FuncSNJM& f2, const Options & options)
    {
        bool result = true;

        Ints qualities({ 100, 95, 85, 65, 10 });
        std::vector<SimdYuvType> yuvTypes({ SimdYuvTrect871 });

        for (size_t t = 0; t < yuvTypes.size() && result; ++t)
        {
            for (size_t q = 0; q < qualities.size() && result; ++q)
            {
                result = result && Nv12SaveAsJpegToMemoryAutoTest(W, H, yuvTypes[t], qualities[q], f1, f2, options);
#if !defined(TEST_REAL_IMAGE)
                result = result && Nv12SaveAsJpegToMemoryAutoTest(W + E, H - E, yuvTypes[t], qualities[q], f1, f2, options);
#endif
            }
        }

        return result;
    }

    bool Nv12SaveAsJpegToMemoryAutoTest(const Options & options)
    {
        bool result = true;

        if (TestBase(options))
            result = result && Nv12SaveAsJpegToMemoryAutoTest(FUNC_SNJM(Simd::Base::Nv12SaveAsJpegToMemory), FUNC_SNJM(SimdNv12SaveAsJpegToMemory), options);

#ifdef SIMD_SSE41_ENABLE
        if (Simd::Sse41::Enable && TestSse41(options))
            result = result && Nv12SaveAsJpegToMemoryAutoTest(FUNC_SNJM(Simd::Sse41::Nv12SaveAsJpegToMemory), FUNC_SNJM(SimdNv12SaveAsJpegToMemory), options);
#endif 

#ifdef SIMD_AVX2_ENABLE
        if (Simd::Avx2::Enable && TestAvx2(options))
            result = result && Nv12SaveAsJpegToMemoryAutoTest(FUNC_SNJM(Simd::Avx2::Nv12SaveAsJpegToMemory), FUNC_SNJM(SimdNv12SaveAsJpegToMemory), options);
#endif 

#ifdef SIMD_AVX512BW_ENABLE
        if (Simd::Avx512bw::Enable && TestAvx512bw(options))
            result = result && Nv12SaveAsJpegToMemoryAutoTest(FUNC_SNJM(Simd::Avx512bw::Nv12SaveAsJpegToMemory), FUNC_SNJM(SimdNv12SaveAsJpegToMemory), options);
#endif 

#ifdef SIMD_SVE2_ENABLE
        if (Simd::Sve2::Enable && TestSve2(options))
            result = result && Nv12SaveAsJpegToMemoryAutoTest(FUNC_SNJM(Simd::Sve2::Nv12SaveAsJpegToMemory), FUNC_SNJM(SimdNv12SaveAsJpegToMemory), options);
#endif

#ifdef SIMD_NEON_ENABLE
        if (Simd::Neon::Enable && TestNeon(options))
            result = result && Nv12SaveAsJpegToMemoryAutoTest(FUNC_SNJM(Simd::Neon::Nv12SaveAsJpegToMemory), FUNC_SNJM(SimdNv12SaveAsJpegToMemory), options);
#endif 

        return result;
    }

    //-------------------------------------------------------------------------------------------------

    namespace
    {
        struct FuncSYJM
        {
            typedef uint8_t* (*FuncPtr)(const uint8_t* y, size_t yStride, const uint8_t* u, size_t uStride, const uint8_t* v, size_t vStride,
                size_t width, size_t height, SimdYuvType yuvType, int quality, size_t* size);

            FuncPtr func;
            String desc;

            FuncSYJM(const FuncPtr& f, const String& d) : func(f), desc(d) {}

            void Update(int quality, SimdYuvType yuvType)
            {
                desc = desc + "[" + ToString(quality) + "]";
            }

            void Call(const View& y, const View& u, const View& v, SimdYuvType yuvType, int quality, uint8_t** data, size_t* size) const
            {
                TEST_PERFORMANCE_TEST(desc);
                *data = func(y.data, y.stride, u.data, u.stride, v.data, v.stride, y.width, y.height, yuvType, quality, size);
            }
        };
    }

#define FUNC_SYJM(func) \
    FuncSYJM(func, std::string(#func))

    bool Yuv420pSaveAsJpegToMemoryAutoTest(size_t width, size_t height, SimdYuvType yuvType, int quality, FuncSYJM f1, FuncSYJM f2, const Options & options)
    {
        bool result = true;

        assert(width % 2 == 0 && height % 2 == 0);

        f1.Update(quality, yuvType);
        f2.Update(quality, yuvType);

        View bgra;
        if (!GetTestImage(bgra, width, height, View::Bgra32, f1.desc, f2.desc, SimdImageFileJpeg, quality, NULL, NULL, options))
            return false;

        View y(width, height, View::Gray8);
        View u(width / 2, height / 2, View::Gray8);
        View v(width / 2, height / 2, View::Gray8);
        SimdBgraToYuv420pV2(bgra.data, bgra.stride, bgra.width, bgra.height, y.data, y.stride, u.data, u.stride, v.data, v.stride, yuvType);

        uint8_t* data1 = NULL, * data2 = NULL;
        size_t size1 = 0, size2 = 0;

        TEST_EXECUTE_AT_LEAST_MIN_TIME(if (data1) Simd::Free(data1); f1.Call(y, u, v, yuvType, quality, &data1, &size1));

        TEST_EXECUTE_AT_LEAST_MIN_TIME(if (data2) SimdFree(data2); f2.Call(y, u, v, yuvType, quality, &data2, &size2));

        View dst1, dst2;
        if (dst1.Load(data1, size1, View::Bgra32) && dst2.Load(data2, size2, View::Bgra32))
        {
            int differenceMax = GetMaxJpegError(quality, options);
            result = result && Compare(dst1, dst2, differenceMax, true, 64, 0, "dst1 & dst2");
            if (!result)
            {
                SaveTestImage(dst1, SimdImageFileJpeg, quality, "_1");
                SaveTestImage(dst2, SimdImageFileJpeg, quality, "_2");
                SaveTestImage(bgra, SimdImageFilePpmBin, 100, "_error");
            }
        }
        else
        {
            TEST_LOG_SS(Error, "Can't load images from memory!");
            result = false;
        }

        if (data1)
        {
            if (DebugImageSave)
            {
                const String dir = "_out";
                if (CreatePathIfNotExist(dir, false))
                {
                    String path = MakePath(dir, String("Bgra32_") + ToString(quality) + "_yuv420p.jpg");
                    FileSave(data1, size1, path.c_str());
                }
            }
            Simd::Free(data1);
        }
        if (data2)
            SimdFree(data2);

        if(DebugImageSave)
            SaveTestImage(bgra, SimdImageFileJpeg, quality, "_src");

        return result;
    }

    bool Yuv420pSaveAsJpegToMemoryAutoTest(const FuncSYJM& f1, const FuncSYJM& f2, const Options & options)
    {
        bool result = true;

        Ints qualities({100, 95, 85, 65, 10});
        std::vector<SimdYuvType> yuvTypes({ SimdYuvTrect871 });

        for (size_t t = 0; t < yuvTypes.size() && result; ++t)
        {
            for (size_t q = 0; q < qualities.size() && result; ++q)
            {
                result = result && Yuv420pSaveAsJpegToMemoryAutoTest(W, H, yuvTypes[t], qualities[q], f1, f2, options);
#if !defined(TEST_REAL_IMAGE)
                result = result && Yuv420pSaveAsJpegToMemoryAutoTest(W + E, H - E, yuvTypes[t], qualities[q], f1, f2, options);
#endif
            }
        }

        return result;
    }

    bool Yuv420pSaveAsJpegToMemoryAutoTest(const Options & options)
    {
        bool result = true;

        if (TestBase(options))
            result = result && Yuv420pSaveAsJpegToMemoryAutoTest(FUNC_SYJM(Simd::Base::Yuv420pSaveAsJpegToMemory), FUNC_SYJM(SimdYuv420pSaveAsJpegToMemory), options);

#ifdef SIMD_SSE41_ENABLE
        if (Simd::Sse41::Enable && TestSse41(options))
            result = result && Yuv420pSaveAsJpegToMemoryAutoTest(FUNC_SYJM(Simd::Sse41::Yuv420pSaveAsJpegToMemory), FUNC_SYJM(SimdYuv420pSaveAsJpegToMemory), options);
#endif 

#ifdef SIMD_AVX2_ENABLE
        if (Simd::Avx2::Enable && TestAvx2(options))
            result = result && Yuv420pSaveAsJpegToMemoryAutoTest(FUNC_SYJM(Simd::Avx2::Yuv420pSaveAsJpegToMemory), FUNC_SYJM(SimdYuv420pSaveAsJpegToMemory), options);
#endif 

#ifdef SIMD_AVX512BW_ENABLE
        if (Simd::Avx512bw::Enable && TestAvx512bw(options))
            result = result && Yuv420pSaveAsJpegToMemoryAutoTest(FUNC_SYJM(Simd::Avx512bw::Yuv420pSaveAsJpegToMemory), FUNC_SYJM(SimdYuv420pSaveAsJpegToMemory), options);
#endif 

#ifdef SIMD_SVE2_ENABLE
        if (Simd::Sve2::Enable && TestSve2(options))
            result = result && Yuv420pSaveAsJpegToMemoryAutoTest(FUNC_SYJM(Simd::Sve2::Yuv420pSaveAsJpegToMemory), FUNC_SYJM(SimdYuv420pSaveAsJpegToMemory), options);
#endif

#ifdef SIMD_NEON_ENABLE
        if (Simd::Neon::Enable && TestNeon(options))
            result = result && Yuv420pSaveAsJpegToMemoryAutoTest(FUNC_SYJM(Simd::Neon::Yuv420pSaveAsJpegToMemory), FUNC_SYJM(SimdYuv420pSaveAsJpegToMemory), options);
#endif 

        return result;
    }

    //-------------------------------------------------------------------------------------------------

    namespace
    {
        struct FuncLM
        {
            typedef Simd::ImageLoadFromMemoryPtr FuncPtr;

            FuncPtr func;
            String desc;

            FuncLM(const FuncPtr& f, const String& d) : func(f), desc(d) {}

            void Update(View::Format format, SimdImageFileType file, int quality)
            {
                desc = desc + "[" + ToString(format) + "-" + ToString(file) +
                    (file == SimdImageFileJpeg ? String("-") + ToString(quality) : String("")) + "]";
            }

            void Call(const uint8_t* data, size_t size, View::Format format, View& dst) const
            {
                TEST_PERFORMANCE_TEST(desc);
                ((View::Format&)dst.format) = format;
                *(uint8_t**)&dst.data = func(data, size, (size_t*)&dst.stride, (size_t*)&dst.width, (size_t*)&dst.height, (SimdPixelFormatType*)&dst.format);
            }
        };
    }

#define FUNC_LM(func) \
    FuncLM(func, std::string(#func))

    bool SaveLoadCompatible(View::Format format, SimdImageFileType file, int quality)
    {
        if (file == SimdImageFilePgmTxt || file == SimdImageFilePgmBin)
            return format == View::Gray8;
        if (file == SimdImageFilePpmTxt || file == SimdImageFilePpmBin)
            return format != View::Bgra32 && format != View::Rgba32;
        if (file == SimdImageFileBmp)
            return true;
        return false;
    }

    bool ImageLoadFromMemoryAutoTest(size_t width, size_t height, View::Format format, SimdImageFileType file, int quality, FuncLM f1, FuncLM f2, const Options & options)
    {
        bool result = true;

        f1.Update(format, file, quality);
        f2.Update(format, file, quality);

        View src;
        size_t size = 0;
        uint8_t* data = NULL;
        if (!GetTestImage(src, width, height, format, f1.desc, f2.desc, file, quality, &data, &size, options))
            return false;

        View dst1, dst2;

        TEST_EXECUTE_AT_LEAST_MIN_TIME(if (dst1.data) Simd::Free(dst1.data); f1.Call(data, size, format, dst1));

        TEST_EXECUTE_AT_LEAST_MIN_TIME(if (dst2.data) SimdFree(dst2.data); f2.Call(data, size, format, dst2));

        if (file == SimdImageFileJpeg)
        {
            int differenceMax = GetMaxJpegError(quality, options);
            result = result && Compare(dst1, dst2, differenceMax, true, 64, 0, "dst1 & dst2");
            if (!result)
            {
                SaveTestImage(dst1, file, quality, "_1");
                SaveTestImage(dst2, file, quality, "_2");
                SaveTestImage(src, SimdImageFilePpmBin, 100, "_error");
            }
        }
        else
        {
            if (dst1.data && dst2.data)
                result = result && Compare(dst1, dst2, 0, true, 64, 0, "dst1 & dst2");
            if (dst1.data && SaveLoadCompatible(format, file, quality))
                result = result && Compare(dst1, src, 0, true, 64, 0, "dst1 & src");
            if (!result)
            {
                SaveTestImage(dst1, file, quality, "_1");
                SaveTestImage(dst2, file, quality, "_2");
                SaveTestImage(src, SimdImageFilePpmBin, 100, "_error");
            }
        }

        if (dst1.data)
            Simd::Free(dst1.data);
        if (dst2.data)
            SimdFree(dst2.data);
        SimdFree(data);

        return result;
    }

    bool ImageLoadFromMemoryAutoTest(View::Format format, SimdImageFileType file, int quality, FuncLM f1, FuncLM f2, const Options & options)
    {
        bool result = true;

        //result = result && ImageLoadFromMemoryAutoTest(W, H, format, file, quality, f1, f2);
        result = result && ImageLoadFromMemoryAutoTest(W + O, H - O, format, file, quality, f1, f2, options);

        return result;
    }

    bool JpegBitBufferAutoTest(const FuncLM& loader)
    {
        // Five grayscale blocks, unit quantization, restart after three blocks.
        // Both Huffman codes are eight zero bits, so each block is 00, DC difference, 00.
        std::vector<uint8_t> jpeg = { 0xFF, 0xD8, 0xFF, 0xDB, 0, 67, 0 };
        jpeg.insert(jpeg.end(), 64, 1);
        jpeg.insert(jpeg.end(), {
            0xFF, 0xC0, 0, 11, 8, 0, 8, 0, 40, 1, 1, 0x11, 0,
            0xFF, 0xC4, 0, 38,
            0x00, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 8,
            0x10, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0xFF, 0xDD, 0, 4, 0, 3 });
        const size_t sos = jpeg.size();
        jpeg.insert(jpeg.end(), {
            0xFF, 0xDA, 0, 8, 1, 1, 0, 0, 63, 0,
            0, 128, 0, 0, 128, 0, 0, 0, 0 });
        const size_t rst = jpeg.size();
        jpeg.insert(jpeg.end(), { 0xFF, 0xD0, 0, 0xFF, 0, 0, 0, 0, 0, 0xFF, 0xD9 });

        // End the image before RST or SOS. Unwritten blocks must stay zero.
        const size_t ends[] = { jpeg.size() - 2, rst, sos };
        const uint8_t expected[][5] = { { 144, 160, 128, 160, 128 }, { 144, 160, 128, 0, 0 }, { 0, 0, 0, 0, 0 } };
        for (size_t i = 0; i < 3; ++i)
        {
            jpeg.resize(ends[i]);
            jpeg.insert(jpeg.end(), { 0xFF, 0xD9 });
            size_t stride = 0, w = 0, h = 0;
            SimdPixelFormatType format = SimdPixelFormatGray8;
            uint8_t* data = loader.func(jpeg.data(), jpeg.size(), &stride, &w, &h, &format);
            bool result = data && w == 40 && h == 8 && format == SimdPixelFormatGray8;
            for (size_t y = 0; result && y < h; ++y)
                for (size_t x = 0; result && x < w; ++x)
                    result = data[y * stride + x] == expected[i][x / 8];
            SimdFree(data);
            if (!result)
            {
                TEST_LOG_SS(Error, loader.desc << " failed JPEG bit buffer test at EOI offset " << ends[i]);
                return false;
            }
        }
        return true;
    }

    bool JpegSparseIdctAutoTest(const FuncLM& loader, int bits)
    {
        // DC code 0, AC code 0 with 1 or 9 amplitude bits, EOB code 10.
        // Zigzag position 9 is inside the upper 4x4 square, position 10 is outside.
        std::vector<uint8_t> jpeg = { 0xFF, 0xD8, 0xFF, 0xDB, 0, 67, 0 };
        jpeg.insert(jpeg.end(), 64, bits == 1 ? 32 : 1);
        jpeg.insert(jpeg.end(), {
            0xFF, 0xC0, 0, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0,
            0xFF, 0xC4, 0, 39,
            0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0x10, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
        const size_t ac = jpeg.size();
        jpeg.insert(jpeg.end(), { 1, 0, 0xFF, 0xDA, 0, 8, 1, 1, 0, 0, 63, 0, 0x37, 0xFF, 0xD9 });
        // A 9-bit amplitude plus the Huffman bit bypasses the 9-bit fast AC table.
        if (bits == 9)
            jpeg.insert(jpeg.end() - 2, 0x17);
        for (int run = 0; run < 10; ++run)
        {
            for (int sign = 0; sign < 2; ++sign)
            {
                jpeg[ac] = uint8_t(run * 16 + bits);
                if (bits == 1)
                    jpeg[jpeg.size() - 3] = sign ? 0x17 : 0x37;
                else
                {
                    jpeg[jpeg.size() - 4] = sign ? 0x1F : 0x20;
                    jpeg[jpeg.size() - 3] = sign ? 0xF7 : 0x17;
                }
                size_t sr = 0, sd = 0, w = 0, h = 0;
                SimdPixelFormatType format = SimdPixelFormatGray8;
                uint8_t* ref = Simd::Base::ImageLoadFromMemory(jpeg.data(), jpeg.size(), &sr, &w, &h, &format);
                bool result = ref && w == 8 && h == 8 && format == SimdPixelFormatGray8;
                uint8_t* dst = loader.func(jpeg.data(), jpeg.size(), &sd, &w, &h, &format);
                result = result && dst && w == 8 && h == 8 && format == SimdPixelFormatGray8;
                for (size_t y = 0; result && y < h; ++y)
                    result = memcmp(ref + y * sr, dst + y * sd, w) == 0;
                SimdFree(ref);
                SimdFree(dst);
                if (!result)
                {
                    TEST_LOG_SS(Error, loader.desc << " failed JPEG IDCT at zigzag position " << run + 1 << ", bits " << bits << ", sign " << sign);
                    return false;
                }
            }
        }
        return true;
    }

    bool JpegAcPairAutoTest(const FuncLM& loader)
    {
        // DC is 00, followed by 63 two-bit AC symbols (01 or 00) and no EOB.
        // The next DC looks like a valid second AC when the first reaches position 63.
        std::vector<uint8_t> jpeg = { 0xFF, 0xD8, 0xFF, 0xDB, 0, 67, 0 };
        jpeg.insert(jpeg.end(), 64, 4);
        const size_t frame = jpeg.size();
        jpeg.insert(jpeg.end(), {
            0xFF, 0xC0, 0, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0,
            0xFF, 0xC4, 0, 38,
            0x00, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
            0xFF, 0xDA, 0, 8, 1, 1, 0, 0, 63, 0 });
        const size_t scan = jpeg.size();
        uint8_t tile[64];
        const size_t sides[] = { 8, 1024 };
        for (size_t side : sides)
        {
            jpeg[frame + 5] = jpeg[frame + 7] = uint8_t(side >> 8);
            jpeg[frame + 6] = jpeg[frame + 8] = uint8_t(side);
            jpeg.resize(scan);
            jpeg.insert(jpeg.end(), side * side / 4, 0x11);
            jpeg.insert(jpeg.end(), { 0xFF, 0xD9 });
            size_t stride = 0, w = 0, h = 0;
            SimdPixelFormatType format = SimdPixelFormatGray8;
            uint8_t* data = loader.func(jpeg.data(), jpeg.size(), &stride, &w, &h, &format);
            bool result = data && w == side && h == side && format == SimdPixelFormatGray8;
            for (size_t y = 0; result && y < h; ++y)
            {
                if (side == 8)
                    memcpy(tile + y * 8, data + y * stride, 8);
                else
                    for (size_t x = 0; result && x < w; x += 8)
                        result = memcmp(tile + (y % 8) * 8, data + y * stride + x, 8) == 0;
            }
            SimdFree(data);
            if (!result)
            {
                TEST_LOG_SS(Error, loader.desc << " failed JPEG AC pair test at " << side << "x" << side);
                return false;
            }
        }
        return true;
    }

    bool JpegBlockAutoTest(size_t width, size_t height, const FuncLM& loader)
    {
        View src(width, height, View::Gray8);
        for (size_t y = 0; y < height; ++y)
        {
            for (size_t x = 0; x < width; ++x)
            {
                // Exercise all four pairs of flat and textured blocks.
                size_t mask = (x / 16 + y / 8) & 3;
                bool ac = (mask & (1 << ((x / 8) & 1))) != 0;
                // Alternate dense blocks with negative-DC blocks whose first horizontal AC is zero.
                uint8_t texture = (y & 8) ? (y & 4 ? 96 : 32) : ((x + y) & 1 ? 224 : 32);
                src.At<uint8_t>(x, y) = ac ? texture : (x & 8 ? 192 : 64);
            }
        }
        size_t size = 0;
        uint8_t* jpeg = SimdImageSaveToMemory(src.data, src.stride, width, height, SimdPixelFormatGray8, SimdImageFileJpeg, 100, &size);
        if (!jpeg)
            return false;
        size_t stride = 0, w = 0, h = 0;
        SimdPixelFormatType format = SimdPixelFormatGray8;
        uint8_t* data = loader.func(jpeg, size, &stride, &w, &h, &format);
        bool result = data && w == width && h == height && format == SimdPixelFormatGray8;
        if (result)
        {
            View dst(w, h, stride, View::Gray8, data);
            result = Compare(src, dst, 2, true, 16, 0, loader.desc);
        }
        SimdFree(data);
        SimdFree(jpeg);
        return result;
    }

    static bool PngHuffmanAutoTest(const FuncLM& loader)
    {
        // Z_HUFFMAN_ONLY, Z_SYNC_FLUSH, then a fixed block. The stored block realigns the input.
        static const uint8_t png[] = {
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
            0x00, 0x00, 0x00, 0x89, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0xCF, 0xAC, 0xD2,
            0xA0, 0x00, 0x00, 0x00, 0x31, 0x49, 0x44, 0x41, 0x54, 0x78, 0x01, 0x04, 0xC1, 0x81, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x10, 0xFF, 0xD5, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0xFF, 0xFF, 0x63, 0x60, 0x64, 0x62, 0x66,
            0x61, 0x65, 0x63, 0xE7, 0x00, 0x00, 0x01, 0x02, 0x00, 0x25, 0xE6, 0xFB, 0x42, 0x58, 0x00, 0x00,
            0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82
        };
        size_t stride = 0, width = 0, height = 0;
        SimdPixelFormatType format = SimdPixelFormatGray8;
        uint8_t* pixels = loader.func(png, sizeof(png), &stride, &width, &height, &format);
        bool ok = pixels && width == 137 && height == 1 && format == SimdPixelFormatGray8;
        for (size_t i = 0; ok && i < width; ++i)
            ok = pixels[i] == (i < 128 ? 0 : i - 128);
        SimdFree(pixels);
        if (!ok)
            TEST_LOG_SS(Error, loader.desc << " PNG Huffman block transition failed.");
        return ok;
    }

    static bool PngFiltersAutoTest(const FuncLM& loader)
    {
        // Average, Average, Paeth, Paeth, Paeth, Sub, Up. The last two Paeth rows repeat a row
        // and change only its last byte. Up reads back the reconstructed Sub row including its tail.
        static const uint8_t png[] = {
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
            0x00, 0x00, 0x00, 0x41, 0x00, 0x00, 0x00, 0x07, 0x08, 0x02, 0x00, 0x00, 0x00, 0xD8, 0x94, 0xB7,
            0x63, 0x00, 0x00, 0x00, 0x4D, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x66, 0x30, 0xCD, 0x9A,
            0xBF, 0xEB, 0xCA, 0x7B, 0xCE, 0x25, 0x0F, 0xFF, 0x88, 0x0D, 0x51, 0x06, 0xB3, 0xAA, 0x43, 0x54,
            0x52, 0xD2, 0xA3, 0x47, 0x8F, 0x92, 0xBE, 0x7C, 0xF9, 0x32, 0x44, 0x19, 0x2C, 0xAA, 0x10, 0x30,
            0x5F, 0xF5, 0xF9, 0xF3, 0xE7, 0x43, 0x94, 0xC1, 0xC2, 0x30, 0xF4, 0xC1, 0x30, 0xF0, 0x03, 0x23,
            0xE3, 0xCE, 0x77, 0xCA, 0xF3, 0xC1, 0xE0, 0xD0, 0xA1, 0x43, 0x43, 0x94, 0xC1, 0xA4, 0x3A, 0xF4,
            0x01, 0x00, 0x8D, 0x35, 0xFD, 0x50, 0x0A, 0x81, 0xDA, 0x81, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
            0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82
        };
        for (View::Format format : { View::Rgb24, View::Rgba32 })
        {
            SimdPixelFormatType dst = (SimdPixelFormatType)format;
            size_t stride = 0, width = 0, height = 0, channels = format == View::Rgb24 ? 3 : 4;
            uint8_t* pixels = loader.func(png, sizeof(png), &stride, &width, &height, &dst);
            bool ok = pixels && width == 65 && height == 7 && dst == (SimdPixelFormatType)format;
            for (size_t y = 0; ok && y < height; ++y)
            {
                const uint8_t* row = pixels + y * stride;
                for (size_t x = 0; ok && x < width; ++x)
                {
                    for (size_t c = 0; ok && c < 3; ++c)
                    {
                        size_t i = x * 3 + c;
                        uint8_t value = uint8_t((i % 9) * 53 + (y >= 2 && y <= 4 ? 2 : y) * 37 + (y == 4 && i == 194));
                        ok = row[x * channels + c] == value;
                    }
                    if (channels == 4 && row[x * channels + 3] != 255)
                        ok = false;
                }
            }
            SimdFree(pixels);
            if (!ok)
            {
                TEST_LOG_SS(Error, loader.desc << " PNG row filters failed for " << ToString(format));
                return false;
            }
        }
        return true;
    }

    static bool PngRowsAutoTest(const FuncLM& loader)
    {
        const size_t widths[] = { 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257 };
        const View::Format formats[] = { View::Gray8, View::Rgb24, View::Rgba32 };
        for (size_t width : widths)
        {
            for (View::Format format : formats)
            {
                View src(width, 3, format);
                size_t row = width * src.PixelSize();
                for (size_t y = 0; y < src.height; ++y)
                {
                    uint8_t* line = src.data + y * src.stride;
                    for (size_t x = 0; x < row; ++x)
                        line[x] = uint8_t((x % 6) * 37 + y * 13);
                    if (format == View::Rgb24)
                        line[0] = 0, line[1] = 255, line[2] = 0;
                }
                size_t size = 0;
                uint8_t* png = SimdImageSaveToMemory(src.data, src.stride, width, src.height,
                    (SimdPixelFormatType)format, SimdImageFilePng, 100, &size);
                if (!png)
                    return false;
                size_t stride = 0, w = 0, h = 0;
                SimdPixelFormatType dst = (SimdPixelFormatType)format;
                uint8_t* pixels = loader.func(png, size, &stride, &w, &h, &dst);
                bool ok = pixels && w == width && h == src.height && dst == (SimdPixelFormatType)format;
                for (size_t y = 0; ok && y < h; ++y)
                    ok = memcmp(pixels + y * stride, src.data + y * src.stride, row) == 0;
                SimdFree(pixels);
                if (ok && format == View::Rgb24)
                {
                    dst = SimdPixelFormatGray8;
                    pixels = loader.func(png, size, &stride, &w, &h, &dst);
                    ok = pixels && pixels[0] == 150;
                    SimdFree(pixels);
                }
                SimdFree(png);
                if (!ok)
                {
                    TEST_LOG_SS(Error, loader.desc << " PNG round trip failed for " << width << "x3 " << ToString(format));
                    return false;
                }
            }
        }
        return true;
    }

    bool ImageLoadFromMemoryAutoTest(const FuncLM& f1, const FuncLM& f2, const Options & options)
    {
        bool result = true;
        result = result && PngHuffmanAutoTest(f1) && PngFiltersAutoTest(f1) && PngRowsAutoTest(f1);
        result = result && JpegBitBufferAutoTest(f1);
        result = result && JpegSparseIdctAutoTest(f1, 1) && JpegSparseIdctAutoTest(f1, 9);
        result = result && JpegAcPairAutoTest(f1);
        result = result && JpegBlockAutoTest(1, 1, f1);
        result = result && JpegBlockAutoTest(71, 9, f1);
        // The same padded plane (72x16) with different visible dimensions, then a smaller plane.
        result = result && JpegBlockAutoTest(72, 16, f1);
        result = result && JpegBlockAutoTest(8, 8, f1);
        result = result && JpegBlockAutoTest(8, 32, f1);
        result = result && JpegBlockAutoTest(383, 385, f1);
        result = result && JpegBlockAutoTest(384, 384, f1);

        //result = result && ImageLoadFromMemoryAutoTest(W, H, View::Rgb24, SimdImageFileJpeg, 100, f1, f2, options);

        std::vector<View::Format> formats = { View::Gray8, View::Bgr24, View::Bgra32, View::Rgb24, View::Rgba32 };
        std::vector<SimdImageFileType> files = { /*SimdImageFilePgmTxt, SimdImageFilePgmBin, SimdImageFilePpmTxt, SimdImageFilePpmBin,*/
         SimdImageFilePng, SimdImageFileJpeg/*, SimdImageFileBmp*/ };
        for (size_t format = 0; format < formats.size(); format++)
        {
            for (size_t file = 0; file < files.size(); file++)
            {
                if (files[file] == SimdImageFileJpeg)
                {
                    result = result && ImageLoadFromMemoryAutoTest(formats[format], files[file], 100, f1, f2, options);
                    result = result && ImageLoadFromMemoryAutoTest(formats[format], files[file], 95, f1, f2, options);
                    result = result && ImageLoadFromMemoryAutoTest(formats[format], files[file], 10, f1, f2, options);
                }
                result = result && ImageLoadFromMemoryAutoTest(formats[format], files[file], 65, f1, f2, options);
            }
        }

        return result;
    }

    bool ImageLoadFromMemoryPxmOverflowTest()
    {
        // PXM numbers must not wrap into range: a text pixel of 256 used
        // to load as 0, a header width of 4294967297 as 1 (also for the
        // binary P5 header, which shares ReadHeader), and a max field of
        // 4294967551 as 255, passing the max == 255 check.
        const char* malformed[] = {
            "P2\n2 1\n255\n256 0\n",
            "P2\n2 1\n255\n0 999\n",
            "P3\n1 1\n255\n0 300 0\n",
            "P2\n4294967297 1\n255\n7\n",
            "P2\n1 4294967297\n255\n7\n",
            "P2\n1 1\n4294967551\n7\n",
            "P5\n4294967297 1\n255\n\x07",
            "P5\n1 1\n4294967551\n\x07",
        };
        for (size_t i = 0; i < sizeof(malformed) / sizeof(malformed[0]); ++i)
        {
            size_t stride = 0, width = 0, height = 0;
            SimdPixelFormatType format = SimdPixelFormatNone;
            uint8_t* data = SimdImageLoadFromMemory((const uint8_t*)malformed[i], strlen(malformed[i]), &stride, &width, &height, &format);
            if (data)
            {
                SimdFree(data);
                return false;
            }
        }
        const char* valid = "P2\n2 1\n255\n0 255\n";
        size_t stride = 0, width = 0, height = 0;
        SimdPixelFormatType format = SimdPixelFormatNone;
        uint8_t* data = SimdImageLoadFromMemory((const uint8_t*)valid, strlen(valid), &stride, &width, &height, &format);
        bool result = data && width == 2 && height == 1 && data[0] == 0 && data[1] == 255;
        if (data)
            SimdFree(data);
        return result;
    }

    bool ImageLoadFromMemoryAutoTest(const Options & options)
    {
        bool result = ImageLoadFromMemoryPxmOverflowTest();

        if (TestBase(options))
            result = result && ImageLoadFromMemoryAutoTest(FUNC_LM(Simd::Base::ImageLoadFromMemory), FUNC_LM(SimdImageLoadFromMemory), options);

#ifdef SIMD_SSE41_ENABLE
        if (Simd::Sse41::Enable && TestSse41(options))
            result = result && ImageLoadFromMemoryAutoTest(FUNC_LM(Simd::Sse41::ImageLoadFromMemory), FUNC_LM(SimdImageLoadFromMemory), options);
#endif 

#ifdef SIMD_AVX2_ENABLE
        if (Simd::Avx2::Enable && TestAvx2(options))
            result = result && ImageLoadFromMemoryAutoTest(FUNC_LM(Simd::Avx2::ImageLoadFromMemory), FUNC_LM(SimdImageLoadFromMemory), options);
#endif 

#ifdef SIMD_AVX512BW_ENABLE
        if (Simd::Avx512bw::Enable && TestAvx512bw(options))
            result = result && ImageLoadFromMemoryAutoTest(FUNC_LM(Simd::Avx512bw::ImageLoadFromMemory), FUNC_LM(SimdImageLoadFromMemory), options);
#endif 

#ifdef SIMD_SVE2_ENABLE
        if (Simd::Sve2::Enable && TestSve2(options))
            result = result && ImageLoadFromMemoryAutoTest(FUNC_LM(Simd::Sve2::ImageLoadFromMemory), FUNC_LM(SimdImageLoadFromMemory), options);
#endif

#ifdef SIMD_NEON_ENABLE
        if (Simd::Neon::Enable && TestNeon(options))
            result = result && ImageLoadFromMemoryAutoTest(FUNC_LM(Simd::Neon::ImageLoadFromMemory), FUNC_LM(SimdImageLoadFromMemory), options);
#endif 

        return result;
    }

    //-------------------------------------------------------------------------------------------------

    bool ImageLoadFromMemorySpecialTest(const String & name, View::Format format, const FuncLM& f1, const FuncLM& f2, const Options & options)
    {
        bool result = true;

        String path = options.rootPath + "/data/image/" + name;
        TEST_LOG_SS(Info, "Test " << f1.desc << " & " << f2.desc << " at " << path << " for " << ToString(format) << ".");

        size_t size = 0;
        uint8_t* data = NULL;
        if (!FileLoad(path.c_str(), &data, &size))
            return false;

        View dst1, dst2;

        f1.Call(data, size, format, dst1);

        f2.Call(data, size, format, dst2);

        int differenceMax = ToLower(ExtensionByPath(path)) == "png" ? 1 : 4;

        result = result && Compare(dst1, dst2, differenceMax, true, 64, 0, "dst1 & dst2");

        if (!result)
        {
            SimdImageFileType file = SimdImageFilePng;
            SaveTestImage(dst1, file, 100, "_1");
            SaveTestImage(dst2, file, 100, "_2");
        }

        if (dst1.data)
            Simd::Free(dst1.data);
        if (dst2.data)
            SimdFree(dst2.data);
        SimdFree(data);

        return result;
    }

    bool ImageLoadFromMemorySpecialTest(const String& name, const FuncLM& f1, const FuncLM& f2, const Options & options)
    {
        bool result = true;

        std::vector<View::Format> formats = { View::Gray8, View::Bgr24, View::Bgra32, View::Rgb24, View::Rgba32 };
        for (size_t format = 0; format < formats.size(); format++)
            result = result && ImageLoadFromMemorySpecialTest(name, formats[format], f1, f2, options);

        return result;
    }

#define SIMD_PNG_TEST
//#define SIMD_JPEG_TEST

    bool ImageLoadFromMemorySpecialTest(const FuncLM& f1, const FuncLM& f2, const Options & options)
    {
        bool result = true;

#if defined(SIMD_PNG_TEST) && 1
        result = result && ImageLoadFromMemorySpecialTest("png/basn0g01.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basn0g02.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basn0g04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basn0g08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basn0g16.png", f1, f2, options);

        result = result && ImageLoadFromMemorySpecialTest("png/basn2c08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basn2c16.png", f1, f2, options);

        result = result && ImageLoadFromMemorySpecialTest("png/basn3p01.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basn3p02.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basn3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basn3p08.png", f1, f2, options);

        result = result && ImageLoadFromMemorySpecialTest("png/basn4a08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basn4a16.png", f1, f2, options);

        result = result && ImageLoadFromMemorySpecialTest("png/basn6a08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basn6a16.png", f1, f2, options);
#endif
#if defined(SIMD_PNG_TEST) && 1
        result = result && ImageLoadFromMemorySpecialTest("png/basi0g01.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basi0g02.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basi0g04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basi0g08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basi0g16.png", f1, f2, options);

        result = result && ImageLoadFromMemorySpecialTest("png/basi2c08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basi2c16.png", f1, f2, options);

        result = result && ImageLoadFromMemorySpecialTest("png/basi3p01.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basi3p02.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basi3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basi3p08.png", f1, f2, options);

        result = result && ImageLoadFromMemorySpecialTest("png/basi4a08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basi4a16.png", f1, f2, options);

        result = result && ImageLoadFromMemorySpecialTest("png/basi6a08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/basi6a16.png", f1, f2, options);
#endif
#if defined(SIMD_PNG_TEST) && 1
        result = result && ImageLoadFromMemorySpecialTest("png/s01i3p01.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s01n3p01.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s02i3p01.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s02n3p01.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s03i3p01.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s03n3p01.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s04i3p01.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s04n3p01.png", f1, f2, options);

        result = result && ImageLoadFromMemorySpecialTest("png/s05i3p02.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s05n3p02.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s06i3p02.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s06n3p02.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s07i3p02.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s07n3p02.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s08i3p02.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s08n3p02.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s09i3p02.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s09n3p02.png", f1, f2, options);

        result = result && ImageLoadFromMemorySpecialTest("png/s32i3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s32n3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s33i3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s33n3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s34i3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s34n3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s35i3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s35n3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s36i3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s36n3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s37i3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s37n3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s38i3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s38n3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s39i3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s39n3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s40i3p04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/s40n3p04.png", f1, f2, options);
#endif
#if defined(SIMD_PNG_TEST) && 1
        result = result && ImageLoadFromMemorySpecialTest("png/bgai4a08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/bgai4a16.png", f1, f2, options);

        result = result && ImageLoadFromMemorySpecialTest("png/bgan6a08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/bgan6a16.png", f1, f2, options);

        result = result && ImageLoadFromMemorySpecialTest("png/bgbn4a08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/bggn4a16.png", f1, f2, options);

        result = result && ImageLoadFromMemorySpecialTest("png/bgwn6a08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/bgyn6a16.png", f1, f2, options);
#endif
#if defined(SIMD_PNG_TEST) && 1
        result = result && ImageLoadFromMemorySpecialTest("png/tbbn0g04.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/tbbn2c16.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/tbbn3p08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/tbgn2c16.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/tbgn3p08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/tbrn2c08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/tbwn0g16.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/tbwn3p08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/tbyn3p08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/tm3n3p02.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/tp0n0g08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/tp0n2c08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/tp0n3p08.png", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("png/tp1n3p08.png", f1, f2, options);
#endif

#if defined(SIMD_JPEG_TEST) && 1
        result = result && ImageLoadFromMemorySpecialTest("jpeg/jpeg_progress.jpg", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("jpeg/jpeg400jfif.jpg", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("jpeg/jpeg420exif.jpg", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("jpeg/jpeg422jfif.jpg", f1, f2, options);
        result = result && ImageLoadFromMemorySpecialTest("jpeg/jpeg444.jpg", f1, f2, options);
#endif

        return result;
    }

    bool ImageLoadFromMemorySpecialTest(const Options & options)
    {
        bool result = true;

        result = result && ImageLoadFromMemorySpecialTest(FUNC_LM(Simd::Base::ImageLoadFromMemory), FUNC_LM(SimdImageLoadFromMemory), options);

        return result;
    }
}
