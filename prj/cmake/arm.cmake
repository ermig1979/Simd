if((CMAKE_CXX_COMPILER_ID MATCHES "GNU") AND (NOT(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "7.0.0")))
	set(COMMON_CXX_FLAGS "${COMMON_CXX_FLAGS} -Wno-psabi")
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm" AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    if( NOT ((CMAKE_CXX_COMPILER_ID STREQUAL "Clang") OR (CMAKE_CXX_COMPILER MATCHES "clang") OR (CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")))
	  set(CXX_NEON_FLAG "-mfpu=neon -mfpu=neon-fp16")
	endif()
	if(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
		set(CXX_NEON_FLAG "${CXX_NEON_FLAG} -mfp16-format=ieee")
	endif()
else()
	set(CXX_NEON_FLAG "")
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
	set(CXX_NEON_FLAG "${CXX_NEON_FLAG} -march=armv8-a+crc")
endif()

if((CMAKE_CXX_COMPILER_ID STREQUAL "Clang") OR (CMAKE_CXX_COMPILER MATCHES "clang")  OR (CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang"))
	add_definitions(-DSIMD_NEON_FP16_DISABLE)
endif()

file(GLOB_RECURSE SIMD_BASE_SRC ${SIMD_ROOT}/src/Simd/SimdBase*.cpp)
set_source_files_properties(${SIMD_BASE_SRC} PROPERTIES COMPILE_FLAGS "${COMMON_CXX_FLAGS}")

# GCC 14.2 can emit a rounding RADDHN2 instead of ADDHN2 in Base::AlphaBlending.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(SIMD_ARM_GCC_VERSION "${CMAKE_CXX_COMPILER_VERSION}")
    if(SIMD_TOOLCHAIN)
        # The toolchain's -dumpversion may return only the major version.
        execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -dumpfullversion
            OUTPUT_VARIABLE SIMD_ARM_GCC_VERSION OUTPUT_STRIP_TRAILING_WHITESPACE)
    endif()
    if(SIMD_ARM_GCC_VERSION VERSION_GREATER_EQUAL "14.2" AND SIMD_ARM_GCC_VERSION VERSION_LESS "14.3")
        set_property(SOURCE "${SIMD_ROOT}/src/Simd/SimdBaseAlphaBlending.cpp"
            APPEND_STRING PROPERTY COMPILE_FLAGS " -fno-tree-loop-vectorize")
    endif()
endif()

file(GLOB_RECURSE SIMD_NEON_SRC ${SIMD_ROOT}/src/Simd/SimdNeon*.cpp)
set_source_files_properties(${SIMD_NEON_SRC} PROPERTIES COMPILE_FLAGS "${COMMON_CXX_FLAGS} ${CXX_NEON_FLAG}")

set(SIMD_LIB_FLAGS "${COMMON_CXX_FLAGS} ${CXX_NEON_FLAG}")
set(SIMD_ALG_SRC ${SIMD_BASE_SRC} ${SIMD_NEON_SRC})

if(UNIX AND SIMD_SVE2)
	file(GLOB_RECURSE SIMD_SVE2_SRC ${SIMD_ROOT}/src/Simd/SimdSve2*.cpp)
	set_source_files_properties(${SIMD_SVE2_SRC} PROPERTIES COMPILE_FLAGS "${COMMON_CXX_FLAGS} -march=armv9-a+sve+sve2+i8mm+bf16 -msve-vector-bits=scalable")

	set(SIMD_LIB_FLAGS "${SIMD_LIB_FLAGS} -march=armv9-a+sve+sve2+i8mm+bf16 -msve-vector-bits=scalable")
	set(SIMD_ALG_SRC ${SIMD_ALG_SRC} ${SIMD_SVE2_SRC})
	if(SIMD_INFO)
		message("Use SVE2")
	endif()
endif()

file(GLOB_RECURSE SIMD_LIB_SRC ${SIMD_ROOT}/src/Simd/SimdLib.cpp)
set_source_files_properties(${SIMD_LIB_SRC} PROPERTIES COMPILE_FLAGS "${SIMD_LIB_FLAGS}")
add_library(Simd ${SIMD_LIB_TYPE} ${SIMD_LIB_SRC} ${SIMD_ALG_SRC})

if(SIMD_TEST)
	file(GLOB_RECURSE TEST_SRC_C ${SIMD_ROOT}/src/Test/*.c)
	file(GLOB_RECURSE TEST_SRC_CPP ${SIMD_ROOT}/src/Test/*.cpp)
	if((NOT ${SIMD_TARGET} STREQUAL "") OR (CMAKE_CXX_COMPILER_VERSION VERSION_LESS "5.0.0"))
		set_source_files_properties(${TEST_SRC_CPP} PROPERTIES COMPILE_FLAGS "${SIMD_LIB_FLAGS} -D_GLIBCXX_USE_NANOSLEEP")
	else()
		set(TEST_TUNE_FLAGS "-mtune=native")
		if(SIMD_SVE2 AND SIMD_TEST_FLAGS MATCHES "-march=[^ ]*sve2")
			# Some GCC versions lose SVE2 when tuning for an unrecognized host CPU.
			include(CheckCXXSourceCompiles)
			include(CMakePushCheckState)
			cmake_push_check_state(RESET)
			set(CMAKE_REQUIRED_FLAGS "${SIMD_TEST_FLAGS} ${TEST_TUNE_FLAGS}")
			check_cxx_source_compiles("
				#ifndef __ARM_FEATURE_SVE2
				#error SVE2 unavailable
				#endif
				int main() { return 0; }" SIMD_TEST_SVE2_NATIVE_TUNE)
			cmake_pop_check_state()
			if(NOT SIMD_TEST_SVE2_NATIVE_TUNE)
				set(TEST_TUNE_FLAGS "")
			endif()
		endif()
		set_source_files_properties(${TEST_SRC_CPP} PROPERTIES COMPILE_FLAGS "${COMMON_CXX_FLAGS} ${SIMD_TEST_FLAGS} ${TEST_TUNE_FLAGS} -D_GLIBCXX_USE_NANOSLEEP")
	endif()
	add_executable(Test ${TEST_SRC_C} ${TEST_SRC_CPP})
	target_link_libraries(Test Simd -lpthread -lstdc++ -lm)
	if(SIMD_OPENCV)
		target_compile_definitions(Test PUBLIC SIMD_OPENCV_ENABLE)
		target_link_libraries(Test ${OpenCV_LIBS})
		target_include_directories(Test PUBLIC ${OpenCV_INCLUDE_DIRS})
	endif()
endif()
