cmake_minimum_required(VERSION 3.16)
project(spinarc VERSION 1.0.0 LANGUAGES CXX C)

include(GNUInstallDirs)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

option(SPINARC_BUILD_SHARED "Build the C11 ABI shared library (libspinarc)" ON)
option(SPINARC_BUILD_TESTS "Build C++17 and C11 native test suites" ${PROJECT_IS_TOP_LEVEL})
option(SPINARC_BUILD_BENCHMARKS "Build single-core latency & onboarding benchmark" ${PROJECT_IS_TOP_LEVEL})
option(SPINARC_BUILD_EXAMPLES "Build C++17 quickstart example" ${PROJECT_IS_TOP_LEVEL})
option(SPINARC_MARCH_NATIVE "Enable -march=native on GNU/Clang builds" ON)

# Header-only C++17 interface target
add_library(spinarc_headers INTERFACE)
add_library(spinarc::headers ALIAS spinarc_headers)
target_compile_features(spinarc_headers INTERFACE cxx_std_17)
target_include_directories(spinarc_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(spinarc_headers INTERFACE Threads::Threads)

if(SPINARC_BUILD_SHARED)
    add_library(spinarc SHARED src/c_api.cpp)
    add_library(spinarc::spinarc ALIAS spinarc)
    target_compile_features(spinarc PUBLIC cxx_std_17)
    target_compile_definitions(spinarc PRIVATE SPN_BUILDING_DLL)
    target_include_directories(spinarc PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_link_libraries(spinarc PRIVATE Threads::Threads)
    set_target_properties(spinarc PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION 1
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(spinarc PRIVATE -O3 -Wall -Wextra -ffp-contract=off)
        if(SPINARC_MARCH_NATIVE)
            target_compile_options(spinarc PRIVATE -march=native)
        endif()
    endif()

    install(TARGETS spinarc spinarc_headers
        EXPORT spinarcTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endif()

install(DIRECTORY include/spinarc DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

if(SPINARC_BUILD_BENCHMARKS)
    add_executable(bench_spinarc benchmarks/bench_spinarc.cpp)
    target_link_libraries(bench_spinarc PRIVATE spinarc::headers)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(bench_spinarc PRIVATE -O3 -Wall -Wextra -Werror -ffp-contract=off)
        if(SPINARC_MARCH_NATIVE)
            target_compile_options(bench_spinarc PRIVATE -march=native)
        endif()
    endif()
endif()

if(SPINARC_BUILD_EXAMPLES)
    add_executable(quickstart_cpp examples/quickstart_cpp.cpp)
    target_link_libraries(quickstart_cpp PRIVATE spinarc::headers)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(quickstart_cpp PRIVATE -O3 -Wall -Wextra -Werror -ffp-contract=off)
        if(SPINARC_MARCH_NATIVE)
            target_compile_options(quickstart_cpp PRIVATE -march=native)
        endif()
    endif()
endif()

if(SPINARC_BUILD_TESTS)
    enable_testing()

    add_executable(test_spinarc tests/test_spinarc.cpp)
    target_link_libraries(test_spinarc PRIVATE spinarc::headers)
    if(MSVC)
        target_compile_options(test_spinarc PRIVATE /UNDEBUG)
    else()
        target_compile_options(test_spinarc PRIVATE -UNDEBUG)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_spinarc PRIVATE -O2 -Wall -Wextra -Werror -ffp-contract=off)
        if(SPINARC_MARCH_NATIVE)
            target_compile_options(test_spinarc PRIVATE -march=native)
        endif()
    endif()
    add_test(NAME spinarc_core_suite COMMAND test_spinarc)

    add_executable(test_causal_and_dualgate tests/test_causal_and_dualgate.cpp)
    target_link_libraries(test_causal_and_dualgate PRIVATE spinarc::headers)
    if(MSVC)
        target_compile_options(test_causal_and_dualgate PRIVATE /UNDEBUG)
    else()
        target_compile_options(test_causal_and_dualgate PRIVATE -UNDEBUG)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_causal_and_dualgate PRIVATE -O3 -Wall -Wextra -Werror -ffp-contract=off)
        if(SPINARC_MARCH_NATIVE)
            target_compile_options(test_causal_and_dualgate PRIVATE -march=native)
        endif()
    endif()
    add_test(NAME spinarc_causal_dualgate COMMAND test_causal_and_dualgate WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()
