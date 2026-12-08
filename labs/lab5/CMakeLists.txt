# Build of PENNY.
#
# CUDA: nvcc must be on the PATH, or set -DCMAKE_CUDA_COMPILER=<path to nvcc>.
#       /usr/local/cuda/bin/nvcc is tried if nothing else is set.
# MPI:  if Open MPI is not on the PATH, set -DMPI_HOME=<prefix> or add the
#       prefix to CMAKE_PREFIX_PATH. /usr/mpi/gcc/openmpi-* (the Mellanox
#       build) is tried if MPI is not found.

cmake_minimum_required(VERSION 3.21)

if(NOT CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
  find_program(PENNY_NVCC nvcc HINTS /usr/local/cuda/bin)
  mark_as_advanced(PENNY_NVCC)
  if(PENNY_NVCC)
    set(CMAKE_CUDA_COMPILER "${PENNY_NVCC}")
  endif()
endif()

project(penny VERSION 0.1.0 LANGUAGES CXX CUDA)

if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(PENNY_BUILD_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CheckIncludeFileCXX)

# --- Dependencies -----------------------------------------------------------

find_package(MPI QUIET COMPONENTS CXX)
if(NOT MPI_CXX_FOUND AND NOT MPI_HOME)
  file(GLOB penny_mpi_dirs /usr/mpi/gcc/openmpi-*)
  foreach(dir IN LISTS penny_mpi_dirs)
    if(EXISTS "${dir}/bin/mpicxx")
      message(STATUS "PENNY: MPI was not found. Trying ${dir}")
      set(MPI_HOME "${dir}")
      break()
    endif()
  endforeach()
endif()
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# --- Library ----------------------------------------------------------------

set(PENNY_SOURCES
  src/channel.cc
  src/collectives.cc
  src/init.cc
  src/proxy.cc
  src/transport.cc
  src/graph/clusterInfo.cc
  src/graph/ring.cc
  src/transport/net.cc
  src/transport/p2p.cc
)

# The verbs transport is optional. The file compiles to nothing if it does
# not find the header, or if PENNY_NO_VERBS is defined.
set(PENNY_VERBS_FILE OFF)
set(PENNY_VERBS_LINK OFF)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/transport/verbs.cc")
  set(PENNY_VERBS_FILE ON)
  list(APPEND PENNY_SOURCES src/transport/verbs.cc)
  check_include_file_cxx(infiniband/verbs.h PENNY_HAVE_VERBS_HEADER)
  find_library(PENNY_IBVERBS_LIBRARY ibverbs)
  mark_as_advanced(PENNY_IBVERBS_LIBRARY)
  if(PENNY_HAVE_VERBS_HEADER AND PENNY_IBVERBS_LIBRARY)
    set(PENNY_VERBS_LINK ON)
  endif()
  message(STATUS "PENNY: verbs transport: ${PENNY_VERBS_LINK}")
endif()

add_library(penny SHARED ${PENNY_SOURCES} src/device/kernel.cu)
add_library(penny::penny ALIAS penny)
target_include_directories(penny
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/penny>
  PRIVATE
    src/device
)
target_compile_features(penny PUBLIC cxx_std_17)
target_compile_options(penny PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>")
# penny.h includes mpi.h and cuda_runtime.h, so the two are public.
target_link_libraries(penny
  PUBLIC MPI::MPI_CXX CUDA::cudart
  PRIVATE Threads::Threads
)
if(PENNY_VERBS_LINK)
  target_link_libraries(penny PRIVATE "${PENNY_IBVERBS_LIBRARY}")
elseif(PENNY_VERBS_FILE)
  target_compile_definitions(penny PRIVATE PENNY_NO_VERBS)
endif()
# Use the shared CUDA runtime only. The default adds the static one too.
set_target_properties(penny PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CUDA_RUNTIME_LIBRARY Shared
  INSTALL_RPATH_USE_LINK_PATH ON
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}
)

# --- Install ----------------------------------------------------------------

# penny.h includes device.h and pennyResult.h, so they are installed with it.
install(FILES
  src/include/penny.h
  src/include/device.h
  src/include/pennyResult.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/penny
)
install(TARGETS penny EXPORT pennyTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(EXPORT pennyTargets
  NAMESPACE penny::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/penny
)

# The package files for find_package(penny). The target is penny::penny.
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/pennyConfig.cmake" [=[
include(CMakeFindDependencyMacro)
find_dependency(MPI COMPONENTS CXX)
find_dependency(CUDAToolkit)
include("${CMAKE_CURRENT_LIST_DIR}/pennyTargets.cmake")
]=])
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/pennyConfigVersion.cmake"
  COMPATIBILITY SameMajorVersion
)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/pennyConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/pennyConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/penny
)

# --- Tests ------------------------------------------------------------------

if(PENNY_BUILD_TESTS)
  enable_testing()

  set(PENNY_TEST_NP 2 CACHE STRING "Number of MPI ranks for the MPI tests")
  set(PENNY_TEST_TIMEOUT 300 CACHE STRING "Time limit in seconds for one test")
  set(PENNY_TEST_MPIEXEC_FLAGS "--oversubscribe" CACHE STRING
      "More flags for mpirun in the tests (a list with semicolons)")

  # penny_add_test(<name> [MPI] [SOURCES <files>] [LIBS <targets>])
  # A test passes if its exit code is 0. "TEST SKIP" in the output is a skip.
  function(penny_add_test name)
    cmake_parse_arguments(ARG "MPI" "" "SOURCES;LIBS" ${ARGN})
    add_executable(${name} tests/${name}.cc ${ARG_SOURCES})
    target_include_directories(${name} PRIVATE src/include tests)
    target_compile_options(${name} PRIVATE -Wall -Wextra)
    target_link_libraries(${name} PRIVATE ${ARG_LIBS})
    if(ARG_MPI)
      # The shell gives /dev/null to mpirun as stdin. If not, mpirun reads
      # the terminal. Each rank starts through the launch wrapper, which
      # gives it one GPU.
      add_test(NAME ${name}
        COMMAND /bin/sh -c "exec \"$@\" < /dev/null" sh
          ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${PENNY_TEST_NP}
          ${MPIEXEC_PREFLAGS} ${PENNY_TEST_MPIEXEC_FLAGS}
          ${CMAKE_CURRENT_SOURCE_DIR}/scripts/penny_run.sh
          $<TARGET_FILE:${name}> ${MPIEXEC_POSTFLAGS})
    else()
      add_test(NAME ${name} COMMAND ${name})
    endif()
    set_tests_properties(${name} PROPERTIES
      TIMEOUT ${PENNY_TEST_TIMEOUT}
      SKIP_REGULAR_EXPRESSION "TEST SKIP"
    )
  endfunction()

  # The ring calculation: no GPU and no MPI launch.
  penny_add_test(test_ring
    SOURCES src/graph/ring.cc
    LIBS MPI::MPI_CXX CUDA::cudart)

  # The device code on CPU threads: no GPU, no MPI, no CUDA library.
  penny_add_test(test_device_sim LIBS Threads::Threads)
  target_include_directories(test_device_sim PRIVATE src/device)

  # The environment check and the benchmark. They use the full library.
  foreach(tool penny_check penny_bench)
    add_executable(${tool} tools/${tool}.cc)
    target_compile_options(${tool} PRIVATE -Wall -Wextra)
    target_link_libraries(${tool} PRIVATE penny)
    set_target_properties(${tool} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  endforeach()

  # -DPENNY_BENCH_NCCL=ON adds NCCL as a baseline to the benchmark.
  option(PENNY_BENCH_NCCL "Build penny_bench with the NCCL baseline" OFF)
  if(PENNY_BENCH_NCCL)
    find_library(NCCL_LIBRARY nccl REQUIRED)
    find_path(NCCL_INCLUDE_DIR nccl.h REQUIRED)
    target_compile_definitions(penny_bench PRIVATE PENNY_BENCH_NCCL)
    target_include_directories(penny_bench PRIVATE ${NCCL_INCLUDE_DIR})
    target_link_libraries(penny_bench PRIVATE ${NCCL_LIBRARY})
  endif()

  set(PENNY_MPI_LAUNCH /bin/sh -c "exec \"$@\" < /dev/null" sh
      ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${PENNY_TEST_NP}
      ${MPIEXEC_PREFLAGS} ${PENNY_TEST_MPIEXEC_FLAGS}
      ${CMAKE_CURRENT_SOURCE_DIR}/scripts/penny_run.sh)
  add_test(NAME penny_check COMMAND ${PENNY_MPI_LAUNCH} $<TARGET_FILE:penny_check>)
  add_test(NAME penny_bench COMMAND ${PENNY_MPI_LAUNCH} $<TARGET_FILE:penny_bench>
           --sizes 0,1,5,1000,131072,1000003 --iters 5 --warmup 1)
  set_tests_properties(penny_check penny_bench PROPERTIES
    TIMEOUT ${PENNY_TEST_TIMEOUT}
    SKIP_REGULAR_EXPRESSION "CHECK SKIP"
  )
endif()
