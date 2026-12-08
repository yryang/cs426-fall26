#!/usr/bin/env bash
# Builds and runs the PENNY checks:
#   test_ring, test_device_sim   no GPU necessary
#   penny_check                  the environment, with the given code only
#   penny_bench                  the all-reduce through the public interface: data check and time
#
# Use:   ./tests/run_tests.sh
# Settings (environment variables):
#   NP            number of MPI ranks for the MPI tests
#                 (default: the number of GPUs if there are 2 or more, else 4)
#   CUDA_HOME     location of the CUDA toolkit (default /usr/local/cuda)
#   NVCC          the CUDA compiler (default $CUDA_HOME/bin/nvcc)
#   TEST_TIMEOUT  time limit in seconds for one MPI test (default 300)
#
#   BENCH_ARGS    options for penny_bench (default: small sizes, few repeats)
#
# The script compiles each program directly with mpicxx. The CMake build is the other method.

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/build/tests"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
NVCC="${NVCC:-$CUDA_HOME/bin/nvcc}"
if [ ! -x "$NVCC" ] && command -v nvcc >/dev/null 2>&1; then
    NVCC="$(command -v nvcc)"
fi

# Some systems have Open MPI outside the PATH, for example the Mellanox
# build in /usr/mpi. Ubuntu's Open MPI cannot be installed next to it.
if ! command -v mpicxx >/dev/null 2>&1; then
    for dir in /usr/mpi/gcc/openmpi-*/bin; do
        if [ -x "$dir/mpicxx" ]; then
            export PATH="$dir:$PATH"
            export LD_LIBRARY_PATH="${dir%/bin}/lib:${LD_LIBRARY_PATH:-}"
            break
        fi
    done
fi
if ! command -v mpicxx >/dev/null 2>&1; then
    echo "TEST FAIL setup: mpicxx is not on the PATH. Install Open MPI (scripts/setup_lambda.sh)."
    exit 1
fi
echo "--- MPI: $(command -v mpicxx)"
echo "--- nvcc: $NVCC"
TEST_TIMEOUT="${TEST_TIMEOUT:-300}"

# One rank for each GPU. With fewer than 2 GPUs, 4 ranks share what is there.
if [ -z "${NP:-}" ]; then
    NP=4
    if command -v nvidia-smi >/dev/null 2>&1; then
        gpus="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')"
        if [ "$gpus" -ge 2 ]; then NP="$gpus"; fi
    fi
fi
echo "--- $NP ranks for the MPI tests"

CXXFLAGS=(-std=c++17 -O1 -g -Wall -Wextra -pthread
          -I"$ROOT/src/include" -I"$ROOT/tests" -isystem "$CUDA_HOME/include")
LDFLAGS=(-L"$CUDA_HOME/lib64" -Wl,-rpath,"$CUDA_HOME/lib64" -lcudart)

# Each rank starts through the launch wrapper, which gives it one GPU.
# PENNY_TEST_NO_WRAPPER=1 starts the tests directly.
LAUNCH=("$ROOT/scripts/penny_run.sh")
if [ "${PENNY_TEST_NO_WRAPPER:-0}" = "1" ]; then LAUNCH=(env); fi

mkdir -p "$OUT"

passed=0
failed=0
skipped=0

# build <name> <source files...>
build() {
    local name="$1"
    shift
    echo "--- build $name"
    if ! mpicxx "${CXXFLAGS[@]}" "$@" "${LDFLAGS[@]}" -o "$OUT/$name"; then
        echo "TEST FAIL $name: the build failed"
        failed=$((failed + 1))
        return 1
    fi
}

# run <name> <command...>
# A test passes if its exit code is 0. It is a skip if it also printed "TEST SKIP".
run() {
    local name="$1"
    shift
    echo "--- run $name"
    local log="$OUT/$name.log"
    "$@" < /dev/null 2>&1 | tee "$log"
    local code="${PIPESTATUS[0]}"
    if [ "$code" -ne 0 ]; then
        echo "TEST FAIL $name: exit code $code"
        failed=$((failed + 1))
    elif grep -q "^TEST SKIP\|^CHECK SKIP" "$log"; then
        skipped=$((skipped + 1))
    else
        passed=$((passed + 1))
    fi
}

# Compile check: each library source file must compile alone.
# This finds errors in files that no test uses yet.
echo "--- compile check of src/"
checkFailed=0
while IFS= read -r file; do
    if ! mpicxx "${CXXFLAGS[@]}" -fsyntax-only "$file"; then
        echo "TEST FAIL compile check: $file"
        checkFailed=1
    fi
done < <(find "$ROOT/src" -name '*.cc' | sort)
if [ "$checkFailed" -eq 0 ]; then
    passed=$((passed + 1))
else
    failed=$((failed + 1))
fi

# The ring calculation. It needs no GPU and no MPI launch.
if build test_ring "$ROOT/tests/test_ring.cc" "$ROOT/src/graph/ring.cc"; then
    run test_ring "$OUT/test_ring"
fi

# The device code on CPU threads. It needs no GPU and no MPI.
if build test_device_sim -I"$ROOT/src/device" "$ROOT/tests/test_device_sim.cc"; then
    run test_device_sim "$OUT/test_device_sim"
fi

# The kernel. Only nvcc can compile it.
echo "--- build kernel"
KERNEL_OBJ="$OUT/kernel.o"
kernelBuilt=0
if "$NVCC" -std=c++17 -O2 -I"$ROOT/src/include" -I"$ROOT/src/device" \
        -c "$ROOT/src/device/kernel.cu" -o "$KERNEL_OBJ"; then
    kernelBuilt=1
else
    echo "TEST FAIL kernel: the build with $NVCC failed"
    failed=$((failed + 1))
fi

# The full library: all source files and the kernel.
mapfile -t LIB_SOURCES < <(find "$ROOT/src" -name '*.cc' | sort)
if [ "$kernelBuilt" -eq 1 ]; then
    MPIRUN=(timeout --foreground -k 10 "$TEST_TIMEOUT" mpirun -np "$NP" --oversubscribe "${LAUNCH[@]}")
    if build penny_check "$ROOT/tools/penny_check.cc" "${LIB_SOURCES[@]}" "$KERNEL_OBJ"; then
        run penny_check "${MPIRUN[@]}" "$OUT/penny_check"
    fi
    if build penny_bench "$ROOT/tools/penny_bench.cc" "${LIB_SOURCES[@]}" "$KERNEL_OBJ"; then
        read -r -a benchArgs <<< "${BENCH_ARGS:---sizes 0,1,5,1000,131072,1000003,5000003 --iters 5 --warmup 1}"
        run penny_bench "${MPIRUN[@]}" "$OUT/penny_bench" "${benchArgs[@]}"
    fi
fi

echo
echo "Result: $passed passed, $failed failed, $skipped skipped"
[ "$failed" -eq 0 ]
