#!/usr/bin/env bash
# Prepares a new Lambda Cloud instance for PENNY work, then prints a report
# of the hardware and the software.
#
#   ./scripts/setup_lambda.sh                 install packages + report
#   ./scripts/setup_lambda.sh --report        report only, change nothing
#   ./scripts/setup_lambda.sh --nccl-tests    also build NVIDIA nccl-tests in ~/nccl-tests
#
# Run it again after each new launch: installed packages do not stay when you
# terminate an instance, also not with a persistent filesystem.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DO_INSTALL=1
DO_NCCL_TESTS=0
for arg in "$@"; do
  case "$arg" in
    --report)      DO_INSTALL=0 ;;
    --nccl-tests)  DO_NCCL_TESTS=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

section() { printf '\n=== %s ===\n' "$1"; }

# A new instance often runs its own package update at the first start.
# Wait for that lock (up to 10 minutes) and do not stop with an error.
APT_WAIT="-o DPkg::Lock::Timeout=600 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 -o Acquire::Retries=2"
# No questions from apt, debconf or needrestart: there is often no terminal.
export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a
SUDO_ENV="sudo -E"

if [[ $DO_INSTALL -eq 1 ]]; then
  section "Install packages from scripts/packages.txt"
  $SUDO_ENV apt-get $APT_WAIT update
  # Some images (Lambda) have the Mellanox build of Open MPI in /usr/mpi.
  # Ubuntu's Open MPI conflicts with its UCX package, so do not install it there.
  SKIP_PATTERN='^$'
  if compgen -G "/usr/mpi/gcc/openmpi-*/bin/mpicxx" >/dev/null; then
    echo "Found Open MPI in /usr/mpi. The Ubuntu Open MPI packages are skipped."
    SKIP_PATTERN='^(openmpi-bin|libopenmpi-dev)$'
  fi
  grep -vE '^[[:space:]]*(#|$)' "$HERE/packages.txt" \
    | grep -vE "$SKIP_PATTERN" \
    | xargs $SUDO_ENV apt-get $APT_WAIT install -y --no-install-recommends

  section "NCCL headers (for the baseline and nccl-tests)"
  if ! $SUDO_ENV apt-get $APT_WAIT install -y --no-install-recommends libnccl-dev; then
    echo "WARNING: could not install libnccl-dev. The NCCL baseline needs it."
  fi
fi

if [[ $DO_NCCL_TESTS -eq 1 ]]; then
  section "Build nccl-tests"
  if [[ ! -d "$HOME/nccl-tests" ]]; then
    git clone https://github.com/NVIDIA/nccl-tests.git "$HOME/nccl-tests"
  fi
  CUDA_HOME_GUESS="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
  if ! make -C "$HOME/nccl-tests" -j"$(nproc)" CUDA_HOME="$CUDA_HOME_GUESS"; then
    echo "WARNING: nccl-tests did not build. Try: make CUDA_HOME=... NCCL_HOME=..."
  fi
fi

section "GPUs"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv || true

section "Topology (links between GPUs, NUMA, CPU affinity)"
nvidia-smi topo -m || true

section "Compilers and tools"
for tool in nvcc g++ cmake ninja mpirun gdb cuda-gdb clangd; do
  if command -v "$tool" >/dev/null 2>&1; then
    printf '%-10s %s\n' "$tool" "$("$tool" --version 2>&1 | head -n 1)"
  else
    printf '%-10s NOT FOUND\n' "$tool"
  fi
done

section "Is this MPI CUDA-aware?"
if command -v ompi_info >/dev/null 2>&1; then
  ompi_info --parsable --all 2>/dev/null \
    | grep 'mpi_built_with_cuda_support:value' \
    || echo "no answer from ompi_info: assume that it is NOT CUDA-aware"
  echo "(value:false = the network transport must copy through host memory)"
else
  echo "ompi_info not found"
fi

section "NCCL"
if compgen -G "/usr/include/nccl.h" >/dev/null || compgen -G "/usr/local/include/nccl.h" >/dev/null; then
  echo "nccl.h found"
else
  echo "nccl.h NOT FOUND in /usr/include or /usr/local/include"
fi
ldconfig -p 2>/dev/null | grep -i libnccl || echo "libnccl is not in the linker cache"
