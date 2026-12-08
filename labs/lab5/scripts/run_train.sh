#!/usr/bin/env bash
# Starts the training script on N ranks:
#
#   ./scripts/run_train.sh N [mpirun options --] [arguments of train.py]
#   ./scripts/run_train.sh 2 --comm penny --steps 200
#   ./scripts/run_train.sh 16 --hostfile hosts -- --comm penny
#
# Rank 0 must run on the node where you start this script, because the other
# ranks find it at MASTER_ADDR.
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "usage: $0 N [mpirun options --] [arguments of train.py]" >&2
    exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NP="$1"
shift

MPI_ARGS=()
for arg in "$@"; do
    if [ "$arg" = "--" ]; then
        while [ "$1" != "--" ]; do MPI_ARGS+=("$1"); shift; done
        shift
        break
    fi
done

export MASTER_ADDR="${MASTER_ADDR:-$(hostname)}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export PENNY_LIB="${PENNY_LIB:-$ROOT/build/libpenny.so}"
export PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"

exec mpirun -np "$NP" "${MPI_ARGS[@]}" \
    -x MASTER_ADDR -x MASTER_PORT -x PENNY_LIB -x PYTHONPATH \
    "$ROOT/scripts/penny_run.sh" "${PYTHON:-python3}" "$ROOT/python/train.py" "$@" < /dev/null
