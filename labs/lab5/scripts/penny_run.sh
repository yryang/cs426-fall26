#!/usr/bin/env bash
# Launch wrapper for one rank of a PENNY program:
#
#   mpirun -np 8 ./scripts/penny_run.sh ./my_program arguments
#
# It gives the rank one GPU before the program starts: the GPU with the index
# of the local rank (the rank inside its node). This must occur before
# MPI_Init, because the MPI library selects the NIC nearest to the GPU of the
# process when it starts.
#
#   PENNY_RUN_KEEP_DEVICES=1   do not change CUDA_VISIBLE_DEVICES
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "usage: mpirun -np N $0 program [arguments]" >&2
    exit 2
fi

# The local rank, from the launcher: Open MPI, then Slurm, then MPICH.
local_rank="${OMPI_COMM_WORLD_LOCAL_RANK:-${SLURM_LOCALID:-${MPI_LOCALRANKID:-}}}"

if [ "${PENNY_RUN_KEEP_DEVICES:-0}" != "1" ] && [ -n "$local_rank" ]; then
    # The GPUs that this job can use: the given list, or all GPUs of the node.
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        IFS=',' read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
    else
        gpus=()
        if command -v nvidia-smi >/dev/null 2>&1; then
            mapfile -t gpus < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null)
        fi
    fi
    if [ "${#gpus[@]}" -gt 0 ]; then
        # More ranks than GPUs: the ranks share the GPUs in turn.
        export CUDA_VISIBLE_DEVICES="${gpus[$((local_rank % ${#gpus[@]}))]// /}"
    fi
fi

# The variables that PyTorch reads for its process group, if the caller did not set them.
if [ -n "${OMPI_COMM_WORLD_RANK:-}" ]; then
    export RANK="${RANK:-$OMPI_COMM_WORLD_RANK}"
    export WORLD_SIZE="${WORLD_SIZE:-$OMPI_COMM_WORLD_SIZE}"
    export LOCAL_RANK="${LOCAL_RANK:-$local_rank}"
fi

# One NIC for each large transfer: the nearest one.
export UCX_MAX_RNDV_RAILS="${UCX_MAX_RNDV_RAILS:-1}"

exec "$@"
