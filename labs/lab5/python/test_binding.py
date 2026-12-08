"""Check of the binding with no training: an all-reduce on each rank.

    mpirun -np 2 ./scripts/penny_run.sh python3 python/test_binding.py
"""

import torch

import penny


def main():
    penny.init()
    comm = penny.Comm(n_channels=2)
    device = torch.device("cuda:0")
    failures = 0

    for count in (1, 1000, 1_000_003):
        x = torch.arange(count, dtype=torch.float32, device=device) % 7 + comm.rank
        want = (torch.arange(count, dtype=torch.float32, device=device) % 7) * comm.size
        want += comm.size * (comm.size - 1) / 2
        comm.all_reduce(x)
        comm.wait()
        if not torch.equal(x, want):
            failures += 1
            print(f"[rank {comm.rank}] all-reduce of {count} elements is not correct")

    rank = comm.rank
    comm.close()
    penny.finalize()
    if rank == 0:
        print("TEST PASS test_binding" if failures == 0 else "TEST FAIL test_binding")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
