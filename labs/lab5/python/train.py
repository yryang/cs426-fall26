"""ResNet-18 on CIFAR-10 with DistributedDataParallel.

NCCL is the backend of PyTorch. With --comm penny, the gradient all-reduce
goes to PENNY through a DDP communication hook. With --comm nccl-hook, it goes
to NCCL through a hook of the same form, for a comparable all-reduce time.

    ./scripts/run_train.sh 2 --comm penny --steps 200
"""

import argparse
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comm", choices=["nccl", "nccl-hook", "penny"], default="nccl")
    parser.add_argument("--data", choices=["synthetic", "cifar10"], default="synthetic")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=256, help="for each rank")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--channels", type=int, default=2, help="PENNY channels")
    parser.add_argument("--log", default="", help="file for the loss of each step (rank 0)")
    return parser.parse_args()


def load_data(args, rank, world, device):
    """All images of this rank, on the GPU. No data loader in the timed loop."""
    if args.data == "synthetic":
        generator = torch.Generator().manual_seed(1234 + rank)
        images = torch.randn(4096, 3, 32, 32, generator=generator)
        labels = torch.randint(0, 10, (4096,), generator=generator)
    else:
        import torchvision

        data = torchvision.datasets.CIFAR10(args.data_root, train=True, download=False)
        images = torch.from_numpy(data.data).permute(0, 3, 1, 2).float().div(255)
        labels = torch.tensor(data.targets)
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
        std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
        images = (images - mean) / std
        images, labels = images[rank::world], labels[rank::world]
    return images.to(device), labels.to(device)


def main():
    args = parse_args()
    import torchvision

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda:0")  # the launch wrapper gives each rank one GPU

    torch.manual_seed(0)
    model = torchvision.models.resnet18(num_classes=10).to(device)
    model = DistributedDataParallel(model, device_ids=[0])
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    comm, state = None, None
    if args.comm == "penny":
        import penny
        from hook import HookState, penny_allreduce_hook

        penny.init()
        comm = penny.Comm(n_channels=args.channels)
        if comm.rank != rank or comm.size != world:
            raise RuntimeError("the PENNY rank and the PyTorch rank are different")
        state = HookState(comm)
        model.register_comm_hook(state, penny_allreduce_hook)
    elif args.comm == "nccl-hook":
        from hook import HookState, nccl_allreduce_hook

        state = HookState()
        model.register_comm_hook(state, nccl_allreduce_hook)

    images, labels = load_data(args, rank, world, device)
    order = torch.Generator(device="cpu").manual_seed(99 + rank)
    log = open(args.log, "w") if args.log and rank == 0 else None

    warmup = min(10, args.steps // 2)
    timed_seconds = 0.0
    for step in range(args.steps):
        index = torch.randint(0, images.shape[0], (args.batch,), generator=order).to(device)
        torch.cuda.synchronize()
        start = time.perf_counter()

        loss = F.cross_entropy(model(images[index]), labels[index])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        torch.cuda.synchronize()
        if step >= warmup:
            timed_seconds += time.perf_counter() - start
        if step == warmup - 1 and state is not None:
            state.seconds, state.calls = 0.0, 0
        if rank == 0:
            if log is not None:
                log.write(f"{step} {loss.item():.6f}\n")
            if step % 20 == 0 or step == args.steps - 1:
                print(f"step {step:5d}  loss {loss.item():.4f}", flush=True)

    timed_steps = max(1, args.steps - warmup)
    if rank == 0:
        print(f"comm {args.comm}, ranks {world}, batch {args.batch} for each rank")
        print(f"time for each step: {1000 * timed_seconds / timed_steps:.2f} ms")
        if state is not None:
            print(f"time in the all-reduce for each step: "
                  f"{1000 * state.seconds / timed_steps:.2f} ms "
                  f"({state.calls // timed_steps} calls)")
    if log is not None:
        log.close()

    if comm is not None:
        comm.close()
        penny.finalize()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
