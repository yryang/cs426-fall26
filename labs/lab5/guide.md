# A Conceptual Guide to NCCL and PENNY

Dec 3, 2026 · @Toph

## Introduction

This guide explains the concepts behind a collective communication library such as NCCL. It supplements the paper "Demystifying NCCL". The paper tells you what NCCL does. This guide tells you why the parts have their design, and how the same parts work in Lab 6's framework: PENNY (the Pedagogical Engine for Nccl Nous at Yale).

A collective is an operation in which a group of processes (usually one for each GPU) work together to move or combine the data that each one holds. Each process of the group must call it. Section 1 makes this more exact with ranks and communicators. In an all-reduce, each process gives a buffer, and each process gets the element-wise sum of all the buffers. In an all-gather, each process gets the buffers of all processes. In a broadcast, each process gets the buffer of one process.

PENNY is the small collective library of the PSET. It copies the structure of NCCL, but it has fewer features:

- **PENNY** **runs under MPI.** MPI starts the processes, carries the setup messages, and carries the data between nodes.
- **PENNY** **has two transports.** P2P connects GPUs in the same node. Net connects GPUs on different nodes, through MPI.
- **PENNY** **has one collective, the all-reduce.** Its first algorithm is a ring: each process sends only to the next process, and the last process sends to the first (section 10). Part 2 of the PSET adds a second algorithm.

Each section tells you where PENNY is different from NCCL.

The guide has two parts:

- **Background (sections 1 to 4).** Deployment, the GPU hardware, CUDA kernels, and the memory types. If you know CUDA well, read only section 4.
- **Main part (sections 5 to 11).** How the library moves data, how its structures fit together, and the rules that the application must obey.

## 1. Deployment: one program, N processes, one rank for each process

A distributed job starts the same program on all machines. Each copy is one process, and each process controls one GPU. Before the first collective, the library in each process must find the other processes and connect to them.

### Device and node

- **Device.** One GPU. CUDA calls it a device, and it numbers the devices that a process can see from 0. A process selects its device with `cudaSetDevice`.
- **Node.** One machine: CPUs, host memory, network cards, and usually 4 or 8 devices. One operating system runs it, and its processes can share host memory.

In this guide, a node also means the group of GPUs that can read and write the memory of each other directly, through NVLink or PCIe. In a node, the P2P transport connects two GPUs. Between nodes, the data must go through the network cards (section 5). PENNY uses exactly this rule: it selects the P2P transport when two ranks are on the same node.

This is a simplification. In general, the group of GPUs with direct access is not the same as a node:

- In some nodes, not all pairs of GPUs can use direct access, for example two GPUs on different CPU sockets. NCCL then uses a different transport in the node, for example shared host memory.
- Some systems connect the GPUs of many nodes with NVLink (multi-node NVLink). There, GPUs on different nodes have direct access.

NCCL finds the real topology at setup, so it does not depend on this simplification.

### The GPU is the unit

- Usually there is one process for each GPU. The process gets a number, its rank, from 0 to N−1, and the world size N.
- The program uses its rank to select its part of the work.
- Each process also uses some CPU cores, for its data loader and for the helper threads of the communication library.
- NCCL does not support two ranks of one communicator on the same GPU. This can cause a hang.

### The launch: identical code on all machines

A launcher starts the processes on all nodes and gives each process its rank. All processes run the same code, and they call the same collectives in the same sequence (section 11).

- **`mpirun`** starts all processes from one command. MPI supplies the rank and the world size. Example: `mpirun -np 16 -H node1:8,node2:8 ./program`
- **`torchrun`** runs one time on each node and starts one copy of the script for each GPU. It sets `RANK`, `WORLD_SIZE`, and `LOCAL_RANK` as environment variables. The script uses `LOCAL_RANK` to select its GPU.

Slurm `srun` and Kubernetes operators are other launchers. Only the source of the rank is different.

### NCCL is a library in each process

NCCL has no launcher and no daemon. Each process loads NCCL as a library. At the start, the NCCL instance in a process knows only what the application tells it: its rank, the world size, and its GPU. It does not know where the other ranks are. Thus NCCL must find the other instances and make its connections before the first collective. The group of ranks that do collectives together, and the library object that holds their connections, is a communicator.

### How the NCCL instances find each other

NCCL does not select the ranks. The application gives each process its rank, usually the rank from the launcher. The unique ID solves the other problem: how the instances find each other.

1. One process, usually rank 0, calls `ncclGetUniqueId`. NCCL opens a listening socket in that process. The ID (128 bytes) holds the network address of that socket.
2. The application sends the ID to all other processes. NCCL cannot do this step, because the processes are not connected yet. Any CPU method is permitted, for example `MPI_Bcast`.
3. Each process calls `ncclCommInitRank(&comm, nranks, id, rank)`. Each instance connects to the address in the ID and sends the address of its own listening socket. The root tells each rank the address of the next rank, and the ranks make a ring of TCP sockets. This is the bootstrap network.
4. Through the bootstrap network, the ranks exchange information about their host, GPU, and network cards. Each rank then calculates the same topology, finds which peers are on its node, selects a transport for each connection, and makes the connections (section 9).

Thus the unique ID is the one piece of information that must travel outside NCCL. It also identifies the communicator: processes that give the same ID join the same communicator.

### PENNY uses MPI for its setup

PENNY has no unique ID and no bootstrap network. It runs under `mpirun`, so the processes are already connected through MPI. The application gives an MPI communicator (the MPI name for a group of processes) to `pennyCommCreate`, and PENNY uses MPI for these jobs:

- **Ranks.** The rank and the world size of a process are its MPI rank and size in `userComm`.
- **Setup exchange.** A copy of `userComm` (`setupComm`) carries the setup messages. MPI finds which ranks share a node. The ranks then exchange their rank and node numbers, and the information that each connection needs (section 9).
- **Data between nodes.** A second copy (`dataComm`) carries this data (section 9).
- **Destroy.** An `MPI_Barrier` makes sure that all ranks closed their imported memory before a rank releases its own memory (section 9).

### Which GPU a PENNY process uses

`pennyCommCreate` uses the current CUDA device of the calling thread. It does not select a device, because the correct choice depends on how the GPUs were given to the process:

| Case | Correct device | What goes wrong without care |
| --- | --- | --- |
| Each process sees all GPUs of the node | Device = local rank (the position of the rank among the ranks of its node) | With no selection, all ranks use device 0 and share one GPU, with no error |
| The launcher gives each process one GPU, for example with `CUDA_VISIBLE_DEVICES` | Device 0 | `cudaSetDevice(localRank)` fails on each rank except local rank 0 |
| Other code already selected the device, for example PyTorch | Keep that device | A second selection moves the rank away from the GPU that holds its data |

The optional function `pennySelectDevice(MPI_Comm comm)` handles the first two cases. Call it before `pennyCommCreate` if no other code selected a device. If the node has at least as many visible GPUs as ranks, it selects device = local rank. If only one GPU is visible, it selects device 0. Any other count gives an error. In the third case, do not call it. In the PSET, start each rank through `scripts/penny_run.sh`. The script gives the rank one GPU with `CUDA_VISIBLE_DEVICES` before the program starts. This is the second case.

### Summary

|  | NCCL only | PyTorch with the NCCL backend | PENNY |
| --- | --- | --- | --- |
| Launch | You supply it (`mpirun`, `srun`) | `torchrun` | `mpirun` |
| Source of the rank | The launcher, then your code | Environment variables from `torchrun` | The MPI rank |
| How the ranks find each other | You send the unique ID (for example with `MPI_Bcast`). NCCL then makes its bootstrap network | PyTorch sends the unique ID through its TCP store | MPI connects them already |
| GPU selection | Your code | Your script, with `LOCAL_RANK` | `pennySelectDevice`, after the launch script `penny_run.sh` |
| Calls to collectives | Your code | `DistributedDataParallel` and `torch.distributed` | Your code |

## 2. The structure of the hardware

A GPU runs thousands of threads at the same time. The hardware puts the threads into groups, and it has several levels of memory. Memory near the threads is fast and small. Memory far from the threads is large and slow.

![GPU hardware · threads, warps, blocks, SMs, and memory](figures/gpu-hardware.svg)

A block runs on one SM and uses the shared memory of that SM. All SMs share the L2 cache and the GPU memory.

### The groups of threads

- **Thread.** The smallest unit. Each thread has its own registers.
- **Warp.** 32 threads that the hardware runs together. They execute the same instruction. If the threads of one warp take different branches, the warp runs the branches one after the other.
- **Block (CTA).** A group of threads that you specify at the launch, up to 1024 threads. All threads of a block run on one SM. They can share data through shared memory, and they can wait for each other at a barrier (defined below). "CTA" (cooperative thread array) is the hardware name for a block.
- **Grid.** All blocks of one launch. The hardware can run the blocks in any sequence. A block must not wait for a different block of the same grid, because the second block possibly has not started.
- **SM (streaming multiprocessor).** The processor that runs the blocks. A GPU has many SMs. One SM can hold more than one block at the same time if it has sufficient registers and shared memory.

### The memory levels

The last row of the table is pinned host memory. This is host memory (the RAM of the CPU) that the operating system must not move or swap out. Thus a GPU or a network card can access it directly, across PCIe. Section 4 explains it.

| Memory | Location | Shared by | Capacity (A100 / H100) | Latency (approximate) |
| --- | --- | --- | --- | --- |
| Registers | In the SM | One thread | 256 KB for each SM | The fastest |
| Shared memory (SMEM) | In the SM | The threads of one block | Up to 164 KB / 228 KB for each SM | About 30 cycles |
| L2 cache | On the GPU | All SMs | 40 MB / 50 MB | About 200 cycles |
| GPU memory (HBM) | On the GPU card | All SMs, the copy engines, peer GPUs, and network cards | 40 or 80 GB / 80 GB | About 550 to 650 cycles |
| Pinned host memory | In the host, across PCIe | The CPU and the GPUs of the node | Limited by the host memory | Much slower: each access crosses PCIe |

The first two levels are in each SM. The next two are shared by the whole GPU: the L2 cache is a hardware cache in front of GPU memory. The last level is outside the GPU. The copy engines in the GPU memory row are separate hardware units that copy data between memories with no work from the SMs (section 5).

In PENNY, the data of a collective goes from GPU memory, through registers, to the GPU memory of a peer, or to a slot that the network card sends (sections 5 and 9). Shared memory is not on that path.

Shared memory is fast, but its data is lost when the block ends. Data that must stay between kernels, or that a different GPU must read, goes in GPU memory.

### Two words: barrier and fence

Both words are about the order of events between threads, but they do different things.

- **Barrier.** A point in the code where each thread of a group waits until all threads of the group get to it. A barrier also makes sure that the memory writes that a thread made before the barrier are visible to the other threads of the group.
- **Fence.** A fence makes sure that other observers see the writes that the thread made before the fence before they see its writes after the fence. A fence does not make a write appear immediately, just in order. A fence does not wait for other threads.

A fence also has a scope: the set of observers that get this order. There are three scopes, which match the levels of sharing in the memory table: the threads of one block, all threads on one GPU, and the full system (the GPU, the host CPU, and peer GPUs). A fence with a smaller scope costs less, but observers outside its scope can still see the writes in a different order.

Example: a kernel writes a chunk of data to a peer GPU. Then it writes a flag that tells the peer that the data is ready. With a fence of GPU scope between the two writes, the peer can see the new flag before the data, and read old data. The fence must have system scope, because the peer is outside this GPU.

A collective needs the two together. The barrier makes sure that all threads of the block completed their part of a chunk. The fence makes sure that a peer GPU, or a thread on the CPU, sees the data before it sees the flag that says the data is ready (section 6).

### Why this structure is important for a collective

- A collective runs as one kernel, and each block of the kernel does an independent part of the work (section 10).
- In a block, all threads work on the same piece of data. They need a barrier between the steps of the work.
- A memory access is fastest when the 32 threads of a warp access 32 adjacent elements at the same time. The hardware then combines the accesses into few memory transactions. This is a coalesced access.
- A block that waits keeps its SM. A block that waits forever stops the full kernel, so each wait in a collective needs a way to stop (section 6).

## 3. How to write kernels

A kernel is a function that runs on the GPU. In this guide, "kernel" always means a GPU kernel, not the kernel of the operating system. The host launches it, and each thread of the launch runs the same code. A thread uses its indices to find its part of the work.

### Declaration and launch

- `__global__` marks a kernel. The host can launch it.
- `__device__` marks a helper function. Only GPU code can call it.
- `kernel<<<numBlocks, threadsPerBlock, sharedBytes, stream>>>(args)` launches a kernel. The last two arguments are optional.
- In the kernel, each thread reads `blockIdx.x`, `threadIdx.x`, `blockDim.x`, and `gridDim.x`.

This example divides an array between the blocks. In each block, the threads move through the slice of the block:

```cpp
// Multiplies each element of data by factor.
// Each block takes one contiguous slice of the array,
// and the threads of the block share the work on that slice.
__global__ void scaleKernel(float* data, size_t n, float factor) {
    size_t perBlock = (n + gridDim.x - 1) / gridDim.x;
    size_t begin = blockIdx.x * perBlock;
    size_t end = begin + perBlock < n ? begin + perBlock : n;
    // Thread i starts at element i, so a warp accesses adjacent elements.
    for (size_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        data[i] *= factor;
    }
}

// Host code: 4 blocks of 256 threads, in the stream "stream".
scaleKernel<<<4, 256, 0, stream>>>(devPtr, n, 0.5f);
```

In a collective library, there is one launch for each collective, and each block does one independent part of the collective. Each block uses its block index to find its part. Section 10 calls these parts channels.

### A launch is asynchronous

A launch only puts the kernel in a queue. The host continues immediately, and the `<<<...>>>` syntax returns no value. An error in the kernel appears later, at a CUDA call that waits for the GPU (section 11).

### Streams

A stream is a queue of GPU work.

- The operations in one stream run in the sequence in which the host puts them in the stream.
- Operations in different streams can run at the same time.
- `cudaStreamSynchronize(stream)` makes the host wait until the stream is empty. The host must wait before it reads a result that the GPU calculated.
- An event marks a point in a stream. Section 11 uses events to measure time.

Because the work in one stream runs in sequence, two kernels in the same stream cannot run at the same time. To do several independent tasks at the same time with one launch, give each task its own block. A collective library uses this to run several independent parts of one collective, its channels, at the same time (section 10).

A collective library uses streams in the same way. Each collective call takes a stream argument and puts its kernel in that stream. The call returns immediately, as for each launch. On the GPU, the collective starts only after the earlier work in the stream, for example the kernel that calculated the gradient.

PENNY is different in one point: it runs its kernel on its own stream. The stream that you give to `pennyAllReduce` sets only the start: the kernel starts after the work that is in your stream at the time of the call. The result is ready when `pennyStreamWait` returns. Work that you add to your stream later does not wait for the kernel. The reason: a kernel on the default stream stops each CUDA copy on that stream, and a GPU-aware MPI makes such copies to move the slots.

### Barriers and fences in CUDA

CUDA has one barrier for the threads of a block, and one fence for each of the three scopes (section 2):

| Function | Kind | Scope |
| --- | --- | --- |
| `__syncthreads()` | Barrier | The threads of one block |
| `__threadfence_block()` | Fence | The threads of the same block |
| `__threadfence()` | Fence | All threads on the same GPU |
| `__threadfence_system()` | Fence | The GPU, the host CPU, and peer GPUs |

`__syncthreads()` makes each thread of a block wait until all threads of the block get to it. After the barrier, each thread can see the shared-memory and global-memory writes that the other threads of the block made before it.

All threads of the block must get to the same barrier. Do not put `__syncthreads()` in a branch that only some threads take. If you do, the kernel can hang.

A typical pattern: all threads write their part of the data, and then one thread tells the receiver that the data is ready.

```cpp
// 1. All threads copy their part of the data.
for (size_t i = threadIdx.x; i < count; i += blockDim.x) {
    dst[i] = src[i];
}
// 2. Wait until all threads have written their part.
__syncthreads();
// 3. One thread tells the receiver that the data is ready
//    (section 6 adds the fence that this step needs).
if (threadIdx.x == 0) {
    *readyFlag = 1;
}
```

### The current device

Each host thread has its own current device. Allocations, copies, and launches go to the current device of the calling thread.

- `cudaSetDevice(d)` changes the current device only for the calling thread.
- A new thread does not get the device of the thread that started it.
- Thus, each host thread that makes CUDA calls must call `cudaSetDevice` first. This is important for a library that starts its own helper threads.

## 4. The three memory types and unified addressing

A CUDA program uses three types of memory. The difference is the location of the memory and who can access it. For each pointer in your code, you must know which type of memory is behind it.

Note: Here "kernel access" means an access by a GPU kernel (section 3), not access by the operating system kernel.

| Type | Allocation | Location | CPU access | Kernel access | Release |
| --- | --- | --- | --- | --- | --- |
| Normal host memory | `malloc`, `calloc`, `new` | Host DRAM, pageable | Yes | No | `free`, `delete` |
| Pinned host memory | `cudaHostAlloc` | Host DRAM, pages locked | Yes | Yes, across PCIe | `cudaFreeHost` |
| GPU memory | `cudaMalloc` | On the GPU | No | Yes, fast | `cudaFree` |

### Why pinning is necessary

A device (a GPU or a network card) moves data by physical address, with no help from the CPU. This is safe only if the operating system does not move the pages. Normal host memory does not give that guarantee. Pinned memory does.

Pinned host memory has two uses. The copy engine can copy it to GPU memory, or a kernel can access it in place, across PCIe. A copy is better for data that a kernel reads many times, because GPU memory is much faster. Shared access is necessary when the CPU and a running kernel must see the changes of each other, for example a flag that the CPU sets to stop the kernel.

### Which memory a collective library uses

- **Normal host memory:** data that only the CPU uses, for example the records that describe the connections.
- **Pinned host memory:** data that the CPU and a running kernel must both access, for example a flag that stops the kernel, the counters for transfers between nodes, and the buffers for those transfers when the network card cannot access GPU memory (section 5).
- **GPU memory:** the data of the collective, the copies of the records that the kernel reads, the buffers for transfers between GPUs of one node, and the buffers for transfers between nodes when the network card can access GPU memory (section 5).

The rule: data that the CPU must read or write while a kernel runs goes in pinned host memory, because a CPU access to GPU memory is slow and complex.

The CUDA allocation functions do not clear the memory. A library must clear its records and buffers after the allocation, because many fields need a start value of zero (section 11).

### Unified virtual addressing

- The scope is one process, not one node. In one process, host memory and the memory of each GPU have addresses that do not overlap.
- There is not one shared page table. The CPU and each GPU have their own page tables. The driver keeps the address values consistent between them.
- A pointer from `cudaMalloc` is thus only a handle for the host. The host can store it and give it to CUDA functions and kernels. A host read or write through it causes a memory fault.
- A CUDA process reserves a large range of virtual addresses. Its very large virtual size in `top` is normal.
- A pointer has no meaning in a different process. Two processes can share GPU memory through an IPC handle, such that each process gets its own pointer value (section 9).

Do not confuse unified addressing with unified memory (`cudaMallocManaged`). With unified memory, the host and the GPU access the same pointer, and the driver moves pages between them. NCCL does not use it. Do not use it in the PSET, because its performance is hard to predict.

If host code stops with a memory fault, the most probable cause is a host access through a GPU pointer.

With unified addressing, a kernel can also access memory from `cudaHostAlloc` with the default flag. The CUDA documentation says that all memory from `cudaMallocHost` and `cudaHostAlloc` is directly accessible from each device that supports unified addressing, whatever the flags. Unified addressing is on in all 64-bit processes. PENNY still uses `cudaHostAllocMapped`, because the flag shows the intent.

## 5. Communication in a node and between nodes

The hardware path between two GPUs decides how the data moves. Within a node, a kernel can write directly into the memory of the peer GPU. Between nodes, a network card must move the data, and (for our purposes) a CPU thread must control the network card.

### In a node

- The GPUs connect through NVLink or PCIe.
- With peer access, a kernel on GPU A reads and writes the memory of GPU B through a pointer. The two GPUs belong to different processes, so the owner of the memory exports it as a CUDA IPC handle (section 4). The other process opens the handle and gets its own pointer to the same memory (section 9).
- No CPU work is necessary while the data moves. The kernel threads on GPU A do the stores, and the NVLink or PCIe hardware carries each store to the memory of GPU B.

![Data path in a node](figures/path-in-node.svg)

### Between nodes

- The data goes through a network card (InfiniBand, RoCE, or Ethernet).
- A kernel cannot start a network transfer itself. A CPU thread, the proxy, starts the sends and the receives (section 9).
- With GPUDirect RDMA, the network card reads and writes GPU memory directly. Without it, the data goes through pinned host memory.
- In PENNY, the proxy gives MPI the address of a slot, and MPI and the network card move the data. If MPI is built with CUDA support (a CUDA-aware MPI), the slots are in GPU memory, and MPI can use GPUDirect RDMA. If not, the slots are in pinned host memory: the sending kernel writes the data there, and the receiving kernel reads it from there.

  A CUDA-aware MPI accepts GPU addresses, but the CPU still starts each transfer. Thus the proxy is necessary in the two cases.

![Data path between nodes](figures/path-between-nodes.svg)

The buffer of each connection has several slots, and each slot is marked full or free. Thus the kernel and the proxy never use the same slot at the same time. Section 6 explains the slots and gives the marks their names: the head and the tail.

|  | In a node (P2P) | Between nodes (net) |
| --- | --- | --- |
| Link | NVLink or PCIe | Network card on PCIe |
| Typical bandwidth for each direction (approximate) | PCIe 4.0 x16: about 32 GB/s in theory, about 25 GB/s in practice. NVLink: about 80 GB/s (P100) to 900 GB/s (B200) in total for each GPU, by generation | About 25 to 100 GB/s for each 200 to 800 Gb/s card |
| Who moves the data | The kernel threads | The network card, controlled by the proxy thread |
| Location of the transfer buffers | GPU memory | GPU memory with a CUDA-aware MPI, else pinned host memory |
| CUDA mechanism | CUDA IPC and peer access | With a CUDA-aware MPI: GPUDirect RDMA. Else: mapped pinned memory (`cudaHostAllocMapped`) |

### The copy engine

The copy engine is a separate hardware unit on the GPU. The driver uses it for `cudaMemcpy`, `cudaMemcpyAsync`, and `cudaMemcpyPeer`, in all directions: host to device, device to host, and device to device.

The copy engine can only copy, while a kernel can do the transfer and the reduction in one pass. That is why the collectives use kernels. In PENNY, the copy engine has work only at setup, for example when the host copies setup data to the GPU.

NCCL can also use the copy engine. Since NCCL 2.28, copy engine (CE) collectives move data over NVLink for `ncclAlltoAll`, `ncclGather`, and `ncclScatter`, so the SMs stay free for the application. You turn them on with symmetric memory windows and the `NCCL_CTA_POLICY_ZERO` flag. NCCL 2.30 added AllGather and All2all versions that use the copy engines in a node and use no SMs.

Also since NCCL 2.28, a kernel can start network transfers itself through the device API (GPU-Initiated Networking, GIN). The collectives in this guide do not use it. They use the proxy thread.

## 6. The common abstraction: slots, head, tail, and step

The two paths in section 5 are very different, but the kernel sees the same thing in the two cases: a set of buffers and two counters. This section explains that abstraction. Section 9 explains how the transport hides the difference between the paths.

Each connection is a queue with a fixed number of slots, used as a ring buffer. The sender writes chunks into the slots, and the receiver reads them. Two counters track the queue's head and tail. The receiver exclusively modifies the head, and the sender exclusively modifies the tail.

![One connection · 8 slots, head, and tail](figures/slots.svg)

The slots between the head and the tail hold chunks that the receiver has not read. The sender can write until it is NSLOTS ahead of the head.

### The parts

- **Slots.** `NSLOTS` buffers of equal size. Chunk number s goes in slot `s % NSLOTS`.
- **Tail.** The number of chunks that the sender has written. Only the sender writes the tail.
- **Head.** The number of chunks that the receiver has read and released. Only the receiver writes the head.
- **Step.** Each end keeps its own count of the chunks that it has written or read. It uses the count to find its next slot.

The names follow the picture of a queue. The receiver takes chunks from the head, and the sender adds chunks at the tail. Thus `head <= tail <= head + NSLOTS` at all times.

The head, the tail, and the step are cumulative: they count chunks from the start of the communicator, they only increase, and they never go back to zero. Only the slot index wraps around: chunk number s goes in slot s % NSLOTS. Each end keeps a step in addition to the counter that it writes, because that counter can be in the memory of the other side (see below), and a read of remote memory is slow.

### Where the slots and counters are

The rule: each side waits on a counter in its own memory, and it writes only into the memory of the other side.

|  | Sender side | Receiver side |
| --- | --- | --- |
| P2P (in a node) | The head, in the GPU memory of the sender | The slots and the tail, in the GPU memory of the receiver |
| Net (between nodes) | Its own head and tail in pinned host memory, and its own slots in GPU memory (CUDA-aware MPI) or pinned host memory (other MPI), on the sending node | Its own head and tail in pinned host memory, and its own slots in GPU memory (CUDA-aware MPI) or pinned host memory (other MPI), on the receiving node |

The reasons for the P2P layout:

- A wait loop reads its counter many times. A read of remote memory is slow, because the request must cross NVLink or PCIe and the answer must come back. Thus the tail, which the receiver waits on, is on the receiver. The head, which the sender waits on, is on the sender.
- A write to remote memory is fast, because the writer does not wait for an answer. Thus the sender writes the data and the tail into the memory of the receiver, and the receiver writes the head into the memory of the sender.
- The receiver then reads the data from its own memory. This is fast, and it is also where the receiver does the reduction.

The reasons for the net layout:

- The network card moves the data between the nodes (section 5), so each node needs its own copy of the buffer. On the sending node, the kernel fills the slots, and the proxy gives them to MPI to send. On the receiving node, the proxy gives free slots to MPI to receive into, and the kernel reads them.
- With a CUDA-aware MPI, the slots are in GPU memory. The kernel then reads and writes them at full speed, and the network card accesses them directly (GPUDirect RDMA). With another MPI, the slots are in pinned host memory, and each kernel access to them crosses PCIe.
- The counters are always in host memory, because the proxy reads them in a loop. A CPU read of host memory is fast, and a CPU read of GPU memory is slow and complex (section 4).

### The two procedures

Sender, for each chunk:

1. Wait until `step < head + NSLOTS`. This means that a slot is free.
2. Write the chunk into slot `step % NSLOTS`.
3. Wait at the block barrier until all threads finished their writes.
4. Set `tail = step + 1`.
5. Increment `step`.

Receiver, for each chunk:

1. Wait until `step < tail`. This means that the chunk is in the slot.
2. Read the chunk from slot `step % NSLOTS`. Add it to the local data, or send it forward.
3. Wait at the block barrier until all threads finished their reads.
4. Set `head = step + 1`. The slot is now free for the sender.
5. Increment `step`.

The counters never go back to zero. The next operation continues at the step where the previous operation stopped. Section 11 explains why this is important after an error.

### Visibility: volatile and fences

The counters change from outside the thread that reads them: a peer GPU writes them, or the proxy thread writes them. Two problems can occur.

- **The compiler keeps an old value.** The compiler can keep the first value of the counter in a register and never read memory again. A `volatile` read prevents this. Each read then goes to memory.
- **The writes arrive in the wrong sequence.** The peer can see the new tail before it sees the data in the slot. `volatile` does not prevent this. A fence such as `__threadfence_system()` controls this order. The reader has the same problem in the other direction. With no fence, its slot read can occur before its counter read, and its head write can become visible before its slot reads are complete.

Thus one step has a fixed order of the data accesses, the barrier (section 3), the fences, and the counter writes. Each part of this order prevents one failure.

A wait loop must also read the abort flag. This is a flag in pinned host memory that the host sets to stop all kernels of a communicator, for example after a time limit. Without it, a kernel that waits for a peer that never writes would wait forever.

NCCL also uses memory fences for the Simple protocol (Demystifying NCCL, section III-A). NCCL uses the PTX instruction `fence.acq_rel.sys` for this fence (`src/device/prims_simple.h`).

## 7. Chunks and flow control

The library divides each message into chunks of one slot. The full buffer stops a fast sender, so the ranks stay aligned without a common clock.

### Why chunks

- **The buffer is smaller than the message.** A connection has a fixed buffer, but a message can have any size. Chunks let a small buffer carry a large message.
- **Pipelining.** In many collectives, the data moves along a path: a chain of ranks in which each rank receives from the previous rank and sends to the next. A rank on the path can send chunk k forward while chunk k+1 arrives. All links on the path then carry data at the same time.
- **More than one chunk in transit.** With `NSLOTS > 1`, the sender can work ahead of the receiver. This hides the latency of the handshake.

### The chunk size

The chunk size is a compromise:

- A large chunk needs fewer handshakes, so the fixed cost of each chunk is less important.
- A small chunk fills the pipeline sooner, so the first chunk gets to the last rank sooner.
- For a small message, the latency of the handshakes is the largest cost. For a large message, the bandwidth of the slowest link is the largest cost. (See the LL and LL128 below.)

### Flow control

The two waits from section 6 are the full flow control:

- A full buffer (`step == head + NSLOTS`) makes the sender wait.
- An empty buffer (`step == tail`) makes the receiver wait.

Thus, a slow rank slows all ranks on the path. No rank can get more than `NSLOTS` chunks ahead of its neighbor. No clock and no coordinator are necessary. Only the sequence of the operations must be the same on all ranks (section 11).

### The NCCL protocols

NCCL has three protocols. Each protocol uses the slots in a different way.

| Protocol | How the receiver knows that the data arrived | Good for |
| --- | --- | --- |
| Simple | Head and tail counters, with a memory fence before each tail write | Large messages: highest bandwidth |
| LL (low latency) | Each 8-byte line holds 4 bytes of data and a 4-byte flag, written as one 8-byte atomic store. The receiver polls the flag. | Small messages: no fence, but only half the bandwidth |
| LL128 | Each 128-byte line holds 120 bytes of data and an 8-byte flag. The full line must arrive as one write that the hardware does not split or reorder | Medium messages, on systems that guarantee these 128-byte writes, for example over NVLink. On other systems, NCCL turns LL128 off |

See the Demystifying NCCL paper for more on LL and LL128 (sections III and V-C). PENNY employs only the Simple protocol.

## 8. The hierarchy, from the buffers up to the communicator

Penny has six levels of structure. Each level holds the level below it. The kernels use the levels, but they are not a part of the stack of data.

![Structure hierarchy · communicator to buffers](figures/hierarchy.svg)

The nested boxes are the levels. The dashed boxes on the right use the stack, but they are not levels of it.

- **Buffers.** At the level of memory, there are the slots, and the head and tail counters that go with them (section 6).
- **Connections.** A connection has one direction. It holds the flow-control state (the counters) and the connection information, and it carries its transport function table (section 9). The kernels use the counters. For a net connection, the proxy thread uses them too.
- **Peers.** A peer record holds the send connection and the receive connection from this rank to one remote rank. They are the two directions of the link to that rank. One of them can be unused. An unused direction has a null `transportComm` on the host and null pointers on the device.
- **Channels.** A channel holds a set of peers. The algorithm tells the kernel which peers to use and in which sequence. The kernel does not receive from a connection only because it exists. It follows a fixed schedule, and each step names its connections, because the data has no label and the steps have an order.
- **Kernels.** The kernels move and reduce the data. A channel does not launch its own kernel. There is one launch for the communicator, with one block for each channel. Each block selects its channel by its block index. It gets to the peers of that channel through the device copy of the communicator.
- **Communicator.** The communicator holds the information about the ranks, the channels (each with its own ring, section 10), and the proxy thread. In PENNY, it also holds the MPI communicators. In NCCL, it holds the bootstrap network.

### Two things that are not levels

- **The transport is a property of a connection.** The levels above the connection do not see which transport is in use.
- **The algorithm is a plan that uses the stack.** The peers table indicates what connections exists. The ring determines which connections to use. A tree or a hierarchical all-reduce is a different plan on the same stack.

### Host copies and device copies

Most levels exist two times: one copy in host memory for setup, and one copy in GPU memory for the kernel. In PENNY, `peers` is the host array and `devPeers` is the device array. A null entry in either array means "no connection to that rank". Each array has one entry for each rank, and most entries are null. The reason: the algorithm names its peers by rank number (for example, the previous rank and the next rank of the ring). With one entry for each rank, that number is directly the index, and a different algorithm can use any rank with no change to the structure. The cost is small: one pointer for each rank in each channel.

In some cases, data will live in GPU memory, but both the GPU and the CPU will need to reference it.  For example, at setup the host must copy the information of each connection to the device copy of its peer record. Thus the host keeps the GPU address of each device record in a host array of GPU pointers (in PENNY, `devPeersHostPtr`). Such an array looks like a normal array of pointers, but a host read through one of its entries causes a memory fault (section 4). Use the entries only to calculate addresses and as arguments to CUDA copies.

## 9. The transport tables and the proxy thread

A transport table is a set of function pointers. Each connection stores one, so the code above the connection calls the same functions for each transport. The proxy thread uses the same table to move the data between nodes.

Note: The transport table is overkill for PENNY -- an enum and a switch would probably be cleaner.  PENNY uses the transport table to mirror NCCL's structure.

### The transport table

- Each transport (P2P, net) has one table with two halves: a send half and a receive half.
- The two halves have the same function types: setup, connect, close, free, and `proxyProgress`. proxyProgress is the function that the proxy thread calls again and again to move the data of one connection. It is null for a transport that needs no CPU work while the data moves.
- At setup, the library selects a transport for each connection. P2P is the selection when the two ranks are on the same node. Net is the selection in all other cases, or when `PENNY_P2P_DISABLE=1` is set.
- The setup code selects the correct half one time and stores it in `transportComm`. All later calls go through this pointer.
- `transportResources` is a `void*` that each transport fills with its own record (`P2pResources` or `NetResources`). Only functions from the same table read it.

The compiler does not check these rules. A call of the wrong half compiles.

### The P2P transport and CUDA IPC

A pointer from `cudaMalloc` has no meaning in a different process (section 4). CUDA IPC gives a second process its own pointer to the same GPU memory:

1. The owner allocates its region with `cudaMalloc` and clears it with `cudaMemset`.
2. The owner calls `cudaDeviceSynchronize`, so that the data is in device memory before a different process reads it.
3. The owner calls `cudaIpcGetMemHandle` and sends the handle to the peer (using MPI in PENNY).
4. The peer calls `cudaIpcOpenMemHandle`. It gets its own pointer value for the same memory.
5. At destroy, the peer calls `cudaIpcCloseMemHandle` before the owner calls `cudaFree`.

Each end owns one region and imports the region of the other end. Section 6 says what each region holds. Each rank runs its destroy independently, so PENNY destroys in three phases: close all imported mappings, then `MPI_Barrier`, then free all regions. The barrier makes sure that no rank releases a region that a different rank still has imported.

The P2P transport needs no CPU work while the data moves. Its `proxyProgress` is null.

### The net transport and the proxy thread

Each end of a net connection, on the sending node and on the receiving node, has its own counters in mapped pinned host memory. The kernel reads and writes them across PCIe, and the proxy thread reads and writes them from the CPU. Each end also has its own slots: in GPU memory if MPI is CUDA-aware, and in the same host region if not.

PENNY selects the mode at setup. A CUDA-aware MPI accepts GPU addresses in `MPI_Isend` and `MPI_Irecv`, and it can use GPUDirect RDMA under them. Open MPI reports this with `MPIX_Query_cuda_support()`. If PENNY cannot ask MPI, it uses host memory. The setting `PENNY_NET_GPU_SLOTS=1` or `PENNY_NET_GPU_SLOTS=0` overrides the selection.

At setup, PENNY puts each connection whose `proxyProgress` is not null in a list (`comm->proxyConns`). The proxy thread is a loop over this list. It calls `proxyProgress` for each connection, and it does not know which transport is in use. If a call fails, the proxy sets the abort flag and stops.

On the send side, the proxy is the reader of the slots:

1. It waits until the kernel advances the tail.
2. It starts an MPI\_Issend of the data in the slot. The kernel records the byte count of each slot in the `sizes` array, beside the counters, before it advances the tail.
3. When the send is complete, it advances the head. The kernel can then use the slot again.

On the receive side, the proxy is the writer of the slots:

1. It waits until a slot is free (the head).
2. It starts an MPI\_Irecv into that slot.
3. When the receive is complete, it advances the tail. The kernel can then read the slot.

Each connection has a maximum of one MPI request in progress. `MPI_Issend` completes only after the receiver matches the message, so a slow receiver also slows the sending kernel. The kernel code is the same as for P2P. Only the location of the counters and the writer at the other end are different.

- The proxy thread and the main thread both call MPI. MPI must be initialized with `MPI_THREAD_MULTIPLE`. Setup checks the thread level when the communicator has net connections.
- PENNY makes two copies of the user's MPI communicator with `MPI_Comm_dup`: `setupComm` for setup messages and `dataComm` for data messages. The tag of a data message is the channel number. The two ends calculate the tag separately and must get the same value. MPI also matches on the source rank, so the two directions of a link do not mix.
- The proxy thread calls `cudaSetDevice` when it starts, because a CUDA-aware MPI makes CUDA calls in the thread that calls it (section 3).

The GPU mode needs an MPI that is built with CUDA support, and GPUDirect RDMA on the nodes (the peer-memory module or DMA-BUF). If MPI does not support CUDA but gets a GPU address, it stops with a memory fault at the first send. If the bandwidth between nodes stays low, MPI possibly used a slower path, through host memory or TCP, with no warning.

The two procedures above agree with `netSendProgress` and `netRecvProgress` in `src/transport/net.cc`. NCCL has the same structure: `ncclTransport` has a send half and a receive half of type `ncclTransportComm`, with setup, connect, free, and proxy functions. `ncclConnector` holds `transportComm`, `transportResources`, and a `connected` flag. Source: a published study of an older NCCL version. Newer versions have more entries in the table.

## 10. The ring all-reduce, its cost model, and channels

The ring all-reduce sends each byte almost two times, whatever the number of ranks. This makes it the best algorithm for large messages. Its latency grows with the number of ranks, so a tree is better for small messages on many ranks.

![Ring all-reduce · 4 ranks, 2 phases](figures/ring-all-reduce.svg)

Each rank sends only to its next rank. The two phases together take 2(N−1) steps, and each step moves one part of size S/N.

### The algorithm

The N ranks form a ring. Each rank receives from its previous rank and sends to its next rank. The data of each rank is divided into N parts.

1. **Reduce-scatter: N−1 steps.** In each step, each rank sends one part to its next rank. It adds the part that it receives to its own copy of that part. After N−1 steps, each rank holds the complete sum of one part.
2. **All-gather: N−1 steps.** In each step, each rank sends a complete part forward. After N−1 steps, each rank holds the complete sum of all parts.

Each part goes through the slots in chunks (section 7), so the steps overlap in a pipeline.

### The cost model

Use a simple model with two numbers: α is the fixed latency of one step, and B is the bandwidth of the slowest link. For a message of S bytes on N ranks:

$$
T_{\text{ring}} \approx 2(N-1)\,\alpha + \frac{2(N-1)}{N} \cdot \frac{S}{B}
$$

- The bandwidth term is almost 2S/B for all values of N. Each rank sends 2(N−1)/N × S bytes.
- The latency term grows linearly with N.
- A tree has a latency term that grows with log₂ N. Thus, for small messages on many ranks, a tree is faster.

`nccl-tests` reports two numbers for each size. The algorithm bandwidth is S / T. The bus bandwidth is the algorithm bandwidth × 2(N−1)/N for all-reduce. You can compare the bus bandwidth directly with the bandwidth of the link.

### Channels

One ring in one block cannot use all of the hardware. One block runs on one SM, and one SM cannot copy fast enough to fill fast links. Also, different channels can send their data on different paths, for example through different network cards.

Thus, the library runs more than one ring at the same time. Each ring is a channel:

- Each channel takes a part of the data.
- Each channel has its own connections and its own slots, so the channels do not wait for each other.
- Each channel is one block of the kernel launch.
- Each channel has its own ring. Rings in different sequences can cross between nodes at different GPUs, and so use different network cards.

On two nodes, two or more channels are usually necessary to fill the network cards between the nodes.

### Other algorithms on the same stack

The ring is one plan on the stack of section 8. Three other plans are common. Part 2 of the PSET asks for a tree or recursive doubling:

- **Tree.** Each rank receives from its children and sends to its parent, then the result goes down again. A rank in a tree can have more than one receive peer.
- **Hierarchical all-reduce.** Each node first reduces on its fast local links. Then only one exchange crosses the network. Then each node broadcasts the result locally.
- **Recursive doubling.** In round r, rank i exchanges its partial sum with rank i XOR 2^r, and adds what it receives. The simple form needs a power-of-two number of ranks.

NCCL uses a double binary tree (Demystifying NCCL, section II-C). Its measurements show that the tree is fastest for small messages and the ring for large messages (section V-F). The paper gives no cost formula for the tree. Its analysis of the algorithms is qualitative (section V-E).

## 11. Rules, debugging, and measurement

Most failures in a collective are hangs or incorrect data, not error messages. Use the tools below to find the cause, and remove all debug settings before you measure.

### Some implicit conventions and rules

A broken rule usually gives a hang or incorrect data, not an error message. Examine these rules first.

- **Call the same operations on all ranks.** All ranks of a communicator must call the same collectives, in the same sequence, with the same count and datatype. Use one stream for all operations of a communicator. The library has no coordinator, so it cannot find a mismatch.
- **Allocate with zeros.** Use `pennyCalloc`, `pennyCudaCalloc`, or `new T()`. A null pointer then means "not in use", and the counters start at zero.
- **Skip the null entries.** `transportComm == nullptr` means an unused direction. A null entry in `peers` or `devPeers` means no connection to that rank.
- **One writer for each counter.** The reader of the slots writes the head, and the writer of the slots writes the tail.
- **Close before you release.** Close an imported mapping before the owner releases the region. Stop the proxy thread before you release the connections.
- **After an abort, destroy the communicator.** The counters never go back to zero, so a stopped operation leaves old chunks in the slots, and the next operation reads them. Destroy the communicator on all ranks and make a new one. NCCL has the same rule for `ncclCommAbort`.

### Kernel errors appear late

A launch is asynchronous (section 3). An error in a kernel, for example a write to a bad address, appears at a later CUDA call that waits for the GPU, such as `cudaDeviceSynchronize` or `cudaMemcpy`. That call can be far from the kernel, and it can be correct itself. After a kernel fault, the later CUDA calls of the process usually fail too.

After each launch in debug code, check two things:

```cpp
kernel<<<grid, block, 0, stream>>>(args);
CUDA_CHECK(cudaGetLastError());       // Was the launch accepted?
CUDA_CHECK(cudaDeviceSynchronize());  // Did the kernel run with no fault?
```

Set `CUDA_LAUNCH_BLOCKING=1` to make each launch wait for its kernel. The error then appears at the launch that caused it. Use it only for debugging. It removes the overlap of host work and GPU work, so measurements with it are not valid.

### Hangs

`CUDA_LAUNCH_BLOCKING=1` does not help with a hang. A kernel that waits forever in the handshake reports no error.

- pennyStreamWait sets the abort flag after a time limit (30 seconds by default in `penny_bench`). It runs in the calling thread. There is no separate watchdog thread. The kernel then stops, and the call returns an error.
- After an abort, destroy the communicator (see the rules above).
- Print the step, head, and tail of each connection at the abort. A difference between two ranks shows where the schedules do not agree.

### Typical symptoms and their probable causes

| Symptom | Probable cause | What to do |
| --- | --- | --- |
| Hang at the first collective | The ranks do not call the same operations, or a connection is not set up | Compare the calls on all ranks. Print the operation, count, and datatype of each call on each rank. |
| Memory fault in host code | A host access through a GPU pointer | Find which memory type is behind the pointer (section 4). |
| Memory fault in the kernel | Access through a null connection pointer | Check that the schedule uses only the connections that setup made. |
| Incorrect data | The data was not yet visible when the peer saw its counter | Check what must be visible before each counter write (sections 2 and 6). |
| CUDA IPC fails in a container | The container has its own IPC namespace | Start the container with `--ipc=host`. |
| All ranks of a node are slow | All ranks use one GPU | Start each rank through `scripts/penny_run.sh`. `penny_check` prints the PCI bus ID of each rank and warns when two ranks share a GPU. |
| A second operation gives incorrect data after an error | The communicator was used after an abort | Destroy it and make a new one. |

With NCCL, set `NCCL_DEBUG=INFO` to see the topology, the transports, and the number of channels.

### How to measure

1. Remove `CUDA_LAUNCH_BLOCKING` and all debug checks from the timed code.
2. Run some warm-up iterations first. The first calls include setup costs.
3. Put a CUDA event before and after many iterations in the same stream. Use `cudaEventElapsedTime`, and divide by the number of iterations.
4. Measure a range of message sizes, from a few bytes to hundreds of MB. Small sizes show the latency. Large sizes show the bandwidth.
5. Report the algorithm bandwidth and the bus bandwidth (section 10).
6. In the PSET, `penny_bench` does steps 2 and 4. It measures each operation on the host, from a common start to the return of the wait. Its `algbw` value is the algorithm bandwidth, and its busbw value is the bus bandwidth. As nccl-tests does, it calculates the two values from the average time.
7. Run `nccl-tests` on the same hardware. Compare your bus bandwidth with the NCCL value for each size.

The CUDA Programming Guide confirms the effect of `CUDA_LAUNCH_BLOCKING=1`: GPU work runs synchronously, and an error appears at the call that caused it. The formula for the bus bandwidth comes from the `nccl-tests` performance notes. The other statements in this section are general CUDA knowledge.

## Sources

- [NCCL user guide: collective operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)
- [NCCL user guide: creating a communicator](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html)
- [NCCL API: communicator functions (ncclCommAbort)](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2223/user-guide/doc/api/comms.html)
- [NCCL 2.28.3 release notes (CE collectives)](https://docs.nvidia.com/deeplearning/nccl/release-notes/rel_2-28-3.html)
- [NCCL 2.30.7 release notes (zero-SM collectives)](https://docs.nvidia.com/deeplearning/nccl/release-notes/rel_2-30-7.html)
- [NCCL user guide: device-initiated communication (GIN)](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html)
- [Demystifying NCCL (arXiv 2507.04786v2)](https://arxiv.org/html/2507.04786v2)
- [NCCL source study: transport setup and ncclConnector](https://main-horse.github.io/translations/establishment_of_data_communication_link_transport)
- [NCCL source study: ncclUniqueId and the bootstrap network](https://main-horse.github.io/translations/initialization_and_generation_of_nccluniqueid)
- [nccl-tests README](https://github.com/NVIDIA/nccl-tests)
- [nccl-tests performance notes (algbw and busbw)](https://raw.githubusercontent.com/NVIDIA/nccl-tests/master/doc/PERFORMANCE.md)
- [CUDA Runtime API: unified addressing](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__UNIFIED.html)
- [CUDA Programming Guide: environment variables](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-programming-guide/05-appendices/environment-variables.html)
- [PyTorch: torchrun quickstart](https://docs.pytorch.org/docs/2.15/elastic/quickstart.html)
- [PyTorch: torchrun](https://pytorch.org/docs/stable/elastic/run)
- [PyTorch source: ProcessGroupNCCL.cpp, older revision](https://android.googlesource.com/platform/external/pytorch/+/a994b432ee/torch/lib/c10d/ProcessGroupNCCL.cpp)
- [PyTorch source: ProcessGroupNCCL.hpp, older revision](https://android.googlesource.com/platform/external/pytorch/+/75f88d4da6/torch/lib/c10d/ProcessGroupNCCL.hpp)
- [PyTorch forum: eager NCCL setup with device\_id](https://discuss.pytorch.org/t/a-small-nccl-probe-to-distinguish-initialization-hangs-from-the-first-collective/225901)
- PENNY source, branch `pset`, commit 3b962af, checked on 2026-12-07
- PENNY project files and notes, 2026-12-01 to 2026-12-02
- [Dissecting the NVIDIA Hopper architecture through microbenchmarking (latencies)](https://arxiv.org/pdf/2501.12084)
- [Hardware features of V100, A100, and H100 (shared memory and L2 sizes)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10448217/table/t0015)
