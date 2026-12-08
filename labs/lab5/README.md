# CS426 Lab 6: DSML Collective Communications

This lab teaches and adapts the structure of NVIDIA's NCCL library.

## Logistics
**Policies**
- As a final project, this lab can be an individual or partner assignment. Please see the [Collaboration Policy](../collaboration_and_ai_policy.md) for details.
- We will help you strategize how to debug but WE WILL NOT DEBUG YOUR CODE FOR YOU.
- Please keep and submit a time log of time spent and major challenges you've encountered. This may be familiar to you if you've taken CS323. See [Time logging](../time_logging.md) for details.
- Questions? post to [Ed](https://edstem.org/us/courses/65981/discussion/) or email the teaching staff (particularly Topher).

**Submission deadlines and logistics**

This lab will be due at the end of finals period at the same time as independent final projects on Canvas.
Submit a `.tar.gz` archive named after your NetID via Canvas.

Your submission for this lab should include your completed and modified version of the codebase, as well as the following files:
```
discussions.md   // your answers to the discussion tasks, your Part 2 design note and your Part 3 measurements
time.log
```

**Suggestions on tackling this lab**

We suggest you read the [Demystifying NCCL](https://arxiv.org/html/2507.04786v3) paper and the attached [lab guide](guide.md) before attempting to tackle this lab. They will briefly introduce you to CUDA kernel programming, GPU memory and synchronization concepts, and project structures that will greatly speed up the lab. We also suggest you complete the [prep questions](#part-0-prep-questions) first - they are designed to poke at some potential misconceptions you may encounter while working on the lab.

Finally, as a note, this lab serves as a final project, so we expect more agency from you in completing it. Later sections are less structured than your previous labs, and we are supplying less extensive tests. Additionally, it is possible there are latent bugs in the provided code that you should be vigilant to. This is not a trick 'find the bug' part of the assignment, but you are responsible for debugging the lab as a system -- that includes the starter code. If you believe you have found an error on our end, post it to Ed with the evidence you have, and we will look at it.

**Development environment**

This lab includes a Dockerfile (in `.devcontainer/`) that will install the essential libraries. You can do a large part of Part 1 in this container without a GPU: the flow control, the primitives and the schedules also compile for the host, and `test_device_sim` runs them on CPU threads. `test_ring` needs no GPU either.

You need a real CUDA GPU for everything else: the transports, the kernel launch, and all measurements. Further, the focus of this lab is collective communications which operate across individual GPUs and multi-GPU nodes -- this will require you to rent compute on a cloud environment to fully test the system.

We will be able to reimburse you for this testing within reason. Renting a multi-node system is fairly expensive, so you should do this only at the end of the lab as a final validation (on the order of an hour). You should carry out most of your work locally, but you can also rent one or two GPU systems for a few hours for targeted testing and debugging. Before you rent several nodes, test the network path on one node: the setting `PENNY_P2P_DISABLE=1` sends all traffic through the net transport and its proxy thread, also between GPUs of one machine. We will send out more details about this soon -- message us if you want to get started with this sooner.

## Introduction

Collective communications underlie essentially all distributed ML workloads, allowing many compute devices to efficiently exchange and manipulate their shared state. Collective communications contend with their system's physical topology and are particularly sensitive to bandwidth and latency. They need communication patterns that move data efficiently and work well with the system topology. And they rely on hardware features and low-level (GPU) kernel programming to avoid overhead and maximize each individual connection.

This lab will guide you through the development of a simple collective communications library. The NVIDIA Collective Communications Library (NCCL, said 'nickel') is one leading such library. In this lab you will complete and expand the Pedagogical Engine for Nccl Nous at Yale (PENNY). PENNY mimics some of NCCL's core structures so as to help orient you if you work more inside of NCCL.

This lab has three core sections. In Part 1, you will fill out the all-reduce implementation in PENNY. You will write the CUDA kernel code that drives the collective, and build the rings that it runs on. Part 1 is well scaffolded, and you should be able to build on the starter code. In Part 2, you will select a second communication topology and expand PENNY to support it. In Part 3, you will benchmark your two implementations against each other, against `MPI_Allreduce` on GPU buffers, and against NCCL. You will then carry out a short distributed training run in PyTorch that uses your all-reduce for data parallelism.

PENNY is designed to mirror aspects of the structure of NCCL. (Some parts of PENNY are a bit kludgy and overbuilt for a library of PENNY's size to stay faithful to NCCL's structure.) You are encouraged to look at NCCL's codebase, but you should think through your implementations instead of blindly mirroring NCCL.

One final note on PENNY's structure: NCCL bootstraps its own communication network for setup and logistical communication. This is rather complicated, so PENNY avoids it, instead using MPI as the networking backbone. PENNY additionally uses MPI as transport for networking links. We use a version of MPI with GPU support so that it can transfer directly from GPU memory to GPU memory -- this substitutes for the InfiniBand Verbs API from NCCL.

You may notice that MPI offers some collective communications and wonder if we are doing more than just wrapping MPI. Fear not: we can better control our communication topology to better handle inter-node communications, and by operating the collectives through kernels we can perform our reductions within GPU memory without extraneous trips to the host memory. Part 3 measures where these choices help, and where an untuned library still loses.

## Getting Started

Open this folder in the dev container (or on a machine with CUDA and Open MPI), then build:

```
$ cmake -S . -B build -G Ninja
$ cmake --build build
```

Two tests run without a GPU. Before you write any code, they fail:

```
$ ./build/test_ring
FAIL tests/test_ring.cc:60: crossings == (nodeCount > 1 ? nodeCount : 0)
...
TEST FAIL test_ring: 1433 failed checks
$ ./build/test_device_sim
FAIL tests/test_device_sim.cc:222: bad == 0
...
TEST FAIL test_device_sim: 1082 failed checks of 11835
```

On a machine with GPUs, start every MPI program through the launch script. It gives each rank its own GPU before the program starts:

```
$ mpirun -np 2 ./scripts/penny_run.sh ./build/penny_check
PENNY environment check, 2 ranks
  MPI thread level is MPI_THREAD_MULTIPLE      ok
  MPI takes GPU addresses                      no (slots in host memory)
  one GPU for each rank                        ok
  ...
CHECK PASS
```

`penny_check` uses only the code we give you. It should pass on a correctly set up machine before you write anything. If it fails, the problem is the machine or the launch, not your code. `scripts/setup_lambda.sh` installs what you need on a fresh Lambda instance.

Before you write any code, `penny_bench` does not hang. It prints `check=BAD` for each size, and then `BENCH FAIL`.

Notes for a rented GPU machine:

* Many images have the CUDA compiler in `/usr/local/cuda/bin`, but not on the `PATH`. CMake finds it there.
* Many images have no MPI. `apt-get install openmpi-bin libopenmpi-dev` is sufficient for all tasks. With this MPI, the net transport keeps its slots in host memory, and `penny_check` reports that. This is correct.
* As the `root` user, Open MPI needs `OMPI_ALLOW_RUN_AS_ROOT=1` and `OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1`.
* A GPU-aware MPI (a source build of UCX and Open MPI with CUDA) is optional. If `penny_check` then still reports "no", MPI did not load its CUDA component. Ask the teaching staff.

`./tests/run_tests.sh` builds and runs everything in one step (it does not need CMake).

## The code

```
src/include/    headers. penny.h is the public interface; device.h contains structures for the GPU
src/device/     the kernel: primitives.h (flow control, primitives), schedules.h (the all-reduce), kernel.cu
src/transport/  p2p.cc (CUDA IPC within a node), net.cc (MPI between nodes, driven by a proxy thread)
src/graph/      clusterInfo.cc (who is on which node), ring.cc (the ring of each channel)
src/            init.cc, channel.cc, transport.cc, proxy.cc, collectives.cc: setup and the host side
tests/          test_ring, test_device_sim: tests of internal functions, no GPU needed
tools/          penny_check (environment check), penny_bench (data check and timing)
python/         a ctypes binding, a DDP training script, and the hook you write in Part 3
scripts/        penny_run.sh (launch wrapper), run_train.sh, setup_lambda.sh
```

The structure, from the top down: a **communicator** holds several **channels**. Each channel has its own ring and, for each **peer** it talks to, a send and a receive **connection**. A connection is a circular buffer of slots with a head and a tail counter. A **transport** sets a connection up and, for the net transport, moves its slots. One kernel launch runs one block for each channel.

Your implementation must keep the public interface in `src/include/penny.h`, because `penny_bench` and our grading use only that:

```
// create and destroy a communicator on all ranks of the job
pennyCommCreateWorld(nChannels, &comm);
pennyCommDestroy(comm);

// select the all-reduce algorithm (Part 2 adds a second one)
pennyCommSetAlgorithm(comm, algorithm);

// recvBuf[i] = sum over all ranks of sendBuf[i]; starts a kernel on the stream and returns
pennyAllReduce(comm, sendBuf, recvBuf, count, type, stream);

// wait for it, with a time limit
pennyStreamWait(comm, stream, timeoutSeconds);
```

Everything below that interface is yours to change. Search for `Your code here` to find where Part 1 starts. `test_ring` and `test_device_sim` call internal functions directly; when you change those functions (you will, in Part 2), change the tests with them. They are tools for you and are not graded.

## Part 0: Prep questions

Answer these under the heading **Prep** in `discussions.md`:

1. What is unified addressing for working with CUDA devices? How is it different from unified *memory*, and what does it *not* give you?
2. How is the GPU able to read from physical addresses in host memory? (The apparent contradiction being that our user-space process on the CPU sees virtual addresses, and communicates these addresses to the GPU, yet the GPU is able to read these addresses in host memory without going through the CPU's page table.)
3. Briefly explain how we are able to use one all-reduce kernel with both the P2P and net transports.
4. In a P2P connection, where (sender vs receiver) does each of the head and tail counters live, and why? How about the data?
5. What is a volatile read and why is it necessary in PENNY and NCCL? Why is it not sufficient on its own for tracking our buffer state?
6. What is the difference between `pennyBarrier` and `pennyFence`? Describe what can go wrong in one step of a primitive without each of them.
7. Why must every rank do the same number of steps on a connection, including steps that carry no data?

## Part 1: Ring all-reduce

### Task 1A: flow control
Implement `waitPeer` and `postPeer` in `src/device/primitives.h`.

A step of a primitive may receive one slot from the previous rank, send one slot to the next rank, or both. `waitPeer` blocks until the connections are ready for the step. `postPeer` publishes the step once every thread of the block has finished its share of the work.

### Hints
* `PennyPrims::init` has already found your two connections (`recvConn`, `sendConn`) and loaded their step counters. Read it first.
* The counters never wrap. The slot for step `s` is `s % nSlots`.
* All threads of the block call these functions, but the counters must be read and written by exactly one of them.
* A wait loop must watch `abortFlag`, or a failure elsewhere causes a hang here. Use `pennyPause()` in the loop; `test_device_sim` depends on it.
* `sendConn->sizes` is an array with one entry for each slot. It is null for a P2P connection. For a net connection it is not null: the proxy thread reads it to know how many bytes of the slot to send. If it is not null, write the byte count of the step there before you publish the step.
* Think carefully about what must be visible to the peer before it sees the new counter value.
* The order also matters on the side that reads. After you see a new counter value, your slot reads must come after that read. Your slot reads must be complete before you write the head. `pennyFence()` gives these orders. A CPU with weak memory order (the dev container on an Apple Silicon Mac) can show a missing fence as random bad data in `test_device_sim`.

### Task 1B: the generic operation
Implement `genericOp` and the five primitives built on it (`send`, `recv`, `recvReduceSend`, `recvReduceCopySend`, `recvCopySend`).

### Hints
* `recvSlot()` and `sendSlot()` give you the slots for the current step.
* The block has `nThreads` threads and this thread is number `tid`. Split the elements between them.
* A step with a count of zero still has to do its flow control.
* Reference the `genericOp` of NCCL (`src/device/prims_simple.h`). Consider what it is generic over.

### Task 1C: the ring schedule
Implement `pennyRingAllReduce` in `src/device/schedules.h`: a ring all-reduce (sum) for one channel, as a sequence of primitive calls.

Your implementation should pass `test_device_sim` at this point. The test runs each block with 4 CPU threads and a real barrier, so it finds a missing barrier. It cannot find all GPU defects: run it many times, and do not use a pass as proof.

```
$ ./build/test_device_sim
TEST PASS test_device_sim: 11835 checks
```

### Hints
* The buffer is larger than a slot. Work in chunks no larger than `prims->slotElems()`, and keep every connection of the ring busy in every step.
* `index` is this rank's position in the ring of this channel. It is not the rank.
* Handle a count that is not a multiple of your chunk size, a count smaller than the number of ranks, and a count of zero.
* The usual symptom of a mistake here is a hang, not a wrong answer. Start with 2 ranks, 1 channel and tiny counts, and print the step counters of both ends of a connection.

### Task 1D: a ring for each channel
Implement `pennyRingOrder` in `src/graph/ring.cc`. The version we give you makes one ring for each channel, but all the rings are the same: rank order. That is correct on one node. On several nodes it has two separate problems:

* **Too many crossings.** Rank order crosses between nodes the minimum number of times only if the ranks of each node are adjacent in rank order. `mpirun` can also number the ranks in other ways (for example `--map-by node`). The ring then crosses between nodes at almost every step.
* **One crossing point.** All channels cross between two nodes at the same pair of GPUs, and so through the same NIC. More channels then add no network bandwidth.

Your rings should:

1. Agree on all ranks. Each rank calculates the rings by itself from the rank and node table, so all ranks must get the same ring for a given channel.
2. Cross between nodes as few times as possible.
3. Cross at a different GPU for each channel.

`test_ring` checks one reasonable design; if you choose another, change the test and explain your design under **Part 1** in `discussions.md`.

On a machine with GPUs, the whole of Part 1 should now pass:

```
$ mpirun -np 2 ./scripts/penny_run.sh ./build/penny_bench --sizes 1,1000,1048576
BENCH impl=penny algo=0 ranks=2 channels=2 type=float32 count=1 check=ok avg_ms=... min_ms=... algbw=... busbw=...
BENCH impl=penny algo=0 ranks=2 channels=2 type=float32 count=1000 check=ok ...
BENCH impl=penny algo=0 ranks=2 channels=2 type=float32 count=1048576 check=ok ...
BENCH PASS
```

Run it again with `PENNY_P2P_DISABLE=1` to exercise the net transport.

### Task 1E
Answer under the heading **Part 1** in `discussions.md`:

1. Why do you think peers sit below channels in NCCL's (and PENNY's) hierarchy, rather than the other way around?
2. PENNY uses CUDA IPC to share GPU memory between the processes of a node. NCCL still has CUDA IPC as a legacy option, but prefers CUDA Virtual Memory Management. What are the advantages of the newer interface?

## Part 2: A second topology

Choose **one** of the following and add it to PENNY as a second all-reduce algorithm:

* **Recursive doubling.** In round `r`, rank `i` exchanges its running sum with rank `i XOR 2^r`.
* **A tree.** Reduce up a tree to a root, then broadcast the result back down.

This part is deliberately open. The ring is built into more of PENNY than the schedule: the ring record of the channel, the two connections that `pennyChannelConnect` makes, and the two connections that `PennyPrims` holds. You will need to change these structures.

### Task 2A: design note
Before you write code, outline under **Part 2 design** in `discussions.md` your algorithm, the peers each rank needs, what you will change in the topology record, in connection setup and in the primitives, and how you will test it.  (This doesn't need to be long, just consider each point.)

### Task 2B: implementation
Add a value to `PennyAlgorithm` in `src/include/device.h`, accept it in `pennyCommSetAlgorithm`, and implement the algorithm. The new value must be 1: our tests select it with `--algo 1`. The ring must keep working. The new algorithm must work with more than one channel and on the net transport (`PENNY_P2P_DISABLE=1`). If you make your new connections with the same setup functions as the ring, the net transport needs no extra work. Extend `test_device_sim` (or write your own test) to cover the new algorithm, and check it on GPUs with:

```
$ mpirun -np 4 ./scripts/penny_run.sh ./build/penny_bench --algo 1
```

You may require a power-of-two number of ranks for recursive doubling.

### Task 2C
Answer under the heading **Part 2** in `discussions.md`:

1. For each of your two algorithms, as a function of the buffer size `N` (bytes) and the number of ranks `P`: how many bytes does each rank send, and how many steps happen in sequence?
2. Which physical topologies and message sizes is each of your algorithms better for?
3. Very briefly describe the structural changes you made to PENNY to accommodate a non-ring topology.

## Part 3: Measurement and training

### Task 3A: benchmark
Use `penny_bench` to compare your ring, your second algorithm, `MPI_Allreduce` (`--impl mpi`) and NCCL (`--impl nccl`, build with `-DPENNY_BENCH_NCCL=ON`) across buffer sizes from a few bytes to at least 64 MB. Do this on one node and, in your final validation session, across nodes. Also vary the number of channels. Include 262144 and 6553600 `float32` elements (1 MB and 25 MB): these are the sizes of the gradient buckets that PyTorch will hand your library in Task 3B. `penny_bench` reports the algorithm bandwidth (`algbw`) and the bus bandwidth (`busbw`) the same way `nccl-tests` does; the lab guide explains both.

NCCL selects its own algorithm, protocol and channel count (24 channels on our test machine). To compare the implementations, use `--impl nccl --nccl match`: NCCL then uses the ring, the Simple protocol and your `--channels` value. Use plain `--impl nccl` to see what a tuned library does.

Report the results under **Part 3** in `discussions.md` with a plot or table, and explain what you see. In particular: where does each algorithm win and why, where does PENNY lose to MPI or NCCL and why, and does your Task 1D ring design change anything across nodes? (The per-port counters in `/sys/class/infiniband/<device>/ports/1/counters/` show which NICs carry data.)

It is worth noting that MPI and NCCL have diverse configuration options, and the numbers you see here are not their best possible performance.

### Task 3B: distributed training
`python/train.py` trains ResNet-18 with PyTorch's `DistributedDataParallel`, using NCCL as the PyTorch backend. With `--comm penny`, it registers a DDP communication hook so that the all-reduce of every gradient bucket goes through your library instead.

Implement that hook, `penny_allreduce_hook`, in `python/hook.py`. `python/penny.py` is a ready-made binding to `libpenny.so`, and `python/test_binding.py` checks it without any training. Also implement `nccl_allreduce_hook` in the same file: the same hook, but with PyTorch's own NCCL all-reduce (`torch.distributed.all_reduce`). `--comm nccl-hook` selects it.

```
$ ./scripts/run_train.sh 2 --comm nccl      --steps 200 --log nccl.log
$ ./scripts/run_train.sh 2 --comm nccl-hook --steps 200 --log nccl-hook.log
$ ./scripts/run_train.sh 2 --comm penny     --steps 200 --log penny.log
```

This task is an integration test, not a benchmark. The result that matters is that the loss curve of `--comm penny` agrees with the loss curve of `--comm nccl` as well as the curve of `--comm nccl-hook` does; show this under **Part 3** in `discussions.md`. Also report the step time of all three runs and the all-reduce time of the two hook runs, but read these numbers with care:

* Most of a ResNet-18 step is the forward and backward pass. A large difference between two all-reduce implementations is a small difference in step time.
* Without a hook (`--comm nccl`), PyTorch starts the all-reduce of each bucket while the backward pass is still running. Both hooks wait for their result instead, so they lose that overlap. Compare `penny` with `nccl-hook`, not with `nccl`, when you compare all-reduce times.
* The fair speed comparison between PENNY and NCCL is Task 3A, at the bucket sizes.

### Hints
* The hook receives a `GradBucket`; `bucket.buffer()` is one flat tensor on the GPU. DDP expects the *mean* over ranks back, wrapped in a completed `torch.futures.Future`.
* Add your time to `state.seconds` and count calls in `state.calls`; `train.py` prints them.
* A hook's all-reduce time is only meaningful if the result is complete when you stop the clock. `comm.wait()` does this for PENNY. `torch.distributed.all_reduce` can return before the GPU is done; `torch.cuda.synchronize()` waits for it.
* The loss curves will agree closely but not bit for bit: PENNY and NCCL add the same numbers in a different order. The small differences grow with each step. Two NCCL runs (`nccl` and `nccl-hook`) differ in the same way, so use their difference as your measure.
* The result of `pennyAllReduce` is ready only after `pennyStreamWait` returns (`comm.wait()` in Python). PENNY runs its kernel on its own stream, so later work on your stream does not wait for it.
* PENNY needs a minimum of 2 ranks.

### Task 3C
Kudos for making it all the way through the lab! Reflect on your implementation and debugging experience. This is a reminder to include in the `time.log` a brief discussion of the major conceptual and coding difficulties that you encountered in developing and debugging the program.

## How we will evaluate your work

* **Data integrity.** We run `penny_bench` on your submission with rank counts, channel counts, sizes and data types of our choosing, for both algorithms. Every element of every result must be exact. A run that hangs fails.
* **Performance.** For the ring only, we compare your throughput with thresholds derived from our reference solution on the same hardware. This is a threshold, not a ranking. For your second algorithm we check data integrity only.
* **Training.** The loss curve of your `--comm penny` run must agree with `--comm nccl` as well as the `--comm nccl-hook` curve does.
* **Part 2.** Your design note, your implementation, and your discussion of it.
* **Discussions.** Your answers, your design note and your measurements in `discussions.md`.

# Miscellaneous implementation hints
* A hang is the normal failure mode of this lab. `pennyStreamWait` aborts the communicator after its time limit and returns an error; `gdb -p <pid>` on a stuck rank, or printing the head, tail and step of each connection from the host, will usually tell you which connection stopped and on which side.
* Debug in this order: `test_device_sim` on the CPU; 2 ranks on one GPU machine; more ranks; `PENNY_P2P_DISABLE=1`; several nodes.
* `penny_check` prints the PCI bus ID of each rank's GPU and warns when two ranks share one. Measurements with a shared GPU are meaningless.
* The usual mistakes: a counter that is read once and never again; data that is not yet visible when its counter is; a wrong slot index; a different number of steps on the two ends of a connection.
* `printf` works in a kernel, but its output arrives late and out of order. Print rarely, and include the rank, the channel (`blockIdx.x`) and the step.
* After an abort, a communicator can only be destroyed.
* Commit often. You will want to go back.

# End of Lab 6
