// Data check and timing of the all-reduce, through the public interface only.
//
//   mpirun -np 4 ./scripts/penny_run.sh ./build/penny_bench [options]
//
//   --impl penny|mpi|nccl   the library to measure (default penny)
//   --algo ring|<number>    the PENNY algorithm (default ring)
//   --channels N            PENNY channels (default 2)
//   --type float32|float64|int32|int64
//   --sizes a,b,c           elements for each case
//   --iters N  --warmup N   timed and not-timed repeats (default 20 and 3)
//   --timeout seconds       for each PENNY operation (default 30)
//   --nccl tuned|match      NCCL as it tunes itself, or the ring algorithm with the Simple
//                           protocol and exactly --channels channels (default tuned)
//   --stream default|own    the CUDA stream for PENNY: the default stream, or a non-blocking one
//   --no-check              skip the data check
//
// It prints one line for each size, and "BENCH PASS" or "BENCH FAIL" at the end.

#include "net.h"
#include "penny.h"

#include <cuda_runtime.h>
#include <mpi.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef PENNY_BENCH_NCCL
#include <nccl.h>
#endif

struct Options {
    std::string impl = "penny";
    int algorithm = pennyAlgoRing;
    int channels = 2;
    std::string type = "float32";
    std::vector<size_t> sizes = {1, 1000, 100000, 1048576, 16777216};
    int iters = 20;
    int warmup = 3;
    double timeout = 30.0;
    bool ownStream = false;
    bool ncclMatch = false;
    bool check = true;
};

static Options options;
static int rank = 0;
static int nRanks = 0;
static PennyComm* comm = nullptr;
#ifdef PENNY_BENCH_NCCL
static ncclComm_t ncclComm = nullptr;
#endif

// Stops the full job. A rank that continues alone would make the others wait.
static void fatal(const char* what) {
    fprintf(stderr, "[rank %d] BENCH FAIL: %s\n", rank, what);
    MPI_Abort(MPI_COMM_WORLD, 1);
}

#define CUDA_OK(call) \
    do { \
        if ((call) != cudaSuccess) fatal(#call); \
    } while (0)

// The stream for the PENNY operations: the default stream, or with --stream own a
// stream that does not synchronize with the default stream.
static cudaStream_t benchStream() {
    static cudaStream_t stream = nullptr;
    static bool made = false;
    if (!made) {
        made = true;
        if (options.ownStream) CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    return stream;
}


// Small whole numbers, so that the sums are exact in each data type.
template <typename T>
static T inputValue(int r, size_t i) {
    return (T)((r + 1) * 3 + (int)(i % 1000));
}

template <typename T>
static T expectedValue(size_t i) {
    T sum = 0;
    for (int r = 0; r < nRanks; ++r) sum += inputValue<T>(r, i);
    return sum;
}

template <typename T>
struct Types {
    PennyDataType penny;
    MPI_Datatype mpi;
#ifdef PENNY_BENCH_NCCL
    ncclDataType_t nccl;
#endif
};

// One all-reduce of `count` elements from `in` to `out` (GPU buffers), and the wait for it.
template <typename T>
static void allReduce(const Types<T>& types, T* in, T* out, size_t count, T* hostIn,
                      T* hostOut) {
    if (options.impl == "penny") {
        if (pennyAllReduce(comm, in, out, count, types.penny, benchStream()) != pennySuccess) {
            fatal("pennyAllReduce");
        }
        if (pennyStreamWait(comm, benchStream(), options.timeout) != pennySuccess) {
            fatal("pennyStreamWait (a timeout shows a hang)");
        }
    } else if (options.impl == "mpi") {
        if (pennyNetGpuSlots()) {
            // The MPI library takes GPU addresses.
            const void* send = (in == out) ? MPI_IN_PLACE : (const void*)in;
            MPI_Allreduce(send, out, (int)count, types.mpi, MPI_SUM, MPI_COMM_WORLD);
        } else {
            // No GPU support in MPI: copy through pinned host memory. The copies are
            // part of the measured time.
            CUDA_OK(cudaMemcpy(hostIn, in, count * sizeof(T), cudaMemcpyDeviceToHost));
            MPI_Allreduce(hostIn, hostOut, (int)count, types.mpi, MPI_SUM, MPI_COMM_WORLD);
            CUDA_OK(cudaMemcpy(out, hostOut, count * sizeof(T), cudaMemcpyHostToDevice));
        }
        CUDA_OK(cudaDeviceSynchronize());
    } else {
#ifdef PENNY_BENCH_NCCL
        if (ncclAllReduce(in, out, count, types.nccl, ncclSum, ncclComm, nullptr) != ncclSuccess) {
            fatal("ncclAllReduce");
        }
        CUDA_OK(cudaStreamSynchronize(nullptr));
#else
        fatal("this program was built without NCCL");
#endif
    }
}

// Runs one all-reduce on known data and compares each element. Returns the bad elements
// on this rank. The buffers have one guard element after the data.
template <typename T>
static size_t checkOnce(const Types<T>& types, T* in, T* out, size_t count, bool inPlace,
                        T* hostIn, T* hostOut) {
    std::vector<T> host(count + 1);
    for (size_t i = 0; i < count; ++i) host[i] = inputValue<T>(rank, i);
    host[count] = (T)-9;
    CUDA_OK(cudaMemcpy(in, host.data(), (count + 1) * sizeof(T), cudaMemcpyHostToDevice));
    std::vector<T> filler(count + 1, (T)-7);
    CUDA_OK(cudaMemcpy(out, filler.data(), (count + 1) * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_OK(cudaDeviceSynchronize());

    T* target = inPlace ? in : out;
    allReduce(types, in, target, count, hostIn, hostOut);

    std::vector<T> result(count + 1);
    CUDA_OK(cudaMemcpy(result.data(), target, (count + 1) * sizeof(T), cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (size_t i = 0; i < count; ++i) bad += (result[i] != expectedValue<T>(i));
    bad += (result[count] != (inPlace ? (T)-9 : (T)-7));  // no write after the data

    if (!inPlace) {
        CUDA_OK(cudaMemcpy(result.data(), in, (count + 1) * sizeof(T), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i <= count; ++i) bad += (result[i] != host[i]);  // input not changed
    }
    return bad;
}

template <typename T>
static bool runCase(const Types<T>& types, size_t count) {
    T* in = nullptr;
    T* out = nullptr;
    CUDA_OK(cudaMalloc(&in, (count + 1) * sizeof(T)));
    CUDA_OK(cudaMalloc(&out, (count + 1) * sizeof(T)));
    T* hostIn = nullptr;
    T* hostOut = nullptr;
    CUDA_OK(cudaMallocHost(&hostIn, (count + 1) * sizeof(T)));
    CUDA_OK(cudaMallocHost(&hostOut, (count + 1) * sizeof(T)));

    long long bad = 0;
    if (options.check) {
        bad += (long long)checkOnce(types, in, out, count, false, hostIn, hostOut);
        bad += (long long)checkOnce(types, in, out, count, true, hostIn, hostOut);
    }
    long long allBad = 0;
    MPI_Allreduce(&bad, &allBad, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    // Timing: from a common start to the result on this rank. The time of one repeat is
    // the time of the slowest rank.
    std::vector<double> mine(options.iters, 0.0), all(options.iters, 0.0);
    for (int i = 0; i < options.warmup + options.iters; ++i) {
        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();
        allReduce(types, in, out, count, hostIn, hostOut);
        if (i >= options.warmup) mine[i - options.warmup] = MPI_Wtime() - start;
    }
    MPI_Allreduce(mine.data(), all.data(), options.iters, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    if (rank == 0) {
        double sum = 0.0;
        double best = all.empty() ? 0.0 : all[0];
        for (double t : all) {
            sum += t;
            best = std::min(best, t);
        }
        double average = all.empty() ? 0.0 : sum / (double)all.size();
        // As nccl-tests: both bandwidths use the average time. busbw = algbw * 2(N-1)/N.
        double algbw = average > 0.0 ? (double)(count * sizeof(T)) / average / 1e9 : 0.0;
        double busbw = algbw * 2.0 * (double)(nRanks - 1) / (double)nRanks;
        const char* impl = options.impl.c_str();
        if (options.impl == "mpi") impl = pennyNetGpuSlots() ? "mpi-gpu" : "mpi-host";
        if (options.impl == "nccl") impl = options.ncclMatch ? "nccl-match" : "nccl-tuned";
        printf("BENCH impl=%s algo=%d ranks=%d channels=%d type=%s count=%zu check=%s "
               "avg_ms=%.4f min_ms=%.4f algbw=%.3f busbw=%.3f\n",
               impl, options.algorithm, nRanks, options.channels, options.type.c_str(), count,
               !options.check ? "off" : (allBad == 0 ? "ok" : "BAD"), average * 1e3, best * 1e3,
               algbw, busbw);
        fflush(stdout);
    }

    CUDA_OK(cudaFreeHost(hostIn));
    CUDA_OK(cudaFreeHost(hostOut));
    CUDA_OK(cudaFree(in));
    CUDA_OK(cudaFree(out));
    return allBad == 0;
}

template <typename T>
static bool runAll(const Types<T>& types) {
    bool ok = true;
    for (size_t count : options.sizes) ok = runCase(types, count) && ok;
    return ok;
}

static void parseOptions(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        std::string name = argv[i];
        if (name == "--no-check") {
            options.check = false;
            continue;
        }
        if (i + 1 >= argc) fatal("an option has no value");
        std::string value = argv[++i];
        if (name == "--impl") {
            options.impl = value;
        } else if (name == "--algo") {
            options.algorithm = (value == "ring") ? (int)pennyAlgoRing : atoi(value.c_str());
        } else if (name == "--channels") {
            options.channels = atoi(value.c_str());
        } else if (name == "--type") {
            options.type = value;
        } else if (name == "--iters") {
            options.iters = atoi(value.c_str());
        } else if (name == "--warmup") {
            options.warmup = atoi(value.c_str());
        } else if (name == "--nccl") {
            options.ncclMatch = value == "match";
        } else if (name == "--stream") {
            options.ownStream = value == "own";
        } else if (name == "--timeout") {
            options.timeout = atof(value.c_str());
        } else if (name == "--sizes") {
            options.sizes.clear();
            size_t at = 0;
            while (at <= value.size()) {
                size_t comma = value.find(',', at);
                if (comma == std::string::npos) comma = value.size();
                if (comma > at) options.sizes.push_back(strtoull(value.c_str() + at, nullptr, 10));
                at = comma + 1;
            }
        } else {
            fatal("unknown option");
        }
    }
    if (options.impl != "penny" && options.impl != "mpi" && options.impl != "nccl") {
        fatal("--impl must be penny, mpi or nccl");
    }
    if (options.iters < 1 || options.warmup < 0 || options.channels < 1) fatal("bad count");
}

int main(int argc, char** argv) {
    int threadLevel = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &threadLevel);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nRanks);
    parseOptions(argc, argv);

    if (pennySelectDevice(MPI_COMM_WORLD) != pennySuccess) fatal("pennySelectDevice");

    if (options.impl == "penny") {
        if (pennyCommCreateWorld(options.channels, &comm) != pennySuccess) fatal("create");
        if (pennyCommSetAlgorithm(comm, (PennyAlgorithm)options.algorithm) != pennySuccess) {
            fatal("pennyCommSetAlgorithm: this algorithm is not available");
        }
    }
#ifdef PENNY_BENCH_NCCL
    if (options.impl == "nccl") {
        ncclUniqueId id;
        if (options.ncclMatch) {
            std::string channels = std::to_string(options.channels);
            setenv("NCCL_MIN_NCHANNELS", channels.c_str(), 1);
            setenv("NCCL_MAX_NCHANNELS", channels.c_str(), 1);
            setenv("NCCL_ALGO", "Ring", 1);
            setenv("NCCL_PROTO", "Simple", 1);
        }
        if (rank == 0 && ncclGetUniqueId(&id) != ncclSuccess) fatal("ncclGetUniqueId");
        MPI_Bcast(&id, (int)sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
        if (ncclCommInitRank(&ncclComm, nRanks, id, rank) != ncclSuccess) fatal("ncclCommInitRank");
    }
#endif

    bool ok = false;
    if (options.type == "float32") {
        Types<float> types = {pennyFloat32, MPI_FLOAT
#ifdef PENNY_BENCH_NCCL
                              , ncclFloat32
#endif
        };
        ok = runAll(types);
    } else if (options.type == "float64") {
        Types<double> types = {pennyFloat64, MPI_DOUBLE
#ifdef PENNY_BENCH_NCCL
                               , ncclFloat64
#endif
        };
        ok = runAll(types);
    } else if (options.type == "int32") {
        Types<int32_t> types = {pennyInt32, MPI_INT32_T
#ifdef PENNY_BENCH_NCCL
                                , ncclInt32
#endif
        };
        ok = runAll(types);
    } else if (options.type == "int64") {
        Types<int64_t> types = {pennyInt64, MPI_INT64_T
#ifdef PENNY_BENCH_NCCL
                                , ncclInt64
#endif
        };
        ok = runAll(types);
    } else {
        fatal("--type must be float32, float64, int32 or int64");
    }

    if (comm != nullptr && pennyCommDestroy(comm) != pennySuccess) ok = false;
#ifdef PENNY_BENCH_NCCL
    if (ncclComm != nullptr) ncclCommDestroy(ncclComm);
#endif

    if (rank == 0) printf(ok ? "BENCH PASS\n" : "BENCH FAIL\n");
    MPI_Finalize();
    return ok ? 0 : 1;
}
