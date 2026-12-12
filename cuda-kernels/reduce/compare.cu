// Link the existing v0 and v8 examples with their demo main functions renamed.
#include <cub/device/device_reduce.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

__global__ void reduce_v0(float*, float*);
__global__ void reduce_v8(const float*, float*, size_t);

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

constexpr int threads = 256;
constexpr int default_count = 32 * 1024 * 1024;
constexpr int max_count = 1 << 27;

int blocks_for(int n) {
    return (n + threads - 1) / threads;
}

float* allocate(int elements) {
    float* ptr;
    check(cudaMalloc(&ptr, elements * sizeof(float)));
    check(cudaMemset(ptr, 0, elements * sizeof(float)));
    return ptr;
}

template <class Launch>
void measure(const char* operation, const char* scope, int count, float* output,
             const std::vector<long long>& reference, const Launch& launch) {
    int elements = static_cast<int>(reference.size());
    for (int i = 0; i < 10; ++i) launch();
    check(cudaGetLastError());
    std::vector<float> host(elements);
    check(cudaMemcpy(host.data(), output, elements * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < elements; ++i) {
        if (host[i] != reference[i]) {
            std::fprintf(stderr, "%s/%s[%d]: got %g, expected %lld\n",
                         operation, scope, i, host[i], reference[i]);
            std::exit(EXIT_FAILURE);
        }
    }
    long long expected = std::accumulate(reference.begin(), reference.end(), 0LL);
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for (int batch = 1; batch <= 7; ++batch) {
        check(cudaEventRecord(start));
        for (int i = 0; i < 50; ++i) launch();
        check(cudaGetLastError());
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        std::printf("%s,%s,%d,%d,%lld,%d,%.4f\n", operation, scope, count,
                    elements, expected, batch, ms * 1000 / 50);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}

void run(int count, int capacity) {
    const int blocks = std::min(blocks_for(count), capacity);
    std::vector<long long> ref0(blocks_for(count)), ref8(blocks);
    // The scalar tail in reduce_v8 is assigned to global tids 0, 1, 2.
    const int packed_end = count / 4 * 4;
    std::vector<float> host(count);
    long long expected = 0;
    for (int i = 0; i < count; ++i) {
        int value = i % 13 - 6;
        host[i] = value;
        expected += value;
        ref0[i / threads] += value;
        ref8[i < packed_end ? (i / 4 / threads) % blocks : 0] += value;
    }
    float* input = allocate(blocks_for(count) * threads);
    check(cudaMemcpy(input, host.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    // Original v0 loads 256 elements unconditionally. Each output gets distinct
    // zero-padded storage so the following pass can always read a complete block.
    std::vector<int> sizes;
    std::vector<float*> buffers{input};
    int n = count;
    do {
        n = blocks_for(n);
        sizes.push_back(n);
        buffers.push_back(allocate(blocks_for(n) * threads));
    } while (n > 1);

    float* partial = allocate(blocks);
    float* result = allocate(1);
    size_t bytes = 0;
    check(cub::DeviceReduce::Sum(nullptr, bytes, input, result, count));
    void* scratch;
    check(cudaMalloc(&scratch, bytes));

    measure("v0", "first_pass", count, buffers[1], ref0, [&] {
        reduce_v0<<<sizes.front(), threads>>>(input, buffers[1]);
    });
    measure("v8", "first_pass", count, partial, ref8, [&] {
        reduce_v8<<<blocks, threads>>>(input, partial, count);
    });
    measure("v0", "full", count, buffers.back(), {expected}, [&] {
        for (size_t i = 0; i < sizes.size(); ++i)
            reduce_v0<<<sizes[i], threads>>>(buffers[i], buffers[i + 1]);
    });
    measure("v8", "full", count, result, {expected}, [&] {
        reduce_v8<<<blocks, threads>>>(input, partial, count);
        reduce_v8<<<1, threads>>>(partial, result, blocks);
    });
    measure("CUB", "full", count, result, {expected}, [&] {
        check(cub::DeviceReduce::Sum(scratch, bytes, input, result, count));
    });
    for (auto ptr : buffers) check(cudaFree(ptr));
    check(cudaFree(partial));
    check(cudaFree(result));
    check(cudaFree(scratch));
}

int main(int argc, char** argv) {
    std::vector<int> sizes;
    for (int i = 1; i < argc; ++i) {
        char* end;
        errno = 0;
        long n = std::strtol(argv[i], &end, 10);
        if (errno || end == argv[i] || *end || n < 1 || n > max_count) {
            std::fprintf(stderr, "usage: %s [count 1..%d] ...\n", argv[0], max_count);
            return EXIT_FAILURE;
        }
        sizes.push_back(static_cast<int>(n));
    }
    if (sizes.empty()) sizes.push_back(default_count);
    int device;
    cudaDeviceProp prop;
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&prop, device));
    int capacity = prop.multiProcessorCount * (prop.maxThreadsPerMultiProcessor / threads);
    std::fprintf(stderr, "device=%s SMs=%d block_limit=%d\n",
                 prop.name, prop.multiProcessorCount, capacity);
    std::puts("operation,scope,n,output_elements,correct_sum,batch,mean_us");
    for (int n : sizes) run(n, capacity);
}
