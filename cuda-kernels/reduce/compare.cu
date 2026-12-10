// Link the existing v0 and v8 examples with their demo main functions renamed.
#include <cub/device/device_reduce.cuh>
#include <cuda_runtime.h>

#include <algorithm>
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
constexpr int count = 32 * 1024 * 1024;

float* allocate(int elements) {
    float* ptr;
    check(cudaMalloc(&ptr, elements * sizeof(float)));
    check(cudaMemset(ptr, 0, elements * sizeof(float)));
    return ptr;
}

template <class Launch>
void measure(const char* operation, const char* scope, float* output, int elements,
             long long expected, const Launch& launch) {
    for (int i = 0; i < 10; ++i) launch();
    check(cudaGetLastError());
    std::vector<float> host(elements);
    check(cudaMemcpy(host.data(), output, elements * sizeof(float), cudaMemcpyDeviceToHost));
    const double sum = std::accumulate(host.begin(), host.end(), 0.0);
    if (sum != expected) {
        std::fprintf(stderr, "%s/%s: got %g, expected %lld\n", operation, scope, sum, expected);
        std::exit(EXIT_FAILURE);
    }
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

int main() {
    static_assert(count % threads == 0);
    std::vector<float> host(count);
    long long expected = 0;
    for (int i = 0; i < count; ++i) {
        int value = i % 13 - 6;
        host[i] = value;
        expected += value;
    }
    float* input = allocate(count);
    check(cudaMemcpy(input, host.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    // Original v0 loads 256 elements unconditionally. Each output gets distinct
    // zero-padded storage so the following pass can always read a complete block.
    std::vector<int> sizes;
    std::vector<float*> buffers{input};
    for (int n = count; n > 1;) {
        n = (n + threads - 1) / threads;
        sizes.push_back(n);
        buffers.push_back(allocate(((n + threads - 1) / threads) * threads));
    }

    int device;
    cudaDeviceProp prop;
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&prop, device));
    int blocks = std::min(count / threads, prop.multiProcessorCount *
                                           (prop.maxThreadsPerMultiProcessor / threads));
    float* partial = allocate(blocks);
    float* result = allocate(1);
    size_t bytes = 0;
    check(cub::DeviceReduce::Sum(nullptr, bytes, input, result, count));
    void* scratch;
    check(cudaMalloc(&scratch, bytes));

    std::puts("operation,scope,n,output_elements,correct_sum,batch,mean_us");
    measure("v0", "first_pass", buffers[1], sizes.front(), expected, [&] {
        reduce_v0<<<sizes.front(), threads>>>(input, buffers[1]);
    });
    measure("v8", "first_pass", partial, blocks, expected, [&] {
        reduce_v8<<<blocks, threads>>>(input, partial, count);
    });
    measure("v0", "full", buffers.back(), 1, expected, [&] {
        for (size_t i = 0; i < sizes.size(); ++i)
            reduce_v0<<<sizes[i], threads>>>(buffers[i], buffers[i + 1]);
    });
    measure("v8", "full", result, 1, expected, [&] {
        reduce_v8<<<blocks, threads>>>(input, partial, count);
        reduce_v8<<<1, threads>>>(partial, result, blocks);
    });
    measure("CUB", "full", result, 1, expected, [&] {
        check(cub::DeviceReduce::Sum(scratch, bytes, input, result, count));
    });
    for (auto ptr : buffers) check(cudaFree(ptr));
    check(cudaFree(partial));
    check(cudaFree(result));
    check(cudaFree(scratch));
}
