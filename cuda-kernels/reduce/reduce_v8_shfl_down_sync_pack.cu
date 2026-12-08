#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr unsigned int block_size = 256;
constexpr unsigned int warp_size = 32;

static void check_cuda(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}

__device__ float warp_sum(float value) {
    for (int offset = warp_size / 2; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    return value;
}

// Both input buffers come from cudaMalloc and thus support aligned float4 loads.
__global__ void reduce_v8(const float* input, float* partial, size_t n) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(blockDim.x) * gridDim.x;
    const size_t packs = n / 4;
    const float4* vectors = reinterpret_cast<const float4*>(input);
    float4 acc = make_float4(0, 0, 0, 0);
    for (size_t i = tid; i < packs; i += stride) {
        const float4 v = vectors[i];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    float sum = acc.x + acc.y + acc.z + acc.w;
    if (tid < n % 4) sum += input[4 * packs + tid];

    __shared__ float warp_sums[block_size / warp_size];
    const unsigned int lane = threadIdx.x % warp_size;
    const unsigned int warp = threadIdx.x / warp_size;
    sum = warp_sum(sum);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();  // warp 0 consumes every warp's published partial.
    if (warp == 0) {
        sum = warp_sum(lane < block_size / warp_size ? warp_sums[lane] : 0.0f);
        if (lane == 0) partial[blockIdx.x] = sum;
    }
}

int main(int argc, char** argv) {
    long long count = 32 * 1024 * 1024;
    if (argc == 2) {
        char* end;
        errno = 0;
        count = std::strtoll(argv[1], &end, 10);
        if (errno || end == argv[1] || *end || count < 0 || count > 2147483647) count = -1;
    }
    if (argc > 2 || count < 0) {
        std::fprintf(stderr, "usage: %s [element_count: 0..2147483647]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const size_t n = static_cast<size_t>(count);
    if (n == 0) {
        std::puts("sum=0 (empty input)");
        return EXIT_SUCCESS;
    }
    int device;
    cudaDeviceProp prop;
    check_cuda(cudaGetDevice(&device));
    check_cuda(cudaGetDeviceProperties(&prop, device));
    const int capacity = prop.multiProcessorCount * (prop.maxThreadsPerMultiProcessor / block_size);
    const int blocks = static_cast<int>(std::min<size_t>((n + block_size - 1) / block_size, capacity));
    std::vector<float> data(n);
    long long expected = 0;
    for (size_t i = 0; i < n; ++i) {
        const int value = static_cast<int>(i % 13) - 6;
        data[i] = static_cast<float>(value);
        expected += value;
    }
    float *d_input, *d_partial, *d_result;
    check_cuda(cudaMalloc(&d_input, n * sizeof(float)));
    check_cuda(cudaMalloc(&d_partial, blocks * sizeof(float)));
    check_cuda(cudaMalloc(&d_result, sizeof(float)));
    check_cuda(cudaMemcpy(d_input, data.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    reduce_v8<<<blocks, block_size>>>(d_input, d_partial, n);
    check_cuda(cudaGetLastError());
    reduce_v8<<<1, block_size>>>(d_partial, d_result, blocks);
    check_cuda(cudaGetLastError());
    float result;
    check_cuda(cudaMemcpy(&result, d_result, sizeof(result), cudaMemcpyDeviceToHost));
    check_cuda(cudaFree(d_result));
    check_cuda(cudaFree(d_partial));
    check_cuda(cudaFree(d_input));
    std::printf("n=%zu blocks=%d sum=%g reference=%lld\n", n, blocks, result, expected);
    return result == static_cast<float>(expected) ? EXIT_SUCCESS : EXIT_FAILURE;
}
