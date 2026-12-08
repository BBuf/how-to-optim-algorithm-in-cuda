#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

__global__ void sample(float* p) {
    extern __shared__ float v[];
    v[threadIdx.x] = p[threadIdx.x];
    __syncthreads();
    p[threadIdx.x] = v[blockDim.x - 1 - threadIdx.x];
}

int main() {
    int device;
    cudaDeviceProp prop{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&prop, device));
    for (int threads : {128, 256}) {
        for (int bytes : {1024, 32768}) {
            int blocks;
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, sample, threads, bytes));
            int warps = blocks * ((threads + prop.warpSize - 1) / prop.warpSize);
            int max_warps = prop.maxThreadsPerMultiProcessor / prop.warpSize;
            std::printf("%d threads, %d bytes: %d blocks/SM, %d/%d warps\n",
                        threads, bytes, blocks, warps, max_warps);
            if (blocks <= 0 || warps > max_warps) return 1;
        }
    }
}
