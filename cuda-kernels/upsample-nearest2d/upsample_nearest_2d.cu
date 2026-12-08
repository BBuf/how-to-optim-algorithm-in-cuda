#include <cuda.h>
#include <cuda_runtime.h>
#include <time.h>
#include <algorithm>
#include <iostream>
#include <cuda_fp16.h>
using namespace std;
#include <cstdio>
#include <cstdlib>
#include <vector>
#define kBlockSize 256

// CUDA: grid stride looping
#define CUDA_1D_KERNEL_LOOP(i, n)                                                                 \
  for (int32_t i = blockIdx.x * blockDim.x + threadIdx.x, step = blockDim.x * gridDim.x; i < (n); \
       i += step)

// Upsample Nearest2D Kernel is copyed from https://github.com/Oneflow-Inc/oneflow/blob/master/oneflow/user/kernels/upsample_nearest_kernel.cu#L78
template<typename T>
struct alignas(2 * sizeof(T)) Pack2X {
  T x;
  T y;
};

template<typename T>
__global__ void UpsampleNearest2D2XForward(const int32_t in_elem_cnt, const T* in_dptr,
                                           const int32_t in_height, const int32_t in_width,
                                           T* out_dptr) {
  const int32_t in_hw_size = in_width * in_height;
  CUDA_1D_KERNEL_LOOP(index, in_elem_cnt) {
    const T in_value = in_dptr[index];
    const int32_t nc_idx = index / in_hw_size;
    const int32_t hw_off = index - nc_idx * in_hw_size;
    const int32_t h = hw_off / in_width;
    const int32_t w = hw_off - h * in_width;
    Pack2X<T> out_value{in_value, in_value};
    Pack2X<T>* out_pack_dptr = reinterpret_cast<Pack2X<T>*>(out_dptr);
    out_pack_dptr[nc_idx * in_hw_size * 2 + h * 2 * in_width + w] = out_value;
    out_pack_dptr[nc_idx * in_hw_size * 2 + (h * 2 + 1) * in_width + w] = out_value;
  }
}

template<typename T>
__global__ void UpsampleNearest2D2XBackward(const int32_t in_elem_cnt, const T* dy_dptr,
                                            const int32_t dx_height, const int32_t dx_width,
                                            T* dx_dptr) {
  const int32_t dx_hw_size = dx_height * dx_width;
  CUDA_1D_KERNEL_LOOP(index, in_elem_cnt) {
    T dx_value = 0.0;
    const int32_t nc_idx = index / dx_hw_size;
    const int32_t dx_hw_off = index - nc_idx * dx_hw_size;
    const int32_t dx_h = dx_hw_off / dx_width;
    const int32_t dx_w = dx_hw_off - dx_h * dx_width;
    const Pack2X<T>* dy_pack_dptr = reinterpret_cast<const Pack2X<T>*>(dy_dptr);
    const Pack2X<T> dy_pack_value1 =
        dy_pack_dptr[nc_idx * dx_hw_size * 2 + dx_h * 2 * dx_width + dx_w];
    const Pack2X<T> dy_pack_value2 =
        dy_pack_dptr[nc_idx * dx_hw_size * 2 + (dx_h * 2 + 1) * dx_width + dx_w];
    dx_value += dy_pack_value1.x;
    dx_value += dy_pack_value1.y;
    dx_value += dy_pack_value2.x;
    dx_value += dy_pack_value2.y;
    dx_dptr[index] = dx_value;
  }
}

static void check(cudaError_t err) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(err));
    std::exit(EXIT_FAILURE);
  }
}

int main() {
  constexpr int planes = 3, h = 5, w = 7;
  constexpr int count = planes * h * w;
  std::vector<float> x(count), y(4 * count), dy(4 * count), dx(count);
  for (int i = 0; i < count; ++i) x[i] = i - 17;
  for (int i = 0; i < 4 * count; ++i) dy[i] = i % 19 - 9;

  float *small, *large;
  check(cudaMalloc(&small, count * sizeof(float)));
  check(cudaMalloc(&large, 4 * count * sizeof(float)));
  check(cudaMemcpy(small, x.data(), count * sizeof(float), cudaMemcpyHostToDevice));
  const int blocks = (count + kBlockSize - 1) / kBlockSize;
  UpsampleNearest2D2XForward<<<blocks, kBlockSize>>>(count, small, h, w, large);
  check(cudaGetLastError());
  check(cudaMemcpy(y.data(), large, 4 * count * sizeof(float), cudaMemcpyDeviceToHost));

  check(cudaMemcpy(large, dy.data(), 4 * count * sizeof(float), cudaMemcpyHostToDevice));
  UpsampleNearest2D2XBackward<<<blocks, kBlockSize>>>(count, large, h, w, small);
  check(cudaGetLastError());
  check(cudaMemcpy(dx.data(), small, count * sizeof(float), cudaMemcpyDeviceToHost));
  check(cudaFree(large));
  check(cudaFree(small));

  std::vector<float> expected_dx(count, 0);
  for (int i = 0; i < 4 * count; ++i) {
    const int plane = i / (4 * h * w);
    const int row = (i / (2 * w)) % (2 * h);
    const int col = i % (2 * w);
    const int parent = (plane * h + row / 2) * w + col / 2;
    if (y[i] != x[parent]) {
      std::fprintf(stderr, "forward mismatch at output %d\n", i);
      return EXIT_FAILURE;
    }
    expected_dx[parent] += dy[i];
  }
  if (dx != expected_dx) {
    std::fprintf(stderr, "backward mismatch\n");
    return EXIT_FAILURE;
  }
  std::puts("PASS: 3 x 5 x 7 -> 3 x 10 x 14, forward and backward");
}
