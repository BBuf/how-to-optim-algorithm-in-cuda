#include <cub/device/device_scan.cuh>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

int main() {
    const std::vector<int> count{3, 0, 2, 0};
    thrust::device_vector<int> in(count.begin(), count.end()), out(count.size());
    const int n = static_cast<int>(count.size());
    auto src = thrust::raw_pointer_cast(in.data());
    auto dst = thrust::raw_pointer_cast(out.data());
    size_t bytes = 0;
    check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, src, dst, n));
    // Allocate at least one byte, even if this device/size requires zero.
    thrust::device_vector<char> workspace(bytes ? bytes : 1);
    check(cub::DeviceScan::ExclusiveSum(thrust::raw_pointer_cast(workspace.data()), bytes, src, dst, n));
    thrust::host_vector<int> prefix = out;
    int end = 0;
    for (int i = 0; i < n; ++i) {
        if (prefix[i] != end) return 1;
        std::printf("[%d,%d)\n", end, end + count[i]);
        end += count[i];
    }
    return end == 5 ? 0 : 1;
}
