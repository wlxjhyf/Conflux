#include <cuda_runtime_api.h>

extern "C" cudaError_t CUDARTAPI cudaStreamCreateWithFlags(cudaStream_t * stream, unsigned int flags) {
    int lowest, highest;
    cudaError_t status = cudaDeviceGetStreamPriorityRange(&lowest, &highest);
    if (status != cudaSuccess) {
        return status;
    }
    return cudaStreamCreateWithPriority(stream, flags, highest);
}
