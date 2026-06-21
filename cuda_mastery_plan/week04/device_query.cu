// device_query.cu — Week 4: print your GPU's key specs so you can compute the roofline.
// This one is COMPLETE (no TODO) — run it to get peak bandwidth & compute for GB10.
// Build: nvcc -arch=sm_121 device_query.cu -o device_query && ./device_query
#include "../common.cuh"

int main() {
    int dev = 0; cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));

    printf("Device                : %s\n", p.name);
    printf("Compute capability    : %d.%d\n", p.major, p.minor);
    printf("SMs                   : %d\n", p.multiProcessorCount);
    printf("Max threads / SM      : %d\n", p.maxThreadsPerMultiProcessor);
    printf("Max threads / block   : %d\n", p.maxThreadsPerBlock);
    printf("Warp size             : %d\n", p.warpSize);
    printf("Shared mem / block    : %zu KB\n", p.sharedMemPerBlock / 1024);
    printf("Shared mem / SM       : %zu KB\n", p.sharedMemPerMultiprocessor / 1024);
    printf("Registers / block     : %d\n", p.regsPerBlock);
    printf("Global memory         : %.1f GB\n", p.totalGlobalMem / 1e9);
    printf("Memory bus width      : %d bits\n", p.memoryBusWidth);

    // CUDA 13 removed memoryClockRate/clockRate from cudaDeviceProp; query via attributes (kHz).
    int memClkKHz = 0, smClkKHz = 0;
    cudaDeviceGetAttribute(&memClkKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&smClkKHz,  cudaDevAttrClockRate,       dev);
    printf("Memory clock          : %.1f GHz\n", memClkKHz / 1e6);
    printf("SM clock              : %.2f GHz\n", smClkKHz / 1e6);

    // Peak theoretical HBM bandwidth = 2 (DDR) * busWidth/8 bytes * memClock(Hz)
    double peakBW = 2.0 * (p.memoryBusWidth / 8.0) * (memClkKHz * 1e3) / 1e9;
    printf("Peak HBM bandwidth    : %.1f GB/s  (theoretical)\n", peakBW);

    printf("\nNote: GB10 may report memory clock = 0 on some drivers (unified LPDDR5X).\n");
    printf("If so, use the spec sheet bandwidth/FP32 TFLOPs to build your roofline.\n");
    return 0;
}
