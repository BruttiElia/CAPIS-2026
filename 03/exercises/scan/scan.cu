#define PPROG_IMPLEMENTATION

#include <random.cuh>
#include <timer.cuh>
#include <utils.cuh>

#include <chrono>
#include <thread>
#include <fstream>
#include <array>

// ===================================================================================
// CONFIGURATION

// ~1M elements, keep this as it is
#define N (1 << 20)

// (1 << 20) / 1024 = 1024
#define BLOCK_SIZE 1024

// ===================================================================================
// UTILITIES

#define cuda_check_error()                                                     \
  {                                                                            \
    cudaError_t e = cudaGetLastError();                                        \
    if (e != cudaSuccess) {                                                    \
      printf("Cuda failure %s:%d: '%s'\n", __FILE__, __LINE__,                 \
             cudaGetErrorString(e));                                           \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  }

// ===================================================================================
// @@ IMPLEMENTATION

//@@ Sequential INCLUSIVE scan 
std::vector<int> scan_cpu(int* elements, int n) {
    
    std::vector<int> result(N);
    result[0] = elements[0];

    for (int i = 1; i < n; ++i)
        result[i] += result[i - 1] + elements[i];

    return result;
}

//@@ Write the INCLUSIVE scan fixup kernel for multi-block grids
__global__ void scan_fixup_gpu(int* result, int* scan_blocks, int n) {
    // il blocco 0 non ha blocchi prima di sé: niente da aggiungere
    if (blockIdx.x == 0)
        return;

    int tid   = threadIdx.x;
    int start = blockIdx.x * 2 * blockDim.x;     // stesso pezzo di scan_gpu
    int i1 = start + tid;
    int i2 = start + tid + blockDim.x;

    // somma di tutti i blocchi precedenti (0 … blockIdx.x − 1)
    int add = scan_blocks[blockIdx.x - 1];

    if (i1 < n) result[i1] += add;
    if (i2 < n) result[i2] += add;
}

//@@ Write the INCLUSIVE scan kernel using the up-down sweep algorithm
//   NOTE: 'blocks' can be NULL! 
__global__ void scan_gpu(int* elements, int* result, int* blocks, int n) {
    __shared__ int SMem[BLOCK_SIZE * 2];

    int tid   = threadIdx.x;
    int start = blockIdx.x * 2 * blockDim.x;    

    int i1 = start + tid;                       
    int i2 = start + tid + blockDim.x;           

    int v1 = (i1 < n) ? elements[i1] : 0;
    int v2 = (i2 < n) ? elements[i2] : 0;

    SMem[tid]              = v1;
    SMem[tid + blockDim.x] = v2;

    __syncthreads();

    int step = 1;
    for (int limit = blockDim.x; limit > 0; limit /= 2) {
        if (tid < limit) {
            int valueRight = (tid + 1) * (step * 2) - 1;
            int valueLeft  = valueRight - step;
            SMem[valueRight] += SMem[valueLeft];
        }
        step *= 2;
        __syncthreads();
    }

    if (tid == 0) {
        if (blocks != NULL)                              
            blocks[blockIdx.x] = SMem[2 * blockDim.x - 1];
        SMem[2 * blockDim.x - 1] = 0;                    
    }
    __syncthreads();

    int limit = 1;
    for (step = blockDim.x; step > 0; step /= 2) {
        if (tid < limit) {
            int valueRight = (tid * 2 + 2) * step - 1;
            int valueLeft  = valueRight - step;
            int tmp = SMem[valueLeft];
            SMem[valueLeft]   = SMem[valueRight];
            SMem[valueRight] += tmp;
        }
        limit *= 2;
        __syncthreads();
    }

    if (i1 < n) result[i1] = SMem[tid]              + v1;
    if (i2 < n) result[i2] = SMem[tid + blockDim.x] + v2;
}


// ===================================================================================

int main(int argc, char** argv) {

    std::vector<int> elements = random_array(1, 100, N);

    std::vector<int> result_cpu;
    std::vector<int> result_gpu;
    result_gpu.resize(N);

    // Allocate matrix in GPU memory
    int *d_elements, *d_result;
    cudaMalloc(&d_elements, N * sizeof(int));
    cudaMemcpy(d_elements, elements.data(), N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&d_result, N * sizeof(int));
    cudaMemset(d_result, 0, N * sizeof(int));
    cuda_check_error();

    // Each block is responsible for (2 * BLOCK_SIZE) elements
    const int block_count = ceil((float)N / (BLOCK_SIZE * 2));
    printf("block_count: %d\n", block_count);

    // Create result and auxiliary arrays
    int *d_blocks, *d_scan_blocks;
    cudaMalloc(&d_blocks, 2 * block_count * sizeof(int));
    cudaMalloc(&d_scan_blocks, 2 * block_count * sizeof(int));
    cuda_check_error();

    // ===================================================================================
    // SEQUENTIAL

    auto timer_cpu = timerCPU{};
    timer_cpu.start();

    // Sequential
    result_cpu = scan_cpu(elements.data(), N);

    timer_cpu.stop();

    // ===================================================================================
    // GPU NAIVE

    auto timer_gpu = timerGPU{};
    timer_gpu.start();

    // Local scan inside each block, also stores block largest value
    // - d_elements contains the input values
    // - d_result will contain the partial scan of each block
    // - d_blocks will contain the largest/last value of each block
    scan_gpu<<<block_count, BLOCK_SIZE>>>(d_elements, d_result, d_blocks, N);
    cudaDeviceSynchronize();

    // Scan of all the blocks largest values
    // - d_blocks contains the largest/last value of each block
    // - d_scan_blocks will contain the scan of the blocks largest values
    scan_gpu<<<1, BLOCK_SIZE>>>(d_blocks, d_scan_blocks, NULL, block_count);
    cudaDeviceSynchronize();
    
    // Fixes local scan values (d_result) using the scan of all the blocks largest values
    // - d_result contains the partial scan of each block
    // - d_scan_block contains the scan of the blocks largest values
    scan_fixup_gpu<<<block_count, BLOCK_SIZE>>>(d_result, d_scan_blocks, N);
    cudaDeviceSynchronize();

    timer_gpu.stop();

    // Move result matrix to CPU memory
    cudaMemcpy(result_gpu.data(), d_result, N * sizeof(int), cudaMemcpyDeviceToHost);
    cuda_check_error();

    // ===================================================================================
    // TIMERS

    auto cpu_ms = timer_cpu.elapsed_ms();
    auto gpu_ms = timer_gpu.elapsed_ms();

    printf("reduction CPU\n\t%f ms\n", cpu_ms);

    printf("reduction GPU\n\t%f ms (speedup: cpu %.2fx)\n", 
        gpu_ms, cpu_ms / gpu_ms);

    // ===================================================================================
    // CHECK

    //for (int i = 0; i < N; ++i) {
    //    printf("%6d\t%6d\t%6d\n", elements[i], result_cpu[i], result_gpu[i]);
    //}

    bool ok_naive = (result_cpu == result_gpu);
    printf("Solution CPU vs GPU: %s\n", ok_naive ? "CORRECT" : "INCORRECT");

    // ===================================================================================

    return 0;
}
