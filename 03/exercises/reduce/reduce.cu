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

// ~1B elements
#define N (1 << 20)

#define BLOCK_SIZE 512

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

//@@ Sequential reduction 
int reduce_cpu(int* elements, int n) {
    int result = 0;
    for (int i = 0; i < n; ++i)
        result += elements[i];
    return result;
}

//@@ Write the reduction kernel using local shared memory computation and a final atomic operation
__global__ void reduction_gpu_interleaved(int* elements, int* result, int n) {
    __shared__ int SMem[BLOCK_SIZE];
    int GlobalIndex = blockIdx.x * blockDim.x + threadIdx.x ;
    
    if ( GlobalIndex < n)
        SMem [threadIdx.x] = elements [GlobalIndex];
    else 
        SMem [threadIdx.x] = 0;

    __syncthreads();

    for (int i=1; i< blockDim.x; i*=2){
        if(threadIdx.x % (2*i) == 0)
            SMem[threadIdx.x] += SMem[threadIdx.x + i]; 
         
        __syncthreads();
    }

    if(threadIdx.x == 0)
            atomicAdd(result, SMem[0]);

}

__global__ void reduction_gpu_contiguous(int* elements, int* result, int n) {
    __shared__ int SMem[BLOCK_SIZE];
    int GlobalIndex = blockIdx.x * blockDim.x + threadIdx.x ;
    
    if ( GlobalIndex < n)
        SMem [threadIdx.x] = elements [GlobalIndex];
    else 
        SMem [threadIdx.x] = 0;

    __syncthreads();

    int index = 0;

    for (int i=1; i< blockDim.x; i*=2){
           
        index = i * 2 * threadIdx.x;
        if (index  < blockDim.x)
            SMem[index] += SMem[index + i]; 
         
        __syncthreads();
    }

    if(threadIdx.x == 0)
            atomicAdd(result, SMem[0]);

}

__global__ void reduction_gpu_sequential(int* elements, int* result, int n) {
    __shared__ int SMem[BLOCK_SIZE];
    int GlobalIndex = blockIdx.x * blockDim.x + threadIdx.x ;
    
    if ( GlobalIndex < n)
        SMem [threadIdx.x] = elements [GlobalIndex];
    else 
        SMem [threadIdx.x] = 0;

    __syncthreads();

    for (int i= blockDim.x / 2; i>=1; i/=2){
        if(threadIdx.x < i)
            SMem[threadIdx.x] += SMem[threadIdx.x + i]; 
         
        __syncthreads();
    }

    if(threadIdx.x == 0)
            atomicAdd(result, SMem[0]);

}

// ===================================================================================

int main(int argc, char** argv) {

    std::vector<int> elements = random_array(1, 100, N);

    int result_cpu;
    int result_gpu;

    // Allocate matrix in GPU memory
    int *d_elements;
    cudaMalloc((void**)&d_elements, N * sizeof(int));
    cudaMemcpy(d_elements, elements.data(), N * sizeof(int), cudaMemcpyHostToDevice);
    cuda_check_error();

    // Create result array
    int *d_reduction;
    cudaMalloc(&d_reduction, sizeof(int));
    cudaMemset(d_reduction, 0, sizeof(int));
    cuda_check_error();

    // ===================================================================================
    // SEQUENTIAL

    auto timer_cpu = timerCPU{};
    timer_cpu.start();

    // Sequential
    result_cpu = reduce_cpu(elements.data(), N);

    timer_cpu.stop();

    // ===================================================================================
    // GPU

    const int block_count = ceil((float)N / BLOCK_SIZE);
    printf("block_count: %d\n", block_count);

    int result_gpu_interleaved;
    int result_gpu_contiguous;
    int result_gpu_sequential;

    // ===================================================================================
    // GPU INTERLEAVED

    cudaMemset(d_reduction, 0, sizeof(int));

    auto timer_gpu_interleaved = timerGPU{};
    timer_gpu_interleaved.start();

    reduction_gpu_interleaved<<<block_count, BLOCK_SIZE>>>(d_elements, d_reduction, N);

    timer_gpu_interleaved.stop();

    cudaMemcpy(&result_gpu_interleaved, d_reduction, sizeof(int), cudaMemcpyDeviceToHost);
    cuda_check_error();

    // ===================================================================================
    // GPU CONTIGUOUS

    cudaMemset(d_reduction, 0, sizeof(int));

    auto timer_gpu_contiguous = timerGPU{};
    timer_gpu_contiguous.start();

    reduction_gpu_contiguous<<<block_count, BLOCK_SIZE>>>(d_elements, d_reduction, N);

    timer_gpu_contiguous.stop();

    cudaMemcpy(&result_gpu_contiguous, d_reduction, sizeof(int), cudaMemcpyDeviceToHost);
    cuda_check_error();

    // ===================================================================================
    // GPU SEQUENTIAL ADDRESSING

    cudaMemset(d_reduction, 0, sizeof(int));

    auto timer_gpu_sequential = timerGPU{};
    timer_gpu_sequential.start();

    reduction_gpu_sequential<<<block_count, BLOCK_SIZE>>>(d_elements, d_reduction, N);

    timer_gpu_sequential.stop();

    cudaMemcpy(&result_gpu_sequential, d_reduction, sizeof(int), cudaMemcpyDeviceToHost);
    cuda_check_error();

    // ===================================================================================
    // TIMERS

    auto cpu_ms              = timer_cpu.elapsed_ms();
    auto gpu_interleaved_ms  = timer_gpu_interleaved.elapsed_ms();
    auto gpu_contiguous_ms   = timer_gpu_contiguous.elapsed_ms();
    auto gpu_sequential_ms   = timer_gpu_sequential.elapsed_ms();

    printf("reduction CPU\n\t%f ms\n", cpu_ms);

    printf("reduction GPU:INTERLEAVED\n\t%f ms (speedup: cpu %.2fx)\n",
        gpu_interleaved_ms, cpu_ms / gpu_interleaved_ms);

    printf("reduction GPU:CONTIGUOUS\n\t%f ms (speedup: cpu %.2fx, interleaved %.2fx)\n",
        gpu_contiguous_ms, cpu_ms / gpu_contiguous_ms, gpu_interleaved_ms / gpu_contiguous_ms);

    printf("reduction GPU:SEQUENTIAL\n\t%f ms (speedup: cpu %.2fx, interleaved %.2fx)\n",
        gpu_sequential_ms, cpu_ms / gpu_sequential_ms, gpu_interleaved_ms / gpu_sequential_ms);

    // ===================================================================================
    // CHECK

    printf("Solution CPU vs INTERLEAVED: %s\n", result_cpu == result_gpu_interleaved ? "CORRECT" : "INCORRECT");
    printf("Solution CPU vs CONTIGUOUS:  %s\n", result_cpu == result_gpu_contiguous  ? "CORRECT" : "INCORRECT");
    printf("Solution CPU vs SEQUENTIAL:  %s\n", result_cpu == result_gpu_sequential  ? "CORRECT" : "INCORRECT");

    // ===================================================================================

    return 0;
}
