#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>

#define WARP_SIZE 32
#define SHARED_MEM_SIZE 1024  // 1KB shared memory per block
#define NUM_ITERATIONS 1000
#define NUM_RUNS 10

// Kernel with intentional bank conflicts (all threads access bank 0)
__global__ void kernel_with_bank_conflicts(float* global_data, int num_elements) {
    __shared__ float shared_mem[SHARED_MEM_SIZE];
    
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int global_idx = bid * blockDim.x + tid;
    
    // Initialize shared memory
    if (tid < SHARED_MEM_SIZE) {
        shared_mem[tid] = global_data[global_idx % num_elements];
    }
    __syncthreads();
    
    float result = 0.0f;
    
    // Create severe bank conflicts - all threads in warp access same bank
    // Each thread accesses element (tid % 32) * 32, which maps to the same bank
    for (int i = 0; i < NUM_ITERATIONS; i++) {
        int conflict_idx = (tid % WARP_SIZE) * WARP_SIZE;  // All threads access bank 0
        if (conflict_idx < SHARED_MEM_SIZE) {
            result += shared_mem[conflict_idx];
            shared_mem[conflict_idx] = result * 1.1f;
        }
        __syncthreads();
    }
    
    // Write result back to global memory
    if (global_idx < num_elements) {
        global_data[global_idx] = result;
    }
}

// Kernel without bank conflicts (optimized access pattern)
__global__ void kernel_without_bank_conflicts(float* global_data, int num_elements) {
    __shared__ float shared_mem[SHARED_MEM_SIZE];
    
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int global_idx = bid * blockDim.x + tid;
    
    // Initialize shared memory
    if (tid < SHARED_MEM_SIZE) {
        shared_mem[tid] = global_data[global_idx % num_elements];
    }
    __syncthreads();
    
    float result = 0.0f;
    
    // Avoid bank conflicts - each thread accesses consecutive elements
    // This maps to different banks (32 banks, so tid maps to bank tid % 32)
    for (int i = 0; i < NUM_ITERATIONS; i++) {
        int no_conflict_idx = tid;  // Each thread accesses different bank
        if (no_conflict_idx < SHARED_MEM_SIZE) {
            result += shared_mem[no_conflict_idx];
            shared_mem[no_conflict_idx] = result * 1.1f;
        }
        __syncthreads();
    }
    
    // Write result back to global memory
    if (global_idx < num_elements) {
        global_data[global_idx] = result;
    }
}

// Kernel with partial bank conflicts (some threads conflict)
__global__ void kernel_with_partial_bank_conflicts(float* global_data, int num_elements) {
    __shared__ float shared_mem[SHARED_MEM_SIZE];
    
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int global_idx = bid * blockDim.x + tid;
    
    // Initialize shared memory
    if (tid < SHARED_MEM_SIZE) {
        shared_mem[tid] = global_data[global_idx % num_elements];
    }
    __syncthreads();
    
    float result = 0.0f;
    
    // Create partial bank conflicts - stride of 2
    // Half the threads will have conflicts
    for (int i = 0; i < NUM_ITERATIONS; i++) {
        int stride_idx = (tid * 2) % SHARED_MEM_SIZE;
        result += shared_mem[stride_idx];
        shared_mem[stride_idx] = result * 1.1f;
        __syncthreads();
    }
    
    // Write result back to global memory
    if (global_idx < num_elements) {
        global_data[global_idx] = result;
    }
}

void checkCudaError(cudaError_t error, const char* message) {
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s - %s\n", message, cudaGetErrorString(error));
        exit(1);
    }
}

double benchmarkKernel(void (*kernel)(float*, int), float* d_data, int num_elements, 
                       int num_blocks, int threads_per_block, const char* kernel_name) {
    cudaEvent_t start, stop;
    checkCudaError(cudaEventCreate(&start), "Creating start event");
    checkCudaError(cudaEventCreate(&stop), "Creating stop event");
    
    double total_time = 0.0;
    
    for (int run = 0; run < NUM_RUNS; run++) {
        checkCudaError(cudaEventRecord(start), "Recording start event");
        
        // Launch kernel
        kernel<<<num_blocks, threads_per_block>>>(d_data, num_elements);
        
        checkCudaError(cudaEventRecord(stop), "Recording stop event");
        checkCudaError(cudaEventSynchronize(stop), "Synchronizing stop event");
        
        float milliseconds = 0;
        checkCudaError(cudaEventElapsedTime(&milliseconds, start, stop), "Getting elapsed time");
        total_time += milliseconds;
        
        // Reset data for next run
        checkCudaError(cudaMemset(d_data, 0, num_elements * sizeof(float)), "Resetting device data");
    }
    
    double avg_time = total_time / NUM_RUNS;
    printf("%s: %.6f ms (average over %d runs)\n", kernel_name, avg_time, NUM_RUNS);
    
    checkCudaError(cudaEventDestroy(start), "Destroying start event");
    checkCudaError(cudaEventDestroy(stop), "Destroying stop event");
    
    return avg_time;
}

int main() {
    // Print GPU information
    cudaDeviceProp prop;
    checkCudaError(cudaGetDeviceProperties(&prop, 0), "Getting device properties");
    printf("GPU: %s\n", prop.name);
    printf("Shared Memory per Block: %zu KB\n", prop.sharedMemPerBlock / 1024);
    printf("Number of Banks: 32 (standard for modern GPUs)\n");
    printf("Bank Width: 4 bytes\n\n");
    
    // Setup parameters
    int threads_per_block = 256;
    int num_blocks = 64;
    int num_elements = num_blocks * threads_per_block;
    
    printf("Benchmark Configuration:\n");
    printf("- Threads per block: %d\n", threads_per_block);
    printf("- Number of blocks: %d\n", num_blocks);
    printf("- Total threads: %d\n", num_elements);
    printf("- Iterations per kernel: %d\n", NUM_ITERATIONS);
    printf("- Runs per measurement: %d\n\n", NUM_RUNS);
    
    // Allocate device memory
    float* d_data;
    checkCudaError(cudaMalloc(&d_data, num_elements * sizeof(float)), "Allocating device memory");
    
    // Initialize device memory
    checkCudaError(cudaMemset(d_data, 0, num_elements * sizeof(float)), "Initializing device memory");
    
    printf("=== SHARED MEMORY BANK CONFLICT BENCHMARK ===\n\n");
    
    // Benchmark kernel without bank conflicts
    double time_no_conflicts = benchmarkKernel(
        (void(*)(float*, int))kernel_without_bank_conflicts,
        d_data, num_elements, num_blocks, threads_per_block,
        "Kernel WITHOUT bank conflicts (consecutive access)"
    );
    
    // Benchmark kernel with partial bank conflicts
    double time_partial_conflicts = benchmarkKernel(
        (void(*)(float*, int))kernel_with_partial_bank_conflicts,
        d_data, num_elements, num_blocks, threads_per_block,
        "Kernel with PARTIAL bank conflicts (stride-2 access)"
    );
    
    // Benchmark kernel with severe bank conflicts
    double time_with_conflicts = benchmarkKernel(
        (void(*)(float*, int))kernel_with_bank_conflicts,
        d_data, num_elements, num_blocks, threads_per_block,
        "Kernel WITH severe bank conflicts (all access bank 0)"
    );
    
    // Calculate performance impact
    printf("\n=== PERFORMANCE ANALYSIS ===\n");
    double slowdown_partial = (time_partial_conflicts / time_no_conflicts) * 100.0 - 100.0;
    double slowdown_severe = (time_with_conflicts / time_no_conflicts) * 100.0 - 100.0;
    
    printf("Performance impact of bank conflicts:\n");
    printf("- Partial conflicts: %.2f%% slower\n", slowdown_partial);
    printf("- Severe conflicts: %.2f%% slower\n", slowdown_severe);
    printf("- Severe vs Partial: %.2fx slower\n", time_with_conflicts / time_partial_conflicts);
    
    if (slowdown_severe > 20.0) {
        printf("\n✓ SIGNIFICANT IMPACT: Bank conflicts cause >20%% performance degradation\n");
        printf("  This demonstrates the importance of modeling shared memory bank conflicts\n");
        printf("  in GPU performance simulators like PPT-GPU.\n");
    } else if (slowdown_severe > 5.0) {
        printf("\n⚠ MODERATE IMPACT: Bank conflicts cause %.1f%% performance degradation\n", slowdown_severe);
        printf("  This suggests bank conflict modeling may be beneficial for accuracy.\n");
    } else {
        printf("\n• MINIMAL IMPACT: Bank conflicts cause <5%% performance degradation\n");
        printf("  The reviewer's concern may have merit for this specific GPU/workload.\n");
    }
    
    // Additional analysis
    printf("\n=== DETAILED METRICS ===\n");
    printf("Absolute execution times:\n");
    printf("- No conflicts:     %.6f ms\n", time_no_conflicts);
    printf("- Partial conflicts: %.6f ms\n", time_partial_conflicts);
    printf("- Severe conflicts:  %.6f ms\n", time_with_conflicts);
    
    printf("\nThroughput (operations/second):\n");
    double ops_per_kernel = (double)num_elements * NUM_ITERATIONS;
    printf("- No conflicts:     %.0f ops/sec\n", ops_per_kernel / (time_no_conflicts / 1000.0));
    printf("- Partial conflicts: %.0f ops/sec\n", ops_per_kernel / (time_partial_conflicts / 1000.0));
    printf("- Severe conflicts:  %.0f ops/sec\n", ops_per_kernel / (time_with_conflicts / 1000.0));
    
    // Cleanup
    checkCudaError(cudaFree(d_data), "Freeing device memory");
    
    return 0;
}
