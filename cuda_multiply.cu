#include <cuda_runtime.h>
#include <iostream>
#include <climits>
#include "cuda_multiply.h"

__global__ void cuda_matrix_multiply_kernel(const uint64_t* A, const uint64_t* B, uint64_t* C,
                                            int heightA, int widthA, int widthB) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < heightA && col < widthB) {
        uint64_t sum = 0;
        for (int k = 0; k < widthA; k++) {
            uint64_t product = (A[row * widthA + k] * B[k * widthB + col]) % LLONG_MAX;
            sum = (sum + product) % LLONG_MAX;
        }
        C[row * widthB + col] = sum % LLONG_MAX;
    }
}

extern "C"
void cuda_matrix_multiply(const uint64_t* A, const uint64_t* B, uint64_t* C,
                          int heightA, int widthA, int widthB) {
    uint64_t* d_A;
    uint64_t* d_B;
    uint64_t* d_C;
    uint64_t *h_A_pinned, *h_B_pinned, *h_C_pinned;

    size_t sizeA = heightA * widthA * sizeof(uint64_t);
    size_t sizeB = widthA * widthB * sizeof(uint64_t);
    size_t sizeC = heightA * widthB * sizeof(uint64_t);

    cudaHostAlloc(&h_A_pinned, sizeA, cudaHostAllocDefault);
    cudaHostAlloc(&h_B_pinned, sizeB, cudaHostAllocDefault);
    cudaHostAlloc(&h_C_pinned, sizeC, cudaHostAllocDefault);

    memcpy(h_A_pinned, A, sizeA);
    memcpy(h_B_pinned, B, sizeB);

    cudaMalloc(&d_A, sizeA);
    cudaMalloc(&d_B, sizeB);
    cudaMalloc(&d_C, sizeC);

    cudaStream_t stream1, stream2;
    cudaStreamCreate(&stream1);
    cudaStreamCreate(&stream2);

    cudaMemcpyAsync(d_A, h_A_pinned, sizeA, cudaMemcpyHostToDevice, stream1);
    cudaMemcpyAsync(d_B, h_B_pinned, sizeB, cudaMemcpyHostToDevice, stream2);

    dim3 blockDim(16, 16);
    dim3 gridDim((widthB + blockDim.x - 1) / blockDim.x,
                 (heightA + blockDim.y - 1) / blockDim.y);

    cuda_matrix_multiply_kernel<<<gridDim, blockDim, 0, stream1>>>(d_A, d_B, d_C, heightA, widthA, widthB);

    cudaMemcpyAsync(h_C_pinned, d_C, sizeC, cudaMemcpyDeviceToHost, stream1);

    cudaStreamSynchronize(stream1);
    cudaStreamSynchronize(stream2);

    memcpy(C, h_C_pinned, sizeC);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaFreeHost(h_A_pinned);
    cudaFreeHost(h_B_pinned);
    cudaFreeHost(h_C_pinned);
    cudaStreamDestroy(stream1);
    cudaStreamDestroy(stream2);
}