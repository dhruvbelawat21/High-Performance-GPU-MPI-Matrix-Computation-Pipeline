#include <cstdint>       
#include <iostream>     
#include <omp.h>        
#include <limits>       
#include <vector>       
#include <algorithm>    
#include <cstddef>      

void transpose(const uint64_t* B, uint64_t* B_T, int heightB, int widthB) {
    for (int i = 0; i < heightB; ++i) {
        for (int j = 0; j < widthB; ++j) {
            B_T[(size_t)j * heightB + i] = B[(size_t)i * widthB + j];
        }
    }
}


void openmp_matrix_multiply(const uint64_t* A,
    const uint64_t* B,
    uint64_t*       C,
    int             heightA,
    int             widthA,
    int             widthB) {

omp_set_num_threads(omp_get_max_threads());


std::vector<uint64_t> B_T(static_cast<size_t>(widthA) * widthB);
transpose(B, B_T.data(), widthA, widthB);

const int TILE_SIZE = 64;  


#pragma omp parallel for collapse(2)
for (int ii = 0; ii < heightA; ii += TILE_SIZE) {
for (int jj = 0; jj < widthB; jj += TILE_SIZE) {
int i_max = std::min(ii + TILE_SIZE, heightA);
int j_max = std::min(jj + TILE_SIZE, widthB);
for (int i = ii; i < i_max; i++) {
for (int j = jj; j < j_max; j++) {
uint64_t sum = 0;
#pragma omp simd reduction(+:sum)
for (int k = 0; k < widthA; k++) {

__uint128_t product = (__uint128_t)A[static_cast<size_t>(i) * widthA + k] 
                    * B_T[static_cast<size_t>(j) * widthA + k];

sum += (uint64_t)product;
}
C[static_cast<size_t>(i) * widthB + j] = sum;
}
}
}
}
}

