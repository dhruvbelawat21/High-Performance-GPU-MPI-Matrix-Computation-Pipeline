#ifndef OPENMP_MULTIPLY_HPP
#define OPENMP_MULTIPLY_HPP

// void openmp_matrix_multiply(const uint64_t* A, const uint64_t* B, uint64_t* C, int heightA, int widthA, int widthB);
void openmp_matrix_multiply(const uint64_t* A,
    const uint64_t* B,
    uint64_t*       C,
    int             heightA,
    int             widthA,
    int             widthB);
#endif 
