#ifdef __cplusplus
extern "C" {
#endif

void cuda_matrix_multiply(const uint64_t *A, const uint64_t *B, uint64_t *C, int A_rows, int A_cols, int B_cols);

#ifdef __cplusplus
}
#endif
