#ifndef READ_WRITE_MATRIX_HPP
#define READ_WRITE_MATRIX_HPP

#include <vector>
#include <string>

int read_size_file(const char* folder, int* N, int* block_size);

std::vector<std::vector<uint64_t>> read_matrix(const char* filename, int &height, int &width, int block_size);

void write_matrix(const char* filename, const std::vector<std::vector<uint64_t>>& matrix, int height, int width, int block_size);

#endif 
