#include <iostream>
#include <fstream>
#include <vector>
#include <climits> 
#include "read_write_matrix.h"

int read_size_file(const char* folder, int* N, int* block_size) {
    std::string path = std::string(folder) + "/size";
    std::ifstream file(path);

    if (!file) {
        perror("Failed to open size file");
        return -1;
    }

    if (!(file >> *N >> *block_size)) {
        perror("Invalid format in size file");
        return -1;
    }

    file.close();
    return 0;
}


std::vector<std::vector<uint64_t>> read_matrix(const char* filename, int &height, int &width, int block_size) {
    std::ifstream file(filename);
    if (!file) {
        perror("File opening failed");
        return {};
    }

    if (!(file >> height >> width)) {
        perror("Error reading matrix dimensions");
        return {};
    }

    int num_blocks;
    if (!(file >> num_blocks)) {
        perror("Error reading number of blocks");
        return {};
    }

    std::vector<std::vector<uint64_t>> matrix(height, std::vector<uint64_t>(width, 0));

    std::vector<int> block_rows(num_blocks);
    std::vector<int> block_cols(num_blocks);

    for (int b = 0; b < num_blocks; b++) {
        if (!(file >> block_rows[b] >> block_cols[b])) {
            perror("Error reading block positions");
            return {};
        }
        int start_row = block_rows[b];
        int start_col = block_cols[b];

        for (int i = 0; i < block_size; i++) {
            for (int j = 0; j < block_size; j++) {
                uint64_t val;
                if (!(file >> val)) {
                    perror("Error reading matrix block values");
                    return {};
                }
                val %= LLONG_MAX;
                int row = start_row + i;
                int col = start_col + j;
                if (row < height && col < width) {
                    matrix[row][col] = val;
                }
                // else: safely discard values that go out-of-bounds
            }
        }

    }

    file.close();
    return matrix;
}

void write_matrix(const char* filename, const std::vector<std::vector<uint64_t>>& matrix, int height, int width, int block_size) {
    std::ofstream file(filename);
    if (!file) {
        std::cout<<"problem here "<<std::endl;
        perror("File opening failed");
        return;
    }

    file << height << " " << width << std::endl;

    int block_count = 0;

    for (int i = 0; i < height; i += block_size) {
        for (int j = 0; j < width; j += block_size) {
            bool nonzero = false;
            for (int bi = 0; bi < block_size && (i + bi) < height; bi++) {
                for (int bj = 0; bj < block_size && (j + bj) < width; bj++) {
                    if (matrix[i + bi][j + bj] % LLONG_MAX != 0) {
                        nonzero = true;
                        break;
                    }
                }
                if (nonzero) break;
            }
            if (nonzero) block_count++;
        }
    }

    file << block_count << std::endl;

    for (int i = 0; i < height; i += block_size) {
        for (int j = 0; j < width; j += block_size) {
            bool nonzero = false;
            for (int bi = 0; bi < block_size && (i + bi) < height; bi++) {
                for (int bj = 0; bj < block_size && (j + bj) < width; bj++) {
                    if (matrix[i + bi][j + bj] % LLONG_MAX != 0) {
                        nonzero = true;
                        break;
                    }
                }
                if (nonzero) break;
            }

            if (nonzero) {
                file << i << " " << j << std::endl;
                for (int bi = 0; bi < block_size; bi++) {
                    for (int bj = 0; bj < block_size; bj++) {
                        if(((i + bi) < height)&&((j + bj) < width)){
                        file << (matrix[i + bi][j + bj] % LLONG_MAX) << " ";
                        }
                        else{
                            file << 0 << " ";
                        }

                        // std::cout<<(matrix[i + bi][j + bj] % LLONG_MAX)<<std::endl;
                    }
                    file << std::endl;
                }
            }
        }
    }
    // std::cout<<"written output to file"<<std::endl;
    file.close();
}
