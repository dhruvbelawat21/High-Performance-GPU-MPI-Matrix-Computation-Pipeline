#include <cstdint>
#include <iostream>
#include <vector>
#include <string>
#include <dirent.h>
#include <mpi.h>
#include <algorithm>
#include <omp.h>
#include "read_write_matrix.h"
#include "openmp_multiply.h"
#include "cuda_multiply.h"

void multiply_matrices(
    const std::vector<uint64_t>& flatA,
    const std::vector<uint64_t>& flatB,
    std::vector<uint64_t>& flatC,
    int heightA,
    int widthA,
    int widthB,
    int block_size,
    int rank)
{
    if (rank == 0) {
        // Use CUDA for rank 0 (master process)
        cuda_matrix_multiply(flatA.data(), flatB.data(), flatC.data(), heightA, widthA, widthB);
    } else {
        // Use OpenMP for all other ranks (worker processes)
        // int thread_count = std::min(omp_get_max_threads(), 
        //                            std::max(1, (heightA * widthB) / 10000));
        // omp_set_num_threads(thread_count);
        // openmp_matrix_multiply(flatA.data(), flatB.data(), flatC.data(), heightA, widthA, widthB);
        cuda_matrix_multiply(flatA.data(), flatB.data(), flatC.data(), heightA, widthA, widthB);
    }
}

int main(int argc, char** argv) {
    
    MPI_Init(&argc, &argv);
    
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    double start_time = MPI_Wtime();

    if (argc < 2) {
        if (rank == 0)
            std::cerr << "Usage: " << argv[0] << " <input_folder>" << std::endl;
        MPI_Finalize();
        return 1;
    }

    const std::string folder = argv[1];
    int N, block_size;

    if (read_size_file(folder.c_str(), &N, &block_size) != 0) {
        if (rank == 0)
            std::cerr << "Failed to read size file from folder: " << folder << std::endl;
        MPI_Finalize();
        return 1;
    }

    if (rank == 0) {
        
        std::vector<std::string> filenames;
        filenames.reserve(N);
        DIR* dir = opendir(folder.c_str());
        if (!dir) {
            perror("Failed to open directory");
            MPI_Finalize();
            return 1;
        }

        struct dirent* entry;
        while ((entry = readdir(dir)) != NULL) {
            if (strncmp(entry->d_name, "matrix", 6) == 0 && strcmp(entry->d_name, "matrix_result") != 0) {
                filenames.push_back(entry->d_name);
            }
        }
        closedir(dir);

        if (filenames.size() < static_cast<size_t>(N)) {
            std::cerr << "Expected " << N << " matrices, but found only " << filenames.size()
                      << " in folder " << folder << std::endl;
            MPI_Finalize();
            return 1;
        }

        std::sort(filenames.begin(), filenames.end());
        
        
        constexpr size_t MAX_DIM = 10000;
        std::vector<uint64_t> buffer_result(MAX_DIM * MAX_DIM);
        std::vector<uint64_t> buffer_temp(MAX_DIM * MAX_DIM);
        
        std::vector<int> active_workers;
        active_workers.reserve(size - 1);
        
        int next_proc = 1;
        int idx = 0;

        
        while (idx + 1 < N && next_proc < size) {
            std::string path1 = folder + "/" + filenames[idx];
            std::string path2 = folder + "/" + filenames[idx + 1];

            int h1, w1, h2, w2;
            auto A = read_matrix(path1.c_str(), h1, w1, block_size);
            auto B = read_matrix(path2.c_str(), h2, w2, block_size);

            if (w1 != h2) {
                std::cerr << "Dimension mismatch between " << filenames[idx]
                          << " and " << filenames[idx + 1] << std::endl;
                MPI_Abort(MPI_COMM_WORLD, 1);
            }

            std::vector<uint64_t> flatA(static_cast<size_t>(h1) * w1);
            std::vector<uint64_t> flatB(static_cast<size_t>(w1) * w2);
            
            #pragma omp parallel for collapse(2)
            for (int i = 0; i < h1; ++i)
                for (int j = 0; j < w1; ++j)
                    flatA[static_cast<size_t>(i) * w1 + j] = A[i][j];
            
            #pragma omp parallel for collapse(2)
            for (int i = 0; i < w1; ++i)
                for (int j = 0; j < w2; ++j)
                    flatB[static_cast<size_t>(i) * w2 + j] = B[i][j];

            int dims[3] = {h1, w1, w2};
            
            MPI_Send(dims, 3, MPI_INT, next_proc, 0, MPI_COMM_WORLD);
            MPI_Send(flatA.data(), h1 * w1, MPI_UINT64_T, next_proc, 0, MPI_COMM_WORLD);
            MPI_Send(flatB.data(), w1 * w2, MPI_UINT64_T, next_proc, 0, MPI_COMM_WORLD);

            active_workers.push_back(next_proc);
            ++next_proc;
            idx += 2;
        }

        std::vector<uint64_t> worker_result;
        int w_result_height = 0, w_result_width = 0;
        bool has_worker_result = false;

        
        while (!active_workers.empty()) {
            for (auto it = active_workers.begin(); it != active_workers.end();) {
                int proc = *it;
                int h, w;
                MPI_Status status;
                
                
                MPI_Recv(&h, 1, MPI_INT, proc, 0, MPI_COMM_WORLD, &status);
                MPI_Recv(&w, 1, MPI_INT, proc, 0, MPI_COMM_WORLD, &status);

                if (buffer_temp.size() < static_cast<size_t>(h) * w) {
                    buffer_temp.resize(static_cast<size_t>(h) * w);
                }
                
                MPI_Recv(buffer_temp.data(), h * w, MPI_UINT64_T, proc, 0, MPI_COMM_WORLD, &status);

                if (!has_worker_result) {
                    if (buffer_result.size() < buffer_temp.size()) {
                        buffer_result.resize(buffer_temp.size());
                    }
                    std::copy(buffer_temp.begin(), buffer_temp.begin() + (h * w), buffer_result.begin());
                    w_result_height = h;
                    w_result_width = w;
                    has_worker_result = true;
                } else {
                    std::vector<uint64_t> multiply_result(static_cast<size_t>(w_result_height) * w);
                    
                    multiply_matrices(buffer_result, 
                                     buffer_temp, 
                                     multiply_result,
                                     w_result_height, 
                                     w_result_width, 
                                     w, 
                                     block_size,
                                     rank); 
                    buffer_result.swap(multiply_result);
                    w_result_width = w;
                }

                
                if (idx + 1 < N) {
                    std::string path1 = folder + "/" + filenames[idx];
                    std::string path2 = folder + "/" + filenames[idx + 1];

                    int h1, w1, h2, w2;
                    auto A = read_matrix(path1.c_str(), h1, w1, block_size);
                    auto B = read_matrix(path2.c_str(), h2, w2, block_size);

                    if (w1 != h2) {
                        std::cerr << "Dimension mismatch between " << filenames[idx]
                                  << " and " << filenames[idx + 1] << std::endl;
                        MPI_Abort(MPI_COMM_WORLD, 1);
                    }

                    std::vector<uint64_t> flatA(static_cast<size_t>(h1) * w1);
                    std::vector<uint64_t> flatB(static_cast<size_t>(w1) * w2);
                    
                    #pragma omp parallel for collapse(2)
                    for (int i = 0; i < h1; ++i)
                        for (int j = 0; j < w1; ++j)
                            flatA[static_cast<size_t>(i) * w1 + j] = A[i][j];
                    
                    #pragma omp parallel for collapse(2)
                    for (int i = 0; i < w1; ++i)
                        for (int j = 0; j < w2; ++j)
                            flatB[static_cast<size_t>(i) * w2 + j] = B[i][j];

                    int dims[3] = {h1, w1, w2};
                    
                    MPI_Send(dims, 3, MPI_INT, proc, 0, MPI_COMM_WORLD);
                    MPI_Send(flatA.data(), h1 * w1, MPI_UINT64_T, proc, 0, MPI_COMM_WORLD);
                    MPI_Send(flatB.data(), w1 * w2, MPI_UINT64_T, proc, 0, MPI_COMM_WORLD);

                    idx += 2;
                    ++it;
                } else {
                    int idle = -1;
                    MPI_Send(&idle, 1, MPI_INT, proc, 0, MPI_COMM_WORLD);
                    it = active_workers.erase(it);
                }
            }
        }

        int height = w_result_height;
        int width = w_result_width;

        
        for (; idx < N; ++idx) {
            std::string path = folder + "/" + filenames[idx];
            int h, w;
            auto next = read_matrix(path.c_str(), h, w, block_size);

            if (width != h) {
                std::cerr << "Dimension mismatch while multiplying unassigned matrix: "
                          << path << std::endl;
                MPI_Abort(MPI_COMM_WORLD, 1);
            }

            std::vector<uint64_t> flat_next(static_cast<size_t>(h) * w);
            
            #pragma omp parallel for collapse(2)
            for (int i = 0; i < h; ++i)
                for (int j = 0; j < w; ++j)
                    flat_next[static_cast<size_t>(i) * w + j] = next[i][j];

            std::vector<uint64_t> temp_result(static_cast<size_t>(height) * w);
            
            multiply_matrices(buffer_result, flat_next, temp_result, height, width, w, block_size, rank);
            buffer_result.swap(temp_result);
            width = w;
        }

        
        std::vector<std::vector<uint64_t>> result_2d(
            static_cast<size_t>(height), std::vector<uint64_t>(width));
        
        #pragma omp parallel for collapse(2)
        for (int i = 0; i < height; ++i)
            for (int j = 0; j < width; ++j)
                result_2d[i][j] = buffer_result[static_cast<size_t>(i) * width + j];

        write_matrix("matrix", result_2d, height, width, block_size);

    } else {
        
        std::vector<uint64_t> flatA, flatB, flatC;
        constexpr size_t INITIAL_BUFFER_SIZE = 1000 * 1000;
        flatA.reserve(INITIAL_BUFFER_SIZE);
        flatB.reserve(INITIAL_BUFFER_SIZE);  
        flatC.reserve(INITIAL_BUFFER_SIZE);
        
        while (true) {
            int dims[3];
            MPI_Status status;
            MPI_Recv(dims, 3, MPI_INT, 0, 0, MPI_COMM_WORLD, &status);
            
            int h1 = dims[0];
            if (h1 == -1) {
                break;
            }
            
            int w1 = dims[1], w2 = dims[2];
            if (h1 <= 0 || w1 <= 0 || w2 <= 0) {
                std::cerr << "Invalid dimensions received in worker " << rank
                          << ": h1=" << h1 << ", w1=" << w1 << ", w2=" << w2 << std::endl;
                MPI_Abort(MPI_COMM_WORLD, 1);
            }

            size_t sizeA = static_cast<size_t>(h1) * w1;
            size_t sizeB = static_cast<size_t>(w1) * w2;
            size_t sizeC = static_cast<size_t>(h1) * w2;
            
            if (flatA.size() < sizeA) flatA.resize(sizeA);
            if (flatB.size() < sizeB) flatB.resize(sizeB);
            if (flatC.size() < sizeC) flatC.resize(sizeC);

            MPI_Recv(flatA.data(), h1 * w1, MPI_UINT64_T, 0, 0, MPI_COMM_WORLD, &status);
            MPI_Recv(flatB.data(), w1 * w2, MPI_UINT64_T, 0, 0, MPI_COMM_WORLD, &status);

            multiply_matrices(flatA, flatB, flatC, h1, w1, w2, block_size, rank);

            MPI_Send(&h1, 1, MPI_INT, 0, 0, MPI_COMM_WORLD);
            MPI_Send(&w2, 1, MPI_INT, 0, 0, MPI_COMM_WORLD);
            MPI_Send(flatC.data(), h1 * w2, MPI_UINT64_T, 0, 0, MPI_COMM_WORLD);
        }
    }

    double end_time = MPI_Wtime();
    if (rank == 0) {
        std::cout << "Time elapsed: " << (end_time - start_time) * 1000 << " milliseconds" << std::endl;
    }

    MPI_Finalize();
    return 0;
}