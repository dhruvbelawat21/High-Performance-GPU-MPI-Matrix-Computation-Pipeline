MPICXX = mpicxx
CUDACXX = nvcc
CXX_FLAGS = -O3 -std=c++11 -fopenmp
CUDA_FLAGS = -O3 -std=c++11 -arch=sm_35 -Xcompiler -fopenmp

DEPS = read_write_matrix.h openmp_multiply.h cuda_multiply.h
CPU_SRC = main.cpp read_write_matrix.cpp openmp_multiply.cpp
GPU_SRC = cuda_multiply.cu
EXEC = a4

CPU_OBJS = $(CPU_SRC:%.cpp=%.o)
GPU_OBJS = $(GPU_SRC:%.cu=%.o)
OBJS = $(CPU_OBJS) $(GPU_OBJS)

all: $(EXEC)

$(EXEC): $(OBJS)
	$(MPICXX) $(CXX_FLAGS) -o $@ $^ -L/usr/local/cuda/lib64 -lcudart

%.o: %.cpp $(DEPS)
	$(MPICXX) $(CXX_FLAGS) -c $< -o $@

%.o: %.cu $(DEPS)
	$(CUDACXX) $(CUDA_FLAGS) -c $< -o $@

clean:
	rm -f *.o $(EXEC)

.PHONY: all clean
