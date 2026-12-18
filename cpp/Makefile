NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_89
FLAGS = -std=c++17 -O3

all: cpu gpu

cpu: benchmark.cpp walker.cuh
	$(CXX) $(FLAGS) -Wall -Wextra -ffp-contract=off -fopenmp $< -o $@

gpu: benchmark.cpp walker.cuh
	$(NVCC) $(FLAGS) -arch=$(ARCH) --fmad=false -x cu $< -o $@
