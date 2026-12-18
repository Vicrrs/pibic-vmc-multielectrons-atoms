NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_89

carbono: carbono.cu ../cpp/walker.cuh
	$(NVCC) -std=c++17 -O3 --fmad=false -arch=$(ARCH) -Xptxas=-v $< -o $@

carbono_full: carbono.cu ../cpp/walker.cuh
	$(NVCC) -std=c++17 -O3 --fmad=false -arch=$(ARCH) -Xptxas=-v -DFULL_OCCUPANCY $< -o $@

benchmark: ../cpp/benchmark.cpp ../cpp/walker.cuh reducao.cuh
	$(NVCC) -std=c++17 -O3 --fmad=false -arch=$(ARCH) -DCUDA_REDUCE -x cu $< -o $@
