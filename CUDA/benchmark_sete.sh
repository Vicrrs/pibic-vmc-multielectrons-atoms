#!/usr/bin/env bash
# Execute na raiz após compilar os binários e construir as imagens Docker.
set -eu
p=resultados/sete
OMP_NUM_THREADS=12 cpp/cpu < "$p/entrada.txt" > "$p/cpp_cpu.csv"
cpp/gpu < "$p/entrada.txt" > "$p/cpp_gpu.csv"
CUDA/benchmark < "$p/entrada.txt" > "$p/cuda.csv"
docker run --rm -i -e OMP_NUM_THREADS=12 vmc-fortran ./bench_cpu < "$p/entrada.txt" > "$p/ft_cpu.csv"
docker run --rm -i --gpus all vmc-fortran ./bench_gpu < "$p/entrada.txt" > "$p/ft_gpu.csv"
docker run --rm --gpus all -e NUMBA_NUM_THREADS=12 -v "$PWD:/app:ro" vmc-multielectron-atoms:gpu python benchmark_seis.py python > "$p/python.csv"
