FROM ubuntu:24.04 AS compiler
RUN apt-get update && apt-get install -y --no-install-recommends \
    make gfortran-13 gcc-13-offload-nvptx && rm -rf /var/lib/apt/lists/*
FROM compiler
WORKDIR /vmc
COPY Makefile carbono.F90 benchmark.F90 walker.inc ./
RUN make FC=gfortran-13 cpu gpu bench_cpu bench_gpu
CMD ["./cpu"]
