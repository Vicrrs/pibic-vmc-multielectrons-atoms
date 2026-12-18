# VMC: execução em CPU (Numba) e GPU (Numba CUDA) na mesma imagem.
# O driver NVIDIA vem do host (NVIDIA Container Toolkit); o toolkit CUDA 13 vem
# pelas wheels do numba-cuda[cu13], então não precisa de imagem nvidia/cuda.
FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore \
    NUMBA_ENABLE_CUDASIM=0 \
    NUMBA_CACHE_DIR=/tmp/numba \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app
COPY docker/requirements-gpu.txt .
RUN pip install -r requirements-gpu.txt

COPY . .
CMD ["python", "benchmark_cpu_vs_gpu.py"]
