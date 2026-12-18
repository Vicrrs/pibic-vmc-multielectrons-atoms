#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VMC do hidrogênio: CPU (Numba, prange) x GPU (Numba CUDA)
=========================================================
O MESMO walker (Metropolis + xorshift64*, igual ao vmc_hidrogenio_gpu.py) é
compilado duas vezes:
  - CPU: @njit(parallel=True), um walker por iteração do prange;
  - GPU: @cuda.jit, um walker por thread.
Com a mesma semente as duas versões fazem as mesmas contas, então a energia tem
que bater (a menos de arredondamento de log/sqrt, que pode mudar uma ou outra
aceitação). Depois medimos o tempo variando o número de walkers.

Rodar:
  python benchmark_cpu_vs_gpu.py                       # tamanhos padrão
  python benchmark_cpu_vs_gpu.py --passos 500 --walkers 1024 65536
  docker compose run --rm benchmark                    # ver README

Saídas em resultados/cpu_vs_gpu/: benchmark.txt e fig_cpu_vs_gpu.png.

Observação: o código usa float64. GPUs GeForce fazem float64 bem mais devagar que
float32 (na RTX 4050, 1/64), então isto é o caso "difícil" para a GPU.
"""
import argparse
import math
import os
import time
import warnings

import numpy as np
import numba
from numba import cuda, njit, prange, uint64

if os.name != "nt" and not os.environ.get("DISPLAY"):
    import matplotlib
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIMULADOR = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
RAPIDO = os.environ.get("VMC_RAPIDO") == "1" or SIMULADOR
U = np.uint64
PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados", "cpu_vs_gpu")

# O gerador depende do estouro módulo 2^64 (só o simulador/NumPy avisa).
warnings.filterwarnings("ignore", "overflow encountered", RuntimeWarning)


# ---------------------------------------------------------------------------
# 1) O walker, escrito uma vez e compilado para cada alvo
# ---------------------------------------------------------------------------
def fabricar(jit):
    """Devolve a função walker(...) compilada com `jit` (njit ou cuda.jit(device=True))."""

    @jit
    def semente_inicial(z):
        z = z + U(0x9E3779B97F4A7C15)
        z = (z ^ (z >> U(30))) * U(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> U(27))) * U(0x94D049BB133111EB)
        return z ^ (z >> U(31))

    @jit
    def aleatorio(estado):
        s = estado[0]
        s ^= s >> U(12)
        s ^= s << U(25)
        s ^= s >> U(27)
        estado[0] = s
        return float((s * U(0x2545F4914F6CDD1D)) >> U(11)) * (1.0 / 9007199254740992.0)

    @jit
    def walker(alpha, passos, aquec, passo, semente, w, estado):
        """Uma cadeia de Metropolis completa; devolve (média de E_L, taxa de aceitação)."""
        estado[0] = semente_inicial(U(semente) + U(w))
        x = 2.0 * aleatorio(estado) - 1.0
        y = 2.0 * aleatorio(estado) - 1.0
        z = 2.0 * aleatorio(estado) - 1.0
        r = math.sqrt(x * x + y * y + z * z)
        soma_E = 0.0
        aceitos = 0
        for p in range(passos):
            xn = x + passo * (2.0 * aleatorio(estado) - 1.0)
            yn = y + passo * (2.0 * aleatorio(estado) - 1.0)
            zn = z + passo * (2.0 * aleatorio(estado) - 1.0)
            rn = math.sqrt(xn * xn + yn * yn + zn * zn)
            u = aleatorio(estado)
            if u > 0.0 and math.log(u) < -2.0 * alpha * (rn - r):
                x, y, z, r = xn, yn, zn, rn
                aceitos += 1
            if p >= aquec:
                soma_E += -0.5 * alpha * alpha + (alpha - 1.0) / r
        return soma_E / (passos - aquec), aceitos / passos

    return walker


walker_cpu = fabricar(njit(cache=False))
walker_gpu = fabricar(cuda.jit(device=True))


@njit(parallel=True)
def vmc_cpu(alpha, passos, aquec, passo, semente, E, ac):
    for w in prange(E.size):
        estado = np.empty(1, dtype=np.uint64)
        E[w], ac[w] = walker_cpu(alpha, passos, aquec, passo, semente, w, estado)


@cuda.jit
def vmc_gpu(alpha, passos, aquec, passo, semente, E, ac):
    w = cuda.grid(1)
    if w < E.size:
        estado = cuda.local.array(1, dtype=uint64)
        E[w], ac[w] = walker_gpu(alpha, passos, aquec, passo, semente, w, estado)


# ---------------------------------------------------------------------------
# 2) Medição
# ---------------------------------------------------------------------------
ALPHA, PASSO, SEMENTE, TPB = 0.9, 1.0, 12345, 128


def rodar_cpu(W, passos, threads):
    numba.set_num_threads(threads)
    E, ac = np.empty(W), np.empty(W)
    t = time.perf_counter()
    vmc_cpu(ALPHA, passos, passos // 10, PASSO, SEMENTE, E, ac)
    return time.perf_counter() - t, E


def rodar_gpu(W, passos):
    tpb = min(TPB, W)
    d_E, d_ac = cuda.device_array(W), cuda.device_array(W)
    cuda.synchronize()
    t = time.perf_counter()
    vmc_gpu[(W + tpb - 1) // tpb, tpb](ALPHA, passos, passos // 10, PASSO, SEMENTE, d_E, d_ac)
    E = d_E.copy_to_host()                 # a cópia sincroniza: o tempo inclui o kernel todo
    return time.perf_counter() - t, E


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--passos", type=int, default=50 if RAPIDO else 1000)
    ap.add_argument("--walkers", type=int, nargs="+",
                    default=[64] if RAPIDO else [2 ** k for k in range(10, 19, 2)])
    ap.add_argument("--max-1thread", type=int, default=2 ** 16,
                    help="maior W rodado com 1 thread de CPU (é o caso mais lento)")
    args = ap.parse_args()

    n_threads = numba.config.NUMBA_NUM_THREADS
    if SIMULADOR:
        gpu_nome = "simulador CUDA (sem GPU: tempos da GPU não significam nada)"
    else:
        gpu_nome = cuda.get_current_device().name
        gpu_nome = gpu_nome.decode() if isinstance(gpu_nome, bytes) else gpu_nome
    linhas = [f"CPU: {n_threads} threads ({os.cpu_count()} núcleos lógicos)",
              f"GPU: {gpu_nome}",
              f"alpha = {ALPHA}, {args.passos} passos por walker, float64", ""]
    for linha in linhas:
        print(linha)

    # aquecimento: compila as duas versões antes de medir
    rodar_cpu(8, 10, n_threads)
    rodar_gpu(8, 10)

    cab = (f"{'walkers':>9} {'CPU 1 thr (s)':>14} {f'CPU {n_threads} thr (s)':>14} "
           f"{'GPU (s)':>10} {'GPU/CPU-N':>10} {'E CPU':>11} {'E GPU':>11} {'|dE|/erro':>9}")
    print(cab)
    linhas.append(cab)
    tab = []
    for W in args.walkers:
        t1 = rodar_cpu(W, args.passos, 1)[0] if W <= args.max_1thread else math.nan
        tN, E_c = rodar_cpu(W, args.passos, n_threads)
        tG, E_g = rodar_gpu(W, args.passos)
        erro = E_c.std(ddof=1) / math.sqrt(W) if W > 1 else math.nan
        dE = abs(E_c.mean() - E_g.mean())
        linha = (f"{W:>9} {t1:>14.4f} {tN:>14.4f} {tG:>10.4f} {tN / tG:>9.1f}x "
                 f"{E_c.mean():>11.6f} {E_g.mean():>11.6f} {dE / erro if erro else 0:>9.2f}")
        print(linha)
        linhas.append(linha)
        tab.append((W, t1, tN, tG))
    numba.set_num_threads(n_threads)

    linhas += ["", f"exato: E(alpha) = alpha^2/2 - alpha = {ALPHA ** 2 / 2 - ALPHA:.6f}",
               "|dE|/erro < 1: CPU e GPU concordam dentro da barra de erro estatística."]
    os.makedirs(PASTA, exist_ok=True)
    with open(os.path.join(PASTA, "benchmark.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")

    W, t1, tN, tG = map(np.array, zip(*tab))
    amostras = W * args.passos
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.loglog(W, amostras / t1, "o-", label="CPU 1 thread")
    a1.loglog(W, amostras / tN, "s-", label=f"CPU {n_threads} threads")
    a1.loglog(W, amostras / tG, "^-", label="GPU")
    a1.set_xlabel("walkers")
    a1.set_ylabel("passos de Metropolis por segundo")
    a1.set_title("Vazão")
    a1.legend()
    a2.semilogx(W, tN / tG, "^-", color="C2")
    a2.axhline(1, color="gray", ls=":")
    a2.set_xlabel("walkers")
    a2.set_ylabel(f"speedup GPU / CPU {n_threads} threads")
    a2.set_title("Speedup")
    fig.suptitle(f"VMC do hidrogênio: CPU x GPU ({gpu_nome})")
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA, "fig_cpu_vs_gpu.png"), dpi=130)
    print(f"\nResultados em {PASTA}")


if __name__ == "__main__":
    main()
