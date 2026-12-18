#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VMC Slater-Jastrow de He até Ne: CPU (Numba, prange) x GPU (Numba CUDA)
=======================================================================
Para cada átomo, roda a MESMA simulação (mesmos parâmetros, mesma semente) na CPU
(vmc_atomos_slater_jastrow_numba.vmc) e na GPU (vmc_atomos_gpu.vmc), variando o
número de walkers. Mede o tempo de parede e confere que as energias batem.

Parâmetros: os otimizados em resultados/atomos/parametros.json (gerado pelo
vmc_atomos_slater_jastrow_numba.py); sem esse arquivo, usa os chutes iniciais.

Rodar:
  python benchmark_atomos_cpu_vs_gpu.py                      # He até Ne
  python benchmark_atomos_cpu_vs_gpu.py He Li --walkers 4096 --sweeps 2000
  docker compose run --rm benchmark python benchmark_atomos_cpu_vs_gpu.py

Saídas em resultados/cpu_vs_gpu/: benchmark_atomos.txt e fig_atomos_cpu_vs_gpu.png.
"""
import argparse
import json
import os
import time

import numpy as np
import numba

import vmc_atomos_slater_jastrow_numba as cpu
import vmc_atomos_gpu as gpu

if os.name != "nt" and not os.environ.get("DISPLAY"):
    import matplotlib
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAPIDO = cpu.RAPIDO or gpu.SIMULADOR
RAIZ = os.path.dirname(os.path.abspath(__file__))
PASTA = os.path.join(RAIZ, "resultados", "cpu_vs_gpu")
ARQ_PARAMS = os.path.join(RAIZ, "resultados", "atomos", "parametros.json")
SEMENTE = 77


def carregar_parametros():
    salvos = {}
    if os.path.exists(ARQ_PARAMS):
        with open(ARQ_PARAMS, encoding="utf-8") as f:
            salvos = json.load(f)
    params = {}
    for nome, at in cpu.ATOMOS.items():
        if nome in salvos:
            params[nome] = salvos[nome]["slater_jastrow"]
        else:
            params[nome] = list(at["zeta0"]) + [0.5]
    return params, bool(salvos)


def cronometrar(f, *args, **kw):
    t = time.perf_counter()
    r = f(*args, **kw)
    return time.perf_counter() - t, r


def main():
    ap = argparse.ArgumentParser(description="VMC dos átomos: CPU x GPU")
    ap.add_argument("atomos", nargs="*", default=["He", "Li"] if RAPIDO else list(cpu.ATOMOS))
    ap.add_argument("--walkers", type=int, nargs="+",
                    default=[8] if RAPIDO else [1024, 4096, 16384])
    ap.add_argument("--sweeps", type=int, default=10 if RAPIDO else 1000)
    ap.add_argument("--aquec", type=int, default=10 if RAPIDO else cpu.AQUEC)
    args = ap.parse_args()
    for nome in args.atomos:
        if nome not in cpu.ATOMOS:
            raise SystemExit(f"Átomo desconhecido: {nome}. Opções: {', '.join(cpu.ATOMOS)}")

    params, otimizados = carregar_parametros()
    n_threads = numba.get_num_threads()
    if gpu.SIMULADOR:
        gpu_nome = "simulador CUDA (sem GPU: tempos da GPU não significam nada)"
    else:
        gpu_nome = gpu.cuda.get_current_device().name
        gpu_nome = gpu_nome.decode() if isinstance(gpu_nome, bytes) else gpu_nome

    linhas = []

    def log(txt=""):
        print(txt, flush=True)
        linhas.append(txt)

    log("VMC Slater-Jastrow: CPU x GPU (mesmos parâmetros, mesma semente)")
    log(f"CPU: {n_threads} threads   GPU: {gpu_nome}")
    log(f"{args.sweeps} sweeps (+{args.aquec} de aquecimento) por walker, float64; parâmetros "
        + ("otimizados (parametros.json)" if otimizados else "iniciais (sem parametros.json)"))

    # compila as duas versões antes de medir
    cpu.rodar("He", params["He"], 1.0, 4, 2, aquec=2)
    gpu.rodar("He", params["He"], 1.0, 4, 2, aquec=2)

    log(f"\n átomo  N   walkers   CPU (s)   GPU (s)   speedup   {'E CPU':>14} {'E GPU':>14}"
        f"  |dE|/erro")
    tab = []
    for nome in args.atomos:
        at = cpu.ATOMOS[nome]
        N = at["nu"] + at["nd"]
        for W in args.walkers:
            kw = dict(semente=SEMENTE, aquec=args.aquec)
            tc, rc = cronometrar(cpu.rodar, nome, params[nome], 1.0, W, args.sweeps, **kw)
            tg, rg = cronometrar(gpu.rodar, nome, params[nome], 1.0, W, args.sweeps, **kw)
            dE = abs(rc.E - rg.E) / rc.erro if rc.erro > 0 else 0.0
            log(f" {nome:5s} {N:2d}  {W:8d}  {tc:8.3f}  {tg:8.3f}  {tc / tg:7.1f}x   "
                f"{rc.E:14.5f} {rg.E:14.5f}  {dE:8.2f}")
            tab.append((nome, N, W, tc, tg))

    log("\n|dE|/erro < 1: CPU e GPU concordam dentro da barra de erro estatística"
        " (0.00 = mesmos números).")
    log("Tempos medidos depois de compilar; o da GPU inclui as cópias CPU <-> GPU.")

    os.makedirs(PASTA, exist_ok=True)
    with open(os.path.join(PASTA, "benchmark_atomos.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    nomes = list(dict.fromkeys(t[0] for t in tab))
    x = np.arange(len(nomes))
    for W in args.walkers:
        sel = [t for t in tab if t[2] == W]
        a1.plot(x, [t[3] / t[4] for t in sel], "o-", label=f"{W} walkers")
    a1.axhline(1, color="gray", ls=":")
    a1.set_xticks(x, nomes)
    a1.set_ylabel(f"speedup GPU / CPU ({n_threads} threads)")
    a1.set_title("Speedup por átomo")
    a1.legend()
    W = args.walkers[-1]
    sel = [t for t in tab if t[2] == W]
    passos = W * (args.sweeps + args.aquec)
    a2.semilogy(x, [1e9 * t[3] / passos for t in sel], "s-", label=f"CPU ({n_threads} threads)")
    a2.semilogy(x, [1e9 * t[4] / passos for t in sel], "^-", label="GPU")
    a2.set_xticks(x, nomes)
    a2.set_ylabel("ns de parede por sweep de um walker")
    a2.set_title(f"Custo por amostra ({W} walkers)")
    a2.legend()
    fig.suptitle(f"VMC Slater-Jastrow: CPU x GPU ({gpu_nome})")
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA, "fig_atomos_cpu_vs_gpu.png"), dpi=130)
    log(f"\nResultados em {PASTA}")


if __name__ == "__main__":
    main()
