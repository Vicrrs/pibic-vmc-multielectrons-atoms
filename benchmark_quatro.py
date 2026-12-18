"""Benchmark de produção He–Ne. Execute a partir da raiz do repositório."""
import csv
import json
import sys
import time
from pathlib import Path

PASTA = Path("resultados/velocidade")
PARAMS = json.loads(Path("resultados/atomos/parametros.json").read_text())
W, SWEEPS, BURN, SEED, REP = 4096, 400, 300, 77, 3


def entrada():
    from vmc_atomos_slater_jastrow_numba import ATOMOS
    print(W, SWEEPS, BURN, SEED, REP)
    for nome, at in ATOMOS.items():
        *zetas, beta = PARAMS[nome]["slater_jastrow"]
        print(nome, at["Z"], at["nu"], *zetas, *([0] * (3-len(zetas))), beta)


def medir(atomos=None):
    import numba
    import vmc_atomos_slater_jastrow_numba as cpu
    import vmc_atomos_gpu as gpu
    if cpu.GPU or gpu.SIMULADOR or numba.get_num_threads() != 12:
        raise RuntimeError("Use CPU com 12 threads e CUDA real")
    print(gpu.cuda.get_current_device().name, file=sys.stderr)
    for motor in (cpu, gpu):
        motor.rodar("He", PARAMS["He"]["slater_jastrow"], 1., 64, 10, aquec=10)
    print("atomo,motor,rep,s,energia,erro")
    for nome in (atomos or cpu.ATOMOS):
        p = PARAMS[nome]["slater_jastrow"]
        for rep in range(1, REP+1):
            for motor, label in [(cpu, "py_cpu"), (gpu, "py_gpu")]:
                inicio = time.perf_counter()
                r = motor.rodar(nome, p, 1., W, SWEEPS, aquec=BURN, semente=SEED)
                tempo = time.perf_counter()-inicio
                print(nome, label, rep, tempo, r.E, r.erro, sep=",", flush=True)




def plotar():
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    labels = {"py_cpu": "Python CPU · Numba", "ft_cpu": "Fortran CPU · OpenMP",
              "py_gpu": "Python GPU · CUDA", "ft_gpu": "Fortran GPU · OpenACC"}
    atomos = list(PARAMS)
    dados = np.full((4, len(atomos), REP, 3), np.nan)
    for arquivo in ("python", "ft_cpu", "ft_gpu"):
        with (PASTA / f"{arquivo}.csv").open() as f:
            for r in csv.DictReader(f):
                i, j = list(labels).index(r["motor"]), atomos.index(r["atomo"])
                dados[i, j, int(r["rep"])-1] = [float(r[k]) for k in ("s", "energia", "erro")]
    if not np.isfinite(dados).all() or (dados[..., 0] <= 0).any():
        raise ValueError("Medições incompletas ou inválidas")
    dif = abs(dados[..., 1] - dados[0, :, :, 1])
    print("Diferença máxima de energia (Ha)", dif.max())
    if (dif > 0.1*dados[0, :, :, 2]).any():
        raise ValueError("Energias divergentes")
    tempos = dados[..., 0]
    medianas = np.median(tempos, axis=2)
    with (PASTA / "medianas.csv").open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["atomo", *labels])
        for nome, linha in zip(atomos, medianas.T):
            out.writerow([nome, *[f"{v:.6f}" for v in linha]])
    print("Soma das medianas (s)", medianas.sum(axis=1))
    fig, ax = plt.subplots(figsize=(11, 6.4))
    fig.subplots_adjust(left=.09, right=.97, top=.77, bottom=.19)
    fig.text(.09, .925, "Tempo de simulação por átomo", fontsize=21, weight="bold")
    fig.text(.09, .868, f"{W:,} walkers   ·   {BURN} sweeps de aquecimento + {SWEEPS} de produção   ·   Menor é melhor".replace(",", "."), fontsize=11)
    x = np.arange(len(atomos))
    for i, (label, cor, marca) in enumerate(zip(labels.values(),
            ["#2256a4", "#ce5429", "#008479", "#753d97"], ["o", "s", "^", "D"])):
        y = medianas[i]
        ax.errorbar(x, y, yerr=[y-tempos[i].min(axis=1), tempos[i].max(axis=1)-y],
                    color=cor, label=label, marker=marca, lw=2, elinewidth=1, capsize=3)
    ax.set_xticks(x, atomos, fontsize=12)
    ax.set_yscale("log")
    ticks = [v for v in (.02,.03,.05,.1,.2,.3,.5,1,2,3,5,10,20,30,50,100)
             if ax.get_ylim()[0] <= v <= ax.get_ylim()[1]]
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.minorticks_off()
    ax.set_ylabel("Tempo em segundos · escala logarítmica")
    ax.grid(axis="y", color="#dee3e7")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.legend(loc="lower left", bbox_to_anchor=(0,1.01), ncol=4, frameon=False, fontsize=9)
    fig.text(.09, .077, f"Mediana de {REP} execuções. As barras indicam o mínimo e o máximo.", fontsize=10)
    fig.text(.09, .037, "Intel Core i5-13420H · 12 threads     /     NVIDIA GeForce RTX 4050 Laptop · float64", color="#485969")
    fig.savefig(PASTA / "comparacao.png", dpi=160)


if __name__ == "__main__":
    {"entrada": entrada, "python": medir, "plotar": plotar}[sys.argv[1]]()
