"""Renderiza os sete tempos de produção VMC, com validação de energia e erro."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from benchmark_seis import ATOMOS, MOTORES, comparar
from benchmark_quatro import W, BURN, SWEEPS, REP

pasta = Path("resultados/sete")
motores = MOTORES + ["cuda"]
tempos, med = comparar(pasta, motores, ["python", *motores[1:3], *motores[4:]])
ordem = [1, 0, 2, 4, 3, 5, 6]
ms = med[ordem]*1000
amostras = tempos[ordem]*1000
labels = ["Fortran CPU", "Python CPU", "C++ CPU", "Fortran GPU",
          "Python GPU", "C++ GPU¹", "CUDA²"]
cores = ["#4076aa"]*3 + ["#10827b"]*3 + ["#b84c1a"]
fig, axs = plt.subplots(1, 5, figsize=(14, 6.4))
fig.subplots_adjust(left=.133, right=.98, bottom=.28, top=.735, wspace=.12)
fig.text(.032, .91, "Tempo de simulação por elemento", weight="bold", size=22, color="#142947")
fig.text(.032, .85, f"Mediana de {REP} execuções em milissegundos    /    Barras menores indicam menor tempo    /    Intervalos de mínimo a máximo",
         size=12, color="#425570")
limite = amostras.max()*1.29
y = np.array([0, 1, 2, 3.4, 4.4, 5.4, 6.4])
for i, (ax, atomo) in enumerate(zip(axs, ATOMOS)):
    vals = ms[:, i]
    lo, hi = amostras[:, i].min(axis=1), amostras[:, i].max(axis=1)
    ax.barh(y, vals, color=cores, height=.6, xerr=[vals-lo, hi-vals],
            error_kw=dict(ecolor="#142947", capsize=2, elinewidth=1))
    for j, v in enumerate(vals):
        ax.text(hi[j]+limite*.024, y[j], f"{v:.1f}".replace(".", ","), va="center",
                weight="bold" if v==vals.min() else "normal", size=10, color="#142947")
    ax.set_title(atomo, weight="bold", size=16, color="#142947", pad=9)
    ax.set_xlim(0, limite)
    ax.set_ylim(7, -.6)
    ax.set_yticks(y, labels if not i else [""]*7, size=12)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.tick_params(length=0, pad=7, colors="#425570")
    ax.tick_params(axis="x", labelsize=9)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8f0")
fig.text(.032, .159, "¹ C++ GPU usa CUDA e agrega os resultados na CPU.     ² CUDA também calcula as médias, os erros e os histogramas na GPU.", size=11)
fig.text(.032, .095, f"{W:,} walkers  ·  {BURN} sweeps de aquecimento + {SWEEPS} de produção  ·  Intel i5-13420H (12 threads)  ·  RTX 4050 Laptop  ·  float64".replace(",", "."),
         size=10, color="#425570")
for ext in ("png", "pdf"):
    fig.savefig(pasta / f"comparacao.{ext}", dpi=180)
