"""Verifica os históricos de CPU e GPU e mostra o comportamento do SR."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

pasta = Path(__file__).resolve().parents[1] / "resultados" / "fortran"


def ler(nome, n):
    dados = np.genfromtxt(pasta / f"{nome}.csv", delimiter=",", names=True,
                          dtype=None, encoding="utf8")
    for fase in ("S", "SJ"):
        bloco = dados[dados["fase"] == fase]
        np.testing.assert_array_equal(bloco["iter"], np.r_[1:n+1, 0])
        print(nome, fase, bloco["E_Ha"][-1], "+-", bloco["erro_Ha"][-1])
    return dados


cpu = ler("cpu", 60)
gpu = ler("gpu", 60)
longo = ler("cpu150", 150)
print("Maior diferença CPU/GPU (Ha)", max(abs(cpu["E_Ha"] - gpu["E_Ha"])))
np.testing.assert_allclose(cpu["E_Ha"], gpu["E_Ha"], atol=1e-7, rtol=0)

fig, axs = plt.subplots(2, 2, figsize=(11, 6), sharex="col", sharey="row",
                        layout="constrained")
for col, dados in enumerate([cpu, longo]):
    sj = dados[dados["fase"] == "SJ"]
    h = sj[:-1]
    ax = axs[0, col]
    ax.set_title(["60 iterações · CPU e GPU sobrepostas", "150 iterações · CPU, novas sementes"][col])
    ax.plot(h["iter"], h["E_Ha"], color="#12637c", lw=1)
    if col == 0:
        g = gpu[(gpu["fase"] == "SJ") & (gpu["iter"] > 0)]
        ax.scatter(g["iter"], g["E_Ha"], s=6, color="#192343")
    ax.axhline(sj["E_Ha"][-1], ls="--", color="#b43724", label="Rodada final")
    ax.legend()
    ax = axs[1, col]
    for start, label in enumerate(["Ímpares", "Pares"]):
        ax.plot(h["iter"][start::2], h["z1s"][start::2], ".-", label=label)
    ax.legend(ncol=2)
    ax.set_xlabel("Iteração SR")
axs[0, 0].set_ylabel("Energia Slater-Jastrow (Ha)")
axs[1, 0].set_ylabel("ζ₁ₛ")
fig.savefig(pasta / "convergencia.png", dpi=150)
