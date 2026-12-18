"""Compara os históricos CUDA do carbono e a referência Fortran."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

pasta = Path("resultados/cuda")
casos = {"base": "1.024 walkers", "carga": "16.384 walkers", "full": "32.768 walkers"}
cores = ["#22577a", "#008570", "#be5025"]


def ler(arquivo):
    tabela = np.genfromtxt(arquivo, delimiter=",", names=True, dtype=None, encoding="utf8")
    for fase in ("S", "SJ"):
        bloco = tabela[tabela["fase"] == fase]
        np.testing.assert_array_equal(bloco["iter"], np.r_[1:61, 0])
    for campo in tabela.dtype.names[2:]:
        assert np.isfinite(tabela[campo]).all(), campo
    return tabela


ref = ler("resultados/fortran/cpu.csv")
fig, axs = plt.subplots(2, 3, figsize=(13, 6), sharex=True, sharey="row", layout="constrained")
fig.suptitle("Carbono   /   Otimização Slater-Jastrow em CUDA", fontsize=17, weight="bold")
linhas = []
for i, (nome, titulo) in enumerate(casos.items()):
    tabela = ler(pasta / f"{nome}.csv")
    if nome == "base":
        print("Maior diferença de energia vs Fortran (Ha)", max(abs(tabela["E_Ha"]-ref["E_Ha"])))
        for campo in tabela.dtype.names[2:]:
            np.testing.assert_allclose(tabela[campo], ref[campo], rtol=0, atol=1e-7)
    sj = tabela[tabela["fase"] == "SJ"]
    h, final = sj[:-1], sj[-1]
    gpu = np.loadtxt(pasta / f"{nome}_gpu.csv", delimiter=",", skiprows=1, usecols=1)
    print(nome, "atividade média e mediana (%)", gpu.mean(), np.median(gpu))
    # Médias de blocos pares para não favorecer um lado da oscilação do SR.
    blocos = h["E_Ha"].reshape(-1, 10).mean(axis=1)
    print(nome, "blocos de 10 (Ha)", blocos)
    print("ζ1s, últimas 20", h["z1s"][-20:].min(), h["z1s"][-20:].max())
    print("Final", final)
    linhas.append([nome, final["E_Ha"], final["erro_Ha"], final["z1s"], *blocos, gpu.mean(), np.median(gpu)])
    ax = axs[0, i]
    ax.set_title(titulo)
    ax.plot(h["iter"], h["E_Ha"], color=cores[i], lw=1.1)
    ax.axhline(final["E_Ha"], color="#272f41", ls="--", lw=1, label="Medida final")
    ax.legend(loc="upper right", frameon=False)
    ax = axs[1, i]
    for k, label in enumerate(["Ímpares", "Pares"]):
        ax.plot(h["iter"][k::2], h["z1s"][k::2], ".-", label=label, color=cores[k])
    ax.legend(ncol=2, loc="lower right", frameon=False)
    ax.set_xlabel("Iteração SR")
    for ax in axs[:, i]:
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
axs[0, 0].set_ylabel("Energia (Ha)")
axs[1, 0].set_ylabel("ζ₁ₛ")
fig.savefig(pasta / "convergencia.png", dpi=160)
with (pasta / "resumo.csv").open("w") as arq:
    out = csv.writer(arq, lineterminator="\n")
    out.writerow(["caso", "E_Ha", "erro_Ha", "z1s", *[f"E_{i+1}_{i+10}" for i in range(0,60,10)],
                  "atividade_media_pct", "atividade_mediana_pct"])
    out.writerows(linhas)
