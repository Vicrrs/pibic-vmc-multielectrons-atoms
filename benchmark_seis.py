"""Comparação da produção VMC de He a C. Rode na raiz do projeto."""
import csv
import sys
from pathlib import Path

from benchmark_quatro import BURN, PARAMS, REP, SEED, SWEEPS, W, medir

PASTA = Path("resultados/seis")
ATOMOS = ["He", "Li", "Be", "B", "C"]
MOTORES = ["py_cpu", "ft_cpu", "cpp_cpu", "py_gpu", "ft_gpu", "cpp_gpu"]


def entrada():
    from vmc_atomos_slater_jastrow_numba import ATOMOS as config
    print(W, SWEEPS, BURN, SEED, REP)
    for nome in ATOMOS:
        at = config[nome]
        *z, beta = PARAMS[nome]["slater_jastrow"]
        print(nome, at["Z"], at["nu"], *z, *([0]*(3-len(z))), beta)


def comparar(pasta, motores, arquivos):
    import numpy as np

    dados = np.full((len(motores), len(ATOMOS), REP, 3), np.nan)
    for nome in arquivos:
        with (pasta / f"{nome}.csv").open() as arquivo:
            for r in csv.DictReader(arquivo):
                i, j = motores.index(r["motor"]), ATOMOS.index(r["atomo"])
                k = int(r["rep"])-1
                if not 0 <= k < REP or np.isfinite(dados[i, j, k, 0]):
                    raise ValueError(f"Repetição inválida em {nome}")
                dados[i, j, k] = [float(r[c]) for c in ("s", "energia", "erro")]
    if not np.isfinite(dados).all() or (dados[..., 0] <= 0).any():
        raise ValueError("Medições incompletas ou inválidas")
    dif = np.ptp(dados[..., 1], axis=(0, 2))
    print("Maior diferença de energia (Ha)", dif.max())
    for motor in dados:
        np.testing.assert_allclose(motor[..., 1:], dados[0, ..., 1:], atol=1e-9, rtol=0)

    tempos = dados[..., 0]
    med = np.median(tempos, axis=2)
    print("Soma das medianas (s)", med.sum(axis=1))
    with (pasta / "medianas.csv").open("w") as arquivo:
        out = csv.writer(arquivo, lineterminator="\n")
        out.writerow(["atomo", *motores, "E_Ha", "erro_Ha", "delta_max_Ha"])
        for j, nome in enumerate(ATOMOS):
            out.writerow([nome, *[f"{v:.6f}" for v in med[:, j]], *dados[2, j, 0, 1:], dif[j]])

    return tempos, med


def plotar():
    import matplotlib.pyplot as plt
    import numpy as np

    tempos, med = comparar(PASTA, MOTORES, ["python", "ft_cpu", "ft_gpu", "cpp_cpu", "cpp_gpu"])
    fig, ax = plt.subplots(figsize=(12, 6.5))
    fig.subplots_adjust(left=.08, right=.98, top=.74, bottom=.16)
    fig.text(.08, .92, "Tempo de simulação de hélio a carbono", fontsize=21, weight="bold")
    fig.text(.08, .868, f"{W:,} walkers   ·   {BURN} sweeps de aquecimento + {SWEEPS} de produção   ·   Menor é melhor".replace(",", "."), fontsize=11)
    cores = ["#a4c7e4", "#4d8bbd", "#163e69", "#f7c490", "#ea8640", "#ad3b13"]
    nomes = ["Python CPU", "Fortran CPU", "C++ CPU", "Python CUDA", "Fortran OpenACC", "C++ CUDA"]
    x = np.arange(len(ATOMOS))
    for i, label in enumerate(nomes):
        y = med[i]*1000
        erros = [y-tempos[i].min(axis=1)*1000, tempos[i].max(axis=1)*1000-y]
        ax.bar(x+(i-2.5)*.135, y, width=.125, color=cores[i], label=label, yerr=erros,
               error_kw={"elinewidth": 1, "capsize": 2, "ecolor": "#333333"})
    ax.set_xticks(x, ATOMOS, fontsize=13)
    ax.set_ylabel("Tempo por execução (ms)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce3ed")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=6, frameon=False, fontsize=10)
    fig.text(.08, .061, f"Mediana de {REP} execuções com intervalo mínimo–máximo    |    Intel i5-13420H, 12 threads    |    RTX 4050 Laptop    |    float64", color="#485969")
    fig.savefig(PASTA / "comparacao.png", dpi=160)


if __name__ == "__main__":
    {"entrada": entrada, "python": lambda: medir(ATOMOS), "plotar": plotar}[sys.argv[1]]()
