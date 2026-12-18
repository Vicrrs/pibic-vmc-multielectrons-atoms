"""Gráficos científicos (PNG 300 dpi + PDF vetorial) a partir das execuções
gravadas em resultados/experimentos/. Saída em plots/.

Paleta categórica fixa (ordem validada para daltonismo nos pares adjacentes):
azul, laranja, água, amarelo, magenta, verde, violeta, vermelho.
"""
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from vmc.atomos import ATOMOS  # noqa: E402
from vmc.registro import RAIZ  # noqa: E402

CORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CINZA = "#666666"
PASTA = os.path.join(RAIZ, "plots")
EXP = os.path.join(RAIZ, "resultados", "experimentos")
E_HF, E_EX = ATOMOS["C"]["E_HF"], ATOMOS["C"]["E_exato"]

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "lines.linewidth": 1.6, "axes.prop_cycle": matplotlib.cycler(color=CORES),
                     "legend.frameon": False})


def salvar(fig, nome):
    os.makedirs(PASTA, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(PASTA, nome + ".png"), dpi=300)
    fig.savefig(os.path.join(PASTA, nome + ".pdf"))
    plt.close(fig)
    print("  plots/" + nome + ".png|.pdf")


def ultima(exp):
    """Pasta da execução concluída mais recente de um experimento."""
    pastas = sorted(glob.glob(os.path.join(EXP, exp, "*")))
    for p in reversed(pastas):
        try:
            with open(os.path.join(p, "meta.json"), encoding="utf-8") as f:
                if json.load(f).get("concluido"):
                    return p
        except OSError:
            pass
    return pastas[-1] if pastas else None


def ler_hist(arq):
    with open(arq, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in linhas]) for k in linhas[0]}


def linhas_ref(ax, mHa=False):
    if mHa:
        ax.axhline(1000 * (E_HF - E_EX), color=CINZA, ls="--", lw=0.8)
        return
    ax.axhline(E_HF, color=CINZA, ls="--", lw=0.8)
    ax.text(ax.get_xlim()[1], E_HF, " HF", va="center", color=CINZA, fontsize=7)


# ---------------------------------------------------------------------------
def fig_triagem():
    p = ultima("triagem")
    if not p:
        return
    cfgs = {os.path.basename(a)[5:-4]: ler_hist(a) for a in glob.glob(os.path.join(p, "hist_*.csv"))}
    meta = {}
    for a in glob.glob(os.path.join(p, "cfg_*.json")):
        with open(a, encoding="utf-8") as f:
            d = json.load(f)
        meta[d["nome"]] = d

    # G1 energia x iteração e G4 evolução de zeta_1s
    sel = [("B_tau0.2", "τ = 0.2 (original)"), ("B_tau0.05", "τ = 0.05"),
           ("C_oscil", "τ adaptativo (oscilação)"), ("B_tau0.01", "τ = 0.01")]
    fig, axs = plt.subplots(2, 1, figsize=(6.5, 5.6), sharex=True)
    for i, (k, rot) in enumerate(sel):
        if k not in cfgs:
            continue
        h = cfgs[k]
        x = h["it"]
        # média móvel de 10 iterações para legibilidade, com o dado bruto ao fundo
        axs[0].plot(x, h["E"], color=CORES[i], alpha=0.25, lw=0.8)
        mm = np.convolve(h["E"], np.ones(10) / 10, mode="valid")
        axs[0].plot(x[9:], mm, color=CORES[i], label=rot)
        axs[1].plot(x, h["z_1s"], color=CORES[i], lw=1.0, label=rot)
    axs[0].set_ylim(-37.72, -37.60)
    axs[0].axhline(E_HF, color=CINZA, ls="--", lw=0.8)
    axs[0].set_ylabel("E (Ha)")
    axs[0].set_title("Energia por iteração SR (C, M1; 1024 × 400; média móvel 10)")
    axs[0].legend(fontsize=7, ncol=2)
    axs[1].set_ylabel(r"$\zeta_{1s}$")
    axs[1].set_xlabel("iteração SR")
    axs[1].set_title(r"Evolução de $\zeta_{1s}$")
    salvar(fig, "g01_g04_energia_e_zeta1s_por_iteracao")

    # G4 completo: todos os parâmetros para tau 0.2 e 0.05
    nomes = ["z_1s", "z_2s", "z_2p", "beta"]
    fig, axs = plt.subplots(1, 4, figsize=(10, 2.8))
    for i, (k, rot) in enumerate(sel[:2]):
        for j, n in enumerate(nomes):
            axs[j].plot(cfgs[k]["it"], cfgs[k][n], color=CORES[i], lw=1.0, label=rot)
            axs[j].set_title(n)
            axs[j].set_xlabel("iteração")
    axs[0].legend(fontsize=7)
    salvar(fig, "g04_parametros_variacionais")

    def barra(prefixo, chave_x, rot_x, nome, titulo):
        ks = sorted([k for k in meta if k.startswith(prefixo)], key=lambda k: float(k[len(chave_x):].split("_")[0]))
        if not ks:
            return
        xs = [float(k[len(chave_x):].split("_")[0]) for k in ks]
        E = [meta[k]["metricas"]["E_media_terco"] for k in ks]
        er = [meta[k]["metricas"]["erro_media_terco"] for k in ks]
        pp = [meta[k]["metricas"]["parametros"]["z_1s"]["pico_a_pico"] for k in ks]
        fig, axs = plt.subplots(1, 2, figsize=(7.5, 3))
        axs[0].errorbar(xs, E, er, fmt="o-", color=CORES[0], ms=5, capsize=2)
        axs[0].set_xscale("log")
        axs[0].set_xlabel(rot_x)
        axs[0].set_ylabel("E média do último terço (Ha)")
        axs[1].plot(xs, pp, "o-", color=CORES[1], ms=5)
        axs[1].set_xscale("log")
        axs[1].set_yscale("log")
        axs[1].set_xlabel(rot_x)
        axs[1].set_ylabel(r"pico a pico de $\zeta_{1s}$ (últimas 30 it.)")
        fig.suptitle(titulo, fontsize=9)
        salvar(fig, nome)

    barra("A_passo", "A_passo", "passo máximo", "g06_energia_vs_passo_max",
          "Experimento A: passo máximo (τ = 0.2)")
    barra("B_tau", "B_tau", "τ", "g07_energia_vs_tau", "Experimento B: taxa de aprendizagem (passo máx. 0.1)")
    barra("D_reg", "D_reg", "regularização diagonal relativa", "g08_regularizacao",
          "Experimento D: regularização (τ = 0.2)")

    # G5 oscilação: correlação entre passos consecutivos e saturação por configuração
    ks = sorted(meta)
    cp = [meta[k]["metricas"]["parametros"]["z_1s"]["corr_passos"] for k in ks]
    sat = [meta[k]["metricas"]["frac_saturacao_final"] for k in ks]
    fig, ax = plt.subplots(figsize=(7.5, 0.22 * len(ks) + 1))
    y = np.arange(len(ks))
    ax.barh(y - 0.2, cp, 0.38, color=CORES[0], label=r"corr($\Delta\zeta_t$, $\Delta\zeta_{t-1}$) de $\zeta_{1s}$")
    ax.barh(y + 0.2, sat, 0.38, color=CORES[1], label="fração de passos saturados")
    ax.set_yticks(y, ks, fontsize=7)
    ax.axvline(0, color=CINZA, lw=0.8)
    ax.set_xlim(-1.05, 1.05)
    ax.set_title("Oscilação (−1 = período 2) e saturação nas últimas 30 iterações")
    ax.legend(fontsize=7, loc="lower right")
    salvar(fig, "g05_oscilacao_por_configuracao")

    # G9 condicionamento
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    for i, k in enumerate(["B_tau0.2", "B_tau0.05", "D_reg1e-06"]):
        if k in cfgs:
            axs[0].semilogy(cfgs[k]["it"], cfgs[k]["cond_S"], color=CORES[i], lw=1, label=k)
    axs[0].set_xlabel("iteração")
    axs[0].set_ylabel("cond(S)")
    axs[0].legend(fontsize=7)
    h = cfgs.get("B_tau0.05")
    if h is not None:
        for j in range(4):
            axs[1].semilogy(h["it"], h[f"lambda_S_{j}"], color=CORES[j], lw=1, label=f"λ{j}")
        axs[1].set_xlabel("iteração (τ = 0.05)")
        axs[1].set_ylabel("autovalores de S")
        axs[1].legend(fontsize=7, ncol=2)
    salvar(fig, "g09_condicionamento_S")


def fig_estabilidade():
    p = ultima("estabilidade")
    if not p:
        return
    with open(os.path.join(p, "estabilidade.json"), encoding="utf-8") as f:
        d = json.load(f)
    lam = np.array(d["autovalores_SinvH_reg"])
    taus = np.logspace(-3, 0, 200)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for j, l in enumerate(lam):
        ax.plot(taus, np.abs(1 - taus / 2 * l), color=CORES[j], label=f"modo {j + 1}: λ = {l:.2f}")
    ax.axhline(1, color=CINZA, ls="--", lw=0.8)
    ax.axvline(0.2, color=CINZA, ls=":", lw=0.8)
    ax.text(0.2, 3.2, " τ original", color=CINZA, fontsize=7)
    ax.set_xscale("log")
    ax.set_ylim(0, 4)
    ax.set_xlabel("τ")
    ax.set_ylabel(r"|1 − τλ/2|  (fator por iteração)")
    ax.set_title(f"Estabilidade linear do SR medida (C, M1): τ crítico = {d['tau_critico']:.3f}")
    ax.legend(fontsize=7)
    salvar(fig, "g09b_estabilidade_linear_sr")


def fig_confirmacao():
    p = ultima("confirmacao")
    if not p:
        return
    grupos = {}
    for a in glob.glob(os.path.join(p, "cfg_*.json")):
        with open(a, encoding="utf-8") as f:
            d = json.load(f)
        g = d["nome"].rsplit("_s", 1)[0]
        grupos.setdefault(g, []).append(d)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    cands = ["ultima", "media_terco", "media_movel", "ema"]
    for gi, (g, ds) in enumerate(sorted(grupos.items())):
        for ci, c in enumerate(cands):
            E = [d["avaliacao"][c]["E"] for d in ds]
            er = [d["avaliacao"][c]["erro"] for d in ds]
            x = gi + (ci - 1.5) * 0.18
            ax.errorbar(np.full(len(E), x) + np.linspace(-0.04, 0.04, len(E)), E, er, fmt="o",
                        ms=3, color=CORES[ci], label=c if gi == 0 else None, capsize=1)
    ax.set_xticks(range(len(grupos)), sorted(grupos), fontsize=7)
    ax.set_ylabel("E avaliação independente (Ha)")
    ax.set_title("Confirmação: 5 sementes × configurações finais (16384 × 2000)")
    ax.legend(fontsize=7, ncol=4)
    salvar(fig, "g04b_confirmacao_sementes")


def fig_walkers():
    arq = os.path.join(RAIZ, "resultados", "experimentos", "walkers_gpu")
    p = None
    for q in sorted(glob.glob(os.path.join(EXP, "walkers_gpu", "*"))):
        with open(os.path.join(q, "meta.json"), encoding="utf-8") as f:
            cfg = json.load(f)["config"]
        if cfg.get("iters") == 60 and len(cfg.get("walkers", [])) > 2:
            p = q
    if not p:
        return
    with open(os.path.join(p, "walkers.json"), encoding="utf-8") as f:
        d = json.load(f)
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    for i, (tau, linhas) in enumerate(sorted(d.items())):
        W = [l["W"] for l in linhas]
        axs[0].errorbar(W, [l["E"] for l in linhas], [l["erro"] for l in linhas], fmt="o-",
                        color=CORES[i], ms=4, capsize=2, label=f"τ = {tau}")
        axs[1].loglog(W, [l["erro"] for l in linhas], "o-", color=CORES[i], ms=4, label=f"τ = {tau}")
    axs[0].axhline(E_HF, color=CINZA, ls="--", lw=0.8)
    axs[0].set_xscale("log", base=2)
    axs[0].set_xlabel("walkers na otimização")
    axs[0].set_ylabel("E final (Ha)")
    axs[0].legend(fontsize=7)
    axs[1].set_xlabel("walkers na otimização")
    axs[1].set_ylabel("incerteza estatística final (Ha)")
    fig.suptitle("Experimento F (CUDA, RTX 4050): energia e incerteza x walkers", fontsize=9)
    salvar(fig, "g02_g03_walkers")
    del arq


def fig_modelos():
    p = ultima("modelos")
    if not p:
        return
    linhas = []
    for a in glob.glob(os.path.join(p, "aval_*.json")):
        with open(a, encoding="utf-8") as f:
            linhas.append(json.load(f))
    ordem = ["M0", "M1", "M2", "M3", "M4", "M5a", "M5", "M6"]
    linhas.sort(key=lambda l: ordem.index(l["modelo"]))
    nomes = [l["modelo"] for l in linhas]
    E = np.array([l["E"] for l in linhas])
    er = np.array([l["erro"] for l in linhas])
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    axs[0].errorbar(range(len(E)), E, er, fmt="o", color=CORES[0], ms=5, capsize=2)
    axs[0].axhline(E_HF, color=CINZA, ls="--", lw=0.8)
    axs[0].axhline(E_EX, color=CINZA, ls=":", lw=0.8)
    axs[0].text(len(E) - 0.5, E_HF, "HF", color=CINZA, fontsize=7, va="bottom")
    axs[0].text(len(E) - 0.5, E_EX, "exata", color=CINZA, fontsize=7, va="bottom")
    for t in (-37.70, -37.72, -37.75, -37.78, -37.80):
        axs[0].axhline(t, color="#f0f0f0", lw=0.6, zorder=0)
    axs[0].set_xticks(range(len(E)), nomes)
    axs[0].set_ylabel("E (Ha)")
    axs[0].set_title("Energia por modelo (avaliação independente)")
    corr = [l["corr_pct"] for l in linhas]
    axs[1].bar(range(len(E)), corr, 0.6, color=CORES[0])
    for i, c in enumerate(corr):
        axs[1].text(i, max(c, 0) + 1, f"{c:.0f}%", ha="center", fontsize=7)
    axs[1].set_xticks(range(len(E)), [f"{n}\n({l['npar']}p)" for n, l in zip(nomes, linhas)], fontsize=7)
    axs[1].set_ylabel("correlação recuperada (%)")
    axs[1].set_title(r"$100\,(E_{HF}-E)/(E_{HF}-E_{exata})$")
    salvar(fig, "g10_g11_modelos_funcao_de_onda")

    fig, ax = plt.subplots(figsize=(5, 3.2))
    t = [l["tempo_por_amostra_efetiva_us"] for l in linhas]
    ax.scatter(t, 1000 * (E - E_EX), color=CORES[0], s=25)
    for n, x, y in zip(nomes, t, 1000 * (E - E_EX)):
        ax.annotate(n, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("tempo por amostra efetiva (µs, CPU 12 threads)")
    ax.set_ylabel("E − E_exata (mHa)")
    ax.set_title("Precisão x custo por modelo (C)")
    salvar(fig, "g22_precisao_vs_custo_modelos")


def todos():
    for f in (fig_estabilidade, fig_triagem, fig_confirmacao, fig_walkers, fig_modelos):
        try:
            f()
        except Exception as e:  # noqa: BLE001  pylint: disable=broad-except
            print(f"  {f.__name__}: falhou ({e})")
