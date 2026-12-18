"""Fase 2: o platô do carbono e a oscilação do SR (Etapas 1 a 4).

Etapas (cada uma grava numa pasta própria em resultados/experimentos/):
  reproducao   reprodução do resultado original com as sementes antigas
  estabilidade Hessiana da energia x métrica S: limite de estabilidade de tau
  triagem      experimentos A (passo_max), B (tau), C (agendas), D (regularização
               e solvers), com custo baixo e sementes independentes
  confirmacao  finalistas com 5 sementes independentes, mais iterações e avaliação
               final independente da otimização
"""
import csv
import json
import math
import os
import time
from dataclasses import replace

import numpy as np

from vmc.atomos import ATOMOS, correlacao_recuperada
from vmc.execucao import chave, rodar
from vmc.modelos import construir_modelo
from vmc.registro import Execucao
from vmc.sr import OpcoesSR, candidatos, otimizar

# Parâmetros Slater (fase [B]) do resultado original (resultados/atomos/resumo.txt):
# ponto de partida comum para a fase Slater-Jastrow em todos os testes.
P_SLATER_ORIGINAL = [5.6521, 1.5898, 1.5687]


def p0_sj(modelo):
    return modelo.herdar({"z_1s": P_SLATER_ORIGINAL[0], "z_2s": P_SLATER_ORIGINAL[1],
                          "z_2p": P_SLATER_ORIGINAL[2], "beta": 0.5,
                          "beta_par": 0.5, "beta_anti": 0.5})


# ---------------------------------------------------------------------------
# diagnósticos da trajetória
# ---------------------------------------------------------------------------
def metricas(hist, nomes, ultimas=30):
    P = np.array([h["params"] for h in hist])
    D = np.array([h["dp"] for h in hist])
    k = min(ultimas, len(hist) - 1)
    out = {}
    for j, n in enumerate(nomes):
        x = P[-k:, j]
        d = D[-k:, j]
        prod = d[1:] * d[:-1]
        norm = np.sqrt((d[1:] ** 2) * (d[:-1] ** 2)) + 1e-300
        out[n] = dict(pico_a_pico=float(x.max() - x.min()),
                      desvio=float(x.std()),
                      corr_passos=float(np.mean(prod / norm)),        # -1: período 2
                      oscil_par_impar=float(abs(x[::2].mean() - x[1::2].mean())))
    sat = np.array([h["saturou"] for h in hist])
    E = np.array([h["E"] for h in hist])
    er = np.array([h["erro"] for h in hist])
    terco = len(hist) // 3
    return dict(parametros=out,
                frac_saturacao_total=float(sat.mean()),
                frac_saturacao_final=float(sat[-k:].mean()),
                E_media_terco=float(E[-terco:].mean()),
                erro_media_terco=float(np.sqrt(np.sum(er[-terco:] ** 2)) / terco),
                cond_S_mediana=float(np.median([h["cond_S"] for h in hist[-k:]])),
                norma_f_final=float(np.mean([h["norma_f"] for h in hist[-k:]])),
                norma_dp_final=float(np.mean([h["norma_dp"] for h in hist[-k:]])))


def salvar_hist(caminho, hist, nomes):
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        na = len(hist[0]["autoval_S"])
        w.writerow(["it", "E", "erro", "var", "virial", "aceitacao", "falhas", "norma_f",
                    "cond_S", "cond_Sreg", "norma_dp", "norma_dp_bruto", "norma_metrica",
                    "saturou", "tau_medio", "tempo_s"] + nomes + [f"dp_{n}" for n in nomes]
                   + [f"f_{n}" for n in nomes] + [f"erro_f_{n}" for n in nomes]
                   + [f"lambda_S_{i}" for i in range(na)])
        for h in hist:
            w.writerow([h["it"], h["E"], h["erro"], h["var"], h["virial"], h["aceitacao"],
                        h["falhas"], h["norma_f"], h["cond_S"], h["cond_Sreg"], h["norma_dp"],
                        h["norma_dp_bruto"], h["norma_metrica"], int(h["saturou"]),
                        float(np.mean(h["tau"])), h["tempo"]] + list(h["params"])
                       + list(h["dp"]) + list(h["f"]) + list(h["erro_f"]) + list(h["autoval_S"]))


def avaliar(modelo, p, W, sweeps, semente, *comp, aquec=500):
    r = rodar(modelo, p, W, sweeps, aquec, chave(semente, *comp))
    at = modelo.atomo
    return dict(E=r.E, erro=r.erro, var=r.var, virial=r.virial, aceitacao=r.aceitacao,
                W=r.W, sweeps=sweeps, falhas=r.falhas, tempo_s=r.tempo,
                corr_pct=correlacao_recuperada(r.E, at),
                dist_exato_mHa=1000 * (r.E - ATOMOS[at]["E_exato"]),
                params=list(map(float, p)))


def rodar_config(ex, nome, modelo, p0, op, avaliacao=None, log=print):
    """Otimiza, salva histórico e métricas; avalia candidatos de forma independente."""
    arq = ex.caminho(f"cfg_{nome}.json")
    if os.path.exists(arq):                          # retomada
        with open(arq, encoding="utf-8") as f:
            return json.load(f)
    t0 = time.perf_counter()
    pf, hist = otimizar(modelo, p0, op=op)
    salvar_hist(ex.caminho(f"hist_{nome}.csv"), hist, modelo.nomes)
    met = metricas(hist, modelo.nomes)
    out = dict(nome=nome, opcoes=vars(op), modelo=modelo.descricao, nomes=modelo.nomes,
               metricas=met, tempo_otimizacao_s=time.perf_counter() - t0)
    if avaliacao:
        W, sweeps, sem = avaliacao
        cands = candidatos(hist, pf)
        out["avaliacao"] = {k: avaliar(modelo, v, W, sweeps, sem, i)
                            for i, (k, v) in enumerate(cands.items())}
    with open(arq, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    z = met["parametros"].get("z_1s", {})
    log(f"  {nome:28s} E(1/3)={met['E_media_terco']:.5f}+-{met['erro_media_terco']:.5f} "
        f"z1s p-p={z.get('pico_a_pico', float('nan')):.4f} corr_dp={z.get('corr_passos', 0):+.2f} "
        f"sat={met['frac_saturacao_final']:.2f} condS={met['cond_S_mediana']:.1e} "
        f"t={out['tempo_otimizacao_s']:.0f}s"
        + ("" if not avaliacao else "  aval(terço)=%.5f+-%.5f" % (
            out["avaliacao"]["media_terco"]["E"], out["avaliacao"]["media_terco"]["erro"])))
    return out


# ---------------------------------------------------------------------------
# Etapa 1: reprodução
# ---------------------------------------------------------------------------
def reproducao(ex, log=print):
    """Mesmo protocolo e mesmas sementes do script original: fase Slater (60 it.,
    sementes 500+it), fase SJ (60 it.), rodada final 4096 x 4000 com semente 11."""
    from vmc.modelos import construir  # pylint: disable=import-outside-toplevel
    mS = construir("C", "M0", jastrow="nenhum")
    mSJ = construir_modelo("C", "M1")
    op = OpcoesSR(iters=60, sementes="legado", semente_legado=500)
    pS, hS = otimizar(mS, mS.p0, op=op)
    pS_med = np.mean([h["params"] for h in hS[-20:]], axis=0)
    p0 = np.append(pS_med, 0.5)
    pSJ, hSJ = otimizar(mSJ, p0, op=op)
    pSJ_med = np.mean([h["params"] for h in hSJ[-20:]], axis=0)
    salvar_hist(ex.caminho("hist_slater.csv"), hS, mS.nomes)
    salvar_hist(ex.caminho("hist_sj.csv"), hSJ, mSJ.nomes)
    rS = rodar(mS, pS_med, 4096, 4000, 300, 11)
    rSJ = rodar(mSJ, pSJ_med, 4096, 4000, 300, 11)
    out = dict(p_slater=pS_med, p_sj=pSJ_med, slater=rS.resumo(), sj=rSJ.resumo(),
               original=dict(E_slater=-37.60403, E_sj=-37.69202, erro_sj=0.00358),
               metricas_sj=metricas(hSJ, mSJ.nomes))
    ex.salvar_json("reproducao.json", out)
    log(f"Slater  E = {rS.E:.5f} +- {rS.erro:.5f}  (original -37.60403 +- 0.00750)")
    log(f"SJ      E = {rSJ.E:.5f} +- {rSJ.erro:.5f}  (original -37.69202 +- 0.00358)")
    log(f"params SJ = {np.round(pSJ_med, 4)} (original 5.8502 1.8349 1.8067 0.9543)")
    return out


# ---------------------------------------------------------------------------
# Etapa 2: estabilidade linear do SR (Hessiana x métrica)
# ---------------------------------------------------------------------------
def estabilidade(ex, p=None, W=8192, sweeps=1000, h=None, log=print):
    """Estima H = d(2 f)/dp por diferenças centrais com amostragem correlacionada
    (mesmas sementes nos dois lados) e S no ponto central. Autovalores de S^-1 H
    dão o limite tau_c = 4 / lambda_max para o SR sem limitação de passo."""
    m = construir_modelo("C", "M1")
    p = np.array(p or [5.854, 1.835, 1.807, 0.954])
    h = h or [0.04, 0.03, 0.03, 0.08]
    n = len(p)
    ch = chave(77, 1)
    r0 = rodar(m, p, W, sweeps, 500, ch)
    H = np.zeros((n, n))
    for j in range(n):
        pp, pm = p.copy(), p.copy()
        pp[j] += h[j]
        pm[j] -= h[j]
        rp = rodar(m, pp, W, sweeps, 500, ch)
        rm = rodar(m, pm, W, sweeps, 500, ch)
        H[:, j] = (2 * rp.f - 2 * rm.f) / (2 * h[j])
        log(f"  coluna {m.nomes[j]}: dE/dp+ = {2 * rp.f[j]:+.4f}, dE/dp- = {2 * rm.f[j]:+.4f}")
    Hs = 0.5 * (H + H.T)
    S = r0.S
    lam = np.sort(np.real(np.linalg.eigvals(np.linalg.solve(S, Hs))))
    Sr = S + 1e-2 * np.diag(np.diag(S)) + 1e-6 * np.eye(n)
    lam_r = np.sort(np.real(np.linalg.eigvals(np.linalg.solve(Sr, Hs))))
    # multiplicadores da iteração linearizada d <- (I - tau/2 S^-1 H) d
    mult = {str(t): (1 - t / 2 * lam_r).tolist() for t in (0.2, 0.1, 0.05, 0.02, 0.01)}
    # estimativa analítica para o caroço 1s hidrogenoide: H11 = 2, S11 = 3/(2 zeta^2)
    S11_hidrog = 3 / (2 * p[0] ** 2)
    out = dict(p=p, h=h, W=W, sweeps=sweeps, E=r0.E, erro=r0.erro, S=S, H=Hs, H_bruta=H,
               autovalores_SinvH=lam, autovalores_SinvH_reg=lam_r,
               tau_critico=4 / lam_r.max(), multiplicadores=mult,
               S11=S[0, 0], S11_hidrogenoide=S11_hidrog, H11=Hs[0, 0],
               tau_critico_1d_z1s=4 * S[0, 0] / Hs[0, 0])
    ex.salvar_json("estabilidade.json", out)
    log(f"  S11 = {S[0, 0]:.4f} (hidrogenoide {S11_hidrog:.4f}); H11 = {Hs[0, 0]:.3f} (hidrogenoide 2)")
    log(f"  autovalores de S^-1 H (com reg. 1%): {np.round(lam_r, 3)}")
    log(f"  tau crítico = 4/lambda_max = {4 / lam_r.max():.4f}; multiplicador com tau=0.2: "
        f"{1 - 0.1 * lam_r.max():+.2f}")
    return out


# ---------------------------------------------------------------------------
# Etapa 3: triagem
# ---------------------------------------------------------------------------
def configs_triagem(iters=150):
    base = OpcoesSR(iters=iters, W=1024, sweeps=400, semente=31, fase=1)
    c = {}
    for pm in (0.1, 0.05, 0.025, 0.01, 0.005, 0.001):
        c[f"A_passo{pm}"] = replace(base, passo_max=pm)
    for t in (0.2, 0.1, 0.05, 0.01, 0.005):
        c[f"B_tau{t}"] = replace(base, tau=t)
    c["C_exp"] = replace(base, agenda="exp", gama=0.98)
    c["C_inv"] = replace(base, agenda="inv", t0=10.0)
    c["C_pot"] = replace(base, agenda="pot", alfa=0.7)
    c["C_oscil"] = replace(base, agenda="oscil")
    c["C_oscil_global"] = replace(base, agenda="oscil_global")
    c["C_metrica0.05"] = replace(base, limite="metrica", passo_max=0.05)
    c["C_metrica0.02_tau0.05"] = replace(base, limite="metrica", passo_max=0.02, tau=0.05)
    for r in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        c[f"D_reg{r:g}"] = replace(base, reg_rel=r)
    for s in ("cholesky", "eigh", "svd"):
        c[f"D_{s}_tau0.05"] = replace(base, solver=s, tau=0.05)
    c["D_reg1e-6_tau0.05"] = replace(base, reg_rel=1e-6, tau=0.05)
    c["D_reg1e-1_tau0.05"] = replace(base, reg_rel=1e-1, tau=0.05)
    return c


def triagem(ex, iters=150, filtro=None, log=print):
    m = construir_modelo("C", "M1")
    p0 = p0_sj(m)
    res = {}
    for nome, op in configs_triagem(iters).items():
        if filtro and not any(nome.startswith(f) for f in filtro):
            continue
        res[nome] = rodar_config(ex, nome, m, p0, op, log=log)
    ex.salvar_json("triagem.json", res)
    return res


# ---------------------------------------------------------------------------
# Etapa 4: confirmação com sementes independentes
# ---------------------------------------------------------------------------
def confirmacao(ex, finalistas, sementes=(101, 202, 303, 404, 505), iters=300,
                W=1024, aval=(16384, 2000), modelo="M1", log=print):
    m = construir_modelo("C", modelo)
    p0 = p0_sj(m)
    tab = {}
    for nome, op in finalistas.items():
        for s in sementes:
            o = replace(op, iters=iters, W=W, semente=s, fase=2)
            tab[f"{nome}_s{s}"] = rodar_config(ex, f"{nome}_s{s}", m, p0, o,
                                               avaliacao=(aval[0], aval[1], 9000 + s), log=log)
    ex.salvar_json("confirmacao.json", tab)
    return tab
