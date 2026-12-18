"""Fase 3: expansão da função de onda (modelos M0 ... M6) com o otimizador
caracterizado na Fase 2.

Para cada modelo: otimização em dois estágios (exploração e refinamento),
partindo dos parâmetros do modelo anterior (mesmos nomes), seguida de uma
avaliação independente da otimização com séries por sweep para tau_int e ESS.
"""
import json
import os
import time
from dataclasses import replace

import numpy as np

from vmc.atomos import ATOMOS, correlacao_recuperada
from vmc.estatistica import resumo_cadeias
from vmc.execucao import chave, rodar
from vmc.modelos import construir, construir_modelo
from vmc.sr import OpcoesSR, otimizar

from .sr_carbono import P_SLATER_ORIGINAL, metricas, salvar_hist

# Otimizador escolhido na Fase 2 (ver docs/relatorio): tau abaixo do limite de
# estabilidade do caroço, passo limitado na métrica S e corte espectral para as
# redundâncias da base multi-zeta.
OP_PADRAO = OpcoesSR(tau=0.05, passo_max=0.1, limite="maxabs", reg_rel=1e-2,
                     solver="eigh", corte_espectral=1e-9)

ORDEM = ["M0", "M1", "M2", "M3", "M4", "M5a", "M5", "M6"]
HERDA = {"M1": "M0", "M2": "M1", "M3": "M2", "M4": "M3", "M5a": "M2", "M5": "M3", "M6": "M5"}


def bytes_por_walker(m):
    """Memória de estado de um walker no motor (posições, matrizes, acumuladores)."""
    nu, nd = int(m.spec[1]), int(m.spec[2])
    nmax, ndet, npar = max(nu, nd, 1), m.spec[9].shape[0], m.npar
    estado = 3 * (nu + nd) + 3 * ndet * 2 * nmax * nmax + 4 * ndet
    acum = 4 + 2 * npar + npar * npar
    return 8 * (estado + acum)


def otimizar_modelo(ex, m, p0, op, it1, it2, log, nome):
    arq = ex.caminho(f"opt_{nome}.json")
    if os.path.exists(arq):
        with open(arq, encoding="utf-8") as f:
            d = json.load(f)
        return np.array(d["p"]), d
    t0 = time.perf_counter()
    o1 = replace(op, iters=it1, W=1024, sweeps=400, semente=71, fase=1)
    p1, h1 = otimizar(m, p0, op=o1)
    o2 = replace(op, iters=it2, W=4096, sweeps=400, semente=71, fase=2,
                 tau=op.tau / 2, passo_max=op.passo_max / 2)
    p_ini2 = np.mean([h["params"] for h in h1[-(it1 // 3):]], axis=0)
    p2, h2 = otimizar(m, p_ini2, op=o2)
    salvar_hist(ex.caminho(f"hist_{nome}_1.csv"), h1, m.nomes)
    salvar_hist(ex.caminho(f"hist_{nome}_2.csv"), h2, m.nomes)
    p = np.mean([h["params"] for h in h2[-(it2 // 3):]], axis=0)
    d = dict(p=p.tolist(), nomes=m.nomes, metricas1=metricas(h1, m.nomes),
             metricas2=metricas(h2, m.nomes), tempo_s=time.perf_counter() - t0)
    with open(arq, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    return p, d


def comparar(ex, atomo="C", modelos=None, iters=None, op=OP_PADRAO,
             aval=(16384, 2000), log=print):
    modelos = modelos or ORDEM
    it1 = iters or 200
    it2 = max(it1 // 2, 30)
    otimos = {}
    tabela = {}
    for nome in modelos:
        m = construir(atomo, "M0", jastrow="nenhum") if nome == "M0" else construir_modelo(atomo, nome)
        base = HERDA.get(nome)
        if base in otimos:
            p0 = m.herdar(dict(zip(*otimos[base])))
        else:
            p0 = m.herdar({"z_1s": P_SLATER_ORIGINAL[0], "z_2s": P_SLATER_ORIGINAL[1],
                           "z_2p": P_SLATER_ORIGINAL[2]})
        log(f"[{nome}] {m.descricao}")
        p, dopt = otimizar_modelo(ex, m, p0, op, it1, it2, log, nome)
        otimos[nome] = (m.nomes, p)
        arq = ex.caminho(f"aval_{nome}.json")
        if os.path.exists(arq):
            with open(arq, encoding="utf-8") as f:
                linha = json.load(f)
        else:
            W, sw = aval
            r = rodar(m, p, W, sw, 500, chave(4242, ORDEM.index(nome) if nome in ORDEM else 99),
                      nblocos=sw)
            est = resumo_cadeias(r.blocos)
            linha = dict(modelo=nome, descricao=m.descricao, npar=m.npar, nomes=m.nomes,
                         params=p.tolist(), E=r.E, erro=r.erro, var=r.var, virial=r.virial,
                         aceitacao=r.aceitacao, tau_int=est["tau_int"], ess=est["ess"],
                         erro_tau=est["erro_tau"], ic95=est["ic95"],
                         corr_pct=correlacao_recuperada(r.E, atomo),
                         dist_exato_mHa=1000 * (r.E - ATOMOS[atomo]["E_exato"]),
                         tempo_aval_s=r.tempo, tempo_por_amostra_efetiva_us=1e6 * r.tempo / est["ess"],
                         tempo_otimizacao_s=dopt["tempo_s"], bytes_por_walker=bytes_por_walker(m),
                         W=W, sweeps=sw, falhas=r.falhas,
                         estabilidade=dopt["metricas2"])
            with open(arq, "w", encoding="utf-8") as f:
                json.dump(linha, f, indent=1)
        tabela[nome] = linha
        log(f"    E = {linha['E']:.5f} +- {linha['erro']:.5f}  var = {linha['var']:.3f}  "
            f"corr = {linha['corr_pct']:.1f}%  tau_int = {linha['tau_int']:.2f}  "
            f"npar = {linha['npar']}  t_opt = {linha['tempo_otimizacao_s']:.0f}s")
    ex.salvar_json("modelos.json", tabela)
    return tabela
