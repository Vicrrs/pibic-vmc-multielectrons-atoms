"""Stochastic Reconfiguration (SR) configurável, com diagnóstico por iteração.

Atualização:  dp = -tau_t (S + eps_rel diag(S) + eps_abs I)^-1 f,
  f_p  = <E_L O_p> - <E_L><O_p>  (metade do gradiente da energia)
  S_pq = <O_p O_q> - <O_p><O_q>  (métrica de Fubini-Study / tensor de Fisher)

Perto do mínimo, E ~ E* + 1/2 d^T H d e a iteração é d_{t+1} = (I - tau/2 S^-1 H) d_t.
Ela é estável só se tau * lambda_max(S^-1 H) / 2 < 2. Para um parâmetro que mistura
um estado excitado com energia de excitação Delta, H ~ 2 Delta S; o caroço 1s tem
Delta grande, logo exige tau pequeno (ver docs/relatorio).

Opções:
  solver   'solve' | 'cholesky' | 'eigh' (corte espectral) | 'svd' | 'pinv'
  limite   'maxabs' (original: reescala para max|dp| <= passo_max)
           'metrica' (região de confiança: dp^T S dp <= passo_max^2) | 'nenhum'
  agenda   'const' | 'exp' (tau0 g^t) | 'inv' (tau0 / (1 + t / t0)) |
           'pot' (tau0 (1 + t)^-alfa) | 'oscil' (reduz tau por componente quando
           o sinal de dp alterna; Rprop-like) | 'oscil_global'
"""
from dataclasses import dataclass, asdict

import numpy as np

from .execucao import rodar, chave as chave_rodada


@dataclass
class OpcoesSR:
    iters: int = 60
    W: int = 1024
    sweeps: int = 400
    aquec: int = 300
    tau: float = 0.2
    passo_max: float = 0.1
    limite: str = "maxabs"
    reg_rel: float = 1e-2
    reg_abs: float = 1e-6
    solver: str = "solve"
    corte_espectral: float = 1e-10
    agenda: str = "const"
    gama: float = 0.99          # exp
    t0: float = 50.0            # inv
    alfa: float = 0.5           # pot
    fator_oscil: float = 0.5    # oscil: multiplica tau_p quando dp_p troca de sinal
    fator_cresce: float = 1.05  # oscil: multiplica tau_p quando mantém o sinal
    tau_min: float = 1e-4
    sementes: str = "indep"     # 'indep' ou 'legado' (semente_legado + it)
    semente: int = 1
    semente_legado: int = 500
    fase: int = 0


def resolver(S, f, solver, corte):
    if solver == "solve":
        return np.linalg.solve(S, f), np.nan
    if solver == "cholesky":
        Lc = np.linalg.cholesky(S)
        y = np.linalg.solve(Lc, f)
        return np.linalg.solve(Lc.T, y), np.nan
    if solver == "eigh":
        lam, V = np.linalg.eigh(S)
        mask = lam > corte * lam.max()
        x = V[:, mask] @ ((V[:, mask].T @ f) / lam[mask])
        return x, float((~mask).sum())
    if solver in ("svd", "pinv"):
        U_, s, Vt = np.linalg.svd(S)
        mask = s > corte * s.max()
        x = Vt[mask].T @ ((U_[:, mask].T @ f) / s[mask])
        return x, float((~mask).sum())
    raise ValueError(solver)


def otimizar(modelo, p0, ativos=None, op=None, registrar=None):
    """Devolve (p_final_ultima, historico). historico: lista de dicionários com
    diagnósticos por iteração. registrar(it, linha) é chamado a cada iteração."""
    op = op or OpcoesSR()
    p = np.array(p0, dtype=np.float64)
    ativos = list(range(len(p))) if ativos is None else list(ativos)
    na = len(ativos)
    tau_p = np.full(na, op.tau)
    dp_ant = np.zeros(na)
    hist = []
    for it in range(op.iters):
        if op.sementes == "legado":
            ch = op.semente_legado + it
        else:
            ch = chave_rodada(op.semente, op.fase, it)
        res = rodar(modelo, p, op.W, op.sweeps, op.aquec, ch)
        Sa = res.S[np.ix_(ativos, ativos)]
        fa = res.f[ativos]
        lam = np.linalg.eigvalsh(Sa)
        Sr = Sa + op.reg_rel * np.diag(np.diag(Sa)) + op.reg_abs * np.eye(na)
        lam_r = np.linalg.eigvalsh(Sr)

        # taxa de aprendizagem da iteração
        if op.agenda == "const":
            tau_t = np.full(na, op.tau)
        elif op.agenda == "exp":
            tau_t = np.full(na, max(op.tau * op.gama ** it, op.tau_min))
        elif op.agenda == "inv":
            tau_t = np.full(na, op.tau / (1.0 + it / op.t0))
        elif op.agenda == "pot":
            tau_t = np.full(na, op.tau * (1.0 + it) ** (-op.alfa))
        elif op.agenda in ("oscil", "oscil_global"):
            tau_t = tau_p.copy()
        else:
            raise ValueError(op.agenda)

        x, ncortes = resolver(Sr, fa, op.solver, op.corte_espectral)
        dp = -tau_t * x
        if op.agenda == "oscil_global":
            # mesma direção natural, escala única
            dp = -tau_t[0] * x
        bruto = dp.copy()
        saturou = False
        if op.limite == "maxabs":
            maior = np.max(np.abs(dp))
            if maior > op.passo_max:
                dp *= op.passo_max / maior
                saturou = True
        elif op.limite == "metrica":
            q = float(np.sqrt(max(dp @ Sa @ dp, 0.0)))
            if q > op.passo_max:
                dp *= op.passo_max / q
                saturou = True
        # adaptação para a próxima iteração
        if op.agenda == "oscil":
            troca = np.sign(dp) * np.sign(dp_ant) < 0
            tau_p = np.where(troca, tau_p * op.fator_oscil,
                             np.minimum(tau_p * op.fator_cresce, op.tau))
            tau_p = np.maximum(tau_p, op.tau_min)
        elif op.agenda == "oscil_global":
            troca = np.dot(dp, dp_ant) < 0
            tau_p = np.full(na, max(tau_p[0] * (op.fator_oscil if troca else op.fator_cresce),
                                    op.tau_min))
            tau_p = np.minimum(tau_p, op.tau)
        dp_ant = dp.copy()

        linha = dict(it=it, E=res.E, erro=res.erro, var=res.var, virial=res.virial,
                     aceitacao=res.aceitacao, falhas=res.falhas,
                     params=p.copy(), f=res.f.copy(), erro_f=res.erro_f.copy(),
                     norma_f=float(np.linalg.norm(fa)),
                     cond_S=float(lam.max() / max(lam.min(), 1e-300)),
                     cond_Sreg=float(lam_r.max() / lam_r.min()),
                     autoval_S=lam.copy(), norma_dp=float(np.linalg.norm(dp)),
                     norma_dp_bruto=float(np.linalg.norm(bruto)),
                     norma_metrica=float(np.sqrt(max(dp @ Sa @ dp, 0.0))),
                     saturou=saturou, tau=tau_t.copy(), cortes=ncortes,
                     dp=np.zeros(len(p)), tempo=res.tempo)
        linha["dp"][ativos] = dp
        hist.append(linha)
        if registrar:
            registrar(it, linha)
        p[ativos] += dp
        p = np.maximum(p, modelo.minimos)
    return p, hist


def candidatos(hist, p_final, ema=0.9, janela=10):
    """Configurações finais candidatas a partir da trajetória de parâmetros."""
    P = np.array([h["params"] for h in hist] + [p_final])
    n = len(hist)
    c = {"ultima": p_final,
         "media_terco": P[-(n // 3):].mean(axis=0),
         "media_movel": P[-janela:].mean(axis=0)}
    e = P[0].copy()
    for x in P[1:]:
        e = ema * e + (1 - ema) * x
    c["ema"] = e
    return c


def opcoes_dict(op):
    return asdict(op)
