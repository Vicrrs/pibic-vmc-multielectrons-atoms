"""Análise estatística de séries Monte Carlo.

* blocking (Flyvbjerg & Petersen, J. Chem. Phys. 91, 461 (1989));
* tempo de autocorrelação integrado com janela automática de Sokal
  (A. Sokal, "Monte Carlo methods in statistical mechanics", 1997), c = 5;
* tamanho efetivo da amostra ESS = n / (2 tau_int), com tau_int = 1/2 + sum rho(t);
* intervalos de confiança de 95% (t de Student entre cadeias independentes).
"""
import math

import numpy as np
from scipy import stats


def blocking(x):
    """Erro padrão da média em função do nível de blocagem.
    Devolve (níveis, erros, erros_do_erro, erro_no_plateau)."""
    x = np.asarray(x, dtype=float)
    erros, ee = [], []
    while len(x) >= 32:
        n = len(x)
        s = x.std(ddof=1) / math.sqrt(n)
        erros.append(s)
        ee.append(s / math.sqrt(2 * (n - 1)))
        x = 0.5 * (x[: n // 2 * 2: 2] + x[1: n // 2 * 2: 2])
    erros, ee = np.array(erros), np.array(ee)
    # plateau: primeiro nível cujo erro é compatível (1 sigma) com todos os seguintes
    plat = erros[-1] if len(erros) else float("nan")
    for i in range(len(erros)):
        if np.all(np.abs(erros[i:] - erros[i]) <= ee[i:] + ee[i]):
            plat = erros[i]
            break
    return np.arange(len(erros)), erros, ee, plat


def autocorrelacao(series):
    """rho(t) médio de várias cadeias (linhas de `series`), normalizado por cadeia."""
    s = np.atleast_2d(np.asarray(series, dtype=float))
    s = s - s.mean(axis=1, keepdims=True)
    n = s.shape[1]
    f = np.fft.rfft(s, 2 * n, axis=1)
    ac = np.fft.irfft(f * np.conj(f), axis=1)[:, :n]
    ac = ac.mean(axis=0) / np.arange(n, 0, -1)
    return ac / ac[0]


def tau_integrado(series, c=5.0):
    """tau_int = 1/2 + sum_{t=1}^{M} rho(t), com M = menor janela tal que M >= c tau."""
    rho = autocorrelacao(series)
    tau = 0.5
    for M in range(1, len(rho)):
        tau += rho[M]
        if M >= c * tau:
            return tau, M
    return tau, len(rho) - 1


def resumo_cadeias(series):
    """Estatística de W cadeias independentes, cada uma com n médias de bloco.
    Devolve média, erro entre cadeias, erro por blocking da série média, tau_int
    (em blocos), ESS e IC 95%."""
    s = np.atleast_2d(np.asarray(series, dtype=float))
    W, n = s.shape
    medias = s.mean(axis=1)
    m = float(medias.mean())
    erro = float(medias.std(ddof=1) / math.sqrt(W))
    tau, janela = tau_integrado(s)
    ess = W * n / (2 * tau)
    var = s.var(ddof=1)
    erro_tau = math.sqrt(var / ess)
    t = stats.t.ppf(0.975, W - 1)
    return dict(media=m, erro=erro, erro_tau=erro_tau, tau_int=tau, janela=janela,
                ess=ess, n_total=W * n, ic95=(m - t * erro, m + t * erro))


def ic95(media, erro, gl=None):
    q = 1.959963984540054 if gl is None else stats.t.ppf(0.975, gl)
    return media - q * erro, media + q * erro
