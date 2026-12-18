"""Execução do motor e redução das medidas (médias, erros, gradiente e matriz S)."""
import math
import time

import numpy as np

from . import motor

M64 = (1 << 64) - 1


def splitmix_py(z):
    z = (z + 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def chave(semente, *componentes):
    """Chave de 64 bits para uma rodada identificada por (semente, fase, iteração...).
    Chaves diferentes geram faixas splitmix(chave + w) disjuntas na prática
    (sobreposição exige |chave1 - chave2| < W num espaço de 2^64)."""
    z = splitmix_py(semente & M64)
    for c in componentes:
        z = splitmix_py((z ^ (c & M64)) & M64)
    return z


class Resultado:
    def __init__(self, saida, W, sweeps, t):
        (E_w, E2_w, T_w, V_w, O_w, EO_w, OO_w, ac_w, falhas_w, desvio_w, blk) = saida
        ok = np.isfinite(E_w)
        self.W_validos = int(ok.sum())
        self.falhas = float(falhas_w.sum())
        self.desvio_max = float(desvio_w.max())
        E_w, E2_w, T_w, V_w = E_w[ok], E2_w[ok], T_w[ok], V_w[ok]
        O_w, EO_w, OO_w = O_w[ok], EO_w[ok], OO_w[ok]
        W = self.W_validos
        self.W, self.sweeps, self.tempo = W, sweeps, t
        self.E_w = E_w
        self.E = float(E_w.mean())
        self.erro = float(E_w.std(ddof=1) / math.sqrt(W))
        self.var = float(E2_w.mean() - self.E ** 2)
        self.T = float(T_w.mean())
        self.V = float(V_w.mean())
        self.virial = -self.V / self.T
        self.aceitacao = float(ac_w[ok].mean())
        Om = O_w.mean(axis=0)
        self.Om = Om
        self.f = EO_w.mean(axis=0) - self.E * Om
        self.S = OO_w.mean(axis=0) - np.outer(Om, Om)
        # erro padrão de f entre walkers (cadeias independentes)
        fw = EO_w - E_w[:, None] * Om[None, :] - self.E * (O_w - Om[None, :])
        self.erro_f = fw.std(axis=0, ddof=1) / math.sqrt(W)
        self.blocos = blk[ok] if blk.shape[1] > 1 or blk.any() else None

    def resumo(self):
        return dict(E=self.E, erro=self.erro, var=self.var, virial=self.virial,
                    aceitacao=self.aceitacao, W=self.W, sweeps=self.sweeps,
                    falhas=self.falhas, desvio_max=self.desvio_max, tempo_s=self.tempo)


def rodar(modelo, params, W, sweeps, aquec=300, chave_=2026, nblocos=0, recompor=0):
    params = np.ascontiguousarray(params, dtype=np.float64)
    t0 = time.perf_counter()
    saida = motor.vmc(params, modelo.spec, W, sweeps, aquec, np.uint64(chave_),
                      nblocos, recompor)
    return Resultado(saida, W, sweeps, time.perf_counter() - t0)
