"""Construção dos modelos de função de onda (M0 ... M6) como especificações
para o motor Numba (vmc/motor.py).

  M0  Slater, base mínima single-zeta, sem Jastrow
  M1  Slater-Jastrow original: single-zeta + Padé com um beta global
  M2  M1 com beta_paralelo e beta_antiparalelo independentes
  M3  double-zeta (2 primitivos por grupo radial; o 2s ganha um primitivo 1s)
  M4  triple-zeta
  M5  Jastrow expandido (Schmidt-Moskowitz: e-n, e-e, e-e-n) sobre M2/M3
  M6  multideterminante (excitação 2s^2 -> 2p^2 com a simetria do estado)

Os nomes dos parâmetros identificam cada componente, por exemplo
'z_1s', 'z_1s_b', 'c_1s_b', 'beta_par', 'beta_anti', 'sm_2_0_0', 'c_det1'.
"""
from dataclasses import dataclass, field

import numpy as np

from .atomos import ATOMOS, ZETA0

ANG = {"s": 0, "px": 1, "py": 2, "pz": 3, "dxy": 4, "dyz": 5, "dxz": 6,
       "dx2y2": 7, "dz2": 8}
L_DE = {"s": 0, "p": 1, "d": 2, "f": 3}

# Termos de Schmidt-Moskowitz (m, n, k): rb_i^m rb_j^n rb_ij^k (simetrizado).
# Expoente 1 excluído para preservar as cúspides; (0, 0, 0) é constante.
SM_TERMOS = {
    "en": [(2, 0, 0), (3, 0, 0), (4, 0, 0)],
    "ee": [(0, 0, 2), (0, 0, 3), (0, 0, 4)],
    "een": [(2, 2, 0), (2, 0, 2), (2, 2, 2), (3, 0, 2), (2, 0, 3)],
}


def grupo_de(orb):
    """'2px' -> ('2p', 'px');  '1s' -> ('1s', 's');  '3dxy' -> ('3d', 'dxy')."""
    n = int(orb[0])
    resto = orb[1:]
    letra = resto[0]
    ang = "s" if letra == "s" else resto
    return f"{n}{letra}", ang, n, L_DE[letra]


@dataclass
class Modelo:
    atomo: str
    nome: str
    spec: tuple
    nomes: list
    p0: np.ndarray
    minimos: np.ndarray
    descricao: str = ""
    dets: list = field(default_factory=list)

    @property
    def npar(self):
        return len(self.nomes)

    def indice(self, nome):
        return self.nomes.index(nome)

    def com(self, **valores):
        """Cópia de p0 com alguns parâmetros trocados por nome."""
        p = self.p0.copy()
        for k, v in valores.items():
            p[self.indice(k)] = v
        return p

    def herdar(self, outro_nome_valor):
        """p0 com os valores de um dicionário nome -> valor (os que existirem)."""
        p = self.p0.copy()
        for k, v in outro_nome_valor.items():
            if k in self.nomes:
                p[self.indice(k)] = v
        return p


def _dets_padrao(atomo):
    a = ATOMOS[atomo]
    return [(tuple(a["up"]), tuple(a["dn"]), None)]


def dets_excitacao(atomo):
    """Determinantes adicionais com justificativa de simetria (quase-degenerescência
    2s-2p). Devolve a lista completa de (up, dn, nome_do_coeficiente)."""
    base = _dets_padrao(atomo)
    if atomo == "Be":
        # 1S: 2s^2 -> (2px^2 + 2py^2 + 2pz^2)/sqrt(3): um coeficiente comum.
        return base + [(("1s", p), ("1s", p), "c_2p2") for p in ("2px", "2py", "2pz")]
    if atomo == "B":
        # 2P (ML=0 com 2px): 2s^2 2px -> 2px 2py^2 + 2px 2pz^2 (mesmo coeficiente).
        return base + [(("1s", "2px", p), ("1s", p), "c_2p2") for p in ("2py", "2pz")]
    if atomo == "C":
        # 3P, MS=1 com 2px 2py up: 2s^2 -> 2pz^2 dá 1s^2 2p^4 (3P puro com MS=1).
        return base + [(("1s", "2pz", "2px", "2py"), ("1s", "2pz"), "c_2p4")]
    raise ValueError(f"multideterminante ainda não definido para {atomo}")


def construir(atomo, nome="M1", nzeta=1, jastrow="pade1", sm=(), dets=None,
              bsc=1.0, nucleo_no_2s=True):
    """Monta um Modelo. Atalhos: construir_modelo('C', 'M3')."""
    a = ATOMOS[atomo]
    Z, nu, nd = a["Z"], len(a["up"]), len(a["dn"])
    dets = dets or _dets_padrao(atomo)
    nomes, p0, minimos = [], [], []

    def novo(nome_p, valor, minimo=-np.inf):
        nomes.append(nome_p)
        p0.append(valor)
        minimos.append(minimo)
        return len(nomes) - 1

    # conjunto de orbitais = união dos ocupados em todos os determinantes
    orbs = []
    for up, dn, _ in dets:
        for o in up + dn:
            if o not in orbs:
                orbs.append(o)
    orbs.sort(key=lambda o: (int(o[0]), "spdf".index(o[1]), o))
    grupos = []
    for o in orbs:
        g = grupo_de(o)[0]
        if g not in grupos:
            grupos.append(g)

    # primitivos radiais
    fatores = {1: (1.0,), 2: (1.0, 1.8), 3: (1.0, 1.8, 0.6)}[nzeta]
    coef0 = {1: (None,), 2: (None, 0.1), 3: (None, 0.1, 0.05)}[nzeta]
    prim_a, prim_iz, prim_ic, rad_ini = [], [], [], [0]
    z_ultimo_1s = None
    zeta0 = ZETA0[atomo]
    for g in grupos:
        n, l = int(g[0]), L_DE[g[1]]
        z0 = zeta0.get(g, zeta0.get(g[:2], 1.0))
        for q, (fat, c0) in enumerate(zip(fatores, coef0)):
            suf = "" if q == 0 else "_" + "abc"[q]
            iz = novo(f"z_{g}{suf}", z0 * fat, 0.05)
            ic = -1 if c0 is None else novo(f"c_{g}{suf}", c0)
            prim_a.append(n - 1 - l)
            prim_iz.append(iz)
            prim_ic.append(ic)
            if g == "1s":
                z_ultimo_1s = iz
        if nucleo_no_2s and nzeta > 1 and l == 0 and n == 2 and z_ultimo_1s is not None:
            ic = novo(f"c_{g}_1s", 0.0)
            prim_a.append(0)
            prim_iz.append(z_ultimo_1s)
            prim_ic.append(ic)
        rad_ini.append(len(prim_a))

    orb_ang = [ANG[grupo_de(o)[1]] for o in orbs]
    orb_rad = [grupos.index(grupo_de(o)[0]) for o in orbs]

    # determinantes
    nmax = max(nu, nd, 1)
    occ = np.zeros((len(dets), 2, nmax), dtype=np.int64)
    det_ic = []
    coef_idx = {}
    for d, (up, dn, cn) in enumerate(dets):
        assert len(up) == nu and len(dn) == nd, "número de elétrons por spin"
        for j, o in enumerate(up):
            occ[d, 0, j] = orbs.index(o)
        for j, o in enumerate(dn):
            occ[d, 1, j] = orbs.index(o)
        if cn is None:
            det_ic.append(-1)
        else:
            if cn not in coef_idx:
                coef_idx[cn] = novo(cn, 0.0)
            det_ic.append(coef_idx[cn])

    # Jastrow
    jp_par = jp_anti = -1
    if jastrow == "pade1":
        jp_par = jp_anti = novo("beta", 0.5, 0.1)
    elif jastrow == "pade2":
        jp_par = novo("beta_par", 0.5, 0.1)
        jp_anti = novo("beta_anti", 0.5, 0.1)
    elif jastrow != "nenhum":
        raise ValueError(jastrow)
    termos = []
    for bloco in sm:
        termos += SM_TERMOS[bloco]
    sm_ip = [novo(f"sm_{m}_{n}_{k}", 0.0) for m, n, k in termos]

    I = lambda x: np.array(x, dtype=np.int64)  # noqa: E731
    spec = (float(Z), np.int64(nu), np.int64(nd), I(orb_ang), I(orb_rad), I(rad_ini),
            I(prim_a), I(prim_iz), I(prim_ic), occ, I(det_ic), np.int64(jp_par),
            np.int64(jp_anti), I([t[0] for t in termos]), I([t[1] for t in termos]),
            I([t[2] for t in termos]), I(sm_ip), float(bsc))
    desc = (f"{atomo} {nome}: {nzeta}-zeta, Jastrow={jastrow}, SM={'+'.join(sm) or '-'}, "
            f"{len(dets)} det(s), {len(nomes)} parâmetros")
    return Modelo(atomo, nome, spec, nomes, np.array(p0), np.array(minimos), desc,
                  dets=list(dets))


PRESETS = {
    "M0": dict(nzeta=1, jastrow="nenhum"),
    "M1": dict(nzeta=1, jastrow="pade1"),
    "M2": dict(nzeta=1, jastrow="pade2"),
    "M3": dict(nzeta=2, jastrow="pade2"),
    "M4": dict(nzeta=3, jastrow="pade2"),
    "M5": dict(nzeta=2, jastrow="pade2", sm=("en", "ee", "een")),
    "M5a": dict(nzeta=1, jastrow="pade2", sm=("en", "ee", "een")),
    "M6": dict(nzeta=2, jastrow="pade2", sm=("en", "ee", "een"), multidet=True),
}


def construir_modelo(atomo, nome):
    opc = dict(PRESETS[nome])
    if opc.pop("multidet", False):
        opc["dets"] = dets_excitacao(atomo)
    return construir(atomo, nome, **opc)
