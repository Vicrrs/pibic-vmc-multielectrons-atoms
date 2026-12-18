"""Testes de validação numérica e física do motor VMC geral (vmc/)."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vmc import motor  # noqa: E402
from vmc.execucao import chave, rodar  # noqa: E402
from vmc.modelos import construir, construir_modelo, dets_excitacao  # noqa: E402


def params_aleatorios(m, rng):
    """Parâmetros fisicamente razoáveis, com termos de Jastrow e coeficientes não nulos."""
    p = m.p0.copy()
    for i, n in enumerate(m.nomes):
        if n.startswith("sm_"):
            p[i] = rng.uniform(-0.3, 0.3)
        elif n.startswith("c_"):
            p[i] = rng.uniform(-0.3, 0.3)
        elif n.startswith("beta"):
            p[i] = rng.uniform(0.4, 1.2)
    return p


def lap_numerico(pos, p, spec, h=1e-4):
    lp0, sg0 = motor.log_psi(pos, p, spec)
    lap = 0.0
    for i in range(pos.shape[0]):
        for c in range(3):
            for s in (1.0, -1.0):
                q = pos.copy()
                q[i, c] += s * h
                lp, sg = motor.log_psi(q, p, spec)
                lap += sg * sg0 * math.exp(lp - lp0)
            lap -= 2.0
    return lap / (h * h)


def potencial(pos, Z):
    V = -Z * np.sum(1.0 / np.linalg.norm(pos, axis=1))
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            V += 1.0 / np.linalg.norm(pos[i] - pos[j])
    return V


CASOS = [("He", "M1"), ("Li", "M2"), ("Be", "M3"), ("C", "M1"), ("C", "M3"), ("C", "M4"),
         ("C", "M5"), ("C", "M6"), ("N", "M5a"), ("Ne", "M5"), ("Be", "M6"), ("B", "M6")]


@pytest.mark.parametrize("atomo,nome", CASOS)
def test_energia_local_e_derivadas_vs_diferencas_finitas(atomo, nome):
    m = construir_modelo(atomo, nome)
    rng = np.random.default_rng(3)
    p = params_aleatorios(m, rng)
    N = int(m.spec[1] + m.spec[2])
    for _ in range(5):
        pos = rng.normal(scale=0.9, size=(N, 3))
        el, tl, vl, O = motor.energia_local_direta(pos, p, m.spec)
        e_num = -0.5 * lap_numerico(pos, p, m.spec) + potencial(pos, m.spec[0])
        assert abs(el - e_num) <= 2e-5 * max(1.0, abs(el))
        assert abs(vl - potencial(pos, m.spec[0])) < 1e-10
        h = 1e-6
        for k in range(m.npar):
            pp, pm = p.copy(), p.copy()
            pp[k] += h
            pm[k] -= h
            o_num = (motor.log_psi(pos, pp, m.spec)[0] - motor.log_psi(pos, pm, m.spec)[0]) / (2 * h)
            assert abs(o_num - O[k]) <= 1e-5 * max(1.0, abs(O[k])), m.nomes[k]


def test_hidrogenio_exato():
    """psi = exp(-r) é autofunção: E_L = -1/2 em toda configuração, variância zero."""
    m = construir("H", "M0", jastrow="nenhum")
    p = m.com(z_1s=1.0)
    rng = np.random.default_rng(0)
    for _ in range(20):
        el = motor.energia_local_direta(rng.normal(size=(1, 3)) * 2, p, m.spec)[0]
        assert abs(el + 0.5) < 1e-12
    r = rodar(m, p, 64, 100, 50, 1)
    assert abs(r.E + 0.5) < 1e-12 and r.var < 1e-20


@pytest.mark.parametrize("zeta,exato", [(27 / 16, -(27 / 16) ** 2), (2.0, -2.75)])
def test_helio_sem_jastrow_analitico(zeta, exato):
    """E(zeta) = zeta^2 - 2 Z zeta + 5 zeta / 8 para dois elétrons 1s."""
    m = construir("He", "M0", jastrow="nenhum")
    r = rodar(m, m.com(z_1s=zeta), 512, 400, 200, chave(5))
    assert abs(r.E - exato) < 4 * r.erro
    if zeta == 27 / 16:  # mínimo variacional: teorema do virial exato (-V/T = 2)
        assert abs(r.virial - 2.0) < 0.01


@pytest.mark.parametrize("atomo,nome", [("C", "M6"), ("Ne", "M5"), ("N", "M3")])
def test_antissimetria_mesmo_spin(atomo, nome):
    m = construir_modelo(atomo, nome)
    p = params_aleatorios(m, np.random.default_rng(1))
    N, nu = int(m.spec[1] + m.spec[2]), int(m.spec[1])
    pos = np.random.default_rng(2).normal(size=(N, 3))
    lp, sg = motor.log_psi(pos, p, m.spec)
    for i, j in [(0, 1), (0, nu - 1), (nu, N - 1)]:
        if i == j:
            continue
        q = pos.copy()
        q[[i, j]] = q[[j, i]]
        lq, sq = motor.log_psi(q, p, m.spec)
        assert abs(lq - lp) < 1e-10 and sq == -sg


def rot(eixo, ang):
    eixo = np.asarray(eixo, float) / np.linalg.norm(eixo)
    K = np.array([[0, -eixo[2], eixo[1]], [eixo[2], 0, -eixo[0]], [-eixo[1], eixo[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


@pytest.mark.parametrize("atomo,nome,eixo", [("Ne", "M5", (1, 2, 3)), ("Be", "M6", (0.3, -1, 2)),
                                             ("N", "M5a", (2, -1, 1)), ("C", "M6", (0, 0, 1))])
def test_invariancia_rotacional(atomo, nome, eixo):
    """Ne, Be e N (camadas s/p semipreenchidas com spin alinhado) são invariantes por
    qualquer rotação; o C (componente ML=0 de 3P) só por rotações em torno de z."""
    m = construir_modelo(atomo, nome)
    p = params_aleatorios(m, np.random.default_rng(4))
    N = int(m.spec[1] + m.spec[2])
    pos = np.random.default_rng(5).normal(size=(N, 3))
    R = rot(eixo, 0.77)
    lp = motor.log_psi(pos, p, m.spec)[0]
    lq = motor.log_psi(pos @ R.T, p, m.spec)[0]
    assert abs(lp - lq) < 1e-10
    e1 = motor.energia_local_direta(pos, p, m.spec)[0]
    e2 = motor.energia_local_direta(pos @ R.T, p, m.spec)[0]
    assert abs(e1 - e2) < 1e-9 * max(1, abs(e1))


def test_cuspide_eletron_eletron():
    """Média esférica de d ln Psi / d r_ij em r_ij -> 0: 1/2 (spins opostos)."""
    m = construir_modelo("C", "M5")
    p = params_aleatorios(m, np.random.default_rng(6))
    rng = np.random.default_rng(7)
    N, nu = int(m.spec[1] + m.spec[2]), int(m.spec[1])
    pos = rng.normal(size=(N, 3))
    h = 1e-6
    dirs = rng.normal(size=(400, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    q = pos.copy()
    q[nu] = q[0]
    l0 = motor.log_psi(q, p, m.spec)[0]
    s = 0.0
    for d in dirs:
        q2 = q.copy()
        q2[nu] = q[0] + h * d
        q3 = q.copy()
        q3[nu] = q[0] - h * d
        s += (motor.log_psi(q2, p, m.spec)[0] + motor.log_psi(q3, p, m.spec)[0] - 2 * l0) / (2 * h)
    assert abs(s / len(dirs) - 0.5) < 1e-3


def test_termos_sm_nao_alteram_cuspide_nuclear():
    """Sem bico (kink) em r_i = 0: [J(h d) + J(-h d) - 2 J(0)] / h -> 0 para os termos SM.
    Um termo linear em |r_i| daria um valor finito (alteraria a cúspide de Kato)."""
    m = construir_modelo("C", "M5a")
    p = params_aleatorios(m, np.random.default_rng(8))
    p0 = p.copy()
    p0[[i for i, n in enumerate(m.nomes) if n.startswith("sm_")]] = 0.0
    N = int(m.spec[1] + m.spec[2])
    pos = np.random.default_rng(9).normal(size=(N, 3))
    pos[2] = 0.0
    h = 1e-5

    def kink(pp, d):
        q1, q2 = pos.copy(), pos.copy()
        q1[2], q2[2] = h * d, -h * d
        return (motor.log_jastrow(q1, pp, m.spec) + motor.log_jastrow(q2, pp, m.spec)
                - 2 * motor.log_jastrow(pos, pp, m.spec)) / h
    dif = [kink(p, d) - kink(p0, d) for d in np.eye(3)]
    assert max(abs(x) for x in dif) < 1e-3


def test_sherman_morrison_estavel_e_recomposicao():
    m = construir_modelo("C", "M6")
    p = params_aleatorios(m, np.random.default_rng(10))
    r = rodar(m, p, 64, 400, 100, chave(9), recompor=20)
    assert r.falhas == 0
    assert r.desvio_max < 1e-9


def test_reproducao_bit_a_bit_e_sementes_legado():
    import vmc_atomos_slater_jastrow_numba as L
    m = construir_modelo("C", "M1")
    p = np.array([5.85, 1.83, 1.81, 0.95])
    a = rodar(m, p, 128, 100, 300, 11)
    b = rodar(m, p, 128, 100, 300, 11)
    assert np.array_equal(a.E_w, b.E_w)
    leg = L.rodar("C", p, 1.0, 128, 100, semente=11)
    assert abs(a.E - leg.E) < 1e-9
    c = rodar(m, p, 128, 100, 300, 12)
    assert not np.array_equal(a.E_w, c.E_w)


def test_chaves_sem_sobreposicao():
    ks = sorted(chave(1, f, it) for f in range(3) for it in range(2000))
    gaps = np.diff(np.array(ks, dtype=object)).astype(float)
    assert min(gaps) > 1 << 20      # muito maior que qualquer número de walkers


def test_singularidade_detectada():
    m = construir_modelo("C", "M1")
    pos = np.random.default_rng(1).normal(size=(6, 3))
    pos[1] = pos[0]                  # dois elétrons up no mesmo ponto: det = 0
    lp, sg = motor.log_psi(pos, m.p0, m.spec)
    assert sg == 0.0 or not np.isfinite(lp)
    A = np.ones((2, 2))
    _, s = motor.inverter(A, np.zeros((2, 2)), 2, np.zeros((2, 4)))
    assert s == 0.0


def test_dets_excitacao_simetria():
    for at in ("Be", "B", "C"):
        dets = dets_excitacao(at)
        assert len(dets) >= 2
