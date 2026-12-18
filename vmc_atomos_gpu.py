#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VMC Slater-Jastrow de átomos leves (He até Ne) na GPU - Numba CUDA
==================================================================
Porta para a GPU o laço do prange de vmc_atomos_slater_jastrow_numba.vmc():
1 thread = 1 walker. A física NÃO é reescrita: o kernel chama as mesmas funções
@njit da versão CPU (orbital, inverter, montar, energia_local, coef_cusp), que o
Numba compila também para a GPU. Com a mesma semente, CPU e GPU fazem as mesmas
contas; só o arredondamento de exp/log/sqrt pode diferir no último bit.

O que muda em relação à CPU:
  * vetores de trabalho por walker: np.empty -> cuda.local.array, de tamanho fixo
    (até 10 elétrons, 5 orbitais por spin, 4 parâmetros: suficiente para o Ne);
  * histogramas: um só por átomo na memória da GPU, somado com cuda.atomic.add
    (W x nbins por walker não caberia na memória com muitos walkers).

Uso:
  import vmc_atomos_gpu
  saida = vmc_atomos_gpu.vmc(...)        # mesmos argumentos e saída que vmc_atomos...vmc()
ou, no script principal, VMC_BACKEND=gpu python vmc_atomos_slater_jastrow_numba.py

Sem GPU, NUMBA_ENABLE_CUDASIM=1 roda no simulador (muito lento: só para testes).
"""
import math
import os
import warnings

import numpy as np
from numba import cuda, uint64

import vmc_atomos_slater_jastrow_numba as cpu
from vmc_atomos_slater_jastrow_numba import (U, aleatorio, coef_cusp, energia_local,
                                             inverter, montar, orbital, semente_inicial)

SIMULADOR = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
if SIMULADOR:
    # O simulador roda o kernel em Python puro e não consegue passar os seus vetores
    # para funções @njit compiladas: usamos as versões Python originais (.py_func).
    aleatorio, coef_cusp, energia_local, inverter, montar, orbital, semente_inicial = (
        f.py_func for f in (aleatorio, coef_cusp, energia_local, inverter, montar,
                            orbital, semente_inicial))
warnings.filterwarnings("ignore", "overflow encountered", RuntimeWarning)  # RNG mod 2^64

NE_MAX = 10       # elétrons
NO_MAX = 5        # orbitais por spin
NO_MAX2 = 10      # 2 * NO_MAX (área de trabalho do Gauss-Jordan; o CUDA exige constante)
NP_MAX = 4        # parâmetros (3 zetas + beta)
TPB = 64          # threads por bloco (kernel pesado em registradores/memória local)


@cuda.jit
def _kernel(Z, nu, nd, tipos, izeta, params, fj, sweeps, aquec, semente, nbins, dr, dr12,
            E_w, E2_w, T_w, V_w, O_w, EO_w, OO_w, ac_w, h_r, h_par, h_anti):
    w = cuda.grid(1)
    if w >= E_w.size:
        return
    N = nu + nd
    npar = params.shape[0]

    pos = cuda.local.array((NE_MAX, 3), dtype=np.float64)
    A = cuda.local.array((2, NO_MAX, NO_MAX), dtype=np.float64)
    Ainv = cuda.local.array((2, NO_MAX, NO_MAX), dtype=np.float64)
    T = cuda.local.array((NO_MAX, NO_MAX2), dtype=np.float64)
    O = cuda.local.array(NP_MAX, dtype=np.float64)
    sO = cuda.local.array(NP_MAX, dtype=np.float64)
    sEO = cuda.local.array(NP_MAX, dtype=np.float64)
    sOO = cuda.local.array((NP_MAX, NP_MAX), dtype=np.float64)
    linha = cuda.local.array(NO_MAX, dtype=np.float64)
    passo = cuda.local.array(NE_MAX, dtype=np.float64)
    ac_e = cuda.local.array(NE_MAX, dtype=np.float64)
    for i in range(NE_MAX):
        passo[i] = 1.0
        ac_e[i] = 0.0
    for a1 in range(NP_MAX):
        sO[a1] = 0.0
        sEO[a1] = 0.0
        for a2 in range(NP_MAX):
            sOO[a1, a2] = 0.0
    for sp in range(2):
        for k in range(NO_MAX):
            for j in range(NO_MAX):
                A[sp, k, j] = 0.0
                Ainv[sp, k, j] = 0.0

    s = semente_inicial(U(semente) + U(w))
    for i in range(N):
        for c in range(3):
            s, u = aleatorio(s)
            pos[i, c] = 2.0 * u - 1.0
    montar(pos, nu, nd, tipos, izeta, params, A, Ainv, T)
    beta = params[npar - 1]

    sE = 0.0
    sE2 = 0.0
    sT = 0.0
    sV = 0.0
    aceitos = 0
    for p in range(aquec + sweeps):
        for i in range(N):
            sp = 0 if i < nu else 1
            n = nu if sp == 0 else nd
            k = i if sp == 0 else i - nu
            s, u = aleatorio(s)
            nx = pos[i, 0] + passo[i] * (2.0 * u - 1.0)
            s, u = aleatorio(s)
            ny = pos[i, 1] + passo[i] * (2.0 * u - 1.0)
            s, u = aleatorio(s)
            nz = pos[i, 2] + passo[i] * (2.0 * u - 1.0)

            R = 0.0
            for j in range(n):
                linha[j] = orbital(tipos[j], params[izeta[j]], nx, ny, nz)[0]
                R += linha[j] * Ainv[sp, j, k]

            dJ = 0.0
            for l in range(N):
                if l == i:
                    continue
                a = coef_cusp(i, l, nu, fj)
                dx = nx - pos[l, 0]
                dy = ny - pos[l, 1]
                dz = nz - pos[l, 2]
                rn = math.sqrt(dx * dx + dy * dy + dz * dz)
                dx = pos[i, 0] - pos[l, 0]
                dy = pos[i, 1] - pos[l, 1]
                dz = pos[i, 2] - pos[l, 2]
                ro = math.sqrt(dx * dx + dy * dy + dz * dz)
                dJ += a * (rn / (1.0 + beta * rn) - ro / (1.0 + beta * ro))

            s, u = aleatorio(s)
            if R != 0.0 and u > 0.0 and math.log(u) < 2.0 * (math.log(abs(R)) + dJ):
                pos[i, 0] = nx
                pos[i, 1] = ny
                pos[i, 2] = nz
                for j in range(n):
                    A[sp, k, j] = linha[j]
                inverter(A[sp], Ainv[sp], n, T)
                ac_e[i] += 1.0
                if p >= aquec:
                    aceitos += 1

        if p < aquec:
            if (p + 1) % 10 == 0:
                for i in range(N):
                    taxa = ac_e[i] / 10.0
                    passo[i] *= min(2.0, max(0.5, (taxa + 0.02) / 0.5))
                    ac_e[i] = 0.0
            if p == aquec - 1:
                montar(pos, nu, nd, tipos, izeta, params, A, Ainv, T)
            continue

        el, tl, vl = energia_local(pos, nu, nd, Z, tipos, izeta, params, fj, Ainv, O)
        sE += el
        sE2 += el * el
        sT += tl
        sV += vl
        for a1 in range(npar):
            sO[a1] += O[a1]
            sEO[a1] += el * O[a1]
            for a2 in range(npar):
                sOO[a1, a2] += O[a1] * O[a2]
        if nbins > 0:
            for i in range(N):
                r = math.sqrt(pos[i, 0] ** 2 + pos[i, 1] ** 2 + pos[i, 2] ** 2)
                b = int(r / dr)
                if b < nbins:
                    cuda.atomic.add(h_r, b, 1.0)
                for l in range(i + 1, N):
                    dx = pos[i, 0] - pos[l, 0]
                    dy = pos[i, 1] - pos[l, 1]
                    dz = pos[i, 2] - pos[l, 2]
                    b = int(math.sqrt(dx * dx + dy * dy + dz * dz) / dr12)
                    if b < nbins:
                        if (i < nu) == (l < nu):
                            cuda.atomic.add(h_par, b, 1.0)
                        else:
                            cuda.atomic.add(h_anti, b, 1.0)

    E_w[w] = sE / sweeps
    E2_w[w] = sE2 / sweeps
    T_w[w] = sT / sweeps
    V_w[w] = sV / sweeps
    for a1 in range(npar):
        O_w[w, a1] = sO[a1] / sweeps
        EO_w[w, a1] = sEO[a1] / sweeps
        for a2 in range(npar):
            OO_w[w, a1, a2] = sOO[a1, a2] / sweeps
    ac_w[w] = aceitos / (sweeps * N)


def vmc(Z, nu, nd, tipos, izeta, params, fj, W, sweeps, aquec, semente, nbins, rmax, r12max):
    """Mesma assinatura e mesma saída de vmc_atomos_slater_jastrow_numba.vmc()."""
    npar = params.shape[0]
    if nu + nd > NE_MAX or max(nu, nd) > NO_MAX or npar > NP_MAX:
        raise ValueError("átomo grande demais para os tamanhos fixos do kernel")
    E_w, E2_w, T_w, V_w, ac_w = (cuda.device_array(W) for _ in range(5))
    O_w = cuda.device_array((W, npar))
    EO_w = cuda.device_array((W, npar))
    OO_w = cuda.device_array((W, npar, npar))
    h = [cuda.to_device(np.zeros(max(nbins, 1))) for _ in range(3)]
    tpb = min(TPB, W)
    _kernel[(W + tpb - 1) // tpb, tpb](
        Z, nu, nd, cuda.to_device(tipos), cuda.to_device(izeta), cuda.to_device(params),
        fj, sweeps, aquec, U(semente), nbins, rmax / nbins, r12max / nbins,
        E_w, E2_w, T_w, V_w, O_w, EO_w, OO_w, ac_w, h[0], h[1], h[2])
    hr, hp, ha = (x.copy_to_host()[:nbins] for x in h)
    return (E_w.copy_to_host(), E2_w.copy_to_host(), T_w.copy_to_host(), V_w.copy_to_host(),
            O_w.copy_to_host(), EO_w.copy_to_host(), OO_w.copy_to_host(), ac_w.copy_to_host(),
            hr, hp, ha)


def rodar(nome, params, fj, W, sweeps, semente=2026, aquec=cpu.AQUEC,
          nbins=200, rmax=5.0, r12max=8.0):
    """Igual a vmc_atomos_slater_jastrow_numba.rodar(), mas na GPU."""
    at = cpu.ATOMOS[nome]
    tipos, izeta = cpu.tipos_e_grupos(at)
    saida = vmc(float(at["Z"]), at["nu"], at["nd"], tipos, izeta,
                np.asarray(params, dtype=np.float64),
                float(fj), W, sweeps, aquec, semente, nbins, rmax, r12max)
    return cpu.Resultado(saida, at, W, sweeps, nbins, rmax, r12max)


if __name__ == "__main__":
    # teste rápido: Li com poucos walkers, CPU x GPU com a mesma semente
    p = [2.839, 0.711, 0.592]
    W, sw = (8, 10) if SIMULADOR else (1024, 500)
    rc = cpu.rodar("Li", p, 1.0, W, sw, aquec=20)
    rg = rodar("Li", p, 1.0, W, sw, aquec=20)
    print(f"Li  CPU: {rc.E:.6f} +- {rc.erro:.6f}   GPU: {rg.E:.6f} +- {rg.erro:.6f}")
