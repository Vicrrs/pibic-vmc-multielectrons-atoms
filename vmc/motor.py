"""Motor VMC geral (Numba, CPU): Slater(-multideterminante)-Jastrow para átomos.

Generaliza vmc_atomos_slater_jastrow_numba.py (que continua intacto como
referência experimental). Diferenças em relação ao original:

  * orbitais tipo Slater gerais  phi(r) = S_lm(x, y, z) f(r),
        f(r) = sum_q c_q r^{a_q} exp(-zeta_q r)   (a_q = n_q - 1 - l)
    S_lm = harmônico sólido real (s, p, d). Como lap S = 0 e x.grad S = l S:
        lap phi = S [f'' + 2 (l + 1) f' / r]
    Vários primitivos por orbital = base double/triple-zeta;
  * vários determinantes: Psi_D = sum_d c_d D_up^d D_down^d;
  * atualização de posto um (Sherman-Morrison, O(n^2) por movimento) no lugar
    da inversão O(n^3) a cada movimento aceito, com recomposição periódica das
    inversas e registro do desvio numérico acumulado;
  * Jastrow: termo de Padé com beta_paralelo e beta_antiparalelo independentes
    (cúspides de Kato 1/4 e 1/2 preservadas) mais termos de Schmidt-Moskowitz
        c_t [rb_i^m rb_j^n + rb_j^m rb_i^n] rb_ij^k,   rb = r / (1 + b r)
    (elétron-núcleo, elétron-elétron e elétron-elétron-núcleo). Expoentes 1 são
    excluídos na construção do modelo para não alterar as cúspides;
  * sementes por (execução, fase, iteração, walker) sem sobreposição, com um modo
    que reproduz exatamente as sementes antigas (chave = semente);
  * séries de médias por bloco de cada walker, para análise de autocorrelação.

A especificação do modelo (spec) é uma tupla de arrays montada em modelos.py.
"""
import math

import numpy as np
from numba import njit, prange

U = np.uint64


# ---------------------------------------------------------------------------
# Números aleatórios (idênticos aos do código original)
# ---------------------------------------------------------------------------
@njit(cache=True)
def splitmix(z):
    z = z + U(0x9E3779B97F4A7C15)
    z = (z ^ (z >> U(30))) * U(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> U(27))) * U(0x94D049BB133111EB)
    return z ^ (z >> U(31))


@njit(cache=True, inline='always')
def aleatorio(s):
    s ^= s >> U(12)
    s ^= s << U(25)
    s ^= s >> U(27)
    return s, float((s * U(0x2545F4914F6CDD1D)) >> U(11)) * (1.0 / 9007199254740992.0)


# ---------------------------------------------------------------------------
# Orbitais
# ---------------------------------------------------------------------------
@njit(cache=True, inline='always')
def angular(ia, x, y, z):
    """Harmônico sólido real: (S, dS/dx, dS/dy, dS/dz, l)."""
    if ia == 0:
        return 1.0, 0.0, 0.0, 0.0, 0
    if ia == 1:
        return x, 1.0, 0.0, 0.0, 1
    if ia == 2:
        return y, 0.0, 1.0, 0.0, 1
    if ia == 3:
        return z, 0.0, 0.0, 1.0, 1
    if ia == 4:
        return x * y, y, x, 0.0, 2
    if ia == 5:
        return y * z, 0.0, z, y, 2
    if ia == 6:
        return x * z, z, 0.0, x, 2
    if ia == 7:
        return x * x - y * y, 2.0 * x, -2.0 * y, 0.0, 2
    # ia == 8: 3 z^2 - r^2 = 2 z^2 - x^2 - y^2
    return 2.0 * z * z - x * x - y * y, -2.0 * x, -2.0 * y, 4.0 * z, 2


@njit(cache=True, inline='always')
def ipow(r, a):
    """r^a para inteiro a >= 0 pequeno (evita pow genérico)."""
    p = 1.0
    for _ in range(a):
        p *= r
    return p


@njit(cache=True, inline='always')
def radial_grupos(r, params, spec, fr, f1r, f2r, tq):
    """f, f', f'' de todos os grupos radiais e tq[q] = r^a_q exp(-zeta_q r)."""
    rad_ini, prim_a, prim_iz, prim_ic = spec[5], spec[6], spec[7], spec[8]
    for g in range(rad_ini.shape[0] - 1):
        f = f1 = f2 = 0.0
        for q in range(rad_ini[g], rad_ini[g + 1]):
            a = prim_a[q]
            zeta = params[prim_iz[q]]
            b = ipow(r, a) * math.exp(-zeta * r)
            tq[q] = b
            t0 = b if prim_ic[q] < 0 else params[prim_ic[q]] * b
            h = a / r - zeta
            f += t0
            f1 += h * t0
            f2 += (h * h - a / (r * r)) * t0
        fr[g] = f
        f1r[g] = f1
        f2r[g] = f2


@njit(cache=True, inline='always')
def orbitais_valor(x, y, z, params, spec, v, fr):
    """Valores de todos os orbitais do conjunto no ponto (x, y, z).
    fr: área de trabalho (4, max(nrad, nprim))."""
    orb_ang, orb_rad = spec[3], spec[4]
    r = math.sqrt(x * x + y * y + z * z)
    radial_grupos(r, params, spec, fr[0], fr[1], fr[2], fr[3])
    for o in range(orb_ang.shape[0]):
        S = angular(orb_ang[o], x, y, z)[0]
        v[o] = S * fr[0, orb_rad[o]]


@njit(cache=True, inline='always')
def orbitais_completo(x, y, z, params, spec, v, gx, gy, gz, lap, fr):
    orb_ang, orb_rad = spec[3], spec[4]
    r = math.sqrt(x * x + y * y + z * z)
    radial_grupos(r, params, spec, fr[0], fr[1], fr[2], fr[3])
    for o in range(orb_ang.shape[0]):
        g = orb_rad[o]
        f, f1, f2 = fr[0, g], fr[1, g], fr[2, g]
        S, Sx, Sy, Sz, l = angular(orb_ang[o], x, y, z)
        v[o] = S * f
        gx[o] = f * Sx + S * f1 * x / r
        gy[o] = f * Sy + S * f1 * y / r
        gz[o] = f * Sz + S * f1 * z / r
        lap[o] = S * (f2 + 2.0 * (l + 1) * f1 / r)


@njit(cache=True, inline='always')
def acumula_dparam(o, x, y, z, peso, params, spec, O, tq):
    """O[p] += peso * d phi_o / d p (expoentes e coeficientes do orbital o).
    tq: primitivos r^a exp(-zeta r) já calculados neste ponto."""
    orb_ang, orb_rad, rad_ini, prim_iz, prim_ic = spec[3], spec[4], spec[5], spec[7], spec[8]
    r = math.sqrt(x * x + y * y + z * z)
    S = angular(orb_ang[o], x, y, z)[0]
    g = orb_rad[o]
    for q in range(rad_ini[g], rad_ini[g + 1]):
        t0 = S * tq[q]
        c = 1.0 if prim_ic[q] < 0 else params[prim_ic[q]]
        O[prim_iz[q]] += peso * c * (-r) * t0
        if prim_ic[q] >= 0:
            O[prim_ic[q]] += peso * t0


# ---------------------------------------------------------------------------
# Álgebra linear pequena
# ---------------------------------------------------------------------------
@njit(cache=True)
def inverter(M, Minv, n, T):
    """Gauss-Jordan com pivoteamento parcial (o mesmo do código original).
    Devolve (ln|det|, sinal); sinal = 0 se singular."""
    for i in range(n):
        for j in range(n):
            T[i, j] = M[i, j]
            T[i, n + j] = 1.0 if i == j else 0.0
    logdet = 0.0
    sinal = 1.0
    for c in range(n):
        p = c
        melhor = abs(T[c, c])
        for i in range(c + 1, n):
            if abs(T[i, c]) > melhor:
                melhor = abs(T[i, c])
                p = i
        if melhor == 0.0:
            return -np.inf, 0.0
        if p != c:
            for j in range(2 * n):
                T[c, j], T[p, j] = T[p, j], T[c, j]
            sinal = -sinal
        piv = T[c, c]
        if piv < 0.0:
            sinal = -sinal
        logdet += math.log(abs(piv))
        for j in range(2 * n):
            T[c, j] /= piv
        for i in range(n):
            if i != c:
                f = T[i, c]
                if f != 0.0:
                    for j in range(2 * n):
                        T[i, j] -= f * T[c, j]
    for i in range(n):
        for j in range(n):
            Minv[i, j] = T[i, n + j]
    return logdet, sinal


@njit(cache=True)
def montar_dets(pos, params, spec, A, Ainv, logs, sgs, T, v, fr):
    """Constrói todas as matrizes de Slater do zero. Devolve False se alguma é singular."""
    nu, nd = spec[1], spec[2]
    occ = spec[9]
    ndet = occ.shape[0]
    N = nu + nd
    ok = True
    for i in range(N):
        sp = 0 if i < nu else 1
        k = i if sp == 0 else i - nu
        n = nu if sp == 0 else nd
        orbitais_valor(pos[i, 0], pos[i, 1], pos[i, 2], params, spec, v, fr)
        for d in range(ndet):
            for j in range(n):
                A[d, sp, k, j] = v[occ[d, sp, j]]
    for d in range(ndet):
        for sp in range(2):
            n = nu if sp == 0 else nd
            if n == 0:
                logs[d, sp] = 0.0
                sgs[d, sp] = 1.0
                continue
            ld, sg = inverter(A[d, sp], Ainv[d, sp], n, T)
            logs[d, sp] = ld
            sgs[d, sp] = sg
            if sg == 0.0:
                ok = False
    return ok


@njit(cache=True, inline='always')
def pesos_dets(params, spec, logs, sgs, w, ud):
    """w_d = c_d U_d / Psi_D e ud_d = U_d / Psi_D. Devolve (ln|Psi_D|, sinal)."""
    det_ic = spec[10]
    ndet = det_ic.shape[0]
    if ndet == 1 and det_ic[0] < 0:
        w[0] = 1.0
        ud[0] = 1.0
        return logs[0, 0] + logs[0, 1], sgs[0, 0] * sgs[0, 1]
    m = -np.inf
    for d in range(ndet):
        c = 1.0 if det_ic[d] < 0 else params[det_ic[d]]
        if c != 0.0 and sgs[d, 0] * sgs[d, 1] != 0.0:
            m = max(m, logs[d, 0] + logs[d, 1])
    s = 0.0
    for d in range(ndet):
        c = 1.0 if det_ic[d] < 0 else params[det_ic[d]]
        sg = sgs[d, 0] * sgs[d, 1]
        e = sg * math.exp(logs[d, 0] + logs[d, 1] - m) if sg != 0.0 else 0.0
        ud[d] = e
        s += c * e
    for d in range(ndet):
        c = 1.0 if det_ic[d] < 0 else params[det_ic[d]]
        ud[d] /= s
        w[d] = c * ud[d]
    return m + math.log(abs(s)), (1.0 if s > 0 else -1.0)


# ---------------------------------------------------------------------------
# Jastrow
# ---------------------------------------------------------------------------
@njit(cache=True, inline='always')
def _pot(x, x1, x2, m):
    """(x^m, d/dr, d2/dr2) com x = rb(r), x1 = rb', x2 = rb''."""
    if m == 0:
        return 1.0, 0.0, 0.0
    if m == 1:
        return x, x1, x2
    xm2 = x ** (m - 2)
    return xm2 * x * x, m * xm2 * x * x1, m * (m - 1) * xm2 * x1 * x1 + m * xm2 * x * x2


@njit(cache=True, inline='always')
def _rb(r, b):
    d = 1.0 + b * r
    return r / d, 1.0 / (d * d), -2.0 * b / (d * d * d)


@njit(cache=True, inline='always')
def par_valor(xi, yi, zi, xl, yl, zl, mesmo, params, spec):
    jp_par, jp_anti, sm_m, sm_n, sm_k, sm_ip, bsc = spec[11:18]
    dx, dy, dz = xi - xl, yi - yl, zi - zl
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    u = 0.0
    ip = jp_par if mesmo else jp_anti
    if ip >= 0:
        a = 0.25 if mesmo else 0.5
        u += a * r / (1.0 + params[ip] * r)
    nt = sm_m.shape[0]
    if nt > 0:
        bi = _rb(math.sqrt(xi * xi + yi * yi + zi * zi), bsc)[0]
        bl = _rb(math.sqrt(xl * xl + yl * yl + zl * zl), bsc)[0]
        br = _rb(r, bsc)[0]
        for t in range(nt):
            m, n, k = sm_m[t], sm_n[t], sm_k[t]
            u += params[sm_ip[t]] * (bi ** m * bl ** n + bl ** m * bi ** n) * br ** k
    return u


@njit(cache=True, inline='always')
def par_deriv_i(xi, yi, zi, xl, yl, zl, mesmo, params, spec):
    """Gradiente e laplaciano, em relação ao elétron i, do termo de par u(i, l)."""
    jp_par, jp_anti, sm_m, sm_n, sm_k, sm_ip, bsc = spec[11:18]
    dx, dy, dz = xi - xl, yi - yl, zi - zl
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    gx = gy = gz = lap = 0.0
    ip = jp_par if mesmo else jp_anti
    if ip >= 0:
        a = 0.25 if mesmo else 0.5
        beta = params[ip]
        d = 1.0 + beta * r
        up = a / (d * d)
        upp = -2.0 * a * beta / (d * d * d)
        gx += up * dx / r
        gy += up * dy / r
        gz += up * dz / r
        lap += upp + 2.0 * up / r
    nt = sm_m.shape[0]
    if nt > 0:
        ri = math.sqrt(xi * xi + yi * yi + zi * zi)
        rl = math.sqrt(xl * xl + yl * yl + zl * zl)
        bi, bi1, bi2 = _rb(ri, bsc)
        bl = _rb(rl, bsc)[0]
        br, br1, br2 = _rb(r, bsc)
        cos_ = (xi * dx + yi * dy + zi * dz) / (ri * r)
        for t in range(nt):
            m, n, k = sm_m[t], sm_n[t], sm_k[t]
            c = params[sm_ip[t]]
            im0, im1, im2 = _pot(bi, bi1, bi2, m)
            in0, in1, in2 = _pot(bi, bi1, bi2, n)
            lm = bl ** m
            ln = bl ** n
            A = im0 * ln + lm * in0
            Ai = im1 * ln + lm * in1
            Aii = im2 * ln + lm * in2
            Q, Q1, Q2 = _pot(br, br1, br2, k)
            gr = c * Q * Ai / ri          # coeficiente de (xi, yi, zi)
            gp = c * A * Q1 / r           # coeficiente de (dx, dy, dz)
            gx += gr * xi + gp * dx
            gy += gr * yi + gp * dy
            gz += gr * zi + gp * dz
            lap += c * (Q * (Aii + 2.0 * Ai / ri) + A * (Q2 + 2.0 * Q1 / r)
                        + 2.0 * Ai * Q1 * cos_)
    return gx, gy, gz, lap


@njit(cache=True, inline='always')
def par_dparam(xi, yi, zi, xl, yl, zl, mesmo, params, spec, O):
    jp_par, jp_anti, sm_m, sm_n, sm_k, sm_ip, bsc = spec[11:18]
    dx, dy, dz = xi - xl, yi - yl, zi - zl
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    ip = jp_par if mesmo else jp_anti
    if ip >= 0:
        a = 0.25 if mesmo else 0.5
        d = 1.0 + params[ip] * r
        O[ip] += -a * r * r / (d * d)
    nt = sm_m.shape[0]
    if nt > 0:
        bi = _rb(math.sqrt(xi * xi + yi * yi + zi * zi), bsc)[0]
        bl = _rb(math.sqrt(xl * xl + yl * yl + zl * zl), bsc)[0]
        br = _rb(r, bsc)[0]
        for t in range(nt):
            m, n, k = sm_m[t], sm_n[t], sm_k[t]
            O[sm_ip[t]] += (bi ** m * bl ** n + bl ** m * bi ** n) * br ** k


@njit(cache=True)
def log_jastrow(pos, params, spec):
    nu = spec[1]
    N = pos.shape[0]
    s = 0.0
    for i in range(N):
        for l in range(i + 1, N):
            s += par_valor(pos[i, 0], pos[i, 1], pos[i, 2], pos[l, 0], pos[l, 1], pos[l, 2],
                           (i < nu) == (l < nu), params, spec)
    return s


# ---------------------------------------------------------------------------
# Energia local e derivadas logarítmicas
# ---------------------------------------------------------------------------
@njit(cache=True)
def energia_local(pos, params, spec, Ainv, logs, sgs, O, esc, fr):
    """Devolve (E_L, T_L, V) e preenche O[p] = d ln Psi / d p.
    esc: área de trabalho (7, norb + ndet) para orbitais e pesos."""
    Z, nu, nd = spec[0], spec[1], spec[2]
    occ, det_ic = spec[9], spec[10]
    ndet = occ.shape[0]
    norb = spec[3].shape[0]
    N = nu + nd
    v, gx, gy, gz, lp, wo = esc[0], esc[1], esc[2], esc[3], esc[4], esc[5]
    w = esc[6, :ndet]
    ud = esc[6, ndet:2 * ndet]
    for p in range(O.shape[0]):
        O[p] = 0.0
    pesos_dets(params, spec, logs, sgs, w, ud)
    for d in range(ndet):
        if det_ic[d] >= 0:
            O[det_ic[d]] += ud[d]
    T_L = 0.0
    V = 0.0
    for i in range(N):
        sp = 0 if i < nu else 1
        n = nu if sp == 0 else nd
        k = i if sp == 0 else i - nu
        x, y, z = pos[i, 0], pos[i, 1], pos[i, 2]
        V -= Z / math.sqrt(x * x + y * y + z * z)
        orbitais_completo(x, y, z, params, spec, v, gx, gy, gz, lp, fr)
        for o in range(norb):
            wo[o] = 0.0
        for d in range(ndet):
            for j in range(n):
                wo[occ[d, sp, j]] += w[d] * Ainv[d, sp, j, k]
        gDx = gDy = gDz = lapD = 0.0
        for o in range(norb):
            if wo[o] != 0.0:
                gDx += wo[o] * gx[o]
                gDy += wo[o] * gy[o]
                gDz += wo[o] * gz[o]
                lapD += wo[o] * lp[o]
                acumula_dparam(o, x, y, z, wo[o], params, spec, O, fr[3])
        gJx = gJy = gJz = lapJ = 0.0
        for l in range(N):
            if l == i:
                continue
            mesmo = (i < nu) == (l < nu)
            a1, a2, a3, a4 = par_deriv_i(x, y, z, pos[l, 0], pos[l, 1], pos[l, 2],
                                         mesmo, params, spec)
            gJx += a1
            gJy += a2
            gJz += a3
            lapJ += a4
            if l > i:
                dx, dy, dz = x - pos[l, 0], y - pos[l, 1], z - pos[l, 2]
                V += 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz)
                par_dparam(x, y, z, pos[l, 0], pos[l, 1], pos[l, 2], mesmo, params, spec, O)
        T_L -= 0.5 * (lapD + lapJ + gJx * gJx + gJy * gJy + gJz * gJz
                      + 2.0 * (gDx * gJx + gDy * gJy + gDz * gJz))
    return T_L + V, T_L, V


# ---------------------------------------------------------------------------
# Cadeia de Markov (um walker)
# ---------------------------------------------------------------------------
@njit(cache=True, inline='always')
def _sherman_morrison(Ai, n, k, linha, rho, col, t):
    for l in range(n):
        s = 0.0
        for m in range(n):
            s += linha[m] * Ai[m, l]
        t[l] = s
    for j in range(n):
        col[j] = Ai[j, k]
    for j in range(n):
        for l in range(n):
            Ai[j, l] -= col[j] * (t[l] - (1.0 if l == k else 0.0)) / rho


@njit(parallel=True, cache=True)
def vmc(params, spec, W, sweeps, aquec, chave, nblocos, recompor):
    """W cadeias independentes. Devolve um dicionário-tupla de médias por walker.

    chave: semente de 64 bits; o walker w usa splitmix(chave + w). Com
    chave = semente antiga, reproduz as cadeias do código original.
    nblocos: número de médias por bloco guardadas por walker (0 = nenhuma).
    recompor: a cada quantos sweeps as inversas são recalculadas do zero."""
    nu, nd = spec[1], spec[2]
    occ = spec[9]
    ndet = occ.shape[0]
    norb = spec[3].shape[0]
    nrad = spec[5].shape[0] - 1
    N = nu + nd
    npar = params.shape[0]
    nmax = max(nu, nd, 1)
    E_w = np.zeros(W)
    E2_w = np.zeros(W)
    T_w = np.zeros(W)
    V_w = np.zeros(W)
    O_w = np.zeros((W, npar))
    EO_w = np.zeros((W, npar))
    OO_w = np.zeros((W, npar, npar))
    ac_w = np.zeros(W)
    falhas_w = np.zeros(W)
    desvio_w = np.zeros(W)
    nb = max(nblocos, 1)
    blk = np.zeros((W, nb))
    tam_blk = sweeps // nb if nblocos > 0 else sweeps + 1

    for w in prange(W):
        pos = np.empty((N, 3))
        A = np.zeros((ndet, 2, nmax, nmax))
        Ainv = np.zeros((ndet, 2, nmax, nmax))
        logs = np.zeros((ndet, 2))
        sgs = np.ones((ndet, 2))
        logs2 = np.zeros((ndet, 2))
        sgs2 = np.ones((ndet, 2))
        Ainv2 = np.zeros((ndet, 2, nmax, nmax))
        T = np.empty((nmax, 2 * nmax))
        O = np.empty(npar)
        v = np.empty(norb)
        fr = np.empty((4, max(nrad, spec[6].shape[0], 1)))
        esc = np.zeros((7, max(norb, 2 * ndet)))
        wd = np.empty(ndet)
        ud = np.empty(ndet)
        rho = np.empty(ndet)
        linha = np.empty(nmax)
        col = np.empty(nmax)
        tt = np.empty(nmax)
        passo = np.ones(N)
        ac_e = np.zeros(N)

        s = splitmix(chave + U(w))
        for i in range(N):
            for c in range(3):
                s, u = aleatorio(s)
                pos[i, c] = 2.0 * u - 1.0
        if not montar_dets(pos, params, spec, A, Ainv, logs, sgs, T, v, fr):
            falhas_w[w] += 1.0
        pesos_dets(params, spec, logs, sgs, wd, ud)

        sE = sE2 = sT = sV = 0.0
        aceitos = 0
        nmed = 0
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
                orbitais_valor(nx, ny, nz, params, spec, v, fr)
                R = 0.0
                for d in range(ndet):
                    r_ = 0.0
                    for j in range(n):
                        r_ += v[occ[d, sp, j]] * Ainv[d, sp, j, k]
                    rho[d] = r_
                    R += wd[d] * r_
                dJ = 0.0
                for l in range(N):
                    if l == i:
                        continue
                    mesmo = (i < nu) == (l < nu)
                    dJ += (par_valor(nx, ny, nz, pos[l, 0], pos[l, 1], pos[l, 2], mesmo, params, spec)
                           - par_valor(pos[i, 0], pos[i, 1], pos[i, 2], pos[l, 0], pos[l, 1],
                                       pos[l, 2], mesmo, params, spec))
                s, u = aleatorio(s)
                if R != 0.0 and u > 0.0 and math.log(u) < 2.0 * (math.log(abs(R)) + dJ):
                    pos[i, 0], pos[i, 1], pos[i, 2] = nx, ny, nz
                    for d in range(ndet):
                        for j in range(n):
                            linha[j] = v[occ[d, sp, j]]
                            A[d, sp, k, j] = linha[j]
                        if abs(rho[d]) > 1e-10:
                            _sherman_morrison(Ainv[d, sp], n, k, linha, rho[d], col, tt)
                            logs[d, sp] += math.log(abs(rho[d]))
                            if rho[d] < 0.0:
                                sgs[d, sp] = -sgs[d, sp]
                        else:
                            ld, sg = inverter(A[d, sp], Ainv[d, sp], n, T)
                            logs[d, sp] = ld
                            sgs[d, sp] = sg
                    pesos_dets(params, spec, logs, sgs, wd, ud)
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
                    if not montar_dets(pos, params, spec, A, Ainv, logs, sgs, T, v, fr):
                        falhas_w[w] += 1.0
                    pesos_dets(params, spec, logs, sgs, wd, ud)
                continue

            q = p - aquec
            if recompor > 0 and (q + 1) % recompor == 0:
                # recomposição periódica: mede o erro acumulado das atualizações
                for d in range(ndet):
                    for sp in range(2):
                        logs2[d, sp] = logs[d, sp]
                if not montar_dets(pos, params, spec, A, Ainv2, logs, sgs, T, v, fr):
                    falhas_w[w] += 1.0
                for d in range(ndet):
                    for sp in range(2):
                        desvio_w[w] = max(desvio_w[w], abs(logs2[d, sp] - logs[d, sp]))
                        nn = nu if sp == 0 else nd
                        for j in range(nn):
                            for jj in range(nn):
                                Ainv[d, sp, j, jj] = Ainv2[d, sp, j, jj]
                pesos_dets(params, spec, logs, sgs, wd, ud)

            el, tl, vl = energia_local(pos, params, spec, Ainv, logs, sgs, O, esc, fr)
            if not (math.isfinite(el) and math.isfinite(tl)):
                falhas_w[w] += 1.0
                continue
            nmed += 1
            sE += el
            sE2 += el * el
            sT += tl
            sV += vl
            if nblocos > 0:
                b = q // tam_blk
                if b < nb:
                    blk[w, b] += el / tam_blk
            for a1 in range(npar):
                O_w[w, a1] += O[a1]
                EO_w[w, a1] += el * O[a1]
                for a2 in range(npar):
                    OO_w[w, a1, a2] += O[a1] * O[a2]

        nm = max(nmed, 1)
        E_w[w] = sE / nm
        E2_w[w] = sE2 / nm
        T_w[w] = sT / nm
        V_w[w] = sV / nm
        for a1 in range(npar):
            O_w[w, a1] /= nm
            EO_w[w, a1] /= nm
            for a2 in range(npar):
                OO_w[w, a1, a2] /= nm
        ac_w[w] = aceitos / (sweeps * N)
        if nmed == 0:
            E_w[w] = np.nan

    return E_w, E2_w, T_w, V_w, O_w, EO_w, OO_w, ac_w, falhas_w, desvio_w, blk


# ---------------------------------------------------------------------------
# Funções auxiliares para testes (avaliação direta, sem atualizações)
# ---------------------------------------------------------------------------
@njit(cache=True)
def log_psi(pos, params, spec):
    """(ln|Psi|, sinal) calculados do zero."""
    nu, nd = spec[1], spec[2]
    occ = spec[9]
    ndet = occ.shape[0]
    nmax = max(nu, nd, 1)
    A = np.zeros((ndet, 2, nmax, nmax))
    Ainv = np.zeros((ndet, 2, nmax, nmax))
    logs = np.zeros((ndet, 2))
    sgs = np.ones((ndet, 2))
    T = np.empty((nmax, 2 * nmax))
    v = np.empty(spec[3].shape[0])
    fr = np.empty((4, max(spec[5].shape[0] - 1, spec[6].shape[0], 1)))
    montar_dets(pos, params, spec, A, Ainv, logs, sgs, T, v, fr)
    w = np.empty(ndet)
    ud = np.empty(ndet)
    lp, sg = pesos_dets(params, spec, logs, sgs, w, ud)
    return lp + log_jastrow(pos, params, spec), sg


@njit(cache=True)
def energia_local_direta(pos, params, spec):
    nu, nd = spec[1], spec[2]
    occ = spec[9]
    ndet = occ.shape[0]
    norb = spec[3].shape[0]
    nmax = max(nu, nd, 1)
    A = np.zeros((ndet, 2, nmax, nmax))
    Ainv = np.zeros((ndet, 2, nmax, nmax))
    logs = np.zeros((ndet, 2))
    sgs = np.ones((ndet, 2))
    T = np.empty((nmax, 2 * nmax))
    v = np.empty(norb)
    fr = np.empty((4, max(spec[5].shape[0] - 1, spec[6].shape[0], 1)))
    montar_dets(pos, params, spec, A, Ainv, logs, sgs, T, v, fr)
    O = np.empty(params.shape[0])
    esc = np.zeros((7, max(norb, 2 * ndet)))
    el, tl, vl = energia_local(pos, params, spec, Ainv, logs, sgs, O, esc, fr)
    return el, tl, vl, O
