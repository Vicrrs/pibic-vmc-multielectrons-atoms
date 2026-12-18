"""Dados atômicos: configurações eletrônicas e energias de referência.

Todas as energias estão em hartree e referem-se ao MESMO Hamiltoniano: não
relativístico, núcleo pontual de massa infinita (o mesmo implementado no VMC).

Fontes (ver docs/referencias.md):
  E_HF     limite Hartree-Fock (Roothaan-HF numérico próximo do limite de base)
           C. F. Bunge, J. A. Barrientos, A. V. Bunge, At. Data Nucl. Data
           Tables 53, 113 (1993).  He: Clementi & Roetti (1974).
  E_exato  energia não relativística "exata" estimada
           S. J. Chakravorty et al., Phys. Rev. A 47, 3649 (1993) (Li até Ne);
           He: Pekeris/Drake (-2.903724); H: -1/2 exato.
Os valores são os mesmos usados nos scripts originais do projeto
(vmc_atomos_slater_jastrow_numba.py), para que as comparações sejam diretas.

A configuração de spin de cada átomo é dada explicitamente (não só pela regra
de Aufbau): lista dos orbitais ocupados por elétrons up e down.
"""

# Orbitais por camada; o nome define o tipo angular (s, p_x, p_y, p_z, d...).
# Termos espectroscópicos do estado fundamental (NIST ASD).
ATOMOS = {
    "H":  dict(Z=1,  up=("1s",), dn=(), termo="2S",
               E_HF=-0.5, E_exato=-0.5),
    "He": dict(Z=2,  up=("1s",), dn=("1s",), termo="1S",
               E_HF=-2.861680, E_exato=-2.903724),
    "Li": dict(Z=3,  up=("1s", "2s"), dn=("1s",), termo="2S",
               E_HF=-7.432727, E_exato=-7.478060),
    "Be": dict(Z=4,  up=("1s", "2s"), dn=("1s", "2s"), termo="1S",
               E_HF=-14.573023, E_exato=-14.667356),
    "B":  dict(Z=5,  up=("1s", "2s", "2px"), dn=("1s", "2s"), termo="2P",
               E_HF=-24.529061, E_exato=-24.653910),
    "C":  dict(Z=6,  up=("1s", "2s", "2px", "2py"), dn=("1s", "2s"), termo="3P",
               E_HF=-37.688619, E_exato=-37.845000),
    "N":  dict(Z=7,  up=("1s", "2s", "2px", "2py", "2pz"), dn=("1s", "2s"), termo="4S",
               E_HF=-54.400934, E_exato=-54.589200),
    "O":  dict(Z=8,  up=("1s", "2s", "2px", "2py", "2pz"), dn=("1s", "2s", "2px"),
               termo="3P", E_HF=-74.809398, E_exato=-75.067300),
    "F":  dict(Z=9,  up=("1s", "2s", "2px", "2py", "2pz"), dn=("1s", "2s", "2px", "2py"),
               termo="2P", E_HF=-99.409349, E_exato=-99.733900),
    "Ne": dict(Z=10, up=("1s", "2s", "2px", "2py", "2pz"),
               dn=("1s", "2s", "2px", "2py", "2pz"), termo="1S",
               E_HF=-128.547098, E_exato=-128.937600),
}

# Expoentes iniciais (single-zeta) próximos aos de Clementi-Raimondi; os mesmos
# chutes do script original.
ZETA0 = {
    "H": {"1s": 1.0},
    "He": {"1s": 1.6875},
    "Li": {"1s": 2.69, "2s": 0.64},
    "Be": {"1s": 3.68, "2s": 0.96},
    "B": {"1s": 4.68, "2s": 1.29, "2p": 1.21},
    "C": {"1s": 5.67, "2s": 1.61, "2p": 1.57},
    "N": {"1s": 6.67, "2s": 1.92, "2p": 1.92},
    "O": {"1s": 7.66, "2s": 2.25, "2p": 2.23},
    "F": {"1s": 8.65, "2s": 2.56, "2p": 2.55},
    "Ne": {"1s": 9.64, "2s": 2.88, "2p": 2.88},
}

NOMES = list(ATOMOS)


def nome_por_Z(Z):
    for n, a in ATOMOS.items():
        if a["Z"] == Z:
            return n
    raise KeyError(f"Z = {Z} ainda não está na base de dados (só Z <= 10)")


def correlacao_recuperada(E, atomo):
    """100 (E_HF - E) / (E_HF - E_exato). Sem sentido para H (correlação nula)."""
    a = ATOMOS[atomo]
    ec = a["E_HF"] - a["E_exato"]
    return float("nan") if ec == 0 else 100.0 * (a["E_HF"] - E) / ec
