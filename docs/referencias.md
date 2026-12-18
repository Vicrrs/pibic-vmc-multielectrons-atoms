# Referências bibliográficas

Status: **[V]** = metadados (autores, revista, volume, DOI) conferidos em busca
online em 17/12/2026; **[NV]** = citado de memória, ainda **não verificado**:
conferir antes de usar no relatório final ou na publicação.

## Energias de referência (mesmo Hamiltoniano: não relativístico, núcleo fixo pontual)

1. **[V]** S. J. Chakravorty, S. R. Gwaltney, E. R. Davidson, F. A. Parpia,
   C. Froese Fischer, "Ground-state correlation energies for atomic ions with
   3 to 18 electrons", *Phys. Rev. A* **47**, 3649 (1993).
   DOI: [10.1103/PhysRevA.47.3649](https://doi.org/10.1103/PhysRevA.47.3649).
   Fonte das energias "exatas" não relativísticas de Li a Ne (E_exato em `vmc/atomos.py`).
2. **[V]** E. R. Davidson et al., *Phys. Rev. A* **44**, 7071 (1991).
   DOI: [10.1103/PhysRevA.44.7071](https://doi.org/10.1103/PhysRevA.44.7071).
   Trabalho anterior (2 a 10 elétrons).
3. **[V]** C. F. Bunge, J. A. Barrientos, A. V. Bunge, "Roothaan-Hartree-Fock
   ground-state atomic wave functions: Slater-type orbital expansions and
   expectation values for Z = 2-54", *At. Data Nucl. Data Tables* **53**, 113 (1993).
   DOI: [10.1006/adnd.1993.1003](https://doi.org/10.1006/adnd.1993.1003).
   Energias Hartree-Fock (E_HF em `vmc/atomos.py`).
4. **[NV]** E. Clementi, C. Roetti, *At. Data Nucl. Data Tables* **14**, 177 (1974).
5. **[NV]** E. Clementi, D. L. Raimondi, "Atomic screening constants from SCF
   functions", *J. Chem. Phys.* **38**, 2686 (1963) (expoentes single-zeta iniciais).

## Métodos

6. **[V]** S. Sorella, "Generalized Lanczos algorithm for variational quantum
   Monte Carlo", *Phys. Rev. B* **64**, 024512 (2001).
   DOI: [10.1103/PhysRevB.64.024512](https://doi.org/10.1103/PhysRevB.64.024512).
   Stochastic Reconfiguration.
7. **[NV]** K. E. Schmidt, J. W. Moskowitz, "Correlated Monte Carlo wave functions
   for the atoms He through Ne", *J. Chem. Phys.* **93**, 4172 (1990). Forma
   do Jastrow e-n / e-e / e-e-n (termos SM usados em M5).
8. **[NV]** H. Flyvbjerg, H. G. Petersen, "Error estimates on averages of
   correlated data", *J. Chem. Phys.* **91**, 461 (1989). Blocking.
9. **[NV]** A. D. Sokal, "Monte Carlo methods in statistical mechanics:
   foundations and new algorithms" (1997). Janela automática para tau_int.
10. **[NV]** T. Kato, *Commun. Pure Appl. Math.* **10**, 151 (1957). Condições de cúspide.

## Literatura de QMC para comparação

11. **[V, parcial]** M. D. Brown, J. R. Trail, P. López Ríos, R. J. Needs,
    "Energies of the first row atoms from quantum Monte Carlo",
    arXiv:[1011.4343](https://arxiv.org/abs/1011.4343) (publicado em *J. Chem.
    Phys.* **126**, 224110 (2007) — referência de revista **não** confirmada na busca).
    VMC/DMC de Li a Ne com mono/multideterminantes e backflow.
12. **[V]** P. Seth, P. López Ríos, R. J. Needs, *J. Chem. Phys.* **134**, 084105 (2011),
    arXiv:[1012.0709](https://arxiv.org/abs/1012.0709).

Nenhum valor numérico desses trabalhos de QMC foi usado nos gráficos até agora.
