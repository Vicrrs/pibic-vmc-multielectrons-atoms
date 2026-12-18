# Fase 1 — Auditoria e validação numérica

Escopo: `vmc_atomos_slater_jastrow_numba.py` (Python CPU), `vmc_atomos_gpu.py`
(Numba CUDA), `fortran/walker.inc` + `carbono.F90`, `cpp/walker.cuh` +
`benchmark.cpp`, `CUDA/carbono.cu`. As implementações originais **não foram
alteradas** (exceção: `CUDA/carbono.cu` ganhou dois argumentos opcionais, `tau`
e `passo_max`, cujos padrões 0.2 e 0.1 reproduzem o comportamento original).

## 1. O que cada implementação faz de fato

| Implementação | Átomos | Otimização SR | Histogramas | Limitações fixas |
|---|---|---|---|---|
| Python CPU (Numba) | He–Ne | sim (CPU) | sim | base mínima (1s, 2s, 2p), 1 beta |
| Python GPU (Numba CUDA) | He–Ne | sim (SR na CPU) | sim (atômicos) | idem |
| Fortran CPU/GPU (OpenMP/OpenACC) | C (otimização); He–Ne (benchmark) | só C | benchmark | buffers para ≤5 orbitais/spin e 4 parâmetros |
| C++ CPU/GPU | He–C | não | sim | `Vec x[6]`, `Matrix` 4×4, 4 parâmetros |
| CUDA nativo | **só C** | sim (inteira na GPU) | não | 6 elétrons, 4×4, 4 parâmetros, chute inicial fixo |
| **Novo motor `vmc/`** (Python CPU) | H–Ne | sim, configurável | não (ainda) | l ≤ 2; dimensões dinâmicas |

## 2. Revisão das equações

* **Energia local, gradientes e laplacianos**: conferidos contra diferenças
  finitas de ln Ψ (laplaciano numérico com h = 1e-4) — erro relativo ≤ 2e-5 em
  todos os modelos M1–M6 e átomos testados (`tests/test_fisica.py`).
* **Derivadas logarítmicas O_p**: diferenças centrais com h = 1e-6, erro ≤ 1e-5.
* **Novo motor = motor original**: E_L e O_p idênticos até 1e-13 em He, Li, B, C e
  Ne; com as sementes antigas, a energia de uma rodada é idêntica à original
  (diferença 0,0 Ha) e a reprodução completa do protocolo dá
  E_SJ = −37,69202 ± 0,00358 Ha e os mesmos parâmetros com 4 casas decimais.
* **Determinantes e antissimetria**: troca de dois elétrons de mesmo spin inverte o
  sinal e preserva |Ψ| (C M6, Ne M5, N M3).
* **Invariância rotacional**: Ne, Be (M6) e N (camada 2p semipreenchida com
  spin alinhado) invariantes por rotações arbitrárias; C (componente M_L = 0 de
  ³P) invariante por rotações em torno de z, como esperado.
* **Hidrogênio**: E_L = −1/2 em toda configuração; variância < 1e-20.
* **Hélio sem Jastrow**: E(ζ) = ζ² − 2Zζ + 5ζ/8 reproduzido em ζ = 27/16 e ζ = 2
  (dentro de 4σ); virial −V/T = 2 no mínimo.

## 3. Problemas encontrados

| # | Problema | Severidade | Situação |
|---|---|---|---|
| A1 | **Instabilidade linear do SR no modo do caroço 1s** com τ = 0,2 (ver Fase 2). Causa direta da oscilação de período 2 de ζ₁ₛ com amplitude = passo_max | alta (para a otimização) | diagnosticado e medido; corrigido no novo otimizador |
| A2 | **Cúspide elétron-núcleo de Kato não satisfeita**: o orbital 1s = e^(−ζr) dá cúspide −ζ₁ₛ ≈ −5,85, não −Z = −6; o termo (ζ − Z)/r na energia local aumenta a variância. A cúspide e-e (1/2 e 1/4) está correta | média (variância, não viés) | documentado; os termos SM novos não alteram a cúspide (teste) |
| A3 | **Sementes sobrepostas**: na iteração *it* o walker *w* usa a semente 500+it+w, a mesma do walker w−1 na iteração it+1. Iterações consecutivas usam os mesmos fluxos aleatórios; as fases Slater e SJ e as rodadas finais (semente 11) também compartilham fluxos | média (correlações entre pontos ditos independentes) | novo esquema `chave(semente, fase, iteração)` + splitmix por walker; modo `legado` preservado |
| A4 | `cpp/walker.cuh`, `measure()`: potencial nuclear usa `a.n` (número de elétrons) como Z | baixa hoje (átomos neutros), **bug para íons** | documentado; não corrigido no código original |
| A5 | Inversão de Gauss-Jordan completa a cada movimento aceito: O(n³) por movimento ⇒ O(N⁴) por sweep | desempenho | novo motor usa Sherman-Morrison O(n²) + recomposição periódica (desvio medido < 1e-9) |
| A6 | Sistema SR resolvido por inversa explícita (CUDA/Fortran) | baixa para 4×4 | novo otimizador: solve / Cholesky / espectral / SVD |
| A7 | Erro estatístico = desvio-padrão das médias por walker / √W: **válido** (cadeias independentes, 400–4000 sweeps cada); mas as médias "do último terço" das energias do SR não são independentes por causa de A3 | informativo | novo motor guarda séries por bloco: tau_int, ESS e IC 95% |
| A8 | Virial −V/T ≈ 2,02 para SJ: a família com coeficientes de cúspide fixos não é fechada por mudança de escala, então o virial não precisa ser 2 | nenhum | esperado |

## 4. Geração de números aleatórios e Metropolis

xorshift64* com estado inicial embaralhado por splitmix64 (as mesmas operações
nas quatro linguagens). Metropolis de um elétron por vez com passo uniforme num
cubo; o passo de cada elétron é ajustado só no aquecimento (balanço detalhado
preservado na produção). As inversas são recompostas no fim do aquecimento.

## 5. Testes automatizados

`python run.py --test` (ou `pytest tests`): 32 testes, cerca de 2 s depois da compilação.
Cobrem derivadas analíticas x diferenças finitas, H exato, He analítico,
virial, antissimetria, rotações, cúspides e-e e e-n, estabilidade de
Sherman-Morrison, reprodutibilidade bit a bit, paridade com o código original,
sementes sem sobreposição, detecção de matriz singular, blocking e tau_int
(processo AR(1) com tau conhecido).

Ainda **não** automatizados: concordância CPU x GPU do novo motor (ainda não
há versão GPU do motor geral) e concordância entre linguagens para modelos além
de M1. A concordância entre linguagens para M1 já está estabelecida pelos
benchmarks existentes (`benchmark_seis.py`, tolerância 1e-9 Ha).
