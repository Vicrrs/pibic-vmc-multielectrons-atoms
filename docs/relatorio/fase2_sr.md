# Fase 2 — O platô do carbono e a oscilação do SR

Todos os números abaixo vêm das execuções gravadas em
`resultados/experimentos/` (identificador entre colchetes). Energias em hartree.
E_HF = −37,688619 e E_exata = −37,845000 (mesmo Hamiltoniano não relativístico).

## Etapa 1 — Reprodução [reproducao/20261217-000148-8f7879]

Com o novo motor (`vmc/`) e as **sementes antigas**, o protocolo original
(60 + 60 iterações SR, 1024 walkers × 400 sweeps, rodada final 4096 × 4000,
semente 11) reproduz exatamente o resultado histórico:

| | original | reprodução |
|---|---|---|
| Slater | −37,60403 ± 0,00750 | −37,60403 ± 0,00750 |
| Slater-Jastrow | −37,69202 ± 0,00358 | −37,69202 ± 0,00358 |
| (ζ1s, ζ2s, ζ2p, β) | 5,8502 1,8349 1,8067 0,9543 | 5,8502 1,8349 1,8067 0,9543 |

## Etapa 2 — Origem da oscilação [estabilidade/20261217-000241-a9ccbc]

O histórico do CUDA mostra que, nas últimas 40 iterações, ζ1s alterna entre dois
valores (ex.: 5,804 ↔ 5,904) com |Δζ| = 0,100 = passo_max em **todas** as
iterações e troca de sinal em 100% delas. O padrão é o mesmo com 1.024, 16.384 e
32.768 walkers, logo **não é ruído de amostragem** (H1 não explica a oscilação).

**Modelo.** Perto do mínimo, E ≈ E* + ½ δᵀHδ e f = ½∇E, logo o SR sem limitação
de passo é δ ← (I − τ/2 · S⁻¹H) δ. A iteração só é estável se τλ/2 < 2 para todo
autovalor λ de S⁻¹H. Para o caroço 1s hidrogenoide, d²E/dζ² = 2 (dois elétrons)
e S₁₁ = var(r₁ + r₂) = 3/(2ζ²) ≈ 0,044 em ζ = 5,85, então λ ≈ 46 e τ_c ≈ 0,09.

**Medida.** H estimada por diferenças centrais do gradiente com amostragem
correlacionada (8192 walkers × 1000 sweeps por ponto) e S no ponto ótimo:

| | valor medido | estimativa hidrogenoide |
|---|---|---|
| S₁₁ | 0,0395 | 0,0438 |
| H₁₁ = d²E/dζ1s² | 1,70 | 2 |
| autovalores de S⁻¹H (reg. 1%) | 1,04 · 2,36 · 7,51 · **43,4** | — |
| τ crítico = 4/λ_max | **0,092** | 0,088 |
| fator por iteração com τ = 0,2 | **−3,34** (instável) | −3,6 |

Com τ = 0,2 o modo do caroço é amplificado 3,3× por iteração, com sinal
alternado; a limitação |dp| ≤ passo_max impede a divergência e o sistema fica
preso num ciclo-limite de período 2 com amplitude pico a pico = passo_max.
É um efeito determinístico do otimizador (**H2 confirmada para a oscilação**).
A matriz S é bem condicionada (cond ≈ 110), então **H6 não participa** para M1.

![estabilidade](../../plots/g09b_estabilidade_linear_sr.png)

## Etapa 3 — Triagem [triagem/20261217-000657-aef9dd]

1024 walkers × 400 sweeps, 150 iterações, sementes independentes, mesmo ponto de
partida (Slater otimizado original + β = 0,5). "E (1/3)" é a média das energias
de otimização do último terço; serve para triagem, não como resultado final.

| configuração | E (1/3) | p-p ζ1s | corr(Δζ_t, Δζ_t−1) | saturação |
|---|---|---|---|---|
| original (τ 0,2, passo 0,1, reg 1e-2) | −37,69140 ± 0,00156 | 0,1000 | −1,00 | 1,00 |
| A: passo 0,05 / 0,025 / 0,01 | −37,6974 / −37,6975 / −37,6977 | 0,050 / 0,027 / 0,014 | −1,00 / −1,00 / −0,93 | 1,0 / 0,97 / 0,90 |
| A: passo 0,005 / 0,001 | −37,617 / −37,393 (não convergiu) | — | +1,00 | 1,00 |
| B: τ 0,1 | −37,69580 ± 0,00145 | 0,1000 | −1,00 | 1,00 |
| **B: τ 0,05** | **−37,69948 ± 0,00128** | 0,0143 | −0,52 | 0,00 |
| B: τ 0,01 / 0,005 | −37,685 / −37,626 (lento demais) | 0,003 / 0,013 | | 0,00 |
| C: decaimento exponencial (γ 0,98) | −37,69943 ± 0,00125 | 0,0029 | −0,31 | 0,00 |
| C: 1/(1 + t/10) | −37,69632 ± 0,00127 | 0,0036 | +0,10 | 0,00 |
| C: potência t^−0,7 | −37,70145 ± 0,00139 | 0,0022 | +0,17 | 0,00 |
| **C: redução por oscilação (por componente)** | −37,70021 ± 0,00131 | **0,0000** | −0,31 | 0,00 |
| C: redução por oscilação (global) | −37,70117 ± 0,00128 | 0,0001 | −0,10 | 0,00 |
| C: região de confiança na métrica S, Δ = 0,05 (τ 0,2) | −37,66980 ± 0,00337 | **0,2981** | −1,00 | 0,83 |
| C: região de confiança Δ = 0,02, τ 0,05 | −37,69666 ± 0,00126 | 0,0127 | −0,66 | 0,00 |
| D: reg. 1e-1 … 1e-6 (τ 0,2) | −37,6914 … −37,6984 | 0,1000 em todas | −1,00 | 1,00 |
| D: Cholesky / espectral / SVD (τ 0,05) | −37,69948 (idênticos) | 0,0143 | | 0,00 |

Conclusões da triagem:

1. **A oscilação de amplitude 0,1 é eliminada** por qualquer τ abaixo do limite
   de estabilidade (τ = 0,05) e pelas agendas adaptativas; o critério de redução
   por oscilação a remove completamente (p-p < 1e-4).
2. Reduzir só o passo máximo **não** remove o ciclo: a amplitude acompanha o
   passo_max (0,05 → 0,05; 0,025 → 0,027). Passos muito pequenos impedem a convergência.
3. A regularização diagonal (1e-1 a 1e-6) não altera o ciclo: o problema não é
   condicionamento, é a escolha de τ.
4. A região de confiança na métrica de S **piora** o ciclo (p-p 0,30): como S₁₁ é
   pequeno, um raio fixo na métrica permite um Δζ1s grande.
5. O ganho de energia durante a otimização é de ≈ 6–10 mHa (penalidade da
   oscilação) — ordem de grandeza menor que a distância de 148 mHa até a
   energia exata.

![oscilação](../../plots/g01_g04_energia_e_zeta1s_por_iteracao.png)

## Experimento F — walkers (CUDA nativo, RTX 4050) [walkers_gpu, 60 iterações]

Otimização SR inteira na GPU, sementes independentes, rodada final
max(W, 4096) × 4000:

| W | E (τ = 0,2) | E (τ = 0,05) | p-p ζ1s (0,2 / 0,05) | tempo |
|---|---|---|---|---|
| 1.024 | −37,69540 ± 0,00337 | −37,69173 ± 0,00333 | 0,100 / 0,013 | 22 s |
| 4.096 | −37,69853 ± 0,00346 | −37,70234 ± 0,00388 | 0,100 / 0,009 | 48 s |
| 8.192 | −37,70037 ± 0,00274 | −37,69864 ± 0,00412 | 0,100 / 0,009 | 95 s |
| 16.384 | −37,69723 ± 0,00182 | −37,69579 ± 0,00202 | 0,100 / 0,009 | 168 s |
| 32.768 | −37,69704 ± 0,00151 | −37,69518 ± 0,00129 | 0,100 / 0,009 | 310 s |
| 65.536 | −37,69907 ± 0,00088 | −37,69503 ± 0,00089 | 0,100 / 0,009 | 615 s |

A correção também elimina a oscilação na implementação CUDA (confirmação entre
linguagens). Aumentar W reduz a incerteza como 1/√W, mas a energia **não** desce
(H1 não explica o platô). Com 65.536 walkers, τ = 0,2 ficou 4 mHa abaixo
de τ = 0,05 (≈ 3σ). Hipótese: com só 60 iterações, τ = 0,05 converge pouco o
modo lento (λ = 1,04, fator 0,974 por iteração). Ela está sendo testada com
300 iterações (abaixo).
Potência média 31–38 W, temperatura máxima 67 °C, sem throttling observado.

## Conclusão parcial da Fase 2

* **Causa da oscilação:** instabilidade linear do SR no modo do caroço 1s
  (τ = 0,2 > τ_c = 0,092). Medida, prevista analiticamente e eliminada.
* **Causa do platô:** a correção do otimizador muda a energia em poucos mHa,
  enquanto a distância até a energia exata é de ≈ 150 mHa. O platô
  **não é** de convergência (H2), amostragem (H1) nem condicionamento (H6). É
  uma limitação da função de onda (ver Fase 3).
