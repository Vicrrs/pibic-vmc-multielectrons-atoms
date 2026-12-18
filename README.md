# vmc-multielectron-atoms

## CPU x GPU com Docker

Requisitos: GPU NVIDIA, driver instalado e [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
docker compose build
# Hidrogênio
docker compose run --rm benchmark                               # benchmark CPU x GPU
docker compose run --rm benchmark python vmc_hidrogenio_gpu.py  # VMC do hidrogênio na GPU

# Átomos He até Ne (Slater-Jastrow)
docker compose run --rm benchmark python benchmark_atomos_cpu_vs_gpu.py          # CPU x GPU
docker compose run --rm benchmark python benchmark_atomos_cpu_vs_gpu.py He Ne --walkers 16384
docker compose run --rm benchmark python vmc_atomos_slater_jastrow_numba.py      # projeto na CPU
docker compose run --rm -e VMC_BACKEND=gpu benchmark python vmc_atomos_slater_jastrow_numba.py  # na GPU
```

* `benchmark_cpu_vs_gpu.py`: o mesmo walker do hidrogênio compilado para CPU
  (`@njit(parallel=True)`) e GPU (`@cuda.jit`).
* `vmc_atomos_gpu.py`: kernel CUDA dos átomos (1 thread = 1 walker), que chama as
  MESMAS funções físicas `@njit` do `vmc_atomos_slater_jastrow_numba.py`.
  Com `VMC_BACKEND=gpu`, o script dos átomos inteiro (otimização SR + rodadas finais)
  roda na GPU e salva em `resultados/atomos_gpu/`.
* `benchmark_atomos_cpu_vs_gpu.py`: mesma simulação, mesma semente, na CPU e na GPU,
  para cada átomo; as energias saem idênticas. Saída em `resultados/cpu_vs_gpu/`.

O código usa float64; GPUs GeForce fazem float64 a 1/64 da velocidade de float32,
então o ganho da GPU aqui é modesto (~2-3x numa RTX 4050 contra 12 threads de CPU).

Sem GPU os scripts rodam no simulador CUDA do Numba (`NUMBA_ENABLE_CUDASIM=1`, como no CI).

## Carbono em Fortran com Docker

O [programa Fortran](fortran/carbono.F90) reproduz as otimizações Slater e
Slater-Jastrow do carbono e as medidas de energia do código Numba. Usa GFortran 13
com OpenMP na CPU e OpenACC na GPU NVIDIA. A GPU executa os walkers e a CPU
agrega as medidas e calcula o passo SR. A versão CPU dispensa GPU.

```bash
docker build -t vmc-fortran fortran
mkdir -p resultados/fortran
docker run --rm vmc-fortran ./cpu > resultados/fortran/cpu.csv
docker run --rm --gpus all vmc-fortran ./gpu > resultados/fortran/gpu.csv
docker run --rm vmc-fortran ./cpu 150 100000 > resultados/fortran/cpu150.csv
python fortran/comparar.py
```

O script de comparação usa NumPy e Matplotlib no host. Os comandos substituem
os CSVs e o gráfico correspondentes. Para um teste curto, use `./cpu quick`
ou `./gpu quick` dentro do contêiner. Os argumentos numéricos são a quantidade
de iterações por fase e o deslocamento das sementes (padrões 60 e 0).

Cada fase usa 1024 walkers × 400 sweeps por iteração. A linha de iteração 0
contém a medida final com 4096 walkers × 4000 sweeps e os parâmetros médios
do último terço da fase. Todas as rodadas completas usam 300 sweeps de
aquecimento. As sementes seguem o Python, inclusive a sobreposição entre
iterações consecutivas. Por isso, os pontos da curva não são independentes.

## Velocidade de He a Ne em Python e Fortran

![Tempo por átomo](resultados/velocidade/comparacao.png)

Cada tempo inclui aquecimento, amostragem, histogramas de 200 bins e retorno
dos resultados ao host. A compilação, a inicialização do Docker e a otimização
SR ficam fora da medição. Os quatro motores usam os mesmos parâmetros
Slater-Jastrow salvos, float64 e semente 77. São três repetições para medir
variação de tempo, com 4096 walkers, 300 sweeps de aquecimento e 400 de produção.

O gráfico registra o i5-13420H (12 threads) e a RTX 4050 Laptop usados aqui.
Os tempos comparam implementações específicas. Por exemplo, na GPU o Numba
acumula histogramas com operações atômicas e o OpenACC transfere histogramas
por walker para redução na CPU. O Fortran usa buffers de tamanho fixo para
até cinco orbitais por spin e quatro parâmetros, inclusive nos átomos menores.

Para refazer as medições, use as imagens Docker acima e o ambiente Python
do projeto na raiz. Os comandos substituem os CSVs e o gráfico.

```bash
docker compose build benchmark
docker build -t vmc-fortran fortran
mkdir -p resultados/velocidade
python benchmark_quatro.py entrada > resultados/velocidade/entrada.txt
docker run --rm --gpus all -e NUMBA_NUM_THREADS=12 -v "$PWD:/app:ro" vmc-multielectron-atoms:gpu python benchmark_quatro.py python > resultados/velocidade/python.csv
docker run --rm -i -e OMP_NUM_THREADS=12 vmc-fortran ./bench_cpu < resultados/velocidade/entrada.txt > resultados/velocidade/ft_cpu.csv
docker run --rm -i --gpus all vmc-fortran ./bench_gpu < resultados/velocidade/entrada.txt > resultados/velocidade/ft_gpu.csv
python benchmark_quatro.py plotar
```

O último comando verifica se cada energia difere da referência Python CPU
em até 0,1 erro padrão e gera o gráfico e a tabela de medianas em segundos.

## He a C em C++, Python e Fortran

![Seis implementações](resultados/seis/comparacao.png)

O [benchmark C++](cpp/benchmark.cpp) compartilha o walker entre OpenMP
e CUDA nativo. O teste mede produção VMC com os parâmetros já otimizados,
semente 77, três repetições e histogramas de 200 bins. Inclui aquecimento,
transferências e redução no host. A inicialização e a compilação ficam fora
do cronômetro. C++ e Fortran GPU usam histogramas por walker. Python GPU
usa histogramas globais com atualizações atômicas.

Execute na raiz com as imagens do benchmark anterior. C++ foi compilado
no host com G++ 15.2 e CUDA 13.1 para a RTX 4050 Laptop. Ajuste
`NVCC` e `ARCH` no comando make para outros ambientes.

```bash
make -C cpp
mkdir -p resultados/seis
python benchmark_seis.py entrada > resultados/seis/entrada.txt
OMP_NUM_THREADS=12 cpp/cpu < resultados/seis/entrada.txt > resultados/seis/cpp_cpu.csv
cpp/gpu < resultados/seis/entrada.txt > resultados/seis/cpp_gpu.csv
docker run --rm -i -e OMP_NUM_THREADS=12 vmc-fortran ./bench_cpu < resultados/seis/entrada.txt > resultados/seis/ft_cpu.csv
docker run --rm -i --gpus all vmc-fortran ./bench_gpu < resultados/seis/entrada.txt > resultados/seis/ft_gpu.csv
docker run --rm --gpus all -e NUMBA_NUM_THREADS=12 -v "$PWD:/app:ro" vmc-multielectron-atoms:gpu python benchmark_seis.py python > resultados/seis/python.csv
python benchmark_seis.py plotar
```

O último comando confere as energias e erros padrão com tolerância absoluta
de 1e-9 Ha em relação ao Python CPU e salva as medianas em segundos.
As três repetições usam as mesmas cadeias para medir a variação do tempo.

## Otimização do carbono em CUDA nativo

[carbono.cu](CUDA/carbono.cu) mantém na GPU as posições, os geradores
aleatórios, as medidas por walker, as reduções, o sistema SR e a atualização
dos quatro parâmetros. A CPU agenda os kernels e recebe o histórico ao final.
O código compartilha [walker.cuh](cpp/walker.cuh) com o benchmark C++.
Assim como o otimizador Fortran, dispensa os histogramas durante o SR.

Na raiz, com CUDA Toolkit 13.1 e uma RTX 4050 Laptop, execute

```bash
make -C CUDA carbono carbono_full
python CUDA/medir.py
python CUDA/comparar.py
```

Para repetir só um caso, passe `base`, `carga` ou `full` a `medir.py`.
Os comandos substituem os arquivos correspondentes em `resultados/cuda/`.
A comparação requer as três execuções e o histórico `resultados/fortran/cpu.csv`.
O binário também pode ser chamado diretamente com `CUDA/carbono 60 1024`.
O terceiro argumento opcional `indep` separa as faixas de sementes entre
iterações, fases e rodadas finais de uma mesma execução.

| Caso | Walkers SR | Walkers finais | Sementes | Kernel de amostragem |
|---|---:|---:|---|---|
| base | 1.024 | 4.096 | Mesmas do Fortran | Padrão |
| carga | 16.384 | 16.384 | Faixas separadas | Padrão |
| full | 32.768 | 32.768 | Faixas separadas | Limite de registradores ajustado |

Cada caso executa 60 passos SR para Slater e 60 para Slater-Jastrow,
com 300 sweeps de aquecimento, 400 de produção por iteração e 4.000
na medida final de cada fase. A linha de iteração 0 usa a média dos
parâmetros das 20 últimas iterações da fase. A incerteza dessa linha
mede a dispersão das médias dos walkers para os parâmetros escolhidos.

O monitor `nvidia-smi` amostra a atividade global do dispositivo 0 a cada
500 ms. A ocupação teórica do kernel de amostragem é calculada pelo limite
de blocos residentes por SM multiplicado por 64 threads por bloco, dividido
por 1.536 threads por SM nesta GPU. O limite vale para a amostragem.
As reduções usam 29 blocos e o sistema SR de dimensão 3 ou 4 é resolvido
por uma thread na GPU. Atividade, ocupação teórica e desempenho aritmético
são métricas distintas. Em particular, reduzir registradores pode gerar
mais acessos à memória local. Os casos variam a carga e as sementes, então
seus tempos totais não isolam o efeito do limite de registradores.

## Comparação de sete versões de He a C

![Medianas em milissegundos](resultados/sete/comparacao.png)

O benchmark mede a produção com parâmetros fixos, incluindo histogramas.
C++ GPU e CUDA usam o mesmo kernel para os walkers. C++ GPU transfere
os resultados individuais para redução na CPU. A versão CUDA faz também
a redução dos momentos, histogramas e erro padrão na GPU. A otimização
SR do carbono fica fora desta comparação.

Para repetir as medições com as imagens e ferramentas da seção de C++,
execute na raiz do repositório. O script substitui os CSVs em resultados/sete.

```bash
make -C cpp
make -C CUDA benchmark
mkdir -p resultados/sete
python benchmark_seis.py entrada > resultados/sete/entrada.txt
bash CUDA/benchmark_sete.sh
python benchmark_sete.py
```

A última linha verifica energias e erros e gera o gráfico em PNG e PDF.
A tabela de medianas registra tempos em segundos.

## Motor VMC geral e investigação do platô do carbono

O pacote [vmc/](vmc/) generaliza o código Numba original, que continua intacto
como referência. Ele implementa orbitais de Slater multi-zeta, vários
determinantes com atualização de Sherman-Morrison e um Jastrow com termos
elétron-núcleo, elétron-elétron e elétron-elétron-núcleo. Os modelos M0 a M6
cobrem os átomos de H a Ne. Com as sementes antigas, o pacote reproduz
exatamente o resultado histórico do carbono.

```bash
python run.py --test                                   # testes automatizados
python run.py --atom C --experiment reproducao         # platô original
python run.py --atom C --experiment estabilidade       # limite de estabilidade do SR
python run.py --atom C --experiment triagem            # passo, tau, agendas, regularização
python run.py --atom C --experiment confirmacao        # 5 sementes independentes
python run.py --atom C --experiment modelos            # funções de onda M0 a M6
python run.py --generate-plots                         # gráficos em plots/
```

Cada execução grava dados brutos e metadados em `resultados/experimentos/`.
O relatório está em [docs/relatorio/](docs/relatorio/).
