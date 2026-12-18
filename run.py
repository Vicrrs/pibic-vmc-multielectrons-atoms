#!/usr/bin/env python3
"""Interface única para os experimentos VMC (ver docs/relatorio/README.md).

Exemplos:
  python run.py --ambiente                                   # registra hardware/software
  python run.py --atom C --experiment reproducao             # Etapa 1
  python run.py --atom C --experiment estabilidade           # Etapa 2 (Hessiana x S)
  python run.py --atom C --experiment triagem [--filtro A_ B_] [--iters 150]
  python run.py --atom C --experiment confirmacao
  python run.py --atom C --experiment modelos [--models M1 M2 M3 M5 M6]
  python run.py --atom C --model M3 --optimize               # uma otimização avulsa
  python run.py --retomar <id> --experiment triagem          # retoma uma execução
  python run.py --generate-plots                             # figuras de todas as execuções
  python run.py --test                                       # testes automatizados

Os resultados ficam em resultados/experimentos/<experimento>/<id>/ e nunca são
sobrescritos (cada execução tem identificador próprio).
"""
import argparse
import json
import os
import subprocess
import sys

RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RAIZ)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atom", default="C")
    ap.add_argument("--backend", default="python-cpu", choices=["python-cpu"],
                    help="o motor geral existe por enquanto só em Python/Numba CPU")
    ap.add_argument("--experiment")
    ap.add_argument("--model", default="M1")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--optimize", action="store_true")
    ap.add_argument("--iters", type=int)
    ap.add_argument("--walkers", type=int)
    ap.add_argument("--tau", type=float)
    ap.add_argument("--passo-max", type=float)
    ap.add_argument("--filtro", nargs="*")
    ap.add_argument("--retomar")
    ap.add_argument("--ambiente", action="store_true")
    ap.add_argument("--generate-plots", action="store_true")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()

    if a.test:
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", os.path.join(RAIZ, "tests")]))
    if a.ambiente:
        from vmc.registro import ambiente
        os.makedirs(os.path.join(RAIZ, "resultados", "ambiente"), exist_ok=True)
        amb = ambiente()
        with open(os.path.join(RAIZ, "resultados", "ambiente", "ambiente.json"), "w", encoding="utf-8") as f:
            json.dump(amb, f, indent=1)
        print(json.dumps(amb, indent=1))
        return
    if a.generate_plots:
        from experiments import graficos
        graficos.todos()
        return

    from vmc.registro import Execucao
    from experiments import sr_carbono as X
    exp = a.experiment or ("otimizacao" if a.optimize else None)
    if not exp:
        ap.print_help()
        return
    cfg = {k: v for k, v in vars(a).items() if v not in (None, False)}
    ex = Execucao(exp, cfg, id_=a.retomar)
    print(f"execução {ex.id} -> {ex.pasta}", flush=True)

    def log(t):
        print(t, flush=True)
        with open(ex.caminho("log.txt"), "a", encoding="utf-8") as f:
            f.write(t + "\n")

    if exp == "reproducao":
        X.reproducao(ex, log=log)
    elif exp == "estabilidade":
        X.estabilidade(ex, log=log)
    elif exp == "triagem":
        X.triagem(ex, iters=a.iters or 150, filtro=a.filtro, log=log)
    elif exp == "confirmacao":
        from experiments.planos import finalistas_confirmacao
        X.confirmacao(ex, finalistas_confirmacao(), iters=a.iters or 300, log=log)
    elif exp == "modelos":
        from experiments import funcoes_onda
        funcoes_onda.comparar(ex, a.atom, a.models, iters=a.iters, log=log)
    elif exp == "otimizacao":
        from dataclasses import replace
        from vmc.modelos import construir_modelo
        from vmc.sr import OpcoesSR
        m = construir_modelo(a.atom, a.model)
        op = OpcoesSR(iters=a.iters or 150, W=a.walkers or 1024)
        if a.tau:
            op = replace(op, tau=a.tau)
        if a.passo_max:
            op = replace(op, passo_max=a.passo_max)
        X.rodar_config(ex, f"{a.atom}_{a.model}", m, m.p0, op, avaliacao=(16384, 2000, 1), log=log)
    else:
        sys.exit(f"experimento desconhecido: {exp}")
    ex.concluir()


if __name__ == "__main__":
    main()
