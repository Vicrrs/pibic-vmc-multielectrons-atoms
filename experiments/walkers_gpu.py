"""Experimento F (CUDA nativo, CUDA/carbono_sr): número de walkers x tau.

Usa o otimizador SR inteiramente na GPU (fases Slater e Slater-Jastrow, 60
iterações, sementes independentes 'indep'); o passo máximo fica em 0.1.
Grava CSV bruto de cada execução, telemetria do nvidia-smi e um resumo.

  python -m experiments.walkers_gpu [--taus 0.2 0.05] [--walkers 1024 4096 ...]
"""
import argparse
import csv
import io
import os
import subprocess
import time

import numpy as np

from vmc.registro import RAIZ, Execucao

EXE = os.path.join(RAIZ, "CUDA", "carbono_sr")


def ler(texto):
    linhas = list(csv.DictReader(io.StringIO(texto)))
    sj = [r for r in linhas if r["fase"] == "SJ"]
    final = [r for r in sj if r["iter"] == "0"][0]
    hist = [r for r in sj if r["iter"] != "0"]
    z = np.array([float(r["z1s"]) for r in hist])
    d = np.diff(z)
    return dict(E=float(final["E_Ha"]), erro=float(final["erro_Ha"]),
                z1s=float(final["z1s"]), z2s=float(final["z2s"]), z2p=float(final["z2p"]),
                beta=float(final["beta"]),
                z1s_pico_a_pico_ult20=float(z[-20:].max() - z[-20:].min()),
                corr_passos_z1s=float(np.mean(np.sign(d[-20:-1]) * np.sign(d[-19:]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taus", nargs="*", type=float, default=[0.2, 0.05])
    ap.add_argument("--walkers", nargs="*", type=int,
                    default=[1024, 4096, 8192, 16384, 32768, 65536])
    ap.add_argument("--iters", type=int, default=60)
    a = ap.parse_args()
    ex = Execucao("walkers_gpu", vars(a))
    res = {}
    for tau in a.taus:
        res[str(tau)] = []
        for W in a.walkers:
            base = f"tau{tau}_W{W}"
            with open(ex.caminho(base + "_gpu.csv"), "w", encoding="utf-8") as g:
                mon = subprocess.Popen(["nvidia-smi", "-i", "0", "-lms", "1000",
                                        "--query-gpu=timestamp,utilization.gpu,power.draw,"
                                        "temperature.gpu,clocks.sm,memory.used",
                                        "--format=csv,nounits"], stdout=g)
                t0 = time.perf_counter()
                try:
                    p = subprocess.run([EXE, str(a.iters), str(W), "indep", str(tau), "0.1"],
                                       capture_output=True, text=True, check=True)
                finally:
                    mon.terminate()
                    mon.wait()
                dt = time.perf_counter() - t0
            with open(ex.caminho(base + ".csv"), "w", encoding="utf-8") as f:
                f.write(p.stdout)
            with open(ex.caminho(base + ".log"), "w", encoding="utf-8") as f:
                f.write(p.stderr)
            tel = np.genfromtxt(ex.caminho(base + "_gpu.csv"), delimiter=",", skip_header=1,
                                usecols=(1, 2, 3, 4, 5))
            tel = np.atleast_2d(tel)
            linha = dict(W=W, tau=tau, tempo_s=dt, **ler(p.stdout),
                         potencia_media_W=float(np.nanmean(tel[:, 1])),
                         energia_J=float(np.nanmean(tel[:, 1]) * dt),
                         temp_max_C=float(np.nanmax(tel[:, 2])),
                         clock_sm_mediano_MHz=float(np.nanmedian(tel[:, 3])),
                         mem_usada_max_MiB=float(np.nanmax(tel[:, 4])))
            res[str(tau)].append(linha)
            print(f"tau={tau} W={W:6d}  E={linha['E']:.5f}+-{linha['erro']:.5f}  "
                  f"z1s p-p={linha['z1s_pico_a_pico_ult20']:.3f}  t={dt:.0f}s  "
                  f"P={linha['potencia_media_W']:.0f}W  T={linha['temp_max_C']:.0f}C", flush=True)
            ex.salvar_json("walkers.json", res)
    ex.concluir()


if __name__ == "__main__":
    main()
