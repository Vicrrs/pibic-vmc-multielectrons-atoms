"""Monitora o uso global da GPU durante a otimização, sem processar o VMC."""
import subprocess
from pathlib import Path
import sys

pasta = Path("resultados/cuda")
pasta.mkdir(exist_ok=True, parents=True)
casos = {"base": ["60", "1024"], "carga": ["60", "16384", "indep"],
         "full": ["60", "32768", "indep"]}
for nome in sys.argv[1:] or casos:
    exe = "CUDA/carbono_full" if nome == "full" else "CUDA/carbono"
    args = casos[nome]
    with (pasta / f"{nome}_gpu.csv").open("w") as gpu, \
         (pasta / f"{nome}.csv").open("w") as dados, \
         (pasta / f"{nome}.log").open("w") as log:
        monitor = subprocess.Popen(["nvidia-smi", "-i", "0", "-lms", "500",
            "--query-gpu=timestamp,utilization.gpu,utilization.memory,power.draw,temperature.gpu",
            "--format=csv,nounits"], stdout=gpu)
        try:
            subprocess.run([exe, *args], stdout=dados, stderr=log, check=True)
        finally:
            monitor.terminate()
            monitor.wait()
        if monitor.returncode not in (-15, 0):
            raise RuntimeError("Erro no monitoramento da GPU")
