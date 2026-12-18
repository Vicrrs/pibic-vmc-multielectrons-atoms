"""Proveniência dos experimentos: ambiente, hardware, versões, commit e sementes.

Cada execução recebe um identificador único e grava em
resultados/experimentos/<experimento>/<id>/:
  meta.json        configuração, sementes, hardware, software, git, tempos
  *.csv / *.json   dados brutos
Nada é sobrescrito: uma nova execução cria uma nova pasta.
"""
import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import uuid

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cmd(args, cwd=RAIZ):
    try:
        return subprocess.run(args, cwd=cwd, capture_output=True, text=True,
                              timeout=30, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def git():
    diff = _cmd(["git", "diff", "HEAD"])
    return dict(commit=_cmd(["git", "rev-parse", "HEAD"]),
                ramo=_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
                alterado=bool(_cmd(["git", "status", "--porcelain"])),
                hash_diff=hashlib.sha256(diff.encode()).hexdigest()[:16])


def _meminfo():
    out = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for linha in f:
                k, v = linha.split(":")
                if k in ("MemTotal", "MemAvailable"):
                    out[k] = int(v.split()[0]) / 1024 ** 2
    except OSError:
        pass
    return out


def gpus():
    if not shutil.which("nvidia-smi"):
        return []
    q = ("name,compute_cap,memory.total,memory.free,driver_version,power.limit,"
         "power.max_limit,temperature.gpu,clocks.max.sm,clocks.max.mem,pcie.link.gen.max,"
         "pcie.link.width.max")
    out = _cmd(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"])
    lista = []
    for linha in out.splitlines():
        v = [x.strip() for x in linha.split(",")]
        lista.append(dict(zip(q.split(","), v)))
    try:  # SMs e taxas por meio do Numba CUDA, quando disponível
        from numba import cuda  # pylint: disable=import-outside-toplevel
        if cuda.is_available():
            for i, g in enumerate(cuda.gpus):
                with g:
                    d = cuda.get_current_device()
                    if i < len(lista):
                        lista[i]["SMs"] = d.MULTIPROCESSOR_COUNT
                        lista[i]["clock_kHz"] = d.CLOCK_RATE
    except Exception:  # noqa: BLE001  pylint: disable=broad-except
        pass
    return lista


def ambiente():
    import numba  # pylint: disable=import-outside-toplevel
    cpu = ""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for linha in f:
                if linha.startswith("model name"):
                    cpu = linha.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    nvccs = {p: _cmd([p, "--version"]).split("\n")[-1]
             for p in {shutil.which("nvcc"), "/usr/local/cuda/bin/nvcc"} if p and os.path.exists(p)}
    return dict(
        data=dt.datetime.now().isoformat(timespec="seconds"),
        maquina=platform.node(), sistema=platform.platform(), arquitetura=platform.machine(),
        cpu=cpu, threads_logicas=os.cpu_count(), nucleos_fisicos=_nucleos_fisicos(),
        memoria_GiB=_meminfo(), gpus=gpus(),
        python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
        numba_threads=numba.get_num_threads(),
        gcc=_cmd(["gcc", "--version"]).split("\n")[0],
        nvcc=nvccs,
        gfortran=_cmd(["gfortran", "--version"]).split("\n")[0],
        docker=_cmd(["docker", "--version"]), git=git())


def _nucleos_fisicos():
    out = _cmd(["lscpu", "-p=CORE"])
    nucleos = {x for x in out.splitlines() if x and not x.startswith("#")}
    return len(nucleos) or None


def _json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


class Execucao:
    """Pasta e metadados de uma execução de experimento."""

    def __init__(self, experimento, config, pasta_base=None, id_=None):
        self.id = id_ or (dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
        base = pasta_base or os.path.join(RAIZ, "resultados", "experimentos", experimento)
        self.pasta = os.path.join(base, self.id)
        os.makedirs(self.pasta, exist_ok=True)
        self.meta = dict(id=self.id, experimento=experimento, config=config,
                         ambiente=ambiente(), inicio=dt.datetime.now().isoformat(timespec="seconds"))
        self.salvar_meta()

    def caminho(self, nome):
        return os.path.join(self.pasta, nome)

    def salvar_json(self, nome, obj):
        with open(self.caminho(nome), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1, default=_json)

    def salvar_meta(self, **extra):
        self.meta.update(extra)
        self.salvar_json("meta.json", self.meta)

    def concluir(self, **extra):
        self.salvar_meta(fim=dt.datetime.now().isoformat(timespec="seconds"), concluido=True, **extra)


def carregar_json(caminho):
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)
