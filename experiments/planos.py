"""Finalistas da Etapa 4, escolhidos a partir da triagem (Etapa 3).

A escolha está documentada em docs/relatorio/fase2_sr.md; a configuração
original (tau = 0.2, passo_max = 0.1) é sempre mantida como controle.
"""
from dataclasses import replace

from vmc.sr import OpcoesSR


def finalistas_confirmacao():
    base = OpcoesSR(W=1024, sweeps=400)
    return {
        "original_tau0.2": base,
        "tau0.05": replace(base, tau=0.05),
        "oscil": replace(base, agenda="oscil"),
        "pot0.7": replace(base, agenda="pot", alfa=0.7),
    }
