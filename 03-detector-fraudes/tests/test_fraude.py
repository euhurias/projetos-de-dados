import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
import fraude


def test_divisao_respeita_o_tempo():
    df = pd.DataFrame({"Time": range(100)})
    treino, validacao, teste = fraude.dividir_no_tempo(df)
    assert (len(treino), len(validacao), len(teste)) == (60, 20, 20)
    assert treino["Time"].max() < validacao["Time"].min() < teste["Time"].min()


def test_custo_soma_fraude_perdida_e_revisoes():
    y, prob, valores = [1, 1, 0, 0], [0.9, 0.1, 0.8, 0.0], [100, 40, 10, 10]
    # Perde a fraude de 40 e revisa 2 alertas de 5.
    assert fraude.custo(y, prob, valores, limiar=0.5) == 50


def test_metricas():
    r = fraude.avaliar([1, 1, 0, 0], [0.9, 0.1, 0.8, 0.0], [100, 40, 10, 10], 0.5)
    assert (r["fraudes_detectadas"], r["alarmes_falsos"]) == (1, 1)
    assert (r["precisao"], r["recall"], r["custo_sem_modelo"]) == (0.5, 0.5, 140)


def test_limiar_separa_caso_perfeito():
    y = np.r_[np.zeros(990), np.ones(10)]
    limiar = fraude.melhor_limiar(y, y * 0.9 + 0.05, np.full(1000, 100.0))
    assert 0.05 < limiar <= 0.95
