import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import main

EFEITO = 1000


@pytest.fixture(scope="module")
def simulado():
    """Dados com efeito conhecido, em que os mais pobres participam mais."""
    s, n = np.random.default_rng(0), 6000
    renda = s.gamma(2, 3000, n) * (s.random(n) > 0.2)
    d = pd.DataFrame({"age": s.integers(18, 55, n), "educ": s.integers(5, 16, n), "black": s.integers(0, 2, n), "hisp": s.integers(0, 2, n),
                      "marr": s.integers(0, 2, n), "nodegree": s.integers(0, 2, n), "re74": renda, "re75": renda * s.uniform(0.8, 1.2, n)})
    d["treat"] = (s.random(n) < 1 / (1 + np.exp(0.0005 * renda - 1))).astype(int)
    d["re78"] = 2000 + 0.9 * renda + 100 * d["educ"] + EFEITO * d["treat"] + s.normal(0, 500, n)
    return d


def test_comparacao_direta_erra_e_os_outros_metodos_acertam(simulado):
    assert main.diferenca_simples(simulado) < 0  # o viés troca até o sinal
    assert main.regressao(simulado) == pytest.approx(EFEITO, abs=60)
    assert main.duplamente_robusto(simulado) == pytest.approx(EFEITO, abs=60)
    assert main.ponderacao(simulado) == pytest.approx(EFEITO, abs=350)
    assert main.pareamento(simulado) == pytest.approx(EFEITO, abs=350)


def test_ponderacao_equilibra_os_grupos(simulado):
    assert main.desequilibrio(simulado).max() > 0.5
    assert main.desequilibrio(simulado, main.pesos_controle(simulado)).max() < 0.15


def test_permutacao_sem_efeito_da_p_alto(simulado):
    s = np.random.default_rng(1)
    sem_efeito = pd.DataFrame({"treat": s.integers(0, 2, 200), "re78": s.normal(size=200)})
    assert main.teste_permutacao(sem_efeito, 500) > 0.05
