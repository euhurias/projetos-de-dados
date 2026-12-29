import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
import main


def criar_tabela(n=60):
    sorteio = np.random.default_rng(0)
    rico = np.arange(n) >= n // 2
    return pd.DataFrame({c: sorteio.uniform(1, 2, n) * np.where(rico, 40, 5) for c in main.PERFIL}, index=[str(i) for i in range(n)])


def test_ler_serie_entende_os_simbolos_do_ibge():
    series = [{"localidade": {"id": str(i)}, "serie": {"2022": v}} for i, v in enumerate(["10.5", "-", "...", "X"])]
    lida = main.ler_serie([{"resultados": [{"series": series}]}])
    assert lida["0"] == 10.5 and lida["1"] == 0
    assert lida[["2", "3"]].isna().all()


def test_separar_nome_nos_dois_formatos():
    assert main.separar_nome("Santos - SP") == ("Santos", "SP")
    assert main.separar_nome("Angra dos Reis (RJ)") == ("Angra dos Reis", "RJ")
    assert main.separar_nome("Alta Floresta D'Oeste - RO") == ("Alta Floresta D'Oeste", "RO")


def test_grupos_seguem_a_ordem_da_renda():
    tabela = criar_tabela()
    grupos = main.agrupar(tabela, 2)
    assert set(grupos[:30]) == {1} and set(grupos[30:]) == {2}


def test_parecidas_ficam_no_mesmo_perfil():
    tabela = criar_tabela()
    vizinhas = main.parecidas(tabela, "0")
    assert "0" not in vizinhas.index and all(int(i) < 30 for i in vizinhas.index)
