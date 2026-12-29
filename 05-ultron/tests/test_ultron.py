import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from ultron import agente, dados, modelo
from ultron.memoria import Memoria


@pytest.fixture
def carga():
    """Série artificial (só para teste) com padrão diário e semanal."""
    i = pd.date_range("2025-01-01", periods=24 * 120, freq="h")
    onda = 1000 + 200 * np.sin(i.hour / 24 * 2 * np.pi) - 100 * (i.day_of_week >= 5)
    ruido = np.random.default_rng(0).normal(0, 10, (len(i), 4))
    return pd.DataFrame(onda.to_numpy()[:, None] + ruido, index=i, columns=list(dados.SUBSISTEMAS))


def test_caracteristicas_nao_usam_o_futuro(carga):
    antes = modelo.caracteristicas(carga["SE"])
    alterada = carga["SE"].copy()
    corte = alterada.index[-24]
    alterada.loc[corte:] = 99999  # muda só as últimas 24 horas
    pd.testing.assert_frame_equal(antes, modelo.caracteristicas(alterada))


def test_validar_detecta_problemas(carga):
    assert dados.validar(carga) == []
    ruim = carga.copy()
    ruim.iloc[-5, 0] = 0
    ruim.iloc[-100:, 1] = np.nan
    assert len(dados.validar(ruim)) == 2


def test_regras_de_decisao():
    agora = pd.Timestamp("2025-06-01")
    campeao = {"erro_referencia": 2.0, "treinado_ate": "2025-05-01"}
    assert agente.decidir(None, None, agora)[0]
    assert not agente.decidir(campeao, 2.5, agora)[0]
    assert agente.decidir(campeao, 2.7, agora)[0]
    assert agente.decidir(campeao | {"treinado_ate": "2025-01-01"}, 2.0, agora)[0]


def test_ciclo_completo(carga, tmp_path):
    memoria = Memoria(tmp_path)
    primeiro = agente.executar_ciclo(carga, memoria)
    assert primeiro["acao"] == "PROMOVER" and primeiro["desafiante"] < primeiro["ingenuo"]
    futuras = memoria.previsoes("SE", (carga.index[-1] + agente.HORA).isoformat())
    assert len(futuras) == 24
    assert agente.executar_ciclo(carga, memoria)["acao"] == "MANTER"

    ruim = carga.copy()
    ruim.iloc[-5, 0] = 0
    assert agente.executar_ciclo(ruim, memoria)["acao"] == "PARAR"
    assert [d["acao"] for d in memoria.decisoes()] == ["PARAR", "MANTER", "PROMOVER"]


def test_api(carga, tmp_path, monkeypatch):
    import time

    from fastapi.testclient import TestClient

    from ultron import api

    monkeypatch.setattr(api, "coletar", lambda pasta: carga)
    with TestClient(api.criar_app(tmp_path)) as cliente:
        for _ in range(300):
            if cliente.get("/api/saude").json()["pronto"]:
                break
            time.sleep(0.1)
        assert len(cliente.get("/api/previsao?subsistema=S").json()["horas"]) == 24
        assert len(cliente.get("/api/historico").json()["horas"]) == 168
        assert cliente.get("/api/previsao?subsistema=XX").status_code == 422
        assert "ULTRON" in cliente.get("/").text
