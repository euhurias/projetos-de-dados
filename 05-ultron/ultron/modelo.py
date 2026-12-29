"""CÉREBRO: transforma o histórico em características, treina e prevê as próximas 24 horas."""

import holidays
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .dados import SUBSISTEMAS

HORIZONTE = 24


def caracteristicas(serie: pd.Series) -> pd.DataFrame:
    """Só usa informação de 24 horas atrás ou mais.

    Por isso as mesmas colunas existem para qualquer hora de amanhã: sem vazamento do futuro.
    """
    i = serie.index
    x = pd.DataFrame(index=i)
    for atraso in (24, 48, 168, 336):
        x[f"carga_{atraso}h_antes"] = serie.shift(atraso)
    x["media_1_dia"] = serie.shift(24).rolling(24, min_periods=20).mean()
    x["media_7_dias"] = serie.shift(24).rolling(168, min_periods=140).mean()
    x["hora"], x["dia_semana"], x["dia_ano"] = i.hour, i.day_of_week, i.day_of_year
    feriados = holidays.Brazil(
        years=range(i[0].year, i[-1].year + 1), categories=("public", "optional")
    )
    feriado = pd.Series([d in feriados for d in i.date], index=i)
    x["feriado"] = feriado.astype(int)
    for atraso in (24, 168):  # a referência de ontem ou da semana passada era feriado?
        x[f"feriado_{atraso}h_antes"] = feriado.shift(atraso, fill_value=False).astype(int)
    return x


def treinar(carga: pd.DataFrame, ate: pd.Timestamp) -> dict:
    """Um modelo por subsistema, usando apenas dados ANTERIORES a `ate`."""
    modelos = {}
    for sub in SUBSISTEMAS:
        y = carga[sub].loc[carga.index < ate]
        x = caracteristicas(y)
        validas = y.notna() & x["carga_336h_antes"].notna()
        modelos[sub] = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, random_state=42
        ).fit(x[validas], y[validas])
    return modelos


def prever(modelos: dict, carga: pd.DataFrame, inicio, fim) -> pd.DataFrame:
    """Prevê cada hora entre início e fim, que pode chegar a 24 horas após o último dado."""
    indice = pd.date_range(carga.index[0], max(pd.Timestamp(fim), carga.index[-1]), freq="h")
    estendida = carga.reindex(indice)
    return pd.DataFrame(
        {
            sub: pd.Series(modelos[sub].predict(x), index=x.index)
            for sub in SUBSISTEMAS
            for x in [caracteristicas(estendida[sub]).loc[inicio:fim]]
        }
    )


def erro(real: pd.DataFrame, previsto: pd.DataFrame) -> float:
    """MAPE médio dos subsistemas: erro percentual médio (quanto menor, melhor)."""
    colunas = list(SUBSISTEMAS)
    return float(np.nanmean(((previsto[colunas] - real[colunas]) / real[colunas]).abs())) * 100


def previsao_ingenua(carga: pd.DataFrame, inicio, fim) -> pd.DataFrame:
    """Referência mínima: repetir a mesma hora da semana passada."""
    return carga.shift(168).loc[inicio:fim]
