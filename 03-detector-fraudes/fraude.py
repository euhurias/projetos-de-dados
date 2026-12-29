"""Funções do projeto: preparar os dados, criar modelos e medir o resultado."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

VARIAVEIS = [f"V{i}" for i in range(1, 29)] + ["Amount"]  # "Time" fica fora: é só a ordem
CUSTO_REVISAO = 5.0  # hipótese: custo, em euros, de um analista revisar um alerta


def carregar(caminho) -> pd.DataFrame:
    """Lê o CSV, remove linhas repetidas e ordena no tempo."""
    return pd.read_csv(caminho).drop_duplicates().sort_values("Time").reset_index(drop=True)


def dividir_no_tempo(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """60% treino, 20% validação, 20% teste, em ordem cronológica.

    Embaralhar deixaria o modelo "ver o futuro"; no mundo real ele só conhece o passado.
    """
    a, b = int(len(df) * 0.6), int(len(df) * 0.8)
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def criar_modelos() -> dict:
    escala = ColumnTransformer(
        [("valor", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), ["Amount"])],
        remainder=StandardScaler(),
    )
    return {
        "Sem modelo (referência)": DummyClassifier(strategy="prior"),
        "Regressão logística": make_pipeline(
            escala, LogisticRegression(class_weight="balanced", max_iter=1000)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=42,
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, l2_regularization=1.0,
            class_weight="balanced", random_state=42,
        ),
    }


def custo(y, probabilidade, valores, limiar: float) -> float:
    """Fraude não detectada custa o valor da compra; cada alerta custa uma revisão."""
    y, alerta = np.asarray(y), np.asarray(probabilidade) >= limiar
    perdidas = np.asarray(valores)[(y == 1) & ~alerta].sum()
    return float(perdidas + alerta.sum() * CUSTO_REVISAO)


def melhor_limiar(y, probabilidade, valores) -> float:
    """Procura o corte de menor custo. Deve ser usado só na VALIDAÇÃO."""
    candidatos = np.unique(np.quantile(probabilidade, np.linspace(0.9, 1, 400)))
    return float(min(candidatos, key=lambda c: custo(y, probabilidade, valores, c)))


def avaliar(y, probabilidade, valores, limiar: float) -> dict:
    y, alerta = np.asarray(y), np.asarray(probabilidade) >= limiar
    acertos = int(((y == 1) & alerta).sum())
    return {
        "pr_auc": round(float(average_precision_score(y, probabilidade)), 4),
        "fraudes": int(y.sum()),
        "fraudes_detectadas": acertos,
        "alarmes_falsos": int(((y == 0) & alerta).sum()),
        "precisao": round(acertos / max(int(alerta.sum()), 1), 4),
        "recall": round(acertos / max(int(y.sum()), 1), 4),
        "custo_com_modelo": round(custo(y, probabilidade, valores, limiar), 2),
        "custo_sem_modelo": round(float(np.asarray(valores)[y == 1].sum()), 2),
    }
