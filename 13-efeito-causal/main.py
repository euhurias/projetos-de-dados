"""Correlação não é causa: mede o efeito de um curso profissionalizante sobre a renda.

    python main.py

O programa NSW sorteou quem faria o curso, então sabemos o efeito verdadeiro. Depois trocamos
o grupo sorteado por pessoas comuns e vemos quais métodos ainda chegam perto da resposta.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PASTA = Path(__file__).parent
RESULTADOS = PASTA / "resultados"
URL = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/causaldata/{}.csv"
COLUNAS = ["age", "educ", "black", "hisp", "marr", "nodegree", "re74", "re75"]  # tudo medido ANTES do curso
NOMES = {"age": "Idade", "educ": "Anos de estudo", "black": "Negro", "hisp": "Hispânico", "marr": "Casado",
         "nodegree": "Sem diploma", "re74": "Renda em 1974", "re75": "Renda em 1975", "u74": "Sem renda em 1974", "u75": "Sem renda em 1975"}


def carregar(nome: str) -> pd.DataFrame:
    arquivo = PASTA / "dados" / f"{nome}.csv"
    if not arquivo.exists():
        resposta = requests.get(URL.format(nome), timeout=60)
        resposta.raise_for_status()
        arquivo.parent.mkdir(exist_ok=True)
        arquivo.write_bytes(resposta.content)
    return pd.read_csv(arquivo)[["treat", *COLUNAS, "re78"]]


def montar_x(d: pd.DataFrame) -> pd.DataFrame:
    """Não ter renda antes do curso diz mais do que o valor da renda: vira uma coluna própria."""
    return d[COLUNAS].assign(u74=(d["re74"] == 0) * 1, u75=(d["re75"] == 0) * 1)


def propensao(d: pd.DataFrame) -> np.ndarray:
    """Chance de a pessoa fazer o curso, dadas as características dela."""
    x = montar_x(d).assign(age2=d["age"] ** 2, educ2=d["educ"] ** 2)
    modelo = make_pipeline(StandardScaler(), LogisticRegression(alpha=0.1, max_iter=5000)).fit(x, d["treat"])
    return modelo.predict_proba(x)[:, 1]


def diferenca_simples(d) -> float:
    return d.loc[d["treat"] == 1, "re78"].mean() - d.loc[d["treat"] == 0, "re78"].mean()


def regressao(d) -> float:
    x = montar_x(d).assign(treat=d["treat"])
    return LinearRegression().fit(x, d["re78"]).coef_[-1]


def pareamento(d) -> float:
    """Compara cada participante com a pessoa de fora que tinha a chance mais parecida de participar."""
    p = propensao(d).reshape(-1, 1)
    tratado = d["treat"].to_numpy() == 1
    renda = d["re78"].to_numpy()
    vizinhos = NearestNeighbors(n_neighbors=1).fit(p[~tratado]).kneighbors(p[tratado], return_distance=False)[:, 0]
    return float((renda[tratado] - renda[~tratado][vizinhos]).mean())


def pesos_controle(d) -> np.ndarray:
    """Dá mais peso a quem não participou, mas se parece com os participantes."""
    p = np.clip(propensao(d), 0, 0.99)
    pesos = np.where(d["treat"] == 1, 1.0, p / (1 - p))
    controle = (d["treat"] == 0).to_numpy()
    pesos[controle] /= pesos[controle].sum()
    pesos[~controle] /= (~controle).sum()
    return pesos


def ponderacao(d) -> float:
    pesos, tratado = pesos_controle(d), d["treat"] == 1
    return float((pesos * d["re78"])[tratado].sum() - (pesos * d["re78"])[~tratado].sum())


def duplamente_robusto(d) -> float:
    """Junta regressão e ponderação: basta uma das duas estar certa para funcionar."""
    x, tratado = montar_x(d), d["treat"] == 1
    sem_curso = LinearRegression().fit(x[~tratado], d.loc[~tratado, "re78"]).predict(x)
    residuo, pesos = d["re78"] - sem_curso, pesos_controle(d)
    return float((pesos * residuo)[tratado].sum() - (pesos * residuo)[~tratado].sum())


METODOS = {"Diferença simples": diferenca_simples, "Regressão linear": regressao, "Pareamento": pareamento,
           "Ponderação (IPW)": ponderacao, "Duplamente robusto": duplamente_robusto}


def intervalo(d: pd.DataFrame, metodo, vezes: int = 300) -> tuple[float, float]:
    """Bootstrap: repete a conta com pessoas sorteadas de novo, dentro de cada grupo."""
    def uma(semente):
        amostra = pd.concat([g.sample(frac=1, replace=True, random_state=semente) for _, g in d.groupby("treat")])
        return metodo(amostra)
    baixo, alto = np.percentile(Parallel(n_jobs=-1)(delayed(uma)(s) for s in range(vezes)), [2.5, 97.5])
    return float(baixo), float(alto)


def desequilibrio(d: pd.DataFrame, pesos=None) -> pd.Series:
    """Diferença entre os grupos em desvios-padrão. Abaixo de 0,1 costuma ser considerado equilibrado."""
    x, tratado = montar_x(d), (d["treat"] == 1).to_numpy()
    pesos = np.ones(len(d)) if pesos is None else pesos
    medias = [np.average(x[g], axis=0, weights=pesos[g]) for g in (tratado, ~tratado)]
    desvio = np.sqrt((x[tratado].var() + x[~tratado].var()) / 2)
    return pd.Series(np.abs(medias[0] - medias[1]) / desvio.to_numpy(), index=x.columns)


def teste_permutacao(d: pd.DataFrame, vezes: int = 10_000) -> float:
    """Se o curso não tivesse efeito, com que frequência o sorteio daria uma diferença deste tamanho?"""
    sorteio, renda, n = np.random.default_rng(0), d["re78"].to_numpy(), int(d["treat"].sum())
    total, extremos, observado = renda.sum(), 0, abs(diferenca_simples(d))
    for _ in range(vezes):
        soma = renda[sorteio.permutation(len(renda))[:n]].sum()
        extremos += abs(soma / n - (total - soma) / (len(renda) - n)) >= observado
    return (extremos + 1) / (vezes + 1)


def main() -> None:
    plt.style.use(PASTA.parent / "comum" / "estilo.mplstyle")
    RESULTADOS.mkdir(exist_ok=True)
    experimento, populacao = carregar("nsw_mixtape"), carregar("cps_mixtape")
    observacional = pd.concat([experimento[experimento["treat"] == 1], populacao], ignore_index=True)

    verdade = diferenca_simples(experimento)
    limites = intervalo(experimento, diferenca_simples)
    print(f"Experimento ({experimento['treat'].sum()} participantes, {(experimento['treat'] == 0).sum()} controles sorteados)")
    print(f"  Efeito: US$ {verdade:,.0f} por ano (95%: {limites[0]:,.0f} a {limites[1]:,.0f}), p = {teste_permutacao(experimento):.4f}")

    linhas = []
    for nome, metodo in METODOS.items():
        baixo, alto = intervalo(observacional, metodo)
        linhas.append({"metodo": nome, "efeito": metodo(observacional), "baixo": baixo, "alto": alto})
    tabela = pd.DataFrame(linhas)
    tabela["erro"] = tabela["efeito"] - verdade
    print(f"\nSem sorteio, contra {len(populacao):,} pessoas da população:\n" + tabela.round(0).to_string(index=False))
    tabela.round(1).to_csv(RESULTADOS / "metodos.csv", index=False)

    fig, eixo = plt.subplots(figsize=(7.5, 3.4))
    y = np.arange(len(tabela))[::-1]
    eixo.axvspan(*limites, color="#cce3fd", label="Intervalo do experimento")
    eixo.axvline(verdade, color="#257de0", label="Efeito no experimento")
    eixo.errorbar(tabela["efeito"], y, xerr=[tabela["efeito"] - tabela["baixo"], tabela["alto"] - tabela["efeito"]], fmt="o", color="#f47230", capsize=3, label="Sem sorteio")
    eixo.set_yticks(y, tabela["metodo"])
    eixo.set(xlabel="Efeito estimado sobre a renda de 1978 (US$)", title="A comparação direta erra até o sinal")
    eixo.grid(axis="y", visible=False)
    eixo.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(RESULTADOS / "metodos.png")

    antes, depois = desequilibrio(observacional), desequilibrio(observacional, pesos_controle(observacional))
    ordem = antes.sort_values().index
    fig, eixo = plt.subplots(figsize=(7, 3.8))
    eixo.hlines(range(len(ordem)), depois[ordem], antes[ordem], color="#e7e7e7", linewidth=2)
    eixo.scatter(depois[ordem], range(len(ordem)), s=45, label="Depois da ponderação", zorder=3)
    eixo.scatter(antes[ordem], range(len(ordem)), s=45, label="Antes", zorder=3)
    eixo.axvline(0.1, color="#666666", linewidth=1, linestyle="--")
    eixo.set_yticks(range(len(ordem)), [NOMES[c] for c in ordem])
    eixo.set(xlabel="Diferença entre os grupos (desvios-padrão)", title="A ponderação deixa os grupos comparáveis")
    eixo.grid(axis="y", visible=False)
    eixo.legend(loc="lower right")
    fig.savefig(RESULTADOS / "equilibrio.png")
    plt.close("all")
    print("\nMaior desequilíbrio: antes {:.2f}, depois {:.2f}".format(antes.max(), depois.max()))


if __name__ == "__main__":
    main()
