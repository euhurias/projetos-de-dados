"""Raio-X dos municípios: baixa indicadores do IBGE, agrupa as cidades e gera um mapa.

    python main.py            # baixa (só na primeira vez), analisa e gera os resultados
    python main.py Santos     # mostra uma cidade e as mais parecidas com ela
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from matplotlib.collections import PolyCollection
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

PASTA = Path(__file__).parent
DADOS, RESULTADOS = PASTA / "dados", PASTA / "resultados"
API = "https://servicodados.ibge.gov.br/api/v3"

# nome: (tabela, variável, classificação). Os códigos vêm de https://sidra.ibge.gov.br
INDICADORES = {
    "populacao": (4714, 93, ""),
    "densidade": (4714, 614, ""),
    "pib_mil_reais": (5938, 37, ""),
    "alfabetizacao": (9543, 2513, ""),
    "agua_rede_geral": (6803, 1000381, "1821[72144]"),
    "esgoto_na_rede": (6805, 1000381, "11558[46290]"),
    "renda_per_capita": (10295, 13431, ""),
}
# Colunas usadas para agrupar. As muito assimétricas entram em escala logarítmica.
PERFIL = ["densidade", "pib_per_capita", "alfabetizacao", "agua_rede_geral", "esgoto_na_rede", "renda_per_capita"]
EM_LOG = ["densidade", "pib_per_capita", "renda_per_capita"]
ROTULOS = {"densidade": "Densidade (hab/km²)", "pib_per_capita": "PIB per capita (R$)", "alfabetizacao": "Alfabetização (%)",
           "agua_rede_geral": "Água da rede (%)", "esgoto_na_rede": "Esgoto na rede (%)", "renda_per_capita": "Renda per capita (R$)"}


def baixar(url: str, arquivo: str, parametros: dict | None = None):
    """Baixa um JSON uma vez e guarda em dados/."""
    caminho = DADOS / arquivo
    if not caminho.exists():
        DADOS.mkdir(exist_ok=True)
        print("Baixando", arquivo)
        resposta = requests.get(url, params=parametros, timeout=180)
        resposta.raise_for_status()
        resposta.json()  # garante que é um JSON válido antes de salvar
        caminho.write_bytes(resposta.content)
    return json.loads(caminho.read_text(encoding="utf-8"))


def ler_serie(resposta: list) -> pd.Series:
    """Resposta da API de agregados -> Series indexada pelo código do município.

    O IBGE usa símbolos no lugar de números: "-" é zero; "..", "..." e "X" são dado ausente.
    """
    valores = {}
    for item in resposta[0]["resultados"][0]["series"]:
        bruto = list(item["serie"].values())[-1]
        valores[item["localidade"]["id"]] = 0.0 if bruto == "-" else pd.to_numeric(bruto, errors="coerce")
    return pd.Series(valores, dtype=float)


def separar_nome(texto: str) -> tuple[str, str]:
    """'Santos - SP' ou 'Santos (SP)' -> ('Santos', 'SP')."""
    nome, uf = re.fullmatch(r"(.+?)(?: - | \()([A-Z]{2})\)?", texto).groups()
    return nome, uf


def carregar() -> pd.DataFrame:
    colunas = {}
    for nome, (tabela, variavel, classificacao) in INDICADORES.items():
        parametros = {"localidades": "N6[all]"} | ({"classificacao": classificacao} if classificacao else {})
        resposta = baixar(f"{API}/agregados/{tabela}/periodos/-1/variaveis/{variavel}", f"{nome}.json", parametros)
        colunas[nome] = ler_serie(resposta)
        if nome == "populacao":
            series = resposta[0]["resultados"][0]["series"]
            nomes = {s["localidade"]["id"]: separar_nome(s["localidade"]["nome"]) for s in series}
    tabela = pd.DataFrame(colunas)
    tabela.insert(0, "municipio", [nomes[c][0] for c in tabela.index])
    tabela.insert(1, "uf", [nomes[c][1] for c in tabela.index])
    # PIB de 2023 dividido pela população do Censo 2022: aproximação, não é o número oficial.
    tabela["pib_per_capita"] = tabela["pib_mil_reais"] * 1000 / tabela["populacao"]
    return tabela


def preparar(tabela: pd.DataFrame) -> np.ndarray:
    """Todas as colunas na mesma escala, para nenhuma dominar a distância."""
    x = tabela[PERFIL].copy()
    x[EM_LOG] = np.log10(x[EM_LOG])
    return StandardScaler().fit_transform(x)


def agrupar(tabela: pd.DataFrame, grupos: int) -> pd.Series:
    """Grupos numerados da menor para a maior renda, para o número ter significado."""
    rotulos = pd.Series(KMeans(grupos, n_init=10, random_state=42).fit_predict(preparar(tabela)), index=tabela.index)
    ordem = tabela["renda_per_capita"].groupby(rotulos).median().sort_values().index
    return rotulos.map({antigo: novo + 1 for novo, antigo in enumerate(ordem)})


def parecidas(tabela: pd.DataFrame, codigo: str, quantas: int = 5) -> pd.DataFrame:
    x = preparar(tabela)
    distancia = np.linalg.norm(x - x[tabela.index.get_loc(codigo)], axis=1)
    return tabela.assign(distancia=distancia).drop(codigo).nsmallest(quantas, "distancia")


def desenhar_mapa(tabela: pd.DataFrame, grupos: int) -> None:
    malha = baixar(f"{API}/malhas/paises/BR", "malha.json",
                   {"formato": "application/vnd.geo+json", "qualidade": "minima", "intrarregiao": "municipio"})
    # Os grupos têm ordem (renda), então a cor é uma sequência do claro ao escuro.
    cores = ["#b6d5f8", "#6aabf1", "#257de0", "#0e3d7e"] if grupos == 4 else plt.get_cmap("Blues")(np.linspace(0.25, 1, grupos))
    poligonos, pinturas = [], []
    for item in malha["features"]:
        grupo = tabela["grupo"].get(item["properties"]["codarea"])
        geometria = item["geometry"]
        partes = [geometria["coordinates"]] if geometria["type"] == "Polygon" else geometria["coordinates"]
        for parte in partes:
            poligonos.append(np.array(parte[0]))
            pinturas.append("#e7e7e7" if pd.isna(grupo) else cores[int(grupo) - 1])
    fig, eixo = plt.subplots(figsize=(7.5, 7.5))
    eixo.add_collection(PolyCollection(poligonos, facecolors=pinturas, edgecolors=pinturas, linewidths=0.2))
    eixo.set(xlim=(-74.5, -34), ylim=(-34.5, 6), aspect="equal", title="Perfis de municípios (grupo 1 = menor renda)")
    eixo.axis("off")
    for g in range(1, grupos + 1):
        eixo.scatter([], [], color=cores[g - 1], marker="s", s=70, label=f"Grupo {g}: {(tabela['grupo'] == g).sum()} cidades")
    eixo.legend(loc="lower left")
    fig.savefig(RESULTADOS / "mapa.png")
    plt.close(fig)


def desenhar_desigualdade(tabela: pd.DataFrame) -> None:
    ordem = tabela.groupby("uf")["renda_per_capita"].median().sort_values()
    fig, eixo = plt.subplots(figsize=(7.5, 7))
    for y, uf in enumerate(ordem.index):
        renda = tabela.loc[tabela["uf"] == uf, "renda_per_capita"]
        baixo, alto = renda.quantile([0.1, 0.9])
        eixo.plot([baixo, alto], [y, y], color="#9dc8f7", linewidth=5, solid_capstyle="round", label="80% das cidades" if y == 0 else None)
        eixo.scatter(ordem[uf], y, color="#0f4a96", s=34, zorder=3, label="Cidade mediana" if y == 0 else None)
    eixo.set_yticks(range(len(ordem)), ordem.index)
    eixo.set(xlabel="Renda domiciliar per capita (R$ por mês, Censo 2022)", title="Renda entre os estados e dentro deles")
    eixo.grid(axis="y", visible=False)
    eixo.legend(loc="lower right")
    fig.savefig(RESULTADOS / "renda_por_estado.png")
    plt.close(fig)


def simplificar(texto: str) -> str:
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode().lower()


def main() -> None:
    plt.style.use(PASTA.parent / "comum" / "estilo.mplstyle")
    tabela = carregar()
    completa = tabela.dropna(subset=PERFIL).query("pib_per_capita > 0").copy()
    print(f"{len(tabela)} municípios, {len(completa)} com todos os indicadores")

    if len(sys.argv) > 1:
        busca = simplificar(" ".join(sys.argv[1:]))
        achadas = completa[completa["municipio"].map(simplificar) == busca]
        if achadas.empty:
            sys.exit("Cidade não encontrada.")
        for codigo, cidade in achadas.iterrows():
            print(f"\n{cidade['municipio']} ({cidade['uf']})")
            for coluna in PERFIL:
                posicao = 100 * (completa[coluna] < cidade[coluna]).mean()
                print(f"  {ROTULOS[coluna]:24s} {cidade[coluna]:>12,.1f}   maior que {posicao:.0f}% das cidades")
            print("  Mais parecidas:", ", ".join(f"{c.municipio} ({c.uf})" for c in parecidas(completa, codigo).itertuples()))
        return

    RESULTADOS.mkdir(exist_ok=True)
    x = preparar(completa)
    silhuetas = {k: round(silhouette_score(x, KMeans(k, n_init=10, random_state=42).fit_predict(x), sample_size=3000, random_state=0), 3)
                 for k in range(2, 8)}
    print("Silhueta por número de grupos:", silhuetas)
    grupos = 4  # escolha de leitura: veja a discussão no README
    completa["grupo"] = agrupar(completa, grupos)
    resumo = completa.groupby("grupo")[PERFIL].median().round(1)
    resumo.insert(0, "cidades", completa["grupo"].value_counts())
    resumo["populacao_milhoes"] = (completa.groupby("grupo")["populacao"].sum() / 1e6).round(1)
    print(resumo.to_string())
    correlacao = completa[PERFIL].corr("spearman").round(2)
    print("\nCorrelação de Spearman com a renda:\n" + correlacao["renda_per_capita"].drop("renda_per_capita").sort_values().to_string())

    desenhar_mapa(completa, grupos)
    desenhar_desigualdade(completa)
    completa.round(2).to_csv(RESULTADOS / "municipios.csv", index_label="codigo_ibge")
    resumo.to_csv(RESULTADOS / "grupos.csv")
    print("\nResultados em", RESULTADOS)


if __name__ == "__main__":
    main()
