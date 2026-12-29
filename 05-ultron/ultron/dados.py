"""OLHOS: baixa a carga elétrica horária do Brasil (dados abertos do ONS) e confere a qualidade."""

from datetime import date
from pathlib import Path

import pandas as pd
import requests

URL = (
    "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/curva-carga-ho/CURVA_CARGA_{ano}.csv"
)
SUBSISTEMAS = {"N": "Norte", "NE": "Nordeste", "S": "Sul", "SE": "Sudeste/Centro-Oeste"}


def baixar(pasta: Path, ano: int, ano_atual: int) -> Path | None:
    """Anos fechados ficam em cache; o ano atual é sempre baixado de novo (muda todo dia)."""
    destino = pasta / f"carga_{ano}.csv"
    if destino.exists() and ano != ano_atual:
        return destino
    resposta = requests.get(URL.format(ano=ano), timeout=60)
    # Em 1º de janeiro o arquivo do ano novo pode ainda não existir.
    if resposta.status_code in (403, 404) and ano == ano_atual:
        return None
    resposta.raise_for_status()
    pasta.mkdir(parents=True, exist_ok=True)
    temporario = destino.with_suffix(".parcial")
    temporario.write_bytes(resposta.content)
    temporario.replace(destino)
    return destino


def ler(caminho: Path) -> pd.DataFrame:
    df = pd.read_csv(caminho, sep=";", parse_dates=["din_instante"])
    df["id_subsistema"] = df["id_subsistema"].str.strip()
    return df.pivot_table(
        index="din_instante", columns="id_subsistema", values="val_cargaenergiahomwmed"
    )


def coletar(pasta: Path, anos: int = 4) -> pd.DataFrame:
    """Tabela com uma linha por hora e uma coluna por subsistema, em MW médios."""
    atual = date.today().year
    caminhos = [baixar(pasta, ano, atual) for ano in range(atual - anos + 1, atual + 1)]
    carga = pd.concat([ler(c) for c in caminhos if c]).sort_index()
    carga = carga[~carga.index.duplicated(keep="last")]
    return carga.asfreq("h")  # horas que faltam viram NaN, em vez de sumirem


def validar(carga: pd.DataFrame) -> list[str]:
    """Lista de problemas graves. Lista vazia significa que dá para confiar nos dados."""
    problemas = []
    faltando = set(SUBSISTEMAS) - set(carga.columns)
    if faltando:
        return [f"subsistemas ausentes: {sorted(faltando)}"]
    recente = carga.iloc[-24 * 28 :]
    if len(recente) < 24 * 28:
        problemas.append("menos de 28 dias de histórico")
    for sub in SUBSISTEMAS:
        serie = recente[sub]
        if serie.isna().mean() > 0.02:
            problemas.append(f"{sub}: {serie.isna().mean():.1%} de horas vazias nos últimos 28 dias")
        mediana = carga[sub].median()
        fora = ((serie < mediana * 0.3) | (serie > mediana * 2.5)).sum()
        if fora:
            problemas.append(f"{sub}: {fora} hora(s) com valores absurdos")
    return problemas
