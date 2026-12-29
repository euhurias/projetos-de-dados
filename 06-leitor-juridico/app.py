"""Servidor da página: python app.py e depois abra http://127.0.0.1:8001"""

import argparse
import json
from enum import Enum
from functools import lru_cache
from pathlib import Path

import joblib
import uvicorn
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ner import dados, relatorio
from ner.pdf import ErroPDF

PASTA = Path(__file__).parent
MAX_BYTES = 15 * 1024 * 1024
Dominio = Enum("Dominio", {d: d for d in dados.CORPORA}, type=str)

app = FastAPI(title="Leitor jurídico", description="Entidades nomeadas em PDFs jurídicos")


@lru_cache
def carregar_modelo(dominio: str):
    caminho = PASTA / "modelos" / f"{dominio}.joblib"
    if not caminho.exists():
        raise HTTPException(503, "Modelo ainda não treinado. Rode: python treinar.py")
    return joblib.load(caminho)


def qualidade(dominio: str) -> dict | None:
    """F1 por tipo medido em avaliar.py, para o leitor saber quanto confiar."""
    caminho = PASTA / "resultados" / f"avaliacao_{dominio}.json"
    return json.loads(caminho.read_text(encoding="utf-8"))["por_blocos"] if caminho.exists() else None


# "def" comum (sem async): o FastAPI roda em outra thread e a página não trava durante a análise.
@app.post("/api/analisar")
def analisar(arquivo: UploadFile, dominio: Dominio = Form(Dominio.judicial)) -> dict:
    """O PDF é processado só em memória e descartado: nada é salvo no servidor."""
    conteudo = arquivo.file.read(MAX_BYTES + 1)
    if len(conteudo) > MAX_BYTES:
        raise HTTPException(413, "O arquivo passa do limite de 15 MB.")
    try:
        resultado = relatorio.analisar(conteudo, carregar_modelo(dominio.value))
    except ErroPDF as erro:
        raise HTTPException(422, str(erro)) from erro
    return resultado | {"corpus": dados.CORPORA[dominio.value]["nome"], "qualidade": qualidade(dominio.value)}


@app.get("/", include_in_schema=False)
def pagina() -> FileResponse:
    return FileResponse(PASTA / "estatico" / "index.html")


app.mount("/estatico", StaticFiles(directory=PASTA / "estatico"), name="estatico")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 só ao publicar em um servidor")
    parser.add_argument("--porta", type=int, default=8001)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.porta)
