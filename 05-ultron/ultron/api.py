"""VOZ: API e painel web que mostram o que o Ultron sabe e por que decidiu."""

import logging
import threading
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import agente, modelo
from .dados import SUBSISTEMAS, coletar
from .memoria import Memoria

ESTATICO = Path(__file__).parent / "estatico"
registro = logging.getLogger("uvicorn.error")
Subsistema = Enum("Subsistema", {s: s for s in SUBSISTEMAS}, type=str)


def criar_app(pasta: Path, intervalo_horas: float = 24) -> FastAPI:
    memoria = Memoria(pasta)
    estado: dict = {"carga": None, "erro": None}
    parar = threading.Event()

    def viver() -> None:
        """Laço autônomo: um ciclo a cada intervalo. Uma falha é registrada e não derruba o servidor."""
        while True:
            try:
                carga = coletar(pasta / "carga")
                resultado = agente.executar_ciclo(carga, memoria)
                estado.update(carga=carga, erro=None)
                registro.info("Ultron: %s (%s)", resultado["acao"], resultado["motivo"])
            except Exception as erro:
                registro.exception("Ultron: o ciclo falhou")
                estado["erro"] = f"{type(erro).__name__} no último ciclo; veja o log do servidor"
            if parar.wait(intervalo_horas * 3600):
                return

    @asynccontextmanager
    async def ciclo_de_vida(_: FastAPI):
        threading.Thread(target=viver, daemon=True).start()
        yield
        parar.set()

    app = FastAPI(title="ULTRON", description="Previsão autônoma da carga elétrica do Brasil", lifespan=ciclo_de_vida)

    def carga_pronta() -> pd.DataFrame:
        if estado["carga"] is None:
            raise HTTPException(503, estado["erro"] or "Primeiro ciclo em andamento; tente em um minuto")
        return estado["carga"]

    @app.get("/api/saude")
    def saude() -> dict:
        carga, campeao = estado["carga"], memoria.campeao()
        return {
            "pronto": carga is not None,
            "erro": estado["erro"],
            "ultimo_dado": carga.index[-1].isoformat() if carga is not None else None,
            "versao": campeao["versao"] if campeao else None,
            "erro_referencia": campeao["erro_referencia"] if campeao else None,
        }

    @app.get("/api/previsao")
    def previsao(subsistema: Subsistema = Subsistema.SE) -> dict:
        """Próximas 24 horas após o último dado publicado pelo ONS."""
        ultimo = carga_pronta().index[-1]
        horas = memoria.previsoes(subsistema.value, (ultimo + agente.HORA).isoformat())
        if not horas:
            raise HTTPException(503, "Ainda não há previsão para o último dado")
        return {"subsistema": SUBSISTEMAS[subsistema.value], "unidade": "MWmed", "horas": horas}

    @app.get("/api/historico")
    def historico(subsistema: Subsistema = Subsistema.SE) -> dict:
        """Últimos 7 dias: o que aconteceu e o que o modelo atual teria previsto 24 horas antes."""
        carga, sub, campeao = carga_pronta(), subsistema.value, memoria.campeao()
        if campeao is None:
            raise HTTPException(503, "Nenhum modelo foi aprovado ainda")
        fim = carga.index[-1]
        inicio = fim - agente.JANELA_ATUAL + agente.HORA
        previsto = modelo.prever(campeao["modelos"], carga, inicio, fim)[sub]
        real = carga[sub].loc[inicio:]
        return {
            "horas": [
                {"instante": i.isoformat(), "real": None if pd.isna(r) else float(r), "previsto": float(p)}
                for i, r, p in zip(real.index, real, previsto)
            ]
        }

    @app.get("/api/decisoes")
    def decisoes() -> list[dict]:
        return memoria.decisoes()

    @app.get("/", include_in_schema=False)
    def painel() -> FileResponse:
        return FileResponse(ESTATICO / "painel.html")

    app.mount("/estatico", StaticFiles(directory=ESTATICO), name="estatico")
    return app
