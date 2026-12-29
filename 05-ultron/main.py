"""Comandos do ULTRON.

    python main.py ciclo                 # um ciclo: coleta, decide, age e prevê
    python main.py simular --semanas 26  # "volta no tempo" e mostra as decisões semana a semana
    python main.py servir                # painel web + ciclos automáticos a cada 24 h
"""

import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd

from ultron import agente
from ultron.dados import coletar
from ultron.memoria import Memoria

PASTA = Path(__file__).parent
DADOS = PASTA / "dados"


def simular(semanas: int) -> None:
    """Repete o passado: em cada semana o agente só enxerga o que existia até aquela data."""
    carga = coletar(DADOS / "carga")
    with tempfile.TemporaryDirectory() as temporaria:  # não mistura com a memória de verdade
        memoria = Memoria(Path(temporaria))
        historia = []
        for atras in range(semanas - 1, -1, -1):
            ciclo = agente.executar_ciclo(carga.loc[: carga.index[-1] - pd.Timedelta(weeks=atras)], memoria)
            historia.append(ciclo)
            print(f"{ciclo['referencia'][:10]}  {ciclo['acao']:<9} {ciclo['motivo']}", flush=True)
    saida = PASTA / "resultados" / "simulacao.json"
    saida.write_text(json.dumps(historia, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="ULTRON: previsão autônoma de carga elétrica")
    comandos = parser.add_subparsers(dest="comando", required=True)
    comandos.add_parser("ciclo")
    comandos.add_parser("simular").add_argument("--semanas", type=int, default=26)
    servir = comandos.add_parser("servir")
    servir.add_argument("--porta", type=int, default=8000)
    servir.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 só ao publicar em um servidor")
    servir.add_argument("--intervalo-horas", type=float, default=24)
    args = parser.parse_args()

    if args.comando == "ciclo":
        resultado = agente.executar_ciclo(coletar(DADOS / "carga"), Memoria(DADOS))
        print(json.dumps(resultado, ensure_ascii=False, indent=2))
    elif args.comando == "simular":
        simular(args.semanas)
    else:
        import uvicorn

        from ultron.api import criar_app

        uvicorn.run(criar_app(DADOS, args.intervalo_horas), host=args.host, port=args.porta)


if __name__ == "__main__":
    main()
