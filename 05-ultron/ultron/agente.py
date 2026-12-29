"""O AGENTE: observa, decide e age sozinho. Cada execução é um ciclo completo.

observar dados -> conferir qualidade -> medir o campeão -> decidir -> (retreinar) -> prever -> registrar
"""

import pandas as pd

from . import modelo
from .dados import validar
from .memoria import Memoria

JANELA_TESTE = pd.Timedelta(days=28)  # onde campeão e desafiante são comparados
JANELA_ATUAL = pd.Timedelta(days=7)  # onde medimos se o campeão piorou
TOLERANCIA = 1.30  # aceita até 30% a mais de erro antes de reagir
IDADE_MAXIMA = pd.Timedelta(days=60)
GANHO_MINIMO = 0.98  # o desafiante precisa errar pelo menos 2% menos
HORA = pd.Timedelta(hours=1)


def decidir(campeao: dict | None, erro_atual: float | None, agora: pd.Timestamp) -> tuple[bool, str]:
    """Regra de decisão pura (sem efeitos), fácil de ler e de testar."""
    if campeao is None:
        return True, "ainda não existe nenhum modelo"
    limite = campeao["erro_referencia"] * TOLERANCIA
    if erro_atual > limite:
        return True, f"erro subiu para {erro_atual:.2f}% (limite {limite:.2f}%)"
    idade = agora - pd.Timestamp(campeao["treinado_ate"])
    if idade > IDADE_MAXIMA:
        return True, f"modelo tem {idade.days} dias"
    return False, f"erro de {erro_atual:.2f}% está dentro do limite de {limite:.2f}%"


def executar_ciclo(carga: pd.DataFrame, memoria: Memoria) -> dict:
    agora = carga.index[-1]

    def concluir(acao: str, motivo: str, **detalhes) -> dict:
        memoria.registrar(agora.isoformat(), acao, motivo, detalhes)
        return {"referencia": agora.isoformat(), "acao": acao, "motivo": motivo, **detalhes}

    problemas = validar(carga)
    if problemas:  # com dados ruins, o mais seguro é não agir
        return concluir("PARAR", "; ".join(problemas))

    campeao = memoria.campeao()
    erro_atual = None
    if campeao:
        inicio = agora - JANELA_ATUAL + HORA
        erro_atual = modelo.erro(
            carga.loc[inicio:], modelo.prever(campeao["modelos"], carga, inicio, agora)
        )
    agir, motivo = decidir(campeao, erro_atual, agora)
    acao, detalhes = "MANTER", {}

    if agir:
        # O desafiante nunca vê a janela de teste. Como o campeão foi treinado antes, também não a viu.
        inicio = agora - JANELA_TESTE + HORA
        real = carga.loc[inicio:]
        desafiante = modelo.treinar(carga, ate=inicio)
        erro_novo = modelo.erro(real, modelo.prever(desafiante, carga, inicio, agora))
        rivais = {"ingenuo": modelo.erro(real, modelo.previsao_ingenua(carga, inicio, agora))}
        if campeao:
            rivais["campeao"] = modelo.erro(
                real, modelo.prever(campeao["modelos"], carga, inicio, agora)
            )
        detalhes = {"desafiante": round(erro_novo, 3), **{k: round(v, 3) for k, v in rivais.items()}}
        if all(erro_novo <= rival * GANHO_MINIMO for rival in rivais.values()):
            memoria.promover(desafiante, inicio.isoformat(), erro_novo)
            campeao, acao = memoria.campeao(), "PROMOVER"
        else:
            acao = "REJEITAR"

    if campeao:
        futuro = modelo.prever(
            campeao["modelos"], carga, agora + HORA, agora + modelo.HORIZONTE * HORA
        )
        memoria.salvar_previsoes(futuro, campeao["versao"])
        detalhes["versao"] = campeao["versao"]
    return concluir(acao, motivo, **detalhes)
