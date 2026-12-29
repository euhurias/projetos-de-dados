"""Dados com formato fixo são achados melhor por regra do que por aprendizado de máquina."""

import re

PROCESSO = re.compile(r"\b(\d{7})-(\d{2})\.(\d{4})\.(\d)\.(\d{2})\.(\d{4})\b")
VALOR = re.compile(r"R\$\s?\d{1,3}(?:\.\d{3})*(?:,\d{2})?")
DATA = re.compile(r"\b(?:0?[1-9]|[12]\d|3[01])/(?:0?[1-9]|1[0-2])/(?:19|20)\d{2}\b")
CPF = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")


def processo_valido(numero: str) -> bool:
    """Confere os dígitos verificadores do CNJ (Resolução 65/2008, módulo 97)."""
    partes = PROCESSO.fullmatch(numero)
    if not partes:
        return False
    sequencial, digito, ano, justica, tribunal, origem = partes.groups()
    return int(f"{sequencial}{ano}{justica}{tribunal}{origem}{digito}") % 97 == 1


def procurar(paginas: list[str]) -> dict:
    texto = "\n".join(paginas)
    processos = dict.fromkeys(m.group() for m in PROCESSO.finditer(texto))
    return {
        "processos": [{"numero": n, "valido": processo_valido(n)} for n in processos],
        "valores": list(dict.fromkeys(VALOR.findall(texto))),
        "datas": list(dict.fromkeys(DATA.findall(texto))),
        "cpfs": len(set(CPF.findall(texto))),  # só a contagem: não repetimos dados pessoais
    }
