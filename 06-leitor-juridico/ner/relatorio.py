"""Junta as entidades de todas as páginas e monta o relatório."""

import re
import unicodedata
from collections import Counter
from itertools import combinations

from . import modelo, padroes, pdf

NOMES = {
    "PESSOA": "Pessoas", "ORGANIZACAO": "Organizações", "LOCAL": "Locais", "TEMPO": "Datas e prazos",
    "LEGISLACAO": "Legislação", "JURISPRUDENCIA": "Jurisprudência", "DATA": "Datas",
    "EVENTO": "Eventos", "FUNDAMENTO": "Fundamentos legais", "PRODUTODELEI": "Produtos de lei",
}
REVISAR_ABAIXO_DE = 0.6


def chave(texto: str) -> str:
    """"JOSÉ  da Silva" e "José da Silva" devem contar como a mesma entidade."""
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"\W+", " ", sem_acento).strip().lower() or texto


def plural(n: int, singular: str, plural_: str) -> str:
    return f"{n} {singular if n == 1 else plural_}"


def resumir(paginas: int, grupos: list[dict], achados: dict) -> list[str]:
    """Texto do relatório feito por regras: cada frase vem de uma contagem, nada é inventado."""
    mencoes = sum(g["mencoes"] for g in grupos)
    frases = [
        f"O documento tem {plural(paginas, 'página', 'páginas')} e cita "
        f"{plural(len(grupos), 'entidade diferente', 'entidades diferentes')}, "
        f"em {plural(mencoes, 'menção', 'menções')}."
    ]
    for tipo, abertura in (
        ("PESSOA", "Pessoas mais citadas"), ("ORGANIZACAO", "Organizações mais citadas"),
        ("LEGISLACAO", "Legislação mais citada"), ("JURISPRUDENCIA", "Jurisprudência mais citada"),
        ("FUNDAMENTO", "Fundamentos mais citados"), ("PRODUTODELEI", "Produtos de lei mais citados"),
    ):
        principais = [g for g in grupos if g["tipo"] == tipo][:3]
        if principais:
            frases.append(f"{abertura}: " + "; ".join(f"{g['texto']} ({g['mencoes']}x)" for g in principais) + ".")
    if achados["cpfs"]:
        frases.append(
            f"Atenção à LGPD: há {plural(achados['cpfs'], 'número no formato de CPF', 'números no formato de CPF')} no texto."
        )
    duvidosas = sum(g["revisar"] for g in grupos)
    if duvidosas:
        frases.append(f"{plural(duvidosas, 'entidade tem', 'entidades têm')} baixa confiança e precisa de revisão humana.")
    return frases


def analisar(conteudo: bytes, crf) -> dict:
    paginas = pdf.ler_paginas(conteudo)
    grupos, pares, marcacoes = {}, Counter(), []
    for numero, texto in enumerate(paginas, start=1):
        marcas = []
        for sentenca in pdf.separar_sentencas(texto):
            presentes = {}
            for e in modelo.reconhecer(crf, [t.texto for t in sentenca]):
                inicio, fim = sentenca[e.inicio].inicio, sentenca[e.fim - 1].fim
                trecho = texto[inicio:fim]
                marcas.append({"inicio": inicio, "fim": fim, "tipo": e.tipo, "confianca": round(e.confianca, 3)})
                id_ = (e.tipo, chave(trecho))
                g = grupos.setdefault(id_, {"tipo": e.tipo, "formas": Counter(), "paginas": set(), "confiancas": []})
                g["formas"][trecho] += 1
                g["paginas"].add(numero)
                g["confiancas"].append(e.confianca)
                presentes[id_] = None
            pares.update(tuple(sorted(par)) for par in combinations(presentes, 2) if par[0][0] != par[1][0])
        marcacoes.append({"numero": numero, "texto": texto, "marcas": marcas})

    nome = {id_: g["formas"].most_common(1)[0][0] for id_, g in grupos.items()}
    lista = [
        {
            "tipo": g["tipo"], "texto": nome[id_], "mencoes": len(g["confiancas"]),
            "paginas": sorted(g["paginas"]),
            "confianca": round(sum(g["confiancas"]) / len(g["confiancas"]), 3),
            "revisar": max(g["confiancas"]) < REVISAR_ABAIXO_DE,
        }
        for id_, g in grupos.items()
    ]
    lista.sort(key=lambda g: (-g["mencoes"], g["texto"]))
    achados = padroes.procurar(paginas)
    return {
        "resumo": resumir(len(paginas), lista, achados),
        "tipos": NOMES,
        "por_tipo": dict(Counter(g["tipo"] for g in lista).most_common()),
        "entidades": lista,
        "relacoes": [
            {"a": nome[a], "tipo_a": a[0], "b": nome[b], "tipo_b": b[0], "vezes": n}
            for (a, b), n in pares.most_common(15)
        ],
        "padroes": achados,
        "paginas": marcacoes,
    }
