"""Reconhecedor de entidades com CRF, usando as mesmas características do CRF.py da dissertação."""

from dataclasses import dataclass

import sklearn_crfsuite


@dataclass
class Entidade:
    tipo: str
    inicio: int  # índice do primeiro token
    fim: int  # índice após o último token
    confianca: float


def caracteristicas(palavras: list[str], i: int) -> dict:
    """O que o CRF "enxerga" de cada palavra: a forma dela e a das vizinhas."""
    palavra = palavras[i]
    c = {
        "minuscula": palavra.lower(),
        "toda_maiuscula": palavra.isupper(),
        "inicial_maiuscula": palavra.istitle(),
        "numero": palavra.isdigit(),
        "prefixo": palavra[:3],
        "sufixo": palavra[-3:],
        "tamanho": len(palavra),
    }
    for distancia, nome in ((-1, "anterior"), (1, "proxima")):
        j = i + distancia
        if 0 <= j < len(palavras):
            c[f"{nome}:minuscula"] = palavras[j].lower()
            c[f"{nome}:toda_maiuscula"] = palavras[j].isupper()
            c[f"{nome}:inicial_maiuscula"] = palavras[j].istitle()
        else:
            c[f"{nome}:borda"] = True
    return c


def extrair_caracteristicas(palavras: list[str]) -> list[dict]:
    return [caracteristicas(palavras, i) for i in range(len(palavras))]


def treinar(sentencas) -> sklearn_crfsuite.CRF:
    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=100, all_possible_transitions=True
    )
    crf.fit([extrair_caracteristicas(p) for p, _ in sentencas], [r for _, r in sentencas])
    return crf


def juntar_iob(rotulos: list[str], confiancas: list[float]) -> list[Entidade]:
    """Transforma B-PESSOA, I-PESSOA, O... em entidades inteiras."""
    entidades: list[Entidade] = []
    tipo_aberto = None
    for i, (rotulo, confianca) in enumerate(zip(rotulos, confiancas)):
        prefixo, _, tipo = rotulo.partition("-")
        if prefixo == "I" and tipo == tipo_aberto:
            entidades[-1].fim = i + 1
            # A entidade vale tanto quanto o seu token mais duvidoso.
            entidades[-1].confianca = min(entidades[-1].confianca, confianca)
        elif prefixo in ("B", "I"):
            entidades.append(Entidade(tipo, i, i + 1, confianca))
            tipo_aberto = tipo
        else:
            tipo_aberto = None
    return entidades


def reconhecer(crf, palavras: list[str]) -> list[Entidade]:
    x = extrair_caracteristicas(palavras)
    rotulos = crf.predict_single(x)
    marginais = crf.predict_marginals_single(x)
    return juntar_iob(rotulos, [m[r] for m, r in zip(marginais, rotulos)])
