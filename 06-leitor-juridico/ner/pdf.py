"""Lê o PDF e prepara o texto no mesmo formato de tokens usado para treinar o modelo."""

import io
import re
from dataclasses import dataclass

from pypdf import PdfReader
from pypdf.errors import PyPdfError

MAX_PAGINAS = 200
MAX_TOKENS = 150  # sentenças enormes (tabelas, listas) são cortadas em pedaços

# No corpus, "8.666/93" e "n.º" são um token só, mas a pontuação solta fica separada.
TOKEN = re.compile(r"(?:Dr|Dra|Sr|Sra|Exmo|Ltda)\.|\w+(?:[.\-/⁄]\w+)*[º°ª]?|[^\w\s]")
ABREVIACOES = {
    "art", "arts", "inc", "fl", "fls", "n", "nº", "rel", "min", "des", "p", "pág", "v", "dr", "dra",
    "sr", "sra", "exmo", "proc", "cf", "ex", "adv", "av", "ed", "c", "r", "j", "s",
}


class ErroPDF(ValueError):
    """Problema que o usuário consegue entender e resolver."""


@dataclass
class Token:
    texto: str
    inicio: int
    fim: int


def limpar(texto: str) -> str:
    """Desfaz as quebras de linha do PDF, que cortam frases e palavras ao meio."""
    texto = texto.replace("\x00", "").replace("\u00ad", "")
    texto = re.sub(r"(?<=[a-zà-ü])-\s*\n\s*(?=[a-zà-ü])", "", texto)  # senten-\nça -> sentença
    paragrafos = re.split(r"\n\s*\n", texto)
    return "\n\n".join(p for p in (re.sub(r"\s+", " ", p).strip() for p in paragrafos) if p)


def ler_paginas(conteudo: bytes) -> list[str]:
    if not conteudo.startswith(b"%PDF-"):
        raise ErroPDF("O arquivo não parece ser um PDF.")
    try:
        leitor = PdfReader(io.BytesIO(conteudo))
        if leitor.is_encrypted and not leitor.decrypt(""):
            raise ErroPDF("O PDF está protegido por senha.")
        if len(leitor.pages) > MAX_PAGINAS:
            raise ErroPDF(f"O limite é de {MAX_PAGINAS} páginas.")
        paginas = [limpar(pagina.extract_text() or "") for pagina in leitor.pages]
    except ErroPDF:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, RecursionError) as erro:
        raise ErroPDF("Não consegui ler este PDF; ele pode estar corrompido.") from erro
    if sum(map(len, paginas)) < 20:
        raise ErroPDF("O PDF não tem texto selecionável (provavelmente é digitalizado). Passe um OCR antes.")
    return paginas


def tokenizar(texto: str) -> list[Token]:
    return [Token(m.group(), m.start(), m.end()) for m in TOKEN.finditer(texto)]


def separar_sentencas(texto: str) -> list[list[Token]]:
    tokens, sentencas, atual = tokenizar(texto), [], []
    for i, token in enumerate(tokens):
        atual.append(token)
        proximo = tokens[i + 1] if i + 1 < len(tokens) else None
        fim = proximo is None or len(atual) >= MAX_TOKENS or "\n\n" in texto[token.fim : proximo.inicio]
        if not fim and token.texto in ".!?;" and proximo.inicio > token.fim:
            anterior = tokens[i - 1].texto.lower() if i else ""
            fim = anterior not in ABREVIACOES and (proximo.texto[0].isupper() or proximo.texto[0].isdigit())
        if fim:
            sentencas.append(atual)
            atual = []
    return sentencas
