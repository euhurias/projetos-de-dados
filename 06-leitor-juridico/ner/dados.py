"""Baixa e lê os corpora anotados do repositório da dissertação (formato CoNLL/IOB)."""

from pathlib import Path

import requests

BASE = "https://raw.githubusercontent.com/euhurias/master_experiments/main/database"
PASTA = Path(__file__).parents[1] / "dados"

# Para achar entidades num PDF, o modelo precisa aprender com frases completas (com tokens "O").
# Por isso usamos os dois corpora do repositório que trazem o texto ao redor das entidades.
CORPORA = {
    "judicial": {"arquivo": "lener/lener.txt", "nome": "LeNER-Br (decisões judiciais e leis)"},
    "legislativo": {"arquivo": "ulysses/ulysses.txt", "nome": "UlyssesNER-Br (projetos de lei)"},
}

Sentenca = tuple[list[str], list[str]]  # (palavras, rótulos)


def baixar(dominio: str) -> Path:
    destino = PASTA / f"{dominio}.txt"
    if not destino.exists():
        resposta = requests.get(f"{BASE}/{CORPORA[dominio]['arquivo']}", timeout=60)
        resposta.raise_for_status()
        destino.parent.mkdir(exist_ok=True)
        destino.write_bytes(resposta.content)
    return destino


def ler(caminho: Path) -> list[Sentenca]:
    sentencas, palavras, rotulos = [], [], []
    for linha in caminho.read_text(encoding="utf-8").splitlines() + [""]:
        partes = linha.split()
        if len(partes) >= 2:
            palavras.append(partes[0])
            rotulos.append(partes[-1].upper())
        elif not partes and palavras:
            sentencas.append((palavras, rotulos))
            palavras, rotulos = [], []
    return sentencas


def sem_repetidas(sentencas: list[Sentenca]) -> list[Sentenca]:
    """Remove sentenças com o mesmo texto, mantendo a primeira e a ordem original."""
    unicas = {}
    for palavras, rotulos in sentencas:
        unicas.setdefault(tuple(palavras), (palavras, rotulos))
    return list(unicas.values())
