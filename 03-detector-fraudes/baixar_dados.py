"""Baixa a base real de transações de cartão (cerca de 150 MB) para dados/creditcard.csv."""

from pathlib import Path

import requests

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
DESTINO = Path(__file__).parent / "dados" / "creditcard.csv"


def main() -> None:
    if DESTINO.exists():
        print(f"Já existe: {DESTINO}")
        return
    DESTINO.parent.mkdir(exist_ok=True)
    temporario = DESTINO.with_suffix(".parcial")
    print("Baixando (cerca de 150 MB)...")
    with requests.get(URL, stream=True, timeout=60) as resposta:
        resposta.raise_for_status()
        with temporario.open("wb") as arquivo:
            for pedaco in resposta.iter_content(chunk_size=1 << 20):
                arquivo.write(pedaco)
    temporario.rename(DESTINO)  # só vira o arquivo final se o download terminou
    print(f"Pronto: {DESTINO}")


if __name__ == "__main__":
    main()
