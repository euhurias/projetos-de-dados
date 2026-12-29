"""Treina e salva os modelos que a página usa (cerca de 1 a 3 minutos, só com CPU)."""

from pathlib import Path

import joblib

from ner import dados, modelo


def main() -> None:
    pasta = Path(__file__).parent / "modelos"
    pasta.mkdir(exist_ok=True)
    for dominio, info in dados.CORPORA.items():
        sentencas = dados.sem_repetidas(dados.ler(dados.baixar(dominio)))
        print(f"Treinando {info['nome']} com {len(sentencas)} sentenças...")
        joblib.dump(modelo.treinar(sentencas), pasta / f"{dominio}.joblib")
    print("Pronto. Agora rode: python app.py")


if __name__ == "__main__":
    main()
