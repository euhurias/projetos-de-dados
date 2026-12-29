"""Usa o detector treinado em um CSV novo e lista as transações suspeitas.

    python prever.py dados/creditcard.csv --quantidade 10
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

import fraude


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--quantidade", type=int, default=10)
    args = parser.parse_args()

    # Atenção: só abra arquivos .joblib que você mesmo gerou (eles podem executar código).
    pacote = joblib.load(Path(__file__).parent / "modelos" / "detector.joblib")
    df = pd.read_csv(args.csv)
    df["risco"] = pacote["modelo"].predict_proba(df[fraude.VARIAVEIS])[:, 1]
    suspeitas = df[df["risco"] >= pacote["limiar"]].sort_values("risco", ascending=False)
    print(f"{len(suspeitas)} de {len(df)} transações são suspeitas.")
    print(suspeitas[["Time", "Amount", "risco"]].head(args.quantidade).to_string())


if __name__ == "__main__":
    main()
