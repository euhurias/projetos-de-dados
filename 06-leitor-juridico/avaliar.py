"""Avalia o CRF de três formas e mostra o efeito do vazamento de dados.

    python avaliar.py judicial

1. aleatoria: KFold embaralhado por sentença, a forma mais comum.
2. sem_repetidas: igual, mas removendo antes as sentenças com texto idêntico.
3. por_blocos: sem repetidas e com blocos contíguos do arquivo, para que sentenças vizinhas
   (em geral do mesmo documento) não fiquem divididas entre treino e teste.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from seqeval.metrics import classification_report, f1_score
from sklearn.model_selection import KFold

from ner import dados, modelo


def rodar_fold(sentencas, treino, teste):
    crf = modelo.treinar([sentencas[i] for i in treino])
    previstos = crf.predict([modelo.extrair_caracteristicas(sentencas[i][0]) for i in teste])
    return list(teste), [list(p) for p in previstos]


def avaliar(sentencas, embaralhar: bool) -> dict:
    kfold = KFold(5, shuffle=embaralhar, random_state=42 if embaralhar else None)
    folds = Parallel(n_jobs=-1)(
        delayed(rodar_fold)(sentencas, tr, te) for tr, te in kfold.split(sentencas)
    )
    f1s, reais, previstos = [], [], []
    for indices, saida in folds:
        verdade = [sentencas[i][1] for i in indices]
        f1s.append(f1_score(verdade, saida, zero_division=0))
        reais += verdade
        previstos += saida
    relatorio = classification_report(reais, previstos, output_dict=True, zero_division=0)
    return {
        "sentencas": len(sentencas),
        "f1_medio": round(float(np.mean(f1s)), 4),
        "desvio": round(float(np.std(f1s)), 4),
        "por_tipo": {
            tipo: {
                "precisao": round(float(m["precision"]), 3),
                "recall": round(float(m["recall"]), 3),
                "f1": round(float(m["f1-score"]), 3),
                "exemplos": int(m["support"]),
            }
            for tipo, m in relatorio.items()
            if not tipo.endswith("avg")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dominio", choices=dados.CORPORA)
    dominio = parser.parse_args().dominio
    todas = dados.ler(dados.baixar(dominio))
    unicas = dados.sem_repetidas(todas)
    resultado = {}
    for nome, sentencas, embaralhar in (
        ("aleatoria", todas, True),
        ("sem_repetidas", unicas, True),
        ("por_blocos", unicas, False),
    ):
        resultado[nome] = avaliar(sentencas, embaralhar)
        print(f"{nome}: F1 {resultado[nome]['f1_medio']:.4f} (±{resultado[nome]['desvio']:.4f})", flush=True)
    saida = Path(__file__).parent / "resultados" / f"avaliacao_{dominio}.json"
    saida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
