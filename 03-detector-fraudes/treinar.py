"""Treina, compara e salva o melhor detector de fraudes.

    python baixar_dados.py
    python treinar.py
"""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # gera imagens sem precisar abrir janela
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve

import fraude

PASTA = Path(__file__).parent
CORES = ["#257de0", "#f47230", "#00b894"]


def grafico_comparacao(curvas: dict, saida: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for cor, (nome, (y, prob, pr_auc)) in zip(CORES, curvas.items()):
        precisao, recall, _ = precision_recall_curve(y, prob)
        ax.plot(recall, precisao, color=cor, linewidth=2, label=f"{nome} (PR-AUC {pr_auc:.2f})")
    ax.set(xlabel="Recall: fraudes encontradas", ylabel="Precisão: alertas corretos", ylim=(0, 1.02), xlim=(0, 1))
    ax.set_title("Quanto mais fraudes buscamos, mais alarmes falsos aceitamos\n(dados de validação)", loc="left", fontsize=11)
    ax.grid(color="#e4e4e4", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(saida, dpi=150)
    plt.close(fig)


def main() -> None:
    caminho = PASTA / "dados" / "creditcard.csv"
    if not caminho.exists():
        raise SystemExit("Base não encontrada. Rode antes: python baixar_dados.py")
    df = fraude.carregar(caminho)
    treino, validacao, teste = fraude.dividir_no_tempo(df)
    print(f"{len(df):,} transações, {df['Class'].sum()} fraudes ({df['Class'].mean():.3%})")

    X, y = fraude.VARIAVEIS, "Class"
    modelos, comparacao, curvas = fraude.criar_modelos(), {}, {}
    for nome, modelo in modelos.items():
        modelo.fit(treino[X], treino[y])
        prob = modelo.predict_proba(validacao[X])[:, 1]
        comparacao[nome] = round(float(average_precision_score(validacao[y], prob)), 4)
        print(f"  {nome}: PR-AUC {comparacao[nome]:.4f} (validação)")
        if nome != "Sem modelo (referência)":
            curvas[nome] = (validacao[y], prob, comparacao[nome])

    # Modelo e limiar são escolhidos na validação; o teste é usado uma única vez, no fim.
    vencedor = max(comparacao, key=comparacao.get)
    limiar = fraude.melhor_limiar(validacao[y], curvas[vencedor][1], validacao["Amount"])
    prob_teste = modelos[vencedor].predict_proba(teste[X])[:, 1]
    resultado = {
        "modelo": vencedor,
        "limiar": limiar,
        "pr_auc_validacao": comparacao,
        "teste": fraude.avaliar(teste[y], prob_teste, teste["Amount"], limiar),
    }
    print(json.dumps(resultado, ensure_ascii=False, indent=2))

    (PASTA / "modelos").mkdir(exist_ok=True)
    (PASTA / "resultados").mkdir(exist_ok=True)
    joblib.dump({"modelo": modelos[vencedor], "limiar": limiar}, PASTA / "modelos" / "detector.joblib")
    (PASTA / "resultados" / "metricas.json").write_text(
        json.dumps(resultado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    grafico_comparacao(curvas, PASTA / "resultados" / "comparacao.png")


if __name__ == "__main__":
    main()
