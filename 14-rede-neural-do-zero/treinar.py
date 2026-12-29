"""Treina a rede para ler dígitos escritos à mão (MNIST) e exporta para a página.

    python treinar.py        # menos de 1 minuto
"""

import base64
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests

from rede import Adam, Rede

PASTA = Path(__file__).parent
RESULTADOS = PASTA / "resultados"
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
EPOCAS, LOTE = 15, 128


def carregar():
    arquivo = PASTA / "dados" / "mnist.npz"
    if not arquivo.exists():
        print("Baixando o MNIST (11 MB)...")
        resposta = requests.get(URL, timeout=120)
        resposta.raise_for_status()
        arquivo.parent.mkdir(exist_ok=True)
        arquivo.write_bytes(resposta.content)
    with np.load(arquivo) as d:
        x, y, xt, yt = (d[k] for k in ("x_train", "y_train", "x_test", "y_test"))
    # Os últimos 5 mil exemplos de treino viram validação, para escolher a melhor época.
    return (x[:-5000], y[:-5000]), (x[-5000:], y[-5000:]), (xt, yt)


def achatar(imagens: np.ndarray) -> np.ndarray:
    return imagens.reshape(len(imagens), -1).astype(np.float32) / 255


def deslocar(imagens: np.ndarray, sorteio) -> np.ndarray:
    """Move cada imagem até 2 pixels: a rede aprende que o lugar do desenho não importa."""
    dy, dx = sorteio.integers(-2, 3, 2)
    return np.roll(imagens, (dy, dx), axis=(1, 2))  # a borda do MNIST é vazia, então nada dá a volta


def exportar(rede: Rede, destino: Path) -> None:
    """Pesos em 8 bits: o arquivo fica 4 vezes menor e a página abre sem servidor."""
    camadas = []
    for w, b in zip(rede.pesos, rede.vieses):
        escala = float(np.abs(w).max() / 127)
        inteiros = np.round(w / escala).astype(np.int8)
        camadas.append({"forma": w.shape, "escala": escala, "pesos": base64.b64encode(inteiros.tobytes()).decode(), "vieses": [round(float(v), 5) for v in b]})
    destino.write_text("const CAMADAS = " + json.dumps(camadas) + ";\n", encoding="utf-8")


def main() -> None:
    plt.style.use(PASTA.parent / "comum" / "estilo.mplstyle")
    RESULTADOS.mkdir(exist_ok=True)
    (x, y), (xv, yv), (xt, yt) = carregar()
    sorteio = np.random.default_rng(0)
    rede = Rede([784, 128, 10])
    otimizador = Adam(rede)
    acerto = lambda imagens, rotulos: float((rede.prever(achatar(imagens)).argmax(1) == rotulos).mean())

    historico, melhor, guardados = [], 0.0, None
    for epoca in range(1, EPOCAS + 1):
        otimizador.taxa = 1e-3 * (0.1 if epoca > 12 else 1)  # passos menores no fim
        ordem = sorteio.permutation(len(x))
        for i in range(0, len(x), LOTE):
            lote = ordem[i : i + LOTE]
            otimizador.atualizar(rede.gradientes(achatar(deslocar(x[lote], sorteio)), y[lote]))
        historico.append(acerto(xv, yv))
        print(f"época {epoca:2d}  acerto na validação {historico[-1]:.2%}")
        if historico[-1] > melhor:
            melhor, guardados = historico[-1], [p.copy() for p in rede.parametros]
    for p, g in zip(rede.parametros, guardados):
        p[...] = g

    chances = rede.prever(achatar(xt))
    previsto = chances.argmax(1)
    final = float((previsto == yt).mean())
    print(f"\nAcerto no teste: {final:.2%} ({(previsto != yt).sum()} erros em {len(yt):,})")
    exportar(rede, PASTA / "pagina" / "pesos.js")
    (RESULTADOS / "metricas.json").write_text(json.dumps({"acerto_teste": final, "acerto_validacao": historico}, indent=2) + "\n")

    # Os erros mais confiantes ensinam mais do que a nota final.
    piores = np.argsort(-np.where(previsto != yt, chances.max(1), 0))[:16]
    fig, eixos = plt.subplots(2, 8, figsize=(9, 2.9))
    for eixo, i in zip(eixos.flat, piores):
        eixo.imshow(xt[i], cmap="Greys")
        eixo.set_title(f"é {yt[i]}, disse {previsto[i]}", fontsize=8, loc="center", fontweight="normal")
        eixo.axis("off")
    fig.suptitle("Os erros em que a rede estava mais confiante", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTADOS / "erros.png")

    fig, eixos = plt.subplots(2, 8, figsize=(9, 2.6))
    ativos = np.argsort(-np.abs(rede.pesos[1]).sum(1))[:16]
    for eixo, n in zip(eixos.flat, ativos):
        w = rede.pesos[0][:, n].reshape(28, 28)
        eixo.imshow(w, cmap="RdBu", vmin=-np.abs(w).max(), vmax=np.abs(w).max())
        eixo.axis("off")
    fig.suptitle("O que 16 neurônios procuram (azul = quer tinta, vermelho = não quer)", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTADOS / "neuronios.png")
    plt.close("all")


if __name__ == "__main__":
    main()
