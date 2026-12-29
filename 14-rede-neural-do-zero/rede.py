"""Rede neural só com NumPy: camadas, retropropagação e otimizador escritos à mão."""

import numpy as np


class Rede:
    """Camadas totalmente conectadas, ReLU no meio e softmax na saída.

    Rede([784, 128, 10]) recebe 784 pixels, tem 128 neurônios no meio e devolve 10 probabilidades.
    """

    def __init__(self, tamanhos: list[int], semente: int = 0, tipo=np.float32):
        s = np.random.default_rng(semente)
        # Inicialização de He: mantém os sinais com tamanho parecido de uma camada para outra.
        self.pesos = [(s.normal(size=(a, b)) * np.sqrt(2 / a)).astype(tipo) for a, b in zip(tamanhos, tamanhos[1:])]
        self.vieses = [np.zeros(b, dtype=tipo) for b in tamanhos[1:]]

    @property
    def parametros(self) -> list[np.ndarray]:
        return self.pesos + self.vieses

    def prever(self, x: np.ndarray) -> np.ndarray:
        return self._avancar(x)[-1]

    def _avancar(self, x: np.ndarray) -> list[np.ndarray]:
        """Guarda a saída de cada camada, porque a volta precisa delas."""
        saidas = [x]
        for i, (w, b) in enumerate(zip(self.pesos, self.vieses)):
            z = saidas[-1] @ w + b
            if i < len(self.pesos) - 1:
                saidas.append(np.maximum(z, 0))
            else:
                z = z - z.max(1, keepdims=True)  # evita números enormes na exponencial
                exp = np.exp(z)
                saidas.append(exp / exp.sum(1, keepdims=True))
        return saidas

    def perda(self, x: np.ndarray, y: np.ndarray) -> float:
        """Entropia cruzada: alta quando a rede dá pouca chance à resposta certa."""
        return float(-np.log(self.prever(x)[np.arange(len(y)), y] + 1e-12).mean())

    def gradientes(self, x: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
        """Retropropagação: quanto a perda muda com cada peso, da última camada para a primeira."""
        saidas = self._avancar(x)
        erro = saidas[-1].copy()
        erro[np.arange(len(y)), y] -= 1  # derivada da entropia cruzada com softmax
        erro /= len(y)
        dpesos, dvieses = [], []
        for i in reversed(range(len(self.pesos))):
            dpesos.insert(0, saidas[i].T @ erro)
            dvieses.insert(0, erro.sum(0))
            if i > 0:
                erro = (erro @ self.pesos[i].T) * (saidas[i] > 0)  # a ReLU só deixa passar onde estava ativa
        return dpesos + dvieses


class Adam:
    """Gradiente descendente com inércia e passo próprio para cada peso."""

    def __init__(self, rede: Rede, taxa: float = 1e-3):
        self.rede, self.taxa, self.passo = rede, taxa, 0
        self.media = [np.zeros_like(p) for p in rede.parametros]
        self.quadrado = [np.zeros_like(p) for p in rede.parametros]

    def atualizar(self, gradientes: list[np.ndarray]) -> None:
        self.passo += 1
        for p, g, m, v in zip(self.rede.parametros, gradientes, self.media, self.quadrado):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= self.taxa * (m / (1 - 0.9**self.passo)) / (np.sqrt(v / (1 - 0.999**self.passo)) + 1e-8)
