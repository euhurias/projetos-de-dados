import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from rede import Adam, Rede


def test_retropropagacao_bate_com_a_derivada_numerica():
    """Muda cada peso um tiquinho e mede a perda: tem que dar o mesmo que a conta da rede."""
    s = np.random.default_rng(0)
    rede = Rede([4, 5, 3], tipo=np.float64)
    x, y, h = s.normal(size=(6, 4)), s.integers(0, 3, 6), 1e-6
    for p, g in zip(rede.parametros, rede.gradientes(x, y)):
        for i in np.ndindex(p.shape):
            original = p[i]
            p[i] = original + h
            acima = rede.perda(x, y)
            p[i] = original - h
            abaixo = rede.perda(x, y)
            p[i] = original
            assert abs((acima - abaixo) / (2 * h) - g[i]) < 1e-6


def test_saida_e_uma_distribuicao_mesmo_com_entradas_grandes():
    saida = Rede([4, 8, 3]).prever(np.full((2, 4), 1e4, dtype=np.float32))
    assert np.isfinite(saida).all() and np.allclose(saida.sum(1), 1)


def test_aprende_xor():
    """Uma linha reta não separa o XOR: só passa se a camada do meio funcionar."""
    x, y = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32), np.array([0, 1, 1, 0])
    rede = Rede([2, 16, 2])
    otimizador = Adam(rede, 0.01)
    for _ in range(500):
        otimizador.atualizar(rede.gradientes(x, y))
    assert (rede.prever(x).argmax(1) == y).all()
