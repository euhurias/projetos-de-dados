# 13. Correlação não é causa

Um curso profissionalizante aumenta a renda? O programa sorteou os participantes, então a resposta é conhecida. Este projeto joga fora o sorteio e vê **quais métodos ainda chegam perto dela**.

**Stack:** Python 3.12+, pandas, scikit-learn, Matplotlib, joblib.

**Dados:** NSW, programa americano dos anos 1970, e a amostra de comparação CPS, usados por LaLonde (1986) e por Dehejia e Wahba (1999). Vêm do pacote `causaldata` pelo [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/).

## Usar

```bash
pip install -r requirements.txt
python main.py
```

## Resultado

| Método | Efeito na renda anual (US$) | Intervalo de 95% |
|---|---|---|
| **Experimento (sorteio)** | **+1.794** | 565 a 3.110 |
| Diferença simples | **−8.498** | −9.467 a −7.443 |
| Regressão linear | +1.066 | −14 a 2.253 |
| Pareamento | +1.869 | 90 a 3.244 |
| Ponderação (IPW) | +1.499 | 167 a 2.781 |
| Duplamente robusto | +1.514 | 137 a 2.762 |

A comparação direta diz que o curso **tira** US$ 8.500 por ano. Mentira: quem fez o curso já era muito mais pobre antes dele.

![Métodos](resultados/metodos.png)
![Equilíbrio](resultados/equilibrio.png)

## Ideias importantes

- **Confusão:** se os grupos já eram diferentes, a diferença no fim não é efeito do curso.
- **Escore de propensão:** a chance de cada pessoa fazer o curso. Dar mais peso a quem se parece com os participantes torna os grupos comparáveis.
- **Confira o equilíbrio antes do efeito:** a maior diferença entre os grupos caiu de 2,43 para 0,07 desvio-padrão. Abaixo de 0,1 é o usual.

## Limite

Os métodos só corrigem o que foi medido. Aqui sabemos que funcionou porque existe o experimento; em geral não existe. E os intervalos são largos: nenhum deles permite dizer o valor exato.

## Para praticar

- Tire `re74` e `re75` de `COLUNAS`. Os métodos ainda acertam? Por quê?
- Pense em um exemplo seu: quem usa um app gasta mais. É por causa do app?
