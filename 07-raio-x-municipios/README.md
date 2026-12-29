# 7. Raio-X dos municípios brasileiros

Junta sete indicadores do IBGE para as **5.570 cidades do país**, agrupa as parecidas e desenha o mapa.

**Stack:** Python 3.12+, pandas, scikit-learn (K-Means), Matplotlib, requests.

**Dados:** Censo 2022 e PIB dos Municípios 2023, da [API pública do IBGE](https://servicodados.ibge.gov.br/api/docs), sem chave.

## Usar

```bash
pip install -r requirements.txt
python main.py            # baixa os dados na primeira vez
python main.py Santos     # uma cidade e as mais parecidas com ela
```

## Resultado

| Grupo | Cidades | População (milhões) | Renda per capita | Alfabetização | Esgoto na rede |
|---|---|---|---|---|---|
| 1 | 763 | 13,3 | R$ 691 | 80,2% | 4,2% |
| 2 | 1.508 | 26,9 | R$ 758 | 80,6% | 23,9% |
| 3 | 1.592 | 19,8 | R$ 1.438 | 92,5% | 7,3% |
| 4 | 1.707 | 143,1 | R$ 1.473 | 94,8% | 80,1% |

Fora a população, os valores são da cidade mediana. O achado principal: **os grupos 3 e 4 têm quase a mesma renda, mas 7% contra 80% das casas na rede de esgoto**. Renda alta não garante saneamento.

![Mapa dos grupos](resultados/mapa.png)
![Renda por estado](resultados/renda_por_estado.png)

## Ideias importantes

- **Escala antes de agrupar:** sem padronizar, o PIB (dezenas de milhares) apagaria a alfabetização (0 a 100). Colunas muito assimétricas entram em logaritmo.
- **O número de grupos é uma escolha:** a silhueta, que mede a separação, é melhor com 2 grupos (0,33) do que com 4 (0,26). Usei 4 porque mostram a diferença de saneamento. As cidades formam um contínuo, não caixas bem separadas.
- **Correlação de postos (Spearman):** a renda anda junto com a alfabetização (0,87) bem mais do que com o esgoto (0,35).

## Limites

- "Esgoto na rede" conta só casas ligadas à rede. Fossa séptica também pode ser adequada, principalmente na zona rural.
- O PIB per capita divide o PIB de 2023 pela população de 2022: é uma aproximação.

## Para praticar

- Mude `grupos = 4` em `main.py` e veja o que muda no mapa.
- Acrescente um indicador do [SIDRA](https://sidra.ibge.gov.br) em `INDICADORES`.
