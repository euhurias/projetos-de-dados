# 3. Detector de fraudes em cartão

Compara modelos para achar **473 fraudes em 283.726 transações reais** (0,167%) e escolhe o ponto de corte pelo custo, não pela acurácia.

**Stack:** Python 3.12+, pandas, scikit-learn, Matplotlib, joblib.

**Dados:** transações de cartões europeus de setembro de 2013, publicadas pelo Machine Learning Group da Université Libre de Bruxelles ([página no Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)). As colunas `V1` a `V28` foram anonimizadas com PCA. O arquivo tem 150 MB, por isso é baixado e não fica no repositório.

## Usar

```bash
pip install -r requirements.txt
python baixar_dados.py
python treinar.py                          # menos de 1 minuto em 4 núcleos
python prever.py dados/creditcard.csv
```

`prever.py` sobre a base inteira é só uma demonstração, pois inclui dados do treino. O desempenho real é o da tabela abaixo.

## Resultado

| Modelo | PR-AUC (validação) |
|---|---|
| Sem modelo | 0,001 |
| Regressão logística | 0,753 |
| Gradient Boosting | 0,765 |
| **Random Forest** | **0,774** |

No **teste** (os 20% mais recentes, usados uma única vez), o Random Forest encontrou **63 de 74 fraudes (85%)**, com 187 alarmes falsos. O custo estimado caiu de € 7.728 para € 3.612, supondo € 5 por alerta revisado.

A diferença entre os três modelos é pequena, e com tão poucas fraudes outra divisão dos dados poderia mudar o vencedor.

![Curvas de precisão e recall](resultados/comparacao.png)

## Ideias importantes

- **Acurácia engana:** dizer "nada é fraude" acerta 99,8% e não serve para nada. Por isso usamos PR-AUC.
- **Divisão no tempo:** treinamos no passado e testamos no futuro. Embaralhar deixaria o modelo ver o que ainda não aconteceu.
- **Limiar por custo:** perder uma fraude custa o valor da compra; um alerta custa uma revisão. O corte é escolhido na validação.

## Para praticar

- Mude `CUSTO_REVISAO` em `fraude.py` e veja o equilíbrio entre alarmes e fraudes.
- Compare com XGBoost ou LightGBM.
