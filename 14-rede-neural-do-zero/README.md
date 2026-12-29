# 14. Rede neural do zero

Uma rede neural escrita só com NumPy, sem PyTorch nem TensorFlow, que acerta **97,8%** dos dígitos escritos à mão. Vem com uma página para você desenhar e ver a resposta.

**Stack:** Python 3.12+, NumPy, Matplotlib; HTML e JavaScript puros na página.

**Dados:** [MNIST](https://www.tensorflow.org/datasets/catalog/mnist): 60 mil imagens de treino e 10 mil de teste.

## Usar

**Só brincar:** abra `pagina/index.html` no navegador. Não precisa instalar nem de internet.

**Treinar você mesmo:**

```bash
pip install -r requirements.txt
python treinar.py        # menos de 1 minuto
```

## Resultado

| Acerto no teste | Erros em 10 mil |
|---|---|
| **97,82%** | 218 |

![Erros mais confiantes](resultados/erros.png)
![O que os neurônios procuram](resultados/neuronios.png)

## Ideias importantes

Leia `rede.py` nesta ordem:

1. **Ida:** multiplicar por pesos, somar, aplicar ReLU e transformar em probabilidades (softmax).
2. **Volta (backpropagation):** a regra da cadeia diz quanto cada peso contribuiu para o erro.
3. **Conferência numérica:** o teste mexe um pouquinho em cada peso e compara a mudança do erro com a derivada calculada. É assim que se descobre um erro na conta.

O seu desenho precisa ficar igual aos dados de treino, por isso a página centraliza e redimensiona antes de prever. Sem isso, a rede erra muito mais.

## Limite

A rede sempre responde um dígito, mesmo se você desenhar uma casa. Ela não sabe dizer "isto não é um número".

## Para praticar

- Troque ReLU por sigmoide e compare a velocidade do aprendizado.
- Refaça com camadas convolucionais em PyTorch: dá para passar de 99%.
