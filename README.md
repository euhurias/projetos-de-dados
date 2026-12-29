# Projetos de dados

Seis projetos independentes em Python, com dados reais, testes e um README próprio.

| Projeto | O que faz | Dados |
|---|---|---|
| [Leitor jurídico](06-leitor-juridico) | Página que recebe um PDF e devolve pessoas, leis, órgãos e datas, com relatório | LeNER-Br e UlyssesNER-Br |
| [Detector de fraudes](03-detector-fraudes) | Encontra fraudes em 283 mil transações de cartão e escolhe o corte pelo custo | Transações reais (ULB) |
| [Raio-X dos municípios](07-raio-x-municipios) | Agrupa as 5.570 cidades por renda, educação e saneamento, com mapa | IBGE |
| [ULTRON](05-ultron) | Agente que prevê o consumo de energia do Brasil e decide quando se retreinar | ONS |
| [Correlação não é causa](13-efeito-causal) | Mede o efeito real de um curso sobre a renda | Experimento NSW |
| [Rede neural do zero](14-rede-neural-do-zero) | Lê dígitos só com NumPy, com página para desenhar | MNIST |

## Como começar

Você precisa de Python 3.12 ou mais novo. Entre na pasta de um projeto e rode:

```bash
pip install -r requirements.txt
python -m pytest
```

O README de cada pasta explica o resto.
