# 6. Leitor jurídico: entidades e relatório de um PDF

Página web em que a pessoa envia um PDF jurídico e recebe as **entidades** (pessoas, organizações, leis, jurisprudência, locais e datas) e um **relatório**. Leva para a prática a pesquisa de mestrado em [Master_experiments](https://github.com/euhurias/Master_experiments), sobre Reconhecimento de Entidades Nomeadas no domínio jurídico.

**Stack:** Python 3.12+, FastAPI, sklearn-crfsuite (CRF), pypdf, seqeval, HTML, CSS e JavaScript.

**Dados:** LeNER-Br (textos judiciais) e UlyssesNER-Br (textos legislativos), na versão do repositório da dissertação.

![Página do leitor jurídico](../docs/leitor.png)

## Usar

```bash
pip install -r requirements.txt
python treinar.py      # baixa os corpora e treina em cerca de 1 minuto, sem GPU
python app.py          # abra http://127.0.0.1:8001
```

Teste com `exemplos/decisao_ficticia.pdf`, um documento inventado.

## O que o relatório traz

- Resumo com as entidades mais citadas e a quantidade por tipo.
- Número do processo com conferência do dígito verificador do CNJ, valores em reais e datas.
- Tabela com menções, páginas e confiança; itens duvidosos são marcados para revisão.
- Entidades que aparecem na mesma frase, um começo para extrair relações.
- Texto completo com as marcações, além de CSV, JSON e impressão.

O resumo é montado por contagem, sem modelo generativo: nenhuma frase é inventada. O PDF é processado em memória e não fica salvo.

## Como funciona

| Arquivo | Papel |
|---|---|
| `ner/pdf.py` | Extrai o texto, corrige quebras e separa sentenças |
| `ner/modelo.py` | CRF com as características usadas na dissertação |
| `ner/padroes.py` | Regras para processo, valores, datas e CPF |
| `ner/relatorio.py` | Agrupa as entidades e monta o relatório |
| `avaliar.py` | Mede a qualidade de três formas |

## Qualidade (F1 por entidade, 5 folds)

| Avaliação | LeNER-Br | UlyssesNER-Br |
|---|---|---|
| Aleatória por sentença | 0,888 | 0,680 |
| Sem sentenças repetidas | 0,879 | 0,680 |
| **Blocos contíguos** | **0,785** | **0,678** |

A última linha é a que aparece na página: sentenças vizinhas não ficam divididas entre treino e teste. Para decisões judiciais, a estimativa mais realista é a divisão por documento, com F1 de **0,769**.

**Limites:** o modelo erra, principalmente em locais e jurisprudência, e não substitui a leitura do documento. PDFs digitalizados precisam de OCR antes.

## Próximos passos

- Trocar o CRF pelo BERTimbau. Basta uma classe com a mesma função `reconhecer(palavras)` de `ner/modelo.py`.
- Incluir OCR para documentos digitalizados.
- Deixar o usuário corrigir entidades e guardar as correções, com consentimento, para retreinar.

Antes de publicar na internet, coloque HTTPS, login e limite de envios: documentos jurídicos costumam ter dados pessoais (LGPD).

## Referências

- Luz de Araujo et al. (2018). *LeNER-Br: a Dataset for Named Entity Recognition in Brazilian Legal Text*. PROPOR.
- Albuquerque et al. (2022). *UlyssesNER-Br: a Corpus of Brazilian Legislative Documents for Named Entity Recognition*. PROPOR.
