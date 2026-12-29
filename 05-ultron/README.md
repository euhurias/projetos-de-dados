# 5. ULTRON

Agente autônomo que prevê a **carga elétrica do Brasil nas próximas 24 horas** e cuida de si mesmo: coleta dados, confere a qualidade, mede os próprios erros, decide se precisa se retreinar e registra o motivo.

**Stack:** Python 3.12+, pandas, scikit-learn, FastAPI, Uvicorn, SQLite, JavaScript.

**Dados:** [Curva de Carga Horária do ONS](https://dados.ons.org.br/dataset/curva-carga), oficial e atualizada com frequência. Quatro subsistemas, hora a hora, desde 2023 neste projeto.

![Painel do Ultron](../docs/ultron.png)

## Usar

```bash
pip install -r requirements.txt
python main.py servir                  # painel em http://127.0.0.1:8000 e um ciclo a cada 24 h
python main.py ciclo                   # um único ciclo, bom para agendar
python main.py simular --semanas 26    # volta no tempo e mostra as decisões
```

O primeiro ciclo demora até cerca de 1 minuto. A API fica documentada em `/docs`.

## Como ele decide

```mermaid
flowchart TD
    A[Coletar dados do ONS] --> B{Dados confiáveis?}
    B -- não --> P[PARAR e registrar]
    B -- sim --> C{Erro subiu 30%<br>ou modelo tem mais de 60 dias?}
    C -- não --> M[MANTER o campeão]
    C -- sim --> T[Treinar um desafiante]
    T --> D{Erra 2% menos que o campeão<br>e que repetir a semana passada?}
    D -- sim --> R[PROMOVER]
    D -- não --> X[REJEITAR]
    M --> F[Prever 24 horas]
    R --> F
    X --> F
```

## Resultado

Simulação de 26 semanas, de julho a dezembro de 2026, em que o agente só via o passado:

- **14** vezes manteve o modelo, **8** promoveu um novo e **4** rejeitou o novo por não ser melhor.
- Nas 12 vezes em que treinou, o modelo novo errou em média **2,98%**, contra **4,32%** de quem apenas repete a semana anterior.

O detalhe está em `resultados/simulacao.json`. O erro cresce perto do fim do ano, por causa de feriados e calor, e o modelo ainda não usa a temperatura.

## Ideias importantes

- **Sem vazamento:** toda característica usa informação de 24 horas atrás ou mais, e há um teste que garante isso.
- **Campeão contra desafiante:** um modelo novo só entra se vencer em 28 dias que nenhum dos dois viu.
- **Dados ruins param o agente**, em vez de gerar um modelo ruim.

## Publicar

É um serviço FastAPI comum. Precisa de um servidor com disco permanente, pois a memória fica em `dados/`:

```bash
python main.py servir --host 0.0.0.0 --porta 8000
```

A API só tem leitura e não pede senha. Se for expor na internet, use HTTPS por um proxy, como Caddy ou Nginx.

## Para praticar

- Adicione a temperatura das capitais (INMET ou Open-Meteo).
- Mude `TOLERANCIA` em `agente.py` e rode a simulação de novo.
