# Tech Challenge Fase 4 - Previsão de Ações (NVDA)

Este projeto consiste em uma solução completa de **Machine Learning Engineering (MLE)** para a previsão de preços de ações da NVIDIA (NVDA). O sistema utiliza uma rede neural **LSTM (Long Short-Term Memory)** para analisar séries temporais e prever o preço de fechamento do dia seguinte (T+1).

A solução engloba todo o ciclo de vida do ML: Coleta de dados, Pré-processamento, Treinamento, Avaliação, API de Inferência, Containerização (Docker), Orquestração (Kubernetes) e CI/CD.

---

## Funcionalidades Principais

*   **Auto-Training:** O sistema detecta automaticamente a ausência de um modelo treinado e inicia o pipeline de treinamento antes de subir a API.
*   **API RESTful:** Desenvolvida com **FastAPI**, oferecendo endpoints para previsão e monitoramento.
*   **Monitoramento e Transparência:** Endpoints dedicados para exibir métricas de performance (RMSE, MAE, MAPE) e gráficos de avaliação.
*   **Escalabilidade:** Configurado para Kubernetes com **Horizontal Pod Autoscaler (HPA)** baseado em uso de CPU.
*   **CI/CD:** Pipeline automatizada no GitHub Actions para build e push da imagem Docker.

---

## Estrutura do Projeto

```text
.
├── api/                    # Código da API (FastAPI)
│   └── app.py              # Aplicação principal e endpoints
├── src/                    # Código Fonte de ML
│   ├── config.py           # Configurações globais
│   ├── data_loader.py      # Coleta (yfinance) e Tratamento de dados
│   ├── lstm_model.py       # Arquitetura da Rede Neural
│   └── train_pipeline.py   # Script de orquestração do treinamento
├── k8s/                    # Manifestos Kubernetes
│   └── deployment.yaml     # Deployment, Service e HPA
├── models/                 # Diretório persistente para modelos (.keras)
├── .github/workflows/      # Pipelines de CI/CD
├── client_test.py          # Script cliente para teste de integração
├── deploy_kind.sh          # Automação para deploy local (Kind)
├── docker-compose.yml      # Orquestração local Docker
├── Dockerfile              # Definição da imagem do container
├── entrypoint.sh           # Script de inicialização (Auto-Train logic)
└── requirements.txt        # Dependências Python
```

---

## Como Executar

### Opção 1: Execução Local (Python)
Ideal para desenvolvimento e depuração rápida.

1.  **Crie e ative o ambiente virtual:**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

2.  **Instale as dependências:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Execute o Treinamento:**
    Isso baixará os dados, treinará o modelo e gerará os artefatos em `models/`.
    ```bash
    python -m src.train_pipeline
    ```

4.  **Inicie a API:**
    ```bash
    uvicorn api.app:app --reload --port 8000
    ```

---

### Opção 2: Docker (Recomendado)
Garante que a aplicação rode em um ambiente isolado e idêntico à produção.

**Usando Docker Compose (Mais Fácil):**
Este método monta o volume local `models/`, permitindo que o modelo treinado persista na sua máquina.

```bash
docker compose up --build
```
*Aguarde a inicialização. Se for a primeira vez, o container executará o treinamento automaticamente.*

**Usando Docker Puro:**
```bash
docker build -t nvda-predictor .
docker run -p 8000:8000 nvda-predictor
```

---

### Opção 3: Kubernetes (Kind)
Para testar o comportamento em um cluster com orquestração e auto-scaling.

1.  **Pré-requisitos:** `kind`, `kubectl` e `docker` instalados.
2.  **Deploy Automático:** Execute o script auxiliar que cria o cluster, constrói a imagem local e aplica os manifestos:
    ```bash
    chmod +x deploy_kind.sh
    ./deploy_kind.sh
    ```
    *O script aguardará o treinamento finalizar dentro do Pod (pode levar alguns minutos).*

3.  **Acesso:** O script instruirá como acessar a API (geralmente via `port-forward` na porta **8080**).

---

## Testando a API

Com a aplicação rodando (seja Docker na porta 8000 ou K8s na porta 8080), você pode validar o funcionamento.

### 1. Script de Teste Automatizado (`client_test.py`)
Este script baixa dados reais dos últimos 60 dias da NVDA e envia para a API.

```bash
# Se rodando no Docker (Porta 8000)
./venv/bin/python client_test.py

# Se rodando no Kubernetes (Porta 8080 - edite o script ou use curl)
```

### 2. Endpoints Disponíveis

*   **Previsão de Preço (POST /predict):**
    Recebe os últimos 60 preços de fechamento.
    ```json
    {
      "last_60_days": [100.5, 101.2, ..., 120.0]
    }
    ```

*   **Saúde do Sistema (GET /health):**
    Monitoramento de CPU e Memória.

*   **Métricas do Modelo (GET /metrics):**
    Retorna a performance do modelo atual em produção.
    ```json
    {
        "rmse": 24.60,
        "mae": 20.31,
        "mape": 0.146,
        "mape_percent": "14.61%"
    }
    ```

*   **Gráfico de Avaliação (GET /metrics/plot):**
    Retorna uma imagem PNG comparando os valores **Reais vs Previstos** do conjunto de teste. Acesse via navegador: `http://localhost:8000/metrics/plot`.

---

## CI/CD

O projeto conta com uma pipeline configurada em `.github/workflows/docker-publish.yml`.
A cada **push** na branch `main`, o GitHub Actions:
1.  Faz checkout do código.
2.  Constrói a imagem Docker.
3.  Autentica no Docker Hub.
4.  Publica a nova imagem com as tags `latest` e o hash do commit.

---

## Detalhes Técnicos

*   **Framework:** FastAPI
*   **Modelo:** LSTM (Keras/TensorFlow)
*   **Dados:** Yahoo Finance (yfinance)
*   **Métricas:** RMSE (Root Mean Squared Error), MAE (Mean Absolute Error), MAPE (Mean Absolute Percentage Error).

---

## Autor

* [rmnobarra](https://twitter.com/rmnobarra)
