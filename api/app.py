"""
API de Produção (api/app.py)

Este módulo implementa a interface RESTful usando FastAPI.
Serve como ponto de entrada para consumidores que desejam obter previsões de preço
ou verificar a saúde do sistema.

Endpoints:
    POST /predict: Recebe uma sequência de preços e retorna a previsão para o próximo dia.
    GET /health: Retorna métricas do sistema operacional (CPU/Memória).
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List
import uvicorn
import numpy as np
import psutil
import os
import sys
import json

# Adiciona o diretório raiz ao path para importar módulos src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.lstm_model import NvidiaPredictor
import src.config as config
from src.data_loader import StockLoader # Para usar o scaler se necessário, ou assumir input normalizado/não-normalizado

# Inicialização da Aplicação
app = FastAPI(
    title="NVIDIA Stock Prediction API",
    description="API para previsão de ações da NVDA usando Deep Learning (LSTM)",
    version="1.0.0"
)

# Carregamento do Modelo na inicialização
model_wrapper = NvidiaPredictor()
try:
    print(f"Tentando carregar modelo de: {config.MODEL_PATH}")
    if not os.path.exists(config.MODEL_PATH):
         print(f"ERRO CRÍTICO: Arquivo de modelo não encontrado em {config.MODEL_PATH}")
         print("Conteúdo do diretório pai:")
         print(os.listdir(os.path.dirname(config.MODEL_PATH)))
    
    model_wrapper.load(config.MODEL_PATH)
    print("Modelo carregado com sucesso na API.")
except Exception as e:
    print(f"ERRO FATAL ao carregar modelo: {e}")
    # Não vamos derrubar a API aqui para permitir ver os logs, mas o endpoint /predict falhará


# Schemas de Entrada/Saída
class PredictionInput(BaseModel):
    last_60_days: List[float]

class PredictionOutput(BaseModel):
    ticker: str
    predicted_price: float

class HealthCheck(BaseModel):
    status: str
    cpu_usage_percent: float
    memory_usage_mb: float

@app.post("/predict", response_model=PredictionOutput)
def predict_price(input_data: PredictionInput):
    """
    Endpoint para previsão de preço.
    
    O usuário deve enviar os preços de fechamento dos últimos 60 dias.
    A API normaliza os dados internamente (idealmente carregando o scaler treinado),
    mas para simplificação neste desafio, assumiremos que o scaler é recriado ou 
    que o modelo processa a entrada. 
    
    Nota Acadêmica: Em produção real, o objeto 'scaler' do treinamento deveria ser salvo (pickle/joblib)
    e carregado aqui para garantir a mesma transformação. Como o data_loader cria um novo scaler,
    vamos instanciar um StockLoader auxiliar para escalar esta entrada específica baseada nela mesma 
    ou carregar o histórico recente para fit.
    
    Para este desafio, faremos o fit na própria janela de entrada para normalizar entre 0 e 1,
    respeitando a lógica do modelo que espera dados entre 0 e 1.
    """
    if len(input_data.last_60_days) != 60:
        raise HTTPException(status_code=400, detail="A lista deve conter exatamente 60 valores de fechamento.")

    try:
        # Preparar dados
        input_array = np.array(input_data.last_60_days).reshape(-1, 1)
        
        # Normalização Local (Simulada para inferência isolada)
        # O ideal seria carregar o scaler global. Vamos usar um scaler local para transformar
        # os dados para o range esperado pelo modelo (0-1).
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(input_array) # Fit na própria entrada para ter escala relativa
        scaled_input = scaler.transform(input_array)
        
        # Reshape para [1, 60, 1]
        model_input = scaled_input.reshape(1, 60, 1)
        
        # Previsão
        prediction_scaled = model_wrapper.predict(model_input)
        
        # Desnormalização
        predicted_price = scaler.inverse_transform(prediction_scaled)
        
        return {
            "ticker": "NVDA",
            "predicted_price": float(predicted_price[0][0])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health", response_model=HealthCheck)
def health_check():
    """
    Endpoint de monitoramento de infraestrutura.
    Retorna o uso atual de CPU e Memória do container/servidor.
    """
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    
    return {
        "status": "healthy",
        "cpu_usage_percent": psutil.cpu_percent(interval=None),
        "memory_usage_mb": round(memory_info.rss / 1024 / 1024, 2)
    }

@app.get("/metrics")
def get_metrics():
    """
    Retorna as métricas de performance do modelo (RMSE, MAE, MAPE)
    calculadas durante o último treinamento.
    """
    if os.path.exists(config.METRICS_PATH):
        with open(config.METRICS_PATH, 'r') as f:
            return json.load(f)
    else:
        raise HTTPException(status_code=404, detail="Métricas não encontradas. O modelo ainda não foi treinado?")

@app.get("/metrics/plot", response_class=FileResponse)
def get_metrics_plot():
    """
    Retorna a imagem (PNG) comparando os valores Reais vs Preditos
    gerada durante o treinamento.
    """
    if os.path.exists(config.PLOT_PATH):
        return FileResponse(config.PLOT_PATH, media_type="image/png")
    else:
        raise HTTPException(status_code=404, detail="Gráfico não encontrado.")

if __name__ == "__main__":
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=True)
