"""
Pipeline de Treinamento (train_pipeline.py)

Este script orquestra todo o processo de machine learning:
1. Carregamento e pré-processamento de dados.
2. Construção e treinamento do modelo LSTM.
3. Avaliação de métricas (RMSE, MAE, MAPE).
4. Geração de visualizações (gráfico Real vs Previsto).
5. Salvamento do modelo para uso futuro na API.

Este arquivo deve ser executado para gerar os artefatos necessários para a API.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import src.config as config
from src.data_loader import StockLoader
from src.lstm_model import NvidiaPredictor

def main():
    print("=== Iniciando Pipeline de Treinamento NVDA ===")
    
    # 1. Carregamento de Dados
    loader = StockLoader()
    raw_data = loader.download_data()
    x_train, y_train, x_test, y_test, dataset, training_len = loader.prepare_data(raw_data)
    
    print(f"Dados de Treino: {x_train.shape}, Dados de Teste: {x_test.shape}")

    # 2. Inicialização e Treinamento do Modelo
    predictor = NvidiaPredictor()
    predictor.build_model(input_shape=(x_train.shape[1], 1))
    predictor.train(x_train, y_train)

    # 3. Avaliação e Métricas
    print("Realizando previsões no conjunto de teste...")
    predictions = predictor.predict(x_test)
    
    # Desnormalizar as previsões para a escala real de preço
    predictions = loader.scaler.inverse_transform(predictions)
    
    # Cálculo das Métricas
    # y_test é o valor real (não normalizado) que separamos no data_loader
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    mape = mean_absolute_percentage_error(y_test, predictions)

    print("\n" + "="*30)
    print("MÉTRICAS DE AVALIAÇÃO DO MODELO")
    print("="*30)
    print(f"RMSE (Root Mean Squared Error): {rmse:.4f}")
    print(f"MAE  (Mean Absolute Error):     {mae:.4f}")
    print(f"MAPE (Mean Abs Percentage Err): {mape:.4f}")
    print("="*30 + "\n")

    # Salvar métricas em JSON
    metrics_data = {
        "rmse": float(rmse),
        "mae": float(mae),
        "mape": float(mape),
        "mape_percent": f"{mape*100:.2f}%"
    }
    with open(config.METRICS_PATH, 'w') as f:
        json.dump(metrics_data, f, indent=4)
    print(f"Métricas salvas em {config.METRICS_PATH}")

    # 4. Visualização
    train = raw_data[:training_len]
    valid = raw_data[training_len:]
    valid['Predictions'] = predictions

    plt.figure(figsize=(16, 8))
    plt.title('Modelo LSTM - Previsão de Ações da NVIDIA (NVDA)')
    plt.xlabel('Data', fontsize=18)
    plt.ylabel('Preço de Fechamento (USD)', fontsize=18)
    plt.plot(train['Close'], label='Treino (Histórico)')
    plt.plot(valid['Close'], label='Valor Real (Teste)')
    plt.plot(valid['Predictions'], label='Valor Predito (IA)')
    plt.legend(loc='lower right')
    plt.grid(True)
    
    print(f"Salvando gráfico de avaliação em {config.PLOT_PATH}...")
    plt.savefig(config.PLOT_PATH)
    
    # 5. Salvar Modelo
    predictor.save()

if __name__ == "__main__":
    main()
