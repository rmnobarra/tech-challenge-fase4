"""
Módulo de Configuração (config.py)

Este módulo centraliza todas as constantes e hiperparâmetros utilizados no projeto.
Isso garante consistência entre o treinamento, o pré-processamento e a inferência na API,
facilitando a manutenção e experimentação.

Constantes:
    TICKER (str): O símbolo da ação a ser analisada (NVIDIA).
    START_DATE (str): Data inicial para coleta de dados históricos.
    PREDICTION_DAYS (int): Janela de tempo (lookback) usada pelo modelo LSTM.
                           Representa quantos dias passados o modelo olha para prever o próximo.
    EPOCHS (int): Número de épocas para o treinamento do modelo.
    BATCH_SIZE (int): Tamanho do lote de dados processados antes da atualização dos pesos.
    MODEL_PATH (str): Caminho onde o modelo treinado será salvo.
"""

import os

# Definições do Ativo
TICKER = 'NVDA'
START_DATE = '2015-01-01'

# Hiperparâmetros do Modelo e Dados
SEQUENCE_LENGTH = 60  # Janela de previsão (60 dias)
EPOCHS = 10
BATCH_SIZE = 32

# Caminhos de Arquivos
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'nvda_lstm_model.keras')
PLOT_PATH = os.path.join(BASE_DIR, 'evaluation_plot.png')
METRICS_PATH = os.path.join(BASE_DIR, 'metrics.json')
