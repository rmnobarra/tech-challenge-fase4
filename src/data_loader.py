"""
Módulo de Carregamento e Processamento de Dados (data_loader.py)

Este módulo é responsável pela extração, transformação e carregamento (ETL) dos dados financeiros.
Ele encapsula a complexidade de baixar dados do Yahoo Finance e prepará-los para
o formato exigido por Redes Neurais Recorrentes (LSTMs).

Classes:
    StockLoader: Gerencia o ciclo de vida dos dados, desde o download até a normalização.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime
import src.config as config

class StockLoader:
    """
    Classe utilitária para manipulação de dados de ações.
    
    Atributos:
        ticker (str): Símbolo da ação.
        start_date (str): Data inicial 'YYYY-MM-DD'.
        scaler (MinMaxScaler): Objeto para normalização dos dados entre 0 e 1.
    """

    def __init__(self, ticker=config.TICKER, start_date=config.START_DATE):
        self.ticker = ticker
        self.start_date = start_date
        self.scaler = MinMaxScaler(feature_range=(0, 1))

    def download_data(self):
        """
        Baixa os dados históricos da API do Yahoo Finance.
        
        Returns:
            pd.DataFrame: DataFrame contendo o histórico de preços (apenas 'Close').
        """
        print(f"Baixando dados para {self.ticker} desde {self.start_date}...")
        df = yf.download(self.ticker, start=self.start_date, end=datetime.now().strftime('%Y-%m-%d'))
        
        # Filtramos apenas a coluna de fechamento (Close), que é nosso alvo
        if df.empty:
            raise Exception(f"Falha ao baixar dados para {self.ticker}. O DataFrame retornou vazio. Verifique sua conexão ou se o ticker está correto.")
            
        # Tratamento para MultiIndex (comum em versões recentes do yfinance)
        if isinstance(df.columns, pd.MultiIndex):
            # Se for MultiIndex, tentamos acessar o nível 0 sendo 'Close'
            try:
                data = df.xs('Close', axis=1, level=0)
                # Se sobrar apenas o ticker como nome da coluna, renomeamos para 'Close'
                # para manter compatibilidade com o resto do código
                if len(data.columns) == 1:
                    data.columns = ['Close']
            except KeyError:
                # Fallback: tentar acessar pelo nome da coluna se não for nível
                if 'Close' in df.columns:
                    data = df[['Close']]
                else:
                    raise Exception(f"Coluna 'Close' não encontrada. Colunas disponíveis: {df.columns}")
        else:
            if 'Close' not in df.columns:
                 raise Exception(f"Coluna 'Close' não encontrada. Colunas disponíveis: {df.columns}")
            data = df[['Close']]
            
        return data

    def prepare_data(self, data):
        """
        Prepara os dados para o modelo LSTM: normalização e criação de sequências.
        
        A normalização é crucial para LSTMs convergirem mais rápido e não serem enviesadas
        por valores absolutos grandes. Usamos MinMaxScaler(0, 1).
        
        Args:
            data (pd.DataFrame): DataFrame com preços de fechamento.
            
        Returns:
            tuple: (x_train, y_train, x_test, y_test, dataset, training_data_len)
                   Retorna os arrays numpy prontos para treino/teste e metadados.
        """
        # Converter para numpy array
        dataset = data.values

        # Definir tamanho do treino (80% dos dados ou baseado em corte temporal)
        # Aqui usamos uma abordagem comum: treinar com quase tudo e deixar uma parte final para teste
        training_data_len = int(len(dataset) * 0.8)

        # Normalização (Fit apenas no treino para evitar Data Leakage)
        self.scaler.fit(dataset[:training_data_len])
        scaled_data = self.scaler.transform(dataset)

        # Criar dados de treinamento
        train_data = scaled_data[0:training_data_len, :]
        x_train, y_train = [], []

        for i in range(config.SEQUENCE_LENGTH, len(train_data)):
            x_train.append(train_data[i-config.SEQUENCE_LENGTH:i, 0])
            y_train.append(train_data[i, 0])

        x_train, y_train = np.array(x_train), np.array(y_train)
        
        # Reshape para o formato [samples, time steps, features] exigido pela LSTM
        x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

        # Criar dados de teste
        test_data = scaled_data[training_data_len - config.SEQUENCE_LENGTH:, :]
        x_test, y_test = [], dataset[training_data_len:, :]
        
        for i in range(config.SEQUENCE_LENGTH, len(test_data)):
            x_test.append(test_data[i-config.SEQUENCE_LENGTH:i, 0])

        x_test = np.array(x_test)
        x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

        return x_train, y_train, x_test, y_test, dataset, training_data_len
