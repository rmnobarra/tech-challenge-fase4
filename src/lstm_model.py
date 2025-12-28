"""
Módulo do Modelo de Deep Learning (lstm_model.py)

Define a arquitetura da Rede Neural Recorrente (RNN) do tipo LSTM (Long Short-Term Memory).
LSTMs são ideais para séries temporais devido à sua capacidade de aprender dependências
de longo prazo e mitigar o problema do desaparecimento do gradiente.

Classes:
    NvidiaPredictor: Encapsula a construção, compilação e persistência do modelo Keras.
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
import src.config as config
import os

class NvidiaPredictor:
    """
    Classe wrapper para o modelo LSTM.
    """
    
    def __init__(self):
        self.model = None

    def build_model(self, input_shape):
        """
        Constrói a arquitetura da rede neural.
        
        Arquitetura:
        1. LSTM (50 unidades): Camada recorrente inicial, retorna sequências para a próxima LSTM.
        2. Dropout (0.2): Regularização para prevenir overfitting, descartando 20% das conexões aleatoriamente.
        3. LSTM (50 unidades): Segunda camada recorrente, condensa a informação temporal.
        4. Dropout (0.2): Mais uma camada de regularização.
        5. Dense (25 unidades): Camada densa para processamento de features extraídas.
        6. Dense (1 unidade): Camada de saída linear (previsão do preço).
        
        Args:
            input_shape (tuple): Formato da entrada (timesteps, features).
        """
        model = Sequential()
        
        # Camada 1: LSTM com retorno de sequência
        model.add(LSTM(units=50, return_sequences=True, input_shape=input_shape))
        model.add(Dropout(0.2))
        
        # Camada 2: LSTM final
        model.add(LSTM(units=50, return_sequences=False))
        model.add(Dropout(0.2))
        
        # Camadas Densas
        model.add(Dense(units=25))
        model.add(Dense(units=1))
        
        # Compilação
        model.compile(optimizer='adam', loss='mean_squared_error')
        self.model = model
        print("Modelo LSTM construído com sucesso.")

    def train(self, x_train, y_train):
        """
        Treina o modelo com os dados fornecidos.
        """
        if self.model is None:
            raise Exception("Modelo não construído. Chame build_model() primeiro.")
            
        history = self.model.fit(
            x_train, y_train,
            batch_size=config.BATCH_SIZE,
            epochs=config.EPOCHS,
            verbose=1
        )
        return history

    def predict(self, x_data):
        """
        Realiza inferência no modelo treinado.
        """
        return self.model.predict(x_data)

    def save(self, path=config.MODEL_PATH):
        """
        Salva o modelo no disco usando o formato moderno do Keras (.keras).
        """
        # Garante que o diretório existe
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        print(f"Modelo salvo em {path}")

    def load(self, path=config.MODEL_PATH):
        """
        Carrega um modelo salvo do disco.
        """
        if os.path.exists(path):
            self.model = load_model(path)
            print(f"Modelo carregado de {path}")
        else:
            raise FileNotFoundError(f"Modelo não encontrado em {path}")
