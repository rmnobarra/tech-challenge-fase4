#!/bin/bash
set -e

# Verifica se o modelo já existe
if [ ! -f "models/nvda_lstm_model.keras" ]; then
    echo "Modelo não encontrado. Iniciando treinamento dentro do container..."
    python -m src.train_pipeline
else
    echo "Modelo encontrado. Pulando treinamento."
fi

# Inicia a API
echo "Iniciando servidor API..."
exec uvicorn api.app:app --host 0.0.0.0 --port 8000
