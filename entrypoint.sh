#!/bin/bash
set -e

# Verifica se o modelo E as métricas existem
if [ ! -f "models/nvda_lstm_model.keras" ] || [ ! -f "metrics.json" ]; then
    echo "Modelo ou Métricas ausentes. Iniciando treinamento dentro do container..."
    python -m src.train_pipeline
else
    echo "Modelo e métricas encontrados. Pulando treinamento."
fi

# Inicia a API
echo "Iniciando servidor API..."
exec uvicorn api.app:app --host 0.0.0.0 --port 8000
