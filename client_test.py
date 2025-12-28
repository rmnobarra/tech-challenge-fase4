import yfinance as yf
import requests
import pandas as pd
import json

def test_api():
    print("--- Client de Teste da API ---")
    
    # 1. Obter dados reais recentes
    print("1. Baixando últimos dados da NVDA...")
    # Baixamos um periodo maior para garantir que tenhamos 60 dias úteis de pregão
    df = yf.download("NVDA", period="6mo", progress=False)

    # Tratamento robusto para extrair a coluna 'Close' (lidando com MultiIndex do yfinance)
    if isinstance(df.columns, pd.MultiIndex):
        try:
            close_data = df.xs('Close', axis=1, level=0)
            # Se ainda houver colunas (ex: ticker), pega a primeira série
            if isinstance(close_data, pd.DataFrame):
                series = close_data.iloc[:, 0]
            else:
                series = close_data
        except KeyError:
            series = df['Close']
    else:
        series = df['Close']

    # Pegar exatamente os últimos 60 valores
    last_60_days = series.tail(60).values.tolist()

    if len(last_60_days) != 60:
        print(f"ERRO: Não foi possível obter 60 dias de dados. Obtido: {len(last_60_days)}")
        return

    print(f"   -> {len(last_60_days)} dias coletados.")
    print(f"   -> Último preço real fechado: ${last_60_days[-1]:.2f}")

    # 2. Montar Payload
    payload = {
        "last_60_days": last_60_days
    }

    # 3. Enviar para a API
    url = "http://localhost:8000/predict"
    print(f"2. Enviando requisição POST para {url}...")
    
    try:
        response = requests.post(url, json=payload)
        
        if response.status_code == 200:
            result = response.json()
            print("\n=== RESPOSTA DA API ===")
            print(f"Ticker: {result['ticker']}")
            print(f"Preço Previsto para amanhã: ${result['predicted_price']:.2f}")
            print("=======================")
        else:
            print(f"\nERRO NA RESPOSTA: {response.status_code}")
            print(response.text)
            
    except requests.exceptions.ConnectionError:
        print("\n[ERRO DE CONEXÃO]")
        print("Não foi possível conectar em http://localhost:8000.")
        print("Certifique-se de que o container Docker está rodando com: docker run -p 8000:8000 nvda-predictor")

if __name__ == "__main__":
    test_api()
