# Usar uma imagem base oficial do Python 3.10 (necessário para yfinance >= 0.2.50)
FROM python:3.10-slim

# Metadados
LABEL maintainer="Equipe Tech Challenge"
LABEL description="API de Previsão de Ações NVDA com LSTM"

# Definir diretório de trabalho dentro do container
WORKDIR /app

# Instalar dependências do sistema necessárias (se houver, ex: gcc para compilar libs)
# Para este projeto, o slim padrão deve bastar, mas atualizamos o pip
RUN pip install --upgrade pip

# Copiar arquivo de dependências primeiro (melhor uso de cache do Docker)
COPY requirements.txt .

# Instalar dependências Python
RUN pip install --no-cache-dir -r requirements.txt

# Copiar todo o código fonte para o container
COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/
COPY entrypoint.sh .

# Dar permissão de execução ao script
RUN chmod +x entrypoint.sh

# Expor a porta que a API usa
EXPOSE 8000

# Variável de ambiente para garantir que o Python não use buffer no stdout (logs em tempo real)
ENV PYTHONUNBUFFERED=1

# Usar o script de entrypoint para gerenciar o ciclo de vida (treino -> serve)
ENTRYPOINT ["./entrypoint.sh"]
