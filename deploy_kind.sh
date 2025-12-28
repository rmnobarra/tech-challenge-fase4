#!/bin/bash
set -e

CLUSTER_NAME="tech-challenge"
IMAGE_NAME="rmnobarra/nvda-predictor:latest"

echo "=== 1. Preparando Cluster Kind ==="
if kind get clusters | grep -q "^$CLUSTER_NAME$"; then
    echo "Cluster '$CLUSTER_NAME' já existe."
    # Limpeza preventiva para evitar conflito de pods antigos
    kubectl delete deployment nvda-predictor --ignore-not-found=true
    kubectl delete svc nvda-predictor-service --ignore-not-found=true
else
    kind create cluster --name $CLUSTER_NAME
fi

echo "=== 2. Construindo Imagem Docker Local ==="
docker build -t $IMAGE_NAME .

echo "=== 3. Carregando Imagem para o Kind ==="
# Isso evita que o K8s tente baixar do Docker Hub, usando a versão local
kind load docker-image $IMAGE_NAME --name $CLUSTER_NAME

echo "=== 4. Aplicando Manifestos Kubernetes ==="
# Forçamos imagePullPolicy para IfNotPresent para garantir que ele use a imagem local carregada
kubectl apply -f k8s/deployment.yaml
# Patch para garantir que ele use a imagem local se você não tiver dado push no Hub ainda
kubectl patch deployment nvda-predictor -p '{"spec":{"template":{"spec":{"containers":[{"name":"nvda-predictor","imagePullPolicy":"IfNotPresent"}]}}}}'

echo "=== 5. Aguardando Deployment ficar disponível (treinamento em andamento)... ==="
kubectl rollout status deployment/nvda-predictor --timeout=300s

echo "=== 6. Deploy Concluído! ==="
echo "Para acessar a API, execute em outro terminal:"
echo "kubectl port-forward svc/nvda-predictor-service 8080:80"
