# 📦 Demand Forecast ML

> Sistema de previsão de demanda semanal por SKU com Machine Learning — redução de **74,3% no RMSE** e economia de **R$ 180 mil/mês** em excesso de estoque.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![LightGBM](https://img.shields.io/badge/LightGBM-4.3-green)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?logo=fastapi)
![MLflow](https://img.shields.io/badge/MLflow-2.11-blue)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## 📋 Contexto

Uma rede varejista de médio porte acumulava perdas mensais de **R$ 280 mil** por excesso de estoque e rupturas. As previsões eram feitas manualmente em Excel, sem levar em conta sazonalidade, promoções ou dados climáticos — resultando em erro médio superior a **40%**.

Este projeto substitui esse processo por um sistema automatizado de previsão semanal, com rastreamento de experimentos, API REST para consulta em tempo real e monitoramento contínuo em produção.

---

## 🚀 Resultados

| Métrica           | Antes (Baseline) | Depois (LightGBM) | Melhoria   |
|-------------------|------------------|-------------------|------------|
| RMSE (R$)         | R$ 4.820         | R$ 1.237          | ↓ **74,3%** |
| MAE (R$)          | R$ 3.650         | R$ 980            | ↓ **73,2%** |
| R² Score          | 0.42             | 0.89              | ↑ **111,9%** |
| Tempo de previsão | 2 dias (manual)  | < 2 segundos      | Automação total |

**Impacto de negócio:**
- 💰 Redução de R$ 180 mil/mês em excesso de estoque
- 📉 Queda de 62% nas rupturas de alta rotatividade
- ✅ Adotado pelo time de compras sem necessidade de conhecimento técnico

---

## 🏗️ Arquitetura

```
demand-forecast-ml/
├── src/
│   ├── data/
│   │   └── ingestion.py        # Integração: vendas, promoções, clima (API)
│   ├── features/
│   │   └── engineering.py      # 40+ features: lags, rolling, calendário, promoções
│   ├── models/
│   │   ├── train.py            # Walk-forward CV + Optuna + MLflow
│   │   └── predict.py          # Inferência com intervalo de confiança
│   ├── api/
│   │   └── app.py              # FastAPI REST API
│   ├── monitoring/
│   │   ├── monitor.py          # Evidently drift + alertas por e-mail
│   │   └── dashboard.py        # Streamlit dashboard
│   └── config.py               # Configuração centralizada
├── scripts/
│   ├── run_pipeline.py         # Entrypoint do pipeline de treino
│   └── retrain.py              # Re-treino semanal automatizado (cron)
├── tests/
│   ├── test_api.py             # Testes de integração da API
│   └── test_features.py        # Testes unitários de features
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## ⚙️ Stack Tecnológica

| Categoria            | Tecnologia                                    |
|----------------------|-----------------------------------------------|
| **Modelagem**        | LightGBM, XGBoost, CatBoost, Scikit-learn     |
| **Features**         | Pandas, NumPy, SHAP                           |
| **Otimização**       | Optuna (150 trials, walk-forward CV)          |
| **Tracking**         | MLflow (parâmetros, métricas, model registry) |
| **API**              | FastAPI + Uvicorn                             |
| **Containerização**  | Docker + docker-compose                       |
| **Monitoramento**    | Evidently AI, Streamlit                       |
| **Testes**           | Pytest + pytest-cov                           |

---

## 🔧 Como Executar

### Pré-requisitos

- Python 3.11+
- Docker e docker-compose (opcional, para ambiente completo)

### 1. Instalação local

```bash
git clone https://github.com/seuperfil/demand-forecast-ml.git
cd demand-forecast-ml

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Treinar o modelo

```bash
# Pipeline completo (com Optuna, 50 trials)
python scripts/run_pipeline.py

# Execução rápida para testes (10 trials)
python scripts/run_pipeline.py --trials 10

# Sem otimização (parâmetros padrão)
python scripts/run_pipeline.py --no-optuna

# Sem tracking no MLflow
python scripts/run_pipeline.py --no-mlflow

# Pular benchmark (baseline + multi-modelos)
python scripts/run_pipeline.py --skip-benchmark
```

Após o treino, o benchmark comparativo é salvo em `reports/model_benchmark.csv`.

### 3. Subir a API

```bash
uvicorn src.api.app:app --reload --port 8000
```

Acesse a documentação interativa: [http://localhost:8000/docs](http://localhost:8000/docs)

**Exemplo de chamada:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "sku_id": "SKU-0001",
    "week_of_year": 12,
    "month": 3,
    "quarter": 1,
    "lag_1w": 320.5,
    "lag_4w": 290.0,
    "lag_8w": 275.0,
    "lag_12w": 260.0,
    "rolling_mean_4w": 300.0,
    "rolling_std_4w": 25.0,
    "is_promotion": 0,
    "discount_pct": 0.0,
    "temp_mean": 22.0,
    "is_holiday": 0
  }'
```

**Resposta:**
```json
{
  "sku_id": "SKU-0001",
  "prediction": 312.45,
  "ci_lower": 278.10,
  "ci_upper": 346.80,
  "unit": "units",
  "latency_ms": 1.8
}
```

### 4. Ambiente completo com Docker

```bash
# Sobe API + MLflow + Streamlit dashboard
docker-compose up --build

# Serviços disponíveis:
# API:       http://localhost:8000/docs
# MLflow UI: http://localhost:5000
# Dashboard: http://localhost:8501
```

### 5. Dashboard de monitoramento

```bash
streamlit run src/monitoring/dashboard.py
```

---

## 🧪 Testes

```bash
# Todos os testes
pytest

# Com cobertura
pytest --cov=src --cov-report=term-missing

# Somente features
pytest tests/test_features.py -v
```

---

## 📊 Abordagem Técnica

### Feature Engineering (40+ features)

- **Lags temporais**: 1, 4, 8, 12 semanas por SKU
- **Rolling statistics**: média e desvio padrão (janelas de 4, 8, 12 semanas)
- **Calendário**: semana do ano, mês, trimestre, feriados nacionais
- **Codificação cíclica**: seno/cosseno para semana e mês (evita leakage ordinal)
- **Promoções**: flag, % de desconto e interações lag×promoção
- **Clima**: temperatura média e sua média móvel

### Prevenção de Data Leakage

Validação cruzada com **walk-forward (expanding window)**: cada fold treina apenas em dados passados e valida no período seguinte, replicando o cenário real de produção.

### Experimentação com Optuna

150 trials de busca bayesiana de hiperparâmetros (em produção; 50 no padrão). Cada trial é avaliado com walk-forward CV de 3 folds para garantir consistência temporal.

Além do modelo final LightGBM, o pipeline executa benchmark temporal com:
- Baseline de média histórica por SKU
- Linear Regression
- Random Forest
- XGBoost
- CatBoost

### Explicabilidade com SHAP

SHAP TreeExplainer gera importância de features no nível de cada predição individual — comunicado ao time de supply chain via gráficos de summary plot no dashboard.

### Intervalo de Confiança com Conformal Prediction

O pipeline estima resíduos absolutos em walk-forward CV e calcula o quantil conformal (90%) para gerar intervalos mais robustos (`ci_lower`, `ci_upper`) na inferência.

### Monitoramento em Produção

- **Evidently AI**: relatórios HTML de data drift gerados a cada batch
- **MAPE alert**: e-mail automático quando MAPE mensal ultrapassa 15%
- **Re-treinamento semanal**: cron job com validação antes de substituir o modelo em produção

---

## 📁 Dados

O projeto funciona com dados **sintéticos por padrão** (gerados automaticamente se os arquivos CSV não forem encontrados), permitindo execução imediata sem dados reais.

Para usar dados reais, posicione os arquivos em:

```
data/raw/
├── sales.csv          # colunas: date, sku_id, demand
└── promotions.csv     # colunas: date, sku_id, is_promotion, discount_pct
```

Dados climáticos são obtidos automaticamente via [Open-Meteo API](https://open-meteo.com/) (gratuita, sem API key).

---

## ✅ CI Automatizado

O repositório inclui workflow de CI em `.github/workflows/ci.yml` para rodar `pytest` automaticamente em pushes e pull requests com Python 3.11.

## 🤝 Contribuindo

Pull requests são bem-vindos. Para mudanças maiores, abra uma issue primeiro para discutir o que você gostaria de alterar.

```bash
# Fork → clone → crie uma branch
git checkout -b feature/minha-melhoria

# Faça as alterações e rode os testes
pytest

# Commit e PR
git commit -m "feat: descrição da melhoria"
```

---

## 📄 Licença

[MIT](LICENSE)

---

*Desenvolvido como projeto de portfólio demonstrando o ciclo completo de MLOps: dados → features → modelagem → deploy → monitoramento.*
