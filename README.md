# Telco Churn

Treino simples de modelo de churn com MLOps via MLflow.

## Configuração

### Pipeline de dados (`config.yaml`)

Os jobs e seus paths estão em `config.yaml`:

- `jobs.api_to_raw.url`: URL do CSV
- `jobs.api_to_raw.raw_path`: onde o CSV bruto será salvo
- `jobs.raw_to_curated.curated_path`: onde o CSV tratado será salvo

### MLflow (via `.env`)

O `main.py` lê as configurações do MLflow via variáveis de ambiente. Se existir um arquivo `.env` na raiz do projeto, ele é carregado automaticamente.

Crie um arquivo `.env` com:

```dotenv
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_EXPERIMENT_NAME=Customer_Churn_Experiment
MLFLOW_MODEL_NAME=CustomerChurnModel
```

- `MLFLOW_TRACKING_URI`: URL do seu tracking server do MLflow.
- `MLFLOW_EXPERIMENT_NAME`: nome do experimento onde as runs serão criadas (se não existir, o MLflow cria).
- `MLFLOW_MODEL_NAME`: nome do modelo no **Model Registry**. Após cada treino, o modelo é automaticamente registrado e promovido para o stage `Production`. Versões anteriores em `Production` são arquivadas automaticamente.

> Dica: existe um `.env.example` para usar como base.

## Como rodar

1) Instale as dependências:

```powershell
pip install -r requirements.txt
```

2) Suba o MLflow (exemplo):

- Se você já tem um server rodando, só garanta que o `MLFLOW_TRACKING_URI` aponta para ele.
- Caso contrário, use `mlflow ui` / `mlflow server` conforme seu setup.

3) Execute o treinamento:

```powershell
python main.py
```

## MLflow UI

Após executar o `main.py`, na UI do MLflow você deve ver:

- Um experimento com o nome definido em `MLFLOW_EXPERIMENT_NAME` (padrão: `Customer_Churn_Experiment`).
- Uma nova **run** dentro do experimento.
- Na run:
  - **Params**: `n_estimators` e `max_depth`
  - **Metrics**: `accuracy` e `recall`
  - **Artifacts**: um artifact `model/` com o modelo salvo via `mlflow.sklearn.log_model`.
- Na aba **Models** do MLflow UI, o modelo registrado com o nome `MLFLOW_MODEL_NAME` (padrão: `CustomerChurnModel`) com a versão mais recente no stage `Production`.

## Carregar o modelo de produção

```python
import mlflow.sklearn

model = mlflow.sklearn.load_model("models:/CustomerChurnModel/Production")
```
