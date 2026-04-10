# Copilot Instructions — mlops-telco-churn-predict

## Visão geral

Projeto de MLOps para predição de churn de clientes de telecomunicações.
Stack principal: Python, scikit-learn, MLflow, FastAPI.

---

## Estrutura do projeto

```
src/
  config.py        → leitura de configuração via env vars e config.yaml
  data_pipeline.py → download e limpeza dos dados (raw → curated)
  trainer.py       → treino, log de métricas e promoção de modelo no MLflow
  api.py           → endpoint FastAPI /predict que carrega o modelo do MLflow
  main.py          → entrypoint: executa pipeline de dados + treino
tests/
  test_api.py      → testes do endpoint /predict com mock do modelo
.github/
  workflows/
    ci.yml         → pipeline CI/CD (ver seção abaixo)
config.yaml        → paths e URL do dataset
requirements.txt   → dependências Python
```

---

## Pipeline CI/CD — decisões e regras

### Arquivo: `.github/workflows/ci.yml`

O workflow é disparado em **todo push e pull request**, em qualquer branch.

### Jobs

#### 1. `tests` — roda sempre

- Executa `pytest tests/ -v --tb=short`
- Ambiente: Python 3.13, ubuntu-latest
- Dependências instaladas via `pip install -r requirements.txt`
- Não depende de nenhum outro job

#### 2. `changes` — roda sempre, em paralelo com `tests`

- Usa `dorny/paths-filter@v3` para detectar se `src/trainer.py` foi alterado no commit
- Expõe o output `trainer: true/false` para o job `train`
- **Regra:** é o mecanismo de guarda do job de treino

#### 3. `train` — roda condicionalmente

- **`needs: [tests, changes]`** — só executa se ambos os jobs anteriores passarem
- **`if: needs.changes.outputs.trainer == 'true'`** — só executa se `src/trainer.py` foi modificado
- Se o arquivo não foi alterado, o job aparece como `skipped` (não como falha)
- Usa `MLFLOW_TRACKING_URI: sqlite:///mlflow.db` para tracking local no runner do GitHub Actions
  - Isso evita dependência de servidor MLflow externo no CI
  - O Model Registry funciona normalmente com o backend SQLite
- Executa `python -m src.main` que:
  1. Baixa o dataset da URL pública (IBM GitHub)
  2. Processa raw → curated
  3. Treina o modelo e registra no MLflow

### Fluxo visual

```
git push / PR
    │
    ├──► [tests]    → sempre — pytest
    ├──► [changes]  → sempre — detecta mudanças em src/trainer.py
    │
    └──► [train]    → somente se tests OK + trainer.py foi alterado
```

---

## Regras para contribuição

- **Testes:** todo novo comportamento em `src/` deve ter cobertura em `tests/`
- **Mocks:** use `unittest.mock` para isolar dependências externas (MLflow, modelo) nos testes
- **Treino no CI:** alterar `src/trainer.py` dispara retreino automático
- **MLflow no CI:** sempre use `MLFLOW_TRACKING_URI: sqlite:///mlflow.db` — nunca aponte para servidor remoto em workflows
- **requirements.txt:** qualquer nova dependência usada em testes ou código deve ser declarada aqui (incluindo `numpy`)

---

## Variáveis de ambiente

| Variável                  | Padrão                        | Descrição                        |
|---------------------------|-------------------------------|----------------------------------|
| `MLFLOW_TRACKING_URI`     | `http://127.0.0.1:5000`       | URI do servidor MLflow           |
| `MLFLOW_EXPERIMENT_NAME`  | `Customer_Churn_Experiment`   | Nome do experimento no MLflow    |
| `MLFLOW_MODEL_NAME`       | `CustomerChurnModel`          | Nome do modelo no Model Registry |

