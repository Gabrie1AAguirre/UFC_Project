# UFC Fight Predictor

Uma pipeline de Machine Learning (ML) completa para prever os resultados das lutas do UFC. Este projeto varre desde a ingestão de dados, engenharia de features, treinamento de modelos usando XGBoost, tracking de experimentos com MLflow, até a disponibilização (serving) do modelo de inferência em tempo real utilizando FastAPI e uma interface interativa com Gradio.

## 🚀 Tecnologias Essenciais
* **Python 3+**
* **XGBoost & Scikit-learn** - Para a modelagem preditiva.
* **MLflow** - Para versionamento de experimentos, métricas e modelos.
* **FastAPI** - Para a API REST de inferência em tempo real.
* **Gradio** - Interface visual amigável para previsão das lutas.
* **uv / pip** - Gerenciamento de dependências.

## 📂 Estrutura do Repositório

* `data/` *(ignorado no git)*: Dados brutos, limpos e processados
* `notebooks/`: Análise exploratória de dados (EDA)
* `src/`: Todo o código fonte da pipeline
  * `features/`: Engenharia de features
  * `models/`: Scripts de treinamento do modelo
  * `serving/`: Scripts para carregar o modelo em produção
  * `app/`: Aplicação FastAPI e Gradio
* `scripts/`: Scripts úteis (como o de consolidação do pipeline)
* `mlruns/` *(ignorado no git)*: Diretório local onde o MLflow salva os rastreamentos

## ⚙️ Como Instalar
Clone este repositório e instale as dependências. Pode utilizar o gerenciador de pacotes `uv` ou o tradicional `pip`.

```bash
git clone <Sua-URL-do-GitHub>
cd UFC_project

# Criando um ambiente virtual
# Com uv:
uv venv
# Com pip (Windows):
python -m venv .venv
.venv\Scripts\activate

# Instalando as dependências
pip install -r requirements.txt
# Ou utilizando uv:
uv pip install -r requirements.txt
```

## 🧠 Treinando o Modelo
Caso não exista um modelo pré-treinado no diretório `mlruns/`, você precisa rodar a pipeline de treinamento para gerá-lo. Assegure-se de que seus dados inseridos fiquem no diretório de data adequado.

Execute no terminal:
```bash
python scripts/run_pipeline.py
```
Isso vai treinar o modelo de Machine Learning, avaliar e salvar automaticamente no MLflow no experimento "UFC Fight Winner - Pipeline".

## 🖥️ Rodando a Aplicação
Após o treinamento, você pode ativar a interface UI (Gradio) e a API (FastAPI) com um único comando:

```bash
python src/app/main.py
```
Acesse no seu navegador:
* **Gradio UI:** http://localhost:8000/ui
* **Documentação API:** http://localhost:8000/docs
