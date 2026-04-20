import pandas as pd
import pathlib
from pathlib import Path
import sys
import os
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Configurações de Paths
root_path = Path(__file__).resolve().parent.parent
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

from src.utils.paths import PROCESSED_DATA_DIR, PROJECT_ROOT
from src.models.train_model import train_xgboost, evaluate_model

# Configurações fixas: Modelos do Optuna
XGB_BEST_PARAMS = {
    "n_estimators": 500,     # Exemplo de params otimizeizados, adicione a vontade
    "learning_rate": 0.05,
    "max_depth": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "gamma": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "eval_metric": "logloss"
}

def main():
    print("⏳ Carregando os Dados Processados...")
    data_path = PROCESSED_DATA_DIR / "ufc_ml_dataset.csv"
    
    if not data_path.exists():
        print("❌ Dados não encontrados! Rode 'prepare_processed_data.py' primeiro.")
        return
        
    df = pd.read_csv(data_path)
    
    y = df['Target_F1_Win']
    X = df.drop(columns=['Target_F1_Win'])
    
    # Divisão 80/20
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"✅ Treino: {X_train.shape[0]} amostras | Teste: {X_test.shape[0]} amostras")
    
    # Tracking config
    tracking_uri = pathlib.Path(PROJECT_ROOT).joinpath("mlruns").as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("UFC Fight Winner - Pipeline")
    
    with mlflow.start_run():
        print("⏳ Treinando modelo e registrando no MLflow...")
        
        # O treino em si (calcula scale_pos_weight dinamicamente por classe)
        model, train_time = train_xgboost(X_train, y_train, **XGB_BEST_PARAMS)
        
        # Avaliar
        THRESHOLD = 0.5
        metrics, y_pred, proba = evaluate_model(model, X_test, y_test, threshold=THRESHOLD)
        
        # Logs 
        mlflow.log_params(XGB_BEST_PARAMS)
        mlflow.log_param("THRESHOLD", THRESHOLD)
        
        mlflow.log_metric("train_time", train_time)
        mlflow.log_metrics(metrics)
        
        mlflow.xgboost.log_model(model, "model")
        
        print(f"✅ Execução de MLOps concluída com Acurácia de: {metrics['accuracy']:.4f}")
        print("\nReporte Final de Classificação:")
        print(classification_report(y_test, y_pred, digits=3))

if __name__ == "__main__":
    main()

