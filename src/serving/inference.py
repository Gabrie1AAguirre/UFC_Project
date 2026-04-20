import pandas as pd
import pathlib
import os
import mlflow
from src.features.build_features import build_features
from src.utils.paths import MLRUNS_DIR

def load_latest_model(experiment_name="UFC Fight Winner - Pipeline"):
    # Carregar modelo mais recente do experimento
    tracking_uri = MLRUNS_DIR.as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if not experiment:
        raise ValueError(f"Experimento '{experiment_name}' não encontrado.")
        
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id], 
                              order_by=["start_time DESC"], max_results=1)
    
    if len(runs) == 0:
        raise ValueError(f"Nenhuma Run encontrada no experimento '{experiment_name}'. Treine o modelo primeiro.")
        
    run_id = runs.iloc[0].run_id
    model_uri = f"runs:/{run_id}/model"
    
    model = mlflow.xgboost.load_model(model_uri)
    return model

def predict_match(fighter1_stats, fighter2_stats, model):
    """
    Recebe dicionários com as stats dos lutadores (vindos da API),
    reconstrói o Dataframe no formato nativo, extrai features e prevê.
    """
    df_fighters = pd.DataFrame([fighter1_stats, fighter2_stats])
    
    df_fights = pd.DataFrame([{
        'Fighter_1': fighter1_stats['Fighter_Name'],
        'Fighter_2': fighter2_stats['Fighter_Name'],
        'Winner': 'Unknown',
        'Weight_Class': fighter1_stats.get('Weight_Class', 'Middleweight') # fallback
    }])
    
    X_pred, _ = build_features(df_fights, df_fighters, is_training=False)
    
    proba = model.predict_proba(X_pred)[0]
    
    f1_prob = proba[1]
    f2_prob = proba[0]
    
    return {
        "Fighter_1_Win_Probability": round(f1_prob * 100, 2),
        "Fighter_2_Win_Probability": round(f2_prob * 100, 2),
        "Prediction": fighter1_stats['Fighter_Name'] if f1_prob > 0.5 else fighter2_stats['Fighter_Name']
    }
