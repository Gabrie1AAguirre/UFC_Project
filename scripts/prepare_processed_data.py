import pandas as pd
import sys
from pathlib import Path

# Setup paths for custom imports
root_path = Path(__file__).resolve().parent.parent
sys.path.append(str(root_path))

from src.utils.paths import PROCESSED_DATA_DIR
from src.data.make_dataset import load_and_clean_data
from src.features.build_features import build_features

def main():
    print("⏳ Iniciando o pipeline de preparação dos dados...")
    
    # 1. Load and clean
    df_fights, df_fighters = load_and_clean_data()
    print(f"✅ Dados carregados. Lutas: {len(df_fights)}, Lutadores: {len(df_fighters)}.")
    
    # 2. Build Features
    print("⏳ Construindo as features, calculando diferenciais e encodando colunas...")
    X, y = build_features(df_fights, df_fighters, is_training=True)
    
    print(f"✅ Features prontas! Shape Final de X: {X.shape}")
    
    # 3. Save to Processed Data
    processed_dataset = X.copy()
    processed_dataset['Target_F1_Win'] = y.values
    
    output_path = PROCESSED_DATA_DIR / "ufc_ml_dataset.csv"
    processed_dataset.to_csv(output_path, index=False)
    print(f"✅ Arquivo finalizado e salvo em: {output_path}")

if __name__ == "__main__":
    main()
