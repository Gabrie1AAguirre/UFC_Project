import pandas as pd
import json
import re
from src.utils.paths import ARTIFACTS_DIR

def fill_by_weight_class_or_global(series, weight_class_series):
    """Preenche NaN pela mediana da categoria de peso, ou mediana global se vazio."""
    global_median = series.median()
    return series.groupby(weight_class_series).transform(
        lambda x: x.fillna(x.median() if x.count() > 0 else global_median)
    )

def build_features(df_fights, df_fighters, is_training=True):
    """
    Constrói as features analíticas, faz os merges e prepara o pipeline numérico.
    Se is_training for True, salva a ordem das colunas para os artefatos.
    """
    colunas_perfil = [
        'Fighter_Name', 'Height_m', 'Weight_kg', 'Reach_m', 'Stance', 'Age', 
        'SLpM', 'SApM', 'Str_Acc', 'Str_Def', 'TD_Avg', 'TD_Acc', 'TD_Def', 'Sub_Avg'
    ]
    df_perfil_limpo = df_fighters[colunas_perfil]
    
    # Merge Fighter 1
    df_ml = pd.merge(df_fights, df_perfil_limpo, left_on='Fighter_1', right_on='Fighter_Name', how='left')
    df_ml = df_ml.rename(columns={
        'Height_m':'F1_Height', 'Weight_kg':'F1_Weight', 'Reach_m':'F1_Reach', 'Stance':'F1_Stance', 
        'Age':'F1_Age', 'SLpM':'F1_SLpM', 'SApM':'F1_SApM', 'Str_Acc':'F1_Str_Acc', 
        'Str_Def':'F1_Str_Def', 'TD_Avg':'F1_TD_Avg', 'TD_Acc':'F1_TD_Acc', 
        'TD_Def':'F1_TD_Def', 'Sub_Avg':'F1_Sub_Avg'
    }).drop(columns=['Fighter_Name'])
    
    # Merge Fighter 2
    df_ml = pd.merge(df_ml, df_perfil_limpo, left_on='Fighter_2', right_on='Fighter_Name', how='left')
    df_ml = df_ml.rename(columns={
        'Height_m':'F2_Height', 'Weight_kg':'F2_Weight', 'Reach_m':'F2_Reach', 'Stance':'F2_Stance', 
        'Age':'F2_Age', 'SLpM':'F2_SLpM', 'SApM':'F2_SApM', 'Str_Acc':'F2_Str_Acc', 
        'Str_Def':'F2_Str_Def', 'TD_Avg':'F2_TD_Avg', 'TD_Acc':'F2_TD_Acc', 
        'TD_Def':'F2_TD_Def', 'Sub_Avg':'F2_Sub_Avg'
    }).drop(columns=['Fighter_Name'])
    
    # Fill Nans
    # If is_training=False and weight class isn't robust, might need train medians, but we'll use local medians
    # Since during inference we evaluate one by one, groupby transform might fail if one-row. 
    # For robust inference, we should ideally save medians. For simplicity, we just use global or direct inputs.
    if is_training:
        df_ml['F1_Height'] = fill_by_weight_class_or_global(df_ml['F1_Height'], df_ml['Weight_Class'])
        df_ml['F1_Weight'] = fill_by_weight_class_or_global(df_ml['F1_Weight'], df_ml['Weight_Class'])
        df_ml['F1_Reach'] = fill_by_weight_class_or_global(df_ml['F1_Reach'], df_ml['Weight_Class'])
        df_ml['F2_Height'] = fill_by_weight_class_or_global(df_ml['F2_Height'], df_ml['Weight_Class'])
        df_ml['F2_Weight'] = fill_by_weight_class_or_global(df_ml['F2_Weight'], df_ml['Weight_Class'])
        df_ml['F2_Reach'] = fill_by_weight_class_or_global(df_ml['F2_Reach'], df_ml['Weight_Class'])
        df_ml = df_ml.dropna(subset=['F1_Height', 'F2_Height']) 
        df_ml = df_ml[(df_ml['Winner'] == df_ml['Fighter_1']) | (df_ml['Winner'] == df_ml['Fighter_2'])].reset_index(drop=True)
        df_ml = df_ml[(df_ml['F1_Age'] <= 44) & (df_ml['F2_Age'] <= 44)].reset_index(drop=True)
    else:
        # In inference, simple fillna with 0 for missing values if they still exist.
        df_ml = df_ml.fillna(0)

    # Features Históricas Fixas (Differenciais)
    df_ml['Height_Diff'] = df_ml['F1_Height'] - df_ml['F2_Height']
    df_ml['Reach_Diff']  = df_ml['F1_Reach']  - df_ml['F2_Reach']
    df_ml['Age_Diff']    = df_ml['F1_Age']    - df_ml['F2_Age']
    df_ml['SLpM_Diff']   = df_ml['F1_SLpM']   - df_ml['F2_SLpM']
    df_ml['SApM_Diff']   = df_ml['F1_SApM']   - df_ml['F2_SApM']
    df_ml['Str_Acc_Diff'] = df_ml['F1_Str_Acc'] - df_ml['F2_Str_Acc']
    df_ml['Str_Def_Diff'] = df_ml['F1_Str_Def'] - df_ml['F2_Str_Def']
    df_ml['TD_Avg_Diff'] = df_ml['F1_TD_Avg'] - df_ml['F2_TD_Avg']
    df_ml['TD_Acc_Diff'] = df_ml['F1_TD_Acc'] - df_ml['F2_TD_Acc']
    df_ml['TD_Def_Diff'] = df_ml['F1_TD_Def'] - df_ml['F2_TD_Def']
    df_ml['Sub_Avg_Diff'] = df_ml['F1_Sub_Avg'] - df_ml['F2_Sub_Avg']
    
    # Handling the target and leaky columns
    leaky_columns = [
        'Fight_URL', 'Fighter_1', 'Fighter_2', 'Winner', 'Method', 
        'End_Round', 'End_Time', 'Total_Fight_Time_Sec', 'Time_Format', 
        'Event_Date',
        'F1_KD', 'F2_KD', 'F1_Sig_Landed', 'F1_Sig_Att', 'F2_Sig_Landed', 
        'F2_Sig_Att', 'F1_TD_Landed', 'F2_TD_Landed', 'F1_TD_Att', 'F2_TD_Att', 
        'F1_Sub_Att', 'F2_Sub_Att', 'F1_Ctrl_Sec', 'F2_Ctrl_Sec', 'F1_Head', 
        'F2_Head', 'F1_Body', 'F2_Body', 'F1_Leg', 'F2_Leg', 'F1_Distance', 
        'F2_Distance', 'F1_Clinch', 'F2_Clinch', 'F1_Ground', 'F2_Ground'
    ]
    
    y = None
    if 'Winner' in df_ml.columns and 'Fighter_1' in df_ml.columns and is_training:
        df_ml['Target_F1_Win'] = (df_ml['Winner'] == df_ml['Fighter_1']).astype(int)
        y = df_ml['Target_F1_Win']

    if 'Target_F1_Win' in leaky_columns:
        leaky_columns.remove('Target_F1_Win')

    # Drop leakages
    cols_to_drop = [c for c in leaky_columns if c in df_ml.columns]
    if 'Target_F1_Win' in df_ml.columns:
        cols_to_drop.append('Target_F1_Win')
    
    X = df_ml.drop(columns=cols_to_drop, errors='ignore')
    
    # 2. Categorical Variable Encoding (Stance, Weight_Class)
    # Important: Dummies alignment
    if 'F1_Stance' in X.columns and 'F2_Stance' in X.columns and 'Weight_Class' in X.columns:
        X = pd.get_dummies(X, columns=['F1_Stance', 'F2_Stance', 'Weight_Class'], drop_first=True)
    
    X = X.fillna(0)
    
    # Limpar Regex e caracteres perigosos nas colunas devido ao XGBoost
    regex = re.compile(r"\[|\]|<", re.IGNORECASE)
    X.columns = [regex.sub("_", col) if any(x in str(col) for x in set('[ ] <')) else col for col in X.columns.values]
    
    if is_training:
        feature_columns = list(X.columns)
        with open(ARTIFACTS_DIR / "feature_columns.json", "w") as f:
            json.dump(feature_columns, f)
        return X, y
    else:
        # Puxar colunas do artefato para alinhar e retornar somente o match (Garante mesmas colunas do treinamento)
        try:
            with open(ARTIFACTS_DIR / "feature_columns.json", "r") as f:
                feature_cols = json.load(f)
        except Exception as e:
            feature_cols = list(X.columns)
        
        # Alinhando as colunas
        X = X.reindex(columns=feature_cols, fill_value=0)
        return X, None
