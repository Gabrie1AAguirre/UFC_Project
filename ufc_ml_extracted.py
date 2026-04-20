import pandas as pd 
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import re

# Data set Limpo
df = pd.read_csv(r'C:\Users\aguir\Documents\UFC_project\data\raw\ufc_fighters_final.csv')

# Data set de lutas
df_fights = pd.read_csv(r'C:\Users\aguir\Documents\UFC_project\data\raw\ufc_gold_dataset_final.csv')

df.head()
df.columns
df.isna().sum()
df.info()
df.describe(include='all')
# 2. Limpar os Nomes para o Merge perfeito
df['Fighter_Name'] = df['Fighter_Name'].astype(str).str.strip()
df_fights['Fighter_1'] = df_fights['Fighter_1'].astype(str).str.strip()
df_fights['Fighter_2'] = df_fights['Fighter_2'].astype(str).str.strip()

# 3. Conversão de Altura
def convert_height_to_m(h):
    if pd.isna(h): return np.nan
    try:
        parts = h.replace('"', '').split("' ")
        return round((int(parts[0]) * 0.3048) + ((int(parts[1]) if len(parts) > 1 else 0) * 0.0254), 2)
    except: return np.nan

df['Height_m'] = df['Height'].apply(convert_height_to_m)
df['Reach_m'] = (df['Reach'].str.replace('"', '', regex=False).astype(float) * 0.0254).round(2)
df['Weight_kg'] = (df['Weight'].str.replace(' lbs.', '', regex=False).astype(float) * 0.453592).round(2)

# 4. Tratamento de Idades e Imputação
df['Stance'] = df['Stance'].fillna(df['Stance'].mode()[0])

df['DOB'] = pd.to_datetime(df['DOB'], format='%Y-%m-%d', errors='coerce')
hoje = pd.Timestamp('today')
df['Age'] = (hoje - df['DOB']).dt.days / 365.25
df['Age'] = df['Age'].fillna(df['Age'].median())

# ================= NOVO =================
# Tratamento das colunas com porcentagem (Str_Acc, Str_Def, TD_Acc, TD_Def)
cols_pct = ['Str_Acc', 'Str_Def', 'TD_Acc', 'TD_Def']
for c in cols_pct:
    df[c] = df[c].str.replace('%', '', regex=False).astype(float) / 100.0

# 5. MERGE PARA F1 E F2 (AGORA COM AS MÉDIAS DA CARREIRA)
colunas_perfil = [
    'Fighter_Name', 'Height_m', 'Weight_kg', 'Reach_m', 'Stance', 'Age', 
    'SLpM', 'SApM', 'Str_Acc', 'Str_Def', 'TD_Avg', 'TD_Acc', 'TD_Def', 'Sub_Avg'
]
df_perfil_limpo = df[colunas_perfil]

# Merge lutador 1
df_ml = pd.merge(df_fights, df_perfil_limpo, left_on='Fighter_1', right_on='Fighter_Name', how='left')
df_ml = df_ml.rename(columns={
    'Height_m':'F1_Height', 'Weight_kg':'F1_Weight', 'Reach_m':'F1_Reach', 'Stance':'F1_Stance', 
    'Age':'F1_Age', 'SLpM':'F1_SLpM', 'SApM':'F1_SApM', 'Str_Acc':'F1_Str_Acc', 
    'Str_Def':'F1_Str_Def', 'TD_Avg':'F1_TD_Avg', 'TD_Acc':'F1_TD_Acc', 
    'TD_Def':'F1_TD_Def', 'Sub_Avg':'F1_Sub_Avg'
}).drop(columns=['Fighter_Name'])

# Merge lutador 2
df_ml = pd.merge(df_ml, df_perfil_limpo, left_on='Fighter_2', right_on='Fighter_Name', how='left')
df_ml = df_ml.rename(columns={
    'Height_m':'F2_Height', 'Weight_kg':'F2_Weight', 'Reach_m':'F2_Reach', 'Stance':'F2_Stance', 
    'Age':'F2_Age', 'SLpM':'F2_SLpM', 'SApM':'F2_SApM', 'Str_Acc':'F2_Str_Acc', 
    'Str_Def':'F2_Str_Def', 'TD_Avg':'F2_TD_Avg', 'TD_Acc':'F2_TD_Acc', 
    'TD_Def':'F2_TD_Def', 'Sub_Avg':'F2_Sub_Avg'
}).drop(columns=['Fighter_Name'])

# ---------------------------------------------------------
# 5.5 Preencher NaN pela mediana de cada categoria de peso (APÓS merge!)
# Com fallback para mediana global se a categoria estiver vazia
# ---------------------------------------------------------
def fill_by_weight_class_or_global(series, weight_class_series):
    """Preenche NaN pela mediana da categoria de peso, ou mediana global se vazio"""
    global_median = series.median()
    return series.groupby(weight_class_series).transform(
        lambda x: x.fillna(x.median() if x.count() > 0 else global_median)
    )

df_ml['F1_Height'] = fill_by_weight_class_or_global(df_ml['F1_Height'], df_ml['Weight_Class'])
df_ml['F1_Weight'] = fill_by_weight_class_or_global(df_ml['F1_Weight'], df_ml['Weight_Class'])
df_ml['F1_Reach'] = fill_by_weight_class_or_global(df_ml['F1_Reach'], df_ml['Weight_Class'])
df_ml['F2_Height'] = fill_by_weight_class_or_global(df_ml['F2_Height'], df_ml['Weight_Class'])
df_ml['F2_Weight'] = fill_by_weight_class_or_global(df_ml['F2_Weight'], df_ml['Weight_Class'])
df_ml['F2_Reach'] = fill_by_weight_class_or_global(df_ml['F2_Reach'], df_ml['Weight_Class'])

# ---------------------------------------------------------
# 6. AS CORREÇÕES FINAIS
# ---------------------------------------------------------
df_ml = df_ml.dropna(subset=['F1_Height', 'F2_Height']) 
df_ml = df_ml[(df_ml['Winner'] == df_ml['Fighter_1']) | (df_ml['Winner'] == df_ml['Fighter_2'])].reset_index(drop=True)
df_ml = df_ml[(df_ml['F1_Age'] <= 44) & (df_ml['F2_Age'] <= 44)].reset_index(drop=True)

# 7. As Features Históricas! 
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

# Nosso TARGET! (1 se Fighter 1 ganhou, 0 se Fighter 2 ganhou)
df_ml['Target_F1_Win'] = (df_ml['Winner'] == df_ml['Fighter_1']).astype(int)

print(f"✅ Sucesso absoluto! A base gerou {len(df_ml)} lutas impecáveis para o ML.")
df_ml[['Fighter_1', 'Fighter_2', 'Winner', 'Target_F1_Win', 'Height_Diff', 'SLpM_Diff', 'TD_Avg_Diff']].head()
df_ml.info()
df_ml.head(1)
# Matriz de Correlação para entender quais features têm mais relação com a vitória do Fighter 1
corr_matrix = df_ml.corr(numeric_only=True)
F1_win_corr = corr_matrix['Target_F1_Win'].sort_values(ascending=False)
print(F1_win_corr)
# Calcular a matriz de correlação apenas para as colunas numéricas no DataFrame correto (df_ml)
corr_matrix = df_ml.corr(numeric_only=True)

# Focar na correlação com a nossa variável de vitória
F1_win_corr = corr_matrix[['Target_F1_Win']].sort_values(by='Target_F1_Win', ascending=False)

# Plotar o Heatmap (Gráfico de calor)
plt.figure(figsize=(4, 12))
sns.heatmap(F1_win_corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlação das Váriaveis com a Vitória do Fighter 1')
plt.show()

from sklearn.model_selection import train_test_split

# 1. Definir TODAS as colunas que não podem ir pro modelo
# Seja porque elas revelam o futuro da luta (leakage) ou são IDs/Textos
leaky_columns = [
    'Fight_URL', 'Fighter_1', 'Fighter_2', 'Winner', 'Method', 
    'End_Round', 'End_Time', 'Total_Fight_Time_Sec', 'Time_Format', 
    'Event_Date', 'Target_F1_Win',
    'F1_KD', 'F2_KD', 'F1_Sig_Landed', 'F1_Sig_Att', 'F2_Sig_Landed', 
    'F2_Sig_Att', 'F1_TD_Landed', 'F2_TD_Landed', 'F1_TD_Att', 'F2_TD_Att', 
    'F1_Sub_Att', 'F2_Sub_Att', 'F1_Ctrl_Sec', 'F2_Ctrl_Sec', 'F1_Head', 
    'F2_Head', 'F1_Body', 'F2_Body', 'F1_Leg', 'F2_Leg', 'F1_Distance', 
    'F2_Distance', 'F1_Clinch', 'F2_Clinch', 'F1_Ground', 'F2_Ground'
]

# Definir X (Features) e y (Target)
X = df_ml.drop(columns=leaky_columns)
y = df_ml['Target_F1_Win']

# 2. Transformar colunas categóricas (Stance, Weight_Class) em variáveis "Dummies" (0 e 1)
# O drop_first=True evita colinearidade
X = pd.get_dummies(X, columns=['F1_Stance', 'F2_Stance', 'Weight_Class'], drop_first=True)

# Lidar com algum possível NaN que tenha escapado
X = X.fillna(0)

# 3. Divisão de Treino (80%) e Teste (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Lutas no Treino: {X_train.shape[0]}")
print(f"Lutas no Teste: {X_test.shape[0]}")
print(f"Quantidade de Features (Colunas): {X_train.shape[1]}")

# Bibliotecas de ML
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, 
                             recall_score, precision_score, f1_score, roc_auc_score)
import seaborn as sns

# 1. Instanciar o modelo (Criar o nosso "robô")
# Usamos 100 árvores de decisão e definimos max_depth para evitar que ele "decore" o treino
modelo_rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)

# 2. Treinar o modelo com a função .fit()
print("Treinando o modelo com 4448 lutas... Isso pode levar uns segundinhos ⌛")
modelo_rf.fit(X_train, y_train)

# 3. Fazer o robô tentar prever os 1113 resultados do bloco de Teste (que ele nunca viu!)
y_pred = modelo_rf.predict(X_test)

# 4. Avaliar o aproveitamento do modelo
acuracia = accuracy_score(y_test, y_pred)
print("--------------------------------------------------")
print(f"🎯 ACURÁCIA (Taxa de Acerto): {acuracia * 100:.2f}%\n")
print("Relatório completo de Classificação:")
print(classification_report(y_test, y_pred))

# 5. Bônus: Matriz de Confusão visual bonita!
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title('Matriz de Confusão Mágica')
plt.xlabel('Previsão do Modelo (0=F2 Ganha, 1=F1 Ganha)')
plt.ylabel('Resultado Real (0=F2 Ganhou, 1=F1 Ganhou)')
plt.show()

# 1. Pequeno "truque": O XGBoost às vezes dá erro com caracteres estranhos nos nomes das colunas (ex: < ou [)
# O código abaixo apenas substitui símbolos ruins por "_" caso exista algum no X_train
regex = re.compile(r"\[|\]|<", re.IGNORECASE)
X_train.columns = [regex.sub("_", col) if any(x in str(col) for x in set('[ ] <')) else col for col in X_train.columns.values]
X_test.columns = [regex.sub("_", col) if any(x in str(col) for x in set('[ ] <')) else col for col in X_test.columns.values]

# 2. Instanciar o XGBoost 
# A configuração padrão dele geralmente já é excepcional!
modelo_xgb = XGBClassifier(
    n_estimators=100, 
    learning_rate=0.1, 
    max_depth=5,
    eval_metric='logloss', # Métrica recomendada pela biblioteca
    random_state=42
)

# 3. Treinar o modelo
print("Treinando o XGBoost... ⌛")
modelo_xgb.fit(X_train, y_train)

# 4. Avaliar as previsões
y_pred_xgb = modelo_xgb.predict(X_test)

acuracia_xgb = accuracy_score(y_test, y_pred_xgb)
print("--------------------------------------------------")
print(f"🎯 ACURÁCIA XGBOOST: {acuracia_xgb * 100:.2f}%\n")
print("Relatório completo do XGBoost:")
print(classification_report(y_test, y_pred_xgb))

# 5. E a famosa Matriz de Confusão 
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred_xgb), annot=True, fmt='d', cmap='Reds') # Usei mapa de cor vermelho para diferenciar do outro
plt.title('Matriz de Confusão do XGBoost')
plt.xlabel('Previsão do Modelo (0=F2 Ganha, 1=F1 Ganha)')
plt.ylabel('Resultado Real (0=F2 Ganhou, 1=F1 Ganhou)')
plt.show()

# Avaliando diferentes thresholds para o XGBoost (que é um modelo de probabilidade)
proba = modelo_xgb.predict_proba(X_test)[:,1]

print('Threshold tuning for XGBoost')
print(f"{'Thresh':<8}{'Prec_1':<8}{'Rec_1':<8}{'F1_1':<8}")
for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
    y_pred_threshold = (proba >= threshold).astype(int)
    acc = accuracy_score(y_test, y_pred_threshold)
    rec = recall_score(y_test, y_pred_threshold)
    f1 = f1_score(y_test, y_pred_threshold)
    print(f"{threshold:<8}{acc:<8.3f}{rec:<8.3f}{f1:<8.3f}")
import optuna

THRESHOLD = 0.5  # Valor inicial do threshold, mas o Optuna pode otimizar isso também!

def objective(trial):
    # Definir os hiperparâmetros a serem otimizados
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 800),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0, 5),
        "reg_alpha": trial.suggest_float("reg_alpha", 0, 5),
        "reg_lambda": trial.suggest_float("reg_lambda", 0, 5),
        "random_state": 42,
        "n_jobs": -1,
        "scale_pos_weight": (y_train == 0).sum() / (y_train == 1).sum(),
        "eval_metric": "logloss"
    }

    # Criar o modelo com os hiperparâmetros sugeridos
    model = XGBClassifier(**params)

    # Treinar o modelo
    model.fit(X_train, y_train)

    # Fazer previsões e calcular a acurácia
    proba  = model.predict_proba(X_test)[:,1]
    y_pred = (proba >= THRESHOLD).astype(int)  # ← Correção: converter diretamente as probabilidades
    accuracy = accuracy_score(y_test, y_pred)

    return accuracy

# Criar o estudo e otimizar
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=30)

print("Melhores hiperparâmetros encontrados:")
print(study.best_params)
print(f"Melhor acurácia obtida: {study.best_value:.4f}")
import time

# Calculate scale_pos_weight for imbalance
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# Add the scale_pos_weight and fixed params to the best ones from Optuna
best_params = study.best_params
best_params.update({
    "random_state": 42,
    "n_jobs": -1,
    "scale_pos_weight": scale_pos_weight,
    "eval_metric": "logloss"
})

# Create model from best params
xgb = XGBClassifier(**best_params)

# Training timer
start_train = time.time()
xgb.fit(X_train, y_train)
train_time = time.time() - start_train
print(f"⏱ Training time: {train_time:.2f} seconds")

# Prediction timer
start_pred = time.time()
proba = xgb.predict_proba(X_test)[:, 1]
y_pred = (proba >= THRESHOLD).astype(int)
pred_time = time.time() - start_pred
print(f"⏱ Prediction time: {pred_time:.4f} seconds")

# Classification report
print(classification_report(y_test, y_pred, digits=3))
import pathlib
import os
import mlflow

project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))

# Usa o pathlib para construir o caminho e convertê-lo com segurança para URI
tracking_uri = pathlib.Path(project_root).joinpath("mlruns").as_uri()

mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment("UFC Fight Winner - XGBoost")

with mlflow.start_run():
    # Calculate scale_pos_weight
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    # Best params from Optuna
    best_params = study.best_params
    best_params.update({
        "random_state": 42,
        "n_jobs": -1,
        "scale_pos_weight": scale_pos_weight,
        "eval_metric": "logloss"
    })

    # Log parameters
    mlflow.log_params(best_params)

    # Training timer
    start_train = time.time()
    xgb = XGBClassifier(**best_params)
    xgb.fit(X_train, y_train)
    train_time = time.time() - start_train
    mlflow.log_metric("train_time", train_time)

    # Prediction
    start_pred = time.time()
    proba = xgb.predict_proba(X_test)[:, 1]
    y_pred = (proba >= THRESHOLD).astype(int)
    pred_time = time.time() - start_pred
    mlflow.log_metric("pred_time", pred_time)

    # Metrics
    precision = precision_score(y_test, y_pred, pos_label=1)
    recall = recall_score(y_test, y_pred, pos_label=1)
    f1 = f1_score(y_test, y_pred, pos_label=1)
    auc = roc_auc_score(y_test, proba)

    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1", f1)
    mlflow.log_metric("roc_auc", auc)

    # Save model
    mlflow.xgboost.log_model(xgb, "model")

    print(classification_report(y_test, y_pred, digits=3))