import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# 1. CARREGAMENTO E TREINO
df_results = pd.read_csv(r'C:\Users\ticob\OneDrive\Área de Trabalho\Trabalho Machine Learning/results.csv')
df = df_results[df_results['tournament'] == 'FIFA World Cup'].copy()
df = df.dropna(subset=['home_score', 'away_score'])
df['date'] = pd.to_datetime(df['date'])
df['year'] = df['date'].dt.year
df = df.sort_values('date')

df['target'] = np.where(df['home_score'] > df['away_score'], 1,
               np.where(df['home_score'] < df['away_score'], 2, 0))

saldo_gols = {}
for _, row in df.iterrows():
    h, a = row['home_team'], row['away_team']
    sh, sa = saldo_gols.get(h, 0), saldo_gols.get(a, 0)
    saldo_gols[h] = sh + (row['home_score'] - row['away_score'])
    saldo_gols[a] = sa + (row['away_score'] - row['home_score'])

le = LabelEncoder()
le.fit(pd.concat([df['home_team'], df['away_team']]).unique())

# Criando colunas de histórico para o treino
df['home_history'] = df['home_team'].map(lambda x: saldo_gols.get(x, 0))
df['away_history'] = df['away_team'].map(lambda x: saldo_gols.get(x, 0))
df['home_id'] = le.transform(df['home_team'])
df['away_id'] = le.transform(df['away_team'])

X = df[['home_id', 'away_id', 'year', 'home_history', 'away_history']]
y = df['target']
model_rf = RandomForestClassifier(n_estimators=200, random_state=42)
model_rf.fit(X, y)

# SALVANDO TUDO PARA O APP
joblib.dump(model_rf, 'modelo_copa.pkl')
joblib.dump(le, 'label_encoder.pkl')
joblib.dump(saldo_gols, 'saldo_gols.pkl') # Importante: salvar o histórico atualizado

# 2. ESTRUTURA DA COPA 2026 (INGLÊS)
grupos_2026 = {
    'A': ['Mexico', 'South Africa', 'South Korea', 'Czech Republic'],
    'B': ['Canada', 'Bosnia and Herzegovina', 'Qatar', 'Switzerland'],
    'C': ['Brazil', 'Morocco', 'Haiti', 'Scotland'],
    'D': ['United States', 'Paraguay', 'Australia', 'Turkey'],
    'E': ['Germany', 'Curacao', 'Ivory Coast', 'Ecuador'],
    'F': ['Netherlands', 'Japan', 'Sweden', 'Tunisia'],
    'G': ['Belgium', 'Egypt', 'Iran', 'New Zealand'],
    'H': ['Spain', 'Cape Verde', 'Saudi Arabia', 'Uruguay'],
    'I': ['France', 'Senegal', 'Iraq', 'Norway'],
    'J': ['Argentina', 'Algeria', 'Austria', 'Jordan'],
    'K': ['Portugal', 'DR Congo', 'Uzbekistan', 'Colombia'],
    'L': ['England', 'Croatia', 'Ghana', 'Panama']
}

print("Modelo treinado e pronto para o App!")