import pandas as pd
import numpy as np
np.random.seed(42)

n = 1500
df = pd.DataFrame({
    'idade': np.random.randint(18, 85, n),
    'imc': np.round(np.random.normal(27, 5, n), 1),
    'pressao_sistolica': np.random.randint(90, 180, n),
    'glicemia_jejum': np.random.randint(70, 220, n),
    'atividade_fisica_horas_semana': np.round(np.random.exponential(3, n), 1),
    'consumo_peixe_semana': np.random.poisson(2, n),
    'horas_sono': np.round(np.random.normal(7, 1.5, n), 1),
    'historico_familiar': np.random.choice([0, 1], n, p=[0.6, 0.4])
})

# Regra pra criar o target: diabetes
prob_diabetes = (
    0.01 * (df['idade'] - 30).clip(0) +
    0.08 * (df['imc'] - 25).clip(0) +
    0.005 * (df['glicemia_jejum'] - 100).clip(0) +
    0.15 * df['historico_familiar'] -
    0.02 * df['atividade_fisica_horas_semana']
)
prob_diabetes = 1 / (1 + np.exp(-prob_diabetes + np.random.normal(0, 0.5, n)))
df['tem_diabetes'] = np.random.binomial(1, prob_diabetes.clip(0.05, 0.95))

df.to_csv('dados_saude_pataxo.csv', index=False)
print("CSV criado: dados_saude_pataxo.csv")
print(df.head())