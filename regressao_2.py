import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv('https://raw.githubusercontent.com/CarlosR-SantosJr/DisciplinaInteligenciaArtificial-INTI6/main/datasets/HousingData.csv')

imputer = SimpleImputer()
df = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

X = df.drop('MEDV', axis=1)
y = df['MEDV']


porcentagens_treino = [0.25, 0.50, 0.75, 0.90]

for p in porcentagens_treino:
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=p, random_state=42)
    modelo = LinearRegression()
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    print(f"Treinamento {int(p*100)}% | R²: {r2:.4f}")