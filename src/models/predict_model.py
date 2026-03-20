import joblib
import pandas as pd
import os

# Ruta correcta del modelo (para Render y local)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
model_path = os.path.join(BASE_DIR, "models", "modelo_logistico.pkl")

model = joblib.load(model_path)

def predict(horas_estudio):
    # Crear DataFrame con el mismo nombre de columna del entrenamiento
    data = pd.DataFrame([[horas_estudio]], columns=["HorasEstudio"])

    prob = model.predict_proba(data)[0][1]
    pred = model.predict(data)[0]

    return int(pred), float(prob)