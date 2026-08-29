import pickle

import numpy as np
from pathlib import Path

# 1. Obtiene la carpeta donde está este script (.parent) 
# 2. Sube un nivel (.parent de nuevo)
# 3. Entra a la carpeta de ML y selecciona el archivo
BASE_DIR = Path(__file__).resolve().parent.parent

print(BASE_DIR)
local_classifier_path = BASE_DIR / 'ml_classification' / 'knn_classifier.pkl'
local_scaler_path = BASE_DIR / 'ml_classification' / 'standard_scaler.pkl'

local_classifier = pickle.load(open(local_classifier_path,'rb'))
local_scaler = pickle.load(open(local_scaler_path,'rb'))

new_pred = local_classifier.predict(local_scaler.transform(np.array([[40,20000]])))

new_pred_proba = local_classifier.predict_proba(local_scaler.transform(np.array([[40,20000]])))[:,1]


new_pred_2 = local_classifier.predict(local_scaler.transform(np.array([[42,50000]])))

new_pred_proba_2 = local_classifier.predict_proba(local_scaler.transform(np.array([[42,50000]])))[:,1]


