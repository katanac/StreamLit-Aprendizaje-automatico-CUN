# Componentes reutilizables del proyecto Quantix ACA1.
# Los usan el notebook de entrenamiento y la app de Streamlit (para poder cargar los modelos guardados).
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class RecorteCuantiles(BaseEstimator, TransformerMixin):
    # Recorta cada columna a los percentiles aprendidos en train.
    def __init__(self, inferior=0.5, superior=99.5):
        self.inferior, self.superior = inferior, superior

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.lo_ = np.nanpercentile(X, self.inferior, axis=0)
        self.hi_ = np.nanpercentile(X, self.superior, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)

    def get_feature_names_out(self, names=None):
        return np.asarray(names)


def construir_preprocesador(num, cat, escalar=True):
    pasos_num = [("imputar", SimpleImputer(strategy="median"))]
    if escalar:
        pasos_num += [("recortar", RecorteCuantiles()), ("escalar", StandardScaler())]
    return ColumnTransformer([
        ("num", Pipeline(pasos_num), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ], verbose_feature_names_out=False)


class PromedioMLP:
    # Promedia las probabilidades de varias redes entrenadas con semillas distintas.
    def __init__(self, modelos):
        self.modelos = modelos

    def predict_proba(self, X):
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.modelos], axis=0)
        return np.c_[1 - p, p]


def predecir_eventos(bundle, X):
    # Devuelve probabilidad de TP y decisión (opera / no opera) de cada modelo para cada fila de X.
    # X debe contener las columnas bundle["features_num"] + bundle["features_cat"].
    X = X[list(bundle["features_num"]) + list(bundle["features_cat"])]
    salida = {}
    for nombre, m in bundle["modelos"].items():
        entrada = bundle["preprocesadores"][m["entrada"]].transform(X)
        p = m["obj"].predict_proba(entrada)[:, 1]
        salida["prob_" + nombre] = p
        salida["opera_" + nombre] = p >= m["umbral"]
    return pd.DataFrame(salida, index=X.index)
