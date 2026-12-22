# Esqueleto de la app Streamlit. Ejecutar:  streamlit run app_ejemplo.py
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from quantix_modelos import predecir_eventos

RAIZ = Path(__file__).resolve().parent
st.set_page_config(page_title="Quantix - Filtro de barridos XAU/USD", layout="wide")


@st.cache_resource
def cargar():
    bundle = joblib.load(RAIZ / "models" / "quantix_bundle.joblib")
    spec = json.load(open(RAIZ / "models" / "ACA1_app_spec.json", encoding="utf-8"))
    return bundle, spec


bundle, spec = cargar()
st.title("Quantix - Filtro de señales de barrido de liquidez (XAU/USD)")
st.warning(bundle["advertencia"])

modo = st.radio("Entrada", ["Manual", "Subir CSV"], horizontal=True)
if modo == "Manual":
    valores = {}
    cols = st.columns(3)
    for i, v in enumerate(spec["numericas"]):
        with cols[i % 3]:
            valores[v["nombre"]] = st.number_input(v["nombre"], value=float(v["mediana"]), help=v["descripcion"])
    for v in spec["categoricas"]:
        valores[v["nombre"]] = st.selectbox(v["nombre"], v["valores"], index=v["valores"].index(v["mas_frecuente"]), help=v["descripcion"])
    X = pd.DataFrame([valores])
else:
    archivo = st.file_uploader("CSV con las columnas del modelo", type="csv")
    X = pd.read_csv(archivo) if archivo else None

if X is not None and st.button("Evaluar"):
    sal = predecir_eventos(bundle, X)
    st.dataframe(sal.round(3), width="stretch")

st.subheader("Resultados en test (datos no vistos durante el entrenamiento)")
st.dataframe(pd.DataFrame(bundle["metricas_test"]), width="stretch")
