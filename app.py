# -*- coding: utf-8 -*-
"""
Created on Sun Jan  4 13:24:47 2026

@author: cmunozo
"""

import io
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Predicción desde Excel", layout="centered")

st.title("Predicciones con modelo scikit-learn (.joblib)")
st.write("Sube un archivo Excel (.xlsx). La app generará predicciones por registro y te devolverá un Excel descargable.")

MODEL_PATH = "best_model.joblib"

@st.cache_resource
def load_model(path: str):
    return joblib.load(path)

model = load_model(MODEL_PATH)

uploaded = st.file_uploader("Cargar Excel", type=["xlsx"])

def ensure_features(df: pd.DataFrame, model_obj):
    """
    Intenta alinear columnas del Excel con las features esperadas.
    - Si el pipeline/modelo trae feature_names_in_, usa eso.
    - Si no, deja el DF tal cual (asumiendo que ya viene correcto).
    """
    if hasattr(model_obj, "feature_names_in_"):
        expected = list(model_obj.feature_names_in_)
        missing = [c for c in expected if c not in df.columns]
        extra = [c for c in df.columns if c not in expected]
        return expected, missing, extra, df[expected]
    return None, [], [], df

if uploaded is not None:
    try:
        df = pd.read_excel(uploaded)
    except Exception as e:
        st.error(f"No pude leer el Excel. Detalle: {e}")
        st.stop()

    st.subheader("Vista previa del archivo")
    st.dataframe(df.head(20), use_container_width=True)

    expected, missing, extra, X = ensure_features(df, model)

    if expected is not None:
        st.caption(f"El modelo declara {len(expected)} variables esperadas.")
        if missing:
            st.error(f"Faltan columnas requeridas por el modelo: {missing}")
            st.stop()
        if extra:
            st.warning(f"Columnas extra en el Excel (se ignorarán): {extra}")

    # Botón para evitar correr en cada cambio de UI
    if st.button("Generar predicciones"):
        try:
            # Predicción principal
            y_pred = model.predict(X)

            out = df.copy()
            out["prediccion"] = y_pred

            # Si existe predict_proba, agrega probabilidad (clasificación)
            if hasattr(model, "predict_proba"):
                try:
                    proba = model.predict_proba(X)
                    # Si es binario, agregar prob de clase 1
                    if proba.shape[1] == 2:
                        out["prob_clase_1"] = proba[:, 1]
                    else:
                        # Multiclase: agrega la prob máxima
                        out["prob_max"] = proba.max(axis=1)
                except Exception:
                    pass

            st.success("Listo. Predicciones generadas.")
            st.subheader("Resultado (vista previa)")
            st.dataframe(out.head(20), use_container_width=True)

            # Exportar a Excel en memoria
            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                out.to_excel(writer, index=False, sheet_name="predicciones")

            st.download_button(
                label="Descargar Excel con predicciones",
                data=buffer.getvalue(),
                file_name="predicciones.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

        except Exception as e:
            st.error(f"Error ejecutando el modelo. Detalle: {e}")
            st.stop()
