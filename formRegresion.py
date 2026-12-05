import streamlit as st
from joblib import load
import pandas as pd

# Cargar los modelos de regresion (se guardan en memoria con cache)
@st.cache_resource
def cargar_modelos():
    return {
        "Linear Regression": load("Modelos/Linear Regression.joblib"),
        "Decision Tree Regressor": load("Modelos/Decision Tree Regressor.joblib"),
        "Random Forest Regressor": load("Modelos/Random Forest Regressor.joblib")
    }

modelos = cargar_modelos()
mejor_modelo = "Linear Regression"

st.title("Predicción de la afluencia semanal de turistas")
st.write("Ingresa el destino y las condiciones de la semana y presiona **Predecir** para estimar cuántos turistas llegarían.")

# Formulario
nombre_u = st.text_input("Nombre de la agencia o analista", "", key="nombre")

col1, col2, col3 = st.columns(3)

meses = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio",
         "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"]

with col1:
    destino = st.selectbox("Destino", ["Oxapampa ciudad", "Villa Rica", "Pozuzo"], key="destino")
    anio = st.number_input("Año", min_value=2023, max_value=2026, value=2025, key="anio")
    mes = st.selectbox("Mes (inicio de la semana)", meses, index=6, key="mes")

with col2:
    nivel = st.selectbox("Nivel de temporada", ["Baja", "Media", "Alta"], index=2, key="nivel")
    feriado = st.selectbox("Feriado / evento en la semana",
                           ["Ninguno", "Fiestas Patrias", "Semana Santa", "Selvámonos", "Navidad", "Año Nuevo"],
                           key="feriado")
    clima = st.selectbox("Clima predominante de la semana", ["Seco", "Llovizna", "Lluvia fuerte"], key="clima")

with col3:
    dias_lluvia = st.number_input("Días de lluvia fuerte en la semana (0 - 7)", min_value=0, max_value=7, value=0, key="dias_lluvia")

if mes in ["Diciembre", "Enero", "Febrero"]:
    estacion = "Verano"
elif mes in ["Marzo", "Abril", "Mayo"]:
    estacion = "Otoño"
elif mes in ["Junio", "Julio", "Agosto"]:
    estacion = "Invierno"
else:
    estacion = "Primavera"

lluvia = "Sí" if mes in ["Noviembre", "Diciembre", "Enero", "Febrero", "Marzo", "Abril"] else "No"

st.caption(f"Estación: **{estacion}**  |  Temporada de lluvia (nov-abr): **{lluvia}**")

resultados = []

if st.button("Predecir con los modelos", type="primary"):
    input_data = pd.DataFrame({
        "Año": [anio],
        "Mes": [mes],
        "Estación": [estacion],
        "Nivel de temporada": [nivel],
        "Feriado": [feriado],
        "Destino": [destino],
        "Temporada de lluvia": [lluvia],
        "Clima predominante": [clima],
        "Días de lluvia fuerte": [dias_lluvia]
    })

    st.subheader("Resultados de la prediccion")
    st.write(f"Estimado {nombre_u}, estos son los resultados de cada modelo de ML:")

    for nombreModelo, modelo in modelos.items():
        pred = modelo.predict(input_data)
        # Evitamos predicciones negativas (pueden salir en la regresión lineal)
        valor = max(0, float(pred[0]))
        resultados.append({
            "Modelo": nombreModelo,
            "Turistas llegados (semana)": f"{valor:.1f}",
            "Seleccionado": " Mejor modelo" if nombreModelo == mejor_modelo else ""
        })

    pred_mejor = max(0, float(modelos[mejor_modelo].predict(input_data)[0]))
    st.info(f"Según el {mejor_modelo}, la afluencia estimada es de {pred_mejor:.1f} turistas en la semana para {destino}.")

df_resultado = pd.DataFrame(resultados)

tabla_html = df_resultado.to_html(index=False, classes="styled_table")

css = """
<style>
    .styled_table{
        border-collapse: collapse;
        font-family: sans-serif;
        font-size: 16px
    }
    .styled_table th, .styled_table td{
        border: 1px solid #cccccc;
        padding: 8px 14px;
    }
    .styled_table th{
        background-color: #1f4e79;
        color: white;
    }
</style>
"""

if len(resultados) > 0:
    st.markdown(css+tabla_html, unsafe_allow_html=True)
