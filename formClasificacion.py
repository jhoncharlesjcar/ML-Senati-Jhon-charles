import streamlit as st
from joblib import load
import pandas as pd

# Cargar los modelos de clasificacion (se guardan en memoria con cache)
@st.cache_resource
def cargar_modelos():
    return {
        "Logistic Regression": load("Modelos/Logistic Regression.joblib"),
        "Decision Tree Classifier": load("Modelos/Decision Tree Classifier.joblib"),
        "Random Forest Classifier": load("Modelos/Random Forest Classifier.joblib")
    }

modelos = cargar_modelos()
mejor_modelo = "Logistic Regression"

st.title("Predicción de cancelación de visitas")
st.write("Ingresa los datos de la reserva y presiona **Predecir** para saber si la visita podría cancelarse.")

# Formulario
nombre_u = st.text_input("Nombre del cliente", "", key="nombre")

col1, col2, col3 = st.columns(3)

meses = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio",
         "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"]

with col1:
    destino = st.selectbox("Destino", ["Oxapampa ciudad", "Villa Rica", "Pozuzo"], key="destino")
    anio = st.number_input("Año", min_value=2023, max_value=2026, value=2025, key="anio")
    mes = st.selectbox("Mes de la visita", meses, key="mes")
    nivel = st.selectbox("Nivel de temporada", ["Baja", "Media", "Alta"], key="nivel")
    feriado = st.selectbox("Feriado / evento",
                           ["Ninguno", "Fiestas Patrias", "Semana Santa", "Selvámonos", "Navidad", "Año Nuevo"],
                           key="feriado")

with col2:
    tipo = st.selectbox("Tipo de turista", ["Nacional", "Extranjero"], key="tipo")
    procedencia = st.selectbox("Procedencia",
                               ["Lima", "Huancayo", "Cerro de Pasco", "Huánuco", "Otras regiones", "Extranjero"],
                               key="procedencia")
    grupo = st.number_input("Tamaño del grupo (1 - 8)", min_value=1, max_value=8, value=2, key="grupo")
    anticipacion = st.number_input("Días de anticipación (0 - 240)", min_value=0, max_value=240, value=30, key="anticipacion")
    canal = st.selectbox("Canal de reserva", ["WhatsApp", "Facebook", "Web", "Agencia"], key="canal")

with col3:
    precio = st.number_input("Precio del paquete (PEN)", min_value=50, max_value=400, value=80, key="precio")
    clima = st.selectbox("Clima del día de la visita", ["Seco", "Llovizna", "Lluvia fuerte"], key="clima")

# La estación y la temporada de lluvia salen del mes (selva central)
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
        "Tipo de turista": [tipo],
        "Procedencia": [procedencia],
        "Tamaño del grupo": [grupo],
        "Días de anticipación": [anticipacion],
        "Canal de reserva": [canal],
        "Precio del paquete (PEN)": [precio],
        "Temporada de lluvia": [lluvia],
        "Clima": [clima]
    })

    st.subheader("Resultados de la prediccion")
    st.write(f"Estimado {nombre_u}, estos son los resultados de cada modelo de ML:")

    for nombreModelo, modelo in modelos.items():
        pred = modelo.predict(input_data)
        prob = modelo.predict_proba(input_data)[0][list(modelo.classes_).index("Sí")]
        resultados.append({
            "Modelo": nombreModelo,
            "¿Cancelará?": f"{pred[0]}",
            "Probabilidad de cancelar": f"{prob*100:.1f} %",
            "Seleccionado": " Mejor modelo" if nombreModelo == mejor_modelo else ""
        })

    pred_mejor = modelos[mejor_modelo].predict(input_data)[0]
    if pred_mejor == "Sí":
        st.error(f"Según el {mejor_modelo}, la visita PROBABLEMENTE SE CANCELARÁ.")
    else:
        st.success(f"Según el {mejor_modelo}, la visita probablemente NO se cancelará.")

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
