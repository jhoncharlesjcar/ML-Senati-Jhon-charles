import streamlit as st

st.set_page_config(page_title="ML Turismo Oxapampa", layout="wide")

# Pagina principal: navegacion entre los formularios (igual que en clase)
pg = st.navigation([
    st.Page("inicio.py", title="Inicio", icon=""),
    st.Page("formClasificacion.py", title="Modelo Clasificación", icon=""),
    st.Page("formRegresion.py", title="Modelo Regresión", icon=""),
])

pg.run()
