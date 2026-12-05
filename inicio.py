import streamlit as st

st.title("ML Turismo Oxapampa")
st.write("Selecciona uno de los modelos en el menú lateral.")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Modelo de clasificación")
    st.write("Predice si una reserva podría cancelarse.")

with col2:
    st.subheader("Modelo de regresión")
    st.write("Estima la afluencia semanal de turistas.")
