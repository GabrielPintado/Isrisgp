import streamlit as st
import joblib
import numpy as np
import os

# Configuración de la página
st.set_page_config(page_title="Clasificador de Iris", page_icon="🌿")

st.title("🌿 Clasificación de Especies de Iris")
st.markdown("""
Esta aplicación utiliza modelos de Machine Learning para predecir la variedad de una flor Iris 
basándose en sus medidas morfológicas.
""")

# Función para cargar los modelos
@st.cache_resource
def load_model(model_name):
    # Construir la ruta relativa a la carpeta model1 en GitHub
    model_path = os.path.join("model1", model_name)
    return joblib.load(model_path)

# Selección de modelo en la barra lateral
st.sidebar.header("Configuración")
model_option = st.sidebar.selectbox(
    "Selecciona el modelo a utilizar:",
    ("logistic_regression_model.pkl", "lineal_regression_model.pkl")
)

# Cargar el modelo seleccionado
try:
    model = load_model(model_option)
    st.sidebar.success(f"Modelo {model_option} cargado correctamente.")
except Exception as e:
    st.sidebar.error(f"Error al cargar el modelo: {e}")

# Formulario de entrada de datos
st.subheader("Ingrese las medidas de la flor:")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, step=0.1, format="%.1f")
    sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, step=0.1, format="%.1f")

with col2:
    petal_length = st.number_input("Petal Length (cm)", min_value=0.0, step=0.1, format="%.1f")
    petal_width = st.number_input("Petal Width (cm)", min_value=0.0, step=0.1, format="%.1f")

# Botón de predicción
if st.button("Obtener Predicción"):
    # Organizar los datos para el modelo
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    
    # Realizar la predicción
    prediction = model.predict(input_data)
    
    # Mapeo de resultados (ajustar según cómo fue entrenado el modelo)
    # Si el modelo devuelve números, mapearlos a nombres:
    target_names = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
    
    # Si el modelo ya devuelve el string, usamos el valor directo
    res_final = target_names.get(prediction[0], prediction[0])

    st.success(f"La variedad predicha es: **{res_final}**")

    # Opcional: Mostrar probabilidades si el modelo lo permite
    if hasattr(model, "predict_proba") and "logistic" in model_option:
        st.write("### Probabilidades por clase:")
        probs = model.predict_proba(input_data)[0]
        for name, prob in zip(target_names.values(), probs):
            st.write(f"- **{name}**: {prob*100:.2f}%")
