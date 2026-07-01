import streamlit as st
import joblib
import numpy as np

# --- Configuración de la página ---
st.set_page_config(
    page_title="Detector de Burnout Laboral",
    page_icon="🧠",
    layout="centered"
)

# --- Cargar modelo y scaler ---
@st.cache_resource
def cargar_modelo():
    modelo = joblib.load('modelo_burnout.pkl')
    scaler = joblib.load('scaler_burnout.pkl')
    return modelo, scaler

modelo, scaler = cargar_modelo()

# --- Header ---
st.title("🧠 Detector de Burnout Laboral")
st.markdown("Basado en un modelo de **Random Forest** entrenado con **22.750 empleados reales** — R² = 0.83")
st.divider()

# --- Formulario ---
st.subheader("Completá tu perfil")

col1, col2 = st.columns(2)

with col1:
    fatiga = st.slider(
        "Fatiga mental",
        min_value=0.0, max_value=10.0, value=5.0, step=0.1,
        help="0 = ninguna fatiga, 10 = agotamiento extremo"
    )
    recursos = st.slider(
        "Carga de recursos asignados",
        min_value=1.0, max_value=10.0, value=5.0, step=0.5,
        help="1 = poca carga, 10 = sobrecarga total"
    )
    designation = st.selectbox(
        "Nivel de cargo",
        options=[1, 2, 3, 4, 5],
        format_func=lambda x: {
            1: "Junior", 2: "Semi-senior", 3: "Senior",
            4: "Lead", 5: "Manager"
        }[x],
        index=1
    )

with col2:
    wfh = st.selectbox(
        "Modalidad de trabajo",
        options=[0, 1],
        format_func=lambda x: "Presencial" if x == 0 else "Híbrido / Remoto"
    )
    company = st.selectbox(
        "Tipo de empresa",
        options=[0, 1],
        format_func=lambda x: "Producto" if x == 0 else "Servicio"
    )
    gender = st.selectbox(
        "Género",
        options=[0, 1, 2],
        format_func=lambda x: {0: "Femenino", 1: "Masculino", 2: "Otro"}[x]
    )

st.divider()

# --- Predicción ---
if st.button("🔍 Calcular mi riesgo de burnout", use_container_width=True, type="primary"):

    entrada = np.array([[gender, company, wfh, designation, recursos, fatiga]])
    entrada_scaled = scaler.transform(entrada)
    burn_rate = modelo.predict(entrada_scaled)[0]
    burn_rate = round(float(np.clip(burn_rate, 0, 1)), 3)

    st.subheader("Resultado")

    # --- Gauge con progress bar ---
    if burn_rate < 0.33:
        nivel = "🟢 Riesgo BAJO"
        color = "success"
        recomendaciones = [
            "✅ Tus niveles de fatiga son manejables. Mantené rutinas de descanso activo.",
            "🌙 Asegurate de dormir entre 7 y 8 horas. El sueño es el principal regulador de fatiga mental.",
            "🏃 Incorporá actividad física regular — reduce el cortisol y mejora la concentración.",
        ]
    elif burn_rate < 0.66:
        nivel = "🟡 Riesgo MODERADO"
        color = "warning"
        recomendaciones = [
            "⚠️ Estás en zona de alerta. La fatiga acumulada puede escalar si no tomás medidas pronto.",
            "📵 Establecé límites claros de desconexión digital. Sin mails laborales después de las 20hs.",
            "💬 Conversá con tu manager sobre la carga actual — el soporte organizacional reduce el burnout.",
            "🧘 Practicá mindfulness o respiración consciente 10 minutos al día.",
        ]
    else:
        nivel = "🔴 Riesgo ALTO"
        color = "error"
        recomendaciones = [
            "🚨 Nivel crítico. La fatiga mental sostenida en este rango impacta directamente en tu salud.",
            "📅 Tomate días de descanso mental — son tan necesarios como los días médicos.",
            "🗣️ Consultá con un profesional de salud mental. El burnout severo requiere acompañamiento.",
            "📋 Revisá urgente la distribución de tareas con tu equipo o manager.",
            "🚶 Salí a caminar al aire libre al menos 30 minutos por día.",
        ]

    # Métrica principal
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Burn Rate", f"{burn_rate:.2f}", help="Escala de 0 a 1")
    col_b.metric("Nivel de riesgo", nivel.split(" ", 1)[1])
    col_c.metric("Modelo", "Random Forest")

    # Barra de progreso
    st.progress(burn_rate, text=f"{nivel} — {burn_rate:.0%} de burnout estimado")

    # Recomendaciones
    st.subheader("Recomendaciones personalizadas")
    for rec in recomendaciones:
        if color == "success":
            st.success(rec)
        elif color == "warning":
            st.warning(rec)
        else:
            st.error(rec)

    st.divider()
    st.caption("Modelo entrenado con Employee Burnout Analysis (Wipro) · Variables: Mental Fatigue Score, Resource Allocation, Designation, WFH, Company Type, Gender")