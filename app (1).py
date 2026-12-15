import streamlit as st
import pandas as pd
import joblib

@st.cache_resource
def muat():
    model = joblib.load("model_rf_phishing.joblib")
    fitur = joblib.load("fitur_model.joblib")
    batas = joblib.load("batas_capping.joblib")
    return model, fitur, batas

model, fitur, batas = muat()

st.title("Deteksi Website Phishing")

nilai = {}
for f in fitur:
    nilai[f] = st.number_input(f, value=float(batas["min"][f]))

if st.button("Prediksi"):
    df = pd.DataFrame([nilai])[fitur]
    df = df.clip(lower=batas["min"], upper=batas["max"], axis=1)
    pred = model.predict(df)[0]
    proba = model.predict_proba(df)[0, 1]
    st.write("Hasil:", "Phishing" if pred == 1 else "Legitimate")
    st.write(f"Probabilitas phishing: {proba:.2%}")
