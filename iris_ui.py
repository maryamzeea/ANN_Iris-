import numpy as np
import pandas as pd
import joblib
import streamlit as st
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Iris Classifier", layout="centered")
st.title("Iris Species Classifier")


@st.cache_resource
def load_files():
    model = load_model("iris_model.keras")
    scaler = joblib.load("scaler.pkl")
    encoder = joblib.load("encoder.pkl")
    return model, scaler, encoder


try:
    model, scaler, encoder = load_files()
except Exception as e:
    st.error("Model files nahi mili. Pehle notebook mein model, scaler aur encoder save karein.")
    st.exception(e)
    st.stop()

features = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]

st.subheader("Flower ki measurements dalein")
c1, c2 = st.columns(2)
sl = c1.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1)
sw = c2.slider("Sepal Width (cm)", 2.0, 4.5, 3.0, 0.1)
pl = c1.slider("Petal Length (cm)", 1.0, 7.0, 4.3, 0.1)
pw = c2.slider("Petal Width (cm)", 0.1, 2.5, 1.3, 0.1)

if st.button("Predict"):
    x = pd.DataFrame([[sl, sw, pl, pw]], columns=features)
    x_scaled = scaler.transform(x)
    probs = model.predict(x_scaled, verbose=0)[0]
    pred = encoder.classes_[np.argmax(probs)]

    st.success(f"Predicted species: {pred}")
    st.bar_chart(pd.Series(probs, index=encoder.classes_))
