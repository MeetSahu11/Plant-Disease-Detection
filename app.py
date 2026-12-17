import json
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿")
st.title("🌿 Plant Disease Detection")
st.caption("By Meet Sahu — learning project, not expert farming advice.")
info = json.load(open("disease_info.json"))

@st.cache_resource
def load():
    import tensorflow as tf
    return tf.keras.models.load_model("plant_model.keras"), json.load(open("labels.json"))

f = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png"])
if f:
    img = Image.open(f).convert("RGB")
    st.image(img, width=350)
    try:
        model, labels = load()
    except Exception:
        st.warning("Model not found. First train in Colab (see README), then put plant_model.keras + labels.json in this folder.")
        st.stop()
    x = np.array(img.resize((224, 224)), dtype="float32")[None]  # raw 0-255, model rescales inside
    pred = model.predict(x, verbose=0)[0]
    top = np.argsort(pred)[::-1][:3]
    name = labels[top[0]]
    pretty = name.replace("___", " — ").replace("_", " ")
    st.success(f"Prediction: {pretty} ({pred[top[0]]*100:.1f}% confidence)")
    st.write("Top 3 guesses:")
    for i in top:
        st.write(f"- {labels[i].replace('___',' — ').replace('_',' ')}: {pred[i]*100:.1f}%")
    key = next((k for k in info if k in name.lower()), None)
    if key:
        st.info(info[key])
