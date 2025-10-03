import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import requests
import gdown
import os
from io import BytesIO
from fpdf import FPDF

# ------------------------
# 🔹 CONFIG
st.set_page_config(page_title="PulseAI - Emotion Detection", page_icon="🎨", layout="centered")

# ------------------------
# 🔹 TITLE
st.markdown("""
    <h1 style='text-align: center;'>🎨 PulseAI - Emotion Detection<br>from Children's Drawings</h1>
    <p style='text-align: center;'>Upload a child's drawing and let AI detect the emotional state behind it.</p>
""", unsafe_allow_html=True)

# ------------------------
# 🔹 LOAD MODEL FROM GOOGLE DRIVE
model_path = "emotion_classifier.h5"
if not os.path.exists(model_path):
    with st.spinner("Downloading model..."):
        gdown.download("https://drive.google.com/uc?id=1qPiZUGLxxCZqx1YmEId0FQQVbz4pZb7j", model_path, quiet=False)

model = tf.keras.models.load_model(model_path)

# ------------------------
# 🔹 CLASS NAMES
class_names = ['Angry', 'Fear', 'Happy', 'Sad']

# ------------------------
# 🔹 FILE UPLOADER
uploaded_file = st.file_uploader("Choose a drawing image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption='Uploaded Drawing', use_column_width=True)

    # Preprocess
    image_resized = image.resize((128, 128))
    image_array = np.array(image_resized) / 255.0
    image_array = np.expand_dims(image_array, axis=0)  # Shape: (1, 128, 128, 3)

    # Predict
    predictions = model.predict(image_array)[0]
    predicted_index = np.argmax(predictions)
    predicted_emotion = class_names[predicted_index]
    confidence = predictions[predicted_index] * 100

    # ------------------------
    # 🔹 SHOW PREDICTIONS WITH BARS
    st.markdown("""
    <h3>🔍 Emotion Prediction:</h3>
    """, unsafe_allow_html=True)

    for i, emotion in enumerate(class_names):
        st.write(f"**{emotion}:** {predictions[i]*100:.2f}%")
        st.progress(float(predictions[i]))

    st.success(f"🧠 Most likely emotion: **{predicted_emotion}**")

    # ------------------------
    # 🔹 PARENTAL GUIDANCE
    guidance = {
        "Happy": "Encourage them to express and share their happiness!",
        "Sad": "Let the child talk or draw about their sadness. Stay close and reassure them it’s okay to feel sad.",
        "Angry": "Help them name the feeling and find safe ways to express it like drawing or talking.",
        "Fear": "Create a safe environment, validate their fear, and gently explore its cause."
    }

    st.markdown("""
    <hr>
    <h3>📘 Guidance for Parents:</h3>
    <p style='font-size: 16px;'>""" + guidance[predicted_emotion] + "</p>", unsafe_allow_html=True)

    # ------------------------
    # 🔹 PDF REPORT
    if st.button("📄 Download PDF Report"):
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.cell(200, 10, txt="PulseAI - Emotion Analysis Report", ln=1, align='C')
        pdf.ln(10)
        pdf.cell(200, 10, txt=f"Most likely emotion: {predicted_emotion}", ln=2)
        pdf.cell(200, 10, txt=f"Confidence: {confidence:.2f}%", ln=3)
        pdf.ln(10)
        pdf.multi_cell(0, 10, txt=f"Guidance for Parents:\n{guidance[predicted_emotion]}")

        # Save to buffer
        buf = BytesIO()
        pdf.output(buf)
        buf.seek(0)

        st.download_button(
            label="📥 Download PDF Report",
            data=buf,
            file_name="pulseai_report.pdf",
            mime="application/pdf"
        )