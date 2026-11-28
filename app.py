import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

st.title("Eye Disease Detection")
st.write("Upload a clear retinal eye image to check for signs of diabetic retinopathy.")

model = load_model("model/dr_model.h5")

classes = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative DR']

uploaded_file = st.file_uploader("Choose an eye image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Detect Eye Disease"):
        img = image.convert('RGB')
        img = img.resize((28, 28))
        img_array = np.array(img) / 255.0
        img_array = img_array.reshape(1, 28, 28, 3)
        prediction = model.predict(img_array)
        predicted_class = classes[np.argmax(prediction)]
        confidence = np.max(prediction) * 100
        st.success(f"Prediction: {predicted_class}")
        st.write(f"Confidence: {confidence:.2f}%")

        st.set_page_config(
    page_title="Diabetic Eye Disease Detection",
    page_icon="👁️",
    layout="centered"
)

st.title("👁️ Diabetic Eye Disease Detection")

st.subheader("AI-Based Retinal Image Analysis")

st.write(
    "Upload a retinal eye image to get an AI-based prediction."
)

st.info("This project is for educational purposes only.")

st.subheader("About Our Project")

st.write("""
This project uses Artificial Intelligence
and Machine Learning to analyse retinal images
and predict diabetic retinopathy categories.

It is designed as an educational project
to demonstrate AI-based image classification.
""")

st.warning(
    "This prediction is not a medical diagnosis. "
    "Please consult an eye specialist for medical advice."
)

st.subheader("Key Features")

st.markdown("""
- Upload retinal eye images.
- Analyse images using an AI model.
- Predict diabetic retinopathy categories.
- Display prediction confidence.
- Provide quick results.
""")

st.set_page_config(
    page_title="Diabetic Eye Detection",
    page_icon="👁️",
    layout="centered"
)

st.markdown("""
<style>
.stApp {
    background-color: #f0f8ff;
}

h1 {
    color: #123b56;
    text-align: center;
}

h2, h3 {
    color: #1c5675;
}

.stButton>button {
    background-color: #0077b6;
    color: white;
    border-radius: 10px;
    height: 50px;p
    width: 100%;
}
</style>
""", unsafe_allow_html=True)