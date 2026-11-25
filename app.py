import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

st.title("Eye Disease Detection")
st.write("Upload an eye image to detect Diabetic Retinopathy")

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