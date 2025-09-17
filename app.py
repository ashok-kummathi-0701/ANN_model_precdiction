import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from keras.models import load_model

from PIL import Image

# Load your trained model
model = load_model("ANN.h5")

# Define your class names (update with your actual labels)
class_names = ['top', 'trouser', 'pullover', 'dress', 'coat', 'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']  

st.title("Image Classification with ANN")
st.write("Upload an image, and the model will predict its class.")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open and display image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Convert to OpenCV format
    img_array = np.array(image)

    # Ensure image is 3 channels (convert RGBA to RGB if needed)
    if img_array.shape[-1] == 4:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)

    # Convert to grayscale
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)

    # Resize to 28x28
    resized_gray = cv2.resize(gray, (28, 28))

    # Normalize
    resized_gray_scale = resized_gray / 255.0

    # Expand dimensions for prediction
    sample = np.expand_dims(resized_gray_scale, axis=0)

    # If model expects 4D input (e.g., (1, 28, 28, 1)), expand dims again
    if len(model.input_shape) == 4 and model.input_shape[-1] == 1:
        sample = np.expand_dims(sample, axis=-1)

    # Predict
    prediction = model.predict(sample)
    predicted_class = int(np.argmax(prediction))

    # Debug output
    st.write(f"Predicted index: {predicted_class}")
    st.write(f"Number of class names: {len(class_names)}")

    st.subheader("Prediction Results")

    # Safely access class name
    if 0 <= predicted_class < len(class_names):
        st.write(f"**Predicted Class:** {class_names[predicted_class]}")
    else:
        st.error(f"Prediction index {predicted_class} is out of range for class_names list.")

    # Show prediction probabilities
    st.bar_chart(prediction[0])


    # Print the class name with the highest probability
    high_prob = np.max(prediction[0])
    high_class = class_names[np.argmax(prediction[0])]
    st.write(f"\n**Highest Probability Class:** {high_class} ({high_prob:.4f})")

