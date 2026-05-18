# ---------------------- app.py ----------------------
import streamlit as st
st.set_page_config(page_title="Smile Stalker", layout="centered")  # Must be first

import numpy as np
import joblib
from PIL import Image

# Load pre-trained logistic regression model and scaler
@st.cache_resource
def load_model():
    model = joblib.load("my_model.pkl")        # Your logistic regression model
    scaler = joblib.load("my_scaler.pkl")      # Your StandardScaler
    return model, scaler

model, scaler = load_model()

# Function to preprocess uploaded image
def preprocess_image(image):
    image = image.convert('L')                # Grayscale
    image = image.resize((64, 64))            # Resize
    image = np.array(image).flatten().reshape(1, -1)  # Flatten for logistic regression
    image = scaler.transform(image)           # Apply standard scaler
    return image

# Streamlit UI
st.title("Smile Stalker 😁 - Detect Smiles in Images")

uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    
    # Display uploaded image
    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(img, caption="Uploaded Image", use_column_width=True)
    
    # Preprocess and predict
    processed_img = preprocess_image(img)
    prediction_proba = model.predict_proba(processed_img)[0][1]  # Probability of smiling
    prediction = model.predict(processed_img)
    
    smile_score = int(prediction_proba * 100)
    
    with col2:
        st.write("### Smile Confidence")
        st.progress(smile_score)                  # Display probability as progress bar
        if prediction[0] == 1:
            st.success(f"😊 The person is smiling! (Confidence: {smile_score}%)")
        else:
            st.warning(f"😐 The person is not smiling. (Confidence: {smile_score}%)")
    
    # Extra info (optional)
    st.info("💡 Upload clear frontal face images for better accuracy.")
