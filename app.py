import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import os

# Set page configuration
st.set_page_config(
    page_title="Face Mask Detector",
    page_icon="😷",
    layout="centered"
)

# Custom CSS for rich aesthetics
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .result-card {
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        transition: transform 0.3s ease;
    }
    .result-card:hover {
        transform: translateY(-5px);
    }
    .face-covered {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        border: 2px solid #00c6ff;
    }
    .face-clear {
        background: linear-gradient(135deg, #1e3c2f 0%, #2e5c4a 100%);
        border: 2px solid #4CAF50;
    }
    .result-title {
        font-size: 28px;
        font-weight: 800;
        margin-bottom: 10px;
        color: white;
    }
    h1 {
        text-align: center;
        background: -webkit-linear-gradient(#4facfe, #00f2fe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Inter', sans-serif;
        font-size: 3em !important;
        margin-bottom: 0px !important;
    }
    p {
        text-align: center;
        font-size: 18px;
        color: #b2bec3;
        margin-bottom: 30px !important;
    }
    .stProgress > div > div > div > div {
        background-image: linear-gradient(to right, #4facfe, #00f2fe);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_keras_model(model_path, mtime):
    if not os.path.exists(model_path):
        return None
    return load_model(model_path)

def preprocess_image(image):
    img = np.array(image.convert('RGB'))
    img = cv2.resize(img, (100, 100))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def main():
    st.markdown("<h1>🔒 Face Visibility Detector</h1>", unsafe_allow_html=True)
    st.markdown("<p>Upload an image to detect if a person's face is covered or clear.</p>", unsafe_allow_html=True)
    
    model_path = 'model/mask_detector.h5'
    mtime = os.path.getmtime(model_path) if os.path.exists(model_path) else 0
    model = load_keras_model(model_path, mtime)
    
    if model is None:
        st.warning("⚠️ Model not found! Please ensure 'model/mask_detector.h5' exists. You may need to train the model first by running 'python train.py'.")
        return
        
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        
        # Display image
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.image(image, caption='Uploaded Image', use_container_width=True, clamp=True)
            
        with st.spinner("Analyzing image..."):
            processed_img = preprocess_image(image)
            prediction = model.predict(processed_img)[0][0]
            
            # Predict
            if prediction > 0.5:
                # Face Covered
                confidence = prediction * 100
                st.markdown(f"""
                <div class="result-card face-covered">
                    <div class="result-title">🔒 Face Covered</div>
                    <div style="color: white; font-size: 18px;">Confidence: {confidence:.2f}%</div>
                </div>
                """, unsafe_allow_html=True)
                st.progress(int(confidence))
            else:
                # Face Clear
                confidence = (1 - prediction) * 100
                st.markdown(f"""
                <div class="result-card face-clear">
                    <div class="result-title">🔓 Face Clear</div>
                    <div style="color: white; font-size: 18px;">Confidence: {confidence:.2f}%</div>
                </div>
                """, unsafe_allow_html=True)
                st.progress(int(confidence))

if __name__ == "__main__":
    main()
