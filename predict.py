import sys
import cv2
import numpy as np
from tensorflow.keras.models import load_model

def predict_image(model_path, image_path):
    # Load model
    try:
        model = load_model(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return
        
    # Preprocess image
    try:
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Unable to load image at {image_path}")
            return
            
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (100, 100))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
    except Exception as e:
        print(f"Error processing image: {e}")
        return
        
    # Predict
    prediction = model.predict(img_array)[0][0]
    
    # 0 -> Face Clear, 1 -> Face Covered
    if prediction > 0.5:
        confidence = prediction * 100
        print(f"Face Covered \u2705 (Confidence: {confidence:.2f}%)")
    else:
        confidence = (1 - prediction) * 100
        print(f"Face Clear \u2705 (Confidence: {confidence:.2f}%)")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
        sys.exit(1)
        
    img_path = sys.argv[1]
    model_path = 'model/mask_detector.h5'
    predict_image(model_path, img_path)
