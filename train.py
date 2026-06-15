import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, RandomFlip, RandomRotation, RandomZoom

def load_data(data_dir):
    data = []
    labels = []
    
    covered_dirs = ['covered', 'eyecover', 'facepaint', 'fullmask', 'helmet', 'sunglasses', 'with_mask']
    clear_dirs = ['without_mask', 'no_eyewear', 'no_facewear', 'no_headwear']
    
    for category in os.listdir(data_dir):
        path = os.path.join(data_dir, category)
        if not os.path.isdir(path):
            continue
            
        if category in covered_dirs:
            label = 1
        elif category in clear_dirs:
            label = 0
        else:
            continue
        
        for img_name in os.listdir(path):
            try:
                img_path = os.path.join(path, img_name)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Convert to RGB
                img = cv2.resize(img, (100, 100))
                
                data.append(img)
                labels.append(label)
            except Exception as e:
                print(f"Error loading image {img_name}: {e}")
                
    data = np.array(data) / 255.0 # Normalize
    labels = np.array(labels)
    
    return data, labels

def build_model():
    model = Sequential([
        RandomFlip("horizontal", input_shape=(100, 100, 3)),
        RandomRotation(0.1),
        RandomZoom(0.1),
        
        Conv2D(32, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        
        Conv2D(256, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def plot_metrics(history):
    os.makedirs('model', exist_ok=True)
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='train_acc')
    plt.plot(history.history['val_accuracy'], label='val_acc')
    plt.title('Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.title('Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.savefig('model/training_metrics.png')
    plt.close()

if __name__ == "__main__":
    data_dir = 'dataset'
    print("Loading and preprocessing data...")
    X, y = load_data(data_dir)
    print(f"Loaded {len(X)} images.")
    
    if len(X) == 0:
        print("Error: No images loaded. Please check your dataset folder.")
        exit(1)
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Building model...")
    model = build_model()
    model.summary()
    
    print("Training model...")
    history = model.fit(X_train, y_train, epochs=15, batch_size=32, validation_data=(X_test, y_test))
    
    os.makedirs('model', exist_ok=True)
    print("Saving model...")
    model.save('model/mask_detector.h5')
    
    print("Plotting metrics...")
    plot_metrics(history)
    print("Training complete! Model and plot saved in 'model/' directory.")
