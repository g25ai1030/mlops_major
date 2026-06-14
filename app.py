from flask import Flask, request, render_template, jsonify
import joblib
import numpy as np
from PIL import Image
import io
import os

app = Flask(__name__)

# Load model on startup
print("Loading model...")
model = joblib.load("savedmodel.pth")
print("Model loaded successfully!")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        # Process image
        img = Image.open(file.stream)
        img = img.convert('L')          # Convert to grayscale
        img = img.resize((64, 64))      # Resize to 64x64
        img_array = np.array(img).flatten()  # Flatten to 4096 numbers
        img_array = img_array / 255.0   # Normalize to 0-1

        # Reshape for prediction
        img_array = img_array.reshape(1, -1)

        # Predict
        prediction = model.predict(img_array)[0]
        probability = model.predict_proba(img_array)[0]
        confidence = float(np.max(probability) * 100)

        return jsonify({
            'prediction': int(prediction),
            'person': f'Person {int(prediction)}',
            'confidence': f'{confidence:.1f}%'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)