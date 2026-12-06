import os
import json
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model # type: ignore
from tensorflow.keras.preprocessing import image # type: ignore
from werkzeug.utils import secure_filename

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

CONFIDENCE_THRESHOLD = 70.0  # Flag anything below 70% as inconclusive

model = load_model('models/best_vitamin_model.h5')

# Automatically load class labels saved during training
if os.path.exists('models/class_indices.json'):
    with open('models/class_indices.json', 'r') as f:
        idx_to_class = {int(k): v for k, v in json.load(f).items()}
    CLASS_NAMES = [idx_to_class[i] for i in range(len(idx_to_class))]
else:
    CLASS_NAMES = ['Healthy', 'Vitamin_A', 'Vitamin_B12', 'Vitamin_C', 'Vitamin_D']

NUTRITION_TIPS = {
    'Healthy': 'No strong visual deficiency markers detected. Continue maintaining a balanced, nutrient-rich diet.',
    'Vitamin_A': 'Common dietary sources: carrots, sweet potatoes, spinach, kale, eggs, and dairy products.',
    'Vitamin_B12': 'Common dietary sources: eggs, milk, yogurt, fish, poultry, and B12-fortified cereals.',
    'Vitamin_C': 'Common dietary sources: oranges, lemons, bell peppers, strawberries, guava, and broccoli.',
    'Vitamin_D': 'Common dietary sources: safe morning sunlight exposure, fatty fish, egg yolks, and fortified milk.'
}

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    # Match exact MobileNetV2 preprocessing used in train_model.py
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)[0]
    idx = int(np.argmax(predictions))
    confidence = round(float(predictions[idx]) * 100, 2)
    top_label = CLASS_NAMES[idx]

    # Build sorted probability list for all classes
    all_probs = sorted(
        [{'label': CLASS_NAMES[i].replace('_', ' '), 'prob': round(float(predictions[i]) * 100, 2)}
         for i in range(len(CLASS_NAMES))],
        key=lambda x: x['prob'],
        reverse=True
    )

    is_low_confidence = confidence < CONFIDENCE_THRESHOLD
    if is_low_confidence:
        display_label = f"Inconclusive (Top Lean: {top_label.replace('_', ' ')})"
        tip = (
            "Model confidence is below 70%. Early-stage deficiencies or refractive eyesight issues "
            "often show no visible surface signs. Try uploading a sharper, well-lit close-up or consult a doctor."
        )
    else:
        display_label = top_label.replace('_', ' ')
        tip = NUTRITION_TIPS.get(top_label, '')

    return display_label, confidence, tip, all_probs, is_low_confidence

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files.get('file')
        if file and file.filename != '':
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            label, confidence, tip, all_probs, is_low_confidence = predict_image(filepath)
            return render_template(
                'index.html',
                image_path=filepath,
                label=label,
                confidence=confidence,
                tip=tip,
                all_probs=all_probs,
                is_low_confidence=is_low_confidence
            )
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
