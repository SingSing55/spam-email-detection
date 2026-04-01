"""
app.py — Flask web application for the Spam Email Classifier.
"""

import logging
import os

import joblib
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

import config
from utils import predict_email

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger(__name__)

# ── App setup ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# ── Model loading ──────────────────────────────────────────────────────────────
if not os.path.exists(config.MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found: {config.MODEL_PATH}\n"
        "Run hybrid_spam_classifier.py first to train and save the model."
    )

model_info = joblib.load(config.MODEL_PATH)
log.info("Model loaded: %s  (accuracy=%.4f)",
         model_info.get('model_name', 'unknown'),
         model_info.get('accuracy', 0))


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status':       'ok',
        'model_loaded': model_info is not None,
        'model_name':   model_info.get('model_name', 'unknown'),
        'accuracy':     round(model_info.get('accuracy', 0), 4),
    })


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(silent=True)
    if not data or not data.get('email', '').strip():
        return jsonify({'error': 'Please provide a non-empty email text.'}), 400

    email_text = data['email']

    try:
        result = predict_email(email_text, model_info)
        log.info("Prediction: %s (%.1f%%)  |  %s",
                 result['prediction'], result['confidence'], email_text[:60])
        return jsonify(result)
    except Exception as exc:
        log.exception("Prediction failed: %s", exc)
        return jsonify({'error': 'Internal error during prediction.'}), 500


@app.route('/test', methods=['GET'])
def test():
    return jsonify({'status': 'ok', 'message': 'Flask app is running.'})


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
