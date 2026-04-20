# ==========================================
# PHASE45_CONVERT_TO_TFLITE.py
# Convert final Keras classifier to TFLite
# ==========================================

import os
import tensorflow as tf

MODEL_PATH = r"PHASE44_RESULTS\model_final.keras"
OUT_DIR = r"PHASE45_TFLITE"
TFLITE_PATH = os.path.join(OUT_DIR, "model_final.tflite")

os.makedirs(OUT_DIR, exist_ok=True)

print("Loading Keras model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Converting to TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Optional optimizations
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

with open(TFLITE_PATH, "wb") as f:
    f.write(tflite_model)

print("Saved:", TFLITE_PATH)
print("PHASE45 DONE 🚀")