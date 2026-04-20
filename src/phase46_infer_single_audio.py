# ==========================================
# PHASE46_INFER_SINGLE_AUDIO.py
# Single-file inference using YAMNet + TFLite classifier
# ==========================================

import os
import json
import numpy as np
import librosa
import tensorflow as tf
import tensorflow_hub as hub

# ==========================================
# CONFIG
# ==========================================
AUDIO_PATH = r"D:\Python\SAEM_CC_model\FSD50k\fsd50k\FSD50K.eval_audio_16k\331907.wav"   # cambia por tu archivo
TFLITE_MODEL_PATH = r"PHASE45_TFLITE\model_final.tflite"
CONFIG_PATH = r"PHASE44_RESULTS\config.json"

# ==========================================
# LOAD CLASS MAP
# ==========================================
with open(CONFIG_PATH, "r") as f:
    config = json.load(f)

classes = config["classes"]

# ==========================================
# LOAD YAMNET
# ==========================================
print("Loading YAMNet...")
yamnet = hub.load("https://tfhub.dev/google/yamnet/1")

# ==========================================
# LOAD TFLITE MODEL
# ==========================================
print("Loading TFLite classifier...")
interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# ==========================================
# LOAD AUDIO
# ==========================================
print("Loading audio...")
audio, sr = librosa.load(AUDIO_PATH, sr=16000, mono=True)

# ==========================================
# YAMNET EMBEDDINGS
# ==========================================
print("Running YAMNet...")
scores, embeddings, spectrogram = yamnet(audio)

embedding_mean = tf.reduce_mean(embeddings, axis=0).numpy().astype(np.float32)
embedding_mean = np.expand_dims(embedding_mean, axis=0)

# ==========================================
# CLASSIFIER INFERENCE
# ==========================================
interpreter.set_tensor(input_details[0]["index"], embedding_mean)
interpreter.invoke()

probs = interpreter.get_tensor(output_details[0]["index"])[0]
pred_idx = int(np.argmax(probs))
pred_class = classes[pred_idx]
pred_conf = float(probs[pred_idx])

# ==========================================
# PRINT RESULTS
# ==========================================
print("\n=== INFERENCE RESULT ===")
print("Predicted class:", pred_class)
print("Confidence:", round(pred_conf, 4))

print("\nClass probabilities:")
for cls, p in zip(classes, probs):
    print(f"{cls:12s}: {p:.4f}")

print("\nPHASE46 DONE 🚀")