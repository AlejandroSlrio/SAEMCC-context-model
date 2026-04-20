import os
import numpy as np
import pandas as pd
import tensorflow as tf
import librosa
import tensorflow_hub as hub

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

import matplotlib.pyplot as plt
import seaborn as sns
import umap
import json

# =========================================================
# CONFIG
# =========================================================
BASE_DIR = "PHASE43_DATASET"
OUT_DIR = "PHASE44_RESULTS"
os.makedirs(OUT_DIR, exist_ok=True)

# =========================================================
# LOAD DATA
# =========================================================
df = pd.read_csv(os.path.join(BASE_DIR, "dataset_balanced.csv"))

classes = sorted(df["class"].unique())
class_map = {c:i for i,c in enumerate(classes)}
df["y"] = df["class"].map(class_map)

print("Class map:", class_map)
print(df["class"].value_counts())

# =========================================================
# LOAD YAMNET
# =========================================================
model_yamnet = hub.load("https://tfhub.dev/google/yamnet/1")

X = []
y = []
clip_ids = []

print("\nExtracting MEAN embeddings...")

for _, row in df.iterrows():

    try:
        audio, _ = librosa.load(row["path"], sr=16000)

        scores, embeddings, spectrogram = model_yamnet(audio)

        emb_mean = tf.reduce_mean(embeddings, axis=0).numpy()

        X.append(emb_mean)
        y.append(row["y"])
        clip_ids.append(row["clip"])

    except:
        continue

X = np.array(X)
y = np.array(y)
clip_ids = np.array(clip_ids)

print("Embeddings shape:", X.shape)

# =========================================================
# SPLIT (STRATIFIED)
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train:", X_train.shape)
print("Test:", X_test.shape)

# =========================================================
# CLASS WEIGHTS
# =========================================================
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

class_weight = {i: w for i, w in enumerate(weights)}

# =========================================================
# MODEL
# =========================================================
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1024,)),

    tf.keras.layers.Dense(512, activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.2),

    tf.keras.layers.Dense(len(classes), activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(patience=3)
]

# =========================================================
# TRAIN
# =========================================================
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=40,
    batch_size=64,
    class_weight=class_weight,
    callbacks=callbacks
)

model.save(os.path.join(OUT_DIR, "model_final.keras"))

# =========================================================
# EVALUATE
# =========================================================
y_pred = np.argmax(model.predict(X_test), axis=1)

report = classification_report(y_test, y_pred, target_names=classes)
print("\n", report)

with open(os.path.join(OUT_DIR, "classification_report.txt"), "w") as f:
    f.write(report)

# =========================================================
# CONFUSION MATRIX (SVG)
# =========================================================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=classes, yticklabels=classes)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")

plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.svg"), format="svg")
plt.close()

# NORMALIZED
cm_norm = cm / cm.sum(axis=1, keepdims=True)

plt.figure(figsize=(6,5))
sns.heatmap(cm_norm, annot=True, fmt=".2f",
            xticklabels=classes, yticklabels=classes)
plt.title("Confusion Matrix (Normalized)")

plt.savefig(os.path.join(OUT_DIR, "confusion_matrix_norm.svg"), format="svg")
plt.close()

# =========================================================
# UMAP
# =========================================================
print("\nComputing UMAP...")

reducer = umap.UMAP(random_state=42)
X_umap = reducer.fit_transform(X)

plt.figure(figsize=(7,6))

for i, cls in enumerate(classes):
    idx = y == i
    plt.scatter(X_umap[idx,0], X_umap[idx,1], s=5, label=cls)

plt.legend()
plt.title("UMAP Projection (Mean embeddings)")

plt.savefig(os.path.join(OUT_DIR, "umap.svg"), format="svg")
plt.close()

print("UMAP saved")

# =========================================================
# SAVE EVERYTHING
# =========================================================
np.save(os.path.join(OUT_DIR, "X.npy"), X)
np.save(os.path.join(OUT_DIR, "y.npy"), y)

np.save(os.path.join(OUT_DIR, "X_train.npy"), X_train)
np.save(os.path.join(OUT_DIR, "X_test.npy"), X_test)
np.save(os.path.join(OUT_DIR, "y_train.npy"), y_train)
np.save(os.path.join(OUT_DIR, "y_test.npy"), y_test)

pd.DataFrame(history.history).to_csv(
    os.path.join(OUT_DIR, "training_history.csv"),
    index=False
)

config = {
    "embedding": "YAMNet",
    "mode": "mean pooling",
    "classes": classes,
    "embedding_dim": 1024,
    "sampling_rate": 16000,
    "test_size": 0.2,
    "random_seed": 42
}

with open(os.path.join(OUT_DIR, "config.json"), "w") as f:
    json.dump(config, f, indent=2)

print("\nPHASE44 DONE 🚀")