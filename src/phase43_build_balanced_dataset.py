import os
import random
import shutil
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from tqdm import tqdm
import json

# =========================================================
# CONFIG
# =========================================================
BASE_DIR = r"PHASE41_SEMANTIC"
OUT_DIR = "PHASE43_DATASET"

TARGET_PER_CLASS = 600
SR = 16000
SEED = 42

random.seed(SEED)
np.random.seed(SEED)

os.makedirs(OUT_DIR, exist_ok=True)

# =========================================================
# LOAD DATA
# =========================================================
df = pd.read_csv(os.path.join(BASE_DIR, "dataset_clean.csv"))

print("\nOriginal counts:")
print(df["class"].value_counts())

# =========================================================
# AUDIO UTILS
# =========================================================
def fix_length(y, target_len):
    """Pad or trim to fixed length"""
    if len(y) < target_len:
        pad = target_len - len(y)
        y = np.pad(y, (0, pad))
    else:
        y = y[:target_len]
    return y

def normalize_audio(y):
    """Prevent clipping"""
    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val
    return y

# =========================================================
# AUGMENTATION
# =========================================================
def augment_audio(y):
    choice = random.choice(["noise", "pitch", "stretch"])

    if choice == "noise":
        noise = np.random.randn(len(y)) * 0.003
        y = y + noise

    elif choice == "pitch":
        y = librosa.effects.pitch_shift(y=y, sr=SR, n_steps=random.uniform(-2, 2))

    elif choice == "stretch":
        rate = random.uniform(0.85, 1.15)
        y = librosa.effects.time_stretch(y=y, rate=rate)

    y = fix_length(y, SR)
    y = normalize_audio(y)

    return y

# =========================================================
# BUILD DATASET
# =========================================================
final_records = []

for cls in df["class"].unique():

    print(f"\nProcessing class: {cls}")

    class_df = df[df["class"] == cls].reset_index(drop=True)
    class_dir = os.path.join(OUT_DIR, cls)
    os.makedirs(class_dir, exist_ok=True)

    # ----------------------------
    # COPY ORIGINALS
    # ----------------------------
    for _, row in tqdm(class_df.iterrows(), total=len(class_df), desc="Copying"):

        src = row["path"]
        clip_str = str(row["clip"])

        dst = os.path.join(class_dir, f"{clip_str}.wav")

        try:
            shutil.copy2(src, dst)

            final_records.append({
                "clip": clip_str,
                "class": cls,
                "path": dst,
                "augmented": False
            })
        except:
            continue

    # ----------------------------
    # AUGMENT
    # ----------------------------
    n_current = len(class_df)

    if n_current >= TARGET_PER_CLASS:
        continue

    needed = TARGET_PER_CLASS - n_current
    print(f"Augmenting {needed} samples...")

    for i in tqdm(range(needed), desc="Augmenting"):

        base = class_df.sample(1).iloc[0]

        try:
            y, _ = librosa.load(base["path"], sr=SR)

            y_aug = augment_audio(y)

            clip_str = str(base["clip"])
            new_name = f"{clip_str}_aug_{i}.wav"
            dst = os.path.join(class_dir, new_name)

            sf.write(dst, y_aug, SR)

            final_records.append({
                "clip": f"{clip_str}_aug_{i}",
                "class": cls,
                "path": dst,
                "augmented": True
            })

        except Exception as e:
            print("Aug error:", str(e))
            continue

# =========================================================
# SAVE DATASET
# =========================================================
final_df = pd.DataFrame(final_records)

final_csv = os.path.join(OUT_DIR, "dataset_balanced.csv")
final_df.to_csv(final_csv, index=False)

print("\nFinal counts:")
print(final_df["class"].value_counts())

# =========================================================
# SUMMARY
# =========================================================
summary = {
    "target_per_class": TARGET_PER_CLASS,
    "final_counts": final_df["class"].value_counts().to_dict(),
    "total_samples": int(len(final_df)),
    "augmented_samples": int(final_df["augmented"].sum()),
    "original_samples": int((~final_df["augmented"]).sum())
}

with open(os.path.join(OUT_DIR, "augmentation_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\nSaved:", final_csv)
print("Summary saved")

print("\nPHASE 43 COMPLETED 🚀")