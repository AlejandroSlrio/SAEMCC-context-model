# ==========================================
# PHASE 41 - SEMANTIC DATASET CLEANING (STRICT)
# ==========================================

import os
import json
import shutil
import pandas as pd
from tqdm import tqdm

# ==========================================
# CONFIG
# ==========================================
BASE_DIR = "PHASE41_SEMANTIC"
os.makedirs(BASE_DIR, exist_ok=True)

CSV_DEV = r"FSD50k\fsd50k\FSD50K.metadata\collection\collection_dev.csv"
JSON_INFO = r"FSD50k\fsd50k\FSD50K.metadata\dev_clips_info_FSD50K.json"

WAV_DIR = r"FSD50k\fsd50k\FSD50K.dev_audio_16k"

# ==========================================
# STRICT CLASS DEFINITIONS
# ==========================================

WHITELIST = {
    "alarms": ["alarm", "beep", "bell", "siren", "chime"],
    "speech": ["speech", "voice", "talk", "conversation"],
    "impulsive": ["knock", "door", "slam", "tap", "bang", "crash"],
    "mechanical": ["engine", "fan", "drill", "machine", "motor"]
}

BLACKLIST = [
    "fart","burp","breath","cough",
    "dog","cat","bird","animal",
    "music","instrument","singing",
    "crowd","cheer","applause","laughter",
    "rain","water","wind","nature",
    "ambient","background","noise"
]

CLASSES = ["alarms","speech","impulsive","mechanical"]

# ==========================================
# LOAD DATA
# ==========================================
print("Loading metadata...")

df = pd.read_csv(CSV_DEV)

# 🔥 FIX fname inconsistency
df["fname"] = df["fname"].astype(str)

with open(JSON_INFO, "r", encoding="utf-8") as f:
    info = json.load(f)

# ==========================================
# HANDLE JSON STRUCTURE
# ==========================================
if isinstance(info, list):
    info_map = {
        str(x["fname"]).replace(".wav","").replace(".0",""): x
        for x in info if "fname" in x
    }

elif isinstance(info, dict):
    info_map = {}
    for key, val in info.items():
        fname = str(val.get("fname", key))
        clip_id = fname.replace(".wav","").replace(".0","")
        info_map[clip_id] = val

else:
    raise ValueError("Unknown JSON structure")

# ==========================================
# HELPERS
# ==========================================

def semantic_score(text, cls):
    text = text.lower()
    
    w_hits = sum(1 for w in WHITELIST[cls] if w in text)
    b_hits = sum(1 for b in BLACKLIST if b in text)
    
    return w_hits - b_hits, w_hits, b_hits


def assign_class(label_str):
    label_str = str(label_str).lower()
    
    for cls, words in WHITELIST.items():
        for w in words:
            if w in label_str:
                return cls
    return None

# ==========================================
# PROCESS
# ==========================================
print("Processing dataset...")

clean = []
review = []
dropped = []

for _, row in tqdm(df.iterrows(), total=len(df)):
    
    # 🔥 FIX robust clip_id
    clip = str(row["fname"]).replace(".wav","").replace(".0","")
    
    if clip not in info_map:
        continue
    
    meta = info_map[clip]
    
    text = (
        str(meta.get("title","")) + " " +
        str(meta.get("description","")) + " " +
        " ".join(meta.get("tags",[]))
    )
    
    cls = assign_class(row["labels"])
    if cls is None:
        continue
    
    score, w_hits, b_hits = semantic_score(text, cls)
    
    wav_path = os.path.join(WAV_DIR, clip + ".wav")
    if not os.path.exists(wav_path):
        continue
    
    record = {
        "clip": clip,
        "class": cls,
        "score": int(score),
        "w_hits": int(w_hits),
        "b_hits": int(b_hits),
        "path": wav_path
    }
    
    if score >= 2:
        clean.append(record)
    elif score == 1:
        review.append(record)
    else:
        dropped.append(record)

# ==========================================
# SAVE CSVs
# ==========================================

print("Saving CSVs...")

pd.DataFrame(clean).to_csv(os.path.join(BASE_DIR,"dataset_clean.csv"), index=False)
pd.DataFrame(review).to_csv(os.path.join(BASE_DIR,"dataset_review.csv"), index=False)
pd.DataFrame(dropped).to_csv(os.path.join(BASE_DIR,"dataset_dropped.csv"), index=False)

# ==========================================
# EXPORT REVIEW WAVS
# ==========================================

print("Exporting review samples...")

for r in review:
    folder = os.path.join(BASE_DIR,"review_wavs", r["class"])
    os.makedirs(folder, exist_ok=True)
    
    dst = os.path.join(folder, f"{r['clip']}_score{r['score']}.wav")
    
    try:
        shutil.copy2(r["path"], dst)
    except Exception as e:
        print("Copy error:", e)

# ==========================================
# REPORT
# ==========================================

summary = {
    "clean": int(len(clean)),
    "review": int(len(review)),
    "dropped": int(len(dropped))
}

with open(os.path.join(BASE_DIR,"semantic_report.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\nDONE")
print(summary)

