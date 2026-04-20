# ==========================================
# PHASE 42 - REVIEW PRIORITIZATION
# Prioritize review samples to reach target
# number of clips per class
# ==========================================

import os
import json
import shutil
import pandas as pd
from collections import Counter

# ==========================================
# CONFIG
# ==========================================
BASE_DIR = "PHASE41_SEMANTIC"
OUT_DIR = "PHASE42_REVIEW"

CLEAN_CSV = os.path.join(BASE_DIR, "dataset_clean.csv")
REVIEW_CSV = os.path.join(BASE_DIR, "dataset_review.csv")

TARGET_PER_CLASS = 500
EXPORT_WAVS = True
MAX_EXPORT_PER_CLASS = 400   # hard cap for exported review per class

CLASSES = ["alarms", "speech", "impulsive", "mechanical"]

os.makedirs(OUT_DIR, exist_ok=True)

# ==========================================
# LOAD
# ==========================================
df_clean = pd.read_csv(CLEAN_CSV)
df_review = pd.read_csv(REVIEW_CSV)

# Sanity
required_cols = {"clip", "class", "path", "score"}
missing_clean = required_cols - set(df_clean.columns)
missing_review = required_cols - set(df_review.columns)

if missing_clean:
    raise ValueError(f"Missing columns in clean CSV: {missing_clean}")
if missing_review:
    raise ValueError(f"Missing columns in review CSV: {missing_review}")

# ==========================================
# COUNTS
# ==========================================
clean_counts = df_clean["class"].value_counts().to_dict()
review_counts = df_review["class"].value_counts().to_dict()

for c in CLASSES:
    clean_counts.setdefault(c, 0)
    review_counts.setdefault(c, 0)

# how many more clips needed
needed = {}
for c in CLASSES:
    needed[c] = max(0, TARGET_PER_CLASS - clean_counts[c])

# ==========================================
# PRIORITIZE REVIEW SAMPLES
# We sort by semantic score descending
# (score=1 in review, but future-proof if scores vary)
# ==========================================
selected_review = []

for cls in CLASSES:
    sub = df_review[df_review["class"] == cls].copy()

    # higher semantic score first
    sub = sub.sort_values(by=["score", "clip"], ascending=[False, True])

    n_take = min(len(sub), needed[cls], MAX_EXPORT_PER_CLASS)
    selected = sub.head(n_take).copy()
    selected["priority_class"] = cls
    selected["priority_rank"] = range(1, len(selected) + 1)

    selected_review.append(selected)

if len(selected_review) > 0:
    df_selected = pd.concat(selected_review, ignore_index=True)
else:
    df_selected = pd.DataFrame(columns=list(df_review.columns) + ["priority_class", "priority_rank"])

# ==========================================
# SAVE PRIORITIZATION TABLES
# ==========================================
df_selected.to_csv(os.path.join(OUT_DIR, "review_priority.csv"), index=False)

summary = {
    "target_per_class": TARGET_PER_CLASS,
    "clean_counts": {k: int(v) for k, v in clean_counts.items()},
    "review_counts": {k: int(v) for k, v in review_counts.items()},
    "needed_from_review": {k: int(v) for k, v in needed.items()},
    "selected_for_manual_review": {
        c: int((df_selected["class"] == c).sum()) for c in CLASSES
    }
}

with open(os.path.join(OUT_DIR, "review_priority_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

# ==========================================
# EXPORT WAVS BY CLASS
# ==========================================
if EXPORT_WAVS:
    for cls in CLASSES:
        out_cls = os.path.join(OUT_DIR, "review_wavs", cls)
        os.makedirs(out_cls, exist_ok=True)

        sub = df_selected[df_selected["class"] == cls]

        for _, row in sub.iterrows():
            src = row["path"]
            if not os.path.exists(src):
                continue

            fname = f"{row['priority_rank']:03d}__{row['clip']}__score{row['score']}.wav"
            dst = os.path.join(out_cls, fname)

            try:
                shutil.copy2(src, dst)
            except Exception as e:
                print(f"Copy failed for {src}: {e}")

# ==========================================
# BUILD A TEMPLATE FOR ACCEPTED REVIEW
# user can later keep accepted files in folders,
# then we detect accepted ones automatically
# ==========================================
for cls in CLASSES:
    acc_cls = os.path.join(OUT_DIR, "accepted_review_wavs", cls)
    os.makedirs(acc_cls, exist_ok=True)

print("\n✅ PHASE42 completed")
print("Clean counts:", clean_counts)
print("Review counts:", review_counts)
print("Needed to reach target:", needed)
print("Selected for review:", summary["selected_for_manual_review"])
print(f"Saved to: {OUT_DIR}")