# SAEM-CC Context Classification Model

This repository contains the full pipeline for the development of the **context classification module** of the Smart Acoustic Environment Monitor for Clinical Contexts (SAEM-CC).

The model classifies acoustic events into four clinically relevant categories:

- alarms
- speech
- impulsive
- mechanical

---

## 🧠 Methodology Overview

The dataset and model were developed through a structured multi-phase pipeline:

### PHASE41 – Semantic Cleaning
Strict filtering of FSD50K-based samples using metadata and class constraints to ensure semantic purity.

### PHASE42 – Manual Review Prioritization
Identification of high-risk samples based on confusion patterns and confidence scores.

### PHASE43 – Balanced Dataset Construction
Final dataset balancing using controlled data augmentation.

### PHASE44 – Model Training
- Feature extraction: YAMNet embeddings
- Aggregation: mean pooling (clip-level)
- Classifier: dense neural network
- Output: 4-class softmax

### PHASE45 – Deployment Model
Conversion to TensorFlow Lite for edge deployment (Raspberry Pi).

### PHASE46 – Inference
Single-audio inference pipeline using trained model.

---

## 📊 Results

Final model performance:

- Accuracy: ~93%
- Macro F1-score: ~0.93

Key observations:
- Strong separation between speech and alarms
- Residual confusion between impulsive and mechanical sounds

---

## 📁 Repository Structure

- `src/` → all scripts
- `data/` → curated dataset metadata
- `results/` → figures and trained model
- `deploy/` → TFLite model

---

## 🚀 Usage

### Install dependencies

```bash
pip install -r requirements.txt
