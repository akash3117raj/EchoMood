# EchoMood 〜 Speech Emotion Recognition

ML-powered emotion detection from speech audio using SVM + MFCC features.

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
Download the [RAVDESS dataset](https://zenodo.org/record/1188976) and run:
```bash
python backend/train.py --data_dir /path/to/RAVDESS
```
This saves `model.pkl` and `scaler.pkl` into `backend/`.

### 3. Start the Flask API
```bash
cd backend
python app.py
```
Server runs at `http://localhost:5000`

### 4. Open the frontend
Open `frontend/index.html` in your browser (or serve with any static server).

---

## Project Structure
```
EchoMood/
├── backend/
│   ├── app.py          Flask REST API
│   ├── features.py     Acoustic feature extraction
│   ├── train.py        Model training script
│   ├── model.pkl       (generated after training)
│   └── scaler.pkl      (generated after training)
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── data/               Place RAVDESS .wav files here
├── notebooks/          Exploration notebooks
└── requirements.txt
```

## API Endpoints

| Method | Endpoint   | Description                        |
|--------|------------|------------------------------------|
| GET    | `/health`  | Check server + model status        |
| POST   | `/predict` | Upload audio → emotion prediction  |

### POST `/predict`
- **Body**: `multipart/form-data`, field `audio` = audio file
- **Response**:
```json
{
  "emotion":    "happy",
  "emoji":      "😄",
  "confidence": 87.3,
  "top3": [
    {"emotion": "happy",   "score": 87.3},
    {"emotion": "neutral", "score": 8.1},
    {"emotion": "calm",    "score": 4.6}
  ]
}
```

## Features Extracted
- MFCC (40 coefficients) + Δ + ΔΔ
- Pitch (mean + std)
- Energy / RMS
- Zero Crossing Rate
- Spectral Centroid
- Spectral Rolloff

## Expected Accuracy
~70–85% on RAVDESS (8 emotion classes), dataset-dependent.
