import os, pickle, tempfile, subprocess
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from features import extract_features

app = Flask(__name__)
CORS(app)

MODEL_PATH  = os.path.join(os.path.dirname(__file__), "model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "scaler.pkl")

model_data = None
scaler     = None

EMOTION_EMOJI = {
    "neutral":"😐","calm":"😌","happy":"😄","sad":"😢",
    "angry":"😠","fearful":"😨","disgust":"🤢","surprised":"😲",
}

def load_model():
    global model_data, scaler
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        with open(MODEL_PATH, "rb") as f:  model_data = pickle.load(f)
        with open(SCALER_PATH, "rb") as f: scaler = pickle.load(f)
        return True
    return False

def predict_emotion(feats_raw):
    feats_s = scaler.transform(feats_raw.reshape(1, -1))

    # New format
    if isinstance(model_data, dict):
        vt      = model_data.get("vt")
        sel     = model_data.get("sel")
        model   = model_data["model"]
        classes = model_data["classes"]
        if vt:  feats_s = vt.transform(feats_s)
        if sel: feats_s = sel.transform(feats_s)
        probas  = model.predict_proba(feats_s)[0]
        pred    = classes[int(np.argmax(probas))]
        return pred, probas, classes

    # Legacy plain SVM
    feats_s = scaler.transform(feats_raw.reshape(1, -1))
    pred    = model_data.predict(feats_s)[0]
    probas  = model_data.predict_proba(feats_s)[0]
    return pred, probas, list(model_data.classes_)

def convert_to_wav(input_path):
    wav_path = input_path + "_converted.wav"
    try:
        r = subprocess.run(
            ["ffmpeg","-y","-i",input_path,"-ar","16000","-ac","1",wav_path],
            capture_output=True, timeout=30
        )
        if r.returncode == 0 and os.path.exists(wav_path): return wav_path
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    try:
        from pydub import AudioSegment
        ext = os.path.splitext(input_path)[-1].lower().strip(".")
        audio = AudioSegment.from_file(input_path, format=ext or "webm")
        audio.set_frame_rate(16000).set_channels(1).export(wav_path, format="wav")
        if os.path.exists(wav_path): return wav_path
    except Exception:
        pass
    return input_path

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model_data is not None})

@app.route("/predict", methods=["POST"])
def predict():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400
    audio_file = request.files["audio"]
    suffix = os.path.splitext(audio_file.filename)[-1] or ".webm"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        audio_file.save(tmp.name); tmp_path = tmp.name

    converted_path = None
    try:
        feature_path = tmp_path
        if suffix.lower() not in [".wav", ".wave"]:
            converted_path = convert_to_wav(tmp_path)
            feature_path   = converted_path

        feats = extract_features(feature_path)
        if model_data is None:
            if not load_model():
                return jsonify({"error": "Model not trained yet."}), 503

        pred, probas, classes = predict_emotion(feats)
        confidence = float(np.max(probas)) * 100
        top_idx = np.argsort(probas)[::-1][:3]
        top3 = [{"emotion": classes[i], "score": round(float(probas[i])*100,1)} for i in top_idx]

        return jsonify({
            "emotion":    pred,
            "emoji":      EMOTION_EMOJI.get(pred, "❓"),
            "confidence": round(confidence, 1),
            "top3":       top3,
        })
    except Exception as e:
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500
    finally:
        try: os.unlink(tmp_path)
        except: pass
        if converted_path and converted_path != tmp_path:
            try: os.unlink(converted_path)
            except: pass

if __name__ == "__main__":
    load_model()
    app.run(debug=True, port=5000)
    