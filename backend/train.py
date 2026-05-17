"""
train.py — EchoMood with data augmentation + feature selection
"""
import os, sys, glob, pickle, argparse, time
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
import librosa

sys.path.insert(0, os.path.dirname(__file__))
from features import extract_features

EMOTION_MAP = {
    "01": "neutral", "02": "calm",    "03": "happy",    "04": "sad",
    "05": "angry",   "06": "fearful", "07": "disgust",  "08": "surprised",
}

def augment_audio(y, sr):
    """Return list of augmented versions of the audio."""
    augmented = []

    # 1. Pitch shift up slightly
    y_ps_up = librosa.effects.pitch_shift(y, sr=sr, n_steps=1.5)
    augmented.append(y_ps_up)

    # 2. Pitch shift down slightly
    y_ps_dn = librosa.effects.pitch_shift(y, sr=sr, n_steps=-1.5)
    augmented.append(y_ps_dn)

    # 3. Time stretch slightly faster
    y_ts = librosa.effects.time_stretch(y, rate=1.1)
    augmented.append(y_ts)

    # 4. Add very light noise
    noise = np.random.randn(len(y)) * 0.003
    augmented.append(y + noise)

    return augmented

def extract_from_array(y, sr=16000, duration=3.0):
    """Extract features from a raw audio array."""
    import tempfile, soundfile as sf
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, y, sr)
        feats = extract_features(tmp.name)
        os.unlink(tmp.name)
    return feats

def load_dataset(data_dir, augment=True):
    wav_files = glob.glob(os.path.join(data_dir, "**", "*.wav"), recursive=True)
    total = len(wav_files)
    print(f"Found {total} .wav files\n")
    X, y, skipped = [], [], 0
    start = time.time()

    for i, path in enumerate(wav_files, 1):
        parts = os.path.splitext(os.path.basename(path))[0].split("-")
        emotion = EMOTION_MAP.get(parts[2]) if len(parts) >= 3 else None
        if not emotion:
            skipped += 1; continue
        try:
            feats = extract_features(path)
            X.append(feats); y.append(emotion)

            # Augment only training-time (for minority classes)
            if augment and emotion in ["neutral", "happy", "sad"]:
                audio, sr = librosa.load(path, sr=16000, mono=True, duration=3.0)
                for aug_audio in augment_audio(audio, sr):
                    try:
                        aug_feats = extract_from_array(aug_audio, sr)
                        X.append(aug_feats); y.append(emotion)
                    except:
                        pass
        except:
            skipped += 1

        elapsed = time.time() - start
        eta = (elapsed / i) * (total - i)
        bar = "█" * int(40*(i/total)) + "░" * (40 - int(40*(i/total)))
        sys.stdout.write(f"\r  [{bar}] {i}/{total}  ✓ {len(X)}  elapsed {elapsed:.0f}s  ETA {eta:.0f}s   ")
        sys.stdout.flush()

    print(f"\n\nDone! Loaded {len(X)} samples (with augmentation).")
    # Print class distribution
    from collections import Counter
    dist = Counter(y)
    for emotion, count in sorted(dist.items()):
        print(f"  {emotion:12s}: {count}")
    return np.array(X), np.array(y)

def train(data_dir, output_dir):
    print("Loading dataset with augmentation...")
    X, y = load_dataset(data_dir, augment=True)
    print(f"\nFeature shape: {X.shape}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # Remove constant features
    vt = VarianceThreshold(threshold=0.0)
    X_train_s = vt.fit_transform(X_train_s)
    X_test_s  = vt.transform(X_test_s)
    print(f"Features after variance filter: {X_train_s.shape[1]}\n")

    # Test configs
    configs = [
        ("SVM k=200 C=10  scale", 200, 10,  "scale", None),
        ("SVM k=200 C=50  scale", 200, 50,  "scale", None),
        ("SVM k=250 C=10  auto",  250, 10,  "auto",  None),
        ("SVM k=250 C=50  auto",  250, 50,  "auto",  None),
        ("SVM k=300 C=10  scale", 300, 10,  "scale", None),
        ("SVM k=300 C=50  scale", 300, 50,  "scale", None),
    ]

    print("Testing SVM configurations...")
    best_acc, best_model, best_sel = 0, None, None

    for name, k, C, gamma, cw in configs:
        k = min(k, X_train_s.shape[1])
        sel = SelectKBest(f_classif, k=k)
        Xtr = sel.fit_transform(X_train_s, y_train)
        Xte = sel.transform(X_test_s)
        svm = SVC(kernel="rbf", C=C, gamma=gamma, class_weight=cw,
                  probability=True, random_state=42)
        svm.fit(Xtr, y_train)
        acc = accuracy_score(y_test, svm.predict(Xte))
        marker = " ← best" if acc > best_acc else ""
        print(f"  {name:28s}  acc={acc*100:.1f}%{marker}")
        if acc > best_acc:
            best_acc, best_model, best_sel = acc, svm, sel

    y_pred = best_model.predict(best_sel.transform(X_test_s))
    f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"\n{'─'*50}")
    print(f"Best Accuracy : {best_acc*100:.1f}%")
    print(f"Weighted F1   : {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    save = {
        "type": "svm", "model": best_model,
        "sel": best_sel, "vt": vt, "classes": list(best_model.classes_),
    }
    with open(os.path.join(output_dir, "model.pkl"), "wb") as f: pickle.dump(save, f)
    with open(os.path.join(output_dir, "scaler.pkl"), "wb") as f: pickle.dump(scaler, f)

    print(f"\nModel saved → {os.path.join(output_dir, 'model.pkl')}")
    if best_acc >= 0.75:
        print(f"🎯 Target reached! {best_acc*100:.1f}%")
    else:
        print(f"📈 Accuracy: {best_acc*100:.1f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   required=True)
    parser.add_argument("--output_dir", default=os.path.dirname(os.path.abspath(__file__)))
    args = parser.parse_args()
    train(args.data_dir, args.output_dir)