import numpy as np
import librosa

def extract_features(audio_path: str, sr: int = 16000, duration: float = 3.0) -> np.ndarray:
    """
    Enhanced acoustic feature extraction for better emotion recognition.
    Covers spectral, prosodic, rhythm, and voice quality dimensions.
    """
    y, sr = librosa.load(audio_path, sr=sr, mono=True, duration=duration)

    # Trim silence
    y, _ = librosa.effects.trim(y, top_db=20)

    # Normalize
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))

    # Pad or trim to fixed length
    target_length = int(sr * duration)
    if len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)))
    else:
        y = y[:target_length]

    features = []

    def add(arr):
        a = np.atleast_1d(arr)
        features.append(float(np.mean(a)))
        features.append(float(np.std(a)))
        features.append(float(np.max(a)))
        features.append(float(np.min(a)))

    # ── 1. MFCC (40 coefficients) — mean + std only (keeps vector tight) ──
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    features.extend(np.mean(mfcc, axis=1).tolist())
    features.extend(np.std(mfcc, axis=1).tolist())

    # ── 2. Delta MFCC ────────────────────────────────────────────────────
    d_mfcc = librosa.feature.delta(mfcc)
    features.extend(np.mean(d_mfcc, axis=1).tolist())
    features.extend(np.std(d_mfcc, axis=1).tolist())

    # ── 3. Delta-Delta MFCC ──────────────────────────────────────────────
    d2_mfcc = librosa.feature.delta(mfcc, order=2)
    features.extend(np.mean(d2_mfcc, axis=1).tolist())
    features.extend(np.std(d2_mfcc, axis=1).tolist())

    # ── 4. Chroma (12 pitch classes) — captures tonal content ────────────
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=12)
    features.extend(np.mean(chroma, axis=1).tolist())
    features.extend(np.std(chroma, axis=1).tolist())

    # ── 5. Mel Spectrogram (28 bands) — perceptual energy distribution ───
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=28)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    features.extend(np.mean(mel_db, axis=1).tolist())
    features.extend(np.std(mel_db, axis=1).tolist())

    # ── 6. Pitch via YIN ─────────────────────────────────────────────────
    f0 = librosa.yin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
    f0_voiced = f0[f0 > 0] if np.any(f0 > 0) else np.array([0.0])
    features.append(float(np.mean(f0_voiced)))
    features.append(float(np.std(f0_voiced)))
    features.append(float(np.max(f0_voiced)))
    # Pitch range (high in excited/angry, low in sad/calm)
    features.append(float(np.max(f0_voiced) - np.min(f0_voiced)))
    # Voiced ratio (how much speech vs silence)
    features.append(float(np.sum(f0 > 0) / len(f0)))

    # ── 7. RMS Energy ────────────────────────────────────────────────────
    rms = librosa.feature.rms(y=y)[0]
    add(rms)

    # ── 8. Zero Crossing Rate ────────────────────────────────────────────
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    add(zcr)

    # ── 9. Spectral Centroid ─────────────────────────────────────────────
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    add(centroid)

    # ── 10. Spectral Rolloff ─────────────────────────────────────────────
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    add(rolloff)

    # ── 11. Spectral Bandwidth ───────────────────────────────────────────
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    add(bandwidth)

    # ── 12. Spectral Flatness (noise vs tonal) ───────────────────────────
    flatness = librosa.feature.spectral_flatness(y=y)[0]
    add(flatness)

    # ── 13. Spectral Contrast (6 bands) — distinguishes harmonics ────────
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
    features.extend(np.mean(contrast, axis=1).tolist())
    features.extend(np.std(contrast, axis=1).tolist())

    # ── 14. Tonnetz (tonal centroid features) ────────────────────────────
    tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
    features.extend(np.mean(tonnetz, axis=1).tolist())
    features.extend(np.std(tonnetz, axis=1).tolist())

    # ── 15. Speech rate proxy (RMS peaks per second) ─────────────────────
    rms_peaks = np.where(
        (rms[1:-1] > rms[:-2]) & (rms[1:-1] > rms[2:]) & (rms[1:-1] > 0.02)
    )[0]
    speech_rate = len(rms_peaks) / duration
    features.append(speech_rate)

    # ── 16. Energy dynamics (how much energy varies) ─────────────────────
    features.append(float(np.percentile(rms, 90) - np.percentile(rms, 10)))

    return np.array(features, dtype=np.float32)