
# tts_engine.py
from transformers import pipeline
import numpy as np
from typing import Optional, Tuple

# Lazy TTS so we only load it if the user actually clicks the button
_tts: Optional[pipeline] = None

def _get_tts():
    global _tts
    if _tts is None:
        _tts = pipeline(
            "text-to-speech",
            model="facebook/mms-tts-eng",
            device=-1,
        )
    return _tts

def text_to_speech(text: str, voice: str = "en_1") -> Tuple[np.ndarray, int]:
    if not text.strip():
        return (np.zeros(1, dtype=np.float32), 16000)
    tts = _get_tts()
    out = tts(text)
    audio = np.array(out["audio"], dtype=np.float32).flatten()
    sr = int(out["sampling_rate"])
    return audio, sr

def add_background_music(audio_array, music_path, sampling_rate):
    # Import here so Spaces without libsndfile don't crash on import
    try:
        import soundfile as sf  # type: ignore
    except Exception:
        # If soundfile/libsndfile not available, just return dry voice
        return audio_array

    import numpy as np
    import os

    if not os.path.exists(music_path):
        return audio_array

    music, music_sr = sf.read(music_path, dtype="float32", always_2d=False)
    if music_sr != sampling_rate:
        # Simple skip if SR mismatch (keep it robust & lightweight)
        return audio_array

    # Mix (pad/truncate to shortest)
    mlen = min(len(audio_array), len(music))
    mix = audio_array[:mlen] + (music[:mlen] * 0.2)
    # Avoid clipping
    mix = np.clip(mix, -1.0, 1.0)
    return mix