"""Local ONNX speaker gender detection using prithivMLmods/Common-Voice-Gender-Detection-ONNX."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

GENDER_REPO_ID = "prithivMLmods/Common-Voice-Gender-Detection-ONNX"
GENDER_ONNX_FILE = "onnx/model_quantized.onnx"
ID2LABEL = {0: "Female", 1: "Male"}

SAMPLE_RATE = 16_000
MIN_SAMPLES = 4_000      # 0.25s minimum for stable wav2vec2 CNN features
EXPAND_TARGET = 8_000    # 0.50s target window when expanding very short segments
MAX_SAMPLES = 160_000    # 10.0s cap per segment to bound CPU/RAM


def normalize_wav2vec2(audio: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-variance normalization matching Wav2Vec2FeatureExtractor."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr
    mean = np.float32(np.mean(arr))
    var = np.float32(np.var(arr))
    denom = np.sqrt(var + np.float32(1e-7), dtype=np.float32)
    return ((arr - mean) / denom).astype(np.float32, copy=False)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


class GenderDetector:
    """Thread-safe lazy loader and inference wrapper for the ONNX gender model."""

    def __init__(
        self,
        repo_id: str = GENDER_REPO_ID,
        filename: str = GENDER_ONNX_FILE,
    ) -> None:
        self.repo_id = repo_id
        self.filename = filename
        self._lock = threading.Lock()
        self._session: Any = None
        self._input_name: str = "input_values"

    def _ensure_session(self) -> Any:
        if self._session is not None:
            return self._session
        with self._lock:
            if self._session is not None:
                return self._session
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            model_path = hf_hub_download(repo_id=self.repo_id, filename=self.filename)
            available = ort.get_available_providers()
            providers = ["CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(model_path, sess_options=sess_opts, providers=providers)
            self._input_name = self._session.get_inputs()[0].name
            return self._session

    def preload(self) -> None:
        """Download (if needed) and initialize the ONNX InferenceSession."""
        self._ensure_session()

    def predict(self, audio_16k: np.ndarray) -> tuple[str, float] | None:
        """Predict ('Male' | 'Female', confidence) from 16kHz mono float32 audio."""
        if audio_16k is None or len(audio_16k) == 0:
            return None

        arr = np.asarray(audio_16k, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.reshape(-1)

        # Skip near-silent slices
        if float(np.max(np.abs(arr))) < 1e-4:
            return None

        if len(arr) > MAX_SAMPLES:
            # Take centered 10s window for long segments
            start = (len(arr) - MAX_SAMPLES) // 2
            arr = arr[start : start + MAX_SAMPLES]
        elif len(arr) < MIN_SAMPLES:
            arr = np.pad(arr, (0, MIN_SAMPLES - len(arr)), mode="constant")

        normed = normalize_wav2vec2(arr)[None, :]
        session = self._ensure_session()
        logits = session.run(None, {self._input_name: normed})[0][0]
        probs = _softmax(np.asarray(logits, dtype=np.float32))
        idx = int(np.argmax(probs))
        label = ID2LABEL.get(idx, "Male" if idx == 1 else "Female")
        return label, float(probs[idx])


_DEFAULT_DETECTOR = GenderDetector()


def get_gender_detector() -> GenderDetector:
    return _DEFAULT_DETECTOR


def tag_segments_with_gender(
    segments: list[dict[str, Any]],
    chunk_audio: np.ndarray,
    chunk_offset_sec: float,
    sr: int = SAMPLE_RATE,
    detector: GenderDetector | None = None,
) -> list[dict[str, Any]]:
    """Classify each segment's audio slice and prepend [Male]/[Female] to its text."""
    if not segments or chunk_audio is None or len(chunk_audio) == 0:
        return segments

    det = detector or _DEFAULT_DETECTOR
    total_samples = len(chunk_audio)

    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue

        s_idx = max(0, int(round((float(seg["start_sec"]) - chunk_offset_sec) * sr)))
        e_idx = min(total_samples, int(round((float(seg["end_sec"]) - chunk_offset_sec) * sr)))

        # Expand very short segments symmetrically within chunk_audio for reliable classification
        if e_idx - s_idx < EXPAND_TARGET:
            mid = (s_idx + e_idx) // 2
            half = EXPAND_TARGET // 2
            s_idx = max(0, mid - half)
            e_idx = min(total_samples, s_idx + EXPAND_TARGET)

        if e_idx <= s_idx:
            continue

        result = det.predict(chunk_audio[s_idx:e_idx])
        if result is None:
            continue

        label, _conf = result
        seg["gender"] = label
        if not (text.startswith("[Male]") or text.startswith("[Female]")):
            seg["text"] = f"[{label}] {text}"

    return segments
