"""Chunked Demucs vocal and BGM isolation for long-form (1h+) media on low & high spec PCs."""

from __future__ import annotations

import subprocess
import threading
import wave
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from demucs import pretrained
from demucs.apply import apply_model

from .audio_pipeline import SAMPLE_RATE, list_media_files_in_dir

DEMUCS_SR = 44_100
DEMUCS_CHANNELS = 2
SUPPORTED_DEMUCS_MODELS = ("htdemucs", "htdemucs_ft", "mdx_extra_q")


class _DemucsCache:
    """Thread-safe single-model cache for Demucs to avoid RAM bloat."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple[str, str] | None = None
        self._model = None

    def get(self, model_name: str, device: str):
        name = model_name if model_name in SUPPORTED_DEMUCS_MODELS else "htdemucs"
        with self._lock:
            if self._key != (name, device) or self._model is None:
                self._model = pretrained.get_model(name)
                self._model.to(device)
                self._model.eval()
                self._key = (name, device)
            return self._model


_DEMUCS_CACHE = _DemucsCache()


def extract_stereo_44k_wav(
    source_path: Path,
    out_wav: Path,
    cancel_event: threading.Event | None = None,
) -> float:
    """Extract 44.1kHz stereo PCM WAV (supports single file or directory of sorted files)."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sources = list_media_files_in_dir(source_path) if source_path.is_dir() else [source_path]
    if not sources:
        raise FileNotFoundError(f"No media files found at {source_path}")

    with wave.open(str(out_wav), "wb") as wf_out:
        wf_out.setnchannels(DEMUCS_CHANNELS)
        wf_out.setsampwidth(2)
        wf_out.setframerate(DEMUCS_SR)

        for src in sources:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Cancelled during Demucs pre-extraction")
            cmd = [
                "ffmpeg",
                "-y",
                "-nostdin",
                "-i",
                str(src),
                "-vn",
                "-ac",
                str(DEMUCS_CHANNELS),
                "-ar",
                str(DEMUCS_SR),
                "-f",
                "s16le",
                "-loglevel",
                "error",
                "pipe:1",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                assert proc.stdout is not None
                frame_bytes = DEMUCS_CHANNELS * 2
                leftover = b""
                while True:
                    if cancel_event and cancel_event.is_set():
                        proc.terminate()
                        proc.wait(timeout=5)
                        raise InterruptedError("Cancelled during Demucs pre-extraction")
                    chunk = proc.stdout.read(262144)
                    if not chunk:
                        break
                    data = leftover + chunk
                    usable = (len(data) // frame_bytes) * frame_bytes
                    if usable > 0:
                        wf_out.writeframes(data[:usable])
                    leftover = data[usable:]
                rc = proc.wait()
                if rc != 0:
                    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                    raise RuntimeError(f"FFmpeg 44kHz extract failed on {src.name}: {err.strip()}")
            finally:
                if proc.poll() is None:
                    proc.kill()

    with wave.open(str(out_wav), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def convert_wav_to_16k_mono(in_wav: Path, out_16k_wav: Path) -> float:
    """Downmix isolated vocals WAV to 16kHz mono PCM for Whisper."""
    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-i",
        str(in_wav),
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        "-loglevel",
        "error",
        str(out_16k_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg vocals->16k conversion failed: {res.stderr.strip()}")
    with wave.open(str(out_16k_wav), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def isolate_vocals_and_bgm(
    source_path: Path,
    job_dir: Path,
    model_name: str = "htdemucs",
    tier: str = "balanced",
    cpu_threads: int = 4,
    progress_cb: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[Path, Path, float]:
    """Separate vocals and BGM (drums+bass+other) in bounded RAM windows."""
    job_dir.mkdir(parents=True, exist_ok=True)
    raw_44k = job_dir / "_tmp_source_44k.wav"
    vocals_wav = job_dir / "vocals.wav"
    bgm_wav = job_dir / "bgm.wav"

    try:
        duration_sec = extract_stereo_44k_wav(source_path, raw_44k, cancel_event=cancel_event)
        if progress_cb:
            progress_cb(0.05)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu" and cpu_threads > 0:
            torch.set_num_threads(cpu_threads)

        model = _DEMUCS_CACHE.get(model_name, device)
        sources_list = list(model.sources)
        vocals_idx = sources_list.index("vocals") if "vocals" in sources_list else len(sources_list) - 1

        # Windowed chunking keeps RAM flat (<1 GB) even for 4+ hour audio
        window_sec = 30.0 if tier == "low" else 45.0
        pad_sec = 2.0
        shifts = 1 if (device == "cuda" or tier == "high") else 0
        seg_limit = 7.0 if hasattr(model, "segment") else None

        with wave.open(str(raw_44k), "rb") as wf_in:
            sr = wf_in.getframerate()
            total_frames = wf_in.getnframes()
            win_frames = int(window_sec * sr)
            pad_frames = int(pad_sec * sr)

            with (
                wave.open(str(vocals_wav), "wb") as wf_voc,
                wave.open(str(bgm_wav), "wb") as wf_bgm,
            ):
                for wf_out in (wf_voc, wf_bgm):
                    wf_out.setnchannels(DEMUCS_CHANNELS)
                    wf_out.setsampwidth(2)
                    wf_out.setframerate(sr)

                cursor = 0
                while cursor < total_frames:
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("Cancelled during Demucs BGM isolation")

                    keep_end = min(total_frames, cursor + win_frames)
                    read_start = max(0, cursor - pad_frames)
                    read_end = min(total_frames, keep_end + pad_frames)

                    wf_in.setpos(read_start)
                    raw_bytes = wf_in.readframes(read_end - read_start)
                    pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                    stereo = pcm.reshape(-1, DEMUCS_CHANNELS).T  # [2, frames]

                    mix_tensor = torch.from_numpy(stereo).unsqueeze(0).to(device)
                    with torch.no_grad():
                        estimates = apply_model(
                            model,
                            mix_tensor,
                            shifts=shifts,
                            split=True,
                            overlap=0.25,
                            progress=False,
                            device=device,
                            segment=seg_limit,
                        )
                    # estimates shape: [1, n_sources, 2, frames]
                    stems = estimates[0]
                    voc_t = stems[vocals_idx]
                    bgm_t = torch.zeros_like(voc_t)
                    for s_idx in range(stems.shape[0]):
                        if s_idx != vocals_idx:
                            bgm_t = bgm_t + stems[s_idx]

                    trim_left = cursor - read_start
                    trim_right = trim_left + (keep_end - cursor)

                    voc_np = voc_t[:, trim_left:trim_right].cpu().numpy().T
                    bgm_np = bgm_t[:, trim_left:trim_right].cpu().numpy().T

                    voc_i16 = np.clip(voc_np * 32767.0, -32768, 32767).astype(np.int16)
                    bgm_i16 = np.clip(bgm_np * 32767.0, -32768, 32767).astype(np.int16)

                    wf_voc.writeframes(voc_i16.tobytes())
                    wf_bgm.writeframes(bgm_i16.tobytes())

                    cursor = keep_end
                    if progress_cb and total_frames > 0:
                        progress_cb(0.05 + 0.95 * (cursor / float(total_frames)))

        return vocals_wav, bgm_wav, duration_sec
    except Exception:
        for partial in (vocals_wav, bgm_wav):
            if partial.exists():
                try:
                    partial.unlink()
                except OSError:
                    pass
        raise
    finally:
        if raw_44k.exists():
            try:
                raw_44k.unlink()
            except OSError:
                pass
