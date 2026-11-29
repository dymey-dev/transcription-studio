"""Streaming FFmpeg audio extraction and zero-drop pause/overlap chunk planning."""

from __future__ import annotations

import math
import re
import subprocess
import threading
import wave
from pathlib import Path
from typing import Callable

import numpy as np

SAMPLE_RATE = 16_000

MEDIA_EXTENSIONS = {
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".ts", ".m4v", ".wmv", ".mpg", ".mpeg",
    ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus", ".wma",
}


def natural_sort_key(text: str) -> list[int | str]:
    """Sort strings like 第001集, 第002集, ep10 naturally."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def list_media_files_in_dir(dir_path: Path) -> list[Path]:
    """Return naturally sorted media files directly inside a directory."""
    files = [
        p for p in dir_path.iterdir()
        if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS
    ]
    return sorted(files, key=lambda p: natural_sort_key(p.name))


def resolve_media_path(raw_path: str) -> Path | None:
    """Resolve exact file, directory, or extension-less file path to an existing Path."""
    cleaned = raw_path.strip().strip('"').strip("'")
    if not cleaned:
        return None
    p = Path(cleaned)
    if p.exists():
        return p
    # If extension was omitted (e.g. 'C:\\Videos\\movie' -> 'movie.mp4'), check matching media files
    if p.parent.exists() and p.parent.is_dir():
        stem_lower = p.name.lower()
        for cand in sorted(p.parent.iterdir(), key=lambda x: natural_sort_key(x.name)):
            if cand.is_file() and cand.stem.lower() == stem_lower and cand.suffix.lower() in MEDIA_EXTENSIONS:
                return cand
    return None


def probe_duration(source_path: Path) -> float:
    """Return media duration in seconds using ffprobe, or 0.0 if unknown."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(source_path),
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        val = res.stdout.strip()
        return max(0.0, float(val)) if val else 0.0
    except Exception:
        return 0.0


def extract_audio_16k_wav(
    source_path: Path,
    wav_path: Path,
    total_duration_sec: float = 0.0,
    progress_cb: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> float:
    """Extract mono 16kHz PCM WAV via FFmpeg with live progress and cancellation support."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-i",
        str(source_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        "-progress",
        "pipe:1",
        "-loglevel",
        "error",
        str(wav_path),
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if cancel_event and cancel_event.is_set():
                proc.terminate()
                proc.wait(timeout=5)
                raise InterruptedError("Cancelled during audio extraction")
            line = line.strip()
            if line.startswith("out_time_us=") and total_duration_sec > 0 and progress_cb:
                try:
                    us = int(line.split("=", 1)[1])
                    pct = min(0.99, max(0.0, (us / 1_000_000.0) / total_duration_sec))
                    progress_cb(pct)
                except ValueError:
                    pass
        rc = proc.wait()
        if rc != 0:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"FFmpeg audio extraction failed (code {rc}): {err.strip()}")
    finally:
        if proc.poll() is None:
            proc.kill()

    if progress_cb:
        progress_cb(1.0)
    return get_wav_duration(wav_path)


def extract_concat_audio_16k_wav(
    source_files: list[Path],
    wav_path: Path,
    progress_cb: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> float:
    """Sequentially decode multiple media files into one continuous 16kHz mono PCM WAV."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    total = max(1, len(source_files))
    with wave.open(str(wav_path), "wb") as wf_out:
        wf_out.setnchannels(1)
        wf_out.setsampwidth(2)
        wf_out.setframerate(SAMPLE_RATE)

        for idx, src in enumerate(source_files):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Cancelled during folder audio extraction")
            cmd = [
                "ffmpeg",
                "-y",
                "-nostdin",
                "-i",
                str(src),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-f",
                "s16le",
                "-loglevel",
                "error",
                "pipe:1",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                assert proc.stdout is not None
                while True:
                    if cancel_event and cancel_event.is_set():
                        proc.terminate()
                        proc.wait(timeout=5)
                        raise InterruptedError("Cancelled during folder audio extraction")
                    chunk = proc.stdout.read(262144)
                    if not chunk:
                        break
                    # Ensure even byte count for 16-bit PCM samples
                    if len(chunk) % 2 == 1:
                        chunk = chunk[:-1]
                    if chunk:
                        wf_out.writeframes(chunk)
                rc = proc.wait()
                if rc != 0:
                    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                    raise RuntimeError(f"FFmpeg failed on {src.name} (code {rc}): {err.strip()}")
            finally:
                if proc.poll() is None:
                    proc.kill()

            if progress_cb:
                progress_cb((idx + 1) / total)

    return get_wav_duration(wav_path)


def try_concat_video_copy(source_files: list[Path], out_mp4: Path) -> bool:
    """Best-effort stream-copy concat so merged folder playback works smoothly."""
    list_file = out_mp4.parent / "concat_list.txt"
    lines = [
        f"file '{str(p.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
        for p in source_files
    ]
    list_file.write_text("\n".join(lines), encoding="utf-8")
    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        "-loglevel",
        "error",
        str(out_mp4),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
        return res.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 1024
    except Exception:
        return False


def get_wav_duration(wav_path: Path) -> float:
    """Read exact WAV duration from header without loading audio samples."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate)


def read_wav_slice(wav_path: Path, start_sec: float, end_sec: float) -> np.ndarray:
    """Read a normalized float32 [-1, 1] slice from a 16kHz mono PCM WAV."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        total_frames = wf.getnframes()
        s_frame = max(0, min(total_frames, int(round(start_sec * sr))))
        e_frame = max(s_frame, min(total_frames, int(round(end_sec * sr))))
        wf.setpos(s_frame)
        raw = wf.readframes(e_frame - s_frame)
    if not raw:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _find_quietest_pause(
    samples: np.ndarray,
    sr: int = SAMPLE_RATE,
    min_pause_ms: int = 350,
    silence_dbfs: float = -42.0,
) -> float | None:
    """Find midpoint offset (seconds) of the longest low-energy valley, or None."""
    if len(samples) < int(sr * min_pause_ms / 1000):
        return None

    frame_len = int(sr * 0.05)  # 50ms energy frames
    usable = (len(samples) // frame_len) * frame_len
    if usable <= 0:
        return None

    frames = samples[:usable].reshape(-1, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    dbfs = 20.0 * np.log10(rms)

    # Adaptive threshold: either absolute -42 dBFS or slightly above local noise floor
    local_floor = float(np.percentile(dbfs, 10))
    thresh = max(silence_dbfs, min(-34.0, local_floor + 6.0))
    quiet = dbfs <= thresh

    min_frames = max(2, math.ceil(min_pause_ms / 50.0))
    best_len = 0
    best_mid = -1
    run_start: int | None = None

    for idx, is_q in enumerate(quiet):
        if is_q and run_start is None:
            run_start = idx
        elif not is_q and run_start is not None:
            run_len = idx - run_start
            if run_len >= min_frames and run_len > best_len:
                best_len = run_len
                best_mid = run_start + run_len // 2
            run_start = None

    if run_start is not None:
        run_len = len(quiet) - run_start
        if run_len >= min_frames and run_len > best_len:
            best_len = run_len
            best_mid = run_start + run_len // 2

    if best_mid < 0:
        return None
    return (best_mid + 0.5) * 0.05


def plan_zero_drop_chunks(
    wav_path: Path,
    target_sec: float = 180.0,
    search_window_sec: float = 15.0,
    overlap_sec: float = 4.0,
) -> list[dict[str, float | int]]:
    """Plan chunks across multi-hour audio, splitting at quiet pauses or safe overlaps."""
    total_sec = get_wav_duration(wav_path)
    if total_sec <= 0.0:
        return []
    if total_sec <= target_sec + search_window_sec:
        return [
            {
                "chunk_index": 0,
                "start_sec": 0.0,
                "end_sec": round(total_sec, 3),
                "keep_start_sec": 0.0,
                "keep_end_sec": round(total_sec, 3),
            }
        ]

    # Step 1: determine logical cut points (keep_start / keep_end) and whether overlap is needed
    cuts: list[tuple[float, bool]] = []  # (cut_sec, needs_overlap)
    cursor = 0.0
    while cursor + target_sec + search_window_sec < total_sec:
        approx_cut = cursor + target_sec
        win_start = max(cursor + 30.0, approx_cut - search_window_sec)
        win_end = min(total_sec - 10.0, approx_cut + search_window_sec)
        if win_end <= win_start:
            break

        slice_audio = read_wav_slice(wav_path, win_start, win_end)
        pause_rel = _find_quietest_pause(slice_audio, SAMPLE_RATE, min_pause_ms=350)
        if pause_rel is not None:
            cut_sec = round(win_start + pause_rel, 3)
            cuts.append((cut_sec, False))
        else:
            cut_sec = round(approx_cut, 3)
            cuts.append((cut_sec, True))
        cursor = cut_sec

    chunks: list[dict[str, float | int]] = []
    half_ov = overlap_sec / 2.0
    prev_cut = 0.0
    prev_ov = False

    for idx, (cut_sec, needs_ov) in enumerate(cuts):
        start_sec = max(0.0, round(prev_cut - (half_ov if prev_ov else 0.0), 3))
        end_sec = min(total_sec, round(cut_sec + (half_ov if needs_ov else 0.0), 3))
        chunks.append(
            {
                "chunk_index": idx,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "keep_start_sec": round(prev_cut, 3),
                "keep_end_sec": round(cut_sec, 3),
            }
        )
        prev_cut = cut_sec
        prev_ov = needs_ov

    # Final chunk to end of file
    chunks.append(
        {
            "chunk_index": len(cuts),
            "start_sec": max(0.0, round(prev_cut - (half_ov if prev_ov else 0.0), 3)),
            "end_sec": round(total_sec, 3),
            "keep_start_sec": round(prev_cut, 3),
            "keep_end_sec": round(total_sec, 3),
        }
    )
    return chunks


def build_non_dropping_subclips(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    max_sec: float = 28.0,
    overlap_sec: float = 1.5,
) -> list[dict[str, float]]:
    """Split a chunk into <=30s subclips at pauses (or slight overlap) for BatchedInferencePipeline."""
    total_sec = len(audio) / float(sr)
    if total_sec <= 0.05:
        return []
    if total_sec <= max_sec:
        return [{"start": 0.0, "end": round(total_sec, 3), "keep_start": 0.0, "keep_end": round(total_sec, 3)}]

    cuts: list[tuple[float, bool]] = []
    cursor = 0.0
    while cursor + max_sec < total_sec:
        approx = cursor + max_sec - 2.0
        win_start = max(cursor + 8.0, approx - 4.0)
        win_end = min(total_sec - 1.0, approx + 2.0)
        if win_end <= win_start:
            break
        s_idx = int(win_start * sr)
        e_idx = int(win_end * sr)
        pause_rel = _find_quietest_pause(audio[s_idx:e_idx], sr, min_pause_ms=150, silence_dbfs=-40.0)
        if pause_rel is not None:
            cut = round(win_start + pause_rel, 3)
            cuts.append((cut, False))
        else:
            cut = round(approx, 3)
            cuts.append((cut, True))
        cursor = cut

    subclips: list[dict[str, float]] = []
    half_ov = overlap_sec / 2.0
    prev_cut = 0.0
    prev_ov = False
    for cut, needs_ov in cuts:
        subclips.append(
            {
                "start": max(0.0, round(prev_cut - (half_ov if prev_ov else 0.0), 3)),
                "end": min(total_sec, round(cut + (half_ov if needs_ov else 0.0), 3)),
                "keep_start": round(prev_cut, 3),
                "keep_end": round(cut, 3),
            }
        )
        prev_cut = cut
        prev_ov = needs_ov

    subclips.append(
        {
            "start": max(0.0, round(prev_cut - (half_ov if prev_ov else 0.0), 3)),
            "end": round(total_sec, 3),
            "keep_start": round(prev_cut, 3),
            "keep_end": round(total_sec, 3),
        }
    )
    return subclips
