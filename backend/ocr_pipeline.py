"""PaddleOCR video subtitle extraction for Chinese (and multilingual) hardcoded text."""

from __future__ import annotations

import os
import re
import threading
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from paddleocr import PaddleOCR

from .audio_pipeline import list_media_files_in_dir, resolve_media_path


def _paddle_has_cuda() -> bool:
    try:
        import paddle

        return bool(paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0)
    except Exception:
        return False


class _OCRCache:
    """Thread-safe single-engine cache for PaddleOCR to bound RAM usage."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple[str, str, str, int] | None = None
        self._engine: PaddleOCR | None = None

    def get(
        self,
        ocr_profile: str = "balanced",
        ocr_lang: str = "ch",
        cpu_threads: int = 4,
    ) -> PaddleOCR:
        device = "gpu" if _paddle_has_cuda() else "cpu"
        key = (ocr_profile, ocr_lang, device, cpu_threads)
        with self._lock:
            if self._key == key and self._engine is not None:
                return self._engine

            # Only set explicit v5/v6 Chinese models when lang == 'ch'; otherwise use lang routing
            kwargs: dict[str, Any] = {
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
                "use_textline_orientation": False,
                "enable_mkldnn": False,  # Required on PaddlePaddle 3.3 PIR CPU builds
                "cpu_threads": max(2, cpu_threads),
                "device": device,
                "text_det_limit_side_len": 960,
            }
            if ocr_lang == "ch":
                if ocr_profile == "low":
                    kwargs["text_detection_model_name"] = "PP-OCRv5_mobile_det"
                    kwargs["text_recognition_model_name"] = "PP-OCRv5_mobile_rec"
                elif ocr_profile == "high":
                    kwargs["text_detection_model_name"] = "PP-OCRv6_medium_det"
                    kwargs["text_recognition_model_name"] = "PP-OCRv6_medium_rec"
                else:
                    # Balanced: fast mobile detector + accurate v6 Chinese recognizer
                    kwargs["text_detection_model_name"] = "PP-OCRv5_mobile_det"
                    kwargs["text_recognition_model_name"] = "PP-OCRv6_medium_rec"
            else:
                kwargs["lang"] = ocr_lang

            self._engine = PaddleOCR(**kwargs)
            self._key = key
            return self._engine


_OCR_CACHE = _OCRCache()


def _text_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    ca = re.sub(r"\s+", "", a)
    cb = re.sub(r"\s+", "", b)
    if ca == cb:
        return 1.0
    return SequenceMatcher(None, ca, cb).ratio()


def _format_ocr_lines(result_obj: Any, conf_thresh: float = 0.55) -> tuple[str, float]:
    """Extract top-to-bottom sorted text lines and average confidence from PaddleOCR 3.x result."""
    texts = result_obj.get("rec_texts") if hasattr(result_obj, "get") else getattr(result_obj, "rec_texts", [])
    scores = result_obj.get("rec_scores") if hasattr(result_obj, "get") else getattr(result_obj, "rec_scores", [])
    polys = result_obj.get("dt_polys") if hasattr(result_obj, "get") else getattr(result_obj, "dt_polys", [])

    if not texts:
        return "", 0.0

    items: list[tuple[float, float, str, float]] = []
    for i, txt in enumerate(texts):
        cleaned = (txt or "").strip()
        score = float(scores[i]) if i < len(scores) else 1.0
        if not cleaned or score < conf_thresh:
            continue
        y_pos = 0.0
        x_pos = 0.0
        if polys is not None and i < len(polys) and len(polys[i]) > 0:
            pts = np.asarray(polys[i])
            y_pos = float(np.mean(pts[:, 1]))
            x_pos = float(np.mean(pts[:, 0]))
        items.append((y_pos, x_pos, cleaned, score))

    if not items:
        return "", 0.0

    # Group lines by vertical proximity, sort top->bottom then left->right
    items.sort(key=lambda it: (round(it[0] / 18.0), it[1]))
    joined = " ".join(it[2] for it in items).strip()
    avg_conf = sum(it[3] for it in items) / len(items)
    return joined, avg_conf


def extract_preview_frame(raw_path: str, timestamp_sec: float = 10.0) -> tuple[bytes, int, int, float]:
    """Read a single JPEG frame from a video (or first video in a folder) for ROI alignment."""
    resolved = resolve_media_path(raw_path)
    if resolved is None:
        raise FileNotFoundError(f"Path not found: {raw_path}")

    video_file = resolved
    if resolved.is_dir():
        files = list_media_files_in_dir(resolved)
        if not files:
            raise FileNotFoundError(f"No media files found in folder: {resolved}")
        video_file = files[0]

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {video_file}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        duration = (frame_count / fps) if (fps > 0 and frame_count > 0) else 0.0
        target_ms = max(0.0, min(timestamp_sec, max(0.0, duration - 0.5)) * 1000.0) if duration > 0 else max(0.0, timestamp_sec * 1000.0)
        cap.set(cv2.CAP_PROP_POS_MSEC, target_ms)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Failed to decode frame from video")

        h, w = frame.shape[:2]
        ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok_enc:
            raise RuntimeError("Failed to encode JPEG preview")
        return buf.tobytes(), w, h, round(duration, 2)
    finally:
        cap.release()


def _probe_video_duration(video_file: Path) -> float:
    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        return 0.0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        return (frames / fps) if (fps > 0 and frames > 0) else 0.0
    finally:
        cap.release()


def run_paddleocr_video(
    source_path: Path,
    ocr_profile: str = "balanced",
    ocr_lang: str = "ch",
    sample_fps: float = 2.0,
    roi: dict[str, float] | None = None,
    conf_thresh: float = 0.55,
    cpu_threads: int = 4,
    on_duration: Callable[[float], None] | None = None,
    on_batch_segments: Callable[[list[dict[str, Any]], float, float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Extract timed Chinese subtitle segments from a video or folder of videos."""
    video_files = list_media_files_in_dir(source_path) if source_path.is_dir() else [source_path]
    if not video_files:
        raise FileNotFoundError(f"No video files found at: {source_path}")

    roi = roi or {"x1": 0.05, "x2": 0.95, "y1": 0.70, "y2": 0.95}
    x1_r = max(0.0, min(0.95, float(roi.get("x1", 0.05))))
    x2_r = max(x1_r + 0.05, min(1.0, float(roi.get("x2", 0.95))))
    y1_r = max(0.0, min(0.95, float(roi.get("y1", 0.70))))
    y2_r = max(y1_r + 0.05, min(1.0, float(roi.get("y2", 0.95))))

    durations = [_probe_video_duration(vf) for vf in video_files]
    total_duration = sum(durations)
    if on_duration and total_duration > 0:
        on_duration(total_duration)

    engine = _OCR_CACHE.get(ocr_profile=ocr_profile, ocr_lang=ocr_lang, cpu_threads=cpu_threads)
    sample_step_sec = 1.0 / max(0.5, min(6.0, float(sample_fps)))

    all_segments: list[dict[str, Any]] = []
    pending_flush: list[dict[str, Any]] = []
    active_sub: dict[str, Any] | None = None
    seg_counter = 0
    cumulative_offset = 0.0
    t_start = time.monotonic()

    def _finalize_active() -> None:
        nonlocal active_sub, seg_counter
        if active_sub is None:
            return
        # Drop single-frame noise shorter than 0.2s unless it was the only frame at end
        if active_sub["text"].strip():
            item = {
                "segment_index": seg_counter,
                "start_sec": round(active_sub["start_sec"], 3),
                "end_sec": round(max(active_sub["end_sec"], active_sub["start_sec"] + sample_step_sec), 3),
                "text": active_sub["text"].strip(),
                "words": [],
                "avg_logprob": round(active_sub["conf"], 4),
                "no_speech_prob": 0.0,
            }
            seg_counter += 1
            all_segments.append(item)
            pending_flush.append(item)
        active_sub = None

    for f_idx, vf in enumerate(video_files):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("OCR paused by user")

        cap = cv2.VideoCapture(str(vf))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {vf}")

        try:
            native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            file_dur = durations[f_idx] if durations[f_idx] > 0 else (frame_count / native_fps if frame_count > 0 else 0.0)
            stride = max(1, int(round(native_fps * sample_step_sec)))
            actual_step = stride / native_fps

            prev_gray: np.ndarray | None = None
            frame_idx = 0
            last_report_t = time.monotonic()

            while True:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("OCR paused by user")

                ok = cap.grab()
                if not ok:
                    break

                if frame_idx % stride == 0:
                    ok_ret, frame = cap.retrieve()
                    if not ok_ret or frame is None:
                        frame_idx += 1
                        continue

                    local_sec = frame_idx / native_fps
                    global_sec = cumulative_offset + local_sec

                    fh, fw = frame.shape[:2]
                    crop = frame[int(fh * y1_r) : int(fh * y2_r), int(fw * x1_r) : int(fw * x2_r)]
                    if crop.size == 0:
                        frame_idx += 1
                        continue

                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    # Downscale tiny copy just for fast frame-diff gating
                    diff_small = cv2.resize(gray, (160, 48), interpolation=cv2.INTER_AREA)

                    roi_changed = True
                    if prev_gray is not None:
                        mad = float(np.mean(cv2.absdiff(prev_gray, diff_small)))
                        if mad < 2.2:
                            roi_changed = False
                    prev_gray = diff_small

                    if not roi_changed:
                        if active_sub is not None:
                            active_sub["end_sec"] = global_sec + actual_step
                    else:
                        res_list = engine.predict(crop)
                        text, conf = ("", 0.0)
                        if res_list:
                            text, conf = _format_ocr_lines(res_list[0], conf_thresh=conf_thresh)

                        if not text:
                            _finalize_active()
                        elif active_sub is None:
                            active_sub = {
                                "start_sec": global_sec,
                                "end_sec": global_sec + actual_step,
                                "text": text,
                                "conf": conf,
                            }
                        elif _text_similarity(active_sub["text"], text) >= 0.85:
                            active_sub["end_sec"] = global_sec + actual_step
                            # Prefer the longer or higher-confidence recognition of the same line
                            if conf > active_sub["conf"] or len(text) > len(active_sub["text"]):
                                active_sub["text"] = text
                                active_sub["conf"] = conf
                        else:
                            _finalize_active()
                            active_sub = {
                                "start_sec": global_sec,
                                "end_sec": global_sec + actual_step,
                                "text": text,
                                "conf": conf,
                            }

                    if on_batch_segments and (len(pending_flush) >= 8 or (time.monotonic() - last_report_t) >= 3.0):
                        elapsed = max(0.1, time.monotonic() - t_start)
                        speed = round(global_sec / elapsed, 2)
                        on_batch_segments(list(pending_flush), global_sec, speed)
                        pending_flush.clear()
                        last_report_t = time.monotonic()

                frame_idx += 1

            _finalize_active()
            cumulative_offset += file_dur
        finally:
            cap.release()

    if on_batch_segments and pending_flush:
        elapsed = max(0.1, time.monotonic() - t_start)
        on_batch_segments(list(pending_flush), cumulative_offset, round(cumulative_offset / elapsed, 2))
        pending_flush.clear()

    return all_segments, max(total_duration, cumulative_offset)
