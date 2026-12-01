"""Zero-drop Whisper transcription worker supporting sequential and batched faster-whisper."""

from __future__ import annotations

import os
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

from faster_whisper import BatchedInferencePipeline, WhisperModel

from .audio_pipeline import (
    SAMPLE_RATE,
    build_non_dropping_subclips,
    extract_audio_16k_wav,
    extract_concat_audio_16k_wav,
    list_media_files_in_dir,
    plan_zero_drop_chunks,
    probe_duration,
    read_wav_slice,
    try_concat_video_copy,
)
from .bgm_isolator import convert_wav_to_16k_mono, isolate_vocals_and_bgm
from .gender_detector import get_gender_detector, tag_segments_with_gender
from .hardware import ExecutionProfile
from .ocr_pipeline import run_paddleocr_video
from .storage import TranscriptStore

_SENTENCE_END_RE = re.compile(r"[.!?។៕؟。！？]+$")


class ModelCache:
    """Thread-safe cache for loaded WhisperModel instances."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: dict[tuple[str, str, str, int], WhisperModel] = {}

    def get(self, profile: ExecutionProfile) -> WhisperModel:
        key = (profile.model_size, profile.device, profile.compute_type, profile.cpu_threads)
        with self._lock:
            model = self._models.get(key)
            if model is None:
                # Keep cache to 1 model on low-RAM setups to avoid OOM
                if len(self._models) >= 1:
                    self._models.clear()
                model = WhisperModel(
                    profile.model_size,
                    device=profile.device,
                    compute_type=profile.compute_type,
                    cpu_threads=profile.cpu_threads,
                    num_workers=profile.num_workers,
                )
                self._models[key] = model
            return model


_MODEL_CACHE = ModelCache()


def _normalize_token(text: str) -> str:
    return re.sub(r"[^\w\u1780-\u17ff]+", "", text.lower())


def _split_long_segment(
    words: list[dict[str, Any]],
    avg_logprob: float | None,
    no_speech_prob: float | None,
    max_duration: float = 11.0,
    max_words: int = 22,
) -> list[dict[str, Any]]:
    """Split overly long segments at punctuation or natural pauses without dropping any word."""
    if not words:
        return []
    if (words[-1]["end"] - words[0]["start"] <= max_duration) and len(words) <= max_words:
        text = "".join(w["word"] for w in words).strip()
        if not text:
            return []
        return [
            {
                "start_sec": round(words[0]["start"], 3),
                "end_sec": round(words[-1]["end"], 3),
                "text": text,
                "words": words,
                "avg_logprob": avg_logprob,
                "no_speech_prob": no_speech_prob,
            }
        ]

    out: list[dict[str, Any]] = []
    bucket: list[dict[str, Any]] = []
    for i, w in enumerate(words):
        bucket.append(w)
        dur = bucket[-1]["end"] - bucket[0]["start"]
        next_gap = (words[i + 1]["start"] - w["end"]) if i + 1 < len(words) else 0.0
        at_punct = bool(_SENTENCE_END_RE.search(w["word"].strip()))
        should_split = (
            i == len(words) - 1
            or (at_punct and len(bucket) >= 4)
            or (next_gap >= 0.45 and len(bucket) >= 5)
            or len(bucket) >= max_words
            or dur >= max_duration
        )
        if should_split:
            text = "".join(item["word"] for item in bucket).strip()
            if text:
                out.append(
                    {
                        "start_sec": round(bucket[0]["start"], 3),
                        "end_sec": round(bucket[-1]["end"], 3),
                        "text": text,
                        "words": list(bucket),
                        "avg_logprob": avg_logprob,
                        "no_speech_prob": no_speech_prob,
                    }
                )
            bucket = []
    return out


def _extract_segments_from_result(
    raw_segments: Any,
    chunk_offset_sec: float,
    keep_start_sec: float,
    keep_end_sec: float,
    prev_tail_words: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert faster-whisper segments to global-timeline segments with boundary dedup."""
    kept_segments: list[dict[str, Any]] = []
    # Track recent word tokens near the boundary to prevent duplicate words on overlap cuts
    tail_guard = list(prev_tail_words[-12:])

    for seg in raw_segments:
        raw_words = getattr(seg, "words", None) or []
        avg_lp = getattr(seg, "avg_logprob", None)
        no_sp = getattr(seg, "no_speech_prob", None)

        if raw_words:
            global_words: list[dict[str, Any]] = []
            for w in raw_words:
                gs = round(chunk_offset_sec + float(w.start), 3)
                ge = round(chunk_offset_sec + float(w.end), 3)
                mid = 0.5 * (gs + ge)
                if mid < keep_start_sec - 0.05 or mid > keep_end_sec + 0.05:
                    continue

                tok = _normalize_token(w.word)
                # Deduplicate only when two overlapping decode windows cover the same acoustic word
                is_dup = False
                if tok:
                    for pw in tail_guard:
                        if _normalize_token(pw["word"]) != tok:
                            continue
                        acoustic_ov = min(ge, pw["end"]) - max(gs, pw["start"])
                        if acoustic_ov > 0.02 or abs(pw["start"] - gs) <= 0.22:
                            is_dup = True
                            break
                if is_dup:
                    continue

                w_obj = {
                    "word": w.word,
                    "start": gs,
                    "end": max(gs, ge),
                    "probability": round(float(getattr(w, "probability", 1.0)), 4),
                }
                global_words.append(w_obj)
                tail_guard.append(w_obj)

            split_segs = _split_long_segment(global_words, avg_lp, no_sp)
            kept_segments.extend(split_segs)
        else:
            gs = round(chunk_offset_sec + float(seg.start), 3)
            ge = round(chunk_offset_sec + float(seg.end), 3)
            mid = 0.5 * (gs + ge)
            text = (seg.text or "").strip()
            if text and (keep_start_sec - 0.1 <= mid <= keep_end_sec + 0.1):
                kept_segments.append(
                    {
                        "start_sec": gs,
                        "end_sec": max(gs, ge),
                        "text": text,
                        "words": [],
                        "avg_logprob": avg_lp,
                        "no_speech_prob": no_sp,
                    }
                )

    for idx, item in enumerate(kept_segments):
        item["segment_index"] = idx

    new_tail = tail_guard[-12:]
    return kept_segments, new_tail


class JobRunner:
    """Manages queued & active transcription jobs with sequential execution and live SSE events."""

    def __init__(self, store: TranscriptStore, work_dir: Path) -> None:
        self.store = store
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._listeners: dict[str, list[Callable[[dict[str, Any]], None]]] = {}
        self._queue: queue.Queue[tuple[str, ExecutionProfile]] = queue.Queue()
        self._worker = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name="transcribe-worker",
        )
        self._worker.start()

    def subscribe(self, job_id: str, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            self._listeners.setdefault(job_id, []).append(callback)

    def unsubscribe(self, job_id: str, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            lst = self._listeners.get(job_id, [])
            if callback in lst:
                lst.remove(callback)

    def _emit(self, job_id: str, event_type: str, data: dict[str, Any]) -> None:
        with self._lock:
            callbacks = list(self._listeners.get(job_id, []))
        payload = {"event": event_type, "data": data}
        for cb in callbacks:
            try:
                cb(payload)
            except Exception:
                pass

    def is_running(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            return ev is not None and not ev.is_set()

    def cancel_job(self, job_id: str) -> None:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            if ev:
                ev.set()

    def start_job(self, job_id: str, profile: ExecutionProfile) -> None:
        with self._lock:
            if job_id in self._cancel_events:
                return
            self._cancel_events[job_id] = threading.Event()
        self._queue.put((job_id, profile))

    def _worker_loop(self) -> None:
        while True:
            job_id, profile = self._queue.get()
            try:
                with self._lock:
                    cancel_event = self._cancel_events.get(job_id)
                if cancel_event is None or cancel_event.is_set():
                    if self.store.get_job(job_id):
                        self.store.update_job(job_id, status="paused", stage="paused")
                        self._emit(job_id, "paused", {"status": "paused"})
                    continue
                self._run_job(job_id, profile, cancel_event)
            finally:
                with self._lock:
                    self._cancel_events.pop(job_id, None)
                self._queue.task_done()

    def _run_job(
        self,
        job_id: str,
        profile: ExecutionProfile,
        cancel_event: threading.Event,
    ) -> None:
        try:
            job = self.store.get_job(job_id)
            if not job:
                return

            source_path = Path(job["source_path"])
            if not source_path.exists():
                raise FileNotFoundError(f"Source file not found: {source_path}")

            job_dir = self.work_dir / job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            wav_path = Path(job["audio_path"]) if job.get("audio_path") else (job_dir / "audio_16k.wav")
            isolate_bgm = bool(job.get("isolate_bgm", False))
            job_type = job.get("job_type", "transcribe")
            demucs_model = job.get("demucs_model") or "htdemucs"
            base_progress = 0.45 if isolate_bgm else 0.10

            # Optional Branch: PaddleOCR video hardcoded subtitle extraction
            if job_type == "ocr":
                cfg = job.get("config", {})
                if source_path.is_dir():
                    merged_mp4 = job_dir / "merged.mp4"
                    if not merged_mp4.exists():
                        try_concat_video_copy(list_media_files_in_dir(source_path), merged_mp4)

                self.store.clear_job_segments(job_id)
                self.store.update_job(job_id, status="running", stage="ocr_scanning", progress=0.01)
                self._emit(job_id, "status", {"status": "running", "stage": "ocr_scanning", "progress": 0.01})

                total_dur_ref = {"dur": float(job.get("duration_sec") or 0.0)}
                batch_counter = {"n": 0}

                def on_ocr_dur(dur: float) -> None:
                    total_dur_ref["dur"] = dur
                    self.store.update_job(job_id, duration_sec=round(dur, 3))

                def on_ocr_batch(batch_segs: list[dict[str, Any]], pos_sec: float, speed: float) -> None:
                    b_idx = batch_counter["n"]
                    batch_counter["n"] += 1
                    saved = self.store.append_segments(job_id, b_idx, batch_segs)
                    dur = max(1.0, total_dur_ref["dur"])
                    prog = min(0.995, pos_sec / dur)
                    rem = max(0.0, dur - pos_sec)
                    eta = round(rem / speed, 1) if speed > 0 else None
                    self.store.update_job(
                        job_id,
                        progress=round(prog, 4),
                        processed_sec=round(pos_sec, 2),
                        speed_factor=speed,
                        eta_sec=eta,
                    )
                    self._emit(
                        job_id,
                        "segments",
                        {
                            "chunk_index": b_idx,
                            "completed_chunks": b_idx + 1,
                            "total_chunks": 0,
                            "progress": round(prog, 4),
                            "processed_sec": round(pos_sec, 2),
                            "duration_sec": round(total_dur_ref["dur"], 2),
                            "speed_factor": speed,
                            "eta_sec": eta,
                            "detected_language": cfg.get("ocr_lang", "ch"),
                            "segments": saved,
                        },
                    )

                _, final_dur = run_paddleocr_video(
                    source_path=source_path,
                    ocr_profile=cfg.get("ocr_profile", profile.tier),
                    ocr_lang=cfg.get("ocr_lang", "ch"),
                    sample_fps=float(cfg.get("ocr_fps", 2.0)),
                    roi=cfg.get("ocr_roi"),
                    conf_thresh=float(cfg.get("ocr_conf_thresh", 0.55)),
                    cpu_threads=profile.cpu_threads,
                    on_duration=on_ocr_dur,
                    on_batch_segments=on_ocr_batch,
                    cancel_event=cancel_event,
                )
                self.store.update_job(
                    job_id,
                    status="completed",
                    stage="completed",
                    progress=1.0,
                    duration_sec=round(final_dur, 3),
                    processed_sec=round(final_dur, 2),
                    detected_language=cfg.get("ocr_lang", "ch"),
                    eta_sec=0.0,
                )
                self._emit(
                    job_id,
                    "completed",
                    {
                        "status": "completed",
                        "progress": 1.0,
                        "duration_sec": round(final_dur, 2),
                        "detected_language": cfg.get("ocr_lang", "ch"),
                    },
                )
                return

            # Optional Stage 1A: Demucs BGM & Vocals Isolation
            if isolate_bgm or job_type == "isolate_only":
                vocals_existing = Path(job["vocals_path"]) if job.get("vocals_path") else (job_dir / "vocals.wav")
                bgm_existing = Path(job["bgm_path"]) if job.get("bgm_path") else (job_dir / "bgm.wav")
                if not (vocals_existing.exists() and bgm_existing.exists() and vocals_existing.stat().st_size > 1024):
                    self.store.update_job(job_id, status="running", stage="isolating_bgm", progress=0.01)
                    self._emit(job_id, "status", {"status": "running", "stage": "isolating_bgm", "progress": 0.01, "demucs_model": demucs_model})

                    def on_demucs_progress(pct: float) -> None:
                        scaled = pct if job_type == "isolate_only" else (pct * base_progress)
                        self.store.update_job(job_id, progress=round(scaled, 4))
                        self._emit(
                            job_id,
                            "status",
                            {
                                "status": "running",
                                "stage": "isolating_bgm",
                                "progress": round(scaled, 4),
                                "demucs_pct": round(pct * 100.0, 1),
                            },
                        )

                    vocals_wav, bgm_wav, duration_sec = isolate_vocals_and_bgm(
                        source_path=source_path,
                        job_dir=job_dir,
                        model_name=demucs_model,
                        tier=profile.tier,
                        cpu_threads=profile.cpu_threads,
                        progress_cb=on_demucs_progress,
                        cancel_event=cancel_event,
                    )
                    if source_path.is_dir():
                        merged_mp4 = job_dir / "merged.mp4"
                        if not merged_mp4.exists():
                            try_concat_video_copy(list_media_files_in_dir(source_path), merged_mp4)

                    self.store.update_job(
                        job_id,
                        vocals_path=str(vocals_wav),
                        bgm_path=str(bgm_wav),
                        duration_sec=round(duration_sec, 3),
                    )
                else:
                    vocals_wav = vocals_existing
                    duration_sec = job.get("duration_sec") or probe_duration(vocals_wav)

                if job_type == "isolate_only":
                    self.store.update_job(
                        job_id,
                        status="completed",
                        stage="completed",
                        progress=1.0,
                        processed_sec=round(duration_sec, 2),
                        eta_sec=0.0,
                    )
                    self._emit(
                        job_id,
                        "completed",
                        {
                            "status": "completed",
                            "progress": 1.0,
                            "duration_sec": round(duration_sec, 2),
                            "vocals_path": str(vocals_wav),
                        },
                    )
                    return

                if not wav_path.exists() or wav_path.stat().st_size < 1024:
                    duration_sec = convert_wav_to_16k_mono(vocals_wav, wav_path)
                    self.store.update_job(job_id, audio_path=str(wav_path), duration_sec=round(duration_sec, 3))

            # Stage 1B: Extract 16kHz mono PCM WAV directly (when Demucs is disabled)
            elif not wav_path.exists() or wav_path.stat().st_size < 1024:
                self.store.update_job(job_id, status="extracting", stage="extracting", progress=0.0)
                self._emit(job_id, "status", {"status": "extracting", "stage": "extracting", "progress": 0.0})

                def on_extract_progress(pct: float) -> None:
                    self.store.update_job(job_id, progress=round(pct * 0.1, 4))
                    self._emit(
                        job_id,
                        "status",
                        {
                            "status": "extracting",
                            "stage": "extracting",
                            "progress": round(pct * 0.1, 4),
                            "extract_pct": round(pct * 100.0, 1),
                        },
                    )

                if source_path.is_dir():
                    media_files = list_media_files_in_dir(source_path)
                    if not media_files:
                        raise FileNotFoundError(f"No media files found in folder: {source_path}")
                    duration_sec = extract_concat_audio_16k_wav(
                        media_files,
                        wav_path,
                        progress_cb=on_extract_progress,
                        cancel_event=cancel_event,
                    )
                    # Best-effort fast stream-copy concat for video playback in browser
                    merged_mp4 = job_dir / "merged.mp4"
                    if not merged_mp4.exists():
                        try_concat_video_copy(media_files, merged_mp4)
                else:
                    probed_dur = probe_duration(source_path)
                    if probed_dur > 0:
                        self.store.update_job(job_id, duration_sec=round(probed_dur, 3))
                    duration_sec = extract_audio_16k_wav(
                        source_path,
                        wav_path,
                        total_duration_sec=probed_dur,
                        progress_cb=on_extract_progress,
                        cancel_event=cancel_event,
                    )

                self.store.update_job(
                    job_id,
                    audio_path=str(wav_path),
                    duration_sec=round(duration_sec, 3),
                )
            else:
                duration_sec = job.get("duration_sec") or probe_duration(wav_path)

            if cancel_event.is_set():
                raise InterruptedError("Paused by user")

            # Stage 2: Plan pause-aware / overlap-safe chunks
            existing_chunks = self.store.get_chunks(job_id)
            if not existing_chunks:
                self.store.update_job(job_id, status="running", stage="planning", progress=0.1)
                self._emit(job_id, "status", {"status": "running", "stage": "planning", "progress": 0.1})
                planned = plan_zero_drop_chunks(
                    wav_path,
                    target_sec=float(profile.chunk_target_sec),
                    search_window_sec=15.0,
                    overlap_sec=profile.overlap_sec,
                )
                self.store.save_chunk_plan(job_id, planned)
                existing_chunks = self.store.get_chunks(job_id)

            total_chunks = len(existing_chunks)
            if total_chunks == 0:
                self.store.update_job(job_id, status="completed", stage="completed", progress=1.0)
                self._emit(job_id, "completed", {"status": "completed", "progress": 1.0})
                return

            # Stage 3: Load Whisper model
            self.store.update_job(job_id, status="running", stage="loading_model")
            self._emit(
                job_id,
                "status",
                {
                    "status": "running",
                    "stage": "loading_model",
                    "model_size": profile.model_size,
                    "device": profile.device,
                    "compute_type": profile.compute_type,
                },
            )
            model = _MODEL_CACHE.get(profile)
            batched_pipe = BatchedInferencePipeline(model=model) if profile.use_batched else None

            strict_zero_drop = bool(job.get("strict_zero_drop", True))
            detect_gender = bool(job.get("detect_gender", False))
            gender_detector = get_gender_detector() if detect_gender else None
            if gender_detector is not None:
                gender_detector.preload()
            req_lang = None if job.get("language") in (None, "", "auto") else job["language"]
            detected_lang = job.get("detected_language") or req_lang

            # Reconstruct tail words if resuming mid-job
            prev_segments = self.store.get_segments(job_id)
            prev_tail_words: list[dict[str, Any]] = []
            if prev_segments:
                for s in prev_segments[-3:]:
                    prev_tail_words.extend(s.get("words", []))
                prev_tail_words = prev_tail_words[-12:]

            already_done_sec = sum(
                (c["keep_end_sec"] - c["keep_start_sec"])
                for c in existing_chunks
                if c["status"] == "done"
            )
            completed_count = sum(1 for c in existing_chunks if c["status"] == "done")
            session_audio_sec = 0.0
            session_start_t = time.monotonic()

            self.store.update_job(job_id, status="running", stage="transcribing")
            self._emit(job_id, "status", {"status": "running", "stage": "transcribing"})

            for chunk in existing_chunks:
                if cancel_event.is_set():
                    raise InterruptedError("Paused by user")
                if chunk["status"] == "done":
                    continue

                c_idx = int(chunk["chunk_index"])
                c_start = float(chunk["start_sec"])
                c_end = float(chunk["end_sec"])
                keep_start = float(chunk["keep_start_sec"])
                keep_end = float(chunk["keep_end_sec"])

                audio_slice = read_wav_slice(wav_path, c_start, c_end)
                if len(audio_slice) == 0:
                    self.store.mark_chunk_done(job_id, c_idx, [])
                    completed_count += 1
                    continue

                if batched_pipe is not None:
                    subclips = build_non_dropping_subclips(
                        audio_slice,
                        sr=SAMPLE_RATE,
                        max_sec=profile.subclip_max_sec,
                        overlap_sec=1.5,
                    )
                    clip_arg = [{"start": s["start"], "end": s["end"]} for s in subclips]
                    seg_gen, info = batched_pipe.transcribe(
                        audio_slice,
                        language=detected_lang,
                        beam_size=profile.beam_size,
                        best_of=profile.best_of,
                        repetition_penalty=1.08,
                        no_repeat_ngram_size=3,
                        compression_ratio_threshold=2.6 if strict_zero_drop else 2.4,
                        log_prob_threshold=None if strict_zero_drop else -1.0,
                        no_speech_threshold=0.95 if strict_zero_drop else 0.7,
                        without_timestamps=False,
                        word_timestamps=True,
                        clip_timestamps=clip_arg,
                        batch_size=profile.batch_size,
                    )
                else:
                    seg_gen, info = model.transcribe(
                        audio_slice,
                        language=detected_lang,
                        beam_size=profile.beam_size,
                        best_of=profile.best_of,
                        repetition_penalty=1.08,
                        no_repeat_ngram_size=3,
                        compression_ratio_threshold=2.6 if strict_zero_drop else 2.4,
                        log_prob_threshold=None if strict_zero_drop else -1.0,
                        no_speech_threshold=0.95 if strict_zero_drop else 0.7,
                        condition_on_previous_text=False,
                        word_timestamps=True,
                        vad_filter=not strict_zero_drop,
                        vad_parameters=(
                            {
                                "threshold": 0.25,
                                "min_speech_duration_ms": 100,
                                "min_silence_duration_ms": 1000,
                                "speech_pad_ms": 400,
                            }
                            if not strict_zero_drop
                            else None
                        ),
                        hallucination_silence_threshold=2.0,
                    )

                if not detected_lang and getattr(info, "language", None):
                    detected_lang = info.language
                    self.store.update_job(job_id, detected_language=detected_lang)

                raw_list = list(seg_gen)
                if cancel_event.is_set():
                    raise InterruptedError("Paused by user")

                clean_segs, prev_tail_words = _extract_segments_from_result(
                    raw_list,
                    chunk_offset_sec=c_start,
                    keep_start_sec=keep_start,
                    keep_end_sec=keep_end,
                    prev_tail_words=prev_tail_words,
                )
                if gender_detector is not None and clean_segs:
                    tag_segments_with_gender(
                        clean_segs,
                        audio_slice,
                        chunk_offset_sec=c_start,
                        sr=SAMPLE_RATE,
                        detector=gender_detector,
                    )
                saved_segs = self.store.mark_chunk_done(job_id, c_idx, clean_segs)

                completed_count += 1
                chunk_kept_dur = max(0.1, keep_end - keep_start)
                already_done_sec += chunk_kept_dur
                session_audio_sec += max(0.1, c_end - c_start)
                elapsed = max(0.1, time.monotonic() - session_start_t)
                speed_factor = round(session_audio_sec / elapsed, 2)
                remaining_sec = max(0.0, duration_sec - already_done_sec)
                eta_sec = round(remaining_sec / speed_factor, 1) if speed_factor > 0 else None
                progress = min(0.999, base_progress + (1.0 - base_progress) * (already_done_sec / max(1.0, duration_sec)))

                self.store.update_job(
                    job_id,
                    progress=round(progress, 4),
                    processed_sec=round(already_done_sec, 2),
                    speed_factor=speed_factor,
                    eta_sec=eta_sec,
                    completed_chunks=completed_count,
                )
                self._emit(
                    job_id,
                    "segments",
                    {
                        "chunk_index": c_idx,
                        "completed_chunks": completed_count,
                        "total_chunks": total_chunks,
                        "progress": round(progress, 4),
                        "processed_sec": round(already_done_sec, 2),
                        "duration_sec": round(duration_sec, 2),
                        "speed_factor": speed_factor,
                        "eta_sec": eta_sec,
                        "detected_language": detected_lang,
                        "segments": saved_segs,
                    },
                )

            self.store.update_job(
                job_id,
                status="completed",
                stage="completed",
                progress=1.0,
                processed_sec=round(duration_sec, 2),
                eta_sec=0.0,
                completed_chunks=total_chunks,
            )
            self._emit(
                job_id,
                "completed",
                {
                    "status": "completed",
                    "progress": 1.0,
                    "duration_sec": round(duration_sec, 2),
                    "detected_language": detected_lang,
                },
            )

        except InterruptedError:
            self.store.update_job(job_id, status="paused", stage="paused")
            self._emit(job_id, "paused", {"status": "paused"})
        except Exception as exc:
            self.store.update_job(
                job_id,
                status="error",
                stage="error",
                error_message=str(exc),
            )
            self._emit(job_id, "error", {"status": "error", "error": str(exc)})
        finally:
            with self._lock:
                self._cancel_events.pop(job_id, None)
