"""FastAPI server for long-form Whisper transcription with chunked uploads, SSE, and range playback."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import re
import shutil
import string
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from .audio_pipeline import (
    MEDIA_EXTENSIONS,
    list_media_files_in_dir,
    natural_sort_key,
    resolve_media_path,
)
from .exporters import export_csv, export_json, export_srt, export_txt, export_vtt
from .hardware import detect_hardware, hardware_summary, resolve_profile
from .ocr_pipeline import extract_preview_frame
from .storage import TranscriptStore
from .transcriber import JobRunner

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
WORK_DIR = DATA_DIR / "work"
DB_PATH = DATA_DIR / "transcripts.db"
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"

store = TranscriptStore(DB_PATH)
runner = JobRunner(store, WORK_DIR)


@asynccontextmanager
async def lifespan(app: FastAPI):
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    store.reset_incomplete_jobs_on_startup()
    yield


app = FastAPI(title="VANTA Whisper Long-Form Studio", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class LocalJobRequest(BaseModel):
    file_path: str
    folder_mode: str = "merge"  # "merge" | "queue"
    language: str = "auto"
    preset: str = "auto"
    model_size: str | None = None
    device: str | None = None
    compute_type: str | None = None
    beam_size: int | None = None
    use_batched: bool | None = None
    batch_size: int | None = None
    strict_zero_drop: bool = True
    isolate_bgm: bool = False
    demucs_model: str = "htdemucs"
    detect_gender: bool = False
    job_type: str = "transcribe"
    ocr_profile: str = "balanced"
    ocr_lang: str = "ch"
    ocr_fps: float = 2.0
    ocr_conf_thresh: float = 0.55
    ocr_roi: dict[str, float] | None = None


class UploadCompleteRequest(BaseModel):
    upload_id: str
    filename: str
    language: str = "auto"
    preset: str = "auto"
    model_size: str | None = None
    device: str | None = None
    compute_type: str | None = None
    beam_size: int | None = None
    use_batched: bool | None = None
    batch_size: int | None = None
    strict_zero_drop: bool = True
    isolate_bgm: bool = False
    demucs_model: str = "htdemucs"
    detect_gender: bool = False
    job_type: str = "transcribe"
    ocr_profile: str = "balanced"
    ocr_lang: str = "ch"
    ocr_fps: float = 2.0
    ocr_conf_thresh: float = 0.55
    ocr_roi: dict[str, float] | None = None


class SegmentPatchRequest(BaseModel):
    text: str | None = None
    start_sec: float | None = None
    end_sec: float | None = None


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", Path(name).name).strip()
    return cleaned or "media.mp4"


def _build_and_start_job(
    filename: str,
    source_path: Path,
    language: str,
    preset: str,
    model_size: str | None,
    device: str | None,
    compute_type: str | None,
    beam_size: int | None,
    use_batched: bool | None,
    batch_size: int | None,
    strict_zero_drop: bool,
    isolate_bgm: bool = False,
    demucs_model: str = "htdemucs",
    detect_gender: bool = False,
    job_type: str = "transcribe",
    ocr_profile: str = "balanced",
    ocr_lang: str = "ch",
    ocr_fps: float = 2.0,
    ocr_conf_thresh: float = 0.55,
    ocr_roi: dict[str, float] | None = None,
) -> dict[str, Any]:
    hw = detect_hardware()
    profile = resolve_profile(
        hw,
        preset=preset,
        model_size=model_size,
        device=device,
        compute_type=compute_type,
        beam_size=beam_size,
        use_batched=use_batched,
        batch_size=batch_size,
    )
    job_id = uuid.uuid4().hex[:12]
    config = {
        "preset": profile.tier,
        "model_size": profile.model_size,
        "device": profile.device,
        "compute_type": profile.compute_type,
        "cpu_threads": profile.cpu_threads,
        "beam_size": profile.beam_size,
        "use_batched": profile.use_batched,
        "batch_size": profile.batch_size,
        "chunk_target_sec": profile.chunk_target_sec,
        "subclip_max_sec": profile.subclip_max_sec,
        "overlap_sec": profile.overlap_sec,
        "isolate_bgm": isolate_bgm,
        "demucs_model": demucs_model,
        "detect_gender": detect_gender,
        "job_type": job_type,
        "ocr_profile": ocr_profile,
        "ocr_lang": ocr_lang,
        "ocr_fps": ocr_fps,
        "ocr_conf_thresh": ocr_conf_thresh,
        "ocr_roi": ocr_roi or {"x1": 0.05, "x2": 0.95, "y1": 0.70, "y2": 0.95},
    }
    display_model = (
        f"PaddleOCR-{ocr_profile}"
        if job_type == "ocr"
        else profile.model_size
    )
    job = store.create_job(
        job_id=job_id,
        filename=filename,
        source_path=str(source_path),
        language=ocr_lang if job_type == "ocr" else (language or "auto"),
        model_size=display_model,
        preset=profile.tier,
        strict_zero_drop=strict_zero_drop,
        config=config,
        isolate_bgm=isolate_bgm,
        demucs_model=demucs_model,
        detect_gender=detect_gender,
        job_type=job_type,
    )
    runner.start_job(job_id, profile)
    return job


@app.get("/api/system")
def api_system() -> dict[str, Any]:
    hw = detect_hardware()
    return hardware_summary(hw)


@app.get("/api/stats")
def api_stats() -> dict[str, Any]:
    jobs = store.list_jobs(limit=5000)
    total_dur = sum(float(j.get("duration_sec") or 0.0) for j in jobs)
    completed = [j for j in jobs if j.get("status") == "completed"]
    active = [j for j in jobs if j.get("status") in ("queued", "extracting", "running")]
    bgm_count = sum(1 for j in jobs if j.get("isolate_bgm") or j.get("vocals_path"))
    ocr_count = sum(1 for j in jobs if j.get("job_type") == "ocr")
    speeds = [float(j["speed_factor"]) for j in completed if j.get("speed_factor")]
    avg_speed = round(sum(speeds) / len(speeds), 2) if speeds else 0.0
    return {
        "total_jobs": len(jobs),
        "completed_jobs": len(completed),
        "active_jobs": len(active),
        "bgm_isolated_jobs": bgm_count,
        "ocr_jobs": ocr_count,
        "total_duration_sec": round(total_dur, 1),
        "avg_speed_factor": avg_speed,
    }


@app.get("/api/ocr/preview")
def api_ocr_preview(path: str = Query(...), t: float = Query(default=10.0)) -> Response:
    """Return a JPEG preview frame so the user can visually align the OCR subtitle box."""
    try:
        jpg_bytes, width, height, duration = extract_preview_frame(path, timestamp_sec=t)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=jpg_bytes,
        media_type="image/jpeg",
        headers={
            "X-Video-Width": str(width),
            "X-Video-Height": str(height),
            "X-Video-Duration": str(duration),
        },
    )


@app.get("/api/fs/browse")
def api_browse_fs(path: str = Query(default="")) -> dict[str, Any]:
    """Browse local drives, folders, and supported media files for easy selection."""
    cleaned = path.strip().strip('"').strip("'")
    if not cleaned:
        shortcuts: list[dict[str, str]] = []
        home = Path.home()
        for folder_name in ("Videos", "Downloads", "Desktop", "Documents"):
            p = home / folder_name
            if p.exists() and p.is_dir():
                shortcuts.append({"name": folder_name, "path": str(p)})
        if os.name == "nt":
            for letter in string.ascii_uppercase:
                drive = Path(f"{letter}:\\")
                if drive.exists():
                    shortcuts.append({"name": f"Drive ({letter}:)", "path": str(drive)})
        else:
            shortcuts.append({"name": "/", "path": "/"})
        return {"current": "", "parent": "", "dirs": shortcuts, "files": []}

    target = Path(cleaned)
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=400, detail=f"Directory not found: {cleaned}")

    dirs: list[dict[str, str]] = []
    files: list[dict[str, Any]] = []
    try:
        entries = list(target.iterdir())
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    for entry in entries:
        try:
            if entry.is_dir():
                dirs.append({"name": entry.name, "path": str(entry)})
            elif entry.is_file() and entry.suffix.lower() in MEDIA_EXTENSIONS:
                files.append(
                    {
                        "name": entry.name,
                        "path": str(entry),
                        "size_bytes": entry.stat().st_size,
                    }
                )
        except OSError:
            continue

    dirs.sort(key=lambda d: natural_sort_key(d["name"]))
    files.sort(key=lambda f: natural_sort_key(f["name"]))
    parent = str(target.parent) if target.parent != target else ""
    return {
        "current": str(target),
        "parent": parent,
        "dirs": dirs,
        "files": files,
    }


@app.post("/api/upload/init")
def api_upload_init(filename: str = Form(...)) -> dict[str, str]:
    upload_id = uuid.uuid4().hex[:16]
    target_dir = UPLOADS_DIR / upload_id
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_filename(filename)
    part_path = target_dir / safe_name
    part_path.touch()
    return {"upload_id": upload_id, "filename": safe_name}


@app.post("/api/upload/chunk")
async def api_upload_chunk(
    upload_id: str = Form(...),
    filename: str = Form(...),
    chunk: UploadFile = File(...),
) -> dict[str, Any]:
    target_dir = UPLOADS_DIR / re.sub(r"[^a-zA-Z0-9_-]", "", upload_id)
    if not target_dir.exists():
        raise HTTPException(status_code=404, detail="Upload session not found")
    safe_name = _safe_filename(filename)
    part_path = target_dir / safe_name

    written = 0
    with part_path.open("ab") as out:
        while True:
            buf = await chunk.read(1024 * 1024)
            if not buf:
                break
            out.write(buf)
            written += len(buf)
    return {"written_bytes": written, "total_bytes": part_path.stat().st_size}


def _start_job_from_request(req: LocalJobRequest | UploadCompleteRequest, filename: str, source_path: Path) -> dict[str, Any]:
    return _build_and_start_job(
        filename=filename,
        source_path=source_path,
        language=req.language,
        preset=req.preset,
        model_size=req.model_size,
        device=req.device,
        compute_type=req.compute_type,
        beam_size=req.beam_size,
        use_batched=req.use_batched,
        batch_size=req.batch_size,
        strict_zero_drop=req.strict_zero_drop,
        isolate_bgm=req.isolate_bgm,
        demucs_model=req.demucs_model,
        detect_gender=req.detect_gender,
        job_type=req.job_type,
        ocr_profile=req.ocr_profile,
        ocr_lang=req.ocr_lang,
        ocr_fps=req.ocr_fps,
        ocr_conf_thresh=req.ocr_conf_thresh,
        ocr_roi=req.ocr_roi,
    )


@app.post("/api/upload/complete")
def api_upload_complete(req: UploadCompleteRequest) -> dict[str, Any]:
    target_dir = UPLOADS_DIR / re.sub(r"[^a-zA-Z0-9_-]", "", req.upload_id)
    safe_name = _safe_filename(req.filename)
    source_path = target_dir / safe_name
    if not source_path.exists():
        raise HTTPException(status_code=404, detail="Uploaded file missing")
    return _start_job_from_request(req, safe_name, source_path)


@app.post("/api/jobs/local")
def api_create_local_job(req: LocalJobRequest) -> dict[str, Any]:
    resolved = resolve_media_path(req.file_path)
    if resolved is None:
        raise HTTPException(
            status_code=400,
            detail=f"Path not found: {req.file_path}",
        )

    if resolved.is_dir():
        media_files = list_media_files_in_dir(resolved)
        if not media_files:
            raise HTTPException(
                status_code=400,
                detail=f"No supported video or audio files found in folder: {resolved}",
            )
        if req.folder_mode == "queue":
            jobs_created = [
                _start_job_from_request(req, f"{resolved.name} / {f.name}", f)
                for f in media_files
            ]
            return {"jobs": jobs_created, "job": jobs_created[0], "mode": "queue"}

        merged_job = _start_job_from_request(req, f"{resolved.name} ({len(media_files)} files)", resolved)
        return {"jobs": [merged_job], "job": merged_job, "mode": "merge"}

    job = _start_job_from_request(req, resolved.name, resolved)
    return {"jobs": [job], "job": job, "mode": "file"}


@app.get("/api/jobs")
def api_list_jobs(limit: int = Query(default=2000, ge=1, le=10000)) -> list[dict[str, Any]]:
    return store.list_jobs(limit=limit)


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str) -> dict[str, Any]:
    job = store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    segments = store.get_segments(job_id)
    return {"job": job, "segments": segments}


@app.post("/api/jobs/pause-all")
def api_pause_all_jobs() -> dict[str, int]:
    jobs = store.list_jobs(limit=10000)
    pausing = 0
    for job in jobs:
        if job.get("status") in ("queued", "extracting", "running"):
            runner.cancel_job(job["id"])
            pausing += 1
    return {"pausing": pausing}


@app.post("/api/jobs/{job_id}/pause")
def api_pause_job(job_id: str) -> dict[str, str]:
    job = store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    runner.cancel_job(job_id)
    return {"status": "pausing"}


@app.post("/api/jobs/{job_id}/resume")
def api_resume_job(job_id: str) -> dict[str, str]:
    job = store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if runner.is_running(job_id):
        return {"status": "already_running"}

    cfg = job.get("config", {})
    hw = detect_hardware()
    profile = resolve_profile(
        hw,
        preset=cfg.get("preset", job["preset"]),
        model_size=cfg.get("model_size", job["model_size"]),
        device=cfg.get("device"),
        compute_type=cfg.get("compute_type"),
        beam_size=cfg.get("beam_size"),
        use_batched=cfg.get("use_batched"),
        batch_size=cfg.get("batch_size"),
    )
    runner.start_job(job_id, profile)
    return {"status": "resumed"}


def _cleanup_job_files(job: dict[str, Any]) -> None:
    job_id = job["id"]
    work_path = WORK_DIR / job_id
    if work_path.exists():
        shutil.rmtree(work_path, ignore_errors=True)

    # Clean up uploaded copy if stored under data/uploads
    src = Path(job["source_path"])
    try:
        if UPLOADS_DIR.resolve() in src.resolve().parents:
            shutil.rmtree(src.parent, ignore_errors=True)
    except Exception:
        pass


@app.delete("/api/jobs")
def api_delete_all_jobs() -> dict[str, int]:
    jobs = store.list_jobs(limit=10000)
    deleted = 0
    for job in jobs:
        runner.cancel_job(job["id"])
        if store.delete_job(job["id"]):
            deleted += 1
        _cleanup_job_files(job)
    return {"deleted": deleted}


@app.delete("/api/jobs/{job_id}")
def api_delete_job(job_id: str) -> dict[str, bool]:
    job = store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    runner.cancel_job(job_id)
    store.delete_job(job_id)
    _cleanup_job_files(job)
    return {"deleted": True}


@app.patch("/api/jobs/{job_id}/segments/{segment_id}")
def api_patch_segment(job_id: str, segment_id: int, req: SegmentPatchRequest) -> dict[str, Any]:
    updated = store.update_segment(
        job_id,
        segment_id,
        text=req.text,
        start_sec=req.start_sec,
        end_sec=req.end_sec,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Segment not found")
    return updated


@app.get("/api/jobs/{job_id}/events")
async def api_job_events(job_id: str, request: Request) -> EventSourceResponse:
    job = store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def on_event(payload: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, payload)

    runner.subscribe(job_id, on_event)

    async def event_generator():
        try:
            # Send initial snapshot immediately
            latest = store.get_job(job_id)
            if latest:
                yield {"event": "snapshot", "data": json.dumps(latest)}
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield {"event": msg["event"], "data": json.dumps(msg["data"], ensure_ascii=False)}
                    if msg["event"] in ("completed", "error"):
                        break
                except asyncio.TimeoutError:
                    yield {"event": "ping", "data": "{}"}
        finally:
            runner.unsubscribe(job_id, on_event)

    return EventSourceResponse(event_generator())


def _serve_range_file(media_path: Path, request: Request, download_name: str | None = None) -> Response:
    file_size = media_path.stat().st_size
    mime_type, _ = mimetypes.guess_type(str(media_path))
    mime_type = mime_type or "video/mp4"

    extra_headers: dict[str, str] = {}
    if download_name:
        extra_headers["Content-Disposition"] = f'attachment; filename="{download_name}"'

    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(media_path, media_type=mime_type, headers=extra_headers)

    match = re.match(r"bytes=(\d*)-(\d*)", range_header)
    if not match:
        raise HTTPException(status_code=416, detail="Invalid Range header")

    start = int(match.group(1)) if match.group(1) else 0
    end = int(match.group(2)) if match.group(2) else min(file_size - 1, start + 4 * 1024 * 1024 - 1)
    end = min(end, file_size - 1)
    if start > end or start >= file_size:
        raise HTTPException(status_code=416, detail="Requested range not satisfiable")

    chunk_len = end - start + 1

    def file_iterator():
        with media_path.open("rb") as f:
            f.seek(start)
            remaining = chunk_len
            while remaining > 0:
                data = f.read(min(262144, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    headers = {
        **extra_headers,
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_len),
    }
    return StreamingResponse(file_iterator(), status_code=206, headers=headers, media_type=mime_type)


@app.get("/api/jobs/{job_id}/media")
def api_stream_media(job_id: str, request: Request) -> Response:
    """Serve source video/audio with HTTP 206 byte-range seeking for multi-hour playback."""
    job = store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    media_path = Path(job["source_path"])
    if media_path.is_dir():
        merged_mp4 = WORK_DIR / job_id / "merged.mp4"
        wav_fallback = WORK_DIR / job_id / "audio_16k.wav"
        media_path = merged_mp4 if merged_mp4.exists() else (wav_fallback if wav_fallback.exists() else WORK_DIR / job_id / "vocals.wav")
    if not media_path.exists() or not media_path.is_file():
        raise HTTPException(status_code=404, detail="Media file not found")
    return _serve_range_file(media_path, request)


@app.get("/api/jobs/{job_id}/stem/{stem_name}")
def api_stream_stem(
    job_id: str,
    stem_name: str,
    request: Request,
    download: int = Query(default=0),
) -> Response:
    """Stream or download Demucs-isolated vocals.wav or bgm.wav stem."""
    if stem_name not in ("vocals", "bgm"):
        raise HTTPException(status_code=400, detail="Stem must be 'vocals' or 'bgm'")
    job = store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    raw_path = job.get(f"{stem_name}_path")
    stem_path = Path(raw_path) if raw_path else (WORK_DIR / job_id / f"{stem_name}.wav")
    if not stem_path.exists() or not stem_path.is_file():
        raise HTTPException(status_code=404, detail=f"{stem_name} stem not available for this job")

    dl_name = f"{Path(job['filename']).stem}_{stem_name}.wav" if download else None
    return _serve_range_file(stem_path, request, download_name=dl_name)


@app.get("/api/jobs/{job_id}/export/{fmt}")
def api_export(job_id: str, fmt: str) -> PlainTextResponse:
    job = store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    segments = store.get_segments(job_id)
    stem = Path(job["filename"]).stem

    fmt_l = fmt.lower()
    if fmt_l == "srt":
        content, ext, media = export_srt(segments), "srt", "application/x-subrip; charset=utf-8"
    elif fmt_l == "vtt":
        content, ext, media = export_vtt(segments), "vtt", "text/vtt; charset=utf-8"
    elif fmt_l == "txt":
        content, ext, media = export_txt(segments, with_timestamps=False), "txt", "text/plain; charset=utf-8"
    elif fmt_l == "txt_ts":
        content, ext, media = export_txt(segments, with_timestamps=True), "timestamps.txt", "text/plain; charset=utf-8"
    elif fmt_l == "json":
        content, ext, media = export_json(job, segments), "json", "application/json; charset=utf-8"
    elif fmt_l == "csv":
        content, ext, media = export_csv(segments), "csv", "text/csv; charset=utf-8"
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported export format: {fmt}")

    headers = {"Content-Disposition": f'attachment; filename="{stem}.{ext}"'}
    return PlainTextResponse(content=content, media_type=media, headers=headers)


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
