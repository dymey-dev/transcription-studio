"""Subtitle and transcript exporters (SRT, VTT, TXT, Timestamped TXT, JSON, CSV)."""

from __future__ import annotations

import csv
import io
import json
from typing import Any


def format_timestamp(seconds: float, sep: str = ",") -> str:
    """Format seconds as HH:MM:SS,mmm (SRT) or HH:MM:SS.mmm (VTT)."""
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def export_srt(segments: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        start = format_timestamp(seg["start_sec"], ",")
        end = format_timestamp(max(seg["end_sec"], seg["start_sec"] + 0.05), ",")
        text = seg["text"].strip()
        lines.append(f"{idx}\n{start} --> {end}\n{text}\n")
    return "\n".join(lines)


def export_vtt(segments: list[dict[str, Any]]) -> str:
    lines: list[str] = ["WEBVTT\n"]
    for idx, seg in enumerate(segments, start=1):
        start = format_timestamp(seg["start_sec"], ".")
        end = format_timestamp(max(seg["end_sec"], seg["start_sec"] + 0.05), ".")
        text = seg["text"].strip()
        lines.append(f"{idx}\n{start} --> {end}\n{text}\n")
    return "\n".join(lines)


def export_txt(segments: list[dict[str, Any]], with_timestamps: bool = False) -> str:
    if not with_timestamps:
        return "\n".join(seg["text"].strip() for seg in segments if seg["text"].strip())
    lines = []
    for seg in segments:
        start = format_timestamp(seg["start_sec"], ".")
        end = format_timestamp(seg["end_sec"], ".")
        lines.append(f"[{start} -> {end}] {seg['text'].strip()}")
    return "\n".join(lines)


def export_json(job: dict[str, Any], segments: list[dict[str, Any]]) -> str:
    payload = {
        "job_id": job["id"],
        "filename": job["filename"],
        "duration_sec": job["duration_sec"],
        "language": job.get("detected_language") or job.get("language"),
        "model_size": job["model_size"],
        "strict_zero_drop": job["strict_zero_drop"],
        "segment_count": len(segments),
        "segments": [
            {
                "id": seg.get("id"),
                "start": seg["start_sec"],
                "end": seg["end_sec"],
                "text": seg["text"].strip(),
                "gender": seg.get("gender"),
                "words": seg.get("words", []),
            }
            for seg in segments
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def export_csv(segments: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["index", "start_sec", "end_sec", "start_tc", "end_tc", "text"])
    for idx, seg in enumerate(segments, start=1):
        writer.writerow(
            [
                idx,
                f"{seg['start_sec']:.3f}",
                f"{seg['end_sec']:.3f}",
                format_timestamp(seg["start_sec"], "."),
                format_timestamp(seg["end_sec"], "."),
                seg["text"].strip(),
            ]
        )
    return buf.getvalue()
