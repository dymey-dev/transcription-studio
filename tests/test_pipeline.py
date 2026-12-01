"""End-to-end verification tests for VANTA Whisper Long-Form Studio."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.audio_pipeline import (
    SAMPLE_RATE,
    build_non_dropping_subclips,
    plan_zero_drop_chunks,
)
from backend.exporters import export_csv, export_json, export_srt, export_txt, export_vtt
from backend.gender_detector import get_gender_detector, normalize_wav2vec2, tag_segments_with_gender
from backend.hardware import detect_hardware, resolve_profile
from backend.main import app
from backend.storage import TranscriptStore
from backend.transcriber import JobRunner, _extract_segments_from_result


def _write_wav(path: Path, samples: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_hardware_profiles() -> None:
    hw = detect_hardware()
    assert hw.physical_cores >= 1
    assert hw.total_ram_gb > 0
    for tier in ("low", "balanced", "high"):
        prof = resolve_profile(hw, preset=tier)
        assert prof.tier == tier
        assert prof.beam_size >= 1
        assert prof.compute_type in ("int8", "int8_float16", "float16", "float32", "int8_float32")


def test_zero_drop_chunk_planning_pause_and_overlap() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "test.wav"
        # Build 95s audio:
        # 0-38s: tone/speech-like noise
        # 38-40s: quiet pause (should split cleanly near 39s when target=40s)
        # 40-95s: continuous non-stop signal across 80s target (should force overlap split)
        t = np.linspace(0, 95, 95 * SAMPLE_RATE, endpoint=False)
        sig = 0.25 * np.sin(2 * np.pi * 220 * t)
        sig[38 * SAMPLE_RATE : 40 * SAMPLE_RATE] = 0.0001  # -80 dBFS quiet valley
        _write_wav(wav_path, sig)

        chunks = plan_zero_drop_chunks(
            wav_path,
            target_sec=40.0,
            search_window_sec=6.0,
            overlap_sec=4.0,
        )
        assert len(chunks) >= 2
        # Verify complete timeline coverage with zero gaps
        assert chunks[0]["keep_start_sec"] == 0.0
        assert round(chunks[-1]["keep_end_sec"], 2) == 95.0
        for i in range(len(chunks) - 1):
            assert abs(chunks[i]["keep_end_sec"] - chunks[i + 1]["keep_start_sec"]) < 0.01
            # Chunk physical audio spans must touch or overlap
            assert chunks[i]["end_sec"] >= chunks[i + 1]["start_sec"]

        # Verify subclip builder covers entire slice with <= 28s windows
        slice_audio = sig[: 65 * SAMPLE_RATE].astype(np.float32)
        subclips = build_non_dropping_subclips(slice_audio, max_sec=28.0, overlap_sec=1.5)
        assert len(subclips) >= 3
        for sc in subclips:
            assert (sc["end"] - sc["start"]) <= 28.0 + 2.0


def test_overlap_word_deduplication_preserves_repeats() -> None:
    # Previous chunk ended at keep_end=10.0 with "hello world"
    prev_tail = [
        {"word": " hello", "start": 9.1, "end": 9.5, "probability": 0.99},
        {"word": " world", "start": 9.6, "end": 9.95, "probability": 0.99},
    ]
    # Next chunk starts at offset=8.0, keep_start=10.0, keep_end=20.0
    # Word 0 (" world" at 9.62->9.96) is an acoustic duplicate; Word 1-2 (" no", " no") are genuine repeats!
    fake_seg = SimpleNamespace(
        start=1.6,
        end=4.0,
        text=" world no no",
        avg_logprob=-0.2,
        no_speech_prob=0.01,
        words=[
            SimpleNamespace(word=" world", start=1.62, end=1.96, probability=0.98),
            SimpleNamespace(word=" no", start=2.1, end=2.35, probability=0.97),
            SimpleNamespace(word=" no", start=2.55, end=2.85, probability=0.97),
        ],
    )
    segs, _ = _extract_segments_from_result(
        [fake_seg],
        chunk_offset_sec=8.0,
        keep_start_sec=10.0,
        keep_end_sec=20.0,
        prev_tail_words=prev_tail,
    )
    assert len(segs) == 1
    assert segs[0]["text"] == "no no"
    assert len(segs[0]["words"]) == 2
    assert segs[0]["start_sec"] == 10.1


def test_exporters() -> None:
    segs = [
        {"id": 1, "start_sec": 0.5, "end_sec": 2.25, "text": "Hello world", "words": []},
        {"id": 2, "start_sec": 3.0, "end_sec": 5.5, "text": "សួស្តីកម្ពុជា", "words": []},
    ]
    job = {
        "id": "j1",
        "filename": "demo.mp4",
        "duration_sec": 6.0,
        "detected_language": "km",
        "model_size": "tiny",
        "strict_zero_drop": True,
    }
    assert "00:00:00,500 --> 00:00:02,250" in export_srt(segs)
    assert "WEBVTT" in export_vtt(segs)
    assert "[00:00:03.000 -> 00:00:05.500] សួស្តីកម្ពុជា" in export_txt(segs, with_timestamps=True)
    parsed = json.loads(export_json(job, segs))
    assert parsed["segment_count"] == 2
    assert "start_tc,end_tc,text" in export_csv(segs)


def test_real_whisper_end_to_end_and_api() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        speech_wav = tmp_dir / "speech.wav"
        video_mp4 = tmp_dir / "speech.mp4"

        # Generate real spoken English audio using Windows SAPI via PowerShell so Whisper transcribes actual words
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.SetOutputToWaveFile('{speech_wav}'); "
            "$s.Speak('Testing long form transcription accuracy. Every single word must appear with exact timestamps.'); "
            "$s.Dispose();"
        )
        res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, text=True)
        assert res.returncode == 0 and speech_wav.exists(), f"TTS failed: {res.stderr}"

        # Mux into a real MP4 video with FFmpeg
        ff = subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=320x240:r=10",
                "-i", str(speech_wav), "-shortest", "-c:v", "libx264", "-tune", "stillimage",
                "-c:a", "aac", str(video_mp4),
            ],
            capture_output=True,
            text=True,
        )
        assert ff.returncode == 0 and video_mp4.exists(), f"FFmpeg mux failed: {ff.stderr}"

        # Run JobRunner with cached tiny model
        store = TranscriptStore(tmp_dir / "test.db")
        runner = JobRunner(store, tmp_dir / "work")
        hw = detect_hardware()
        profile = resolve_profile(hw, preset="low", model_size="tiny", use_batched=False, beam_size=1)
        job_id = "e2e_test"
        store.create_job(
            job_id=job_id,
            filename="speech.mp4",
            source_path=str(video_mp4),
            language="en",
            model_size="tiny",
            preset="low",
            strict_zero_drop=True,
            config={},
        )
        runner.start_job(job_id, profile)

        deadline = time.time() + 90
        final_job = None
        while time.time() < deadline:
            j = store.get_job(job_id)
            if j and j["status"] in ("completed", "error"):
                final_job = j
                break
            time.sleep(0.3)

        assert final_job is not None, "Job timed out"
        assert final_job["status"] == "completed", f"Job failed: {final_job.get('error_message')}"
        segs = store.get_segments(job_id)
        full_text = " ".join(s["text"] for s in segs).lower()
        print("Transcribed E2E text:", full_text)
        assert "transcription" in full_text or "testing" in full_text
        assert "timestamps" in full_text or "exact" in full_text
        assert all(s["words"] for s in segs), "Word timestamps missing!"
        assert all(0.0 <= s["start_sec"] <= s["end_sec"] <= final_job["duration_sec"] + 0.5 for s in segs)

        # Also test BatchedInferencePipeline mode with explicit zero-drop clip_timestamps
        batched_profile = resolve_profile(hw, preset="balanced", model_size="tiny", use_batched=True, beam_size=1, batch_size=2)
        b_job_id = "e2e_batched"
        store.create_job(
            job_id=b_job_id,
            filename="speech.mp4",
            source_path=str(video_mp4),
            language="en",
            model_size="tiny",
            preset="balanced",
            strict_zero_drop=True,
            config={},
        )
        runner.start_job(b_job_id, batched_profile)
        deadline2 = time.time() + 90
        b_job = None
        while time.time() < deadline2:
            j = store.get_job(b_job_id)
            if j and j["status"] in ("completed", "error"):
                b_job = j
                break
            time.sleep(0.3)
        assert b_job is not None and b_job["status"] == "completed", f"Batched job failed: {b_job}"
        b_segs = store.get_segments(b_job_id)
        b_text = " ".join(s["text"] for s in b_segs).lower()
        print("Transcribed Batched E2E text:", b_text)
        assert "transcription" in b_text and ("timestamps" in b_text or "time stamps" in b_text)
        assert all(s["words"] for s in b_segs)


def test_fastapi_endpoints() -> None:
    client = TestClient(app)
    r_sys = client.get("/api/system")
    assert r_sys.status_code == 200
    data = r_sys.json()
    assert "hardware" in data and "presets" in data

    # Chunked upload init -> chunk -> verify
    init_res = client.post("/api/upload/init", data={"filename": "sample_clip.mp4"})
    assert init_res.status_code == 200
    up = init_res.json()
    chunk_res = client.post(
        "/api/upload/chunk",
        data={"upload_id": up["upload_id"], "filename": up["filename"]},
        files={"chunk": ("sample_clip.mp4", b"0" * 1024, "application/octet-stream")},
    )
    assert chunk_res.status_code == 200
    assert chunk_res.json()["total_bytes"] == 1024

    # Clean up test upload artifact
    from backend.main import UPLOADS_DIR
    import shutil
    shutil.rmtree(UPLOADS_DIR / up["upload_id"], ignore_errors=True)

    # Test /api/stats
    r_stats = client.get("/api/stats")
    assert r_stats.status_code == 200
    assert "total_jobs" in r_stats.json() and "ocr_jobs" in r_stats.json()

    ep1 = Path(r"C:\Users\Dymey-DEV\Videos\Hongguo\test\第001集.mp4")
    if ep1.exists():
        prev_res = client.get("/api/ocr/preview", params={"path": str(ep1), "t": 15.0})
        assert prev_res.status_code == 200
        assert prev_res.headers.get("content-type") == "image/jpeg"
        assert len(prev_res.content) > 1000

    # Test /api/fs/browse on root & on a temporary folder
    b_root = client.get("/api/fs/browse")
    assert b_root.status_code == 200 and len(b_root.json()["dirs"]) > 0
    with tempfile.TemporaryDirectory() as tmp_browse:
        sample_media = Path(tmp_browse) / "episode_01.mp4"
        sample_media.write_bytes(b"\x00")
        b_dir = client.get("/api/fs/browse", params={"path": tmp_browse})
        assert b_dir.status_code == 200
        assert any(f["name"] == "episode_01.mp4" for f in b_dir.json()["files"])


def test_folder_merge_audio_concat() -> None:
    from backend.audio_pipeline import extract_concat_audio_16k_wav, list_media_files_in_dir
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        f1 = tmp_dir / "ep001.wav"
        f2 = tmp_dir / "ep002.wav"
        _write_wav(f1, np.zeros(SAMPLE_RATE * 2, dtype=np.float32))
        _write_wav(f2, np.zeros(SAMPLE_RATE * 3, dtype=np.float32))
        files = list_media_files_in_dir(tmp_dir)
        assert [p.name for p in files] == ["ep001.wav", "ep002.wav"]
        merged = tmp_dir / "merged.wav"
        dur = extract_concat_audio_16k_wav(files, merged)
        assert abs(dur - 5.0) < 0.05


def test_demucs_isolation_and_whisper_pipeline() -> None:
    """Verify chunked Demucs separates Vocals & BGM stems and preserves exact duration."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        speech_wav = tmp_dir / "speech.wav"
        mix_wav = tmp_dir / "mix.wav"

        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.SetOutputToWaveFile('{speech_wav}'); "
            "$s.Speak('Demucs vocal isolation test.'); "
            "$s.Dispose();"
        )
        res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, text=True)
        assert res.returncode == 0 and speech_wav.exists()

        # Mix speech with a 440Hz background music sine tone via FFmpeg
        ff = subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(speech_wav),
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
                "-filter_complex", "[0:a]aresample=44100,aformat=channel_layouts=stereo[v];[1:a]volume=0.25,aformat=channel_layouts=stereo[m];[v][m]amix=inputs=2:duration=first",
                "-c:a", "pcm_s16le", str(mix_wav),
            ],
            capture_output=True,
            text=True,
        )
        assert ff.returncode == 0 and mix_wav.exists(), f"FFmpeg mix failed: {ff.stderr}"

        store = TranscriptStore(tmp_dir / "demucs.db")
        runner = JobRunner(store, tmp_dir / "work")
        hw = detect_hardware()
        profile = resolve_profile(hw, preset="low", model_size="tiny", use_batched=False, beam_size=1)
        job_id = "demucs_e2e"
        store.create_job(
            job_id=job_id,
            filename="mix.wav",
            source_path=str(mix_wav),
            language="en",
            model_size="tiny",
            preset="low",
            strict_zero_drop=True,
            config={},
            isolate_bgm=True,
            demucs_model="htdemucs",
            job_type="transcribe",
        )
        runner.start_job(job_id, profile)

        deadline = time.time() + 120
        final_job = None
        while time.time() < deadline:
            j = store.get_job(job_id)
            if j and j["status"] in ("completed", "error"):
                final_job = j
                break
            time.sleep(0.5)

        assert final_job is not None, "Demucs job timed out"
        assert final_job["status"] == "completed", f"Demucs job failed: {final_job.get('error_message')}"
        assert Path(final_job["vocals_path"]).exists()
        assert Path(final_job["bgm_path"]).exists()
        segs = store.get_segments(job_id)
        text = " ".join(s["text"] for s in segs).lower()
        print("Demucs+Whisper E2E text:", text)
        assert "vocal" in text or "isolation" in text or "demucs" in text


def test_gender_detection_onnx_tagging() -> None:
    t = np.linspace(0, 1.5, int(1.5 * SAMPLE_RATE), endpoint=False, dtype=np.float32)
    # 130 Hz fundamental + harmonics (male-like pitch) and 230 Hz (female-like pitch)
    male_wave = (0.3 * np.sin(2 * np.pi * 130 * t) + 0.15 * np.sin(2 * np.pi * 260 * t)).astype(np.float32)
    normed = normalize_wav2vec2(male_wave)
    assert abs(float(np.mean(normed))) < 1e-5
    assert abs(float(np.std(normed)) - 1.0) < 1e-3

    det = get_gender_detector()
    det.preload()
    segs = [
        {"segment_index": 0, "start_sec": 10.0, "end_sec": 11.4, "text": "Hello world", "words": []},
    ]
    tagged = tag_segments_with_gender(segs, male_wave, chunk_offset_sec=10.0, sr=SAMPLE_RATE, detector=det)
    assert tagged[0]["gender"] in ("Male", "Female")
    assert tagged[0]["text"].startswith(f"[{tagged[0]['gender']}] Hello world")


def test_paddleocr_chinese_video_pipeline() -> None:
    """Verify PaddleOCR extracts Chinese hardcoded subtitles with accurate timestamps."""
    ep1 = Path(r"C:\Users\Dymey-DEV\Videos\Hongguo\test\第001集.mp4")
    if not ep1.exists():
        print("[SKIP] test_paddleocr_chinese_video_pipeline (sample mp4 missing)")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        clip_mp4 = tmp_dir / "ch_clip.mp4"
        # Extract 6-second slice around t=12s..18s where Chinese subtitle appears
        ff = subprocess.run(
            ["ffmpeg", "-y", "-ss", "12", "-t", "6", "-i", str(ep1), "-c", "copy", str(clip_mp4)],
            capture_output=True,
            text=True,
        )
        assert ff.returncode == 0 and clip_mp4.exists(), f"Clip slice failed: {ff.stderr}"

        store = TranscriptStore(tmp_dir / "ocr.db")
        runner = JobRunner(store, tmp_dir / "work")
        hw = detect_hardware()
        profile = resolve_profile(hw, preset="balanced")
        job_id = "ocr_e2e"
        store.create_job(
            job_id=job_id,
            filename="ch_clip.mp4",
            source_path=str(clip_mp4),
            language="ch",
            model_size="PaddleOCR-balanced",
            preset="balanced",
            strict_zero_drop=True,
            config={
                "ocr_profile": "balanced",
                "ocr_lang": "ch",
                "ocr_fps": 1.0,
                "ocr_conf_thresh": 0.55,
                "ocr_roi": {"x1": 0.05, "x2": 0.95, "y1": 0.70, "y2": 0.95},
            },
            job_type="ocr",
        )
        runner.start_job(job_id, profile)

        deadline = time.time() + 120
        final_job = None
        while time.time() < deadline:
            j = store.get_job(job_id)
            if j and j["status"] in ("completed", "error"):
                final_job = j
                break
            time.sleep(0.4)

        assert final_job is not None, "OCR job timed out"
        assert final_job["status"] == "completed", f"OCR job failed: {final_job.get('error_message')}"
        segs = store.get_segments(job_id)
        joined = " ".join(s["text"] for s in segs)
        print("PaddleOCR E2E Chinese text:", joined)
        assert len(segs) >= 1
        assert any("\u4e00" <= ch <= "\u9fff" for ch in joined), f"Expected Chinese characters, got: {joined}"


if __name__ == "__main__":
    test_hardware_profiles()
    print("[PASS] test_hardware_profiles")
    test_zero_drop_chunk_planning_pause_and_overlap()
    print("[PASS] test_zero_drop_chunk_planning_pause_and_overlap")
    test_overlap_word_deduplication_preserves_repeats()
    print("[PASS] test_overlap_word_deduplication_preserves_repeats")
    test_exporters()
    print("[PASS] test_exporters")
    test_fastapi_endpoints()
    print("[PASS] test_fastapi_endpoints")
    test_folder_merge_audio_concat()
    print("[PASS] test_folder_merge_audio_concat")
    test_real_whisper_end_to_end_and_api()
    print("[PASS] test_real_whisper_end_to_end_and_api")
    test_demucs_isolation_and_whisper_pipeline()
    print("[PASS] test_demucs_isolation_and_whisper_pipeline")
    test_paddleocr_chinese_video_pipeline()
    print("[PASS] test_paddleocr_chinese_video_pipeline")
    test_gender_detection_onnx_tagging()
    print("[PASS] test_gender_detection_onnx_tagging")
