# WhisperLong Studio

Web app for transcribing **1h–6h+ long-form videos** using **faster-whisper**, engineered for **exact word-level timestamps**, **zero dropped words/sentences**, and fast performance on both **low-spec** and **high-spec** PCs.

## Key Capabilities
- **Zero-Drop Audio Pipeline**: Extracts 16kHz mono PCM via FFmpeg, splits at natural low-energy pauses (or 4s overlap on continuous speech), disables aggressive VAD pruning (`Strict Zero-Drop Mode`), and deduplicates overlap boundaries via acoustic word-timestamp matching.
- **Low-Spec & High-Spec Auto-Tuning**:
  - **Low-Spec Eco**: `int8` quantization, 120s low-RAM slices, bounded CPU threads, `tiny`/`base` models (< 1.2 GB RAM).
  - **Balanced**: `small` model, `int8`/`int8_float16`, adaptive threads.
  - **High-Spec Turbo**: `large-v3-turbo` / `float16` on CUDA GPU or multi-core CPU with `BatchedInferencePipeline` using explicit non-dropping `clip_timestamps`.
- **Large Video Handling**: 4MB chunked browser upload OR instant zero-copy **Local File Path** input, plus HTTP `206` byte-range seeking for multi-hour playback.
- **Checkpointed Resume & Live Streaming**: Every completed chunk is saved immediately to SQLite (`data/transcripts.db`) and streamed live via SSE. Pause and resume any time without losing progress.
- **Exports**: `SRT`, `VTT`, `TXT (Timestamped)`, `TXT (Clean)`, `JSON (Word Timestamps)`, `CSV`.

## Prerequisites
- Python 3.10+
- Node.js 18+ & npm
- [FFmpeg](https://ffmpeg.org/) available on `PATH`

## Quick Start
1. Install Python dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Build the frontend:
   ```powershell
   cd frontend
   npm install
   npm run build
   cd ..
   ```
3. Run the app (double-click `start.bat` or run):
   ```powershell
   python run.py
   ```
   Opens `http://127.0.0.1:8000`.

## Running Tests
```powershell
python tests/test_pipeline.py
```
