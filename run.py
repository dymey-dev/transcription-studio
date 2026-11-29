"""Single-command launcher for VANTA Whisper Long-Form Studio."""

from __future__ import annotations

import os
import webbrowser
from threading import Timer

import uvicorn


def main() -> None:
    host = os.environ.get("TRANSCRIBE_HOST", "127.0.0.1")
    port = int(os.environ.get("TRANSCRIBE_PORT", "8000"))
    url = f"http://{host}:{port}"

    if os.environ.get("TRANSCRIBE_NO_BROWSER") != "1":
        Timer(1.2, lambda: webbrowser.open(url)).start()

    uvicorn.run("backend.main:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
