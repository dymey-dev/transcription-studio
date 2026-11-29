"""Hardware detection and adaptive execution profiles for low-spec to high-spec PCs."""

from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass
from typing import Any

import ctranslate2
import psutil


@dataclass(frozen=True)
class HardwareInfo:
    """Detected host CPU, RAM, and CUDA GPU capabilities."""

    cpu_name: str
    physical_cores: int
    logical_cores: int
    total_ram_gb: float
    available_ram_gb: float
    has_cuda: bool
    cuda_device_count: int
    gpu_name: str | None
    gpu_vram_gb: float | None
    recommended_tier: str  # "low" | "balanced" | "high"


@dataclass(frozen=True)
class ExecutionProfile:
    """Resolved inference configuration tailored to a hardware tier or user override."""

    tier: str
    model_size: str
    device: str
    compute_type: str
    cpu_threads: int
    num_workers: int
    beam_size: int
    best_of: int
    use_batched: bool
    batch_size: int
    chunk_target_sec: int
    subclip_max_sec: float
    overlap_sec: float


def _detect_gpu() -> tuple[bool, int, str | None, float | None]:
    """Detect CUDA devices via CTranslate2 and PyTorch (if installed)."""
    try:
        cuda_count = ctranslate2.get_cuda_device_count()
    except Exception:
        cuda_count = 0

    if cuda_count <= 0:
        return False, 0, None, None

    gpu_name: str | None = None
    gpu_vram_gb: float | None = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            gpu_vram_gb = round(props.total_memory / (1024**3), 2)
    except Exception:
        pass
    return True, cuda_count, gpu_name, gpu_vram_gb


def detect_hardware() -> HardwareInfo:
    """Inspect CPU cores, memory, and CUDA GPU to classify host tier."""
    physical = psutil.cpu_count(logical=False) or os.cpu_count() or 2
    logical = psutil.cpu_count(logical=True) or physical
    mem = psutil.virtual_memory()
    total_ram_gb = round(mem.total / (1024**3), 2)
    avail_ram_gb = round(mem.available / (1024**3), 2)
    has_cuda, cuda_count, gpu_name, gpu_vram_gb = _detect_gpu()

    if has_cuda and (gpu_vram_gb is None or gpu_vram_gb >= 6.0):
        tier = "high"
    elif has_cuda or (physical >= 8 and total_ram_gb >= 16.0):
        tier = "balanced"
    elif physical <= 4 or total_ram_gb < 10.0:
        tier = "low"
    else:
        tier = "balanced"

    cpu_name = platform.processor() or platform.machine() or "CPU"
    return HardwareInfo(
        cpu_name=cpu_name,
        physical_cores=physical,
        logical_cores=logical,
        total_ram_gb=total_ram_gb,
        available_ram_gb=avail_ram_gb,
        has_cuda=has_cuda,
        cuda_device_count=cuda_count,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        recommended_tier=tier,
    )


def get_presets(hw: HardwareInfo) -> dict[str, dict[str, Any]]:
    """Return preset configurations tuned for low-spec, balanced, and high-spec PCs."""
    safe_threads = max(2, hw.physical_cores)
    eco_threads = max(1, min(4, hw.physical_cores))

    if hw.has_cuda:
        gpu_vram = hw.gpu_vram_gb or 6.0
        high_model = "large-v3-turbo" if gpu_vram >= 5.5 else "medium"
        high_compute = "float16" if gpu_vram >= 5.5 else "int8_float16"
        high_batch = 16 if gpu_vram >= 8.0 else 8
        bal_compute = "int8_float16"
        bal_batch = 8
    else:
        high_model = "small" if hw.total_ram_gb < 14.0 else "large-v3-turbo"
        high_compute = "int8"
        high_batch = max(2, min(8, hw.physical_cores))
        bal_compute = "int8"
        bal_batch = max(2, min(4, hw.physical_cores))

    return {
        "low": {
            "id": "low",
            "model_size": "base" if hw.total_ram_gb >= 6.0 else "tiny",
            "device": "cpu",
            "compute_type": "int8",
            "cpu_threads": eco_threads,
            "num_workers": 1,
            "beam_size": 1,
            "best_of": 1,
            "use_batched": False,
            "batch_size": 1,
            "chunk_target_sec": 120,
            "subclip_max_sec": 28.0,
            "overlap_sec": 4.0,
            "estimated_ram_gb": "0.6 - 1.2 GB",
            "speed_hint": "2.5x - 6x realtime (CPU)",
        },
        "balanced": {
            "id": "balanced",
            "model_size": "small",
            "device": "cuda" if hw.has_cuda else "cpu",
            "compute_type": bal_compute,
            "cpu_threads": safe_threads,
            "num_workers": 1,
            "beam_size": 2,
            "best_of": 2,
            "use_batched": hw.has_cuda or hw.physical_cores >= 6,
            "batch_size": bal_batch,
            "chunk_target_sec": 180,
            "subclip_max_sec": 28.0,
            "overlap_sec": 4.0,
            "estimated_ram_gb": "1.2 - 2.2 GB",
            "speed_hint": "10x - 20x (GPU) / 1.5x - 3.5x (CPU)",
        },
        "high": {
            "id": "high",
            "model_size": high_model,
            "device": "cuda" if hw.has_cuda else "cpu",
            "compute_type": high_compute,
            "cpu_threads": safe_threads,
            "num_workers": 1,
            "beam_size": 3,
            "best_of": 3,
            "use_batched": True,
            "batch_size": high_batch,
            "chunk_target_sec": 240,
            "subclip_max_sec": 28.0,
            "overlap_sec": 4.0,
            "estimated_ram_gb": "3.0 - 6.0 GB",
            "speed_hint": "20x - 45x (GPU) / Multi-core Batched (CPU)",
        },
    }


def resolve_profile(
    hw: HardwareInfo,
    preset: str = "auto",
    model_size: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
    beam_size: int | None = None,
    use_batched: bool | None = None,
    batch_size: int | None = None,
) -> ExecutionProfile:
    """Build a validated ExecutionProfile from a preset plus optional overrides."""
    presets = get_presets(hw)
    tier = hw.recommended_tier if preset == "auto" else preset
    if tier not in presets:
        tier = hw.recommended_tier
    base = presets[tier]

    resolved_device = device if device in ("cpu", "cuda") else base["device"]
    if resolved_device == "cuda" and not hw.has_cuda:
        resolved_device = "cpu"

    allowed_compute = set(ctranslate2.get_supported_compute_types(resolved_device))
    resolved_compute = compute_type or base["compute_type"]
    if resolved_compute not in allowed_compute:
        resolved_compute = "int8" if "int8" in allowed_compute else "float32"

    resolved_model = model_size or base["model_size"]
    resolved_beam = max(1, min(8, int(beam_size or base["beam_size"])))
    resolved_batched = base["use_batched"] if use_batched is None else bool(use_batched)
    resolved_batch = max(1, min(32, int(batch_size or base["batch_size"])))

    return ExecutionProfile(
        tier=tier,
        model_size=resolved_model,
        device=resolved_device,
        compute_type=resolved_compute,
        cpu_threads=base["cpu_threads"],
        num_workers=base["num_workers"],
        beam_size=resolved_beam,
        best_of=max(1, resolved_beam),
        use_batched=resolved_batched,
        batch_size=resolved_batch,
        chunk_target_sec=base["chunk_target_sec"],
        subclip_max_sec=base["subclip_max_sec"],
        overlap_sec=base["overlap_sec"],
    )


def hardware_summary(hw: HardwareInfo) -> dict[str, Any]:
    """Serialize hardware info along with all preset options."""
    return {
        "hardware": asdict(hw),
        "presets": get_presets(hw),
    }
