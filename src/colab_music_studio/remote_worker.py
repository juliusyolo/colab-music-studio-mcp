"""Remote GPU worker uploaded to Google Colab for Colab Music & SFX Studio.

Supports mainstream open-source audio creation & stem separation models across 3 core modalities:
1. Music & Song Generation (`music_generate`): MusicGen (Small/Medium/Large/Stereo/Melody via native Transformers),
   ACE-Step v1 3.5B (full songs with lyrics or [instrumental] up to 180s), Stable Audio Open 1.0 (Diffusers 44.1kHz stereo up to 47s),
   and custom HF Transformers/Diffusers music repos.
2. Video-to-Audio & Sound Effects (`sfx_generate`): AudioLDM2 (Large/Music via Diffusers), MMAudio (Large 44k v2 / Medium 44k
   for synchronized Video-to-Audio Foley + Text-to-SFX with optional FFmpeg MP4 muxing), and custom HF Diffusers SFX repos.
3. Audio Stem Separation (`audio_separate`): Demucs v4 (`htdemucs`, `htdemucs_ft`, `htdemucs_6s`, `mdx_extra`) separating
   audio or video into 4 stems, 6 stems, or vocal/karaoke (`no_vocals`) tracks.

Designed to be completely self-contained (zero package imports from local machine).
"""

from __future__ import annotations

import builtins
import gc
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

RESULT_SENTINEL = "__COLAB_MUSIC_STUDIO_RESULT_JSON__:"

BASE_AUDIO_PIP_DEPS = [
    "transformers>=4.57.3,<5.0.0",
    "diffusers>=0.33.0,<0.37.0",
    "accelerate>=1.3.0",
    "huggingface-hub>=0.34.0,<1.0",
    "hf_xet>=1.0.0",
    "soundfile>=0.12.1",
    "librosa>=0.10.2",
    "scipy>=1.11.0",
    "sentencepiece>=0.2.0",
    "protobuf>=7.36.1",
    "einops>=0.7.0",
]

ACE_STEP_HELPER_DEPS = [
    "loguru",
    "pypinyin",
    "py3langid",
    "hangul-romanize",
    "num2words",
    "spacy",
    "cutlet",
    "fugashi[unidic-lite]",
    "peft",
    "click",
    "matplotlib",
    "datasets",
    "einops",
]

MMAUDIO_HELPER_DEPS = [
    "open-clip-torch>=2.29.0",
    "tensordict>=0.6.1",
    "torchdiffeq>=0.2.5",
    "einops>=0.6",
    "av>=14.0.1",
    "timm>=1.0.12",
    "nitrous-ema",
    "colorlog",
    "hydra-core>=1.3.2",
    "hydra-colorlog",
    "opencv-python>=4.8",
    "Pillow>=9.5",
]

DEMUCS_HELPER_DEPS = [
    "dora-search",
    "einops",
    "julius>=0.2.3",
    "openunmix",
    "pyyaml",
    "tqdm",
]

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    # Music & Song Generation
    "musicgen-small": {
        "task": "music",
        "backend": "transformers_musicgen",
        "repo_id": "facebook/musicgen-small",
        "sample_rate": 32000,
    },
    "musicgen-medium": {
        "task": "music",
        "backend": "transformers_musicgen",
        "repo_id": "facebook/musicgen-medium",
        "sample_rate": 32000,
    },
    "musicgen-large": {
        "task": "music",
        "backend": "transformers_musicgen",
        "repo_id": "facebook/musicgen-large",
        "sample_rate": 32000,
    },
    "musicgen-stereo-medium": {
        "task": "music",
        "backend": "transformers_musicgen",
        "repo_id": "facebook/musicgen-stereo-medium",
        "sample_rate": 32000,
    },
    "musicgen-melody": {
        "task": "music",
        "backend": "transformers_musicgen_melody",
        "repo_id": "facebook/musicgen-melody",
        "sample_rate": 32000,
    },
    "ace-step-v1-3.5b": {
        "task": "music",
        "backend": "ace_step",
        "repo_id": "ACE-Step/ACE-Step-v1-3.5B",
        "sample_rate": 48000,
    },
    "stable-audio-open": {
        "task": "music",
        "backend": "diffusers_stable_audio",
        "repo_id": "stabilityai/stable-audio-open-1.0",
        "gated": True,
        "sample_rate": 44100,
    },
    "custom-music": {
        "task": "music",
        "backend": "custom_music",
        "repo_id": "",
        "sample_rate": 32000,
    },
    # Video-to-Audio & Sound Effects
    "audioldm2-large": {
        "task": "sfx",
        "backend": "diffusers_audioldm2",
        "repo_id": "cvssp/audioldm2-large",
        "sample_rate": 16000,
    },
    "audioldm2-music": {
        "task": "sfx",
        "backend": "diffusers_audioldm2",
        "repo_id": "cvssp/audioldm2-music",
        "sample_rate": 16000,
    },
    "mmaudio-large-44k-v2": {
        "task": "sfx",
        "backend": "mmaudio",
        "repo_id": "hkchengrex/MMAudio",
        "variant": "large_44k_v2",
        "sample_rate": 44100,
    },
    "mmaudio-medium-44k": {
        "task": "sfx",
        "backend": "mmaudio",
        "repo_id": "hkchengrex/MMAudio",
        "variant": "medium_44k",
        "sample_rate": 44100,
    },
    "custom-sfx": {
        "task": "sfx",
        "backend": "custom_sfx",
        "repo_id": "",
        "sample_rate": 16000,
    },
    # Audio Stem Separation (Demucs v4)
    "htdemucs": {
        "task": "separate",
        "backend": "demucs",
        "repo_id": "htdemucs",
        "stems": ("vocals", "drums", "bass", "other"),
        "sample_rate": 44100,
    },
    "htdemucs_ft": {
        "task": "separate",
        "backend": "demucs",
        "repo_id": "htdemucs_ft",
        "stems": ("vocals", "drums", "bass", "other"),
        "sample_rate": 44100,
    },
    "htdemucs_6s": {
        "task": "separate",
        "backend": "demucs",
        "repo_id": "htdemucs_6s",
        "stems": ("vocals", "drums", "bass", "guitar", "piano", "other"),
        "sample_rate": 44100,
    },
    "mdx_extra": {
        "task": "separate",
        "backend": "demucs",
        "repo_id": "mdx_extra",
        "stems": ("vocals", "drums", "bass", "other"),
        "sample_rate": 44100,
    },
    # Demo / Offline Smoke-Test
    "demo": {
        "task": "all",
        "backend": "demo",
        "repo_id": "builtin/demo",
        "stems": ("vocals", "drums", "bass", "other"),
        "sample_rate": 24000,
    },
}


class _Heartbeat:
    def __init__(self, label: str, interval_sec: float = 20.0) -> None:
        self.label = label
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t0 = 0.0

    def __enter__(self) -> "_Heartbeat":
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval_sec):
            print(f"[music-worker] {self.label} in progress... ({int(time.time() - self._t0)}s)", flush=True)

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)


def _get_cache() -> Dict[str, Any]:
    cache = getattr(builtins, "__colab_music_studio_cache__", None)
    if cache is None:
        cache = {}
        setattr(builtins, "__colab_music_studio_cache__", cache)
    return cache


def clear_model_cache() -> None:
    cache = _get_cache()
    cache.clear()
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _snapshot_core_versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for pkg in (
        "torch",
        "torchaudio",
        "torchvision",
        "transformers",
        "diffusers",
        "accelerate",
        "huggingface_hub",
        "tokenizers",
        "safetensors",
    ):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except Exception:
            out[pkg] = None
    return out


def _purge_modules(prefixes: Tuple[str, ...]) -> None:
    for name in list(sys.modules.keys()):
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            sys.modules.pop(name, None)
    importlib.invalidate_caches()


def _pip_install(packages: List[str], *, no_deps: bool = False, keep_core: bool = True) -> None:
    before = _snapshot_core_versions()
    uv_bin = shutil.which("uv")
    constraints_path: Optional[str] = None
    extra_flags: List[str] = []
    if no_deps:
        extra_flags.append("--no-deps")
    elif keep_core:
        lines: List[str] = []
        for core_pkg in ("torch", "torchaudio", "torchvision"):
            if before.get(core_pkg):
                lines.append(f"{core_pkg}=={before[core_pkg]}")
        lines.append("transformers>=4.57.3,<5.0.0")
        lines.append("diffusers>=0.33.0,<0.37.0")
        lines.append("huggingface-hub>=0.34.0,<1.0")
        if lines:
            fd, constraints_path = tempfile.mkstemp(prefix="music_constraints_", suffix=".txt")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            extra_flags.extend(["-c", constraints_path])

    print(f"[music-worker] Installing packages: {' '.join(packages)}{' (--no-deps)' if no_deps else ''}", flush=True)
    try:
        with _Heartbeat("installing packages", interval_sec=15.0):
            if uv_bin:
                cmd = [uv_bin, "pip", "install", "--python", sys.executable, "--quiet"] + extra_flags + packages
            else:
                cmd = [sys.executable, "-m", "pip", "install", "-q"] + extra_flags + packages
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 and constraints_path and not no_deps:
                plain_cmd = (
                    [uv_bin, "pip", "install", "--python", sys.executable, "--quiet"] + packages
                    if uv_bin
                    else [sys.executable, "-m", "pip", "install", "-q"] + packages
                )
                proc = subprocess.run(plain_cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 and uv_bin:
                pip_cmd = [sys.executable, "-m", "pip", "install", "-q"] + (["--no-deps"] if no_deps else []) + packages
                proc = subprocess.run(pip_cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Package installation failed:\n{proc.stderr[-1500:]}")
    finally:
        if constraints_path:
            try:
                os.unlink(constraints_path)
            except OSError:
                pass

    importlib.invalidate_caches()
    after = _snapshot_core_versions()
    changed = [k for k in ("transformers", "diffusers", "accelerate", "huggingface_hub") if before.get(k) != after.get(k)]
    if changed:
        print(f"[music-worker] Core packages updated ({', '.join(changed)}); refreshing in-process modules...", flush=True)
        # Never purge Rust PyO3 extensions (safetensors, tokenizers) as PyO3 cannot re-init in-process
        _purge_modules(("transformers", "diffusers", "accelerate", "huggingface_hub", "peft"))


def _parse_ver(ver_str: str) -> Tuple[int, ...]:
    out: List[int] = []
    for part in ver_str.split(".")[:3]:
        digits = "".join(c for c in part if c.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def _ensure_base_deps() -> None:
    state = getattr(builtins, "__colab_music_deps_state__", None)
    if state is None:
        state = {"base": False}
        setattr(builtins, "__colab_music_deps_state__", state)

    if not state["base"]:
        missing = any(
            importlib.util.find_spec(pkg) is None
            for pkg in (
                "transformers",
                "diffusers",
                "accelerate",
                "soundfile",
                "librosa",
                "scipy",
                "sentencepiece",
                "google.protobuf",
                "einops",
            )
        )
        if not missing:
            try:
                if _parse_ver(importlib.metadata.version("protobuf")) < (7, 36, 1):
                    missing = True
                tf_ver = _parse_ver(importlib.metadata.version("transformers"))
                if tf_ver < (4, 57, 3) or tf_ver >= (5, 0, 0):
                    missing = True
                df_ver = _parse_ver(importlib.metadata.version("diffusers"))
                if df_ver < (0, 33, 0) or df_ver >= (0, 37, 0):
                    missing = True
            except Exception:
                pass
        if missing:
            _pip_install(BASE_AUDIO_PIP_DEPS, keep_core=True)
            _purge_modules(("transformers", "diffusers", "accelerate", "huggingface_hub", "google.protobuf", "sentencepiece"))
        state["base"] = True


def _prune_orphaned_hf_blobs(hub_dir: Path) -> None:
    """Reclaim unreferenced blobs in huggingface_hub >= 1.x shared hub/blobs/ cache."""
    shared_blobs = hub_dir / "blobs"
    if not shared_blobs.is_dir():
        return
    referenced: set[str] = set()
    for repo_dir in hub_dir.glob("models--*"):
        if not repo_dir.is_dir():
            continue
        for root, _dirs, files in os.walk(repo_dir):
            for fn in files:
                p = os.path.join(root, fn)
                try:
                    if os.path.islink(p):
                        referenced.add(os.path.realpath(p))
                except Exception:
                    continue
    for root, _dirs, files in os.walk(shared_blobs):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                if os.path.realpath(fp) not in referenced:
                    os.unlink(fp)
            except Exception:
                continue


def _ensure_disk_headroom(min_free_gb: float = 40.0, keep_substr: str = "") -> None:
    target = "/content" if os.path.isdir("/content") else "."
    try:
        free_gb = shutil.disk_usage(target).free / (1024**3)
    except Exception:
        return
    if free_gb >= min_free_gb:
        return
    hub_dir = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
    if not hub_dir.is_dir():
        return
    candidates = [
        p for p in hub_dir.glob("models--*")
        if not (keep_substr and keep_substr.lower() in p.name.lower())
    ]
    candidates.sort(key=lambda p: p.stat().st_mtime)
    for victim in candidates:
        try:
            print(f"[music-worker] Low disk ({free_gb:.1f} GB < {min_free_gb:.0f} GB); pruning {victim}", flush=True)
            shutil.rmtree(victim, ignore_errors=True)
            _prune_orphaned_hf_blobs(hub_dir)
            free_gb = shutil.disk_usage(target).free / (1024**3)
            if free_gb >= min_free_gb:
                break
        except Exception:
            continue
    if free_gb < min_free_gb:
        _prune_orphaned_hf_blobs(hub_dir)
        xet_dir = hub_dir.parent / "xet"
        if xet_dir.is_dir():
            shutil.rmtree(xet_dir, ignore_errors=True)


def probe_runtime() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "cwd": os.getcwd(),
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "gpu_cc": None,
        "bf16_supported": False,
        "system_ram_gb": None,
        "disk_free_gb": None,
        "ffmpeg_available": bool(shutil.which("ffmpeg")),
        "cached_models": list(_get_cache().keys()),
    }
    try:
        du = shutil.disk_usage("/content" if os.path.exists("/content") else ".")
        info["disk_free_gb"] = round(du.free / (1024**3), 2)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    info["system_ram_gb"] = round(int(line.split()[1]) / (1024**2), 2)
                    break
    except Exception:
        pass
    try:
        import torch  # type: ignore

        info["torch_version"] = getattr(torch, "__version__", None)
        if torch.cuda.is_available():
            info["cuda_available"] = True
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
            info["gpu_cc"] = f"{props.major}.{props.minor}"
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    except Exception:
        pass
    return info


def _resolve_dtype(dtype_arg: str, rt: Dict[str, Any], *, prefer_fp16: bool = False):
    import torch  # type: ignore

    choice = (dtype_arg or "auto").strip().lower()
    if choice == "bfloat16":
        return torch.bfloat16, "bfloat16"
    if choice == "float16":
        return torch.float16, "float16"
    if choice == "float32":
        return torch.float32, "float32"
    if not rt.get("cuda_available"):
        return torch.float32, "float32"
    if prefer_fp16:
        return torch.float16, "float16"
    if rt.get("bf16_supported"):
        return torch.bfloat16, "bfloat16"
    return torch.float16, "float16"


def _set_seed(seed: Optional[int]) -> int:
    s = int(seed) if seed is not None else random.randint(1, 2**31 - 1)
    random.seed(s)
    try:
        import numpy as np  # type: ignore

        np.random.seed(s % (2**32 - 1))
    except Exception:
        pass
    try:
        import torch  # type: ignore

        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
    except Exception:
        pass
    return s


def _filter_kwargs(fn: Any, candidate: Dict[str, Any]) -> Dict[str, Any]:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return {k: v for k, v in candidate.items() if v is not None}
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in candidate.items() if k in allowed and v is not None}


def _extract_audio_wav(src_path: str, target_sr: int = 44100, channels: int = 2) -> str:
    """Extract/convert any audio or video input (mp4/mp3/m4a/flac/ogg/wav) into clean PCM16 WAV."""
    ffmpeg = shutil.which("ffmpeg")
    out_wav = os.path.join(
        tempfile.gettempdir(), f"music_in_{os.getpid()}_{random.randint(1000, 99999)}.wav"
    )
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            src_path,
            "-vn",
            "-ac",
            str(channels),
            "-ar",
            str(target_sr),
            "-sample_fmt",
            "s16",
            out_wav,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and os.path.isfile(out_wav) and os.path.getsize(out_wav) > 44:
            return out_wav
    return src_path


def _probe_video_duration(video_path: str) -> Optional[float]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            video_path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        try:
            val = float(proc.stdout.strip())
            if val > 0:
                return val
        except ValueError:
            return None
    return None


def _encode_wav_to_format(wav_path: Path, target_path: Path, output_format: Optional[str]) -> str:
    ext = (f".{output_format.strip().lower().lstrip('.')}" if output_format else target_path.suffix.lower()) or ".wav"
    final_p = target_path.with_suffix(ext)
    final_p.parent.mkdir(parents=True, exist_ok=True)
    if ext == ".wav":
        if wav_path.resolve() != final_p.resolve():
            shutil.move(str(wav_path), str(final_p))
        return str(final_p)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        codec_args = {
            ".mp3": ["-c:a", "libmp3lame", "-q:a", "2"],
            ".flac": ["-c:a", "flac"],
            ".ogg": ["-c:a", "libvorbis", "-q:a", "5"],
        }.get(ext, [])
        proc = subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(wav_path)] + codec_args + [str(final_p)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and final_p.is_file() and final_p.stat().st_size > 0:
            if wav_path.resolve() != final_p.resolve():
                try:
                    wav_path.unlink()
                except OSError:
                    pass
            return str(final_p)

    # Graceful WAV fallback if ffmpeg is unavailable
    fallback_p = target_path.with_suffix(".wav")
    if wav_path.resolve() != fallback_p.resolve():
        shutil.move(str(wav_path), str(fallback_p))
    return str(fallback_p)


def _save_audio(
    waveform: Any,
    sample_rate: int,
    output_path: str,
    output_format: Optional[str] = None,
) -> Tuple[str, float, int]:
    """Write numpy/torch audio waveform to wav/mp3/flac/ogg and return (path, duration_sec, channels)."""
    import numpy as np  # type: ignore

    if hasattr(waveform, "detach"):
        arr = waveform.detach().cpu().float().numpy()
    else:
        arr = np.asarray(waveform, dtype=np.float32)

    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim > 2:
        arr = arr[0]
    if arr.ndim == 2:
        if arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[1] == 1:
            arr = arr[:, 0]
        elif arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
            arr = arr.T

    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    arr = np.clip(arr, -1.0, 1.0)
    channels = 1 if arr.ndim == 1 else int(arr.shape[1])
    duration = round(float(arr.shape[0]) / max(1, int(sample_rate)), 3)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ext = (f".{output_format.strip().lower().lstrip('.')}" if output_format else out_p.suffix.lower()) or ".wav"
    if not out_p.suffix:
        out_p = out_p.with_suffix(ext)

    tmp_wav = out_p if ext == ".wav" else out_p.with_suffix(".tmp_encode.wav")
    try:
        import soundfile as sf  # type: ignore

        sf.write(str(tmp_wav), arr, int(sample_rate))
    except Exception:
        pcm = (arr * 32767.0).astype("<i2")
        with wave.open(str(tmp_wav), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm.tobytes())

    final_path = _encode_wav_to_format(tmp_wav, out_p, ext)
    return final_path, duration, channels


def _mux_video_audio(video_path: str, audio_path: str, output_mp4: str) -> Optional[str]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    out_p = Path(output_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # First attempt: lossless stream copy of video
    cmd_copy = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        video_path,
        "-i",
        audio_path,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_p),
    ]
    proc = subprocess.run(cmd_copy, capture_output=True, text=True, check=False)
    if proc.returncode == 0 and out_p.is_file() and out_p.stat().st_size > 0:
        return str(out_p)

    # Second attempt: re-encode video to H.264 for wide container compatibility
    cmd_reenc = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        video_path,
        "-i",
        audio_path,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_p),
    ]
    proc2 = subprocess.run(cmd_reenc, capture_output=True, text=True, check=False)
    if proc2.returncode == 0 and out_p.is_file() and out_p.stat().st_size > 0:
        return str(out_p)
    return None


def _write_demo_tones_wav(
    path: str,
    *,
    duration_sec: float = 2.0,
    freqs: Tuple[float, ...] = (261.63, 329.63, 392.00),
    sr: int = 24000,
    channels: int = 2,
    sweep: bool = False,
    output_format: Optional[str] = None,
) -> Tuple[str, float]:
    """Pure stdlib audio synthesizer for zero-dependency demo smoke tests."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ext = (f".{output_format.strip().lower().lstrip('.')}" if output_format else out_p.suffix.lower()) or ".wav"
    tmp_wav = out_p if ext == ".wav" else out_p.with_suffix(".demo_tmp.wav")

    dur = max(0.25, min(5.0, float(duration_sec)))
    n = max(1, int(dur * sr))
    frames = bytearray()
    n_freqs = max(1, len(freqs))
    for i in range(n):
        t = i / sr
        env = min(1.0, i / 400.0, (n - i) / 400.0)
        if sweep:
            f_inst = freqs[0] * (1.0 + 1.5 * (i / n))
            s_l = math.sin(2.0 * math.pi * f_inst * t)
            s_r = math.sin(2.0 * math.pi * (f_inst * 1.01) * t)
        else:
            s_l = sum(math.sin(2.0 * math.pi * f * t) for f in freqs) / n_freqs
            s_r = sum(math.sin(2.0 * math.pi * (f * 1.003) * t) for f in freqs) / n_freqs
        v_l = max(-32767, min(32767, int(11000 * env * s_l)))
        if channels == 2:
            v_r = max(-32767, min(32767, int(11000 * env * s_r)))
            frames.extend(struct.pack("<hh", v_l, v_r))
        else:
            frames.extend(struct.pack("<h", v_l))

    with wave.open(str(tmp_wav), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))

    final_path = _encode_wav_to_format(tmp_wav, out_p, ext)
    return final_path, round(n / sr, 3)


def _apply_bpm_to_prompt(prompt: str, bpm: Optional[int]) -> str:
    if bpm is None:
        return prompt
    if "bpm" in prompt.lower():
        return prompt
    return f"{prompt.rstrip(',. ')}, {int(bpm)} BPM"


def _resolve_requested_stems(stems_arg: Any, available_sources: Tuple[str, ...]) -> List[str]:
    avail = [s.lower() for s in available_sources]
    alias_map = {
        "instrumental": "no_vocals",
        "accompaniment": "no_vocals",
        "backing": "no_vocals",
    }
    if stems_arg is None:
        return list(avail)
    if isinstance(stems_arg, str):
        tok = stems_arg.strip().lower()
        if not tok or tok == "all":
            return list(avail)
        if tok in {"karaoke", "two_stems", "two-stems"}:
            return ["vocals", "no_vocals"] if "vocals" in avail else list(avail)
        raw_list = [tok]
    elif isinstance(stems_arg, list):
        raw_list = [str(x).strip().lower() for x in stems_arg if str(x).strip()]
        if not raw_list or "all" in raw_list:
            return list(avail)
    else:
        raise ValueError(f"Unsupported `stems` value: {stems_arg!r}")

    resolved: List[str] = []
    for item in raw_list:
        mapped = alias_map.get(item, item)
        if mapped in {"karaoke", "two_stems", "two-stems"}:
            for sub in ("vocals", "no_vocals"):
                if sub not in resolved:
                    resolved.append(sub)
            continue
        if mapped in avail:
            if mapped not in resolved:
                resolved.append(mapped)
            continue
        if mapped.startswith("no_") and mapped[3:] in avail:
            if mapped not in resolved:
                resolved.append(mapped)
            continue
        valid_desc = ", ".join(avail + [f"no_{s}" for s in avail] + ["all", "karaoke"])
        raise ValueError(f"Unknown stem '{item}' for this model. Valid options: {valid_desc}")
    return resolved


# =============================================================================
# Modality 1: Music & Song Generation
# =============================================================================
def _run_music(job: Dict[str, Any], rt: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    model_key = str(job.get("model") or "musicgen-medium")
    spec = MODEL_SPECS[model_key]
    params = dict(job.get("params") or {})
    prompt = str(job["prompt"]).strip()
    ref_audio_path = job.get("ref_audio_path")
    output_path = str(job["output_path"])
    output_format = str(params.get("output_format") or "wav").lower()
    reload_model = bool(job.get("reload_model", False))
    seed = _set_seed(params.get("seed"))
    bpm = params.get("bpm")
    effective_prompt = _apply_bpm_to_prompt(prompt, int(bpm) if bpm is not None else None)
    duration_seconds = float(params.get("duration_seconds") if params.get("duration_seconds") is not None else 10.0)

    if spec["backend"] == "demo":
        out_f, dur = _write_demo_tones_wav(
            output_path,
            duration_sec=min(duration_seconds, 4.0),
            freqs=(261.63, 329.63, 392.00, 523.25),
            sr=24000,
            channels=2,
            output_format=output_format,
        )
        return {
            "ok": True,
            "model": "demo",
            "output_path": out_f,
            "sample_rate": 24000,
            "duration_seconds": dur,
            "channels": 2,
            "cache_hit": True,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": {"backend": "demo", "prompt": effective_prompt, "seed": seed},
        }

    backend = spec["backend"]
    repo_id = str(params.get("model_id") or spec["repo_id"]).strip()
    if not repo_id:
        raise ValueError("`model_id` is required when using `custom-music`.")

    if spec.get("gated") and not os.environ.get("HF_TOKEN"):
        raise RuntimeError(
            f"Model '{model_key}' ({repo_id}) is gated on Hugging Face. "
            "Accept its license on Hugging Face and set `HF_TOKEN` (or switch to ungated `musicgen-stereo-medium` or `ace-step-v1-3.5b`)."
        )

    _ensure_base_deps()
    _ensure_disk_headroom(min_free_gb=40.0, keep_substr=repo_id.replace("/", "--"))

    cache = _get_cache()
    cache_key = f"music|{model_key}|{repo_id}|{params.get('dtype', 'auto')}"
    cache_hit = (not reload_model) and (cache_key in cache)
    if not cache_hit:
        clear_model_cache()

    import torch  # type: ignore

    device = "cuda" if rt.get("cuda_available") else "cpu"
    tok = os.environ.get("HF_TOKEN") or None
    tok_kw: Dict[str, Any] = {"token": tok} if tok else {}
    extra = params.get("extra_params") if isinstance(params.get("extra_params"), dict) else {}
    meta: Dict[str, Any] = {"backend": backend, "repo_id": repo_id, "prompt": effective_prompt, "seed": seed}

    if backend in {"transformers_musicgen", "transformers_musicgen_melody"}:
        from transformers import AutoProcessor  # type: ignore

        if backend == "transformers_musicgen_melody":
            from transformers import MusicgenMelodyForConditionalGeneration as MusicGenCls  # type: ignore
        else:
            from transformers import MusicgenForConditionalGeneration as MusicGenCls  # type: ignore

        torch_dtype, dtype_label = _resolve_dtype(str(params.get("dtype") or "auto"), rt, prefer_fp16=True)
        if cache_hit:
            processor, model = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                processor = AutoProcessor.from_pretrained(repo_id, **tok_kw)
                model = MusicGenCls.from_pretrained(repo_id, torch_dtype=torch_dtype, **tok_kw).to(device)
                model.eval()
                cache[cache_key] = (processor, model)

        sr = int(getattr(model.config.audio_encoder, "sampling_rate", 32000))
        frame_rate = float(getattr(model.config.audio_encoder, "frame_rate", 50.0))
        eff_dur = min(30.0, max(1.0, duration_seconds))
        if duration_seconds > 30.0:
            meta["clamped_duration_seconds"] = eff_dur
            meta["duration_note"] = "MusicGen single-pass context supports up to 30s; use ace-step-v1-3.5b for up to 180s."
        max_new_tokens = max(50, min(1503, int(round(eff_dur * frame_rate))))

        if backend == "transformers_musicgen_melody" and ref_audio_path:
            import soundfile as sf  # type: ignore

            mel_wav_path = _extract_audio_wav(str(ref_audio_path), target_sr=sr, channels=1)
            mel_audio, mel_sr = sf.read(mel_wav_path, dtype="float32")
            inputs = processor(
                audio=mel_audio,
                sampling_rate=int(mel_sr),
                text=[effective_prompt],
                padding=True,
                return_tensors="pt",
            )
            meta["melody_conditioned"] = True
        else:
            inputs = processor(text=[effective_prompt], padding=True, return_tensors="pt")

        inputs = inputs.to(device)
        for k, v in list(inputs.items()):
            if hasattr(v, "is_floating_point") and v.is_floating_point():
                inputs[k] = v.to(dtype=torch_dtype)

        gen_kw: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": True,
        }
        if params.get("guidance_scale") is not None:
            gen_kw["guidance_scale"] = float(params["guidance_scale"])
        if params.get("top_k") is not None:
            gen_kw["top_k"] = int(params["top_k"])
        if params.get("top_p") is not None:
            gen_kw["top_p"] = float(params["top_p"])
        if params.get("temperature") is not None:
            gen_kw["temperature"] = float(params["temperature"])
        gen_kw.update(extra)

        with _Heartbeat(f"generating music with {model_key}"), torch.inference_mode():
            audio_values = model.generate(**inputs, **gen_kw)

        saved_path, dur, ch = _save_audio(audio_values[0], sr, output_path, output_format=output_format)
        meta.update({"dtype": dtype_label, "max_new_tokens": max_new_tokens})
        return {
            "ok": True,
            "model": model_key,
            "output_path": saved_path,
            "sample_rate": sr,
            "duration_seconds": dur,
            "channels": ch,
            "cache_hit": cache_hit,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": meta,
        }

    if backend == "ace_step":
        if importlib.util.find_spec("acestep") is None:
            _pip_install(ACE_STEP_HELPER_DEPS, keep_core=True)
            _pip_install(["git+https://github.com/ace-step/ACE-Step.git"], no_deps=True)
        import soundfile as sf  # type: ignore
        # Compat shim for py3langid >= 0.4.0 (renamed from_pickled_model -> from_model_file)
        try:
            import py3langid.langid as _p3l  # type: ignore

            if not hasattr(_p3l.LanguageIdentifier, "from_pickled_model"):
                _fb = getattr(_p3l.LanguageIdentifier, "from_model_file", None) or getattr(
                    _p3l.LanguageIdentifier, "from_modelpath", None
                )
                if _fb is not None:
                    _p3l.LanguageIdentifier.from_pickled_model = _fb
        except Exception:
            pass
        from acestep.pipeline_ace_step import ACEStepPipeline  # type: ignore

        if (
            str(params.get("dtype") or "auto").strip().lower() == "auto"
            and rt.get("cuda_available")
            and not rt.get("bf16_supported")
        ):
            torch_dtype, dtype_label = torch.float32, "float32"
        else:
            torch_dtype, dtype_label = _resolve_dtype(str(params.get("dtype") or "auto"), rt)
        ace_dtype = "bfloat16" if torch_dtype == torch.bfloat16 else "float32"
        vram = float(rt.get("gpu_vram_gb") or 16.0)
        cpu_offload = bool(extra.get("cpu_offload", rt.get("cuda_available") and vram < 19.0))
        eff_dur = min(180.0, max(1.0, duration_seconds))
        overlapped_decode = bool(extra.get("overlapped_decode", eff_dur > 48.0 or cpu_offload))
        ckpt_dir = (
            "/content/.cache/ace-step/checkpoints"
            if os.path.isdir("/content")
            else str(Path.home() / ".cache" / "ace-step" / "checkpoints")
        )

        if cache_hit:
            ace_pipe = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                ace_pipe = ACEStepPipeline(
                    checkpoint_dir=ckpt_dir,
                    dtype=ace_dtype,
                    torch_compile=False,
                    cpu_offload=cpu_offload,
                    overlapped_decode=overlapped_decode,
                )
                ace_pipe.load_checkpoint(ckpt_dir)

                # Patch torchaudio.save/load on instance to use soundfile (avoids torchaudio>=2.9 torchcodec breakage)
                def _safe_save_wav(target_wav, idx, save_path=None, sample_rate=48000, format="wav"):
                    out_wav_p = Path(save_path) if save_path else Path(tempfile.gettempdir()) / f"acestep_{idx}.wav"
                    if out_wav_p.is_dir():
                        out_wav_p = out_wav_p / f"acestep_{int(time.time())}_{idx}.wav"
                    out_wav_p.parent.mkdir(parents=True, exist_ok=True)
                    arr = target_wav.detach().cpu().float().numpy()
                    if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
                        arr = arr.T
                    sf.write(str(out_wav_p), arr, int(sample_rate))
                    return str(out_wav_p)

                def _safe_load_audio(audio_path):
                    wav_p = _extract_audio_wav(str(audio_path), target_sr=44100, channels=2)
                    data, load_sr = sf.read(wav_p, dtype="float32", always_2d=True)
                    tensor = torch.from_numpy(data.T.copy())
                    if tensor.shape[0] == 1:
                        tensor = tensor.repeat(2, 1)
                    return tensor, int(load_sr)

                ace_pipe.save_wav_file = _safe_save_wav
                if hasattr(ace_pipe, "music_dcae") and ace_pipe.music_dcae is not None:
                    ace_pipe.music_dcae.load_audio = _safe_load_audio

                cache[cache_key] = ace_pipe

        ace_pipe.overlapped_decode = overlapped_decode
        lyrics = str(params.get("lyrics") or "").strip() or "[instrumental]"
        infer_step = int(params.get("steps") or 60)
        guidance_scale = float(params.get("guidance_scale") if params.get("guidance_scale") is not None else 15.0)
        tmp_wav = str(Path(output_path).with_suffix(".acestep_tmp.wav"))
        Path(tmp_wav).parent.mkdir(parents=True, exist_ok=True)

        call_kw: Dict[str, Any] = {
            "format": "wav",
            "audio_duration": eff_dur,
            "prompt": effective_prompt,
            "lyrics": lyrics,
            "infer_step": infer_step,
            "guidance_scale": guidance_scale,
            "scheduler_type": str(extra.get("scheduler_type") or "euler"),
            "cfg_type": str(extra.get("cfg_type") or "apg"),
            "omega_scale": float(extra.get("omega_scale", 10.0)),
            "manual_seeds": [seed],
            "save_path": tmp_wav,
        }
        if ref_audio_path:
            call_kw["audio2audio_enable"] = True
            call_kw["ref_audio_input"] = _extract_audio_wav(str(ref_audio_path), target_sr=44100, channels=2)
            call_kw["ref_audio_strength"] = float(extra.get("ref_audio_strength", 0.5))
        for k, v in extra.items():
            if k not in {"cpu_offload", "overlapped_decode"}:
                call_kw[k] = v

        with _Heartbeat(f"generating full song with {model_key}"):
            res_paths = ace_pipe(**_filter_kwargs(ace_pipe.__call__, call_kw))

        produced_wav = Path(res_paths[0]) if (isinstance(res_paths, list) and res_paths and isinstance(res_paths[0], str)) else Path(tmp_wav)
        if not produced_wav.is_file():
            raise RuntimeError(f"ACE-Step did not produce expected audio file: {produced_wav}")
        info = sf.info(str(produced_wav))
        sr = int(info.samplerate)
        dur = round(float(info.duration), 3)
        ch = int(info.channels)
        final_path = _encode_wav_to_format(produced_wav, Path(output_path), output_format)
        meta.update(
            {
                "dtype": ace_dtype,
                "steps": infer_step,
                "guidance_scale": guidance_scale,
                "lyrics_length": len(lyrics),
                "cpu_offload": cpu_offload,
            }
        )
        return {
            "ok": True,
            "model": model_key,
            "output_path": final_path,
            "sample_rate": sr,
            "duration_seconds": dur,
            "channels": ch,
            "cache_hit": cache_hit,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": meta,
        }

    if backend == "diffusers_stable_audio":
        if importlib.util.find_spec("torchsde") is None:
            _pip_install(["torchsde>=0.2.6"], keep_core=True)
        from diffusers import StableAudioPipeline  # type: ignore

        torch_dtype, dtype_label = _resolve_dtype(str(params.get("dtype") or "auto"), rt, prefer_fp16=True)
        if cache_hit:
            pipe = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                pipe = StableAudioPipeline.from_pretrained(repo_id, torch_dtype=torch_dtype, **tok_kw).to(device)
                cache[cache_key] = pipe

        eff_dur = min(47.0, max(1.0, duration_seconds))
        if duration_seconds > 47.0:
            meta["clamped_duration_seconds"] = eff_dur
        steps = int(params.get("steps") or 100)
        guidance = float(params.get("guidance_scale") if params.get("guidance_scale") is not None else 7.0)
        neg = str(params.get("negative_prompt") or "Low quality, noisy, distorted.")
        gen = torch.Generator(device=device).manual_seed(seed)

        call_kw = {
            "prompt": effective_prompt,
            "negative_prompt": neg,
            "num_inference_steps": steps,
            "audio_end_in_s": eff_dur,
            "guidance_scale": guidance,
            "num_waveforms_per_prompt": 1,
            "generator": gen,
        }
        call_kw.update(extra)

        with _Heartbeat(f"generating stereo music with {model_key}"), torch.inference_mode():
            out = pipe(**_filter_kwargs(pipe.__call__, call_kw))

        sr = int(getattr(pipe.vae, "sampling_rate", 44100))
        saved_path, dur, ch = _save_audio(out.audios[0], sr, output_path, output_format=output_format)
        meta.update({"dtype": dtype_label, "steps": steps, "guidance_scale": guidance})
        return {
            "ok": True,
            "model": model_key,
            "output_path": saved_path,
            "sample_rate": sr,
            "duration_seconds": dur,
            "channels": ch,
            "cache_hit": cache_hit,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": meta,
        }

    if backend == "custom_music":
        torch_dtype, dtype_label = _resolve_dtype(str(params.get("dtype") or "auto"), rt, prefer_fp16=True)
        want_diffusers = str(extra.get("framework") or "").lower() == "diffusers"
        if not want_diffusers:
            try:
                from huggingface_hub import HfApi  # type: ignore

                files = HfApi().list_repo_files(repo_id, **tok_kw)
                want_diffusers = "model_index.json" in files
            except Exception:
                want_diffusers = False

        if want_diffusers:
            from diffusers import DiffusionPipeline  # type: ignore

            if cache_hit:
                pipe = cache[cache_key]
            else:
                with _Heartbeat(f"loading custom diffusers music {repo_id}"):
                    pipe = DiffusionPipeline.from_pretrained(repo_id, torch_dtype=torch_dtype, **tok_kw).to(device)
                    cache[cache_key] = pipe
            gen = torch.Generator(device=device).manual_seed(seed)
            call_kw = {
                "prompt": effective_prompt,
                "negative_prompt": params.get("negative_prompt"),
                "num_inference_steps": int(params.get("steps") or 50),
                "guidance_scale": float(params.get("guidance_scale") or 7.0),
                "audio_end_in_s": min(47.0, max(1.0, duration_seconds)),
                "audio_length_in_s": min(30.0, max(1.0, duration_seconds)),
                "generator": gen,
            }
            call_kw.update({k: v for k, v in extra.items() if k != "framework"})
            with _Heartbeat(f"generating music with {repo_id}"), torch.inference_mode():
                out = pipe(**_filter_kwargs(pipe.__call__, call_kw))
            sr = int(getattr(getattr(pipe, "vae", None), "sampling_rate", 44100 if hasattr(pipe, "vae") else 16000))
            saved_path, dur, ch = _save_audio(out.audios[0], sr, output_path, output_format=output_format)
        else:
            from transformers import AutoModelForTextToWaveform, AutoProcessor  # type: ignore

            if cache_hit:
                processor, model = cache[cache_key]
            else:
                with _Heartbeat(f"loading custom transformers music {repo_id}"):
                    processor = AutoProcessor.from_pretrained(repo_id, **tok_kw)
                    model = AutoModelForTextToWaveform.from_pretrained(repo_id, torch_dtype=torch_dtype, **tok_kw).to(device)
                    model.eval()
                    cache[cache_key] = (processor, model)
            inputs = processor(text=[effective_prompt], padding=True, return_tensors="pt").to(device)
            sr = int(getattr(getattr(model.config, "audio_encoder", None), "sampling_rate", 32000))
            frame_rate = float(getattr(getattr(model.config, "audio_encoder", None), "frame_rate", 50.0))
            max_new_tokens = max(50, min(1503, int(round(min(30.0, max(1.0, duration_seconds)) * frame_rate))))
            with _Heartbeat(f"generating music with {repo_id}"), torch.inference_mode():
                audio_values = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True)
            saved_path, dur, ch = _save_audio(audio_values[0], sr, output_path, output_format=output_format)

        meta.update({"dtype": dtype_label, "framework": "diffusers" if want_diffusers else "transformers"})
        return {
            "ok": True,
            "model": model_key,
            "output_path": saved_path,
            "sample_rate": sr,
            "duration_seconds": dur,
            "channels": ch,
            "cache_hit": cache_hit,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": meta,
        }

    raise ValueError(f"Unsupported music backend: {backend}")


# =============================================================================
# Modality 2: Video-to-Audio & Sound Effects (SFX / Foley)
# =============================================================================
def _run_sfx(job: Dict[str, Any], rt: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    model_key = str(job.get("model") or "audioldm2-large")
    spec = MODEL_SPECS[model_key]
    params = dict(job.get("params") or {})
    prompt = str(job.get("prompt") or "").strip()
    video_path = job.get("video_path")
    output_path = str(job["output_path"])
    muxed_video_target = job.get("muxed_video_path")
    want_mux = bool(params.get("mux_video", True)) and bool(video_path) and bool(muxed_video_target)
    output_format = str(params.get("output_format") or "wav").lower()
    reload_model = bool(job.get("reload_model", False))
    seed = _set_seed(params.get("seed"))

    if params.get("duration_seconds") is not None:
        duration_seconds = float(params["duration_seconds"])
    elif video_path:
        probed = _probe_video_duration(str(video_path))
        duration_seconds = min(30.0, max(1.0, probed)) if probed else 8.0
    else:
        duration_seconds = 8.0

    if spec["backend"] == "demo":
        out_f, dur = _write_demo_tones_wav(
            output_path,
            duration_sec=min(duration_seconds, 3.0),
            freqs=(180.0,),
            sr=24000,
            channels=1,
            sweep=True,
            output_format=output_format,
        )
        muxed_out: Optional[str] = None
        if want_mux and video_path and muxed_video_target:
            muxed_out = _mux_video_audio(str(video_path), out_f, str(muxed_video_target))
            if muxed_out is None:
                # Demo fallback for unit tests using placeholder dummy .mp4 files
                mp = Path(str(muxed_video_target))
                mp.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(video_path), str(mp))
                muxed_out = str(mp)
        return {
            "ok": True,
            "model": "demo",
            "output_path": out_f,
            "muxed_video_path": muxed_out,
            "sample_rate": 24000,
            "duration_seconds": dur,
            "cache_hit": True,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": {"backend": "demo", "prompt": prompt, "video_mode": bool(video_path), "seed": seed},
        }

    backend = spec["backend"]
    repo_id = str(params.get("model_id") or spec["repo_id"]).strip()
    if not repo_id:
        raise ValueError("`model_id` is required when using `custom-sfx`.")

    _ensure_base_deps()
    _ensure_disk_headroom(min_free_gb=35.0, keep_substr=repo_id.replace("/", "--"))

    cache = _get_cache()
    cache_key = f"sfx|{model_key}|{repo_id}|{params.get('dtype', 'auto')}"
    cache_hit = (not reload_model) and (cache_key in cache)
    if not cache_hit:
        clear_model_cache()

    import torch  # type: ignore

    device = "cuda" if rt.get("cuda_available") else "cpu"
    tok = os.environ.get("HF_TOKEN") or None
    tok_kw: Dict[str, Any] = {"token": tok} if tok else {}
    extra = params.get("extra_params") if isinstance(params.get("extra_params"), dict) else {}
    meta: Dict[str, Any] = {"backend": backend, "repo_id": repo_id, "prompt": prompt, "seed": seed}

    if backend == "diffusers_audioldm2":
        if video_path:
            raise ValueError(
                f"Model '{model_key}' only supports text-to-SFX. Use `mmaudio-large-44k-v2` or `mmaudio-medium-44k` for Video-to-Audio."
            )
        from diffusers import AudioLDM2Pipeline  # type: ignore
        from transformers import GPT2LMHeadModel  # type: ignore

        torch_dtype, dtype_label = _resolve_dtype(str(params.get("dtype") or "auto"), rt, prefer_fp16=True)
        if cache_hit:
            pipe = cache[cache_key]
        else:
            with _Heartbeat(f"loading {model_key}"):
                # Preload GPT2LMHeadModel explicitly: cvssp/audioldm2-large config marks GPT2Model which lacks GenerationMixin
                lm = GPT2LMHeadModel.from_pretrained(
                    repo_id, subfolder="language_model", torch_dtype=torch_dtype, **tok_kw
                )
                pipe = AudioLDM2Pipeline.from_pretrained(
                    repo_id, language_model=lm, torch_dtype=torch_dtype, **tok_kw
                ).to(device)
                cache[cache_key] = pipe

        eff_dur = min(30.0, max(1.0, duration_seconds))
        steps = int(params.get("steps") or 50)
        guidance = float(params.get("guidance_scale") if params.get("guidance_scale") is not None else 3.5)
        neg = str(params.get("negative_prompt") or "Low quality, distorted, muffled.")
        gen = torch.Generator(device=device).manual_seed(seed)

        call_kw = {
            "prompt": prompt,
            "negative_prompt": neg,
            "num_inference_steps": steps,
            "audio_length_in_s": eff_dur,
            "guidance_scale": guidance,
            "generator": gen,
        }
        call_kw.update(extra)

        with _Heartbeat(f"generating SFX with {model_key}"), torch.inference_mode():
            out = pipe(**_filter_kwargs(pipe.__call__, call_kw))

        sr = 16000
        saved_path, dur, _ch = _save_audio(out.audios[0], sr, output_path, output_format=output_format)
        meta.update({"dtype": dtype_label, "steps": steps, "guidance_scale": guidance})
        return {
            "ok": True,
            "model": model_key,
            "output_path": saved_path,
            "muxed_video_path": None,
            "sample_rate": sr,
            "duration_seconds": dur,
            "cache_hit": cache_hit,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": meta,
        }

    if backend == "mmaudio":
        if importlib.util.find_spec("mmaudio") is None:
            _pip_install(MMAUDIO_HELPER_DEPS, keep_core=True)
            _pip_install(["git+https://github.com/hkchengrex/MMAudio.git"], no_deps=True)
        from mmaudio.eval_utils import all_model_cfg, generate, load_video  # type: ignore
        from mmaudio.model.flow_matching import FlowMatching  # type: ignore
        from mmaudio.model.networks import get_my_mmaudio  # type: ignore
        from mmaudio.model.utils.features_utils import FeaturesUtils  # type: ignore

        variant = str(spec.get("variant") or "large_44k_v2")
        if variant not in all_model_cfg:
            raise ValueError(f"Unknown MMAudio variant: {variant}")

        if (
            str(params.get("dtype") or "auto").strip().lower() == "auto"
            and rt.get("cuda_available")
            and not rt.get("bf16_supported")
        ):
            torch_dtype, dtype_label = torch.float32, "float32"
        else:
            torch_dtype, dtype_label = _resolve_dtype(str(params.get("dtype") or "auto"), rt)
        mmaudio_dir = Path("/content/.cache/mmaudio") if os.path.isdir("/content") else (Path.home() / ".cache" / "mmaudio")
        mmaudio_dir.mkdir(parents=True, exist_ok=True)

        if cache_hit:
            net, feature_utils, mcfg = cache[cache_key]
        else:
            prev_cwd = os.getcwd()
            try:
                os.chdir(str(mmaudio_dir))
                mcfg = all_model_cfg[variant]
                with _Heartbeat(f"downloading & loading {model_key}"):
                    mcfg.download_if_needed()
                    net = get_my_mmaudio(mcfg.model_name).to(device, torch_dtype).eval()
                    net.load_weights(torch.load(mcfg.model_path, map_location=device, weights_only=True))
                    feature_utils = FeaturesUtils(
                        tod_vae_ckpt=mcfg.vae_path,
                        synchformer_ckpt=mcfg.synchformer_ckpt,
                        enable_conditions=True,
                        mode=mcfg.mode,
                        bigvgan_vocoder_ckpt=mcfg.bigvgan_16k_path,
                        need_vae_encoder=False,
                    ).to(device, torch_dtype).eval()
                    cache[cache_key] = (net, feature_utils, mcfg)
            finally:
                os.chdir(prev_cwd)

        eff_dur = min(30.0, max(1.0, duration_seconds))
        steps = int(params.get("steps") or 25)
        cfg_strength = float(params.get("guidance_scale") if params.get("guidance_scale") is not None else 4.5)
        neg = str(params.get("negative_prompt") or "")

        if video_path:
            video_info = load_video(Path(str(video_path)), eff_dur, load_all_frames=False)
            clip_frames = video_info.clip_frames.unsqueeze(0)
            sync_frames = video_info.sync_frames.unsqueeze(0)
            eff_dur = float(video_info.duration_sec)
        else:
            clip_frames = None
            sync_frames = None

        seq_cfg = mcfg.seq_cfg
        seq_cfg.duration = eff_dur
        net.update_seq_lengths(seq_cfg.latent_seq_len, seq_cfg.clip_seq_len, seq_cfg.sync_seq_len)

        rng = torch.Generator(device=device)
        rng.manual_seed(seed)
        fm = FlowMatching(min_sigma=0, inference_mode="euler", num_steps=steps)

        with _Heartbeat(f"synthesizing {'video-to-audio' if video_path else 'SFX'} with {model_key}"), torch.inference_mode():
            audios = generate(
                clip_frames,
                sync_frames,
                [prompt],
                negative_text=[neg],
                feature_utils=feature_utils,
                net=net,
                fm=fm,
                rng=rng,
                cfg_strength=cfg_strength,
            )

        wav_arr = audios.float().cpu()[0]
        sr = int(seq_cfg.sampling_rate)
        saved_path, dur, _ch = _save_audio(wav_arr, sr, output_path, output_format=output_format)

        muxed_out = None
        if want_mux and video_path and muxed_video_target:
            with _Heartbeat("muxing generated audio into video"):
                muxed_out = _mux_video_audio(str(video_path), saved_path, str(muxed_video_target))

        meta.update(
            {
                "variant": variant,
                "dtype": dtype_label,
                "steps": steps,
                "guidance_scale": cfg_strength,
                "video_mode": bool(video_path),
                "muxed": bool(muxed_out),
            }
        )
        return {
            "ok": True,
            "model": model_key,
            "output_path": saved_path,
            "muxed_video_path": muxed_out,
            "sample_rate": sr,
            "duration_seconds": dur,
            "cache_hit": cache_hit,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": meta,
        }

    if backend == "custom_sfx":
        from diffusers import DiffusionPipeline  # type: ignore

        torch_dtype, dtype_label = _resolve_dtype(str(params.get("dtype") or "auto"), rt, prefer_fp16=True)
        if cache_hit:
            pipe = cache[cache_key]
        else:
            with _Heartbeat(f"loading custom SFX {repo_id}"):
                pipe = DiffusionPipeline.from_pretrained(repo_id, torch_dtype=torch_dtype, **tok_kw).to(device)
                cache[cache_key] = pipe

        eff_dur = min(30.0, max(1.0, duration_seconds))
        steps = int(params.get("steps") or 50)
        guidance = float(params.get("guidance_scale") if params.get("guidance_scale") is not None else 3.5)
        gen = torch.Generator(device=device).manual_seed(seed)
        call_kw = {
            "prompt": prompt,
            "negative_prompt": params.get("negative_prompt"),
            "num_inference_steps": steps,
            "audio_length_in_s": eff_dur,
            "audio_end_in_s": eff_dur,
            "guidance_scale": guidance,
            "generator": gen,
        }
        call_kw.update(extra)
        with _Heartbeat(f"generating custom SFX with {repo_id}"), torch.inference_mode():
            out = pipe(**_filter_kwargs(pipe.__call__, call_kw))
        sr = int(getattr(getattr(pipe, "vae", None), "sampling_rate", 16000))
        saved_path, dur, _ch = _save_audio(out.audios[0], sr, output_path, output_format=output_format)
        meta.update({"dtype": dtype_label, "steps": steps, "guidance_scale": guidance})
        return {
            "ok": True,
            "model": model_key,
            "output_path": saved_path,
            "muxed_video_path": None,
            "sample_rate": sr,
            "duration_seconds": dur,
            "cache_hit": cache_hit,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": meta,
        }

    raise ValueError(f"Unsupported SFX backend: {backend}")


# =============================================================================
# Modality 3: Audio Stem Separation (Demucs v4)
# =============================================================================
def _run_separate(job: Dict[str, Any], rt: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    model_key = str(job.get("model") or "htdemucs")
    spec = MODEL_SPECS[model_key]
    params = dict(job.get("params") or {})
    audio_path = str(job["audio_path"])
    output_dir = Path(str(job["output_dir"]))
    output_prefix = str(job.get("output_prefix") or "sep")
    output_format = str(params.get("output_format") or "wav").lower()
    if output_format not in {"wav", "mp3", "flac"}:
        output_format = "wav"
    reload_model = bool(job.get("reload_model", False))
    shifts = max(1, min(5, int(params.get("shifts") or 1)))
    overlap = max(0.1, min(0.5, float(params.get("overlap") if params.get("overlap") is not None else 0.25)))
    output_dir.mkdir(parents=True, exist_ok=True)

    if spec["backend"] == "demo":
        avail = tuple(spec.get("stems") or ("vocals", "drums", "bass", "other"))
        requested = _resolve_requested_stems(params.get("stems"), avail)
        stem_freqs = {
            "vocals": (440.0, 554.37),
            "drums": (110.0, 165.0),
            "bass": (82.41, 123.47),
            "other": (329.63, 493.88),
            "guitar": (392.0, 587.33),
            "piano": (261.63, 392.0),
            "no_vocals": (110.0, 220.0, 329.63),
        }
        stems_map: Dict[str, str] = {}
        out_paths: List[str] = []
        dur = 1.5
        for stem in requested:
            target = output_dir / f"{output_prefix}_{stem}.{output_format}"
            saved, dur = _write_demo_tones_wav(
                str(target),
                duration_sec=1.5,
                freqs=stem_freqs.get(stem, (293.66, 440.0)),
                sr=24000,
                channels=2,
                output_format=output_format,
            )
            stems_map[stem] = saved
            out_paths.append(saved)
        return {
            "ok": True,
            "model": "demo",
            "stems_map": stems_map,
            "output_paths": out_paths,
            "sample_rate": 24000,
            "duration_seconds": dur,
            "cache_hit": True,
            "elapsed_seconds": round(time.time() - t0, 3),
            "runtime": rt,
            "metadata": {
                "backend": "demo",
                "available_stems": list(avail),
                "requested_stems": requested,
                "shifts": shifts,
                "overlap": overlap,
            },
        }

    if spec["backend"] != "demucs":
        raise ValueError(f"Unsupported separation backend: {spec['backend']}")

    _ensure_base_deps()
    _ensure_disk_headroom(min_free_gb=25.0)

    if importlib.util.find_spec("demucs") is None:
        # Install clean runtime deps + demucs --no-deps to avoid demucs's legacy torchaudio<2.1 pin
        _pip_install(DEMUCS_HELPER_DEPS, keep_core=True)
        _pip_install(["demucs>=4.0.0"], no_deps=True)

    import librosa  # type: ignore
    import numpy as np  # type: ignore
    import soundfile as sf  # type: ignore
    import torch  # type: ignore
    from demucs.apply import apply_model  # type: ignore
    from demucs.pretrained import get_model  # type: ignore

    demucs_name = str(spec["repo_id"])
    cache = _get_cache()
    cache_key = f"separate|{demucs_name}"
    cache_hit = (not reload_model) and (cache_key in cache)
    if not cache_hit:
        clear_model_cache()

    device = "cuda" if rt.get("cuda_available") else "cpu"
    if cache_hit:
        dmodel = cache[cache_key]
    else:
        with _Heartbeat(f"loading Demucs model {demucs_name}"):
            dmodel = get_model(demucs_name)
            dmodel.to(device)
            dmodel.eval()
            cache[cache_key] = dmodel

    target_sr = int(getattr(dmodel, "samplerate", 44100))
    available_sources = tuple(str(s).lower() for s in getattr(dmodel, "sources", spec.get("stems") or ()))
    requested = _resolve_requested_stems(params.get("stems"), available_sources)

    wav_44k = _extract_audio_wav(audio_path, target_sr=target_sr, channels=2)
    audio_np, loaded_sr = sf.read(wav_44k, dtype="float32", always_2d=True)
    # audio_np shape: (samples, channels)
    if audio_np.shape[1] == 1:
        audio_np = np.repeat(audio_np, 2, axis=1)
    elif audio_np.shape[1] > 2:
        audio_np = audio_np[:, :2]

    if int(loaded_sr) != target_sr:
        ch0 = librosa.resample(audio_np[:, 0], orig_sr=int(loaded_sr), target_sr=target_sr)
        ch1 = librosa.resample(audio_np[:, 1], orig_sr=int(loaded_sr), target_sr=target_sr)
        audio_np = np.stack([ch0, ch1], axis=1).astype(np.float32)

    mix = torch.from_numpy(audio_np.T.copy()).to(torch.float32)  # (2, samples)
    ref = mix.mean(0)
    ref_mean = ref.mean()
    ref_std = ref.std() + 1e-8
    mix_norm = (mix - ref_mean) / ref_std

    with _Heartbeat(f"separating stems with {demucs_name}"), torch.inference_mode():
        sources = apply_model(
            dmodel,
            mix_norm.unsqueeze(0),
            device=device,
            shifts=shifts,
            split=True,
            overlap=overlap,
            progress=False,
        )[0]
    sources = (sources.cpu() * ref_std + ref_mean).numpy()  # (num_sources, 2, samples)

    source_map: Dict[str, Any] = {
        name: sources[idx] for idx, name in enumerate(available_sources)
    }

    stems_map = {}
    out_paths = []
    dur = round(float(audio_np.shape[0]) / max(1, target_sr), 3)
    for stem in requested:
        if stem in source_map:
            stem_arr = source_map[stem]
        elif stem.startswith("no_") and stem[3:] in source_map:
            excl = stem[3:]
            others = [arr for k, arr in source_map.items() if k != excl]
            stem_arr = np.sum(others, axis=0)
        else:
            raise ValueError(f"Cannot build stem '{stem}' from available sources: {available_sources}")

        target = output_dir / f"{output_prefix}_{stem}.{output_format}"
        saved, dur, _ch = _save_audio(stem_arr, target_sr, str(target), output_format=output_format)
        stems_map[stem] = saved
        out_paths.append(saved)

    return {
        "ok": True,
        "model": model_key,
        "stems_map": stems_map,
        "output_paths": out_paths,
        "sample_rate": target_sr,
        "duration_seconds": dur,
        "cache_hit": cache_hit,
        "elapsed_seconds": round(time.time() - t0, 3),
        "runtime": rt,
        "metadata": {
            "backend": "demucs",
            "demucs_model": demucs_name,
            "available_stems": list(available_sources),
            "requested_stems": requested,
            "shifts": shifts,
            "overlap": overlap,
        },
    }


def _materialize_remote_url(value: Optional[str], label: str, jid: str, default_ext: str = ".wav") -> Optional[str]:
    if not value or not str(value).strip():
        return None
    raw = str(value).strip()
    if not raw.lower().startswith(("http://", "https://")):
        return raw
    root = os.environ.get("COLAB_MUSIC_REMOTE_ROOT") or "/content/colab_music_studio_worker"
    in_dir = Path(root) / "inputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    ct_map = {
        "audio/wav": ".wav",
        "audio/x-wav": ".wav",
        "audio/mpeg": ".mp3",
        "audio/flac": ".flac",
        "audio/ogg": ".ogg",
        "audio/mp4": ".m4a",
        "audio/aac": ".aac",
        "video/mp4": ".mp4",
        "video/quicktime": ".mov",
        "video/webm": ".webm",
    }
    valid_exts = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".mp4", ".mov", ".mkv", ".webm"}
    last_exc: Optional[Exception] = None
    data = b""
    ctype = ""
    for attempt in range(4):
        req = urllib.request.Request(raw, headers={"User-Agent": "colab-music-studio/1.0.2"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
                ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))
    if last_exc is not None:
        raise RuntimeError(f"Colab worker failed to download {label} URL: {last_exc}") from last_exc
    if not data:
        raise RuntimeError(f"Colab worker downloaded empty {label} URL.")
    ext = Path(urllib.parse.urlparse(raw).path).suffix.lower()
    if ext not in valid_exts:
        ext = ct_map.get(ctype, default_ext)
    dest = in_dir / f"{label}_{jid}{ext}"
    dest.write_bytes(data)
    print(f"[colab-music-studio] Downloaded {label} directly on Colab ({len(data)} bytes) -> {dest}", flush=True)
    return str(dest)


def _materialize_job_urls(job: Dict[str, Any]) -> Dict[str, Any]:
    jid = str(job.get("job_id") or "job")
    out = dict(job)
    for key, label, dext in (
        ("ref_audio_path", "ref_audio", ".wav"),
        ("video_path", "video", ".mp4"),
        ("audio_path", "audio", ".wav"),
    ):
        if out.get(key):
            out[key] = _materialize_remote_url(str(out[key]), label, jid, default_ext=dext)
    return out


def _run_job(job: Dict[str, Any]) -> Dict[str, Any]:
    action = str(job.get("action") or "probe").strip().lower()
    rt = probe_runtime()
    if action == "probe":
        return {"ok": True, "action": "probe", "runtime": rt}
    if action == "warmup":
        _ensure_base_deps()
        return {"ok": True, "action": "warmup", "model": job.get("model"), "runtime": probe_runtime()}
    job = _materialize_job_urls(job)
    if action == "music_generate":
        return _run_music(job, rt)
    if action == "sfx_generate":
        return _run_sfx(job, rt)
    if action == "audio_separate":
        return _run_separate(job, rt)
    raise ValueError(f"Unsupported remote music action: {action}")


def main_from_env() -> None:
    job_path = os.environ.get("COLAB_MUSIC_JOB_PATH")
    if not job_path or not os.path.isfile(job_path):
        raise RuntimeError(f"COLAB_MUSIC_JOB_PATH not found: {job_path}")
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    result_path = job.get("result_path")
    try:
        res = _run_job(job)
    except Exception as exc:
        res = {
            "ok": False,
            "error": f"{exc.__class__.__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    if result_path:
        try:
            Path(result_path).parent.mkdir(parents=True, exist_ok=True)
            Path(result_path).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    print(f"{RESULT_SENTINEL}{json.dumps(res, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main_from_env()
