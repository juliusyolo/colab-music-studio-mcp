"""Universal Zero-Dependency Stdio MCP Server for Colab Music & SFX Studio.

Unified single MCP service covering 3 open-source audio creation & processing modalities on Google Colab GPUs:
- Music & Song Generation (`music_generate`): MusicGen (Small/Medium/Large/Stereo/Melody), ACE-Step v1 3.5B (full songs with lyrics up to 180s), Stable Audio Open 1.0 (44.1kHz stereo up to 47s), custom HF music models.
- Video-to-Audio & Sound Effects (`sfx_generate`): AudioLDM2 (Large/Music), MMAudio (Large 44k v2 / Medium 44k with synchronized Video-to-Audio Foley + optional MP4 muxing), custom HF SFX models.
- Audio Stem Separation (`audio_separate`): Demucs v4 (`htdemucs`, `htdemucs_ft`, `htdemucs_6s`, `mdx_extra`) for 4/6-stem or two-stem vocal/karaoke isolation from audio or video.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from typing import Any, Dict, List, Optional, TextIO, Tuple

from . import __version__
from .client import ColabMusicClient, ColabMusicError
from .config import MusicStudioConfig, load_config
from .jobs import cancel_job, get_job_status, start_background_job
from .models import MUSIC_MODELS

SERVER_NAME = "colab-music-studio-mcp"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

SERVER_INSTRUCTIONS = (
    "Colab Music & SFX Studio runs mainstream open-source AI music, sound effects, video-to-audio Foley, and stem separation models on Google Colab GPUs in one unified service:\n"
    "- Music & Song Generation (`music_generate`): `musicgen-small`, `musicgen-medium`, `musicgen-large`, `musicgen-stereo-medium`, `musicgen-melody` (audio melody conditioning), `ace-step-v1-3.5b` (full songs with `lyrics` or `[instrumental]` up to 180s), `stable-audio-open` (44.1kHz stereo up to 47s, gated HF token), `custom-music`\n"
    "- Video-to-Audio & SFX (`sfx_generate`): `audioldm2-large`, `audioldm2-music` (fast ungated SFX/ambient), `mmaudio-large-44k-v2`, `mmaudio-medium-44k` (synchronized Video-to-Audio Foley + optional `mux_video=true` synced MP4 output), `custom-sfx`\n"
    "- Audio Stem Separation (`audio_separate`): `htdemucs`, `htdemucs_ft`, `htdemucs_6s` (6 stems incl. guitar & piano), `mdx_extra` (Demucs v4 4/6-stem or vocal/karaoke extraction from audio or video)\n\n"
    "Workflow:\n"
    "1. Call `music_list_models(task='all'|'music'|'sfx'|'separate')` or `music_doctor` to inspect models and Colab readiness.\n"
    "2. Call `music_generate`, `sfx_generate`, or `audio_separate`. Long downloads/inference run detached in the background and return `job_id` within `wait_seconds`.\n"
    "3. If `status == 'running'`, poll `music_job_status(job_id=..., wait_seconds=60)` until `status == 'completed'`.\n"
    "4. Always call `music_stop_session` when finished to stop Google Colab Compute Units billing."
)

_MAX_MCP_WAIT_SECONDS = 540.0
_GPU_ENUM = ["AUTO", "H100", "A100", "L4", "G4", "T4", "CPU"]
_ALL_MODELS = list(MUSIC_MODELS.keys())
_MUSIC_MODELS = [k for k, v in MUSIC_MODELS.items() if v.task in {"music", "all"}]
_SFX_MODELS = [k for k, v in MUSIC_MODELS.items() if v.task in {"sfx", "all"}]
_SEPARATE_MODELS = [k for k, v in MUSIC_MODELS.items() if v.task in {"separate", "all"}]


def _clamp_wait(raw: Any, default: float = 20.0) -> float:
    if raw is None:
        return default
    try:
        return max(0.0, min(_MAX_MCP_WAIT_SECONDS, float(raw)))
    except Exception:
        return default


TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "music_list_models",
        "description": "List all built-in mainstream open-source Music Generation, Video-to-Audio/SFX, and Stem Separation models with repo IDs, sample rates, capabilities, license, and GPU recommendations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "enum": ["all", "music", "sfx", "separate"],
                    "description": "Optional filter: all (default), music, sfx, or separate.",
                }
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "music_doctor",
        "description": "Check bundled/local Google Colab CLI, OAuth/ADC login status, Compute Units balance, HF_TOKEN readiness, and setup steps.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "music_sessions",
        "description": "List all active Google Colab sessions on the authenticated account.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "music_status",
        "description": "Check target Colab session status and Compute Units balance; optionally probe remote GPU hardware and cached music/audio models.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "probe_remote": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "music_start_session",
        "description": "Provision or reuse a persistent Colab GPU VM (with AUTO fallback L4 -> A100 -> T4), sync worker, and optionally pre-install base audio dependencies.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "high_mem": {"type": "boolean"},
                "model": {"type": "string", "enum": _ALL_MODELS},
                "warmup": {"type": "boolean"},
                "force_recreate": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "music_generate",
        "description": "Music & Song Generation: compose instrumental tracks, melody-conditioned music, or full songs with lyrics on Google Colab using MusicGen (Small/Medium/Large/Stereo/Melody), ACE-Step v1 3.5B (up to 180s), Stable Audio Open 1.0 (44.1kHz stereo up to 47s), or custom HF music repos, downloading wav/mp3/flac/ogg locally.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "minLength": 1, "description": "Text description of genre, mood, instruments, tempo, and style."},
                "model": {"type": "string", "enum": _MUSIC_MODELS},
                "model_id": {"type": "string", "description": "Custom Hugging Face music repo ID (required for custom-music)."},
                "lyrics": {"type": "string", "description": "Song lyrics with section tags like [verse]/[chorus] or '[instrumental]' (used by ace-step-v1-3.5b)."},
                "negative_prompt": {"type": "string", "description": "Unwanted audio artifacts to steer away from (e.g. Stable Audio Open)."},
                "duration_seconds": {"type": "number", "minimum": 1, "maximum": 180, "description": "Target audio length in seconds (MusicGen up to 30s, Stable Audio up to 47s, ACE-Step up to 180s)."},
                "ref_audio": {"type": "string", "description": "Local path to reference melody/audio clip (musicgen-melody conditioning or ace-step audio2audio)."},
                "guidance_scale": {"type": "number", "minimum": 0, "maximum": 30},
                "steps": {"type": "integer", "minimum": 5, "maximum": 250, "description": "Diffusion/flow-matching inference steps (ACE-Step / Stable Audio Open)."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 2000, "description": "Top-k sampling for MusicGen."},
                "top_p": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "Nucleus top-p sampling for MusicGen."},
                "temperature": {"type": "number", "minimum": 0.0, "maximum": 2.5},
                "seed": {"type": "integer"},
                "bpm": {"type": "integer", "minimum": 40, "maximum": 240, "description": "Optional target tempo in BPM appended to prompt conditioning."},
                "dtype": {"type": "string", "enum": ["auto", "bfloat16", "float16", "float32"]},
                "output_format": {"type": "string", "enum": ["wav", "mp3", "flac", "ogg"]},
                "output_dir": {"type": "string"},
                "output_name": {"type": "string"},
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "extra_params": {"type": "object"},
                "reload_model": {"type": "boolean"},
                "stop_after": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "sfx_generate",
        "description": "Video-to-Audio & Sound Effects (SFX / Foley): generate sound effects, ambient beds, or synchronized Video-to-Audio Foley on Google Colab using AudioLDM2 (Large/Music) or MMAudio (Large 44k v2 / Medium 44k), with optional `mux_video=true` to download a synced `.mp4` alongside the audio file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Text description of desired sound effects, ambience, or Foley (optional if `video_path` is provided for MMAudio)."},
                "negative_prompt": {"type": "string", "description": "Unwanted sounds to suppress (e.g. 'music, speech, distorted')."},
                "video_path": {"type": "string", "description": "Optional local path to video (.mp4/.mov) for synchronized Video-to-Audio Foley (auto-selects mmaudio-large-44k-v2 when model omitted)."},
                "mux_video": {"type": "boolean", "description": "When `video_path` is provided, also mux generated audio onto the video as a synced `.mp4` (default true)."},
                "model": {"type": "string", "enum": _SFX_MODELS},
                "model_id": {"type": "string", "description": "Custom Hugging Face Diffusers SFX repo ID (required for custom-sfx)."},
                "duration_seconds": {"type": "number", "minimum": 1, "maximum": 30, "description": "Audio duration in seconds (1-30s; defaults to video length when video_path given, else 8s)."},
                "steps": {"type": "integer", "minimum": 5, "maximum": 200},
                "guidance_scale": {"type": "number", "minimum": 0, "maximum": 20},
                "seed": {"type": "integer"},
                "dtype": {"type": "string", "enum": ["auto", "bfloat16", "float16", "float32"]},
                "output_format": {"type": "string", "enum": ["wav", "mp3", "flac", "ogg"]},
                "output_dir": {"type": "string"},
                "output_name": {"type": "string"},
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "extra_params": {"type": "object"},
                "reload_model": {"type": "boolean"},
                "stop_after": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "audio_separate",
        "description": "Audio Stem Separation (Demucs v4): separate audio or video (.wav/.mp3/.m4a/.flac/.ogg/.mp4) into 4 stems (vocals/drums/bass/other), 6 stems (+guitar/piano via htdemucs_6s), or two-stem vocal/karaoke tracks (`no_vocals`) on Google Colab, downloading all produced stem files locally.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "audio_path": {"type": "string", "minLength": 1, "description": "Local path to input audio or video file (44.1kHz stereo audio extracted automatically)."},
                "model": {"type": "string", "enum": _SEPARATE_MODELS},
                "stems": {
                    "description": "Stems to export: 'all' (default), 'vocals', 'no_vocals', 'karaoke' (exports both vocals and no_vocals), or a list like ['vocals', 'no_vocals'] or ['vocals', 'drums'].",
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    ],
                },
                "shifts": {"type": "integer", "minimum": 1, "maximum": 5, "description": "Random shift equivariant stabilization passes (higher improves quality, linearly slower; default 1)."},
                "overlap": {"type": "number", "minimum": 0.1, "maximum": 0.5, "description": "Chunk overlap ratio between split windows (default 0.25)."},
                "output_format": {"type": "string", "enum": ["wav", "mp3", "flac"]},
                "output_dir": {"type": "string"},
                "output_name": {"type": "string"},
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "reload_model": {"type": "boolean"},
                "stop_after": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "required": ["audio_path"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "music_job_status",
        "description": "Poll a running background music/SFX/stem job (start_session / music_generate / sfx_generate / audio_separate) waiting up to wait_seconds, or list recent jobs if job_id is omitted.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "music_job_cancel",
        "description": "Cancel a running local background music/SFX/stem job process by job_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "music_restart_kernel",
        "description": "Restart the remote Colab Python kernel to clear VRAM and cached music/audio models without terminating the VM.",
        "inputSchema": {
            "type": "object",
            "properties": {"session_name": {"type": "string"}},
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "music_stop_session",
        "description": "Terminate one or all active Google Colab sessions immediately to stop Compute Units billing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "stop_all": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    },
]


def _extract_params(args: Dict[str, Any], keys: Tuple[str, ...]) -> Dict[str, Any]:
    return {k: args[k] for k in keys if k in args and args[k] is not None}


class MusicMCPServer:
    def __init__(self, config: MusicStudioConfig) -> None:
        self.config = config
        self.client = ColabMusicClient(config)

    def _call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        args = arguments or {}
        if name == "music_list_models":
            return self.client.list_models(task=args.get("task"))
        if name == "music_doctor":
            return self.client.doctor()
        if name == "music_sessions":
            return self.client.list_sessions()
        if name == "music_status":
            return self.client.status(
                session_name=args.get("session_name"),
                probe_remote=bool(args.get("probe_remote", False)),
            )
        if name == "music_start_session":
            return start_background_job(
                self.config,
                action="start_session",
                kwargs={
                    "session_name": args.get("session_name"),
                    "gpu": args.get("gpu"),
                    "high_mem": args.get("high_mem"),
                    "warmup": bool(args.get("warmup", False)),
                    "model": args.get("model"),
                    "force_recreate": bool(args.get("force_recreate", False)),
                },
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=20.0),
            )
        if name == "music_generate":
            if not args.get("prompt"):
                raise ValueError("`prompt` is required for `music_generate`.")
            params = _extract_params(
                args,
                (
                    "model_id",
                    "lyrics",
                    "negative_prompt",
                    "duration_seconds",
                    "guidance_scale",
                    "steps",
                    "top_k",
                    "top_p",
                    "temperature",
                    "seed",
                    "bpm",
                    "dtype",
                    "output_format",
                    "extra_params",
                ),
            )
            return start_background_job(
                self.config,
                action="music_generate",
                kwargs={
                    "prompt": str(args["prompt"]),
                    "model": args.get("model"),
                    "ref_audio": args.get("ref_audio"),
                    "output_dir": args.get("output_dir"),
                    "output_name": args.get("output_name"),
                    "session_name": args.get("session_name"),
                    "gpu": args.get("gpu"),
                    "params": params,
                    "reload_model": bool(args.get("reload_model", False)),
                    "stop_after": bool(args.get("stop_after", False)),
                },
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=20.0),
            )
        if name == "sfx_generate":
            if not args.get("prompt") and not args.get("video_path"):
                raise ValueError("Provide at least `prompt` or `video_path` for `sfx_generate`.")
            params = _extract_params(
                args,
                (
                    "model_id",
                    "negative_prompt",
                    "mux_video",
                    "duration_seconds",
                    "steps",
                    "guidance_scale",
                    "seed",
                    "dtype",
                    "output_format",
                    "extra_params",
                ),
            )
            return start_background_job(
                self.config,
                action="sfx_generate",
                kwargs={
                    "prompt": args.get("prompt"),
                    "video_path": args.get("video_path"),
                    "model": args.get("model"),
                    "output_dir": args.get("output_dir"),
                    "output_name": args.get("output_name"),
                    "session_name": args.get("session_name"),
                    "gpu": args.get("gpu"),
                    "params": params,
                    "reload_model": bool(args.get("reload_model", False)),
                    "stop_after": bool(args.get("stop_after", False)),
                },
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=20.0),
            )
        if name == "audio_separate":
            if not args.get("audio_path"):
                raise ValueError("`audio_path` is required for `audio_separate`.")
            params = _extract_params(
                args,
                (
                    "stems",
                    "shifts",
                    "overlap",
                    "output_format",
                ),
            )
            return start_background_job(
                self.config,
                action="audio_separate",
                kwargs={
                    "audio_path": str(args["audio_path"]),
                    "model": args.get("model"),
                    "output_dir": args.get("output_dir"),
                    "output_name": args.get("output_name"),
                    "session_name": args.get("session_name"),
                    "gpu": args.get("gpu"),
                    "params": params,
                    "reload_model": bool(args.get("reload_model", False)),
                    "stop_after": bool(args.get("stop_after", False)),
                },
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=20.0),
            )
        if name == "music_job_status":
            return get_job_status(
                self.config,
                job_id=args.get("job_id"),
                wait_seconds=_clamp_wait(args.get("wait_seconds"), default=0.0),
            )
        if name == "music_job_cancel":
            if not args.get("job_id"):
                raise ValueError("`job_id` is required for `music_job_cancel`.")
            return cancel_job(self.config, job_id=str(args["job_id"]))
        if name == "music_restart_kernel":
            return self.client.restart_kernel(session_name=args.get("session_name"))
        if name == "music_stop_session":
            return self.client.stop_session(
                session_name=args.get("session_name"),
                stop_all=bool(args.get("stop_all", False)),
            )
        raise ValueError(f"Unknown tool: {name}")

    def handle_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = msg.get("method")
        req_id = msg.get("id")
        if method == "notifications/initialized":
            return None
        if method == "initialize":
            params = msg.get("params") or {}
            pv = params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": pv,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": __version__},
                    "instructions": SERVER_INSTRUCTIONS,
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}}
        if method == "tools/call":
            params = msg.get("params") or {}
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            try:
                payload = self._call_tool(tool_name, tool_args)
                is_err = payload.get("ok") is False
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                        "isError": is_err,
                    },
                }
            except (ColabMusicError, ValueError, FileNotFoundError) as exc:
                err_obj: Dict[str, Any] = {"ok": False, "error": str(exc)}
                if isinstance(exc, ColabMusicError) and exc.remote_traceback:
                    err_obj["remote_traceback"] = exc.remote_traceback
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_obj, ensure_ascii=False, indent=2)}],
                        "isError": True,
                    },
                }
            except Exception as exc:
                err_obj = {
                    "ok": False,
                    "error": f"{exc.__class__.__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_obj, ensure_ascii=False, indent=2)}],
                        "isError": True,
                    },
                }
        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self, inp: TextIO = sys.stdin, out: TextIO = sys.stdout) -> int:
        for line in inp:
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError as exc:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out.write(json.dumps(resp) + "\n")
                out.flush()
                continue
            resp = self.handle_message(msg)
            if resp is not None:
                out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out.flush()
        return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Colab Music & SFX Studio stdio MCP server")
    parser.add_argument("--config", default=None, help="Optional JSON config file path")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    return MusicMCPServer(cfg).serve_stdio()


if __name__ == "__main__":
    sys.exit(main())
