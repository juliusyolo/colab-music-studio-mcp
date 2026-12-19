"""CLI entrypoint for Colab Music & SFX Studio."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from .client import ColabMusicClient
from .config import load_config


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="colab-music-studio",
        description="Run open-source Music Generation, Video-to-Audio SFX, and Demucs Stem Separation models on Google Colab GPUs",
    )
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_models = sub.add_parser("models")
    p_models.add_argument("--task", default="all", choices=["all", "music", "sfx", "separate"])
    sub.add_parser("doctor")
    sub.add_parser("sessions")

    p_music = sub.add_parser("music")
    p_music.add_argument("prompt")
    p_music.add_argument("--model", default=None)
    p_music.add_argument("--lyrics", default=None)
    p_music.add_argument("--duration", type=float, default=None)
    p_music.add_argument("--ref-audio", default=None)
    p_music.add_argument("--bpm", type=int, default=None)
    p_music.add_argument("--format", default="wav", choices=["wav", "mp3", "flac", "ogg"])
    p_music.add_argument("--output-dir", default=None)

    p_sfx = sub.add_parser("sfx")
    p_sfx.add_argument("--prompt", default=None)
    p_sfx.add_argument("--video", default=None)
    p_sfx.add_argument("--no-mux", action="store_true")
    p_sfx.add_argument("--model", default=None)
    p_sfx.add_argument("--duration", type=float, default=None)
    p_sfx.add_argument("--format", default="wav", choices=["wav", "mp3", "flac", "ogg"])
    p_sfx.add_argument("--output-dir", default=None)

    p_sep = sub.add_parser("separate")
    p_sep.add_argument("audio_path")
    p_sep.add_argument("--model", default=None)
    p_sep.add_argument("--stems", default="all")
    p_sep.add_argument("--shifts", type=int, default=1)
    p_sep.add_argument("--overlap", type=float, default=0.25)
    p_sep.add_argument("--format", default="wav", choices=["wav", "mp3", "flac"])
    p_sep.add_argument("--output-dir", default=None)

    p_restart = sub.add_parser("restart-kernel")
    p_restart.add_argument("--session", default=None)

    p_stop = sub.add_parser("stop")
    p_stop.add_argument("--session", default=None)
    p_stop.add_argument("--all", action="store_true")

    args = parser.parse_args(argv)
    client = ColabMusicClient(load_config(args.config))

    if args.cmd == "models":
        res = client.list_models(task=args.task)
    elif args.cmd == "doctor":
        res = client.doctor()
    elif args.cmd == "sessions":
        res = client.list_sessions()
    elif args.cmd == "music":
        params: Dict[str, Any] = {"output_format": args.format}
        if args.lyrics is not None:
            params["lyrics"] = args.lyrics
        if args.duration is not None:
            params["duration_seconds"] = args.duration
        if args.bpm is not None:
            params["bpm"] = args.bpm
        res = client.generate_music(
            prompt=args.prompt,
            model=args.model,
            ref_audio=args.ref_audio,
            output_dir=args.output_dir,
            params=params,
        )
    elif args.cmd == "sfx":
        params = {"output_format": args.format, "mux_video": not args.no_mux}
        if args.duration is not None:
            params["duration_seconds"] = args.duration
        res = client.generate_sfx(
            prompt=args.prompt,
            video_path=args.video,
            model=args.model,
            output_dir=args.output_dir,
            params=params,
        )
    elif args.cmd == "separate":
        stems_val: Any = [s.strip() for s in args.stems.split(",")] if "," in args.stems else args.stems
        res = client.separate_audio(
            audio_path=args.audio_path,
            model=args.model,
            output_dir=args.output_dir,
            params={
                "stems": stems_val,
                "shifts": args.shifts,
                "overlap": args.overlap,
                "output_format": args.format,
            },
        )
    elif args.cmd == "restart-kernel":
        res = client.restart_kernel(session_name=args.session)
    elif args.cmd == "stop":
        res = client.stop_session(session_name=args.session, stop_all=args.all)
    else:
        raise ValueError(f"Unknown command: {args.cmd}")

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
