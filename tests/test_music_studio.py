"""Unit and fake-colab integration tests for Colab Music & SFX Studio MCP."""

from __future__ import annotations

import io
import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from colab_music_studio.cli import main as cli_main  # noqa: E402
from colab_music_studio.config import MusicStudioConfig, parse_gpu_ladder  # noqa: E402
from colab_music_studio.mcp_server import TOOL_DEFINITIONS, MusicMCPServer  # noqa: E402
from colab_music_studio.models import MUSIC_MODELS, list_models_payload, normalize_music_model  # noqa: E402
from colab_music_studio.remote_worker import _resolve_requested_stems  # noqa: E402


FAKE_COLAB_SCRIPT = r"""#!/usr/bin/env python3
import json, os, shutil, subprocess, sys
from pathlib import Path

STATE = Path(os.environ["FAKE_COLAB_STATE"])
STATE.mkdir(parents=True, exist_ok=True)
SESS_FILE = STATE / "sessions.json"
REMOTE = STATE / "remote"
REMOTE.mkdir(parents=True, exist_ok=True)

def load_s():
    return json.loads(SESS_FILE.read_text()) if SESS_FILE.is_file() else {}

def save_s(d):
    SESS_FILE.write_text(json.dumps(d))

def map_r(p):
    if str(p).startswith(str(REMOTE)):
        return Path(p)
    return REMOTE / p.lstrip("/")

args = sys.argv[1:]
while args and args[0] in ("--auth", "--config"):
    args = args[2:]

cmd = args[0] if args else ""
rest = args[1:]

if cmd == "version":
    print("google-colab-cli 0.8.0-fake")
    sys.exit(0)
if cmd == "usage":
    print("Compute Units Balance: 99.50")
    sys.exit(0)
if cmd == "sessions":
    print(json.dumps(load_s()))
    sys.exit(0)
if cmd == "status":
    name = rest[rest.index("-s") + 1]
    s = load_s()
    if name in s:
        print(f"Session {name} running ({s[name]})")
        sys.exit(0)
    print(f"Session not found: {name}", file=sys.stderr)
    sys.exit(1)
if cmd == "new":
    name = rest[rest.index("-s") + 1]
    gpu = rest[rest.index("--gpu") + 1] if "--gpu" in rest else "CPU"
    if gpu == "L4" and os.environ.get("FAKE_503_L4") == "1":
        print("HTTP 503 Service Unavailable: no backend capacity for L4", file=sys.stderr)
        sys.exit(1)
    s = load_s()
    s[name] = gpu
    save_s(s)
    print(f"Created {name} ({gpu})")
    sys.exit(0)
if cmd == "upload":
    src, dst = rest[-2], rest[-1]
    target = map_r(dst)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, target)
    print(f"Uploaded {src} -> {dst}")
    sys.exit(0)
if cmd == "download":
    src, dst = rest[-2], rest[-1]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(map_r(src), dst)
    print(f"Downloaded {src} -> {dst}")
    sys.exit(0)
if cmd == "exec":
    env = dict(os.environ)
    i = 0
    while i < len(rest):
        if rest[i] == "--env" and i + 1 < len(rest):
            k, v = rest[i + 1].split("=", 1)
            if k in ("COLAB_MUSIC_REMOTE_ROOT", "COLAB_MUSIC_JOB_PATH"):
                v = str(map_r(v))
            env[k] = v
            i += 2
        else:
            i += 1
    code = sys.stdin.read()
    jp = env.get("COLAB_MUSIC_JOB_PATH")
    if jp and os.path.isfile(jp):
        job = json.loads(Path(jp).read_text())
        for k in ("audio_path", "ref_audio_path", "video_path", "output_path", "output_dir", "muxed_video_path", "result_path"):
            if job.get(k) and str(job[k]).startswith("/content/"):
                job[k] = str(map_r(str(job[k])))
        Path(jp).write_text(json.dumps(job))
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    sys.exit(proc.returncode)
if cmd == "restart-kernel":
    print("Restarted kernel")
    sys.exit(0)
if cmd == "stop":
    if "--all" in rest:
        save_s({})
    else:
        name = rest[rest.index("-s") + 1]
        s = load_s()
        s.pop(name, None)
        save_s(s)
    print("Stopped")
    sys.exit(0)
print(f"Unknown cmd: {cmd}", file=sys.stderr)
sys.exit(2)
"""


def _make_dummy_wav(path: Path) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(b"\x00\x00\x00\x00" * 2205)
    return path


class MusicStudioUnitTests(unittest.TestCase):
    def test_models_and_aliases(self) -> None:
        self.assertEqual(len(MUSIC_MODELS), 18)
        self.assertEqual(normalize_music_model("musicgen", expected_task="music"), "musicgen-medium")
        self.assertEqual(normalize_music_model("musicgen-stereo", expected_task="music"), "musicgen-stereo-medium")
        self.assertEqual(normalize_music_model("ace-step", expected_task="music"), "ace-step-v1-3.5b")
        self.assertEqual(normalize_music_model("stable-audio", expected_task="music"), "stable-audio-open")
        self.assertEqual(normalize_music_model("audioldm2", expected_task="sfx"), "audioldm2-large")
        self.assertEqual(normalize_music_model("mmaudio", expected_task="sfx"), "mmaudio-large-44k-v2")
        self.assertEqual(normalize_music_model("demucs", expected_task="separate"), "htdemucs")
        self.assertEqual(normalize_music_model("demucs-6s", expected_task="separate"), "htdemucs_6s")
        self.assertEqual(normalize_music_model("custom", expected_task="music"), "custom-music")
        self.assertEqual(normalize_music_model("custom", expected_task="sfx"), "custom-sfx")
        self.assertTrue(MUSIC_MODELS["stable-audio-open"].gated)
        self.assertFalse(MUSIC_MODELS["ace-step-v1-3.5b"].gated)
        with self.assertRaises(ValueError):
            normalize_music_model("htdemucs", expected_task="music")
        with self.assertRaises(ValueError):
            normalize_music_model("custom", expected_task="separate")

    def test_task_filter(self) -> None:
        music = list_models_payload("music")
        sfx = list_models_payload("sfx")
        sep = list_models_payload("separate")
        self.assertTrue(all(m["task"] in {"music", "all"} for m in music))
        self.assertTrue(all(m["task"] in {"sfx", "all"} for m in sfx))
        self.assertTrue(all(m["task"] in {"separate", "all"} for m in sep))
        self.assertGreaterEqual(len(music), 9)
        self.assertGreaterEqual(len(sfx), 6)
        self.assertGreaterEqual(len(sep), 5)

    def test_stem_resolution(self) -> None:
        avail4 = ("vocals", "drums", "bass", "other")
        self.assertEqual(_resolve_requested_stems("all", avail4), ["vocals", "drums", "bass", "other"])
        self.assertEqual(_resolve_requested_stems("vocals", avail4), ["vocals"])
        self.assertEqual(_resolve_requested_stems("no_vocals", avail4), ["no_vocals"])
        self.assertEqual(_resolve_requested_stems("karaoke", avail4), ["vocals", "no_vocals"])
        self.assertEqual(_resolve_requested_stems(["vocals", "no_vocals"], avail4), ["vocals", "no_vocals"])
        self.assertEqual(_resolve_requested_stems("instrumental", avail4), ["no_vocals"])
        with self.assertRaises(ValueError):
            _resolve_requested_stems("saxophone", avail4)

    def test_gpu_ladder(self) -> None:
        self.assertEqual(parse_gpu_ladder("L4:hm,T4"), (("L4", True), ("T4", False)))

    def test_manifest_matches_mcp_tools(self) -> None:
        manifest = json.loads((ROOT / "manifest.avemo.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schemaVersion"], "1")
        self.assertEqual(manifest["slug"], "colab-music-studio")
        from colab_music_studio import __version__ as pkg_version

        self.assertEqual(manifest["version"], pkg_version)
        self.assertLessEqual(len(manifest["summary"]), 240)
        self.assertLessEqual(len(manifest["tags"]), 10)

        m_actions = {a["name"]: a for a in manifest["actions"]}
        m_names = [a["name"] for a in manifest["actions"]]
        t_names = [t["name"] for t in TOOL_DEFINITIONS]
        self.assertEqual(m_names, t_names)
        self.assertEqual(len(t_names), 12)

        for tool in TOOL_DEFINITIONS:
            action = m_actions[tool["name"]]
            self.assertEqual(
                set(action["inputSchema"]["properties"].keys()),
                set(tool["inputSchema"]["properties"].keys()),
                f"Property mismatch for tool {tool['name']}",
            )
            self.assertFalse(action["inputSchema"].get("additionalProperties", True))
            self.assertFalse(tool["inputSchema"].get("additionalProperties", True))
            self.assertEqual(
                action["inputSchema"].get("required", []),
                tool["inputSchema"].get("required", []),
                f"Required field mismatch for tool {tool['name']}",
            )

    def test_remote_worker_is_self_contained(self) -> None:
        import ast

        worker_path = ROOT / "src" / "colab_music_studio" / "remote_worker.py"
        tree = ast.parse(worker_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("colab_music_studio"), f"Forbidden import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, "Relative import forbidden in remote_worker.py")
                mod_name = node.module or ""
                self.assertFalse(mod_name.startswith("colab_music_studio"), f"Forbidden from-import: {mod_name}")
        spec = importlib.util.spec_from_file_location("standalone_music_worker", worker_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertTrue(hasattr(mod, "main_from_env"))

    def test_stdio_jsonrpc_initialize_and_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = MusicStudioConfig(
                output_dir=Path(tmp) / "out",
                state_dir=Path(tmp) / "state",
            ).validate()
            server = MusicMCPServer(cfg)
            inp = io.StringIO(
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
                + "\n"
                + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
                + "\n"
                + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
                + "\n"
                + json.dumps({"jsonrpc": "2.0", "id": 3, "method": "ping"})
                + "\n"
            )
            out = io.StringIO()
            rc = server.serve_stdio(inp, out)
            self.assertEqual(rc, 0)
            lines = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
            self.assertEqual(len(lines), 3)
            self.assertEqual(lines[0]["result"]["serverInfo"]["name"], "colab-music-studio-mcp")
            self.assertEqual(len(lines[1]["result"]["tools"]), 12)
            self.assertEqual(lines[2]["result"], {})

    def test_cli_models_subcommand(self) -> None:
        buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = buf
            rc = cli_main(["models", "--task", "separate"])
        finally:
            sys.stdout = old_stdout
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["task_filter"], "separate")


class MusicStudioIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.fake_bin = self.base / "colab"
        self.fake_bin.write_text(FAKE_COLAB_SCRIPT, encoding="utf-8")
        self.fake_bin.chmod(self.fake_bin.stat().st_mode | stat.S_IXUSR)
        self.state = self.base / "fake_state"
        os.environ["FAKE_COLAB_STATE"] = str(self.state)
        os.environ["FAKE_503_L4"] = "1"
        self.cfg = MusicStudioConfig(
            colab_bin=str(self.fake_bin),
            session_name="music-test",
            gpu="AUTO",
            output_dir=self.base / "outputs",
            state_dir=self.base / "state",
        ).validate()
        self.server = MusicMCPServer(self.cfg)

    def tearDown(self) -> None:
        os.environ.pop("FAKE_COLAB_STATE", None)
        os.environ.pop("FAKE_503_L4", None)
        self.tmp.cleanup()

    def _call(self, name: str, arguments: dict) -> dict:
        resp = self.server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
        )
        assert resp is not None
        return json.loads(resp["result"]["content"][0]["text"])

    def test_all_12_tools_demo_roundtrip_multistem_and_503_fallback(self) -> None:
        # 1. Read-only discovery tools: list_models, doctor, sessions, status
        models = self._call("music_list_models", {"task": "all"})
        self.assertTrue(models["ok"])
        self.assertEqual(len(models["models"]), 18)

        doc = self._call("music_doctor", {})
        self.assertTrue(doc["ok"], doc)

        sess_list = self._call("music_sessions", {})
        self.assertTrue(sess_list["ok"], sess_list)

        st_before = self._call("music_status", {})
        self.assertTrue(st_before["ok"])
        self.assertFalse(st_before["active"])

        # 2. Start session (verifies L4 HTTP 503 fallback -> A100)
        st = self._call("music_start_session", {"gpu": "AUTO", "wait_seconds": 30})
        self.assertTrue(st["ok"], st)
        self.assertEqual(st["gpu"], "A100")

        st_after = self._call("music_status", {"probe_remote": True})
        self.assertTrue(st_after["ok"])
        self.assertTrue(st_after["active"])
        self.assertIn("remote_probe", st_after)

        # 3. Music generation demo -> real stereo WAV
        mus = self._call(
            "music_generate",
            {
                "prompt": "Warm lo-fi Rhodes chords and chill vinyl beat",
                "model": "demo",
                "duration_seconds": 2.0,
                "bpm": 88,
                "wait_seconds": 30,
            },
        )
        self.assertTrue(mus["ok"], mus)
        self.assertTrue(Path(mus["output_path"]).is_file())
        self.assertGreater(mus["file_size_bytes"], 1000)

        # 4. SFX + Video-to-Audio mux demo -> produces audio + muxed .mp4
        dummy_mp4 = self.base / "clip.mp4"
        dummy_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
        sfx = self._call(
            "sfx_generate",
            {
                "prompt": "Cinematic sci-fi riser and thunder boom",
                "video_path": str(dummy_mp4),
                "mux_video": True,
                "model": "demo",
                "duration_seconds": 2.0,
                "wait_seconds": 30,
            },
        )
        self.assertTrue(sfx["ok"], sfx)
        self.assertTrue(Path(sfx["output_path"]).is_file())
        self.assertIsNotNone(sfx["muxed_video_path"])
        self.assertTrue(Path(sfx["muxed_video_path"]).is_file())

        # 5. Audio stem separation demo (4 stems download + karaoke two-stem download)
        sep_all = self._call(
            "audio_separate",
            {
                "audio_path": mus["output_path"],
                "model": "demo",
                "stems": "all",
                "shifts": 2,
                "overlap": 0.25,
                "wait_seconds": 30,
            },
        )
        self.assertTrue(sep_all["ok"], sep_all)
        self.assertEqual(set(sep_all["stems_map"].keys()), {"vocals", "drums", "bass", "other"})
        self.assertEqual(len(sep_all["output_paths"]), 4)
        for stem_path in sep_all["output_paths"]:
            self.assertTrue(Path(stem_path).is_file(), f"Missing downloaded stem: {stem_path}")
            self.assertGreater(Path(stem_path).stat().st_size, 1000)

        sep_two = self._call(
            "audio_separate",
            {
                "audio_path": mus["output_path"],
                "model": "demo",
                "stems": ["vocals", "no_vocals"],
                "wait_seconds": 30,
            },
        )
        self.assertTrue(sep_two["ok"], sep_two)
        self.assertEqual(set(sep_two["stems_map"].keys()), {"vocals", "no_vocals"})
        self.assertEqual(len(sep_two["output_paths"]), 2)
        for stem_path in sep_two["output_paths"]:
            self.assertTrue(Path(stem_path).is_file())

        # 6. Job listing, job cancel, restart-kernel, stop
        jobs = self._call("music_job_status", {})
        self.assertTrue(jobs["ok"])
        self.assertGreaterEqual(len(jobs["jobs"]), 5)

        cancel_missing = self._call("music_job_cancel", {"job_id": "nonexistent_job"})
        self.assertFalse(cancel_missing["ok"])

        cancel_existing = self._call("music_job_cancel", {"job_id": jobs["jobs"][0]["job_id"]})
        self.assertTrue(cancel_existing["ok"])

        self.assertTrue(self._call("music_restart_kernel", {})["ok"])
        self.assertTrue(self._call("music_stop_session", {"stop_all": True})["ok"])

    def test_video_path_rejects_audioldm2(self) -> None:
        dummy_mp4 = self.base / "clip2.mp4"
        dummy_mp4.write_bytes(b"mp4-placeholder")
        res = self._call(
            "sfx_generate",
            {
                "prompt": "rain",
                "video_path": str(dummy_mp4),
                "model": "audioldm2-large",
                "wait_seconds": 15,
            },
        )
        self.assertFalse(res["ok"])
        self.assertIn("mmaudio", res["error"].lower())


if __name__ == "__main__":
    unittest.main()
