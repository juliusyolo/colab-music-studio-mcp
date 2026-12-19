"""Registry of mainstream open-source Music Generation, Video-to-Audio/SFX, and Stem Separation models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class MusicModelSpec:
    key: str
    task: str  # "music" | "sfx" | "separate" | "all"
    display_name: str
    family: str
    backend: str
    repo_id: str
    license: str
    gated: bool
    recommended_gpu: str
    min_gpu: str
    capabilities: Tuple[str, ...]
    default_sample_rate: int
    channels: int = 2
    max_duration_seconds: Optional[float] = None
    stems: Tuple[str, ...] = ()
    notes: str = ""
    extra_defaults: Dict[str, Any] = field(default_factory=dict)


DEFAULT_MUSIC_MODEL = "musicgen-medium"
DEFAULT_SFX_MODEL = "audioldm2-large"
DEFAULT_V2A_MODEL = "mmaudio-large-44k-v2"
DEFAULT_SEPARATE_MODEL = "htdemucs"

MUSIC_MODELS: Dict[str, MusicModelSpec] = {
    # =========================================================================
    # MUSIC — Text-to-Music, Melody-Conditioned Music & Full Song Generation
    # =========================================================================
    "musicgen-small": MusicModelSpec(
        key="musicgen-small",
        task="music",
        display_name="MusicGen Small (300M, Fast Text-to-Music)",
        family="musicgen",
        backend="transformers_musicgen",
        repo_id="facebook/musicgen-small",
        license="CC-BY-NC-4.0",
        gated=False,
        recommended_gpu="T4",
        min_gpu="T4",
        capabilities=("text_to_music", "fast_iteration", "bpm_conditioning"),
        default_sample_rate=32000,
        channels=1,
        max_duration_seconds=30.0,
        notes="Lightweight 300M native Transformers MusicGen for ultra-fast musical sketches up to 30s.",
    ),
    "musicgen-medium": MusicModelSpec(
        key="musicgen-medium",
        task="music",
        display_name="MusicGen Medium (1.5B, Balanced Quality & Speed)",
        family="musicgen",
        backend="transformers_musicgen",
        repo_id="facebook/musicgen-medium",
        license="CC-BY-NC-4.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("text_to_music", "bpm_conditioning", "guidance_scale"),
        default_sample_rate=32000,
        channels=1,
        max_duration_seconds=30.0,
        notes="Default ungated 1.5B native Transformers MusicGen with rich instrumentation and fast L4/T4 inference.",
    ),
    "musicgen-large": MusicModelSpec(
        key="musicgen-large",
        task="music",
        display_name="MusicGen Large (3.3B, Peak MusicGen Fidelity)",
        family="musicgen",
        backend="transformers_musicgen",
        repo_id="facebook/musicgen-large",
        license="CC-BY-NC-4.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="L4",
        capabilities=("text_to_music", "bpm_conditioning", "guidance_scale"),
        default_sample_rate=32000,
        channels=1,
        max_duration_seconds=30.0,
        notes="Flagship 3.3B MusicGen model for maximum harmonic richness and prompt adherence.",
    ),
    "musicgen-stereo-medium": MusicModelSpec(
        key="musicgen-stereo-medium",
        task="music",
        display_name="MusicGen Stereo Medium (1.5B, True 32kHz Stereo)",
        family="musicgen",
        backend="transformers_musicgen",
        repo_id="facebook/musicgen-stereo-medium",
        license="CC-BY-NC-4.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("text_to_music", "stereo", "bpm_conditioning", "guidance_scale"),
        default_sample_rate=32000,
        channels=2,
        max_duration_seconds=30.0,
        notes="Native stereo 32kHz MusicGen producing wide spatial instrument separation.",
    ),
    "musicgen-melody": MusicModelSpec(
        key="musicgen-melody",
        task="music",
        display_name="MusicGen Melody (1.5B, Audio Melody Conditioning)",
        family="musicgen",
        backend="transformers_musicgen_melody",
        repo_id="facebook/musicgen-melody",
        license="CC-BY-NC-4.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("text_to_music", "melody_conditioning", "ref_audio", "bpm_conditioning"),
        default_sample_rate=32000,
        channels=1,
        max_duration_seconds=30.0,
        notes="Condition generation on an optional `ref_audio` humming/melody clip while restyling instrumentation via `prompt`.",
    ),
    "ace-step-v1-3.5b": MusicModelSpec(
        key="ace-step-v1-3.5b",
        task="music",
        display_name="ACE-Step v1 3.5B (Full Songs with Lyrics or Instrumental, up to 180s)",
        family="ace_step",
        backend="ace_step",
        repo_id="ACE-Step/ACE-Step-v1-3.5B",
        license="Apache-2.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("full_song", "lyrics_to_song", "instrumental", "stereo", "audio2audio", "long_form_180s"),
        default_sample_rate=48000,
        channels=2,
        max_duration_seconds=180.0,
        notes="Ungated Apache-2.0 3.5B music foundation model generating full 48kHz stereo songs with `lyrics` or `[instrumental]` up to 3 minutes.",
        extra_defaults={"steps": 60, "guidance_scale": 15.0},
    ),
    "stable-audio-open": MusicModelSpec(
        key="stable-audio-open",
        task="music",
        display_name="Stable Audio Open 1.0 (44.1kHz Stereo up to 47s, Gated)",
        family="stable_audio",
        backend="diffusers_stable_audio",
        repo_id="stabilityai/stable-audio-open-1.0",
        license="Stability-AI-Community",
        gated=True,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("text_to_music", "stereo", "soundscapes", "negative_prompt", "long_form_47s"),
        default_sample_rate=44100,
        channels=2,
        max_duration_seconds=47.0,
        notes="Diffusers StableAudioPipeline (44.1kHz stereo up to 47s). Requires HF_TOKEN with license acceptance on Hugging Face.",
        extra_defaults={"steps": 100, "guidance_scale": 7.0},
    ),
    "custom-music": MusicModelSpec(
        key="custom-music",
        task="music",
        display_name="Custom Hugging Face Music Model (Transformers / Diffusers)",
        family="custom",
        backend="custom_music",
        repo_id="",
        license="varies",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("text_to_music", "custom_repo"),
        default_sample_rate=32000,
        channels=2,
        max_duration_seconds=180.0,
        notes="Load any Hugging Face MusicGen/Transformers or Diffusers audio generation repo via `model_id`.",
    ),
    # =========================================================================
    # SFX — Text-to-SFX & Video-to-Audio Synchronized Foley
    # =========================================================================
    "audioldm2-large": MusicModelSpec(
        key="audioldm2-large",
        task="sfx",
        display_name="AudioLDM2 Large (Fast Ungated Text-to-SFX & Ambience)",
        family="audioldm2",
        backend="diffusers_audioldm2",
        repo_id="cvssp/audioldm2-large",
        license="CC-BY-NC-SA-4.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("text_to_sfx", "ambient", "foley", "negative_prompt"),
        default_sample_rate=16000,
        channels=1,
        max_duration_seconds=30.0,
        notes="Default rock-solid ungated Diffusers AudioLDM2 model for sound effects, foley, and ambient audio.",
        extra_defaults={"steps": 50, "guidance_scale": 3.5},
    ),
    "audioldm2-music": MusicModelSpec(
        key="audioldm2-music",
        task="sfx",
        display_name="AudioLDM2 Music (AudioLDM2 Tuned for Musical Cues & Stingers)",
        family="audioldm2",
        backend="diffusers_audioldm2",
        repo_id="cvssp/audioldm2-music",
        license="CC-BY-NC-SA-4.0",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("text_to_sfx", "musical_cues", "stingers", "negative_prompt"),
        default_sample_rate=16000,
        channels=1,
        max_duration_seconds=30.0,
        notes="AudioLDM2 checkpoint specialized for musical cues, jingles, loops, and tonal sound design.",
        extra_defaults={"steps": 50, "guidance_scale": 3.5},
    ),
    "mmaudio-large-44k-v2": MusicModelSpec(
        key="mmaudio-large-44k-v2",
        task="sfx",
        display_name="MMAudio Large 44k v2 (Video-to-Audio Synchronized Foley & 44.1kHz SFX)",
        family="mmaudio",
        backend="mmaudio",
        repo_id="hkchengrex/MMAudio",
        license="MIT",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("video_to_audio", "text_to_sfx", "synchronized_foley", "mux_video", "negative_prompt"),
        default_sample_rate=44100,
        channels=1,
        max_duration_seconds=30.0,
        notes="SOTA open-source Video-to-Audio & Text-to-SFX model (44.1kHz). Pass `video_path` + `mux_video=true` to generate a synced `.mp4`.",
        extra_defaults={"variant": "large_44k_v2", "steps": 25, "guidance_scale": 4.5},
    ),
    "mmaudio-medium-44k": MusicModelSpec(
        key="mmaudio-medium-44k",
        task="sfx",
        display_name="MMAudio Medium 44k (Faster Video-to-Audio & 44.1kHz SFX)",
        family="mmaudio",
        backend="mmaudio",
        repo_id="hkchengrex/MMAudio",
        license="MIT",
        gated=False,
        recommended_gpu="T4",
        min_gpu="T4",
        capabilities=("video_to_audio", "text_to_sfx", "synchronized_foley", "mux_video", "negative_prompt"),
        default_sample_rate=44100,
        channels=1,
        max_duration_seconds=30.0,
        notes="Faster 44.1kHz MMAudio variant for quick Video-to-Audio foley and text-to-SFX.",
        extra_defaults={"variant": "medium_44k", "steps": 25, "guidance_scale": 4.5},
    ),
    "custom-sfx": MusicModelSpec(
        key="custom-sfx",
        task="sfx",
        display_name="Custom Hugging Face Diffusers SFX / Audio Model",
        family="custom",
        backend="custom_sfx",
        repo_id="",
        license="varies",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("text_to_sfx", "custom_repo"),
        default_sample_rate=16000,
        channels=1,
        max_duration_seconds=30.0,
        notes="Load any Hugging Face Diffusers audio/SFX repo via `model_id`.",
    ),
    # =========================================================================
    # SEPARATE — Audio Source / Stem Separation (Demucs v4)
    # =========================================================================
    "htdemucs": MusicModelSpec(
        key="htdemucs",
        task="separate",
        display_name="Demucs v4 HTDemucs (Fast 4-Stem: Vocals, Drums, Bass, Other)",
        family="demucs",
        backend="demucs",
        repo_id="htdemucs",
        license="MIT",
        gated=False,
        recommended_gpu="T4",
        min_gpu="T4",
        capabilities=("stem_separation", "4_stems", "two_stem_vocals", "karaoke", "video_audio_extract"),
        default_sample_rate=44100,
        channels=2,
        stems=("vocals", "drums", "bass", "other"),
        notes="Default Hybrid Transformer Demucs v4 separating vocals, drums, bass, and other (or two-stem vocals/no_vocals karaoke).",
    ),
    "htdemucs_ft": MusicModelSpec(
        key="htdemucs_ft",
        task="separate",
        display_name="Demucs v4 HTDemucs Fine-Tuned (Highest Quality 4-Stem Ensemble)",
        family="demucs",
        backend="demucs",
        repo_id="htdemucs_ft",
        license="MIT",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("stem_separation", "4_stems", "two_stem_vocals", "karaoke", "video_audio_extract"),
        default_sample_rate=44100,
        channels=2,
        stems=("vocals", "drums", "bass", "other"),
        notes="4-bag fine-tuned HTDemucs ensemble offering highest studio-grade separation SDR (4x slower than htdemucs).",
    ),
    "htdemucs_6s": MusicModelSpec(
        key="htdemucs_6s",
        task="separate",
        display_name="Demucs v4 HTDemucs 6-Stem (Vocals, Drums, Bass, Guitar, Piano, Other)",
        family="demucs",
        backend="demucs",
        repo_id="htdemucs_6s",
        license="MIT",
        gated=False,
        recommended_gpu="L4",
        min_gpu="T4",
        capabilities=("stem_separation", "6_stems", "guitar_piano", "two_stem_vocals", "video_audio_extract"),
        default_sample_rate=44100,
        channels=2,
        stems=("vocals", "drums", "bass", "guitar", "piano", "other"),
        notes="6-stem Hybrid Transformer Demucs isolating guitar and piano alongside vocals, drums, bass, and other.",
    ),
    "mdx_extra": MusicModelSpec(
        key="mdx_extra",
        task="separate",
        display_name="Demucs MDX-Net Extra (4-Stem Frequency-Domain Blend)",
        family="demucs",
        backend="demucs",
        repo_id="mdx_extra",
        license="MIT",
        gated=False,
        recommended_gpu="T4",
        min_gpu="T4",
        capabilities=("stem_separation", "4_stems", "two_stem_vocals", "karaoke", "video_audio_extract"),
        default_sample_rate=44100,
        channels=2,
        stems=("vocals", "drums", "bass", "other"),
        notes="MDX-Net Extra 4-stem separator trained with extra data; strong vocal clarity.",
    ),
    # =========================================================================
    # DEMO — Instant Zero-Weight Smoke Test
    # =========================================================================
    "demo": MusicModelSpec(
        key="demo",
        task="all",
        display_name="Built-in Synthetic Audio Demo (No GPU / Instant Smoke Test)",
        family="demo",
        backend="demo",
        repo_id="builtin/demo",
        license="MIT",
        gated=False,
        recommended_gpu="CPU",
        min_gpu="CPU",
        capabilities=("music", "sfx", "separate", "mux_video", "smoke_test"),
        default_sample_rate=24000,
        channels=2,
        max_duration_seconds=30.0,
        stems=("vocals", "drums", "bass", "other"),
        notes="Zero-download smoke test for verifying Colab connectivity, music/SFX roundtrip, video muxing, and multi-stem downloads.",
    ),
}

MODEL_ALIASES: Dict[str, str] = {
    "musicgen": "musicgen-medium",
    "musicgen-stereo": "musicgen-stereo-medium",
    "ace-step": "ace-step-v1-3.5b",
    "acestep": "ace-step-v1-3.5b",
    "ace-step-v1": "ace-step-v1-3.5b",
    "stable-audio": "stable-audio-open",
    "stable-audio-open-1.0": "stable-audio-open",
    "audioldm2": "audioldm2-large",
    "audioldm": "audioldm2-large",
    "mmaudio": "mmaudio-large-44k-v2",
    "mmaudio-large": "mmaudio-large-44k-v2",
    "mmaudio-v2": "mmaudio-large-44k-v2",
    "mmaudio-medium": "mmaudio-medium-44k",
    "demucs": "htdemucs",
    "demucs-v4": "htdemucs",
    "htdemucs-ft": "htdemucs_ft",
    "demucs-ft": "htdemucs_ft",
    "htdemucs-6s": "htdemucs_6s",
    "demucs-6s": "htdemucs_6s",
    "mdx": "mdx_extra",
    "mdx-extra": "mdx_extra",
}


def normalize_music_model(model: Optional[str], *, expected_task: Optional[str] = None) -> str:
    if not model or not str(model).strip():
        if expected_task == "music":
            return DEFAULT_MUSIC_MODEL
        if expected_task == "sfx":
            return DEFAULT_SFX_MODEL
        if expected_task == "separate":
            return DEFAULT_SEPARATE_MODEL
        return DEFAULT_MUSIC_MODEL

    raw = str(model).strip().lower()
    if raw == "custom":
        if expected_task == "sfx":
            return "custom-sfx"
        if expected_task == "separate":
            raise ValueError("Stem separation does not support `custom`; use htdemucs, htdemucs_ft, htdemucs_6s, or mdx_extra.")
        return "custom-music"

    key = MODEL_ALIASES.get(raw, raw)
    if key not in MUSIC_MODELS:
        valid = ", ".join(sorted(MUSIC_MODELS.keys()))
        raise ValueError(f"Unsupported music/audio model '{model}'. Valid presets: {valid}")
    spec = MUSIC_MODELS[key]
    if expected_task and spec.task not in {expected_task, "all"}:
        valid_task = ", ".join(sorted(k for k, v in MUSIC_MODELS.items() if v.task in {expected_task, "all"}))
        raise ValueError(
            f"Model '{key}' is for task '{spec.task}', not '{expected_task}'. Valid {expected_task} presets: {valid_task}"
        )
    return key


def list_models_payload(task: Optional[str] = None) -> List[Dict[str, Any]]:
    t = (task or "all").strip().lower()
    rows: List[Dict[str, Any]] = []
    for spec in MUSIC_MODELS.values():
        if t not in {"all", ""} and spec.task not in {t, "all"}:
            continue
        rows.append(asdict(spec))
    return rows
