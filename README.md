# Colab Music & SFX Studio MCP

Universal one-click MCP service to run mainstream open-source **Music & Song Generation**, **Video-to-Audio Synchronized Foley / Sound Effects**, and **Audio Stem Separation** models on Google Colab GPUs from macOS, Linux, or Windows — zero local repo cloning required.

## Built-in Open-Source Models

### 1. Music & Song Generation (`music_generate`)
| Preset | Hugging Face Repo | Highlights |
|---|---|---|
| `musicgen-small` | `facebook/musicgen-small` | Fast 300M native Transformers MusicGen (32kHz mono, up to 30s, ungated) |
| `musicgen-medium` | `facebook/musicgen-medium` | Default balanced 1.5B MusicGen (32kHz, ungated) |
| `musicgen-large` | `facebook/musicgen-large` | Flagship 3.3B MusicGen for peak harmonic fidelity (ungated) |
| `musicgen-stereo-medium` | `facebook/musicgen-stereo-medium` | True 32kHz stereo MusicGen (ungated) |
| `musicgen-melody` | `facebook/musicgen-melody` | Audio melody conditioning via optional `ref_audio` (ungated) |
| `ace-step-v1-3.5b` | `ACE-Step/ACE-Step-v1-3.5B` | Full songs & BGM with `lyrics` or `[instrumental]`, 48kHz stereo up to 180s (Apache-2.0, ungated) |
| `stable-audio-open` | `stabilityai/stable-audio-open-1.0` | Diffusers `StableAudioPipeline` 44.1kHz stereo up to 47s (gated, optional `HF_TOKEN`) |
| `custom-music` | Any HF `model_id` | Arbitrary Transformers or Diffusers music generation repo |

### 2. Video-to-Audio & Sound Effects (`sfx_generate`)
| Preset | Source / Repo | Highlights |
|---|---|---|
| `audioldm2-large` | `cvssp/audioldm2-large` | Default fast, rock-solid ungated Diffusers AudioLDM2 SFX & ambient generator |
| `audioldm2-music` | `cvssp/audioldm2-music` | AudioLDM2 tuned for musical stingers, cues, and tonal soundscapes |
| `mmaudio-large-44k-v2` | `hkchengrex/MMAudio` (`large_44k_v2`) | Synchronized Video-to-Audio Foley + 44.1kHz Text-to-SFX; supports `video_path` + `mux_video=true` synced `.mp4` output |
| `mmaudio-medium-44k` | `hkchengrex/MMAudio` (`medium_44k`) | Faster 44.1kHz Video-to-Audio & Text-to-SFX |
| `custom-sfx` | Any HF `model_id` | Arbitrary Diffusers SFX/audio repo |

### 3. Audio Stem Separation (`audio_separate`)
| Preset | Demucs Model | Highlights |
|---|---|---|
| `htdemucs` | `htdemucs` | Default Demucs v4 Hybrid Transformer 4-stem (`vocals`, `drums`, `bass`, `other`) or two-stem `vocals`/`no_vocals` |
| `htdemucs_ft` | `htdemucs_ft` | Fine-tuned 4-stem ensemble for highest studio separation quality |
| `htdemucs_6s` | `htdemucs_6s` | 6-stem separation (`vocals`, `drums`, `bass`, `guitar`, `piano`, `other`) |
| `mdx_extra` | `mdx_extra` | MDX-Net Extra 4-stem separator |

## MCP Tools (12 Total)
- `music_list_models`, `music_doctor`, `music_sessions`, `music_status`
- `music_start_session`, `music_generate`, `sfx_generate`, `audio_separate`
- `music_job_status`, `music_job_cancel`, `music_restart_kernel`, `music_stop_session`

## Quick Start
```bash
# 1. Authenticate Google Colab once
uvx --from google-colab-cli colab --auth oauth2 sessions

# 2. Launch MCP server directly via uvx
uvx --from git+https://github.com/juliusyolo/colab-music-studio-mcp@v1.0.0 colab-music-studio-mcp
```
