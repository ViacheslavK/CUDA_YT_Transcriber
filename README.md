# YT Transcriber

Local YouTube transcription pipeline using [yt-dlp](https://github.com/yt-dlp/yt-dlp) + [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
Downloads audio, transcribes with Whisper, saves a clean `.txt` per video — named after the video title.

---

## Features

- Single URL or batch mode (`.txt` / `.csv`)
- CUDA auto-detection — falls back to CPU if GPU unavailable
- `int8` quantization — fits `large-v3-turbo` model efficiently
- Streaming write — transcript is flushed to disk segment-by-segment, not only at the end
- VAD filter — silence is skipped automatically
- Skip already-transcribed videos on re-run
- Optional parallel downloads in batch mode (`WORKERS` > 1); transcription is intentionally sequential (see [Performance](#performance))

---

## Requirements

- Python 3.12
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) — must be on `PATH`
- [ffmpeg](https://ffmpeg.org/download.html) — must be on `PATH`
- NVIDIA GPU + CUDA driver (optional but strongly recommended)

---

## Installation

It is recommended to use a virtual environment to keep the system clean.

```powershell
# Create project folder and virtual environment
mkdir YT_Transcriber
cd YT_Transcriber
python -m venv .venv

# Activate
.\.venv\Scripts\activate        # Windows
# source .venv/bin/activate     # Linux / macOS

# Install dependencies
pip install faster-whisper

# For CUDA support (NVIDIA GPU) — check your CUDA version first:
nvidia-smi                      # look for "CUDA Version: XX.X"

# Install PyTorch with CUDA 12.x (recommended for driver >= 525)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Verify GPU is available
python -c "import torch; print(torch.cuda.is_available())"
# Expected output: True
```

> **Note:** PyTorch download is ~2.5 GB — this is normal.

If you use [uv](https://docs.astral.sh/uv/), `uv sync` installs the same dependencies from `pyproject.toml`.

---

## Usage

```powershell
# Activate venv first (if not already active)
.\.venv\Scripts\activate

# Single video
python parallel_files_fast.py "https://www.youtube.com/watch?v=VIDEO_ID"

# Batch — one URL per line in a .txt file
python parallel_files_fast.py links.txt

# Batch — first column of a .csv file
python parallel_files_fast.py links.csv
```

**`links.txt` format:**
```
https://www.youtube.com/watch?v=aaa
https://www.youtube.com/watch?v=bbb
# lines starting with # are ignored
```

Output transcripts are saved to `transcripts/<video title>.txt` (characters that are unsafe in file names become `_`).
Start and end times, the URL and the settings of each run are appended to `transcripts/transcribing_log.txt`.
Paths are relative to the folder you run the script from.

---

## Configuration

Edit the `CONFIG` block at the top of `parallel_files_fast.py`:

| Option | Default | Description |
|---|---|---|
| `MODEL` | `large-v3-turbo` | Whisper model: `tiny` / `base` / `small` / `medium` / `large-v3` / `large-v3-turbo` |
| `COMPUTE_TYPE` | `int8` | Quantization: `int8` / `float16` / `float32` |
| `DEVICE` | auto | `cuda` or `cpu` — detected automatically |
| `WORKERS` | `1` | Parallel threads for downloading in batch mode |
| `OUTPUT_DIR` | `transcripts/` | Where to save `.txt` files |
| `AUDIO_DIR` | `audio/` | Temporary audio storage |
| `KEEP_AUDIO` | `False` | Keep MP3 after transcription |
| `LANGUAGE` | `None` | Audio language; `None` = auto-detect |
| `BEAM_SIZE` | `5` | Accuracy vs speed trade-off (higher = better, slower) |

---

## Model Selection

| Model | Parameters | Download size | Relative speed | Notes |
|---|---|---|---|---|
| `tiny` | 39 M | ~75 MB | ~10x | Fastest, least accurate |
| `base` | 74 M | ~145 MB | ~7x | |
| `small` | 244 M | ~484 MB | ~4x | |
| `medium` | 769 M | ~1.5 GB | ~2x | Default in `parallel_files_whisperx.py` |
| `large-v3` | 1.55 B | ~3.1 GB | 1x | Most accurate, slowest |
| `large-v3-turbo` | 809 M | ~1.6 GB | ~8x | **Default.** Close to `large-v3` accuracy, much faster |

Relative speed is OpenAI's [published figure](https://github.com/openai/whisper#available-models-and-languages) (English speech on an A100), so expect different numbers on your hardware.

**Recommended for RTX 3050 (4 GB VRAM):** `large-v3-turbo` with `int8`. On the same video it took about 6 minutes, against 41 minutes for `large-v3`.

---

## Performance

### What actually speeds up transcription

| Factor | Speedup | Notes |
|---|---|---|
| CUDA (GPU) vs CPU | **10–20x** | Biggest single improvement |
| `faster-whisper` vs `openai-whisper` | **2–4x** | Same model, faster engine |
| `int8` vs `float32` | **1.5–2x** | Lower VRAM, minimal quality loss |
| `large-v3-turbo` vs `large-v3` | **~7x** | Measured on an RTX 3050 Laptop GPU with `int8`; minimal accuracy loss according to OpenAI |

### Parallelism in batch mode

Downloads run in parallel (controlled by `WORKERS`).
**Transcription is intentionally sequential** — only one video is transcribed at a time.

This is by design: the Whisper model is loaded once and shared across worker threads. Running two transcriptions simultaneously would double VRAM usage and cause out-of-memory errors on GPUs with ≤ 8 GB VRAM. Since transcription is compute-bound (not I/O-bound), parallel execution on a single GPU would not be faster anyway — threads would compete for the same resource.

If you have multiple GPUs, you could load a separate model instance per worker and assign each to a different device (`cuda:0`, `cuda:1`, etc.).

### CPU note

On CPU, `openai-whisper` uses FP32 by default, which is slow and does not benefit from parallelism.
`faster-whisper` with `int8` on CPU is noticeably faster, but still roughly 10–20x slower than CUDA. For regular use, GPU is strongly recommended.

---

## Project Structure

```
YT_Transcriber/
├── .venv/              # virtual environment (not committed to git)
├── audio/              # temporary MP3 downloads (auto-deleted by default)
├── transcripts/        # output .txt files + transcribing_log.txt
├── whisperx/           # WhisperX variants (with/without diarization)
│   ├── parallel_files_whisperx.py
│   ├── parallel_files_whisperx_token.py
│   ├── pyproject.toml  # separate environment for speaker labels
│   └── uv.lock
├── .env                # HF_TOKEN (not committed to git)
├── parallel_files_fast.py   # main script (faster-whisper)
├── links.txt           # optional batch input
├── pyproject.toml
├── README.md
└── .gitignore
```

---

## WhisperX variants

The scripts in `whisperx/` are alternatives to the main script.

### Speaker labels (diarization)

`parallel_files_whisperx_token.py` marks who is speaking and saves `transcripts/<video title>_speakers.txt`. It has its own environment (`whisperx/pyproject.toml`), because WhisperX needs a newer PyTorch than the main script.

1. Install ffmpeg: `winget install Gyan.FFmpeg.Shared`, then open a new terminal. Install [Node.js](https://nodejs.org/) too if you don't have it: yt-dlp uses it for YouTube. yt-dlp itself comes with this environment.
2. Accept the terms of [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) and create a [Read token](https://huggingface.co/settings/tokens).
3. Put `HF_TOKEN=hf_...` into a `.env` file in the project root (ignored by git).
4. Run from the project root (needs [uv](https://docs.astral.sh/uv/); the first run downloads several GB):

```powershell
uv run --project whisperx python whisperx/parallel_files_whisperx_token.py "https://www.youtube.com/watch?v=VIDEO_ID"
```

The output has one block per speaker turn:

```
[0:00:00] SPEAKER_00: ...
[0:00:12] SPEAKER_01: ...
```

Speakers are numbered, not named; rename them with find-and-replace. Set `MIN_SPEAKERS` / `MAX_SPEAKERS` in the script if the count comes out wrong.

**Models** (a few GB) are downloaded on the first run to the Hugging Face cache. To keep them off drive C:, set `HF_HOME` once and open a new terminal:

```powershell
setx HF_HOME D:\ProgramData\huggingface
```

**Privacy:** audio and transcripts are processed locally. The script turns off pyannote's usage statistics and Hugging Face telemetry.

**Warnings you can ignore:** a long `torchcodec` / `libtorchcodec` message (the script loads audio through ffmpeg instead), and notices about symlinks or `hf_xet`.

### Without speaker labels

`parallel_files_whisperx.py` needs `whisperx` installed, and defaults to the `medium` model with `LANGUAGE = "ru"`.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'faster_whisper'`**  
Activate the virtual environment first: `.\.venv\Scripts\activate`

**`Device: CPU` shown at startup despite having a GPU**  
The script picks the device with `torch.cuda.is_available()`, so this usually means a CPU-only PyTorch build. Verify: `python -c "import torch; print(torch.cuda.is_available())"`, and reinstall with the CUDA index URL above if it prints `False`.

**Out-of-memory error on GPU**  
Check VRAM usage with `nvidia-smi`, close heavy applications (browser, games), or use a smaller model.

**Garbled output / UnicodeEncodeError in PowerShell**  
Do not pipe output through `Tee-Object` with Cyrillic content — PowerShell uses `cp1252` by default. The transcript file itself is always saved as UTF-8. To fix the console: `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8`.

**`ffmpeg` not found**  
Install via `winget install Gyan.FFmpeg.Shared` or download from [ffmpeg.org](https://ffmpeg.org/download.html) and add to `PATH`.
