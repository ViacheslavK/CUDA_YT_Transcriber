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
- Parallel downloads in batch mode; transcription is intentionally sequential (see [Performance](#performance))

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

Output transcripts are saved to `transcripts/<video title>.txt`.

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

| Model | Size | VRAM (int8) | Relative speed | Quality |
|---|---|---|---|---|
| `tiny` | 39 MB | ~0.5 GB | ⚡⚡⚡⚡⚡ | ★★☆☆☆ |
| `base` | 74 MB | ~0.7 GB | ⚡⚡⚡⚡ | ★★★☆☆ |
| `small` | 244 MB | ~1.0 GB | ⚡⚡⚡ | ★★★★☆ |
| `medium` | 769 MB | ~1.5 GB | ⚡⚡ | ★★★★★ |
| `large-v3` | 1.5 GB | ~3.0 GB | ⚡ | ★★★★★+ |
| `large-v3-turbo` | ~2.0 GB | ~3.5 GB | ⚡ | ★★★★★+ |

**Recommended for RTX 3050 (4 GB VRAM):** `medium` with `int8` — fits comfortably, excellent quality.

---

## Performance

### What actually speeds up transcription

| Factor | Speedup | Notes |
|---|---|---|
| CUDA (GPU) vs CPU | **10–20x** | Biggest single improvement |
| `faster-whisper` vs `openai-whisper` | **2–4x** | Same model, faster engine |
| `int8` vs `float32` | **1.5–2x** | Lower VRAM, minimal quality loss |
| `small` vs `medium` | **3x** | Noticeable quality drop for non-English |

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
├── transcripts/        # output .txt files
├── whisperx/           # WhisperX variants (with/without diarization)
│   ├── parallel_files_whisperx.py
│   └── parallel_files_whisperx_token.py
├── parallel_files_fast.py   # main script (faster-whisper)
├── links.txt           # optional batch input
├── pyproject.toml
├── README.md
└── .gitignore
```

---

## Troubleshooting

**`whisper` not found after install**  
Activate the virtual environment first: `.\.venv\Scripts\activate`

**`Device: CPU` shown at startup despite having a GPU**  
Check VRAM usage with `nvidia-smi`. Close heavy applications (browser, games) to free VRAM before running. Also verify PyTorch CUDA install: `python -c "import torch; print(torch.cuda.is_available())"`.

**Garbled output / UnicodeEncodeError in PowerShell**  
Do not pipe output through `Tee-Object` with Cyrillic content — PowerShell uses `cp1252` by default. The transcript file itself is always saved as UTF-8. To fix the console: `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8`.

**`ffmpeg` not found**  
Install via `winget install ffmpeg` or download from [ffmpeg.org](https://ffmpeg.org/download.html) and add to `PATH`.
