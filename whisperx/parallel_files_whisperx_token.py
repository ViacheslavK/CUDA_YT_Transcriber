"""
YT Transcriber — WhisperX with speaker diarization
===================================================
Usage (from the project root):
    uv run --project whisperx python whisperx/parallel_files_whisperx_token.py <YouTube URL>
    uv run --project whisperx python whisperx/parallel_files_whisperx_token.py <links.txt>
    uv run --project whisperx python whisperx/parallel_files_whisperx_token.py <links.csv>

Requirements:
    - ffmpeg on PATH (winget install Gyan.FFmpeg.Shared)
    - A Hugging Face token with access to the diarization model:
        1. Register at https://huggingface.co (free)
        2. Accept the terms at https://huggingface.co/pyannote/speaker-diarization-community-1
        3. Create a "Read" token at https://huggingface.co/settings/tokens
        4. Put HF_TOKEN=hf_... into a .env file in the project root (ignored by git),
           or set it in the shell: $env:HF_TOKEN = "hf_..."

Output: transcripts/<video title>_speakers.txt

Options (edit CONFIG below):
    MODEL          Whisper model: tiny / base / small / medium / large-v3 / large-v3-turbo
    COMPUTE_TYPE   int8 (recommended) | float16 | float32
    DEVICE         cuda | cpu (auto-detected)
    MIN_SPEAKERS   Minimum expected speakers (None = auto)
    MAX_SPEAKERS   Maximum expected speakers (None = auto)
    OUTPUT_DIR     Where to save transcripts
    AUDIO_DIR      Where to save downloaded audio
    KEEP_AUDIO     Set True to keep MP3 files after transcription
    LANGUAGE       ru | uk | en | None (auto-detect)
    BATCH_SIZE     Lower it if you run out of VRAM
"""

import csv
import gc
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Keep processing private: pyannote sends usage metrics (audio length, number of
# speakers) unless disabled. Must be set before whisperx / pyannote are imported.
os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

# ─── Load .env (project root or this folder) ──────────────────────────────────
for _env_file in (Path(__file__).parent.parent / ".env", Path(__file__).parent / ".env"):
    if _env_file.exists():
        with open(_env_file, encoding="utf-8-sig") as _f:
            for _line in _f:
                _line = _line.strip()
                if _line and not _line.startswith("#") and "=" in _line:
                    _k, _v = _line.split("=", 1)
                    os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

# ─── CONFIG ───────────────────────────────────────────────────────────────────
MODEL        = "large-v3-turbo"
COMPUTE_TYPE = "int8"
DEVICE       = None       # None = auto-detect ("cuda" or "cpu")
OUTPUT_DIR   = Path("transcripts")
AUDIO_DIR    = Path("audio")
KEEP_AUDIO   = False
LANGUAGE     = None       # None = auto-detect
BATCH_SIZE   = 4          # sized for a 4 GB GPU
MIN_SPEAKERS = None       # int or None (auto)
MAX_SPEAKERS = None       # int or None (auto)
# ──────────────────────────────────────────────────────────────────────────────


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def sanitize_filename(name: str) -> str:
    keep = " ._-()[]"
    return "".join(c if (c.isalnum() or c in keep) else "_" for c in name).strip()


def yt_dlp(*args: str) -> list[str]:
    # YouTube needs a JavaScript runtime; yt-dlp only looks for deno by itself.
    node = ["--js-runtimes", "node"] if shutil.which("node") else []
    return ["yt-dlp", *node, "--no-playlist", *args]


def get_video_info(url: str) -> dict:
    cmd = yt_dlp("--dump-json", url)
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True)
    data = json.loads(result.stdout)
    return {"id": data["id"], "title": data.get("title", "video")}


def download_audio(url: str, out_path: Path) -> bool:
    cmd = yt_dlp(
        "-x", "--audio-format", "mp3", "--audio-quality", "0",
        "-o", f"{out_path.with_suffix('')}.%(ext)s",
        url,
    )
    log(f"Downloading: {url}")
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        log(f"yt-dlp error:\n{result.stderr}")
        return False
    return out_path.exists()


def format_time(seconds: float) -> str:
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}"


def group_by_speaker(segments: list) -> list[tuple[str, float, str]]:
    """Merge consecutive segments of one speaker into (speaker, start, text)."""
    blocks: list[tuple[str, float, list[str]]] = []
    for segment in segments:
        text = segment["text"].strip()
        if not text:
            continue
        speaker = segment.get("speaker", "UNKNOWN")
        if blocks and blocks[-1][0] == speaker:
            blocks[-1][2].append(text)
        else:
            blocks.append((speaker, segment.get("start", 0.0), [text]))
    return [(speaker, start, " ".join(texts)) for speaker, start, texts in blocks]


def write_transcript(segments: list, out_file: Path, title: str) -> None:
    # Write to a temporary file first, so a failed run is not skipped next time.
    tmp = out_file.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        for speaker, start, text in group_by_speaker(segments):
            f.write(f"[{format_time(start)}] {speaker}: {text}\n\n")
    tmp.replace(out_file)


def free_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def transcribe_with_speakers(audio_path: Path, device: str, hf_token: str) -> list:
    """Run the three stages one at a time, so only one model occupies VRAM."""
    import whisperx
    from whisperx.diarize import DiarizationPipeline

    audio = whisperx.load_audio(str(audio_path))

    log("1/3 Transcribing...")
    model = whisperx.load_model(MODEL, device, compute_type=COMPUTE_TYPE)
    result = model.transcribe(audio, batch_size=BATCH_SIZE, language=LANGUAGE)
    language = result["language"]
    log(f"Language: {language}")
    del model
    free_gpu()

    log("2/3 Aligning timestamps...")
    try:
        align_model, metadata = whisperx.load_align_model(language_code=language, device=device)
        result = whisperx.align(
            result["segments"], align_model, metadata, audio, device,
            return_char_alignments=False,
        )
        del align_model
        free_gpu()
    except ValueError as e:  # no alignment model for this language
        log(f"Skipping alignment, speaker borders will be rougher: {e}")

    log("3/3 Identifying speakers...")
    diarizer = DiarizationPipeline(token=hf_token, device=device)
    speakers = diarizer(audio, min_speakers=MIN_SPEAKERS, max_speakers=MAX_SPEAKERS)
    result = whisperx.assign_word_speakers(speakers, result, fill_nearest=True)
    del diarizer
    free_gpu()

    return result["segments"]


def process_url(url: str, device: str, hf_token: str) -> bool:
    log(f"Processing: {url}")
    try:
        info = get_video_info(url)
        title = info["title"]
        log(f"Title: {title}")

        out_file = OUTPUT_DIR / f"{sanitize_filename(title)}_speakers.txt"
        if out_file.exists():
            log(f"Already transcribed, skipping: {out_file}")
            return True

        audio_path = AUDIO_DIR / f"{info['id']}.mp3"
        if not audio_path.exists() and not download_audio(url, audio_path):
            log(f"Download failed for: {url}")
            return False

        write_transcript(transcribe_with_speakers(audio_path, device, hf_token), out_file, title)
    except Exception as e:
        log(f"Failed: {type(e).__name__}: {e}")
        return False

    if not KEEP_AUDIO:
        audio_path.unlink(missing_ok=True)
    log(f"Saved → {out_file}")
    return True


def read_urls(arg: str) -> list[str]:
    """A single URL, a .txt file (one per line) or a .csv file (first column)."""
    if arg.startswith("http"):
        return [arg]
    path = Path(arg)
    if not path.exists():
        sys.exit(f"Error: file not found: {arg}")
    with open(path, encoding="utf-8-sig") as f:
        if path.suffix.lower() == ".csv":
            lines = [row[0] for row in csv.reader(f) if row]
        else:
            lines = list(f)
    return [line.strip() for line in lines if line.strip().startswith("http")]


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    # Check everything that is cheap to check before loading any model.
    urls = read_urls(sys.argv[1])
    if not urls:
        sys.exit(f"No URLs found in {sys.argv[1]}")
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        sys.exit("HF_TOKEN not found. See the setup steps at the top of this script.")
    for tool in ("ffmpeg", "yt-dlp"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not found on PATH.")

    import torch

    device = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(exist_ok=True)
    AUDIO_DIR.mkdir(exist_ok=True)
    log(f"Device: {device.upper()}  |  Model: {MODEL}  |  {len(urls)} URL(s)")

    failed = sum(not process_url(url, device, hf_token) for url in urls)
    log(f"Done.  ✓ {len(urls) - failed}  ✗ {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
