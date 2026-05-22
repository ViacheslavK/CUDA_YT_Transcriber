"""
YT Transcriber — WhisperX with speaker diarization
===================================================
Usage:
    python transcribe_diarized.py <YouTube URL>
    python transcribe_diarized.py <links.txt>
    python transcribe_diarized.py <links.csv>

Requires HuggingFace token with pyannote model access:
    1. Register at https://huggingface.co (free)
    2. Accept license at https://huggingface.co/pyannote/speaker-diarization-3.1
    3. Accept license at https://huggingface.co/pyannote/segmentation-3.0
    4. Generate token at https://huggingface.co/settings/tokens
    5. Set environment variable:
         Windows:  $env:HF_TOKEN = "hf_xxxxxxxxxxxx"
         Linux:    export HF_TOKEN="hf_xxxxxxxxxxxx"
       Or add to .env file in project root (loaded automatically).

Options (edit CONFIG below):
    MODEL          Whisper model: tiny / base / small / medium / large-v3
    COMPUTE_TYPE   int8 (recommended) | float16 | float32
    DEVICE         cuda | cpu (auto-detected)
    MIN_SPEAKERS   Minimum expected speakers (None = auto)
    MAX_SPEAKERS   Maximum expected speakers (None = auto)
    WORKERS        Parallel threads for downloading in batch mode
    OUTPUT_DIR     Where to save transcripts
    AUDIO_DIR      Where to save downloaded audio
    KEEP_AUDIO     Set True to keep MP3 files after transcription
    LANGUAGE       ru | en | None (auto-detect)
"""

import os
import sys
import csv
import subprocess
import threading
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import torch
import whisperx
from pyannote.audio import Pipeline

# ─── Load .env if present (no extra deps needed) ──────────────────────────────
_env_file = Path(__file__).parent / ".env"
if _env_file.exists():
    with open(_env_file, encoding="utf-8") as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

# ─── CONFIG ───────────────────────────────────────────────────────────────────
MODEL        = "medium"   # tiny | base | small | medium | large-v3
COMPUTE_TYPE = "int8"     # int8 (~1.5 GB VRAM) | float16 (~2.5 GB) | float32
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
WORKERS      = 2          # parallel threads for downloading in batch mode
OUTPUT_DIR   = Path("transcripts")
AUDIO_DIR    = Path("audio")
KEEP_AUDIO   = False
LANGUAGE     = "ru"       # None = auto-detect
BATCH_SIZE   = 16         # reduce to 8 if VRAM OOM
MIN_SPEAKERS = None       # int or None (auto)
MAX_SPEAKERS = None       # int or None (auto)
# ──────────────────────────────────────────────────────────────────────────────

OUTPUT_DIR.mkdir(exist_ok=True)
AUDIO_DIR.mkdir(exist_ok=True)

# Transcription is sequential to avoid VRAM overflow
_transcribe_lock = threading.Lock()
_print_lock      = threading.Lock()


def log(msg: str, prefix: str = "") -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    with _print_lock:
        print(f"[{ts}]{prefix} {msg}", flush=True)


def get_hf_token() -> str:
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print(
            "\n[ERROR] HuggingFace token not found.\n"
            "Set it as an environment variable:\n"
            "  Windows:  $env:HF_TOKEN = 'hf_xxxxxxxxxxxx'\n"
            "  Linux:    export HF_TOKEN='hf_xxxxxxxxxxxx'\n"
            "Or add HF_TOKEN=hf_xxxxxxxxxxxx to a .env file in the project folder.\n"
            "See script docstring for full setup instructions.\n"
        )
        sys.exit(1)
    return token


def sanitize_filename(name: str) -> str:
    keep = " ._-()[]"
    return "".join(c if (c.isalnum() or c in keep) else "_" for c in name).strip()


def get_video_info(url: str) -> dict:
    cmd = ["yt-dlp", "--dump-json", "--no-playlist", url]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", check=True
        )
        data = json.loads(result.stdout)
        return {"id": data.get("id", ""), "title": data.get("title", "video")}
    except Exception as e:
        log(f"Could not fetch video info: {e}")
        video_id = sanitize_filename(
            url.split("v=")[-1].split("&")[0] if "v=" in url else "video"
        )
        return {"id": video_id, "title": video_id}


def download_audio(url: str, out_path: Path) -> bool:
    template = str(out_path.with_suffix(""))
    cmd = [
        "yt-dlp", "--no-playlist",
        "-x", "--audio-format", "mp3", "--audio-quality", "0",
        "-o", f"{template}.%(ext)s",
        url,
    ]
    log(f"Downloading: {url}")
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        log(f"yt-dlp error:\n{result.stderr}")
        return False
    return True


def write_segments(
    segments: list,
    out_file: Path,
    title: str,
    prefix: str,
) -> None:
    """Group consecutive segments by speaker and write to file."""
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        f.flush()

        current_speaker: str | None = None
        buffer: list[str] = []

        def flush_buffer() -> None:
            if buffer and current_speaker:
                line = f"[{current_speaker}]: {' '.join(buffer)}"
                with _print_lock:
                    print(f"{prefix} {line}", flush=True)
                f.write(line + "\n")
                f.flush()

        for segment in segments:
            speaker = segment.get("speaker", "UNKNOWN")
            text    = segment["text"].strip()
            if not text:
                continue
            if speaker != current_speaker:
                flush_buffer()
                current_speaker = speaker
                buffer = [text]
            else:
                buffer.append(text)

        flush_buffer()  # write last speaker block


def transcribe_audio(
    audio_path: Path,
    whisper_model,
    diarize_pipeline: Pipeline,
    title: str,
    prefix: str = "",
) -> str | None:
    safe_title = sanitize_filename(title)
    out_file   = OUTPUT_DIR / f"{safe_title}.txt"

    log(f"Transcribing: {audio_path.name}  [{DEVICE.upper()} / {COMPUTE_TYPE}]", prefix)

    with _transcribe_lock:
        try:
            # 1. Load audio
            audio = whisperx.load_audio(str(audio_path))

            # 2. Transcribe
            result        = whisper_model.transcribe(audio, batch_size=BATCH_SIZE, language=LANGUAGE)
            detected_lang = result.get("language", LANGUAGE)
            log(f"Language detected: {detected_lang}", prefix)

            # 3. Align word timestamps
            align_model, metadata = whisperx.load_align_model(
                language_code=detected_lang, device=DEVICE
            )
            result = whisperx.align(
                result["segments"], align_model, metadata, audio, DEVICE,
                return_char_alignments=False,
            )

            # 4. Diarize — who speaks when
            log("Running diarization...", prefix)
            diarize_segments = diarize_pipeline(
                str(audio_path),          # pyannote expects str, not Path
                min_speakers=MIN_SPEAKERS,
                max_speakers=MAX_SPEAKERS,
            )

            # 5. Assign speakers to transcript segments
            result = whisperx.assign_word_speakers(diarize_segments, result)

            # 6. Write output grouped by speaker
            write_segments(result["segments"], out_file, title, prefix)

        except Exception as e:
            log(f"Transcription failed: {e}", prefix)
            return None

    log(f"Saved → {out_file}", prefix)
    return str(out_file)


def process_url(
    url: str,
    whisper_model,
    diarize_pipeline: Pipeline,
    prefix: str = "",
) -> bool:
    url = url.strip()
    if not url or url.startswith("#"):
        return False

    log(f"Processing: {url}", prefix)

    info     = get_video_info(url)
    title    = info["title"]
    video_id = info["id"]
    log(f"Title: {title}", prefix)

    safe_title = sanitize_filename(title)
    out_file   = OUTPUT_DIR / f"{safe_title}.txt"
    if out_file.exists():
        log(f"Already transcribed, skipping: {out_file}", prefix)
        return True

    audio_path = AUDIO_DIR / f"{video_id}.mp3"
    if not audio_path.exists():
        ok = download_audio(url, audio_path)
        if not ok or not audio_path.exists():
            log(f"Download failed for: {url}", prefix)
            return False
    else:
        log(f"Audio already exists: {audio_path}", prefix)

    result = transcribe_audio(audio_path, whisper_model, diarize_pipeline, title, prefix)

    if not KEEP_AUDIO and audio_path.exists():
        audio_path.unlink()
        log(f"Deleted audio: {audio_path.name}", prefix)

    return result is not None


def read_urls_from_file(filepath: str) -> list[str]:
    path = Path(filepath)
    urls = []
    if path.suffix.lower() == ".csv":
        with open(path, encoding="utf-8") as f:
            for row in csv.reader(f):
                if row and row[0].strip().startswith("http"):
                    urls.append(row[0].strip())
    else:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and line.startswith("http"):
                    urls.append(line)
    return urls


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    arg      = sys.argv[1]
    hf_token = get_hf_token()

    # ── Load models once — shared across all threads ───────────────────────
    log(f"Device: {DEVICE.upper()}  |  Model: {MODEL}  |  Compute: {COMPUTE_TYPE}")

    whisper_model = whisperx.load_model(MODEL, DEVICE, compute_type=COMPUTE_TYPE)
    log("Whisper model ready.")

    log("Loading diarization pipeline (pyannote)...")
    diarize_pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=hf_token,
    )
    if DEVICE == "cuda":
        diarize_pipeline = diarize_pipeline.to(torch.device("cuda"))
    log("Diarization pipeline ready.")

    # ── Single URL ─────────────────────────────────────────────────────────
    if arg.startswith("http"):
        process_url(arg, whisper_model, diarize_pipeline)
        return

    # ── Batch file ─────────────────────────────────────────────────────────
    if not Path(arg).exists():
        print(f"Error: file not found: {arg}")
        sys.exit(1)

    urls = read_urls_from_file(arg)
    if not urls:
        print(f"No URLs found in {arg}")
        sys.exit(1)

    log(f"Found {len(urls)} URL(s)  |  Download workers: {WORKERS}")

    results = {"ok": 0, "fail": 0}
    lock    = threading.Lock()

    def worker(i_url: tuple[int, str]) -> None:
        i, url = i_url
        prefix = f"[{i + 1}/{len(urls)}]"
        ok = process_url(url, whisper_model, diarize_pipeline, prefix)
        with lock:
            results["ok" if ok else "fail"] += 1

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = [executor.submit(worker, (i, url)) for i, url in enumerate(urls)]
        for future in as_completed(futures):
            future.result()

    log(f"Done.  ✓ {results['ok']}  ✗ {results['fail']}")


if __name__ == "__main__":
    main()