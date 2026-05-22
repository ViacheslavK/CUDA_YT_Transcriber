"""
YT Transcriber (faster-whisper + CUDA)
=======================================
Usage:
    python transcribe.py <YouTube URL>
    python transcribe.py <links.txt>
    python transcribe.py <links.csv>

Options (edit CONFIG below):
    MODEL        Whisper model: tiny / base / small / medium / large-v3
    COMPUTE_TYPE int8 (recommended, low VRAM) | float16 | float32
    DEVICE       cuda | cpu (auto-detected if not set)
    WORKERS      Parallel threads for batch mode (download runs in parallel,
                 transcription is sequential to avoid VRAM overflow)
    OUTPUT_DIR   Where to save transcripts
    AUDIO_DIR    Where to save downloaded audio
    KEEP_AUDIO   Set True to keep MP3 files after transcription
    LANGUAGE     ru | en | None (auto-detect)
"""

import sys
import csv
import subprocess
import threading
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import torch
from faster_whisper import WhisperModel

# ─── CONFIG ───────────────────────────────────────────────────────────────────
MODEL        = "large-v3-turbo"   # tiny | base | small | medium | large-v3 | large-v3-turbo
COMPUTE_TYPE = "int8"     # int8 (~1.5 GB VRAM) | float16 (~2.5 GB) | float32 (CPU)
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
WORKERS      = 1          # parallel threads for downloading in batch mode
OUTPUT_DIR   = Path("transcripts")
AUDIO_DIR    = Path("audio")
KEEP_AUDIO   = False      # delete MP3 after transcription?
LANGUAGE     = None       # None = auto-detect
BEAM_SIZE    = 5          # higher = more accurate, slower
# ──────────────────────────────────────────────────────────────────────────────

OUTPUT_DIR.mkdir(exist_ok=True)
AUDIO_DIR.mkdir(exist_ok=True)

LOG_FILE = OUTPUT_DIR / "transcribing_log.txt"

# Transcription runs sequentially to avoid VRAM overflow —
# only downloads run in parallel.
_transcribe_lock = threading.Lock()
_print_lock      = threading.Lock()
_log_lock        = threading.Lock()


def log_event(event: str) -> None:
    """Append a timestamped event line to transcribing_log.txt."""
    with _log_lock:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(event + "\n")
            f.flush()


def log_start(url: str, out_file: Path) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    block = (
        f"\nstart_time: {ts}  |  file: {out_file.name}  |  url: {url}\n"
        f"  MODEL        = {MODEL}\n"
        f"  COMPUTE_TYPE = {COMPUTE_TYPE}\n"
        f"  DEVICE       = {DEVICE}\n"
        f"  KEEP_AUDIO   = {KEEP_AUDIO}\n"
        f"  LANGUAGE     = {LANGUAGE}\n"
        f"  BEAM_SIZE    = {BEAM_SIZE}\n"
    )
    log_event(block)


def log_end(out_file: Path) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_event(f"end_time:   {ts}  |  file: {out_file.name}\n")


def log(msg: str, prefix: str = "") -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    with _print_lock:
        print(f"[{ts}]{prefix} {msg}", flush=True)


def sanitize_filename(name: str) -> str:
    """Remove characters unsafe for filenames."""
    keep = " ._-()[]"
    return "".join(c if (c.isalnum() or c in keep) else "_" for c in name).strip()


def get_video_info(url: str) -> dict:
    """Fetch video title and ID via yt-dlp --dump-json."""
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
    """Download audio as MP3 using yt-dlp."""
    template = str(out_path.with_suffix(""))
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-x", "--audio-format", "mp3",
        "--audio-quality", "0",
        "-o", f"{template}.%(ext)s",
        url,
    ]
    log(f"Downloading: {url}")
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        log(f"yt-dlp error:\n{result.stderr}")
        return False
    return True


def transcribe_audio(
    audio_path: Path,
    model: WhisperModel,
    title: str,
    url: str,
    prefix: str = "",
) -> str | None:
    """
    Transcribe MP3 with faster-whisper.
    Segments are streamed and flushed to disk as they arrive.
    Returns path to output .txt or None on failure.
    """
    safe_title = sanitize_filename(title)
    out_file   = OUTPUT_DIR / f"{safe_title}.txt"

    log(f"Transcribing: {audio_path.name}  [{DEVICE.upper()} / {COMPUTE_TYPE}]", prefix)
    log_start(url, out_file)

    # Transcription is serialized — only one at a time to protect VRAM
    with _transcribe_lock:
        try:
            segments, info = model.transcribe(
                str(audio_path),
                language=LANGUAGE,
                beam_size=BEAM_SIZE,
                condition_on_previous_text=True,
                vad_filter=True,          # skip silence automatically
                vad_parameters={"min_silence_duration_ms": 500},
            )

            detected = info.language if LANGUAGE is None else LANGUAGE
            log(f"Language: {detected}  |  Duration: {info.duration:.0f}s", prefix)

            with open(out_file, "w", encoding="utf-8") as f:
                f.write(f"# {title}\n\n")
                f.flush()

                for segment in segments:   # segments is a generator — streams live
                    line = segment.text.strip()
                    if not line:
                        continue
                    with _print_lock:
                        print(f"{prefix} [{segment.start:6.1f}s] {line}", flush=True)
                    f.write(line + "\n")
                    f.flush()              # write to disk immediately

        except Exception as e:
            log(f"Transcription failed: {e}", prefix)
            log_end(out_file)
            return None

    log(f"Saved → {out_file}", prefix)
    log_end(out_file)
    return str(out_file)


def process_url(url: str, model: WhisperModel, prefix: str = "") -> bool:
    """Full pipeline: info → download → transcribe → cleanup."""
    url = url.strip()
    if not url or url.startswith("#"):
        return False

    log(f"Processing: {url}", prefix)

    # 1. Get video title & ID
    info     = get_video_info(url)
    title    = info["title"]
    video_id = info["id"]
    log(f"Title: {title}", prefix)

    # 2. Skip if transcript already exists
    safe_title = sanitize_filename(title)
    out_file   = OUTPUT_DIR / f"{safe_title}.txt"
    if out_file.exists():
        log(f"Already transcribed, skipping: {out_file}", prefix)
        return True

    # 3. Download audio (skipped if MP3 already present)
    audio_path = AUDIO_DIR / f"{video_id}.mp3"
    if not audio_path.exists():
        ok = download_audio(url, audio_path)
        if not ok or not audio_path.exists():
            log(f"Download failed for: {url}", prefix)
            return False
    else:
        log(f"Audio already exists: {audio_path}", prefix)

    # 4. Transcribe
    result = transcribe_audio(audio_path, model, title, url, prefix)

    # 5. Cleanup audio
    if not KEEP_AUDIO and audio_path.exists():
        audio_path.unlink()
        log(f"Deleted audio: {audio_path.name}", prefix)

    return result is not None


def read_urls_from_file(filepath: str) -> list[str]:
    """Read URLs from .txt (one per line) or .csv (first column)."""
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

    arg = sys.argv[1]

    # ── Load model once — shared across all threads ────────────────────────
    log(f"Device: {DEVICE.upper()}  |  Model: {MODEL}  |  Compute: {COMPUTE_TYPE}")
    model = WhisperModel(MODEL, device=DEVICE, compute_type=COMPUTE_TYPE)
    log("Model ready.")

    # ── Single URL ─────────────────────────────────────────────────────────
    if arg.startswith("http"):
        process_url(arg, model)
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
        ok = process_url(url, model, prefix)
        with lock:
            results["ok" if ok else "fail"] += 1

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = [executor.submit(worker, (i, url)) for i, url in enumerate(urls)]
        for future in as_completed(futures):
            future.result()  # re-raise any unhandled exception

    log(f"Done.  ✓ {results['ok']}  ✗ {results['fail']}")


if __name__ == "__main__":
    main()