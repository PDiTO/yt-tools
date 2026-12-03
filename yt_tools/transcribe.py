# transcribe.py - Transcribe YouTube videos or local audio files

import json
import os
import platform
import shutil
import sys
import threading
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from itertools import cycle
from typing import Optional, Tuple

from tqdm import tqdm
from yt_dlp import YoutubeDL

try:
    import numpy as np
except Exception:
    np = None

# Apple Silicon runs Parakeet-MLX; other machines run Qwen3-ASR on a CUDA GPU.
MLX_MODEL_REPO = "mlx-community/parakeet-tdt-0.6b-v2"
QWEN_MODEL_REPO = "Qwen/Qwen3-ASR-1.7B"
USE_MLX = sys.platform == "darwin" and platform.machine() == "arm64"
DEFAULT_MODEL_REPO = MLX_MODEL_REPO if USE_MLX else QWEN_MODEL_REPO
DEFAULT_CHUNK_SECONDS = 120.0
DEFAULT_OVERLAP_SECONDS = 15.0
QWEN_SAMPLE_RATE = 16000
QWEN_CHUNK_SECONDS = 120.0


def ensure_ffmpeg_available() -> None:
    """Ensure ffmpeg is installed and available on PATH."""
    if shutil.which("ffmpeg") is None:
        print(
            "Error: ffmpeg is required but not found on PATH.\n"
            "On macOS: brew install ffmpeg\n"
            "On Ubuntu/Debian: sudo apt-get install ffmpeg\n",
            file=sys.stderr,
        )
        sys.exit(1)


def download_audio_with_ytdlp(
    url: str,
    output_directory: str,
    target_format: str = "wav",
    sample_rate_hz: int = 16000,
    audio_channels: int = 1,
) -> Tuple[str, str]:
    """Download a YouTube video's audio as a WAV file using yt-dlp."""
    ensure_ffmpeg_available()
    os.makedirs(output_directory, exist_ok=True)

    progress_holder: dict[str, Optional[tqdm]] = {"bar": None}

    def progress_hook(d: dict) -> None:
        status = d.get("status")
        if status == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            downloaded = d.get("downloaded_bytes", 0)
            if progress_holder["bar"] is None:
                progress_holder["bar"] = tqdm(
                    total=total or 0,
                    unit="B",
                    unit_scale=True,
                    desc="Downloading",
                    leave=True,
                )
            bar = progress_holder["bar"]
            if bar is not None:
                if total and bar.total != total:
                    bar.total = total
                bar.n = downloaded
                bar.refresh()
        elif status == "finished":
            bar = progress_holder.get("bar")
            if bar is not None:
                if bar.total and bar.n < bar.total:
                    bar.n = bar.total
                bar.close()
                progress_holder["bar"] = None
            tqdm.write("Converting to WAV...")
        elif status == "postprocessing":
            tqdm.write("Post-processing audio...")

    ydl_opts = {
        "format": "bestaudio/best",
        "quiet": True,
        "noprogress": True,
        "noplaylist": True,
        "restrictfilenames": True,
        "outtmpl": os.path.join(output_directory, "%(title)s.%(ext)s"),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": target_format,
                "preferredquality": "0",
            },
        ],
        "postprocessor_args": ["-ar", str(sample_rate_hz), "-ac", str(audio_channels)],
        "progress_hooks": [progress_hook],
    }

    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        prepared_path = ydl.prepare_filename(info)
        base_path, _ = os.path.splitext(prepared_path)
        wav_path = base_path + f".{target_format}"

    base_name = os.path.basename(base_path)
    return wav_path, base_name


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    text: str
    model: str
    language: str = ""
    segments: list[TranscriptSegment] = field(default_factory=list)


def transcribe_audio(
    audio_path: str,
    model_repo: str = DEFAULT_MODEL_REPO,
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
    overlap_seconds: float = DEFAULT_OVERLAP_SECONDS,
):
    """Transcribe an audio file and return a result object with a .text field."""
    if model_repo.startswith("mlx-community/"):
        return _transcribe_mlx(audio_path, model_repo, chunk_seconds, overlap_seconds)
    return _transcribe_qwen(audio_path, model_repo)


def _transcribe_mlx(audio_path, model_repo, chunk_seconds, overlap_seconds):
    from parakeet_mlx import from_pretrained

    model = from_pretrained(model_repo)
    model.encoder.set_attention_model("rel_pos_local_attn", (256, 256))

    return model.transcribe(
        audio_path,
        chunk_duration=chunk_seconds,
        overlap_duration=overlap_seconds,
    )


def _transcribe_qwen(audio_path: str, model_repo: str) -> Transcript:
    import torch
    from qwen_asr import Qwen3ASRModel
    from qwen_asr.inference.utils import normalize_audio_input, split_audio_into_chunks

    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3-ASR needs a CUDA GPU, and none was found.")

    # Turing and older GPUs have no fast bfloat16, so fall back to float16.
    major, _ = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if major >= 8 else torch.float16

    model = Qwen3ASRModel.from_pretrained(
        model_repo,
        dtype=dtype,
        device_map="cuda:0",
        max_inference_batch_size=1,
        max_new_tokens=2048,
    )

    # Split at quiet points into pieces of about two minutes, so each fits in
    # VRAM and the token budget. Pieces are contiguous, so offsets are exact.
    wav = normalize_audio_input(audio_path)
    pieces = split_audio_into_chunks(wav, QWEN_SAMPLE_RATE, max_chunk_sec=QWEN_CHUNK_SECONDS)

    segments: list[TranscriptSegment] = []
    languages: list[str] = []
    for piece, offset in tqdm(pieces, desc="Transcribing", unit="chunk", leave=False):
        result = model.transcribe(audio=(piece, QWEN_SAMPLE_RATE))[0]
        segments.append(
            TranscriptSegment(
                start=round(offset, 2),
                end=round(offset + len(piece) / QWEN_SAMPLE_RATE, 2),
                text=result.text.strip(),
            )
        )
        if result.language:
            languages.append(result.language)

    return Transcript(
        text="\n\n".join(seg.text for seg in segments if seg.text),
        model=model_repo,
        language=max(set(languages), key=languages.count) if languages else "",
        segments=segments,
    )


def write_transcripts(
    output_directory: str,
    base_name: str,
    result,
) -> Tuple[str, str]:
    """Write .txt and .json transcripts to the specified output directory."""
    text_path = os.path.join(output_directory, f"{base_name}.txt")
    json_path = os.path.join(output_directory, f"{base_name}.json")

    with open(text_path, "w", encoding="utf-8") as f:
        f.write(result.text)

    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(to_jsonable(result), jf, ensure_ascii=False, indent=2)

    return text_path, json_path


def to_jsonable(obj):
    """Recursively convert an object to a JSON-serializable structure."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if is_dataclass(obj):
        return to_jsonable(asdict(obj))
    if np is not None:
        try:
            if isinstance(obj, np.generic):
                return obj.item()
            if isinstance(obj, np.ndarray):
                return obj.tolist()
        except Exception:
            pass
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        try:
            return to_jsonable(to_dict())
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        try:
            return {k: to_jsonable(v) for k, v in vars(obj).items() if not k.startswith("_")}
        except Exception:
            pass
    return repr(obj)


class Spinner:
    """Simple CLI spinner as a context manager."""

    def __init__(self, message: str = "Working") -> None:
        self.message = message
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        for ch in cycle("|/-\\"):
            if self._stop_event.is_set():
                break
            print(f"\r{self.message} {ch}", end="", flush=True)
            time.sleep(0.1)
        print("\r" + " " * (len(self.message) + 2) + "\r", end="", flush=True)

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
