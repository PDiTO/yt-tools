# download.py - Download YouTube videos with keyword filtering

import subprocess
from pathlib import Path


DEFAULT_CONTAINER = "mkv"
DEFAULT_OUTPUT_DIR = "./downloads"
SUPPORTED_CONTAINERS = {"mkv", "mp4"}


def filter_videos(videos: list[dict], filters: dict) -> list[dict]:
    """Apply filters to video list."""
    result = []

    for v in videos:
        try:
            duration = float(v["duration"]) if v["duration"] != "NA" else 0
        except (ValueError, TypeError):
            duration = 0

        min_dur = filters.get("min_duration", 0)
        if min_dur and duration <= min_dur:
            continue

        max_dur = filters.get("max_duration")
        if max_dur and duration > max_dur:
            continue

        title = v.get("title", "").lower()
        if filters.get("keywords"):
            if not all(kw.lower() in title for kw in filters["keywords"]):
                continue

        result.append(v)

    return result


def list_videos(url: str) -> list[dict]:
    """Fetch all videos from a channel/playlist."""
    args = ["yt-dlp", "--flat-playlist", "--print", "%(id)s\t%(duration)s\t%(title)s", url]
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip() or "yt-dlp failed"
        raise RuntimeError(message)

    videos = []
    for line in result.stdout.strip().split("\n"):
        if "\t" in line:
            parts = line.split("\t", 2)
            if len(parts) >= 3:
                videos.append({
                    "id": parts[0],
                    "duration": parts[1],
                    "title": parts[2],
                })
    return videos


def download_videos(
    videos: list[dict],
    output_dir: str = DEFAULT_OUTPUT_DIR,
    resolution: str = "1080",
    container: str = DEFAULT_CONTAINER,
) -> None:
    """Download videos by ID."""
    if container not in SUPPORTED_CONTAINERS:
        options = ", ".join(sorted(SUPPORTED_CONTAINERS))
        raise ValueError(f"container must be one of: {options}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Prefer H.264 video + AAC audio for TV USB compatibility.
    # Fall back to other codecs, then force the requested non-WebM container.
    if resolution == "best":
        fmt = (
            "bestvideo[vcodec^=avc1]+bestaudio[ext=m4a]/"
            "bestvideo[vcodec^=avc1]+bestaudio/"
            "best[vcodec^=avc1]/bestvideo+bestaudio/best"
        )
    else:
        height = f"[height<={resolution}]"
        fmt = (
            f"bestvideo{height}[vcodec^=avc1]+bestaudio[ext=m4a]/"
            f"bestvideo{height}[vcodec^=avc1]+bestaudio/"
            f"best{height}[vcodec^=avc1]/bestvideo{height}+bestaudio/"
            f"best{height}"
        )

    merge_container = "mkv" if container == "mp4" else container
    postprocessor = "--recode-video" if container == "mp4" else "--remux-video"

    for v in videos:
        video_url = f"https://www.youtube.com/watch?v={v['id']}"
        args = [
            "yt-dlp",
            "-f", fmt,
            "--merge-output-format", merge_container,
            postprocessor, container,
            "-o", str(output_path / "%(title)s.%(ext)s"),
            video_url
        ]
        print(f"Downloading: {v['title'][:70]}...")
        subprocess.run(args)


def format_duration(seconds: float) -> str:
    """Format duration as MM:SS."""
    mins, secs = divmod(int(seconds), 60)
    return f"{mins:02d}:{secs:02d}"
