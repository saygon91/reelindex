# src/reelindex/probe.py
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

ISO6709 = re.compile(r"^([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class MediaInfo:
    duration_s: float
    codec: str
    width: int
    height: int
    fps: float
    created_at: str | None
    gps_lat: float | None
    gps_lon: float | None
    has_audio: bool


def parse_iso6709(value: str) -> tuple[float, float] | None:
    """Разобрать строку локации QuickTime вида '+55.7558+037.6173/'."""
    if not value:
        return None
    m = ISO6709.match(value.strip())
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


def _fraction(value: str) -> float:
    num, _, den = value.partition("/")
    try:
        d = float(den) if den else 1.0
        return float(num) / d if d else 0.0
    except ValueError:
        return 0.0


def probe(path: str | Path) -> MediaInfo:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    data = json.loads(out)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError(f"no video stream in {path}")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    fmt_tags = {k.lower(): v for k, v in data.get("format", {}).get("tags", {}).items()}
    stream_tags = {k.lower(): v for k, v in video.get("tags", {}).items()}
    tags = {**fmt_tags, **stream_tags}

    gps = None
    for key in ("com.apple.quicktime.location.iso6709", "location", "location-eng"):
        if key in tags:
            gps = parse_iso6709(tags[key])
            if gps:
                break

    return MediaInfo(
        duration_s=float(data.get("format", {}).get("duration", 0.0)),
        codec=video.get("codec_name", "unknown"),
        width=int(video.get("width", 0)),
        height=int(video.get("height", 0)),
        fps=_fraction(video.get("r_frame_rate", "0/1")),
        created_at=tags.get("creation_time"),
        gps_lat=gps[0] if gps else None,
        gps_lon=gps[1] if gps else None,
        has_audio=has_audio,
    )
