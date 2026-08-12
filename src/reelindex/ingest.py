# src/reelindex/ingest.py
import hashlib
from pathlib import Path

from .probe import probe
from .store import Store

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mts", ".mpg"}
_SAMPLE = 8 << 20  # 8 МБ с головы и с хвоста


def sha1_of(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Хэш по краям файла плюс размер. Полный хэш гигабайтных файлов слишком дорог."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with p.open("rb") as f:
        h.update(f.read(_SAMPLE))
        if size > 2 * _SAMPLE:
            f.seek(-_SAMPLE, 2)
            h.update(f.read(_SAMPLE))
    return h.hexdigest()


def ingest_folder(store: Store, folder: str | Path) -> list[int]:
    """Рекурсивно обойти папку и добавить видеофайлы в базу.

    Не-видео файлы и файлы, на которых probe() падает (битые/повреждённые),
    молча пропускаются — один плохой файл не должен прерывать обход всей папки.
    """
    ids: list[int] = []
    for path in sorted(Path(folder).rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        try:
            info = probe(path)
        except Exception:
            continue
        media_id = store.add_media(
            path=str(path.resolve()),
            sha1=sha1_of(path),
            duration_probed_s=info.duration_s,
            codec=info.codec,
            w=info.width,
            h=info.height,
            fps=info.fps,
            created_at=info.created_at,
            gps_lat=info.gps_lat,
            gps_lon=info.gps_lon,
        )
        ids.append(media_id)
        store.set_job(media_id, "ingest", "done")
    return ids
