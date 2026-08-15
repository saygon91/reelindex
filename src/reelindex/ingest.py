# src/reelindex/ingest.py
import hashlib
import logging
import subprocess
from pathlib import Path

from .config import Config
from .probe import probe
from .store import Store

logger = logging.getLogger(__name__)


def sha1_of(path: str | Path, sample_bytes: int | None = None) -> str:
    """Хэш по краям файла плюс размер. Полный хэш гигабайтных файлов слишком дорог.

    Читаем первые `sample_bytes` байт, затем прыгаем на
    `max(sample_bytes, size - sample_bytes)` и дочитываем до конца. Если файл
    целиком помещается в удвоенное окно, второй кусок примыкает к первому без
    зазора и без повтора, и файл хэшируется полностью; для больших файлов
    хэшируются только голова и хвост по `sample_bytes` байт.
    """
    if sample_bytes is None:
        sample_bytes = Config().sha1_sample_bytes
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with p.open("rb") as f:
        h.update(f.read(sample_bytes))
        f.seek(max(sample_bytes, size - sample_bytes))
        h.update(f.read())
    return h.hexdigest()


def ingest_folder(store: Store, folder: str | Path, config: Config | None = None) -> list[int]:
    """Рекурсивно обойти папку и добавить видеофайлы в базу.

    Не-видео файлы пропускаются молча. Файлы, на которых probe() не может
    разобрать содержимое (нет видеопотока или ffprobe не справился с самим
    файлом), пропускаются с предупреждением в лог — один плохой файл не
    должен прерывать обход всей папки. Поломки окружения (например, ffprobe
    отсутствует в PATH) — это не свойство конкретного файла, поэтому такие
    исключения не перехватываются и обязаны уронить обход.
    """
    if config is None:
        config = Config()
    ids: list[int] = []
    for path in sorted(Path(folder).rglob("*")):
        if not path.is_file() or path.suffix.lower() not in config.video_suffixes:
            continue
        try:
            info = probe(path)
        except (ValueError, subprocess.CalledProcessError) as exc:
            logger.warning("пропускаю файл %s: не удалось разобрать (%s)", path, exc)
            continue
        media_id = store.add_media(
            path=str(path.resolve()),
            sha1=sha1_of(path, config.sha1_sample_bytes),
            duration_probed_s=info.duration_s,
            codec=info.codec,
            w=info.width,
            h=info.height,
            fps=info.fps,
            created_at=info.created_at,
            gps_lat=info.gps_lat,
            gps_lon=info.gps_lon,
            has_audio=int(info.has_audio),
        )
        ids.append(media_id)
        store.set_job(media_id, "ingest", "done")
    return ids
