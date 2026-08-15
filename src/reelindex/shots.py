# src/reelindex/shots.py
from pathlib import Path

from scenedetect import ContentDetector, detect

from .config import Config
from .store import Store


def detect_shots(path: str | Path, cfg: Config | None = None) -> list[tuple[float, float]]:
    """Границы планов в секундах. Пустой список означает отсутствие склеек."""
    if cfg is None:
        cfg = Config()
    scenes = detect(str(path), ContentDetector(threshold=cfg.shot_detector_threshold))
    # .seconds, не get_seconds() — последний объявлен устаревшим в 0.7.1
    return [(start.seconds, end.seconds) for start, end in scenes]


def store_shots(store: Store, media_id: int, path: str | Path,
                 cfg: Config | None = None) -> list[int]:
    """Идемпотентно: повторный вызов для того же media_id (возобновление
    после обрыва) даёт тот же результат, что и первый, а не удваивает
    строки shots. Перед вставкой старые строки этого медиа удаляются —
    тем же приёмом, что и в store_speech/store_transcript."""
    if cfg is None:
        cfg = Config()
    shots = detect_shots(path, cfg)
    if not shots:
        # пустой список от детектора значит «склеек нет», а не «планов нет» —
        # съёмка с рук без монтажа всё равно должна попасть в индекс одним планом
        row = store.get_media(media_id)
        duration = row["duration_decoded_s"] or row["duration_probed_s"]
        shots = [(0.0, float(duration))]
    store.conn.execute("DELETE FROM shots WHERE media_id = ?", (media_id,))
    ids = []
    for start, end in shots:
        cur = store.conn.execute(
            "INSERT INTO shots (media_id, start_s, end_s) VALUES (?, ?, ?)",
            (media_id, start, end),
        )
        ids.append(cur.lastrowid)
    store.conn.commit()
    store.set_job(media_id, "shots", "done")
    return ids
