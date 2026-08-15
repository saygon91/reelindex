# src/reelindex/cleanup.py
"""Удаление прокси-кэша после того, как индексация файла закончена.

Прокси проектируется как удаляемый кэш (см. дизайн): метрики, эмбеддинги
и расшифровка уже лежат в индексе, а финальная нарезка (assemble.render)
всегда режет из media.path — оригинала, не из proxy_path. После этапов
2-5 (shots, frames, speech, asr) прокси и извлечённое аудио дальше только
занимают место: прокси в 720p — около 0.9 ГБ на час съёмки, и на архиве в
сто часов это уже 83 ГБ при куда меньшем свободном месте на целевой
машине (см. спецификацию).
"""
from pathlib import Path

from .config import Config
from .store import Store

# Этапы, чьё завершение делает прокси и аудио этого media ненужными
# конвейеру дальше. proxy сюда не входит: сам факт, что прокси удаляется,
# не значит, что этап "proxy" не done — done он как раз обязан быть, иначе
# остальных этапов тоже не было бы. asr не входит в список "стандартных":
# его финальный статус — "done" или "skipped" (файл без речи/без модели),
# оба означают, что этап отработал.
_REQUIRED_DONE_STAGES = ("shots", "frames", "speech")


def _is_fully_indexed(store: Store, media_id: int) -> bool:
    for stage in _REQUIRED_DONE_STAGES:
        if store.job_status(media_id, stage) != "done":
            return False
    return store.job_status(media_id, "asr") in ("done", "skipped")


def clean_proxies(store: Store, cfg: Config | None = None) -> tuple[int, int]:
    """Удалить прокси и аудио для каждого media, чьи этапы 2-5 завершены.

    Пропускает media с незавершёнными этапами — им прокси ещё нужен для
    самой индексации. Пропускает и уже вычищенные media (proxy_path и
    audio_path уже NULL) — повторный запуск команды безопасен и не
    удваивает счётчик.

    Возвращает (число media, у которых удалён кэш; освобождённые байты).
    """
    if cfg is None:
        cfg = Config()
    cleaned = 0
    freed_bytes = 0
    for row in store.list_media():
        media_id = row["id"]
        if not row["proxy_path"] and not row["audio_path"]:
            continue
        if not _is_fully_indexed(store, media_id):
            continue
        for key in ("proxy_path", "audio_path"):
            value = row[key]
            if not value:
                continue
            path = Path(value)
            if path.exists():
                freed_bytes += path.stat().st_size
                path.unlink()
        store.update_media(media_id, proxy_path=None, audio_path=None)
        cleaned += 1
    return cleaned, freed_bytes
