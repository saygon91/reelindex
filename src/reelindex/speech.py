# src/reelindex/speech.py
from functools import lru_cache
from pathlib import Path

import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from .config import Config
from .store import Store


@lru_cache(maxsize=1)
def _model():
    return load_silero_vad()


def detect_speech(wav_path: str | Path) -> list[tuple[float, float]]:
    """Речевые участки в секундах.

    Аудио читается через soundfile, а не silero_vad.read_audio: последняя
    в torchaudio 2.11 требует torchcodec, которого в проекте нет.

    Отсутствующий или нулевого размера файл — не ошибка, а реальный случай
    (видео без звуковой дорожки даёт пустой wav), поэтому проверка размера
    делается до чтения: soundfile.read на пустом файле бросает
    LibsndfileError, а не возвращает пустые данные.

    Частично записанный/битый файл ненулевого размера — тоже реальный
    случай: предыдущий этап зовёт ffmpeg с check=False (отсутствие звуковой
    дорожки — норма), и если ffmpeg упал на середине извлечения аудио,
    файл останется на диске повреждённым. soundfile.read на нём тоже
    бросает LibsndfileError, только уже после проверки размера — здесь нет
    разбираемого звука, значит нет и речи, поэтому исключение перехватывается
    так же, как и остальные «нет данных» случаи.
    """
    path = Path(wav_path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        data, sample_rate = sf.read(str(path), dtype="float32")
    except sf.LibsndfileError:
        return []
    if data.ndim > 1:
        data = data.mean(axis=1)
    # Silero принимает только 8000/16000 Гц; иная частота — не «нет данных»,
    # а нарушение контракта вызывающей стороны (в штатном конвейере wav
    # всегда 16 кГц, так как его пишет proxy.make_proxy). Специально не
    # глушим тут ValueError: тихий возврат [] замаскировал бы реальный сбой
    # конфигурации (например, если аудио внезапно перестало реземплиться).
    stamps = get_speech_timestamps(
        torch.from_numpy(data), _model(),
        sampling_rate=sample_rate, return_seconds=True,
    )
    return [(float(s["start"]), float(s["end"])) for s in stamps]


def speech_coverage(segments: list[tuple[float, float]], duration_s: float) -> float:
    if duration_s <= 0:
        return 0.0
    return sum(end - start for start, end in segments) / duration_s


def store_speech(store: Store, media_id: int, wav_path: str | Path,
                  cfg: Config) -> bool:
    """Идемпотентно: повторный вызов для того же media_id (возобновление
    после обрыва) даёт тот же результат, что и первый, а не удваивает
    строки speech. Перед вставкой старые строки этого медиа удаляются.

    Вставка, обновление media и запись статуса job делаются в одной
    транзакции с одним commit (сырым SQL в обход store.update_media /
    store.set_job — те коммитят каждый вызов сами), чтобы обрыв процесса
    посередине не мог оставить has_speech и статус jobs рассинхронизированными.
    """
    row = store.get_media(media_id)
    duration = row["duration_decoded_s"] or row["duration_probed_s"] or 0.0
    segments = detect_speech(wav_path)
    has_speech = speech_coverage(segments, duration) >= cfg.speech_coverage_threshold

    store.conn.execute("DELETE FROM speech WHERE media_id = ?", (media_id,))
    for start, end in segments:
        store.conn.execute(
            "INSERT INTO speech (media_id, start_s, end_s) VALUES (?, ?, ?)",
            (media_id, start, end),
        )
    store.conn.execute(
        "UPDATE media SET has_speech = ? WHERE id = ?",
        (int(has_speech), media_id),
    )
    store.conn.execute(
        "INSERT INTO jobs (media_id, stage, status, error) VALUES (?, 'speech', 'done', NULL) "
        "ON CONFLICT(media_id, stage) DO UPDATE SET "
        "status = excluded.status, error = excluded.error, "
        "updated_at = CURRENT_TIMESTAMP",
        (media_id,),
    )
    store.conn.commit()
    return has_speech
