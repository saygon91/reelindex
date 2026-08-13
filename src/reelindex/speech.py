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
    """
    path = Path(wav_path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    data, sample_rate = sf.read(str(path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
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
    row = store.get_media(media_id)
    duration = row["duration_decoded_s"] or row["duration_probed_s"] or 0.0
    segments = detect_speech(wav_path)
    for start, end in segments:
        store.conn.execute(
            "INSERT INTO speech (media_id, start_s, end_s) VALUES (?, ?, ?)",
            (media_id, start, end),
        )
    has_speech = speech_coverage(segments, duration) >= cfg.speech_coverage_threshold
    store.conn.commit()
    store.update_media(media_id, has_speech=int(has_speech))
    store.set_job(media_id, "speech", "done")
    return has_speech
