# src/reelindex/config.py
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # ingest
    # расширения файлов, которые обходчик считает видео; frozenset — иначе
    # изменяемое значение по умолчанию не примет @dataclass(frozen=True)
    video_suffixes: frozenset[str] = frozenset(
        {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mts", ".mpg"}
    )
    # sha1_of хэширует не весь файл (гигабайты — слишком дорого), а первые и
    # последние sha1_sample_bytes байт плюс размер файла
    sha1_sample_bytes: int = 8 << 20

    # proxy
    proxy_height: int = 720
    proxy_crf: int = 23
    proxy_preset: str = "veryfast"
    audio_sample_rate: int = 16000
    # расхождение заявленной и фактической длительности, выше которого файл помечается
    duration_mismatch_tolerance: float = 0.02
    # запасная частота кадров для прокси, когда avg_frame_rate источника не
    # удалось определить (сломанные метаданные и т.п.); голый -fps_mode cfr
    # без явной -r хуже, чем отсутствие режима кадров вовсе, поэтому фикс
    # -r нужен всегда
    proxy_fallback_fps: float = 30.0

    # frame sampling
    sample_fps: float = 1.0
    metric_frame_size: tuple[int, int] = (320, 180)
    # допуск между ожидаемым числом кадров (duration * sample_fps) и
    # фактически обработанным iter_frames; на границах файла возможен сдвиг
    # на кадр-другой из-за округления шага сэмплирования — это не сбой
    frame_count_tolerance: int = 2

    # shot detection
    # порог чувствительности PySceneDetect ContentDetector; 27.0 — дефолт
    # самой библиотеки, здесь только проговариваем его явно, поведение не меняем
    shot_detector_threshold: float = 27.0

    # embeddings
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    embedding_dim: int = 512
    # имя переменной окружения, которой Embedder.load временно включает
    # офлайн-режим HF Hub на время попытки загрузки из локального кэша
    hf_hub_offline_env: str = "HF_HUB_OFFLINE"

    # speech
    # доля речи в дорожке, ниже которой файл считается неречевым и ASR пропускается
    speech_coverage_threshold: float = 0.05
    asr_model_filename: str = "ggml-small.bin"
    asr_language: str = "ru"

    # search
    # верные попадания в замере дали 0.30-0.32, отсутствующие понятия 0.17-0.24
    similarity_threshold: float = 0.25
    # число лучших кадров плана, по которым усредняется его оценка
    shot_top_frames: int = 3
    # выше этой близости планы считаются дублями и схлопываются
    duplicate_threshold: float = 0.95

    # pipeline
    # размер пачки кадров между записью в EmbeddingStore/frames: append()
    # стоит O(размера батча), а не O(накопленного) (см. embstore.py), поэтому
    # крупная пачка не штрафуется квадратично; 32 достаточно, чтобы не
    # держать в памяти прокси-файл целиком на 8 ГБ RAM
    frame_batch_size: int = 32

    # assembly
    target_width: int = 1080
    target_height: int = 1920
    target_fps: int = 30
    clip_seconds: float = 3.0
