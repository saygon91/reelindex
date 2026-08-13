# src/reelindex/frames.py
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class SampledFrame:
    t_s: float
    bgr: np.ndarray


def iter_frames(path: str | Path, sample_fps: float) -> Iterator[SampledFrame]:
    """Один проход декодирования. Кадры отдаются лениво, в память не собираются.

    Используется grab() без retrieve() для пропускаемых кадров — распаковка
    пикселей происходит только для тех, что реально нужны.

    Таймкод считается как idx / src_fps, а не берётся из свойства позиции
    декодера: прокси-файлы после предыдущего этапа гарантированно CFR, а вот
    CAP_PROP_POS_MSEC у OpenCV на части файлов лжёт.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(src_fps / sample_fps)))
        idx = 0
        while True:
            if not cap.grab():
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield SampledFrame(t_s=idx / src_fps, bgr=frame)
            idx += 1
    finally:
        cap.release()
