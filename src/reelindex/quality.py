# src/reelindex/quality.py
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FrameMetrics:
    blur: float
    brightness: float
    contrast: float
    clipped: float
    motion: float


def measure(bgr: np.ndarray, prev_gray: np.ndarray | None,
            size: tuple[int, int]) -> tuple[FrameMetrics, np.ndarray]:
    """Метрики одного кадра. Возвращает также уменьшенный серый кадр для следующего вызова.

    Всё считается на уменьшенной копии: разрешение почти не влияет на
    информативность этих метрик, а стоимость падает на порядок. О декодировании
    ничего не знает — принимает уже готовый bgr из frames.iter_frames.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, size)
    metrics = FrameMetrics(
        blur=float(cv2.Laplacian(small, cv2.CV_64F).var()),
        brightness=float(small.mean()),
        contrast=float(small.std()),
        clipped=float(((small < 8) | (small > 247)).mean()),
        motion=(0.0 if prev_gray is None
                else float(np.abs(small.astype(np.int16) - prev_gray).mean())),
    )
    return metrics, small.astype(np.int16)
