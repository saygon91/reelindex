# src/reelindex/embstore.py
from pathlib import Path

import numpy as np


class EmbeddingStore:
    """Append-only матрица эмбеддингов на диске.

    Хранится сырым .npy без pickle, читается через memmap: сто тысяч
    векторов по 512 float32 это около 200 МБ, поднимать их целиком незачем.
    """

    def __init__(self, path: Path, dim: int):
        self.path = path
        self.dim = dim

    @classmethod
    def open(cls, path: str | Path, dim: int) -> "EmbeddingStore":
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            np.save(p, np.empty((0, dim), dtype=np.float32))
        return cls(p, dim)

    def __len__(self) -> int:
        return int(np.load(self.path, mmap_mode="r").shape[0])

    def append(self, matrix: np.ndarray) -> list[int]:
        if matrix.ndim != 2 or matrix.shape[1] != self.dim:
            raise ValueError(f"expected (n, {self.dim}), got {matrix.shape}")
        current = np.load(self.path)
        start = current.shape[0]
        combined = np.concatenate([current, matrix.astype(np.float32)], axis=0)
        np.save(self.path, combined)
        return list(range(start, start + matrix.shape[0]))

    def all(self) -> np.ndarray:
        return np.load(self.path, mmap_mode="r")

    def get(self, indices) -> np.ndarray:
        return np.asarray(self.all()[list(indices)])
