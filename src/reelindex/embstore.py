# src/reelindex/embstore.py
import os
from pathlib import Path

import numpy as np

_DTYPE = np.float32


def _append_bytes(path: Path, data: bytes) -> None:
    """Дописать байты в конец файла. Вынесено отдельной функцией, чтобы тест
    мог перехватить именно объём записи, не завязываясь на время выполнения.
    """
    with open(path, "ab") as f:
        f.write(data)


class EmbeddingStore:
    """Append-only матрица эмбеддингов на диске.

    Хранится сырым бинарным файлом float32 без заголовка .npy и без pickle —
    честным .npy, читаемым сторонними инструментами, файл больше не является,
    но это приемлемо: размерность известна из `Config`, а векторная база ради
    этого не нужна.

    `append` дописывает байты своего батча в конец файла и не читает то, что
    там уже лежит, — поэтому его стоимость не растёт с накопленным размером
    (в отличие от подхода «прочитать всё, конкатенировать, переписать всё»).
    `all`, `get` и `__len__` тоже не поднимают массив целиком: `__len__`
    смотрит на размер файла на диске, `all`/`get` читают через `np.memmap`.
    """

    def __init__(self, path: Path, dim: int):
        self.path = path
        self.dim = dim
        self._row_bytes = self.dim * np.dtype(_DTYPE).itemsize

    @classmethod
    def open(cls, path: str | Path, dim: int) -> "EmbeddingStore":
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.touch()
        return cls(p, dim)

    def __len__(self) -> int:
        return os.path.getsize(self.path) // self._row_bytes

    def append(self, matrix: np.ndarray) -> list[int]:
        if matrix.ndim != 2 or matrix.shape[1] != self.dim:
            raise ValueError(f"expected (n, {self.dim}), got {matrix.shape}")
        start = len(self)
        data = np.ascontiguousarray(matrix, dtype=_DTYPE).tobytes()
        _append_bytes(self.path, data)
        return list(range(start, start + matrix.shape[0]))

    def all(self) -> np.ndarray:
        n = len(self)
        if n == 0:
            # np.memmap не умеет мапить файл нулевой длины
            return np.empty((0, self.dim), dtype=_DTYPE)
        return np.memmap(self.path, dtype=_DTYPE, mode="r", shape=(n, self.dim))

    def get(self, indices) -> np.ndarray:
        return np.asarray(self.all()[list(indices)])
