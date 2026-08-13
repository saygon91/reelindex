import numpy as np
import pytest
import reelindex.embstore as embstore_mod
from reelindex.embstore import EmbeddingStore


def test_append_returns_sequential_indices(tmp_path):
    st = EmbeddingStore.open(tmp_path / "emb.npy", dim=4)
    first = st.append(np.ones((2, 4), dtype=np.float32))
    second = st.append(np.zeros((3, 4), dtype=np.float32))
    assert first == [0, 1]
    assert second == [2, 3, 4]
    assert len(st) == 5


def test_values_survive_reopen(tmp_path):
    path = tmp_path / "emb.npy"
    st = EmbeddingStore.open(path, dim=4)
    st.append(np.array([[1, 2, 3, 4]], dtype=np.float32))
    del st

    reopened = EmbeddingStore.open(path, dim=4)
    assert len(reopened) == 1
    np.testing.assert_allclose(reopened.all()[0], [1, 2, 3, 4])


def test_get_selects_rows(tmp_path):
    st = EmbeddingStore.open(tmp_path / "emb.npy", dim=2)
    st.append(np.array([[0, 0], [1, 1], [2, 2]], dtype=np.float32))
    np.testing.assert_allclose(st.get([2, 0]), [[2, 2], [0, 0]])


def test_wrong_dim_is_rejected(tmp_path):
    st = EmbeddingStore.open(tmp_path / "emb.npy", dim=4)
    with pytest.raises(ValueError):
        st.append(np.ones((1, 8), dtype=np.float32))


def test_append_cost_does_not_grow_with_accumulated_size(tmp_path, monkeypatch):
    """append не должен перечитывать/переписывать уже накопленные данные:
    объём записи на диск за один вызов остаётся постоянным (размер батча),
    а не растёт с числом уже сохранённых строк. Проверяем не время, а
    фактический объём записанных байт по каждому вызову."""
    st = EmbeddingStore.open(tmp_path / "emb.npy", dim=4)
    written_bytes = []
    original = embstore_mod._append_bytes

    def spy(path, data):
        written_bytes.append(len(data))
        original(path, data)

    monkeypatch.setattr(embstore_mod, "_append_bytes", spy)

    batch = np.ones((1, 4), dtype=np.float32)
    for _ in range(50):
        st.append(batch)

    row_bytes = 4 * np.dtype(np.float32).itemsize
    assert written_bytes == [row_bytes] * 50
    assert len(st) == 50


def _truncate_mid_vector(path, dim: int, whole_vectors: int, extra_bytes: int) -> None:
    """Обрезать файл на `whole_vectors` целых векторов плюс `extra_bytes` —
    имитирует процесс, прерванный посреди записи очередного вектора."""
    row_bytes = dim * np.dtype(np.float32).itemsize
    with open(path, "r+b") as f:
        f.truncate(whole_vectors * row_bytes + extra_bytes)


def test_append_repairs_truncated_tail_without_corrupting_reads(tmp_path):
    path = tmp_path / "emb.npy"
    st = EmbeddingStore.open(path, dim=4)
    st.append(np.array([[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]], dtype=np.float32))
    # обрываем файл посреди третьего вектора — ровно тот режим, в котором
    # процесс индексации может быть прерван и продолжен
    _truncate_mid_vector(path, dim=4, whole_vectors=2, extra_bytes=8)

    recovered = EmbeddingStore.open(path, dim=4)
    recovered.append(np.array([[9, 9, 9, 9]], dtype=np.float32))

    assert len(recovered) == 3
    values = recovered.all()
    assert values.shape == (3, 4)
    np.testing.assert_allclose(values[0], [1, 1, 1, 1])
    np.testing.assert_allclose(values[1], [2, 2, 2, 2])
    np.testing.assert_allclose(values[2], [9, 9, 9, 9])


def test_append_indices_after_repair_point_to_written_rows(tmp_path):
    path = tmp_path / "emb.npy"
    st = EmbeddingStore.open(path, dim=4)
    st.append(np.array([[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]], dtype=np.float32))
    _truncate_mid_vector(path, dim=4, whole_vectors=2, extra_bytes=8)

    recovered = EmbeddingStore.open(path, dim=4)
    new_ids = recovered.append(
        np.array([[9, 9, 9, 9], [8, 8, 8, 8]], dtype=np.float32)
    )

    assert new_ids == [2, 3]
    np.testing.assert_allclose(recovered.get(new_ids), [[9, 9, 9, 9], [8, 8, 8, 8]])
