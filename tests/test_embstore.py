import numpy as np
import pytest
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
