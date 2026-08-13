import numpy as np
import pytest
from reelindex.config import Config
from reelindex.embed import Embedder, pick_device

pytestmark = pytest.mark.slow


def test_image_embeddings_are_normalised():
    emb = Embedder.load(Config(), pick_device())
    frames = [np.full((240, 320, 3), 128, dtype=np.uint8)] * 2
    vectors = emb.encode_images(frames)
    assert vectors.shape == (2, Config().embedding_dim)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)


def test_text_embeddings_place_related_words_closer():
    emb = Embedder.load(Config(), pick_device())
    vectors = emb.encode_text(["a photo of a dog", "a photo of a puppy",
                               "a diagram of a car engine"])
    dog_puppy = float(vectors[0] @ vectors[1])
    dog_engine = float(vectors[0] @ vectors[2])
    assert dog_puppy > dog_engine


def test_pick_device_returns_supported_backend():
    assert pick_device() in {"mps", "cpu", "cuda"}
