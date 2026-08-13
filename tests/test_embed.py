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


def test_image_encoding_does_not_swap_color_channels():
    """Серая заливка в test_image_embeddings_are_normalised не ловит своп
    BGR/RGB — серый одинаков в обоих порядках. Здесь кадр асимметричен по
    каналам: он синий именно в BGR (канал 0 — синий). Если бы конверсия в
    encode_images исчезла, этот массив читался бы как RGB и оказался бы
    красным, и близость к тексту "blue" провалилась бы в пользу "red"."""
    emb = Embedder.load(Config(), pick_device())
    blue_bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    blue_bgr[..., 0] = 255  # синий канал в порядке BGR, как отдаёт OpenCV

    image_vec = emb.encode_images([blue_bgr])[0]
    text_vecs = emb.encode_text(["a solid blue image", "a solid red image"])
    sim_blue = float(image_vec @ text_vecs[0])
    sim_red = float(image_vec @ text_vecs[1])

    # запас 0.03: замер на этой модели даёт разницу ~0.08 при верной
    # конверсии и ~-0.12 (знак переворачивается) при перепутанных каналах
    assert sim_blue - sim_red > 0.03
