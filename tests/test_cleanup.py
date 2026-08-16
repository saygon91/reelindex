# tests/test_cleanup.py
import shutil
from pathlib import Path

import pytest

from reelindex.cleanup import clean_proxies
from reelindex.config import Config
from reelindex.embed import Embedder, pick_device
from reelindex.embstore import EmbeddingStore
from reelindex.ingest import ingest_folder
from reelindex.pipeline import index_media
from reelindex.proxy import make_proxy
from reelindex.store import Store

pytestmark = pytest.mark.slow


@pytest.fixture
def indexed(tmp_path, tiny_video):
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    cfg = Config()
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)
    emb = EmbeddingStore.open(tmp_path / "emb.npy", cfg.embedding_dim)
    embedder = Embedder.load(cfg, pick_device())
    index_media(store, media_id, tmp_path / "work", emb, embedder, cfg,
                model_path=tmp_path / "no-model.bin")
    return store, media_id, emb, tmp_path, cfg, embedder


def test_clean_proxies_removes_files_and_clears_db_fields(indexed):
    """Находка (Правка 5): прокси-кэш нигде не удалялся, хотя спецификация
    прямо описывает его как удаляемый. Замерено: прокси плюс аудио — 0.83
    ГБ на час съёмки, сто часов — 83 ГБ при ~40 свободных на целевой
    машине."""
    store, media_id, emb, tmp_path, cfg, embedder = indexed
    row = store.get_media(media_id)
    proxy_path = Path(row["proxy_path"])
    audio_path = Path(row["audio_path"])
    assert proxy_path.exists() and audio_path.exists()

    cleaned, freed_bytes = clean_proxies(store, cfg)

    assert cleaned == 1
    assert freed_bytes > 0
    assert not proxy_path.exists()
    assert not audio_path.exists()
    row = store.get_media(media_id)
    assert row["proxy_path"] is None
    assert row["audio_path"] is None


def test_clean_proxies_skips_media_with_incomplete_stages(tmp_path, tiny_video):
    """Файлу, который ещё не прошёл shots/frames/speech/asr, прокси нужен
    для самой индексации — чистить его нельзя."""
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    cfg = Config()
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)
    make_proxy(store, media_id, tmp_path / "work", cfg)  # только proxy

    cleaned, freed_bytes = clean_proxies(store, cfg)

    assert cleaned == 0
    assert freed_bytes == 0
    row = store.get_media(media_id)
    assert row["proxy_path"] is not None
    assert Path(row["proxy_path"]).exists()


def test_clean_proxies_is_idempotent(indexed):
    store, media_id, emb, tmp_path, cfg, embedder = indexed
    first_cleaned, first_freed = clean_proxies(store, cfg)
    second_cleaned, second_freed = clean_proxies(store, cfg)

    assert first_cleaned == 1
    assert first_freed > 0
    assert second_cleaned == 0
    assert second_freed == 0


def test_rerun_after_cleanup_is_a_safe_noop(indexed):
    """После очистки proxy_path/audio_path в базе равны NULL, а jobs
    остаются done. Повторный проход по этому же media_id (например,
    index_folder на неизменившейся папке при повторном запуске) не должен
    падать на Path(None) — все его этапы уже завершены и ни один из них
    не должен разыменовывать прокси заново."""
    store, media_id, emb, tmp_path, cfg, embedder = indexed
    clean_proxies(store, cfg)

    index_media(store, media_id, tmp_path / "work", emb, embedder, cfg,
                model_path=tmp_path / "no-model.bin")

    assert store.job_status(media_id, "frames") == "done"
