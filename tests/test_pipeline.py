import shutil
import subprocess

import pytest

import reelindex.pipeline as pipeline_module
from reelindex.config import Config
from reelindex.embed import Embedder, pick_device
from reelindex.embstore import EmbeddingStore
from reelindex.ingest import ingest_folder
from reelindex.pipeline import index_folder, index_media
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


def test_pipeline_populates_every_table(indexed):
    store, media_id, emb, *_ = indexed
    counts = {
        table: store.conn.execute(
            f"SELECT COUNT(*) c FROM {table} WHERE media_id = ?", (media_id,)
        ).fetchone()["c"]
        for table in ("shots", "frames")
    }
    assert counts["shots"] >= 2
    assert counts["frames"] >= 2
    assert len(emb) == counts["frames"]


def test_every_frame_links_to_shot_and_embedding(indexed):
    store, media_id, *_ = indexed
    rows = store.conn.execute(
        "SELECT shot_id, emb_idx, blur FROM frames WHERE media_id = ?", (media_id,)
    ).fetchall()
    assert rows
    assert all(r["shot_id"] is not None for r in rows)
    assert all(r["emb_idx"] is not None for r in rows)
    assert all(r["blur"] is not None for r in rows)


def test_rerun_is_a_noop(indexed):
    store, media_id, emb, tmp_path, cfg, embedder = indexed
    frames_before = store.conn.execute("SELECT COUNT(*) c FROM frames").fetchone()["c"]
    embeddings_before = len(emb)

    index_media(store, media_id, tmp_path / "work", emb, embedder, cfg,
                model_path=tmp_path / "no-model.bin")

    assert store.conn.execute("SELECT COUNT(*) c FROM frames").fetchone()["c"] == frames_before
    assert len(emb) == embeddings_before


def test_asr_skipped_without_model_or_speech_stays_skipped_on_rerun(indexed):
    # tiny_video без речи (тон 440 Гц) и без модели по указанному пути —
    # asr должен быть skipped, а не done, и повтор не должен пытаться снова
    store, media_id, emb, tmp_path, cfg, embedder = indexed
    assert store.job_status(media_id, "asr") == "skipped"

    index_media(store, media_id, tmp_path / "work", emb, embedder, cfg,
                model_path=tmp_path / "no-model.bin")
    assert store.job_status(media_id, "asr") == "skipped"


def test_index_folder_isolates_a_broken_source_and_flags_the_stage(tmp_path, tiny_video, monkeypatch):
    """make_proxy падает CalledProcessError и не выставляет статус этапа сам
    (задокументированный факт о proxy.make_proxy). index_folder обязан
    поймать это на уровне файла, не уронив обход остальных, и записать
    именно stage="proxy" (а не только общий "pipeline"), чтобы по базе
    было видно, где именно легло."""
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "good.mp4")
    shutil.copy(tiny_video, src / "bad.mp4")

    cfg = Config()
    store = Store.connect(tmp_path / "index.db")
    ids = ingest_folder(store, src)
    bad_id = next(i for i in ids if store.get_media(i)["path"].endswith("bad.mp4"))
    good_id = next(i for i in ids if i != bad_id)

    real_make_proxy = pipeline_module.make_proxy

    def flaky_make_proxy(store, media_id, workdir, cfg):
        if media_id == bad_id:
            raise subprocess.CalledProcessError(1, ["ffmpeg"])
        return real_make_proxy(store, media_id, workdir, cfg)

    monkeypatch.setattr(pipeline_module, "make_proxy", flaky_make_proxy)

    index_folder(store, src, tmp_path / "work", cfg, tmp_path / "no-model.bin")

    assert store.job_status(bad_id, "proxy") == "error"
    assert store.job_status(bad_id, "pipeline") == "error"
    assert store.job_status(good_id, "frames") == "done"
