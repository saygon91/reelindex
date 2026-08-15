import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

import reelindex.pipeline as pipeline_module
from reelindex.config import Config
from reelindex.embed import Embedder, pick_device
from reelindex.embstore import EmbeddingStore
from reelindex.frames import iter_frames
from reelindex.ingest import ingest_folder
from reelindex.pipeline import index_folder, index_media
from reelindex.proxy import make_proxy
from reelindex.shots import store_shots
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


def test_frames_resume_after_batch_boundary_kill_has_no_duplicates(tmp_path, tiny_video, monkeypatch):
    """Ревью: обрыв ровно на границе батча — не гонка, а гарантированный
    исход любого прерывания на этом этапе (докстринг модуля сам называет
    прерывания штатным режимом). До правки _index_frames при повторном
    запуске всегда стартует с нуля и не чистит уже вставленные строки —
    значит дублирует уже закоммиченную часть вместо продолжения."""
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    # sample_fps повыше и batch поменьше, чтобы на 3-секундном ролике
    # получить несколько батчей, а не один
    cfg = replace(Config(), sample_fps=5.0, frame_batch_size=3)
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)
    emb = EmbeddingStore.open(tmp_path / "emb.npy", cfg.embedding_dim)
    embedder = Embedder.load(cfg, pick_device())

    make_proxy(store, media_id, tmp_path / "work", cfg)
    row = store.get_media(media_id)
    proxy = Path(row["proxy_path"])
    store_shots(store, media_id, proxy, cfg)

    expected_total = sum(1 for _ in iter_frames(proxy, cfg.sample_fps))
    assert expected_total >= 6, "нужно хотя бы два полных батча для смысла теста"
    kill_after = expected_total - 2

    real_iter_frames = pipeline_module.iter_frames

    def killed_iter_frames(path, sample_fps):
        for i, frame in enumerate(real_iter_frames(path, sample_fps)):
            if i == kill_after:
                raise RuntimeError("симулированное жёсткое убийство процесса")
            yield frame

    monkeypatch.setattr(pipeline_module, "iter_frames", killed_iter_frames)
    with pytest.raises(RuntimeError):
        pipeline_module._index_frames(store, media_id, proxy, emb, embedder, cfg)
    monkeypatch.setattr(pipeline_module, "iter_frames", real_iter_frames)

    committed_after_kill = store.conn.execute(
        "SELECT COUNT(*) c FROM frames WHERE media_id = ?", (media_id,)
    ).fetchone()["c"]
    # закоммичены только целые батчи — обрыв никогда не оставляет частичный
    assert 0 < committed_after_kill < expected_total
    assert committed_after_kill % cfg.frame_batch_size == 0
    assert store.job_status(media_id, "frames") is None

    # возобновление тем же вызовом, что и index_media/index_folder сделали
    # бы при повторном запуске (job_status != "done" -> _index_frames снова)
    pipeline_module._index_frames(store, media_id, proxy, emb, embedder, cfg)

    duplicated = store.conn.execute(
        "SELECT t_s, COUNT(*) c FROM frames WHERE media_id = ? GROUP BY t_s HAVING c > 1",
        (media_id,),
    ).fetchall()
    assert duplicated == []

    final_count = store.conn.execute(
        "SELECT COUNT(*) c FROM frames WHERE media_id = ?", (media_id,)
    ).fetchone()["c"]
    assert final_count == expected_total
    assert store.job_status(media_id, "frames") == "done"


def test_undecodable_proxy_with_nonzero_duration_does_not_mark_frames_done(tmp_path, tiny_video):
    """iter_frames на неоткрывшемся файле тихо возвращает пустой генератор,
    без исключения — раньше это безусловно ставило frames в done при нуле
    обработанных кадров. OpenCV тянет собственную сборку ffmpeg, отличную
    от системной, которой кодировался прокси, — расхождение кодеков между
    ними не гипотетическое."""
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    cfg = Config()
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)
    emb = EmbeddingStore.open(tmp_path / "emb.npy", cfg.embedding_dim)
    embedder = Embedder.load(cfg, pick_device())

    make_proxy(store, media_id, tmp_path / "work", cfg)
    row = store.get_media(media_id)
    proxy_path = Path(row["proxy_path"])
    store_shots(store, media_id, proxy_path, cfg)
    assert row["duration_decoded_s"] > 0  # заведомо ненулевая длительность

    # proxy/shots уже прошли на валидном файле; подменяем содержимое
    # постфактум, имитируя декодер, который прокси не смог открыть
    proxy_path.write_bytes(b"not a real video")

    with pytest.raises(Exception):
        index_media(store, media_id, tmp_path / "work", emb, embedder, cfg,
                    model_path=tmp_path / "no-model.bin")

    assert store.job_status(media_id, "frames") == "error"
    assert store.conn.execute(
        "SELECT COUNT(*) c FROM frames WHERE media_id = ?", (media_id,)
    ).fetchone()["c"] == 0


def test_partial_decode_with_nonzero_frames_still_flags_frames_error(tmp_path, tiny_video, monkeypatch):
    """Находка (Правка 2): раньше _index_frames считал этап выполненным,
    если обработан хотя бы один кадр. Обрубленный поток (файл на треть
    длины) отдаёт часть кадров и завершается точно так же, как честный
    конец файла, — total > 0, но заметно меньше ожидаемого по длительности
    и sample_fps. Такой недостаток обязан попадать в ошибку, а не
    молчаливо помечаться done навсегда."""
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    cfg = replace(Config(), sample_fps=5.0)
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)
    emb = EmbeddingStore.open(tmp_path / "emb.npy", cfg.embedding_dim)
    embedder = Embedder.load(cfg, pick_device())

    make_proxy(store, media_id, tmp_path / "work", cfg)
    row = store.get_media(media_id)
    proxy = Path(row["proxy_path"])
    store_shots(store, media_id, proxy, cfg)

    real_iter_frames = pipeline_module.iter_frames
    full = list(real_iter_frames(proxy, cfg.sample_fps))
    assert len(full) >= 6, "нужно достаточно кадров, чтобы треть заметно недотягивала"
    third = max(1, len(full) // 3)

    def truncated_iter_frames(path, sample_fps):
        # отдать только первую треть кадров и молча завершиться — так же,
        # как честный конец файла (без исключения)
        yield from full[:third]

    monkeypatch.setattr(pipeline_module, "iter_frames", truncated_iter_frames)

    with pytest.raises(Exception):
        index_media(store, media_id, tmp_path / "work", emb, embedder, cfg,
                    model_path=tmp_path / "no-model.bin")

    assert store.job_status(media_id, "frames") == "error"


def test_frame_count_within_tolerance_is_not_an_error(tmp_path, tiny_video):
    """Сдвиг на кадр-другой на границе файла — нормальная погрешность
    округления шага сэмплирования, а не сбой декода."""
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    cfg = Config()
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)
    emb = EmbeddingStore.open(tmp_path / "emb.npy", cfg.embedding_dim)
    embedder = Embedder.load(cfg, pick_device())

    make_proxy(store, media_id, tmp_path / "work", cfg)
    row = store.get_media(media_id)
    proxy = Path(row["proxy_path"])
    store_shots(store, media_id, proxy, cfg)

    pipeline_module._index_frames(store, media_id, proxy, emb, embedder, cfg)
    assert store.job_status(media_id, "frames") == "done"


def test_index_folder_isolates_a_broken_speech_stage_and_flags_it(tmp_path, tiny_video, monkeypatch):
    """До этой правки автотестами был покрыт только сбой на этапе proxy.
    Сбой на этапе speech (например, ValueError из detect_speech при
    неподдерживаемой частоте дискретизации — задокументированный факт)
    обязан оказаться в jobs под своим именем этапа тем же путём и не
    уронить обход остальных файлов."""
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "good.mp4")
    shutil.copy(tiny_video, src / "flaky.mp4")

    cfg = Config()
    store = Store.connect(tmp_path / "index.db")
    ids = ingest_folder(store, src)
    flaky_id = next(i for i in ids if store.get_media(i)["path"].endswith("flaky.mp4"))
    good_id = next(i for i in ids if i != flaky_id)

    real_store_speech = pipeline_module.store_speech

    def flaky_store_speech(store, media_id, wav_path, cfg):
        if media_id == flaky_id:
            raise ValueError("неподдерживаемая частота дискретизации")
        return real_store_speech(store, media_id, wav_path, cfg)

    monkeypatch.setattr(pipeline_module, "store_speech", flaky_store_speech)

    index_folder(store, src, tmp_path / "work", cfg, tmp_path / "no-model.bin")

    assert store.job_status(flaky_id, "speech") == "error"
    assert store.job_status(flaky_id, "pipeline") == "error"
    assert store.job_status(flaky_id, "frames") == "done"
    assert store.job_status(good_id, "asr") in ("done", "skipped")
