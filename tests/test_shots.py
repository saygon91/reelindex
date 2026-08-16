import shutil

import pytest
from reelindex.ingest import ingest_folder
from reelindex.shots import detect_shots, store_shots
from reelindex.store import Store


def test_detect_shots_finds_the_scene_change(tiny_video):
    shots = detect_shots(tiny_video)
    assert len(shots) >= 2, "фикстура склеена из двух разных источников"
    starts = [s for s, _ in shots]
    assert starts == sorted(starts)
    assert starts[0] == 0.0
    for start, end in shots:
        assert end > start


def test_store_shots_writes_rows(tmp_path, tiny_video):
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)

    shot_ids = store_shots(store, media_id, src / "one.mp4")

    assert len(shot_ids) >= 2
    rows = store.conn.execute(
        "SELECT start_s, end_s FROM shots WHERE media_id = ? ORDER BY start_s",
        (media_id,),
    ).fetchall()
    assert len(rows) == len(shot_ids)
    assert store.job_status(media_id, "shots") == "done"
    store.close()


def test_store_shots_is_idempotent(tmp_path, tiny_video):
    """Находка (Правка 4): store_shots вставлял планы без удаления
    существующих — повторный вызов (возобновление после обрыва) давал два
    плана вместо одного, тот же дефект, что был исправлен для frames.
    Перед вставкой старые строки этого media_id должны удаляться, как в
    store_speech/store_transcript."""
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)

    first = store_shots(store, media_id, src / "one.mp4")
    second = store_shots(store, media_id, src / "one.mp4")

    rows = store.conn.execute(
        "SELECT COUNT(*) c FROM shots WHERE media_id = ?", (media_id,)
    ).fetchone()
    assert len(first) == len(second)
    assert rows["c"] == len(second)
    store.close()


def test_detect_shots_returns_empty_for_content_without_cuts(static_video):
    # однородная заливка без монтажных склеек — детектор не должен найти границ
    assert detect_shots(static_video) == []


def test_store_shots_falls_back_to_single_shot_when_no_cuts(tmp_path, static_video):
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(static_video, src / "one.mp4")
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)

    shot_ids = store_shots(store, media_id, src / "one.mp4")

    assert len(shot_ids) == 1
    row = store.conn.execute(
        "SELECT start_s, end_s FROM shots WHERE media_id = ?", (media_id,)
    ).fetchone()
    media = store.get_media(media_id)
    duration = media["duration_decoded_s"] or media["duration_probed_s"]
    assert row["start_s"] == 0.0
    assert row["end_s"] == pytest.approx(duration)
    assert store.job_status(media_id, "shots") == "done"
    store.close()
