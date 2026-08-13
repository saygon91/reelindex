import shutil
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
