import shutil
from reelindex.ingest import ingest_folder, sha1_of
from reelindex.store import Store


def test_ingest_folder_adds_media(tmp_path, tiny_video):
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    shutil.copy(tiny_video, src / "two.mp4")
    (src / "notes.txt").write_text("ignore me")

    store = Store.connect(tmp_path / "index.db")
    ids = ingest_folder(store, src)

    assert len(ids) == 2
    rows = store.list_media()
    assert {r["path"].split("/")[-1] for r in rows} == {"one.mp4", "two.mp4"}
    assert all(r["duration_probed_s"] > 0 for r in rows)
    assert all(r["codec"] == "h264" for r in rows)
    store.close()


def test_ingest_folder_is_idempotent(tmp_path, tiny_video):
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    store = Store.connect(tmp_path / "index.db")
    first = ingest_folder(store, src)
    second = ingest_folder(store, src)
    assert first == second
    assert len(store.list_media()) == 1
    store.close()


def test_sha1_is_stable_and_differs_by_content(tmp_path):
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"hello" * 100)
    b.write_bytes(b"world" * 100)
    assert sha1_of(a) == sha1_of(a)
    assert sha1_of(a) != sha1_of(b)
