from reelindex.store import Store


def test_add_and_get_media(tmp_path):
    store = Store.connect(tmp_path / "index.db")
    media_id = store.add_media(
        path="/a/b.mp4", sha1="deadbeef", duration_probed_s=12.5,
        codec="h264", w=1920, h=1080, fps=30.0,
    )
    row = store.get_media(media_id)
    assert row["path"] == "/a/b.mp4"
    assert row["duration_probed_s"] == 12.5
    assert row["duration_decoded_s"] is None
    assert row["has_speech"] is None
    store.close()


def test_job_status_roundtrip(tmp_path):
    store = Store.connect(tmp_path / "index.db")
    media_id = store.add_media(path="/a/b.mp4", sha1="x", duration_probed_s=1.0,
                               codec="h264", w=64, h=64, fps=10.0)
    assert store.job_status(media_id, "proxy") is None
    store.set_job(media_id, "proxy", "done")
    assert store.job_status(media_id, "proxy") == "done"
    store.set_job(media_id, "proxy", "error", error="boom")
    assert store.job_status(media_id, "proxy") == "error"
    store.close()


def test_add_media_is_idempotent_on_path(tmp_path):
    store = Store.connect(tmp_path / "index.db")
    first = store.add_media(path="/a/b.mp4", sha1="x", duration_probed_s=1.0,
                            codec="h264", w=64, h=64, fps=10.0)
    second = store.add_media(path="/a/b.mp4", sha1="x", duration_probed_s=1.0,
                             codec="h264", w=64, h=64, fps=10.0)
    assert first == second
    assert len(store.list_media()) == 1
    store.close()
