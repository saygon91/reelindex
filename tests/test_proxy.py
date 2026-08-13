import shutil
from reelindex.config import Config
from reelindex.ingest import ingest_folder
from reelindex.proxy import make_proxy, decoded_duration
from reelindex.store import Store


def _one_media(tmp_path, tiny_video):
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)
    return store, media_id


def test_make_proxy_produces_video_and_audio(tmp_path, tiny_video):
    store, media_id = _one_media(tmp_path, tiny_video)
    proxy, audio = make_proxy(store, media_id, tmp_path / "work", Config())

    assert proxy.exists() and proxy.stat().st_size > 0
    assert audio.exists() and audio.stat().st_size > 0
    row = store.get_media(media_id)
    assert row["proxy_path"] == str(proxy)
    assert row["audio_path"] == str(audio)
    assert row["duration_decoded_s"] > 0
    store.close()


def test_proxy_is_h264_and_capped_height(tmp_path, tiny_video):
    from reelindex.probe import probe
    store, media_id = _one_media(tmp_path, tiny_video)
    proxy, _ = make_proxy(store, media_id, tmp_path / "work", Config())
    info = probe(proxy)
    assert info.codec == "h264"
    assert info.height <= 720
    store.close()


def test_matching_durations_leave_no_flag(tmp_path, tiny_video):
    store, media_id = _one_media(tmp_path, tiny_video)
    make_proxy(store, media_id, tmp_path / "work", Config())
    assert store.get_media(media_id)["flags"] is None
    store.close()


def test_decoded_duration_detects_truncation(tmp_path, tiny_video):
    """Обрезанный файл декодируется короче, чем заявляет контейнер."""
    truncated = tmp_path / "cut.mp4"
    data = tiny_video.read_bytes()
    truncated.write_bytes(data[: int(len(data) * 0.6)])
    assert decoded_duration(truncated) < 3.0
