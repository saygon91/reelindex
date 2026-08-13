import shutil
import subprocess

import pytest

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


def _run(args: list[str]) -> None:
    subprocess.run(args, check=True, capture_output=True)


@pytest.fixture(scope="session")
def vfr_video(tmp_path_factory):
    """3 секунды с истинно переменной частотой кадров: три склеенных
    сегмента по 1с на 6, 24 и 12 fps. Каждый сегмент сам по себе CFR, но
    интервалы между кадрами на стыках разные — итоговый файл честно VFR,
    при этом заявленная контейнером длительность (3с) корректна и
    совпадает с фактически декодируемой. Это отличает фикстуру от
    повреждённого файла: она проверяет ложное срабатывание сверки
    длительности на нормальном VFR-источнике (экранные записи и т.п.),
    а не реальную порчу данных.
    """
    d = tmp_path_factory.mktemp("vfr_fixtures")
    segments = []
    for i, fps in enumerate((6, 24, 12)):
        seg = d / f"seg_{i}.mp4"
        _run(["ffmpeg", "-v", "error", "-y",
              "-f", "lavfi", "-i", f"testsrc2=size=320x240:rate={fps}:duration=1",
              "-c:v", "libx264", "-pix_fmt", "yuv420p", str(seg)])
        segments.append(seg)
    listing = d / "list.txt"
    listing.write_text("".join(f"file '{seg}'\n" for seg in segments))
    out = d / "vfr.mp4"
    _run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
          "-i", str(listing), "-c", "copy", str(out)])
    return out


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


def test_vfr_source_proxy_has_no_false_duration_mismatch(tmp_path, vfr_video):
    """Прокси из честно переменной частоты кадров не должен ложно
    помечаться duration_mismatch: транскод обязан приводить видео к CFR,
    иначе следующий этап (idx / src_fps) съедет по таймкодам, а сверка
    длительности будет путать нормальный VFR-источник с повреждённым.
    """
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(vfr_video, src / "vfr.mp4")
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)

    make_proxy(store, media_id, tmp_path / "work", Config())
    row = store.get_media(media_id)

    assert row["flags"] is None
    probed = row["duration_probed_s"]
    tolerance = Config().duration_mismatch_tolerance
    assert abs(row["duration_decoded_s"] - probed) / probed <= tolerance
    store.close()
