import logging
import shutil

import pytest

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
    assert all(r["has_audio"] == 1 for r in rows), (
        "tiny_video собран со звуковой дорожкой (see conftest.py) — has_audio "
        "из probe() обязан долетать до строки media"
    )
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


def test_sha1_differs_for_tails_in_gap_range(tmp_path):
    """Регрессия на находку 1: диапазон "больше окна, но меньше двух окон".

    При окне в 4 байта и файлах по 6 байт старый код (условие
    `size > 2 * _SAMPLE`) никогда не читал хвост в этом диапазоне — оба файла
    с одинаковой головой давали бы одинаковый хэш. На маленьких файлах с явно
    заданным окном воспроизводим тот же диапазон без создания файлов на
    десятки мегабайт.
    """
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"AAAA11")
    b.write_bytes(b"AAAA22")
    assert len(a.read_bytes()) == len(b.read_bytes()) == 6
    assert sha1_of(a, sample_bytes=4) != sha1_of(b, sample_bytes=4)


def test_sha1_whole_file_when_smaller_than_window(tmp_path):
    """Файл меньше окна — хэшируется целиком, различие в хвосте всё равно ловится."""
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"AB")
    b.write_bytes(b"AC")
    assert sha1_of(a, sample_bytes=4) != sha1_of(b, sample_bytes=4)


def test_ingest_folder_skips_unparsable_file_and_logs(tmp_path, tiny_video, caplog):
    """Находка 2: файл, который probe() не может разобрать (CalledProcessError),
    пропускается, обход не падает, а факт пропуска пишется в лог с путём и причиной."""
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    (src / "broken.mp4").write_bytes(b"garbage, not a real video file, 1234567890")

    store = Store.connect(tmp_path / "index.db")
    with caplog.at_level(logging.WARNING, logger="reelindex.ingest"):
        ids = ingest_folder(store, src)

    assert len(ids) == 1
    rows = store.list_media()
    assert {r["path"].split("/")[-1] for r in rows} == {"one.mp4"}
    assert any("broken.mp4" in record.message for record in caplog.records)
    store.close()


def test_ingest_folder_propagates_environment_failure(tmp_path, tiny_video, monkeypatch):
    """Находка 2: поломка окружения (ffprobe не найден в PATH) не должна
    маскироваться под «в папке нет видео» — обход обязан упасть."""
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    store = Store.connect(tmp_path / "index.db")
    monkeypatch.setenv("PATH", "")

    with pytest.raises(FileNotFoundError):
        ingest_folder(store, src)
    store.close()
