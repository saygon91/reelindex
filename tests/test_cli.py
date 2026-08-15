import shutil
import subprocess

import pytest

import reelindex.pipeline as pipeline_module
from reelindex.cli import main

pytestmark = pytest.mark.slow


def test_index_reports_errors_separately_and_exits_nonzero(tmp_path, tiny_video, capsys, monkeypatch):
    """Находка (Правка 1): раньше CLI печатал len(store.list_media()) —
    число найденных файлов, а не успешно обработанных — и всегда
    возвращал 0. Прогон, где каждый файл лёг на этапе proxy, рапортовал
    «проиндексировано файлов: N» с нулевым кодом возврата. Число ошибок
    обязано печататься отдельно от успешных, а код возврата — быть
    ненулевым, если хоть один файл провалился."""
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "good.mp4")
    shutil.copy(tiny_video, src / "bad.mp4")
    db, work = tmp_path / "index.db", tmp_path / "work"

    real_make_proxy = pipeline_module.make_proxy

    def flaky_make_proxy(store, media_id, workdir, cfg):
        row = store.get_media(media_id)
        if row["path"].endswith("bad.mp4"):
            raise subprocess.CalledProcessError(1, ["ffmpeg"])
        return real_make_proxy(store, media_id, workdir, cfg)

    monkeypatch.setattr(pipeline_module, "make_proxy", flaky_make_proxy)

    code = main(["index", str(src), "--db", str(db), "--work", str(work)])
    out = capsys.readouterr().out.lower()

    assert code != 0
    assert "успешно" in out and "1" in out
    assert "ошиб" in out


def test_index_all_succeed_reports_zero_errors_and_exits_zero(tmp_path, tiny_video, capsys):
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    db, work = tmp_path / "index.db", tmp_path / "work"

    code = main(["index", str(src), "--db", str(db), "--work", str(work)])
    out = capsys.readouterr().out.lower()

    assert code == 0
    assert "успешно" in out
    assert "0 с ошибками" in out


def test_index_then_status(tmp_path, tiny_video, capsys):
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    db, work = tmp_path / "index.db", tmp_path / "work"

    assert main(["index", str(src), "--db", str(db), "--work", str(work)]) == 0
    assert main(["status", "--db", str(db)]) == 0
    out = capsys.readouterr().out
    assert "one.mp4" in out


def test_search_on_empty_index_exits_cleanly(tmp_path, capsys):
    # --work обязателен: без него CLI создаст каталог work/ в корне репозитория
    db, work = tmp_path / "empty.db", tmp_path / "work"
    assert main(["search", "anything", "--db", str(db), "--work", str(work)]) == 0
    assert "ничего не найдено" in capsys.readouterr().out.lower()


def test_status_on_empty_index_reports_empty(tmp_path, capsys):
    db = tmp_path / "empty.db"
    assert main(["status", "--db", str(db)]) == 0
    assert "пуст" in capsys.readouterr().out.lower()


def test_read_commands_on_default_paths_create_nothing(tmp_path, monkeypatch):
    """Команды только для чтения не вправе создавать файлы вслепую.

    Раньше `reelindex search "..."` без явных --db/--work в пустом каталоге
    молча оставлял там 65 КБ sqlite-базы с полной схемой и work/ с пустым
    файлом эмбеддингов, а потом честно сообщал, что индекс пуст — то есть
    создавал мусор ровно в том случае, который обязан завершаться без
    побочных эффектов.
    """
    monkeypatch.chdir(tmp_path)
    assert main(["search", "anything"]) == 0
    assert main(["status"]) == 0
    assert main(["cut", "anything", "-o", "out.mp4"]) == 0
    assert list(tmp_path.iterdir()) == []
