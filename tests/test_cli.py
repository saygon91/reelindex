import shutil

import pytest

from reelindex.cli import main

pytestmark = pytest.mark.slow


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
