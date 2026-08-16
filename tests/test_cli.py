import shutil
import subprocess
from pathlib import Path

import pytest

import reelindex.pipeline as pipeline_module
from reelindex.assemble import hits_to_edl, render
from reelindex.cli import main
from reelindex.config import Config
from reelindex.search import ShotHit
from reelindex.store import Store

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


def test_clean_proxy_frees_space_and_search_and_cut_still_work(tmp_path, tiny_video, capsys):
    """Находка (Правка 5): прокси-кэш нигде не удалялся, хотя
    спецификация прямо описывает его как удаляемый (0.83 ГБ/час,
    архив в сто часов не влезает в свободное место целевой машины).
    После очистки поиск и сборка обязаны продолжать работать — нарезка
    идёт из оригиналов (media.path), а не из прокси."""
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    db, work = tmp_path / "index.db", tmp_path / "work"

    assert main(["index", str(src), "--db", str(db), "--work", str(work)]) == 0
    proxy_files = list(work.glob("*_proxy.mp4"))
    audio_files = list(work.glob("*_audio.wav"))
    assert proxy_files and audio_files

    assert main(["clean-proxy", "--db", str(db), "--work", str(work)]) == 0
    out = capsys.readouterr().out.lower()
    assert "1" in out  # один файл почищен
    assert not any(p.exists() for p in proxy_files)
    assert not any(p.exists() for p in audio_files)

    store = Store.connect(db)
    media_row = store.list_media()[0]
    assert media_row["proxy_path"] is None
    assert media_row["audio_path"] is None
    assert Path(media_row["path"]).exists(), "оригинал очистка не трогает"

    # Сборка резервированно резервирует из оригинала — доказываем это,
    # склеив EDL из уже проиндексированного кадра напрямую (обходя порог
    # похожести CLIP, который на синтетическом материале ненадёжен).
    cfg = Config()
    frame_row = store.conn.execute(
        "SELECT shot_id FROM frames WHERE media_id = ? LIMIT 1", (media_row["id"],)
    ).fetchone()
    shot = store.conn.execute(
        "SELECT start_s, end_s FROM shots WHERE id = ?", (frame_row["shot_id"],)
    ).fetchone()
    hit = ShotHit(shot_id=frame_row["shot_id"], media_id=media_row["id"],
                  media_path=media_row["path"], start_s=shot["start_s"], end_s=shot["end_s"],
                  score=1.0, best_t_s=shot["start_s"], emb_idx=0)
    edl = hits_to_edl(store, [hit], cfg)
    assert edl["clips"][0]["media_path"] == media_row["path"]
    out_path = render(edl, tmp_path / "cut.mp4", cfg)
    assert out_path.exists() and out_path.stat().st_size > 0

    # search() не падает и не трогает прокси — используется тот же индекс
    assert main(["search", "anything", "--db", str(db), "--work", str(work)]) == 0
    store.close()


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
