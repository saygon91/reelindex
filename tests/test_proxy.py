import json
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


@pytest.fixture(scope="session")
def silent_video(tmp_path_factory):
    """2 секунды 320x240@10fps без звуковой дорожки вовсе — has_audio=False."""
    d = tmp_path_factory.mktemp("silent_fixture")
    out = d / "silent.mp4"
    _run(["ffmpeg", "-v", "error", "-y",
          "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=10:duration=2",
          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(out)])
    return out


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


@pytest.fixture(scope="session")
def irregular_video(tmp_path_factory):
    """Источник с непрерывно неравномерными интервалами между кадрами (в
    отличие от vfr_video — не стык CFR-кусков, а один поток, где каждый
    следующий интервал отличается от предыдущего). Строим через select с
    квазислучайным условием (кратность 7, 11, 13 или 17) поверх 30fps —
    сохранённые кадры ложатся на исходную шкалу времени неравномерно.

    r_frame_rate у такого файла — эвристика ffmpeg (обычно совпадает с
    частотой источника до select, здесь 30) и сильно завышена относительно
    реальной средней частоты (~9-10 кадров/с); именно это и ловит тест.
    """
    d = tmp_path_factory.mktemp("irregular_fixtures")
    out = d / "irregular.mp4"
    _run(["ffmpeg", "-v", "error", "-y",
          "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=8",
          "-vf", "select='eq(mod(n\\,7)\\,0)+eq(mod(n\\,11)\\,0)"
                 "+eq(mod(n\\,13)\\,0)+eq(mod(n\\,17)\\,0)'",
          "-fps_mode", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)])
    return out


def _video_packet_count(path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    ).stdout
    return int(out.strip())


def _video_packet_intervals(path) -> list[float]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "packet=pts_time", "-of", "json", str(path)],
        capture_output=True, text=True,
    ).stdout
    times = sorted(
        float(p["pts_time"]) for p in json.loads(out).get("packets", [])
        if p.get("pts_time") is not None
    )
    return [round(b - a, 3) for a, b in zip(times, times[1:])]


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


def test_missing_audio_track_is_not_an_error(tmp_path, silent_video):
    """Находка (Правка 3): видео без звуковой дорожки — норма, а не сбой.
    has_audio из probe() должен быть False, и make_proxy обязан пройти
    штатно с пустым wav на выходе."""
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(silent_video, src / "one.mp4")
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)
    assert store.get_media(media_id)["has_audio"] == 0

    proxy, audio = make_proxy(store, media_id, tmp_path / "work", Config())

    assert proxy.exists() and proxy.stat().st_size > 0
    assert audio.exists()  # пустой wav — ожидаемо, звука в источнике нет
    assert store.job_status(media_id, "proxy") == "done"
    store.close()


def test_audio_extraction_failure_with_audio_track_is_a_stage_error(tmp_path, tiny_video, monkeypatch):
    """Находка (Правка 3): make_proxy извлекает звук с check=False осознанно
    — видео без дорожки это норма. Но если ffmpeg упал на середине
    извлечения аудио у файла, где дорожка есть (has_audio=True), это сбой
    этапа, а не «речи нет». Раньше здесь молча оставался битый wav,
    detect_speech ловил ошибку чтения и возвращал [] без всякого следа
    сбоя."""
    store, media_id = _one_media(tmp_path, tiny_video)
    assert store.get_media(media_id)["has_audio"] == 1

    real_run = subprocess.run

    def flaky_run(args, **kwargs):
        # Различаем именно команду извлечения аудио по флагу -c:a, а не по
        # порядковому номеру вызова: перед транскодом видео make_proxy сам
        # зовёт ffprobe (source_avg_fps), так что вызовов subprocess.run
        # больше двух.
        if "-c:a" in args:
            return subprocess.CompletedProcess(args, returncode=1, stdout=b"", stderr=b"boom")
        return real_run(args, **kwargs)

    monkeypatch.setattr("reelindex.proxy.subprocess.run", flaky_run)

    with pytest.raises(RuntimeError):
        make_proxy(store, media_id, tmp_path / "work", Config())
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


def test_irregular_vfr_proxy_frame_count_not_inflated(tmp_path, irregular_video):
    """r_frame_rate — не то же самое, что реальная средняя частота: на
    непрерывно неравномерном источнике она может в разы её превышать.
    Если брать -r из r_frame_rate, CFR-транскод раздувает число кадров
    прокси дублями (в замере — почти втрое). Нужно ориентироваться на
    avg_frame_rate, а прокси на выходе всё равно обязан быть CFR.
    """
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(irregular_video, src / "irregular.mp4")
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)

    source_frames = _video_packet_count(irregular_video)
    proxy, _ = make_proxy(store, media_id, tmp_path / "work", Config())
    proxy_frames = _video_packet_count(proxy)

    # Кратного раздувания быть не должно (наблюдавшийся баг — ~3.15x).
    assert proxy_frames < source_frames * 1.5, (
        f"proxy_frames={proxy_frames} source_frames={source_frames}: "
        "похоже на раздувание дублями кадров из-за неверной частоты"
    )

    # Сам прокси обязан быть CFR: интервалы между кадрами равны.
    intervals = _video_packet_intervals(proxy)
    assert len(set(intervals)) == 1, f"прокси не CFR: интервалы {set(intervals)}"
    store.close()


def test_unrecognized_fps_falls_back_to_config_not_bare_cfr(tmp_path, tiny_video, monkeypatch):
    """Если avg_frame_rate источника не удалось определить, make_proxy
    обязан явно указать -r из cfg.proxy_fallback_fps, а не выдать голый
    -fps_mode cfr: без -r ffmpeg подставляет свою частоту по умолчанию,
    которая с источником не совпадает и делает расхождение длительности
    только хуже (замерено в раунде правок 1: 0.111 против 0.056 без
    -fps_mode вовсе).
    """
    store, media_id = _one_media(tmp_path, tiny_video)
    cfg = Config()

    # Симулируем "частоту не удалось определить": source_avg_fps обязана
    # в этом случае вернуть переданный ей fallback — проверяем именно это
    # поведение через реальный вызов make_proxy, а не мокаем сам факт.
    monkeypatch.setattr(
        "reelindex.proxy.source_avg_fps",
        lambda path, fallback: fallback,
    )

    calls: list[list[str]] = []
    real_run = subprocess.run

    def spy(args, **kwargs):
        calls.append(list(args))
        return real_run(args, **kwargs)

    monkeypatch.setattr("reelindex.proxy.subprocess.run", spy)

    make_proxy(store, media_id, tmp_path / "work", cfg)
    store.close()

    video_cmd = calls[0]
    assert "-fps_mode" in video_cmd
    fps_mode_idx = video_cmd.index("-fps_mode")
    assert video_cmd[fps_mode_idx + 1] == "cfr"
    # Голый -fps_mode cfr без -r запрещён при любом исходе.
    assert "-r" in video_cmd
    r_idx = video_cmd.index("-r")
    assert video_cmd[r_idx + 1] == str(cfg.proxy_fallback_fps)
