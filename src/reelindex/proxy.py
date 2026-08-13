# src/reelindex/proxy.py
import json
import subprocess
from pathlib import Path

from .config import Config
from .store import Store


def decoded_duration(path: str | Path) -> float:
    """Сколько секунд реально декодируется, а не заявлено в контейнере.

    pts_time последнего пакета — это момент его *начала*, а не конца, поэтому
    к нему нужно прибавлять duration_time пакета. Без этого на роликах с
    низким fps набегает систематическая ошибка в один кадр (например, на
    10fps это уже 0.1с, что для короткого ролика — заметный процент): целый
    файл ложно помечался бы расхождением длительности. С поправкой на
    duration_time целый файл совпадает с заявленной длительностью в пределах
    сотых долей секунды, а обрезанный по-прежнему даёт заметно меньшее число.
    """
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "packet=pts_time,duration_time", "-of", "json", str(path)],
        capture_output=True, text=True,
    ).stdout
    try:
        packets = json.loads(out).get("packets", [])
        ends = [
            float(p["pts_time"]) + float(p.get("duration_time") or 0.0)
            for p in packets if p.get("pts_time") is not None
        ]
        return max(ends) if ends else 0.0
    except (ValueError, KeyError):
        return 0.0


def make_proxy(store: Store, media_id: int, workdir: str | Path,
               cfg: Config) -> tuple[Path, Path]:
    row = store.get_media(media_id)
    if row is None:
        raise ValueError(f"unknown media {media_id}")

    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    proxy = work / f"{media_id}_proxy.mp4"
    audio = work / f"{media_id}_audio.wav"
    source = row["path"]

    # Приводим кадры к постоянной частоте (CFR): следующий этап считает
    # таймкод кадра как idx / src_fps, а эта арифметика верна только при
    # постоянном шаге между кадрами. Источники с истинно переменной частотой
    # (экранные записи, часть телефонных съёмок) без -fps_mode cfr дают
    # прокси, чья фактически декодируемая длительность расходится с
    # заявленной — сверка ниже ложно помечает целый файл duration_mismatch.
    # -vsync устарел в ffmpeg 8.x, поэтому используем -fps_mode. Частоту не
    # прибиваем числом — берём номинальную частоту источника (row["fps"],
    # r_frame_rate из probe()), меняется только равномерность кадров.
    # Без -r сам -fps_mode cfr подставляет собственную частоту по умолчанию
    # (25 fps), которая с частотой источника не совпадает и только усугубляет
    # расхождение длительности.
    fps_args = ["-fps_mode", "cfr"]
    if row["fps"] and row["fps"] > 0:
        fps_args += ["-r", str(row["fps"])]
    # Никакого -hwaccel videotoolbox: на этой машине аппаратный декод втрое
    # медленнее софтверного из-за копирования кадров из GPU-памяти (замерено).
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", source,
         "-vf", f"scale=-2:'min({cfg.proxy_height},ih)'", *fps_args,
         "-c:v", "libx264", "-preset", cfg.proxy_preset, "-crf", str(cfg.proxy_crf),
         "-pix_fmt", "yuv420p", "-an", str(proxy)],
        check=True, capture_output=True,
    )
    # check=False: видео без звуковой дорожки — нормальная ситуация в
    # архиве, и отсутствие аудио не повод ронять этап.
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", source,
         "-vn", "-ar", str(cfg.audio_sample_rate), "-ac", "1",
         "-c:a", "pcm_s16le", str(audio)],
        check=False, capture_output=True,
    )
    if not audio.exists():
        audio.write_bytes(b"")

    actual = decoded_duration(proxy)
    probed = row["duration_probed_s"]
    flags = None
    if probed > 0 and abs(actual - probed) / probed > cfg.duration_mismatch_tolerance:
        flags = f"duration_mismatch:probed={probed:.2f},decoded={actual:.2f}"

    store.update_media(media_id, proxy_path=str(proxy), audio_path=str(audio),
                       duration_decoded_s=actual, flags=flags)
    store.set_job(media_id, "proxy", "done")
    return proxy, audio
