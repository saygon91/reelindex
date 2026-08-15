# src/reelindex/proxy.py
import json
import subprocess
from pathlib import Path

from .config import Config
from .probe import _fraction
from .store import Store


def source_avg_fps(path: str | Path, fallback: float) -> float:
    """Средняя частота кадров источника: отношение числа кадров к
    длительности (avg_frame_rate), а не эвристика декодера.

    r_frame_rate (то, что сохраняется в probe()/media.fps для других целей)
    — это внутренняя эвристика ffmpeg, а не измеренная частота. На
    источнике с непрерывно неравномерными интервалами кадров она может в
    разы превышать реальную среднюю: измерено на файле с 61 кадром за
    7.44с (реально ~8.2 кадра/с), где ffprobe отдавал r_frame_rate=25/1.
    Кодирование в CFR по такой частоте раздувает число кадров в прокси
    почти втрое — почти все лишние кадры оказываются буквальными дублями.
    avg_frame_rate = nb_frames / duration осмысленна и для VFR, поэтому
    берём её напрямую у исходника, не трогая probe.py и поле fps в базе —
    у них свои потребители.

    Если avg_frame_rate не удалось получить или разобрать (сломанный файл,
    ffprobe не справился), возвращается `fallback`, а не 0 и не пустое
    значение: голый -fps_mode cfr без явной -r ffmpeg использует
    собственную частоту по умолчанию, которая с реальной частотой
    источника не совпадает и расхождение длительности только усугубляет.
    """
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=avg_frame_rate", "-of", "json", str(path)],
        capture_output=True, text=True,
    ).stdout
    try:
        streams = json.loads(out).get("streams", [])
        fps = _fraction(streams[0]["avg_frame_rate"])
        return fps if fps > 0 else fallback
    except (ValueError, KeyError, IndexError):
        return fallback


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
    # -vsync устарел в ffmpeg 8.x, поэтому используем -fps_mode.
    #
    # -r всегда указываем явно и берём из source_avg_fps(), а не из
    # row["fps"] (r_frame_rate): на истинно VFR-источниках r_frame_rate —
    # эвристика ffmpeg, которая может в разы превышать реальную среднюю
    # частоту и раздувает число кадров в прокси дублями. Голый -fps_mode
    # cfr без -r ещё хуже: тогда ffmpeg берёт собственную частоту по
    # умолчанию, не совпадающую с источником, поэтому при нераспознанной
    # частоте используем запасное значение из конфига, а не пропускаем -r.
    fps = source_avg_fps(source, cfg.proxy_fallback_fps)
    fps_args = ["-fps_mode", "cfr", "-r", str(fps)]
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
    # архиве, и отсутствие аудио не повод ронять этап. Но это осмысленно
    # только когда дорожки действительно нет (row["has_audio"] — из
    # probe(), см. probe.py). Если дорожка есть, а извлечение всё равно
    # упало (ffmpeg оборвался на середине), результат — битый или пустой
    # wav, который ничем не отличается от «звука нет»: detect_speech ловит
    # ошибку чтения и молча возвращает [], и файл получает «речи нет» без
    # всякого следа сбоя. Различаем эти два случая явно.
    has_audio = bool(row["has_audio"])
    audio_result = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", source,
         "-vn", "-ar", str(cfg.audio_sample_rate), "-ac", "1",
         "-c:a", "pcm_s16le", str(audio)],
        check=False, capture_output=True,
    )
    if has_audio:
        if audio_result.returncode != 0 or not audio.exists() or audio.stat().st_size == 0:
            stderr = audio_result.stderr.decode(errors="replace") if audio_result.stderr else ""
            raise RuntimeError(
                f"извлечение аудио для media_id={media_id} упало (ffmpeg код "
                f"{audio_result.returncode}), хотя дорожка есть по данным probe(): "
                f"{stderr[-500:]}"
            )
    elif not audio.exists():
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
