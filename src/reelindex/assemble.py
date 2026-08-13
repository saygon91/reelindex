# src/reelindex/assemble.py
"""Сборка чернового ролика из найденных планов.

Режет из оригиналов (не из прокси — прокси урезаны по разрешению до
cfg.proxy_height ради скорости индексации, а в готовый ролик такое качество
не годится) и приводит разнородные исходники к общему вертикальному холсту.
"""
import subprocess
import tempfile
from pathlib import Path

from .config import Config
from .store import Store


def best_window(frame_rows: list[dict], shot_start: float, shot_end: float,
                 length_s: float) -> tuple[float, float]:
    """Выбрать внутри плана самый резкий отрезок нужной длины.

    PySceneDetect режет по склейкам камеры, а в съёмке с рук склеек нет —
    один план может тянуться минутами. Без выбора окна на выходе получится
    несколько минут неразрезанного дрожания.

    План короче length_s отдаётся целиком (окно клэмпится к границам плана).
    План без единой строки метрик внутри (frame_rows пуст, либо ни один
    кадр не попал в интервал плана) не должен падать — в этом случае
    возвращается голова плана длиной length_s, без выбора по резкости.
    """
    if shot_end - shot_start <= length_s:
        return shot_start, shot_end
    if not frame_rows:
        return shot_start, shot_start + length_s

    inside = sorted(
        (r for r in frame_rows if shot_start <= r["t_s"] < shot_end),
        key=lambda r: r["t_s"],
    )
    if not inside:
        return shot_start, shot_start + length_s

    best_score, best_start = float("-inf"), shot_start
    for row in inside:
        start = row["t_s"]
        if start + length_s > shot_end:
            break
        window = [r for r in inside if start <= r["t_s"] < start + length_s]
        if not window:
            continue
        score = sum(r["blur"] or 0.0 for r in window) / len(window)
        if score > best_score:
            best_score, best_start = score, start
    return best_start, best_start + length_s


def hits_to_edl(store: Store, hits: list, cfg: Config) -> dict:
    """Превратить результаты поиска (search.ShotHit) в план монтажа (EDL).

    Для каждого хита выбирается лучшее окно длиной cfg.clip_seconds внутри
    границ плана (см. best_window). Смотри её докстринг про несопоставимость
    blur между источниками разного исходного разрешения — то же ограничение
    действует и здесь: сравнение резкости идёт только внутри одного плана
    (то есть одного файла), поэтому здесь оно безопасно.
    """
    clips = []
    for hit in hits:
        rows = [dict(r) for r in store.conn.execute(
            "SELECT t_s, blur, motion FROM frames WHERE shot_id = ? ORDER BY t_s",
            (hit.shot_id,),
        ).fetchall()]
        start, end = best_window(rows, hit.start_s, hit.end_s, cfg.clip_seconds)
        clips.append({"media_path": hit.media_path, "start_s": start, "end_s": end})
    return {"target": {"w": cfg.target_width, "h": cfg.target_height,
                        "fps": cfg.target_fps},
            "clips": clips}


def render(edl: dict, output_path: str | Path, cfg: Config,
           music_path: str | Path | None = None) -> Path:
    """Нарезать из оригиналов, привести к общему холсту, склеить.

    Копированием потока резать нельзя: границы не попадают на ключевые кадры,
    а исходники разнородны по разрешению и частоте кадров. Падает с
    ValueError на пустом списке отрезков — вместо тихого создания пустого
    файла, который дальше по цепочке (соцсеть, монтажёр) не диагностируется.

    Никакого -hwaccel videotoolbox: на этой машине аппаратный декод втрое
    медленнее софтверного (замерено), поэтому декод и кодирование идут
    полностью на CPU, как и в proxy.make_proxy.
    """
    clips = edl.get("clips", [])
    if not clips:
        raise ValueError("EDL contains no clips")

    target = edl.get("target", {})
    width = target.get("w", cfg.target_width)
    height = target.get("h", cfg.target_height)
    fps = target.get("fps", cfg.target_fps)
    output = Path(output_path)

    vf = (f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
          f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps}")

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        segments = []
        for i, clip in enumerate(clips):
            seg = tmpdir / f"seg{i:04d}.mp4"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y",
                 "-ss", str(clip["start_s"]), "-to", str(clip["end_s"]),
                 "-i", clip["media_path"],
                 "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                 "-pix_fmt", "yuv420p", "-an", str(seg)],
                check=True, capture_output=True,
            )
            segments.append(seg)

        listing = tmpdir / "list.txt"
        listing.write_text("".join(f"file '{s}'\n" for s in segments))
        silent = tmpdir / "silent.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
             "-i", str(listing), "-c", "copy", str(silent)],
            check=True, capture_output=True,
        )

        output.parent.mkdir(parents=True, exist_ok=True)
        if music_path:
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(silent), "-i", str(music_path),
                 "-shortest", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                 str(output)],
                check=True, capture_output=True,
            )
        else:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(silent),
                             "-c", "copy", str(output)],
                            check=True, capture_output=True)
    return output
