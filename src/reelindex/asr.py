# src/reelindex/asr.py
import json
import subprocess
import tempfile
from pathlib import Path

from .config import Config
from .store import Store


def parse_whisper_json(payload: dict) -> list[tuple[float, float, str]]:
    """Разобрать вывод `whisper-cli -oj`.

    Структура: {"transcription": [{"offsets": {"from": ms, "to": ms},
                                   "text": " ..."}]}
    """
    segments = []
    for item in payload.get("transcription", []):
        offsets = item.get("offsets", {})
        text = item.get("text", "").strip()
        if not text:
            continue
        segments.append((offsets.get("from", 0) / 1000.0,
                          offsets.get("to", 0) / 1000.0, text))
    return segments


def transcribe(wav_path: str | Path, model_path: str | Path,
                language: str) -> list[tuple[float, float, str]]:
    with tempfile.TemporaryDirectory() as tmp:
        out_base = Path(tmp) / "out"
        subprocess.run(
            ["whisper-cli", "-m", str(model_path), "-f", str(wav_path),
             "-l", language, "-oj", "-of", str(out_base), "--no-prints"],
            check=True, capture_output=True,
        )
        return parse_whisper_json(json.loads(out_base.with_suffix(".json").read_text()))


def store_transcript(store: Store, media_id: int, wav_path: str | Path,
                      model_path: str | Path, cfg: Config) -> int:
    row = store.get_media(media_id)
    if not row["has_speech"]:
        # Главный контракт этапа: не запускаем whisper на неречевом файле —
        # это не «мало пользы», а источник галлюцинаций, отравляющих индекс.
        store.set_job(media_id, "asr", "skipped")
        return 0

    segments = transcribe(wav_path, model_path, cfg.asr_language)
    for start, end, text in segments:
        cur = store.conn.execute(
            "INSERT INTO transcript (media_id, start_s, end_s, text) VALUES (?, ?, ?, ?)",
            (media_id, start, end, text),
        )
        store.conn.execute(
            "INSERT INTO transcript_fts (rowid, text) VALUES (?, ?)",
            (cur.lastrowid, text),
        )
    store.conn.commit()
    store.set_job(media_id, "asr", "done")
    return len(segments)
