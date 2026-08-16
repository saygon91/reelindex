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


def _clear_transcript(store: Store, media_id: int) -> None:
    """Убрать старые строки транскрипта этого медиа перед повторной записью.

    transcript_fts — внешняя (external content) FTS5-таблица над transcript:
    обычный DELETE по rowid для неё не годится, потому что FTS5 нужен текст
    удаляемой записи, чтобы вычесть её термины из инвертированного индекса.
    Правильный способ — спецкоманда 'delete' с исходным rowid и текстом,
    выполненная до удаления самой строки transcript (см. документацию FTS5
    по внешним content-таблицам). Без этого при простом DELETE FROM
    transcript_fts индекс расходится с содержимым и начинает отдавать
    висячие rowid.
    """
    rows = store.conn.execute(
        "SELECT id, text FROM transcript WHERE media_id = ?", (media_id,)
    ).fetchall()
    for row in rows:
        store.conn.execute(
            "INSERT INTO transcript_fts (transcript_fts, rowid, text) VALUES ('delete', ?, ?)",
            (row["id"], row["text"]),
        )
    store.conn.execute("DELETE FROM transcript WHERE media_id = ?", (media_id,))


def store_transcript(store: Store, media_id: int, wav_path: str | Path,
                      model_path: str | Path, cfg: Config) -> int:
    """Идемпотентно: повторный вызов для того же media_id (возобновление
    после обрыва) даёт тот же результат, что и первый, а не удваивает
    строки transcript/transcript_fts. Перед вставкой старые строки этого
    медиа удаляются из обеих таблиц.

    Вставка и запись статуса job — в одной транзакции с одним commit
    (сырой SQL в обход store.set_job, который коммитит сам), чтобы обрыв
    процесса посередине не мог оставить строки записанными, а статус —
    не done.
    """
    row = store.get_media(media_id)
    if not row["has_speech"]:
        # Главный контракт этапа: не запускаем whisper на неречевом файле —
        # это не «мало пользы», а источник галлюцинаций, отравляющих индекс.
        store.set_job(media_id, "asr", "skipped")
        return 0

    segments = transcribe(wav_path, model_path, cfg.asr_language)

    _clear_transcript(store, media_id)
    for start, end, text in segments:
        cur = store.conn.execute(
            "INSERT INTO transcript (media_id, start_s, end_s, text) VALUES (?, ?, ?, ?)",
            (media_id, start, end, text),
        )
        store.conn.execute(
            "INSERT INTO transcript_fts (rowid, text) VALUES (?, ?)",
            (cur.lastrowid, text),
        )
    store.conn.execute(
        "INSERT INTO jobs (media_id, stage, status, error) VALUES (?, 'asr', 'done', NULL) "
        "ON CONFLICT(media_id, stage) DO UPDATE SET "
        "status = excluded.status, error = excluded.error, "
        "updated_at = CURRENT_TIMESTAMP",
        (media_id,),
    )
    store.conn.commit()
    return len(segments)
