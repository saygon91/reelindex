import shutil
from reelindex.asr import parse_whisper_json, store_transcript
from reelindex.config import Config
from reelindex.ingest import ingest_folder
from reelindex.store import Store

WHISPER_SAMPLE = {
    "systeminfo": "...",
    "model": {"type": "small"},
    "result": {"language": "ru"},
    "transcription": [
        {"timestamps": {"from": "00:00:00,000", "to": "00:00:04,840"},
         "offsets": {"from": 0, "to": 4840},
         "text": " Сейчас расскажу как создавать новости."},
        {"timestamps": {"from": "00:00:04,840", "to": "00:00:08,200"},
         "offsets": {"from": 4840, "to": 8200},
         "text": " Возьмем произвольную новость."},
    ],
}


def test_parse_converts_offsets_to_seconds_and_strips_text():
    segments = parse_whisper_json(WHISPER_SAMPLE)
    assert len(segments) == 2
    assert segments[0] == (0.0, 4.84, "Сейчас расскажу как создавать новости.")
    assert segments[1][0] == 4.84


def test_parse_handles_empty_transcription():
    assert parse_whisper_json({"transcription": []}) == []
    assert parse_whisper_json({}) == []


def test_transcript_skipped_when_media_has_no_speech(tmp_path, tiny_video):
    """Главный контракт этапа: неречевой файл на ASR не идёт вовсе."""
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)
    store.update_media(media_id, has_speech=0, audio_path=str(tmp_path / "none.wav"))

    written = store_transcript(store, media_id, tmp_path / "none.wav",
                               tmp_path / "missing-model.bin", Config())

    assert written == 0
    assert store.job_status(media_id, "asr") == "skipped"
    store.close()


def test_store_transcript_writes_segments_and_fts_when_media_has_speech(
        tmp_path, tiny_video, monkeypatch):
    """Ветка has_speech=True: реальный whisper-cli в тестах не гоняется
    (модель весит полтора гигабайта и её нет в репозитории), но запись в
    transcript/transcript_fts и статус done должны быть проверены отдельно
    от самого вызова whisper."""
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)
    store.update_media(media_id, has_speech=1, audio_path=str(tmp_path / "audio.wav"))

    fake_segments = [(0.0, 1.0, "тест"), (1.0, 2.0, "ещё")]
    monkeypatch.setattr("reelindex.asr.transcribe", lambda *a, **k: fake_segments)

    written = store_transcript(store, media_id, tmp_path / "audio.wav",
                               tmp_path / "model.bin", Config())

    assert written == 2
    assert store.job_status(media_id, "asr") == "done"
    rows = store.conn.execute(
        "SELECT start_s, end_s, text FROM transcript WHERE media_id = ? ORDER BY id",
        (media_id,),
    ).fetchall()
    assert [tuple(r) for r in rows] == fake_segments
    fts_texts = [r["text"] for r in
                 store.conn.execute("SELECT text FROM transcript_fts").fetchall()]
    assert fts_texts == ["тест", "ещё"]
    store.close()


def test_store_transcript_is_idempotent(tmp_path, tiny_video, monkeypatch):
    """Возобновление прерванного обхода не должно множить строки транскрипта
    и не должно расходить transcript_fts с основной таблицей."""
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)
    store.update_media(media_id, has_speech=1, audio_path=str(tmp_path / "audio.wav"))

    fake_segments = [(0.0, 1.0, "тест"), (1.0, 2.0, "ещё")]
    monkeypatch.setattr("reelindex.asr.transcribe", lambda *a, **k: fake_segments)

    store_transcript(store, media_id, tmp_path / "audio.wav",
                      tmp_path / "model.bin", Config())
    written_second = store_transcript(store, media_id, tmp_path / "audio.wav",
                                       tmp_path / "model.bin", Config())

    assert written_second == 2
    row = store.conn.execute(
        "SELECT COUNT(*) AS n FROM transcript WHERE media_id = ?", (media_id,)
    ).fetchone()
    assert row["n"] == 2

    matches = store.conn.execute(
        "SELECT rowid FROM transcript_fts WHERE transcript_fts MATCH 'тест'"
    ).fetchall()
    assert len(matches) == 1
    for m in matches:
        assert store.conn.execute(
            "SELECT 1 FROM transcript WHERE id = ?", (m["rowid"],)
        ).fetchone() is not None
    store.close()
