# Media Index Prototype — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Построить локальный конвейер, который индексирует архив видео (планы, метрики качества, CLIP-эмбеддинги, речь, расшифровки) и позволяет находить в нём отрезки текстовым запросом и склеивать их в черновой ролик.

**Architecture:** Восемь этапов, каждый — чистая функция «пути на входе, пути и строки в SQLite на выходе». Состояние живёт только в базе и на диске. Модуль `frames` — единственный, кто декодирует видео; `quality` и `embed` его потребители. Тяжёлые этапы (`proxy`, `embed`, `asr`) изолированы для последующего выноса на GPU-машину.

**Tech Stack:** Python 3.11, SQLite (+FTS5), ffmpeg/ffprobe 8.x CLI, OpenCV, PySceneDetect, open_clip (ViT-B-32) на MPS, Silero VAD, whisper.cpp CLI, numpy memmap, pytest.

## Global Constraints

- Python 3.11. Целевая машина: Apple M1, 8 ГБ RAM, macOS arm64.
- `ffmpeg` и `ffprobe` 8.1.2 берутся из PATH. `whisper-cli` из homebrew-пакета `whisper-cpp`.
- **Никогда не передавать `-hwaccel videotoolbox`.** Замер: аппаратный декод 4K в 3.5 раза медленнее софтверного из-за копирования кадров из GPU-памяти.
- **Никаких AGPL-зависимостей.** В частности `ultralytics`. Разрешены MIT / Apache-2.0 / BSD.
- Модель CLIP: `ViT-B-32`, веса `laion2b_s34b_b79k`. Размерность эмбеддинга — 512.
- Модель ASR: `ggml-small.bin`. Не `base` — он срывается в галлюцинационные циклы.
- **Не использовать `silero_vad.read_audio`** — в torchaudio 2.11 она требует `torchcodec`. Аудио читать через `soundfile`, в `get_speech_timestamps` передавать `torch.from_numpy(...)`.
- PySceneDetect 0.7.1: у `FrameTimecode` использовать свойство `.seconds`, метод `get_seconds()` объявлен устаревшим.
- Все пороги — в `config.py`, ни одного магического числа в коде.
- Каждый этап после успеха пишет строку в `jobs`; повторный запуск пропускает выполненное.

---

### Task 1: Скелет проекта, конфиг и хранилище

**Files:**
- Create: `pyproject.toml`
- Create: `src/reelindex/__init__.py`
- Create: `src/reelindex/config.py`
- Create: `src/reelindex/store.py`
- Test: `tests/test_store.py`

**Interfaces:**
- Consumes: ничего.
- Produces: `Config` (dataclass со всеми порогами), `Store` с методами `connect(path) -> Store`, `add_media(**fields) -> int`, `get_media(media_id) -> dict | None`, `list_media() -> list[dict]`, `set_job(media_id, stage, status, error=None)`, `job_status(media_id, stage) -> str | None`, `close()`.

- [ ] **Step 1: Создать `pyproject.toml`**

```toml
[project]
name = "reelindex"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "numpy>=2.0",
    "opencv-python-headless>=4.9",
    "scenedetect>=0.7.1",
    "torch>=2.2",
    "open_clip_torch>=2.24",
    "silero-vad>=5.1",
    "soundfile>=0.12",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[project.scripts]
reelindex = "reelindex.cli:main"

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Создать окружение и установить**

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

- [ ] **Step 3: Написать падающий тест**

```python
# tests/test_store.py
from reelindex.store import Store


def test_add_and_get_media(tmp_path):
    store = Store.connect(tmp_path / "index.db")
    media_id = store.add_media(
        path="/a/b.mp4", sha1="deadbeef", duration_probed_s=12.5,
        codec="h264", w=1920, h=1080, fps=30.0,
    )
    row = store.get_media(media_id)
    assert row["path"] == "/a/b.mp4"
    assert row["duration_probed_s"] == 12.5
    assert row["duration_decoded_s"] is None
    assert row["has_speech"] is None
    store.close()


def test_job_status_roundtrip(tmp_path):
    store = Store.connect(tmp_path / "index.db")
    media_id = store.add_media(path="/a/b.mp4", sha1="x", duration_probed_s=1.0,
                               codec="h264", w=64, h=64, fps=10.0)
    assert store.job_status(media_id, "proxy") is None
    store.set_job(media_id, "proxy", "done")
    assert store.job_status(media_id, "proxy") == "done"
    store.set_job(media_id, "proxy", "error", error="boom")
    assert store.job_status(media_id, "proxy") == "error"
    store.close()


def test_add_media_is_idempotent_on_path(tmp_path):
    store = Store.connect(tmp_path / "index.db")
    first = store.add_media(path="/a/b.mp4", sha1="x", duration_probed_s=1.0,
                            codec="h264", w=64, h=64, fps=10.0)
    second = store.add_media(path="/a/b.mp4", sha1="x", duration_probed_s=1.0,
                             codec="h264", w=64, h=64, fps=10.0)
    assert first == second
    assert len(store.list_media()) == 1
    store.close()
```

- [ ] **Step 4: Убедиться, что тест падает**

Run: `.venv/bin/pytest tests/test_store.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'reelindex.store'`

- [ ] **Step 5: Написать `config.py`**

```python
# src/reelindex/config.py
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    # proxy
    proxy_height: int = 720
    proxy_crf: int = 23
    proxy_preset: str = "veryfast"
    audio_sample_rate: int = 16000
    # расхождение заявленной и фактической длительности, выше которого файл помечается
    duration_mismatch_tolerance: float = 0.02

    # frame sampling
    sample_fps: float = 1.0
    metric_frame_size: tuple[int, int] = (320, 180)

    # embeddings
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    embedding_dim: int = 512

    # speech
    # доля речи в дорожке, ниже которой файл считается неречевым и ASR пропускается
    speech_coverage_threshold: float = 0.05
    asr_model_filename: str = "ggml-small.bin"
    asr_language: str = "ru"

    # search
    # верные попадания в замере дали 0.30-0.32, отсутствующие понятия 0.17-0.24
    similarity_threshold: float = 0.25
    # число лучших кадров плана, по которым усредняется его оценка
    shot_top_frames: int = 3
    # выше этой близости планы считаются дублями и схлопываются
    duplicate_threshold: float = 0.95

    # assembly
    target_width: int = 1080
    target_height: int = 1920
    target_fps: int = 30
    clip_seconds: float = 3.0
```

- [ ] **Step 6: Написать `store.py`**

```python
# src/reelindex/store.py
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS media (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    sha1 TEXT NOT NULL,
    duration_probed_s REAL NOT NULL,
    duration_decoded_s REAL,
    codec TEXT, w INTEGER, h INTEGER, fps REAL,
    created_at TEXT, gps_lat REAL, gps_lon REAL,
    proxy_path TEXT, audio_path TEXT,
    has_speech INTEGER,
    flags TEXT
);
CREATE TABLE IF NOT EXISTS shots (
    id INTEGER PRIMARY KEY,
    media_id INTEGER NOT NULL REFERENCES media(id),
    start_s REAL NOT NULL, end_s REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY,
    media_id INTEGER NOT NULL REFERENCES media(id),
    shot_id INTEGER REFERENCES shots(id),
    t_s REAL NOT NULL,
    blur REAL, brightness REAL, contrast REAL, clipped REAL, motion REAL,
    emb_idx INTEGER
);
CREATE TABLE IF NOT EXISTS speech (
    id INTEGER PRIMARY KEY,
    media_id INTEGER NOT NULL REFERENCES media(id),
    start_s REAL NOT NULL, end_s REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS transcript (
    id INTEGER PRIMARY KEY,
    media_id INTEGER NOT NULL REFERENCES media(id),
    start_s REAL NOT NULL, end_s REAL NOT NULL,
    text TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS transcript_fts
    USING fts5(text, content='transcript', content_rowid='id');
CREATE TABLE IF NOT EXISTS jobs (
    media_id INTEGER NOT NULL REFERENCES media(id),
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (media_id, stage)
);
CREATE INDEX IF NOT EXISTS idx_frames_media ON frames(media_id);
CREATE INDEX IF NOT EXISTS idx_frames_shot ON frames(shot_id);
CREATE INDEX IF NOT EXISTS idx_shots_media ON shots(media_id);
"""


class Store:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    @classmethod
    def connect(cls, path: str | Path) -> "Store":
        conn = sqlite3.connect(str(path))
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA)
        conn.commit()
        return cls(conn)

    def add_media(self, **fields) -> int:
        cols = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        cur = self.conn.execute(
            f"INSERT OR IGNORE INTO media ({cols}) VALUES ({marks})",
            tuple(fields.values()),
        )
        self.conn.commit()
        if cur.lastrowid and cur.rowcount:
            return cur.lastrowid
        row = self.conn.execute(
            "SELECT id FROM media WHERE path = ?", (fields["path"],)
        ).fetchone()
        return row["id"]

    def get_media(self, media_id: int) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM media WHERE id = ?", (media_id,)
        ).fetchone()
        return dict(row) if row else None

    def list_media(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM media ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def update_media(self, media_id: int, **fields) -> None:
        sets = ", ".join(f"{k} = ?" for k in fields)
        self.conn.execute(
            f"UPDATE media SET {sets} WHERE id = ?",
            (*fields.values(), media_id),
        )
        self.conn.commit()

    def set_job(self, media_id: int, stage: str, status: str,
                error: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO jobs (media_id, stage, status, error) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(media_id, stage) DO UPDATE SET "
            "status = excluded.status, error = excluded.error, "
            "updated_at = CURRENT_TIMESTAMP",
            (media_id, stage, status, error),
        )
        self.conn.commit()

    def job_status(self, media_id: int, stage: str) -> str | None:
        row = self.conn.execute(
            "SELECT status FROM jobs WHERE media_id = ? AND stage = ?",
            (media_id, stage),
        ).fetchone()
        return row["status"] if row else None

    def close(self) -> None:
        self.conn.close()
```

- [ ] **Step 7: Убедиться, что тесты проходят**

Run: `.venv/bin/pytest tests/test_store.py -v`
Expected: PASS, 3 passed

- [ ] **Step 8: Коммит**

```bash
git add pyproject.toml src/reelindex/__init__.py src/reelindex/config.py src/reelindex/store.py tests/test_store.py
git commit -m "feat: схема SQLite, конфиг порогов и хранилище"
```

---

### Task 2: Чтение метаданных через ffprobe

**Files:**
- Create: `src/reelindex/probe.py`
- Test: `tests/test_probe.py`
- Test: `tests/conftest.py`

**Interfaces:**
- Consumes: ничего.
- Produces: `probe(path: str | Path) -> MediaInfo`, где `MediaInfo` — dataclass с полями `duration_s: float`, `codec: str`, `width: int`, `height: int`, `fps: float`, `created_at: str | None`, `gps_lat: float | None`, `gps_lon: float | None`, `has_audio: bool`. Также `parse_iso6709(value: str) -> tuple[float, float] | None`.

- [ ] **Step 1: Написать фикстуру генерации тестового видео**

```python
# tests/conftest.py
import subprocess
import pytest


def _run(args: list[str]) -> None:
    subprocess.run(args, check=True, capture_output=True)


@pytest.fixture(scope="session")
def tiny_video(tmp_path_factory):
    """3 секунды 320x240@10fps со сменой сцены на 1.5с и тоном 440 Гц."""
    d = tmp_path_factory.mktemp("fixtures")
    part_a, part_b, out = d / "a.mp4", d / "b.mp4", d / "tiny.mp4"
    for path, src in ((part_a, "testsrc2"), (part_b, "smptebars")):
        _run(["ffmpeg", "-v", "error", "-y",
              "-f", "lavfi", "-i", f"{src}=size=320x240:rate=10:duration=1.5",
              "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5",
              "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
              "-shortest", str(path)])
    listing = d / "list.txt"
    listing.write_text(f"file '{part_a}'\nfile '{part_b}'\n")
    _run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
          "-i", str(listing), "-c", "copy", str(out)])
    return out
```

- [ ] **Step 2: Написать падающий тест**

```python
# tests/test_probe.py
from reelindex.probe import probe, parse_iso6709


def test_probe_reads_stream_properties(tiny_video):
    info = probe(tiny_video)
    assert info.width == 320
    assert info.height == 240
    assert info.codec == "h264"
    assert abs(info.fps - 10.0) < 0.1
    assert 2.5 < info.duration_s < 3.5
    assert info.has_audio is True


def test_probe_tolerates_missing_optional_tags(tiny_video):
    info = probe(tiny_video)
    assert info.created_at is None or isinstance(info.created_at, str)
    assert info.gps_lat is None


def test_parse_iso6709_apple_quicktime_format():
    assert parse_iso6709("+55.7558+037.6173/") == (55.7558, 37.6173)
    assert parse_iso6709("-33.8688+151.2093+010.000/") == (-33.8688, 151.2093)
    assert parse_iso6709("garbage") is None
    assert parse_iso6709("") is None
```

- [ ] **Step 3: Убедиться, что тест падает**

Run: `.venv/bin/pytest tests/test_probe.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'reelindex.probe'`

- [ ] **Step 4: Реализовать `probe.py`**

```python
# src/reelindex/probe.py
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

ISO6709 = re.compile(r"^([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class MediaInfo:
    duration_s: float
    codec: str
    width: int
    height: int
    fps: float
    created_at: str | None
    gps_lat: float | None
    gps_lon: float | None
    has_audio: bool


def parse_iso6709(value: str) -> tuple[float, float] | None:
    """Разобрать строку локации QuickTime вида '+55.7558+037.6173/'."""
    if not value:
        return None
    m = ISO6709.match(value.strip())
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


def _fraction(value: str) -> float:
    num, _, den = value.partition("/")
    try:
        d = float(den) if den else 1.0
        return float(num) / d if d else 0.0
    except ValueError:
        return 0.0


def probe(path: str | Path) -> MediaInfo:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    data = json.loads(out)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError(f"no video stream in {path}")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    fmt_tags = {k.lower(): v for k, v in data.get("format", {}).get("tags", {}).items()}
    stream_tags = {k.lower(): v for k, v in video.get("tags", {}).items()}
    tags = {**fmt_tags, **stream_tags}

    gps = None
    for key in ("com.apple.quicktime.location.iso6709", "location", "location-eng"):
        if key in tags:
            gps = parse_iso6709(tags[key])
            if gps:
                break

    return MediaInfo(
        duration_s=float(data.get("format", {}).get("duration", 0.0)),
        codec=video.get("codec_name", "unknown"),
        width=int(video.get("width", 0)),
        height=int(video.get("height", 0)),
        fps=_fraction(video.get("r_frame_rate", "0/1")),
        created_at=tags.get("creation_time"),
        gps_lat=gps[0] if gps else None,
        gps_lon=gps[1] if gps else None,
        has_audio=has_audio,
    )
```

- [ ] **Step 5: Убедиться, что тесты проходят**

Run: `.venv/bin/pytest tests/test_probe.py -v`
Expected: PASS, 3 passed

- [ ] **Step 6: Коммит**

```bash
git add src/reelindex/probe.py tests/test_probe.py tests/conftest.py
git commit -m "feat: чтение метаданных через ffprobe, включая GPS и дату съёмки"
```

---

### Task 3: Обход папки и наполнение таблицы media

**Files:**
- Create: `src/reelindex/ingest.py`
- Test: `tests/test_ingest.py`

**Interfaces:**
- Consumes: `probe.probe`, `store.Store`.
- Produces: `ingest_folder(store: Store, folder: str | Path) -> list[int]` — возвращает id всех медиа в базе после обхода. Также `sha1_of(path, chunk_size=1 << 20) -> str` (хэш первых и последних 8 МБ плюс размер — полный хэш гигабайтных файлов слишком дорог).

- [ ] **Step 1: Написать падающий тест**

```python
# tests/test_ingest.py
import shutil
from reelindex.ingest import ingest_folder, sha1_of
from reelindex.store import Store


def test_ingest_folder_adds_media(tmp_path, tiny_video):
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    shutil.copy(tiny_video, src / "two.mp4")
    (src / "notes.txt").write_text("ignore me")

    store = Store.connect(tmp_path / "index.db")
    ids = ingest_folder(store, src)

    assert len(ids) == 2
    rows = store.list_media()
    assert {r["path"].split("/")[-1] for r in rows} == {"one.mp4", "two.mp4"}
    assert all(r["duration_probed_s"] > 0 for r in rows)
    assert all(r["codec"] == "h264" for r in rows)
    store.close()


def test_ingest_folder_is_idempotent(tmp_path, tiny_video):
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    store = Store.connect(tmp_path / "index.db")
    first = ingest_folder(store, src)
    second = ingest_folder(store, src)
    assert first == second
    assert len(store.list_media()) == 1
    store.close()


def test_sha1_is_stable_and_differs_by_content(tmp_path):
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"hello" * 100)
    b.write_bytes(b"world" * 100)
    assert sha1_of(a) == sha1_of(a)
    assert sha1_of(a) != sha1_of(b)
```

- [ ] **Step 2: Убедиться, что тест падает**

Run: `.venv/bin/pytest tests/test_ingest.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'reelindex.ingest'`

- [ ] **Step 3: Реализовать `ingest.py`**

```python
# src/reelindex/ingest.py
import hashlib
from pathlib import Path

from .probe import probe
from .store import Store

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mts", ".mpg"}
_SAMPLE = 8 << 20  # 8 МБ с головы и с хвоста


def sha1_of(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Хэш по краям файла плюс размер. Полный хэш гигабайтных файлов слишком дорог."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with p.open("rb") as f:
        h.update(f.read(_SAMPLE))
        if size > 2 * _SAMPLE:
            f.seek(-_SAMPLE, 2)
            h.update(f.read(_SAMPLE))
    return h.hexdigest()


def ingest_folder(store: Store, folder: str | Path) -> list[int]:
    ids: list[int] = []
    for path in sorted(Path(folder).rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        try:
            info = probe(path)
        except Exception:
            continue
        media_id = store.add_media(
            path=str(path.resolve()),
            sha1=sha1_of(path),
            duration_probed_s=info.duration_s,
            codec=info.codec,
            w=info.width,
            h=info.height,
            fps=info.fps,
            created_at=info.created_at,
            gps_lat=info.gps_lat,
            gps_lon=info.gps_lon,
        )
        ids.append(media_id)
        store.set_job(media_id, "ingest", "done")
    return ids
```

- [ ] **Step 4: Убедиться, что тесты проходят**

Run: `.venv/bin/pytest tests/test_ingest.py -v`
Expected: PASS, 3 passed

- [ ] **Step 5: Коммит**

```bash
git add src/reelindex/ingest.py tests/test_ingest.py
git commit -m "feat: обход папки и наполнение таблицы media"
```

---

### Task 4: Прокси-транскод и сверка длительности

**Files:**
- Create: `src/reelindex/proxy.py`
- Test: `tests/test_proxy.py`

**Interfaces:**
- Consumes: `config.Config`, `store.Store`, `probe.probe`.
- Produces: `make_proxy(store, media_id, workdir, cfg) -> tuple[Path, Path]` — возвращает `(proxy_path, audio_path)`, пишет их в `media`, а также `duration_decoded_s` и, при расхождении, `flags`. Также `decoded_duration(path) -> float`.

- [ ] **Step 1: Написать падающий тест**

```python
# tests/test_proxy.py
import shutil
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
```

- [ ] **Step 2: Убедиться, что тест падает**

Run: `.venv/bin/pytest tests/test_proxy.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'reelindex.proxy'`

- [ ] **Step 3: Реализовать `proxy.py`**

```python
# src/reelindex/proxy.py
import json
import subprocess
from pathlib import Path

from .config import Config
from .store import Store


def decoded_duration(path: str | Path) -> float:
    """Сколько секунд реально декодируется, а не заявлено в контейнере."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "packet=pts_time", "-of", "json", str(path)],
        capture_output=True, text=True,
    ).stdout
    try:
        packets = json.loads(out).get("packets", [])
        times = [float(p["pts_time"]) for p in packets if p.get("pts_time") is not None]
        return max(times) if times else 0.0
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

    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", source,
         "-vf", f"scale=-2:'min({cfg.proxy_height},ih)'",
         "-c:v", "libx264", "-preset", cfg.proxy_preset, "-crf", str(cfg.proxy_crf),
         "-pix_fmt", "yuv420p", "-an", str(proxy)],
        check=True, capture_output=True,
    )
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
```

- [ ] **Step 4: Убедиться, что тесты проходят**

Run: `.venv/bin/pytest tests/test_proxy.py -v`
Expected: PASS, 4 passed

- [ ] **Step 5: Коммит**

```bash
git add src/reelindex/proxy.py tests/test_proxy.py
git commit -m "feat: прокси-транскод в 720p H.264 и сверка заявленной длительности с фактической"
```

---

### Task 5: Единый проход по кадрам

**Files:**
- Create: `src/reelindex/frames.py`
- Test: `tests/test_frames.py`

**Interfaces:**
- Consumes: `config.Config`.
- Produces: `iter_frames(path, sample_fps) -> Iterator[SampledFrame]`, где `SampledFrame` — dataclass с полями `t_s: float` и `bgr: numpy.ndarray`. Это единственное место в проекте, где открывается видеопоток для покадрового чтения.

- [ ] **Step 1: Написать падающий тест**

```python
# tests/test_frames.py
import numpy as np
from reelindex.frames import iter_frames


def test_sampling_rate_controls_frame_count(tiny_video):
    at_one = list(iter_frames(tiny_video, sample_fps=1.0))
    at_five = list(iter_frames(tiny_video, sample_fps=5.0))
    assert 2 <= len(at_one) <= 4          # ~3 секунды
    assert len(at_five) > len(at_one)


def test_frames_carry_increasing_timestamps_and_pixels(tiny_video):
    frames = list(iter_frames(tiny_video, sample_fps=2.0))
    assert frames, "хотя бы один кадр"
    times = [f.t_s for f in frames]
    assert times == sorted(times)
    assert times[0] < 1.0
    first = frames[0]
    assert isinstance(first.bgr, np.ndarray)
    assert first.bgr.shape == (240, 320, 3)


def test_missing_file_yields_nothing(tmp_path):
    assert list(iter_frames(tmp_path / "nope.mp4", sample_fps=1.0)) == []
```

- [ ] **Step 2: Убедиться, что тест падает**

Run: `.venv/bin/pytest tests/test_frames.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'reelindex.frames'`

- [ ] **Step 3: Реализовать `frames.py`**

```python
# src/reelindex/frames.py
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class SampledFrame:
    t_s: float
    bgr: np.ndarray


def iter_frames(path: str | Path, sample_fps: float) -> Iterator[SampledFrame]:
    """Один проход декодирования. Кадры отдаются лениво, в память не собираются.

    Используется grab() без retrieve() для пропускаемых кадров — распаковка
    пикселей происходит только для тех, что реально нужны.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(src_fps / sample_fps)))
        idx = 0
        while True:
            if not cap.grab():
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield SampledFrame(t_s=idx / src_fps, bgr=frame)
            idx += 1
    finally:
        cap.release()
```

- [ ] **Step 4: Убедиться, что тесты проходят**

Run: `.venv/bin/pytest tests/test_frames.py -v`
Expected: PASS, 3 passed

- [ ] **Step 5: Коммит**

```bash
git add src/reelindex/frames.py tests/test_frames.py
git commit -m "feat: единый ленивый проход по кадрам как общий примитив"
```

---

### Task 6: Метрики технического качества

**Files:**
- Create: `src/reelindex/quality.py`
- Test: `tests/test_quality.py`

**Interfaces:**
- Consumes: `frames.SampledFrame`, `config.Config`.
- Produces: `FrameMetrics` (dataclass: `blur`, `brightness`, `contrast`, `clipped`, `motion` — все `float`) и `measure(bgr, prev_gray, size) -> tuple[FrameMetrics, numpy.ndarray]`, возвращающая метрики и уменьшенный серый кадр для следующего вызова.

- [ ] **Step 1: Написать падающий тест**

```python
# tests/test_quality.py
import cv2
import numpy as np
from reelindex.quality import measure


def _sharp_frame():
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    img[:, ::8] = 255           # частые вертикальные полосы = много высоких частот
    return img


def test_blur_metric_ranks_sharp_above_blurred():
    sharp = _sharp_frame()
    blurred = cv2.GaussianBlur(sharp, (21, 21), 0)
    sharp_m, _ = measure(sharp, None, (320, 180))
    blurred_m, _ = measure(blurred, None, (320, 180))
    assert sharp_m.blur > blurred_m.blur * 3


def test_brightness_tracks_pixel_level():
    dark = np.full((240, 320, 3), 10, dtype=np.uint8)
    bright = np.full((240, 320, 3), 200, dtype=np.uint8)
    assert measure(dark, None, (320, 180))[0].brightness < 20
    assert measure(bright, None, (320, 180))[0].brightness > 180


def test_clipped_detects_blown_highlights():
    blown = np.full((240, 320, 3), 255, dtype=np.uint8)
    metrics, _ = measure(blown, None, (320, 180))
    assert metrics.clipped > 0.99


def test_motion_is_zero_for_identical_frames_and_high_for_different():
    a = _sharp_frame()
    b = np.zeros((240, 320, 3), dtype=np.uint8)
    _, prev = measure(a, None, (320, 180))
    same, prev2 = measure(a, prev, (320, 180))
    changed, _ = measure(b, prev2, (320, 180))
    assert same.motion == 0.0
    assert changed.motion > 10.0


def test_first_frame_reports_zero_motion():
    metrics, prev = measure(_sharp_frame(), None, (320, 180))
    assert metrics.motion == 0.0
    assert prev is not None
```

- [ ] **Step 2: Убедиться, что тест падает**

Run: `.venv/bin/pytest tests/test_quality.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'reelindex.quality'`

- [ ] **Step 3: Реализовать `quality.py`**

```python
# src/reelindex/quality.py
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FrameMetrics:
    blur: float
    brightness: float
    contrast: float
    clipped: float
    motion: float


def measure(bgr: np.ndarray, prev_gray: np.ndarray | None,
            size: tuple[int, int]) -> tuple[FrameMetrics, np.ndarray]:
    """Метрики одного кадра. Возвращает также уменьшенный серый кадр для следующего вызова.

    Всё считается на уменьшенной копии: разрешение почти не влияет на
    информативность этих метрик, а стоимость падает на порядок.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, size)
    metrics = FrameMetrics(
        blur=float(cv2.Laplacian(small, cv2.CV_64F).var()),
        brightness=float(small.mean()),
        contrast=float(small.std()),
        clipped=float(((small < 8) | (small > 247)).mean()),
        motion=(0.0 if prev_gray is None
                else float(np.abs(small.astype(np.int16) - prev_gray).mean())),
    )
    return metrics, small.astype(np.int16)
```

- [ ] **Step 4: Убедиться, что тесты проходят**

Run: `.venv/bin/pytest tests/test_quality.py -v`
Expected: PASS, 5 passed

- [ ] **Step 5: Коммит**

```bash
git add src/reelindex/quality.py tests/test_quality.py
git commit -m "feat: метрики резкости, экспозиции и движения по кадру"
```

---

### Task 7: Нарезка на планы

**Files:**
- Create: `src/reelindex/shots.py`
- Test: `tests/test_shots.py`

**Interfaces:**
- Consumes: `store.Store`.
- Produces: `detect_shots(path) -> list[tuple[float, float]]` и `store_shots(store, media_id, path) -> list[int]` (id записанных планов).

- [ ] **Step 1: Написать падающий тест**

```python
# tests/test_shots.py
import shutil
from reelindex.ingest import ingest_folder
from reelindex.shots import detect_shots, store_shots
from reelindex.store import Store


def test_detect_shots_finds_the_scene_change(tiny_video):
    shots = detect_shots(tiny_video)
    assert len(shots) >= 2, "фикстура склеена из двух разных источников"
    starts = [s for s, _ in shots]
    assert starts == sorted(starts)
    assert starts[0] == 0.0
    for start, end in shots:
        assert end > start


def test_store_shots_writes_rows(tmp_path, tiny_video):
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)

    shot_ids = store_shots(store, media_id, src / "one.mp4")

    assert len(shot_ids) >= 2
    rows = store.conn.execute(
        "SELECT start_s, end_s FROM shots WHERE media_id = ? ORDER BY start_s",
        (media_id,),
    ).fetchall()
    assert len(rows) == len(shot_ids)
    assert store.job_status(media_id, "shots") == "done"
    store.close()
```

- [ ] **Step 2: Убедиться, что тест падает**

Run: `.venv/bin/pytest tests/test_shots.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'reelindex.shots'`

- [ ] **Step 3: Реализовать `shots.py`**

```python
# src/reelindex/shots.py
from pathlib import Path

from scenedetect import ContentDetector, detect

from .store import Store


def detect_shots(path: str | Path) -> list[tuple[float, float]]:
    """Границы планов в секундах. Пустой список означает отсутствие склеек."""
    scenes = detect(str(path), ContentDetector())
    # .seconds, не get_seconds() — последний объявлен устаревшим в 0.7.1
    return [(start.seconds, end.seconds) for start, end in scenes]


def store_shots(store: Store, media_id: int, path: str | Path) -> list[int]:
    shots = detect_shots(path)
    if not shots:
        row = store.get_media(media_id)
        duration = row["duration_decoded_s"] or row["duration_probed_s"]
        shots = [(0.0, float(duration))]
    ids = []
    for start, end in shots:
        cur = store.conn.execute(
            "INSERT INTO shots (media_id, start_s, end_s) VALUES (?, ?, ?)",
            (media_id, start, end),
        )
        ids.append(cur.lastrowid)
    store.conn.commit()
    store.set_job(media_id, "shots", "done")
    return ids
```

- [ ] **Step 4: Убедиться, что тесты проходят**

Run: `.venv/bin/pytest tests/test_shots.py -v`
Expected: PASS, 2 passed

- [ ] **Step 5: Коммит**

```bash
git add src/reelindex/shots.py tests/test_shots.py
git commit -m "feat: нарезка на планы через PySceneDetect"
```

---

### Task 8: Хранилище эмбеддингов и CLIP

**Files:**
- Create: `src/reelindex/embstore.py`
- Create: `src/reelindex/embed.py`
- Test: `tests/test_embstore.py`
- Test: `tests/test_embed.py`

**Interfaces:**
- Consumes: `config.Config`.
- Produces:
  - `EmbeddingStore.open(path, dim) -> EmbeddingStore` с методами `append(matrix: np.ndarray) -> list[int]`, `all() -> np.ndarray`, `get(indices) -> np.ndarray`, `__len__`.
  - `Embedder.load(cfg, device) -> Embedder` с методами `encode_images(list[np.ndarray]) -> np.ndarray` (принимает BGR-кадры, возвращает нормированные float32 (N, 512)) и `encode_text(list[str]) -> np.ndarray`.
  - `pick_device() -> str` — `"mps"`, если доступно, иначе `"cpu"`.

- [ ] **Step 1: Написать падающий тест для хранилища**

```python
# tests/test_embstore.py
import numpy as np
import pytest
from reelindex.embstore import EmbeddingStore


def test_append_returns_sequential_indices(tmp_path):
    st = EmbeddingStore.open(tmp_path / "emb.npy", dim=4)
    first = st.append(np.ones((2, 4), dtype=np.float32))
    second = st.append(np.zeros((3, 4), dtype=np.float32))
    assert first == [0, 1]
    assert second == [2, 3, 4]
    assert len(st) == 5


def test_values_survive_reopen(tmp_path):
    path = tmp_path / "emb.npy"
    st = EmbeddingStore.open(path, dim=4)
    st.append(np.array([[1, 2, 3, 4]], dtype=np.float32))
    del st

    reopened = EmbeddingStore.open(path, dim=4)
    assert len(reopened) == 1
    np.testing.assert_allclose(reopened.all()[0], [1, 2, 3, 4])


def test_get_selects_rows(tmp_path):
    st = EmbeddingStore.open(tmp_path / "emb.npy", dim=2)
    st.append(np.array([[0, 0], [1, 1], [2, 2]], dtype=np.float32))
    np.testing.assert_allclose(st.get([2, 0]), [[2, 2], [0, 0]])


def test_wrong_dim_is_rejected(tmp_path):
    st = EmbeddingStore.open(tmp_path / "emb.npy", dim=4)
    with pytest.raises(ValueError):
        st.append(np.ones((1, 8), dtype=np.float32))
```

- [ ] **Step 2: Убедиться, что тест падает**

Run: `.venv/bin/pytest tests/test_embstore.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'reelindex.embstore'`

- [ ] **Step 3: Реализовать `embstore.py`**

```python
# src/reelindex/embstore.py
from pathlib import Path

import numpy as np


class EmbeddingStore:
    """Append-only матрица эмбеддингов на диске.

    Хранится сырым .npy без pickle, читается через memmap: сто тысяч
    векторов по 512 float32 это около 200 МБ, поднимать их целиком незачем.
    """

    def __init__(self, path: Path, dim: int):
        self.path = path
        self.dim = dim

    @classmethod
    def open(cls, path: str | Path, dim: int) -> "EmbeddingStore":
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            np.save(p, np.empty((0, dim), dtype=np.float32))
        return cls(p, dim)

    def __len__(self) -> int:
        return int(np.load(self.path, mmap_mode="r").shape[0])

    def append(self, matrix: np.ndarray) -> list[int]:
        if matrix.ndim != 2 or matrix.shape[1] != self.dim:
            raise ValueError(f"expected (n, {self.dim}), got {matrix.shape}")
        current = np.load(self.path)
        start = current.shape[0]
        combined = np.concatenate([current, matrix.astype(np.float32)], axis=0)
        np.save(self.path, combined)
        return list(range(start, start + matrix.shape[0]))

    def all(self) -> np.ndarray:
        return np.load(self.path, mmap_mode="r")

    def get(self, indices) -> np.ndarray:
        return np.asarray(self.all()[list(indices)])
```

- [ ] **Step 4: Убедиться, что тесты хранилища проходят**

Run: `.venv/bin/pytest tests/test_embstore.py -v`
Expected: PASS, 4 passed

- [ ] **Step 5: Написать падающий тест для CLIP**

```python
# tests/test_embed.py
import numpy as np
import pytest
from reelindex.config import Config
from reelindex.embed import Embedder, pick_device

pytestmark = pytest.mark.slow


def test_image_embeddings_are_normalised():
    emb = Embedder.load(Config(), pick_device())
    frames = [np.full((240, 320, 3), 128, dtype=np.uint8)] * 2
    vectors = emb.encode_images(frames)
    assert vectors.shape == (2, Config().embedding_dim)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)


def test_text_embeddings_place_related_words_closer():
    emb = Embedder.load(Config(), pick_device())
    vectors = emb.encode_text(["a photo of a dog", "a photo of a puppy",
                               "a diagram of a car engine"])
    dog_puppy = float(vectors[0] @ vectors[1])
    dog_engine = float(vectors[0] @ vectors[2])
    assert dog_puppy > dog_engine


def test_pick_device_returns_supported_backend():
    assert pick_device() in {"mps", "cpu", "cuda"}
```

- [ ] **Step 6: Зарегистрировать маркер `slow`**

Добавить в `pyproject.toml`, в секцию `[tool.pytest.ini_options]`:

```toml
markers = ["slow: требует загрузки весов модели"]
```

- [ ] **Step 7: Убедиться, что тест падает**

Run: `.venv/bin/pytest tests/test_embed.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'reelindex.embed'`

- [ ] **Step 8: Реализовать `embed.py`**

```python
# src/reelindex/embed.py
import cv2
import numpy as np
import open_clip
import torch
from PIL import Image

from .config import Config


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Embedder:
    """CLIP поверх кадров и текста. Веса грузятся один раз и переиспользуются."""

    def __init__(self, model, preprocess, tokenizer, device: str):
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.device = device

    @classmethod
    def load(cls, cfg: Config, device: str) -> "Embedder":
        model, _, preprocess = open_clip.create_model_and_transforms(
            cfg.clip_model, pretrained=cfg.clip_pretrained, device=device
        )
        model.eval()
        return cls(model, preprocess, open_clip.get_tokenizer(cfg.clip_model), device)

    def _finish(self, tensor: torch.Tensor) -> np.ndarray:
        tensor = tensor / tensor.norm(dim=-1, keepdim=True)
        return tensor.detach().float().cpu().numpy().astype(np.float32)

    def encode_images(self, bgr_frames: list[np.ndarray]) -> np.ndarray:
        if not bgr_frames:
            return np.empty((0, 512), dtype=np.float32)
        tensors = [
            self.preprocess(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
            for f in bgr_frames
        ]
        batch = torch.stack(tensors).to(self.device)
        with torch.no_grad():
            return self._finish(self.model.encode_image(batch))

    def encode_text(self, queries: list[str]) -> np.ndarray:
        tokens = self.tokenizer(queries).to(self.device)
        with torch.no_grad():
            return self._finish(self.model.encode_text(tokens))
```

- [ ] **Step 9: Убедиться, что тесты проходят**

Run: `.venv/bin/pytest tests/test_embed.py -v`
Expected: PASS, 3 passed. Первый запуск скачивает около 600 МБ весов и занимает несколько минут.

- [ ] **Step 10: Коммит**

```bash
git add src/reelindex/embstore.py src/reelindex/embed.py tests/test_embstore.py tests/test_embed.py pyproject.toml
git commit -m "feat: хранилище эмбеддингов на memmap и обёртка над CLIP"
```

---

### Task 9: Разметка речи

**Files:**
- Create: `src/reelindex/speech.py`
- Test: `tests/test_speech.py`

**Interfaces:**
- Consumes: `config.Config`, `store.Store`.
- Produces: `detect_speech(wav_path) -> list[tuple[float, float]]`, `speech_coverage(segments, duration_s) -> float`, `store_speech(store, media_id, wav_path, cfg) -> bool` (возвращает значение `has_speech`).

- [ ] **Step 1: Написать падающий тест**

```python
# tests/test_speech.py
import subprocess
import pytest
from reelindex.speech import detect_speech, speech_coverage

pytestmark = pytest.mark.slow


def _wav(path, filter_spec, seconds=4):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
         f"{filter_spec}:duration={seconds}",
         "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(path)],
        check=True, capture_output=True,
    )
    return path


def test_silence_yields_no_speech(tmp_path):
    wav = _wav(tmp_path / "silence.wav", "anullsrc=r=16000:cl=mono")
    assert detect_speech(wav) == []


def test_tone_is_not_mistaken_for_speech(tmp_path):
    """Чистый тон — не речь. Это тот случай, на котором whisper галлюцинирует."""
    wav = _wav(tmp_path / "tone.wav", "sine=frequency=440")
    assert speech_coverage(detect_speech(wav), 4.0) < 0.05


def test_coverage_arithmetic():
    assert speech_coverage([(0.0, 2.0), (4.0, 5.0)], 10.0) == pytest.approx(0.3)
    assert speech_coverage([], 10.0) == 0.0
    assert speech_coverage([(0.0, 1.0)], 0.0) == 0.0
```

- [ ] **Step 2: Убедиться, что тест падает**

Run: `.venv/bin/pytest tests/test_speech.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'reelindex.speech'`

- [ ] **Step 3: Реализовать `speech.py`**

```python
# src/reelindex/speech.py
from functools import lru_cache
from pathlib import Path

import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from .config import Config
from .store import Store


@lru_cache(maxsize=1)
def _model():
    return load_silero_vad()


def detect_speech(wav_path: str | Path) -> list[tuple[float, float]]:
    """Речевые участки в секундах.

    Аудио читается через soundfile, а не silero_vad.read_audio: последняя
    в torchaudio 2.11 требует torchcodec, которого в проекте нет.
    """
    path = Path(wav_path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    data, sample_rate = sf.read(str(path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    stamps = get_speech_timestamps(
        torch.from_numpy(data), _model(),
        sampling_rate=sample_rate, return_seconds=True,
    )
    return [(float(s["start"]), float(s["end"])) for s in stamps]


def speech_coverage(segments: list[tuple[float, float]], duration_s: float) -> float:
    if duration_s <= 0:
        return 0.0
    return sum(end - start for start, end in segments) / duration_s


def store_speech(store: Store, media_id: int, wav_path: str | Path,
                 cfg: Config) -> bool:
    row = store.get_media(media_id)
    duration = row["duration_decoded_s"] or row["duration_probed_s"] or 0.0
    segments = detect_speech(wav_path)
    for start, end in segments:
        store.conn.execute(
            "INSERT INTO speech (media_id, start_s, end_s) VALUES (?, ?, ?)",
            (media_id, start, end),
        )
    has_speech = speech_coverage(segments, duration) >= cfg.speech_coverage_threshold
    store.conn.commit()
    store.update_media(media_id, has_speech=int(has_speech))
    store.set_job(media_id, "speech", "done")
    return has_speech
```

- [ ] **Step 4: Убедиться, что тесты проходят**

Run: `.venv/bin/pytest tests/test_speech.py -v`
Expected: PASS, 3 passed

- [ ] **Step 5: Коммит**

```bash
git add src/reelindex/speech.py tests/test_speech.py
git commit -m "feat: разметка речи через Silero VAD как фильтр перед ASR"
```

---

### Task 10: Расшифровка через whisper.cpp

**Files:**
- Create: `src/reelindex/asr.py`
- Test: `tests/test_asr.py`

**Interfaces:**
- Consumes: `config.Config`, `store.Store`.
- Produces: `parse_whisper_json(payload: dict) -> list[tuple[float, float, str]]`, `transcribe(wav_path, model_path, language) -> list[tuple[float, float, str]]`, `store_transcript(store, media_id, wav_path, model_path, cfg) -> int` (число записанных сегментов; 0, если `has_speech` ложно).

- [ ] **Step 1: Написать падающий тест**

```python
# tests/test_asr.py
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
```

- [ ] **Step 2: Убедиться, что тест падает**

Run: `.venv/bin/pytest tests/test_asr.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'reelindex.asr'`

- [ ] **Step 3: Реализовать `asr.py`**

```python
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
```

- [ ] **Step 4: Убедиться, что тесты проходят**

Run: `.venv/bin/pytest tests/test_asr.py -v`
Expected: PASS, 3 passed

- [ ] **Step 5: Коммит**

```bash
git add src/reelindex/asr.py tests/test_asr.py
git commit -m "feat: расшифровка через whisper.cpp с пропуском неречевых файлов"
```

---

### Task 11: Оркестрация конвейера

**Files:**
- Create: `src/reelindex/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: всё из задач 2–10.
- Produces: `index_media(store, media_id, workdir, emb_store, embedder, cfg, model_path) -> None` и `index_folder(store, folder, workdir, cfg, model_path) -> None`. Этап пропускается, если `store.job_status(media_id, stage) == "done"`. Ошибка одного файла пишется в `jobs` и не прерывает обход.

- [ ] **Step 1: Написать падающий тест**

```python
# tests/test_pipeline.py
import shutil
import pytest
from reelindex.config import Config
from reelindex.embed import Embedder, pick_device
from reelindex.embstore import EmbeddingStore
from reelindex.pipeline import index_media
from reelindex.ingest import ingest_folder
from reelindex.store import Store

pytestmark = pytest.mark.slow


@pytest.fixture
def indexed(tmp_path, tiny_video):
    src = tmp_path / "clips"
    src.mkdir()
    shutil.copy(tiny_video, src / "one.mp4")
    cfg = Config()
    store = Store.connect(tmp_path / "index.db")
    (media_id,) = ingest_folder(store, src)
    emb = EmbeddingStore.open(tmp_path / "emb.npy", cfg.embedding_dim)
    embedder = Embedder.load(cfg, pick_device())
    index_media(store, media_id, tmp_path / "work", emb, embedder, cfg,
                model_path=tmp_path / "no-model.bin")
    return store, media_id, emb, tmp_path, cfg, embedder


def test_pipeline_populates_every_table(indexed):
    store, media_id, emb, *_ = indexed
    counts = {
        table: store.conn.execute(
            f"SELECT COUNT(*) c FROM {table} WHERE media_id = ?", (media_id,)
        ).fetchone()["c"]
        for table in ("shots", "frames")
    }
    assert counts["shots"] >= 2
    assert counts["frames"] >= 2
    assert len(emb) == counts["frames"]


def test_every_frame_links_to_shot_and_embedding(indexed):
    store, media_id, *_ = indexed
    rows = store.conn.execute(
        "SELECT shot_id, emb_idx, blur FROM frames WHERE media_id = ?", (media_id,)
    ).fetchall()
    assert rows
    assert all(r["shot_id"] is not None for r in rows)
    assert all(r["emb_idx"] is not None for r in rows)
    assert all(r["blur"] is not None for r in rows)


def test_rerun_is_a_noop(indexed):
    store, media_id, emb, tmp_path, cfg, embedder = indexed
    frames_before = store.conn.execute("SELECT COUNT(*) c FROM frames").fetchone()["c"]
    embeddings_before = len(emb)

    index_media(store, media_id, tmp_path / "work", emb, embedder, cfg,
                model_path=tmp_path / "no-model.bin")

    assert store.conn.execute("SELECT COUNT(*) c FROM frames").fetchone()["c"] == frames_before
    assert len(emb) == embeddings_before
```

- [ ] **Step 2: Убедиться, что тест падает**

Run: `.venv/bin/pytest tests/test_pipeline.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'reelindex.pipeline'`

- [ ] **Step 3: Реализовать `pipeline.py`**

```python
# src/reelindex/pipeline.py
from pathlib import Path

from .asr import store_transcript
from .config import Config
from .embed import Embedder
from .embstore import EmbeddingStore
from .frames import iter_frames
from .ingest import ingest_folder
from .proxy import make_proxy
from .quality import measure
from .shots import store_shots
from .speech import store_speech
from .store import Store

FRAME_BATCH = 32


def _shot_lookup(store: Store, media_id: int) -> list[tuple[float, float, int]]:
    rows = store.conn.execute(
        "SELECT id, start_s, end_s FROM shots WHERE media_id = ? ORDER BY start_s",
        (media_id,),
    ).fetchall()
    return [(r["start_s"], r["end_s"], r["id"]) for r in rows]


def _shot_at(lookup, t_s: float) -> int | None:
    for start, end, shot_id in lookup:
        if start <= t_s < end:
            return shot_id
    return lookup[-1][2] if lookup else None


def _index_frames(store: Store, media_id: int, proxy: Path,
                  emb_store: EmbeddingStore, embedder: Embedder, cfg: Config) -> None:
    lookup = _shot_lookup(store, media_id)
    prev_gray = None
    pending_rows: list[tuple] = []
    pending_frames: list = []

    def flush() -> None:
        if not pending_frames:
            return
        vectors = embedder.encode_images(pending_frames)
        indices = emb_store.append(vectors)
        for row, emb_idx in zip(pending_rows, indices):
            store.conn.execute(
                "INSERT INTO frames (media_id, shot_id, t_s, blur, brightness, "
                "contrast, clipped, motion, emb_idx) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (*row, emb_idx),
            )
        store.conn.commit()
        pending_rows.clear()
        pending_frames.clear()

    for frame in iter_frames(proxy, cfg.sample_fps):
        metrics, prev_gray = measure(frame.bgr, prev_gray, cfg.metric_frame_size)
        pending_rows.append((media_id, _shot_at(lookup, frame.t_s), frame.t_s,
                             metrics.blur, metrics.brightness, metrics.contrast,
                             metrics.clipped, metrics.motion))
        pending_frames.append(frame.bgr)
        if len(pending_frames) >= FRAME_BATCH:
            flush()
    flush()
    store.set_job(media_id, "frames", "done")


def index_media(store: Store, media_id: int, workdir: str | Path,
                emb_store: EmbeddingStore, embedder: Embedder, cfg: Config,
                model_path: str | Path) -> None:
    """Провести один файл через все этапы. Выполненные этапы пропускаются."""
    row = store.get_media(media_id)

    if store.job_status(media_id, "proxy") != "done":
        make_proxy(store, media_id, workdir, cfg)
        row = store.get_media(media_id)
    proxy = Path(row["proxy_path"])
    audio = Path(row["audio_path"])

    if store.job_status(media_id, "shots") != "done":
        store_shots(store, media_id, proxy)

    if store.job_status(media_id, "frames") != "done":
        _index_frames(store, media_id, proxy, emb_store, embedder, cfg)

    if store.job_status(media_id, "speech") != "done":
        store_speech(store, media_id, audio, cfg)

    if store.job_status(media_id, "asr") not in ("done", "skipped"):
        if Path(model_path).exists():
            store_transcript(store, media_id, audio, model_path, cfg)
        else:
            store.set_job(media_id, "asr", "skipped")


def index_folder(store: Store, folder: str | Path, workdir: str | Path,
                 cfg: Config, model_path: str | Path) -> None:
    from .embed import pick_device

    media_ids = ingest_folder(store, folder)
    work = Path(workdir)
    emb_store = EmbeddingStore.open(work / "embeddings.npy", cfg.embedding_dim)
    embedder = Embedder.load(cfg, pick_device())
    for media_id in media_ids:
        try:
            index_media(store, media_id, work, emb_store, embedder, cfg, model_path)
        except Exception as exc:                       # один битый файл не роняет обход
            store.set_job(media_id, "pipeline", "error", error=repr(exc))
```

- [ ] **Step 4: Убедиться, что тесты проходят**

Run: `.venv/bin/pytest tests/test_pipeline.py -v`
Expected: PASS, 3 passed

- [ ] **Step 5: Коммит**

```bash
git add src/reelindex/pipeline.py tests/test_pipeline.py
git commit -m "feat: оркестрация конвейера с идемпотентностью и изоляцией отказов"
```

---

### Task 12: Поиск

**Files:**
- Create: `src/reelindex/search.py`
- Test: `tests/test_search.py`

**Interfaces:**
- Consumes: `store.Store`, `embstore.EmbeddingStore`, `embed.Embedder`, `config.Config`.
- Produces: `ShotHit` (dataclass: `shot_id: int`, `media_id: int`, `media_path: str`, `start_s: float`, `end_s: float`, `score: float`, `best_t_s: float`, `emb_idx: int`), `score_shots(frame_rows, sims, top_frames) -> dict[int, tuple[float, float, int]]`, `drop_duplicates(hits, embeddings, threshold) -> list[ShotHit]`, `search(store, emb_store, embedder, query, cfg, min_blur=None, min_duration=None, limit=20) -> list[ShotHit]`, `search_transcript(store, query, limit=20) -> list[dict]`.

- [ ] **Step 1: Написать падающий тест**

```python
# tests/test_search.py
import numpy as np
from reelindex.search import ShotHit, drop_duplicates, score_shots


def test_score_uses_mean_of_top_frames_not_max():
    """План с одним случайным попаданием не должен обгонять стабильно релевантный."""
    frame_rows = [
        {"shot_id": 1, "t_s": 0.0, "emb_idx": 0},
        {"shot_id": 1, "t_s": 1.0, "emb_idx": 1},
        {"shot_id": 1, "t_s": 2.0, "emb_idx": 2},
        {"shot_id": 2, "t_s": 3.0, "emb_idx": 3},
        {"shot_id": 2, "t_s": 4.0, "emb_idx": 4},
        {"shot_id": 2, "t_s": 5.0, "emb_idx": 5},
    ]
    sims = np.array([0.40, 0.41, 0.39,     # план 1: ровно хороший, среднее 0.400
                     0.90, 0.05, 0.05])    # план 2: один выброс, среднее 0.333
    scored = score_shots(frame_rows, sims, top_frames=3)
    assert scored[1][0] > scored[2][0]
    # а по максимуму порядок был бы обратным — ради этого этап и существует
    assert max(sims[3:]) > max(sims[:3])


def test_score_reports_best_frame_timestamp():
    frame_rows = [
        {"shot_id": 7, "t_s": 0.0, "emb_idx": 0},
        {"shot_id": 7, "t_s": 9.0, "emb_idx": 1},
    ]
    sims = np.array([0.10, 0.80])
    score, best_t, emb_idx = score_shots(frame_rows, sims, top_frames=1)[7]
    assert best_t == 9.0
    assert emb_idx == 1
    assert score == 0.80


def test_drop_duplicates_keeps_first_of_similar_group():
    embeddings = np.array([
        [1.0, 0.0],
        [0.999, 0.0447],   # почти тот же вектор
        [0.0, 1.0],
    ], dtype=np.float32)
    hits = [
        ShotHit(1, 1, "/a.mp4", 0, 1, 0.5, 0.0, 0),
        ShotHit(2, 1, "/a.mp4", 1, 2, 0.4, 1.0, 1),
        ShotHit(3, 1, "/a.mp4", 2, 3, 0.3, 2.0, 2),
    ]
    kept = drop_duplicates(hits, embeddings, threshold=0.95)
    assert [h.shot_id for h in kept] == [1, 3]


def test_drop_duplicates_keeps_everything_when_threshold_is_high():
    embeddings = np.array([[1.0, 0.0], [0.999, 0.0447]], dtype=np.float32)
    hits = [ShotHit(1, 1, "/a.mp4", 0, 1, 0.5, 0.0, 0),
            ShotHit(2, 1, "/a.mp4", 1, 2, 0.4, 1.0, 1)]
    assert len(drop_duplicates(hits, embeddings, threshold=1.01)) == 2
```

- [ ] **Step 2: Убедиться, что тест падает**

Run: `.venv/bin/pytest tests/test_search.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'reelindex.search'`

- [ ] **Step 3: Реализовать `search.py`**

```python
# src/reelindex/search.py
from dataclasses import dataclass

import numpy as np

from .config import Config
from .embed import Embedder
from .embstore import EmbeddingStore
from .store import Store


@dataclass(frozen=True)
class ShotHit:
    shot_id: int
    media_id: int
    media_path: str
    start_s: float
    end_s: float
    score: float
    best_t_s: float
    emb_idx: int


def score_shots(frame_rows: list[dict], sims: np.ndarray,
                top_frames: int) -> dict[int, tuple[float, float, int]]:
    """Оценка плана — среднее по лучшим кадрам, а не максимум.

    Максимум выбивается на одном случайном кадре и поднимает наверх планы,
    которые в целом не о том.
    """
    grouped: dict[int, list[tuple[float, float, int]]] = {}
    for row, sim in zip(frame_rows, sims):
        grouped.setdefault(row["shot_id"], []).append(
            (float(sim), row["t_s"], row["emb_idx"])
        )
    result = {}
    for shot_id, entries in grouped.items():
        entries.sort(key=lambda e: -e[0])
        best = entries[:top_frames]
        result[shot_id] = (
            float(np.mean([e[0] for e in best])), best[0][1], best[0][2]
        )
    return result


def drop_duplicates(hits: list[ShotHit], embeddings: np.ndarray,
                    threshold: float) -> list[ShotHit]:
    """Свернуть почти одинаковые планы. В съёмке с мероприятия их много."""
    kept: list[ShotHit] = []
    kept_vectors: list[np.ndarray] = []
    for hit in hits:
        vector = np.asarray(embeddings[hit.emb_idx], dtype=np.float32)
        if any(float(vector @ other) > threshold for other in kept_vectors):
            continue
        kept.append(hit)
        kept_vectors.append(vector)
    return kept


def search(store: Store, emb_store: EmbeddingStore, embedder: Embedder,
           query: str, cfg: Config, min_blur: float | None = None,
           min_duration: float | None = None, limit: int = 20) -> list[ShotHit]:
    conditions = ["f.emb_idx IS NOT NULL", "f.shot_id IS NOT NULL"]
    params: list = []
    if min_blur is not None:
        conditions.append("f.blur >= ?")
        params.append(min_blur)
    if min_duration is not None:
        conditions.append("(s.end_s - s.start_s) >= ?")
        params.append(min_duration)

    rows = [dict(r) for r in store.conn.execute(
        "SELECT f.shot_id, f.t_s, f.emb_idx, s.media_id, s.start_s, s.end_s, m.path "
        "FROM frames f JOIN shots s ON s.id = f.shot_id JOIN media m ON m.id = s.media_id "
        f"WHERE {' AND '.join(conditions)}", params).fetchall()]
    if not rows:
        return []

    text_vector = embedder.encode_text([query])[0]
    vectors = emb_store.get([r["emb_idx"] for r in rows])
    sims = vectors @ text_vector

    scored = score_shots(rows, sims, cfg.shot_top_frames)
    by_shot = {r["shot_id"]: r for r in rows}

    hits = [
        ShotHit(shot_id=shot_id, media_id=by_shot[shot_id]["media_id"],
                media_path=by_shot[shot_id]["path"],
                start_s=by_shot[shot_id]["start_s"], end_s=by_shot[shot_id]["end_s"],
                score=score, best_t_s=best_t, emb_idx=emb_idx)
        for shot_id, (score, best_t, emb_idx) in scored.items()
        # отсечка по порогу, а не top-k: иначе выдача непустая всегда
        if score >= cfg.similarity_threshold
    ]
    hits.sort(key=lambda h: -h.score)
    return drop_duplicates(hits, emb_store.all(), cfg.duplicate_threshold)[:limit]


def search_transcript(store: Store, query: str, limit: int = 20) -> list[dict]:
    rows = store.conn.execute(
        "SELECT t.media_id, t.start_s, t.end_s, t.text, m.path "
        "FROM transcript_fts JOIN transcript t ON t.id = transcript_fts.rowid "
        "JOIN media m ON m.id = t.media_id "
        "WHERE transcript_fts MATCH ? ORDER BY rank LIMIT ?",
        (query, limit),
    ).fetchall()
    return [dict(r) for r in rows]
```

- [ ] **Step 4: Убедиться, что тесты проходят**

Run: `.venv/bin/pytest tests/test_search.py -v`
Expected: PASS, 4 passed

- [ ] **Step 5: Коммит**

```bash
git add src/reelindex/search.py tests/test_search.py
git commit -m "feat: поиск по эмбеддингам с отсечкой по порогу и схлопыванием дублей"
```

---

### Task 13: Сборка чернового ролика

**Files:**
- Create: `src/reelindex/assemble.py`
- Test: `tests/test_assemble.py`

**Interfaces:**
- Consumes: `store.Store`, `config.Config`, `search.ShotHit`.
- Produces: `best_window(frame_rows, shot_start, shot_end, length_s) -> tuple[float, float]`, `hits_to_edl(store, hits, cfg) -> dict`, `render(edl, output_path, cfg, music_path=None) -> Path`.

Формат EDL:
```json
{"target": {"w": 1080, "h": 1920, "fps": 30},
 "clips": [{"media_path": "/abs/a.mp4", "start_s": 12.0, "end_s": 15.0}]}
```

- [ ] **Step 1: Написать падающий тест**

```python
# tests/test_assemble.py
from reelindex.assemble import best_window, render
from reelindex.config import Config
from reelindex.probe import probe


def test_best_window_prefers_sharpest_region():
    rows = [
        {"t_s": 0.0, "blur": 10.0, "motion": 1.0},
        {"t_s": 1.0, "blur": 10.0, "motion": 1.0},
        {"t_s": 2.0, "blur": 900.0, "motion": 1.0},
        {"t_s": 3.0, "blur": 900.0, "motion": 1.0},
        {"t_s": 4.0, "blur": 900.0, "motion": 1.0},
    ]
    start, end = best_window(rows, shot_start=0.0, shot_end=5.0, length_s=3.0)
    assert start >= 2.0
    assert abs((end - start) - 3.0) < 0.01


def test_best_window_clamps_to_shot_shorter_than_requested():
    rows = [{"t_s": 0.0, "blur": 5.0, "motion": 0.0}]
    start, end = best_window(rows, shot_start=0.0, shot_end=1.2, length_s=3.0)
    assert (start, end) == (0.0, 1.2)


def test_best_window_without_metrics_returns_shot_head():
    start, end = best_window([], shot_start=4.0, shot_end=10.0, length_s=3.0)
    assert (start, end) == (4.0, 7.0)


def test_render_produces_vertical_video_of_expected_length(tmp_path, tiny_video):
    cfg = Config()
    edl = {
        "target": {"w": cfg.target_width, "h": cfg.target_height, "fps": cfg.target_fps},
        "clips": [
            {"media_path": str(tiny_video), "start_s": 0.0, "end_s": 1.0},
            {"media_path": str(tiny_video), "start_s": 2.0, "end_s": 3.0},
        ],
    }
    out = render(edl, tmp_path / "out.mp4", cfg)
    info = probe(out)
    assert info.width == cfg.target_width
    assert info.height == cfg.target_height
    assert 1.5 < info.duration_s < 2.6


def test_render_rejects_empty_edl(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        render({"target": {}, "clips": []}, tmp_path / "out.mp4", Config())
```

- [ ] **Step 2: Убедиться, что тест падает**

Run: `.venv/bin/pytest tests/test_assemble.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'reelindex.assemble'`

- [ ] **Step 3: Реализовать `assemble.py`**

```python
# src/reelindex/assemble.py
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
    а исходники разнородны по разрешению и частоте кадров.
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

        if music_path:
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(silent), "-i", str(music_path),
                 "-shortest", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                 str(output)],
                check=True, capture_output=True,
            )
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(silent),
                            "-c", "copy", str(output)],
                           check=True, capture_output=True)
    return output
```

- [ ] **Step 4: Убедиться, что тесты проходят**

Run: `.venv/bin/pytest tests/test_assemble.py -v`
Expected: PASS, 5 passed

- [ ] **Step 5: Коммит**

```bash
git add src/reelindex/assemble.py tests/test_assemble.py
git commit -m "feat: сборка чернового ролика с выбором лучшего окна внутри плана"
```

---

### Task 14: CLI и золотой тест

**Files:**
- Create: `src/reelindex/cli.py`
- Create: `tests/test_golden.py`
- Create: `README.md`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: всё предыдущее.
- Produces: команды `reelindex index <folder>`, `reelindex search <query>`, `reelindex cut <query> -o out.mp4`, `reelindex status`. Все принимают `--db`, `--work`, `--model`.

- [ ] **Step 1: Написать падающий тест CLI**

```python
# tests/test_cli.py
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
```

- [ ] **Step 2: Убедиться, что тест падает**

Run: `.venv/bin/pytest tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'reelindex.cli'`

- [ ] **Step 3: Реализовать `cli.py`**

```python
# src/reelindex/cli.py
import argparse
import json
import sys
from pathlib import Path

from .assemble import hits_to_edl, render
from .config import Config
from .embed import Embedder, pick_device
from .embstore import EmbeddingStore
from .pipeline import index_folder
from .search import search
from .store import Store


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", default="index.db")
    parser.add_argument("--work", default="work")
    parser.add_argument("--model", default="models/ggml-small.bin")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="reelindex")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="проиндексировать папку")
    p_index.add_argument("folder")
    _common(p_index)

    p_search = sub.add_parser("search", help="найти отрезки по текстовому запросу")
    p_search.add_argument("query")
    p_search.add_argument("--limit", type=int, default=20)
    p_search.add_argument("--min-blur", type=float, default=None)
    p_search.add_argument("--min-duration", type=float, default=None)
    _common(p_search)

    p_cut = sub.add_parser("cut", help="собрать черновой ролик по запросу")
    p_cut.add_argument("query")
    p_cut.add_argument("-o", "--output", default="out.mp4")
    p_cut.add_argument("--limit", type=int, default=8)
    p_cut.add_argument("--music", default=None)
    _common(p_cut)

    p_status = sub.add_parser("status", help="показать состояние индекса")
    _common(p_status)

    args = parser.parse_args(argv)
    cfg = Config()
    store = Store.connect(args.db)

    if args.command == "index":
        index_folder(store, args.folder, args.work, cfg, args.model)
        print(f"проиндексировано файлов: {len(store.list_media())}")
        return 0

    if args.command == "status":
        for row in store.list_media():
            stages = store.conn.execute(
                "SELECT stage, status FROM jobs WHERE media_id = ? ORDER BY stage",
                (row["id"],),
            ).fetchall()
            marks = " ".join(f"{s['stage']}={s['status']}" for s in stages)
            flag = f"  [{row['flags']}]" if row["flags"] else ""
            print(f"{Path(row['path']).name}: {marks}{flag}")
        return 0

    emb_store = EmbeddingStore.open(Path(args.work) / "embeddings.npy",
                                    cfg.embedding_dim)
    if len(emb_store) == 0:
        print("ничего не найдено: индекс пуст")
        return 0

    embedder = Embedder.load(cfg, pick_device())
    hits = search(store, emb_store, embedder, args.query, cfg,
                  min_blur=getattr(args, "min_blur", None),
                  min_duration=getattr(args, "min_duration", None),
                  limit=args.limit)
    if not hits:
        print(f"ничего не найдено выше порога {cfg.similarity_threshold}")
        return 0

    if args.command == "search":
        for hit in hits:
            print(f"{hit.score:.3f}  {Path(hit.media_path).name}  "
                  f"{hit.start_s:.1f}-{hit.end_s:.1f}s  лучший кадр {hit.best_t_s:.1f}s")
        return 0

    edl = hits_to_edl(store, hits, cfg)
    out = render(edl, args.output, cfg, music_path=args.music)
    print(json.dumps(edl, ensure_ascii=False, indent=1))
    print(f"собрано: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Убедиться, что тесты CLI проходят**

Run: `.venv/bin/pytest tests/test_cli.py -v`
Expected: PASS, 2 passed

- [ ] **Step 5: Написать золотой тест на реальном материале**

Скачать эталонный ролик (CC BY 3.0) один раз:

```bash
mkdir -p tests/fixtures
curl -L -A "reelindex/0.1" -o tests/fixtures/ceremony.webm \
  "https://upload.wikimedia.org/wikipedia/commons/b/bd/Russian_Orthodox_Crowning_Ceremony.webm"
ffmpeg -v error -y -i tests/fixtures/ceremony.webm -t 100 \
  -c:v libx264 -preset veryfast -crf 22 -c:a aac tests/fixtures/ceremony.mp4
rm tests/fixtures/ceremony.webm
echo "tests/fixtures/" >> .gitignore
```

```python
# tests/test_golden.py
"""Проверка на реальном материале: венчание, CC BY 3.0, Wikimedia Commons.

Ролик не в репозитории — команда скачивания в плане, Task 14, шаг 5.
"""
import shutil
from pathlib import Path

import pytest

from reelindex.config import Config
from reelindex.embed import Embedder, pick_device
from reelindex.embstore import EmbeddingStore
from reelindex.pipeline import index_folder
from reelindex.search import search
from reelindex.speech import detect_speech, speech_coverage
from reelindex.store import Store

FIXTURE = Path(__file__).parent / "fixtures" / "ceremony.mp4"
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not FIXTURE.exists(), reason="эталонный ролик не скачан"),
]


@pytest.fixture(scope="module")
def indexed(tmp_path_factory):
    root = tmp_path_factory.mktemp("golden")
    src = root / "clips"
    src.mkdir()
    shutil.copy(FIXTURE, src / "ceremony.mp4")
    cfg = Config()
    store = Store.connect(root / "index.db")
    index_folder(store, src, root / "work", cfg, root / "no-model.bin")
    emb = EmbeddingStore.open(root / "work" / "embeddings.npy", cfg.embedding_dim)
    return store, emb, Embedder.load(cfg, pick_device()), cfg


def test_relevant_query_finds_the_ceremony(indexed):
    store, emb, embedder, cfg = indexed
    hits = search(store, emb, embedder, "a wedding ceremony in a church", cfg)
    assert hits, "запрос по тому, что в кадре есть, обязан что-то вернуть"
    assert hits[0].score >= cfg.similarity_threshold


def test_absent_concept_returns_nothing(indexed):
    """Хора в этом ролике нет. Отсечка по порогу должна дать пустую выдачу."""
    store, emb, embedder, cfg = indexed
    hits = search(store, emb, embedder,
                  "a football stadium full of fans at night", cfg)
    assert hits == []


def test_ambient_footage_is_marked_speechless(indexed):
    """Тот самый файл, на котором whisper выдавал девять галлюцинаций подряд."""
    store, *_ = indexed
    row = store.list_media()[0]
    assert row["has_speech"] == 0
    assert store.job_status(row["id"], "asr") == "skipped"


def test_vad_finds_no_speech_in_ambient_audio(indexed):
    store, *_ = indexed
    row = store.list_media()[0]
    segments = detect_speech(row["audio_path"])
    assert speech_coverage(segments, row["duration_decoded_s"]) < 0.05
```

- [ ] **Step 6: Прогнать золотой тест**

Run: `.venv/bin/pytest tests/test_golden.py -v`
Expected: PASS, 4 passed

- [ ] **Step 7: Написать `README.md`**

```markdown
# reelindex

Индексация архива видео и сборка черновых роликов из найденного.

## Установка

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
brew install whisper-cpp
mkdir -p models && curl -L -o models/ggml-small.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin
```

## Использование

```bash
reelindex index ~/Movies/wedding --db index.db --work work
reelindex search "невеста крупным планом" --db index.db --work work
reelindex cut "wedding ceremony" -o reel.mp4 --limit 8 --music track.mp3
reelindex status --db index.db
```

## Тесты

```bash
.venv/bin/pytest -m "not slow"    # быстрые
.venv/bin/pytest                  # все, включая загрузку весов моделей
```

## Замечания

- Прокси в `work/` — удаляемый кэш, около 0.9 ГБ на час съёмки. После
  индексации их можно удалить: индекс это переживёт, финальная нарезка
  идёт из оригиналов.
- Пороги в `src/reelindex/config.py` подобраны на одном стодесятисекундном
  ролике и почти наверняка потребуют настройки под ваш материал.
```

- [ ] **Step 8: Прогнать весь набор тестов**

Run: `.venv/bin/pytest -v`
Expected: PASS, все тесты зелёные

- [ ] **Step 9: Коммит**

```bash
git add src/reelindex/cli.py tests/test_cli.py tests/test_golden.py README.md .gitignore
git commit -m "feat: CLI и золотой тест на реальном материале"
```

---

## Self-Review

**Покрытие спеки.** Прошёл по разделам спеки: этап 0 — Task 3; этап 1 — Task 4; этап 2 — Task 7; этап 3 — Tasks 5, 6, 11; этап 4 — Task 9; этап 5 — Task 10; этап 6 — Tasks 1, 8; этап 7 — Task 12; этап 8 — Task 13. Схема данных — Task 1, включая обе длительности и FTS5. Идемпотентность и изоляция отказов — Task 11. Пороги в конфиге — Task 1. Модули из спеки покрыты все, кроме `probe`, который в спеке не назывался отдельно и выделен здесь из `ingest`, потому что тестируется независимо.

**Найдено и исправлено при проверке:**

1. `duration_decoded_s` заявлялась в спеке, но в первой редакции плана ничего её не заполняло. Добавлена `decoded_duration()` в Task 4 плюс тест на обрезанном файле.
2. Схлопывание дублей требует эмбеддинг представителя плана — в `ShotHit` добавлено поле `emb_idx`, которое возвращает `score_shots`.
3. FTS5-таблица создавалась в Task 1, но никто в неё не писал. Вставка добавлена в `store_transcript` (Task 10).
4. Порог речи `speech_coverage_threshold = 0.05` обоснован замером: говорящая голова дала 38.5% покрытия, футаж с мероприятия — 0.0%. Значение уверенно разделяет эти случаи.
5. `Config.embedding_dim = 512` согласован с ViT-B-32 во всех задачах, где встречается.

**Проверка типов:** `Store.connect`, `add_media`, `update_media`, `set_job`, `job_status` используются в Tasks 3–13 в тех же сигнатурах, что заданы в Task 1. `Embedder.encode_images` везде принимает список BGR-массивов и возвращает `(N, 512) float32`. `ShotHit` конструируется только в `search` и потребляется в `hits_to_edl` и CLI — поля совпадают.

**Не покрыто планом намеренно** (перечислено в разделе «Известные пробелы» спеки): распознавание лиц, SigLIP 2, WER по эталону.
