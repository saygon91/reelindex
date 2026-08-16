"""Проверка на реальном материале: венчание, CC BY 3.0, Wikimedia Commons.

Ролик лежит в tests/fixtures/ceremony.mp4 (108с, 1280x720 H.264, не в
репозитории — см. .gitignore). Это итоговая проверка гипотезы всего
прототипа: визуальный сигнал ведёт поиск, а ASR включается только там, где
в звуке действительно есть речь.
"""
import shutil
from pathlib import Path
from unittest.mock import patch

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

    # Путь к модели ОБЯЗАН существовать. index_media в pipeline.py решает,
    # заходить ли внутрь store_transcript, по Path(model_path).exists() —
    # если путь не существует, asr помечается "skipped" ещё до входа в
    # функцию, где живёт настоящий фильтр по has_speech. С несуществующим
    # путём (как было здесь раньше) asr="skipped" истинно независимо от
    # того, есть ли в файле речь — ревью подтвердило это прямым
    # экспериментом: синтетика с настоящей речью через тот же
    # несуществующий путь тоже даёт asr="skipped", но при has_speech=1.
    # Файл — пустая заглушка: настоящий whisper-cli ниже подменён шпионом
    # и не должен быть вызван ни разу для этого ролика (в нём нет речи),
    # поэтому валидность содержимого файла модели не имеет значения.
    fake_model = root / "fake-model.bin"
    fake_model.touch()
    with patch("reelindex.asr.transcribe") as transcribe_spy:
        index_folder(store, src, root / "work", cfg, fake_model)
    emb = EmbeddingStore.open(root / "work" / "embeddings.npy", cfg.embedding_dim)
    return store, emb, Embedder.load(cfg, pick_device()), cfg, transcribe_spy


def test_relevant_query_finds_the_ceremony(indexed):
    store, emb, embedder, cfg, _ = indexed
    hits = search(store, emb, embedder, "a wedding ceremony in a church", cfg)
    assert hits, "запрос по тому, что в кадре есть, обязан что-то вернуть"
    assert hits[0].score >= cfg.similarity_threshold


def test_absent_concept_returns_nothing(indexed):
    """Хора в этом ролике нет. Отсечка по порогу должна дать пустую выдачу."""
    store, emb, embedder, cfg, _ = indexed
    hits = search(store, emb, embedder,
                  "a football stadium full of fans at night", cfg)
    assert hits == []


def test_ambient_footage_is_marked_speechless(indexed):
    """Тот самый файл, на котором whisper выдавал девять галлюцинаций подряд.

    Путь к модели в фикстуре `indexed` существует (см. её докстринг), так
    что оркестрация (pipeline.index_media) реально заходит в
    asr.store_transcript, и asr="skipped" здесь получается настоящим
    фильтром по has_speech внутри неё, а не тем, что модели нет на диске.
    transcribe_spy.assert_not_called() — прямое доказательство того, что до
    вызова whisper дело не дошло: если фильтр по речи сломать (например,
    убрать проверку `if not row["has_speech"]` в asr.store_transcript),
    store_transcript вызовет transcribe() (тут — мок), и эта проверка
    провалится, даже если кто-то попутно подделает статус в jobs.
    """
    store, _, _, _, transcribe_spy = indexed
    row = store.list_media()[0]
    assert row["has_speech"] == 0
    assert store.job_status(row["id"], "asr") == "skipped"
    transcribe_spy.assert_not_called()


def test_vad_finds_no_speech_in_ambient_audio(indexed):
    store, *_ = indexed
    row = store.list_media()[0]
    segments = detect_speech(row["audio_path"])
    assert speech_coverage(segments, row["duration_decoded_s"]) < 0.05
