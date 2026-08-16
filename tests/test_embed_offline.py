# tests/test_embed_offline.py
"""Быстрые тесты офлайн-фолбэка Embedder.load: open_clip.create_model_and_transforms
подменяется, реальная модель и сеть не нужны."""
import os

import huggingface_hub.constants as hf_hub_constants
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError
from reelindex import embed
from reelindex.config import Config

class _FakeModel:
    def eval(self):
        return self


MODEL, TOKENIZER, PREPROCESS = _FakeModel(), object(), object()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    # тест сам управляет HF_HUB_OFFLINE в каждом случае; на входе её быть не должно
    monkeypatch.delenv(Config().hf_hub_offline_env, raising=False)
    # huggingface_hub кэширует офлайн-флаг в момент своего импорта отдельно
    # от переменной окружения (см. комментарий в embed._create_model) —
    # без явного восстановления его состояние утечёт между тестами
    monkeypatch.setattr(hf_hub_constants, "HF_HUB_OFFLINE", False)


def _stub_tokenizer(monkeypatch):
    monkeypatch.setattr(embed.open_clip, "get_tokenizer", lambda name: TOKENIZER)


def test_warm_cache_uses_offline_and_calls_once(monkeypatch):
    """При прогретом кэше сеть не нужна: один вызов, и в момент вызова
    переменная окружения выставлена в офлайн-режим."""
    cfg = Config()
    calls = []

    def fake_create(model_name, pretrained, device):
        calls.append(os.environ.get(cfg.hf_hub_offline_env))
        return MODEL, None, PREPROCESS

    monkeypatch.setattr(embed.open_clip, "create_model_and_transforms", fake_create)
    _stub_tokenizer(monkeypatch)

    embed.Embedder.load(cfg, "cpu")

    assert calls == ["1"]


def test_warm_cache_flips_cached_offline_flag_during_call(monkeypatch):
    """Переменной окружения самой по себе недостаточно: huggingface_hub уже
    закэшировал HF_HUB_OFFLINE при своём импорте (см. комментарий в
    embed._create_model), и именно этот флаг нужно переключить, чтобы
    запрос реально не ушёл в сеть."""
    cfg = Config()
    calls = []

    def fake_create(model_name, pretrained, device):
        calls.append(hf_hub_constants.HF_HUB_OFFLINE)
        return MODEL, None, PREPROCESS

    monkeypatch.setattr(embed.open_clip, "create_model_and_transforms", fake_create)
    _stub_tokenizer(monkeypatch)

    embed.Embedder.load(cfg, "cpu")

    assert calls == [True]
    assert hf_hub_constants.HF_HUB_OFFLINE is False


def test_missing_cache_falls_back_to_network_once(monkeypatch, caplog):
    """Если весов в кэше нет, ровно один повтор уже без офлайн-режима — и он успешен."""
    cfg = Config()
    calls = []

    def fake_create(model_name, pretrained, device):
        calls.append(os.environ.get(cfg.hf_hub_offline_env))
        if len(calls) == 1:
            raise LocalEntryNotFoundError("веса не найдены в локальном кэше")
        return MODEL, None, PREPROCESS

    monkeypatch.setattr(embed.open_clip, "create_model_and_transforms", fake_create)
    _stub_tokenizer(monkeypatch)

    with caplog.at_level("INFO"):
        result = embed.Embedder.load(cfg, "cpu")

    assert calls == ["1", None]
    assert result.model is MODEL
    assert any("сет" in rec.message or "офлайн" in rec.message for rec in caplog.records)


def test_env_var_restored_after_success(monkeypatch):
    """Переменная окружения возвращается в исходное отсутствующее состояние
    после успешной загрузки."""
    cfg = Config()

    def fake_create(model_name, pretrained, device):
        return MODEL, None, PREPROCESS

    monkeypatch.setattr(embed.open_clip, "create_model_and_transforms", fake_create)
    _stub_tokenizer(monkeypatch)

    embed.Embedder.load(cfg, "cpu")

    assert cfg.hf_hub_offline_env not in os.environ
    assert hf_hub_constants.HF_HUB_OFFLINE is False


def test_env_var_restored_after_fallback(monkeypatch):
    """Переменная окружения возвращается в исходное отсутствующее состояние
    и после сценария с откатом в сеть."""
    cfg = Config()
    calls = []

    def fake_create(model_name, pretrained, device):
        calls.append(None)
        if len(calls) == 1:
            raise LocalEntryNotFoundError("веса не найдены в локальном кэше")
        return MODEL, None, PREPROCESS

    monkeypatch.setattr(embed.open_clip, "create_model_and_transforms", fake_create)
    _stub_tokenizer(monkeypatch)

    embed.Embedder.load(cfg, "cpu")

    assert cfg.hf_hub_offline_env not in os.environ
    assert hf_hub_constants.HF_HUB_OFFLINE is False


def test_env_var_restored_after_other_error(monkeypatch):
    """Ошибка, не связанная с отсутствием весов в кэше, не гасится — и
    переменная окружения всё равно восстанавливается."""
    cfg = Config()

    def fake_create(model_name, pretrained, device):
        raise RuntimeError("что-то совсем другое сломалось")

    monkeypatch.setattr(embed.open_clip, "create_model_and_transforms", fake_create)
    _stub_tokenizer(monkeypatch)

    with pytest.raises(RuntimeError, match="что-то совсем другое сломалось"):
        embed.Embedder.load(cfg, "cpu")

    assert cfg.hf_hub_offline_env not in os.environ
    assert hf_hub_constants.HF_HUB_OFFLINE is False


def test_explicit_user_setting_is_respected(monkeypatch):
    """Явно выставленное пользователем значение HF_HUB_OFFLINE не подменяется
    и не восстанавливается в другое состояние; закэшированный флаг
    huggingface_hub тоже не трогаем — решение целиком за пользователем."""
    cfg = Config()
    monkeypatch.setenv(cfg.hf_hub_offline_env, "0")
    calls = []

    def fake_create(model_name, pretrained, device):
        calls.append(os.environ.get(cfg.hf_hub_offline_env))
        return MODEL, None, PREPROCESS

    monkeypatch.setattr(embed.open_clip, "create_model_and_transforms", fake_create)
    _stub_tokenizer(monkeypatch)

    embed.Embedder.load(cfg, "cpu")

    assert calls == ["0"]
    assert os.environ[cfg.hf_hub_offline_env] == "0"
    assert hf_hub_constants.HF_HUB_OFFLINE is False
