# src/reelindex/embed.py
import logging
import os

import cv2
import huggingface_hub.constants as hf_hub_constants
import numpy as np
import open_clip
import torch
from huggingface_hub.errors import LocalEntryNotFoundError
from PIL import Image

from .config import Config

logger = logging.getLogger(__name__)


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Embedder:
    """CLIP поверх кадров и текста. Веса грузятся один раз и переиспользуются."""

    def __init__(self, model, preprocess, tokenizer, device: str, embedding_dim: int):
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.device = device
        self.embedding_dim = embedding_dim

    @classmethod
    def load(cls, cfg: Config, device: str) -> "Embedder":
        model, _, preprocess = cls._create_model(cfg, device)
        model.eval()
        return cls(
            model, preprocess, open_clip.get_tokenizer(cfg.clip_model),
            device, cfg.embedding_dim,
        )

    @staticmethod
    def _create_model(cfg: Config, device: str):
        """open_clip.create_model_and_transforms при прогретом локальном
        кэше HF Hub всё равно ходит в сеть за метаданными модели, если не
        выставлен офлайн-режим — на медленной сети это минуты вместо секунд.
        Поэтому сначала пробуем офлайн: если веса уже скачаны, сеть вообще
        не используется. Если пользователь сам выставил HF_HUB_OFFLINE —
        его выбор не трогаем и решаем не за него.

        huggingface_hub решает, идти ли в сеть, по флагу
        huggingface_hub.constants.HF_HUB_OFFLINE, который библиотека
        вычисляет из переменной окружения один раз при своём импорте (см.
        HF_HUB_OFFLINE в huggingface_hub/constants.py и is_offline_mode()).
        `import open_clip` уже импортирует huggingface_hub раньше, чем
        сюда доходит управление, поэтому одной переменной окружения
        недостаточно — офлайн-режим не включится, и запрос всё равно уйдёт
        в сеть (проверено живым запуском). Переключаем оба: и переменную
        окружения (её же видят внешние процессы), и уже закэшированный
        флаг библиотеки — и оба возвращаем к прежнему состоянию."""
        env_var = cfg.hf_hub_offline_env
        if env_var in os.environ:
            return open_clip.create_model_and_transforms(
                cfg.clip_model, pretrained=cfg.clip_pretrained, device=device
            )

        previous_offline_flag = hf_hub_constants.HF_HUB_OFFLINE
        os.environ[env_var] = "1"
        hf_hub_constants.HF_HUB_OFFLINE = True
        try:
            return open_clip.create_model_and_transforms(
                cfg.clip_model, pretrained=cfg.clip_pretrained, device=device
            )
        except LocalEntryNotFoundError:
            pass
        finally:
            # переменной не было до вызова — возвращаем именно отсутствие,
            # а не какое-то значение; закэшированный флаг возвращаем к тому,
            # что был вычислен при импорте huggingface_hub
            del os.environ[env_var]
            hf_hub_constants.HF_HUB_OFFLINE = previous_offline_flag

        logger.info(
            "веса CLIP %s/%s не найдены в локальном кэше HF Hub, "
            "загружаю по сети — на медленном соединении это может занять "
            "продолжительное время",
            cfg.clip_model, cfg.clip_pretrained,
        )
        return open_clip.create_model_and_transforms(
            cfg.clip_model, pretrained=cfg.clip_pretrained, device=device
        )

    def _finish(self, tensor: torch.Tensor) -> np.ndarray:
        tensor = tensor / tensor.norm(dim=-1, keepdim=True)
        return tensor.detach().float().cpu().numpy().astype(np.float32)

    def encode_images(self, bgr_frames: list[np.ndarray]) -> np.ndarray:
        if not bgr_frames:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        # OpenCV отдаёт BGR, CLIP обучен на RGB — без конверсии эмбеддинги
        # будут тихо неправильными, тест это не поймает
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
