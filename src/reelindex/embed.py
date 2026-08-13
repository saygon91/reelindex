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

    def __init__(self, model, preprocess, tokenizer, device: str, embedding_dim: int):
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.device = device
        self.embedding_dim = embedding_dim

    @classmethod
    def load(cls, cfg: Config, device: str) -> "Embedder":
        model, _, preprocess = open_clip.create_model_and_transforms(
            cfg.clip_model, pretrained=cfg.clip_pretrained, device=device
        )
        model.eval()
        return cls(
            model, preprocess, open_clip.get_tokenizer(cfg.clip_model),
            device, cfg.embedding_dim,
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
