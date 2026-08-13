# src/reelindex/search.py
"""Поиск планов по тексту (CLIP) и по расшифровке (полнотекстовый FTS5).

Ключевое решение поиска по эмбеддингам — отсечка по порогу, а не выдача
первых N. На реальном материале верные попадания дают близость 0.30-0.32,
а понятия, которых в кадре нет вовсе, — 0.17-0.24 (см. cfg.similarity_threshold).
Без порога выдача непустая всегда, в том числе когда искомого в архиве нет,
и это хуже, чем честный пустой ответ.
"""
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
    """Оценка плана — среднее по top_frames лучшим кадрам, а не максимум.

    Максимум выбивается на одном случайном кадре и поднимает наверх планы,
    которые в целом не о том. Возвращает по каждому shot_id тройку
    (оценка, момент лучшего кадра, его индекс в EmbeddingStore).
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
    """Свернуть почти одинаковые планы, сохраняя первый (лучший по оценке)
    представитель каждой группы. В съёмке с мероприятия таких дублей много.

    Сравнение идёт по эмбеддингу кадра-представителя плана (best_t_s /
    emb_idx из score_shots), а не по всем кадрам плана.
    """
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
    """Найти планы, релевантные текстовому запросу.

    Отсечка идёт по cfg.similarity_threshold, а не по limit: limit только
    режет уже отфильтрованную и схлопнутую по дублям выдачу сверху, поэтому
    итоговых результатов может быть меньше limit (и даже ноль).

    Внимание: если min_blur задан, фильтр по резкости применяется поперёк
    файлов, а её абсолютные значения несопоставимы между источниками разного
    исходного разрешения (метрика считается на кадре, приведённом к
    фиксированному размеру; прокси выравнивает высоту только сверху, так что
    источники ниже 720p сохраняют разное нативное разрешение). На разнородном
    архиве такой фильтр смещён против низкоразрешённых источников.
    """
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
    """Полнотекстовый поиск по расшифровке (FTS5).

    Внимание: используется токенизатор SQLite по умолчанию — он не приводит
    слова к основе. Запрос "новость" не найдёт "новости". Для русского языка
    со склонениями это существенное ограничение; вызывающему стоит либо
    подавать несколько словоформ запроса, либо ожидать промахов на
    несовпадающих окончаниях.
    """
    rows = store.conn.execute(
        "SELECT t.media_id, t.start_s, t.end_s, t.text, m.path "
        "FROM transcript_fts JOIN transcript t ON t.id = transcript_fts.rowid "
        "JOIN media m ON m.id = t.media_id "
        "WHERE transcript_fts MATCH ? ORDER BY rank LIMIT ?",
        (query, limit),
    ).fetchall()
    return [dict(r) for r in rows]
