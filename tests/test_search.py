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
