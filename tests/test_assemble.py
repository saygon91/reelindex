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
