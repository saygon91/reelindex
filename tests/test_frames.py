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
