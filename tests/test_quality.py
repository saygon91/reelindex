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
