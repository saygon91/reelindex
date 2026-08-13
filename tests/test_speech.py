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


def test_detect_speech_missing_file_returns_empty(tmp_path):
    assert detect_speech(tmp_path / "nope.wav") == []


def test_detect_speech_empty_file_returns_empty(tmp_path):
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    assert detect_speech(empty) == []
