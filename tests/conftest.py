import subprocess
import pytest


def _run(args: list[str]) -> None:
    subprocess.run(args, check=True, capture_output=True)


@pytest.fixture(scope="session")
def tiny_video(tmp_path_factory):
    """3 секунды 320x240@10fps со сменой сцены на 1.5с и тоном 440 Гц."""
    d = tmp_path_factory.mktemp("fixtures")
    part_a, part_b, out = d / "a.mp4", d / "b.mp4", d / "tiny.mp4"
    for path, src in ((part_a, "testsrc2"), (part_b, "smptebars")):
        _run(["ffmpeg", "-v", "error", "-y",
              "-f", "lavfi", "-i", f"{src}=size=320x240:rate=10:duration=1.5",
              "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5",
              "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
              "-shortest", str(path)])
    listing = d / "list.txt"
    listing.write_text(f"file '{part_a}'\nfile '{part_b}'\n")
    _run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
          "-i", str(listing), "-c", "copy", str(out)])
    return out


@pytest.fixture(scope="session")
def static_video(tmp_path_factory):
    """2 секунды 320x240@10fps сплошной заливки без единой монтажной склейки —
    имитирует съёмку с рук, где сцен несколько, но склеек в файле нет."""
    d = tmp_path_factory.mktemp("static_fixture")
    out = d / "static.mp4"
    _run(["ffmpeg", "-v", "error", "-y",
          "-f", "lavfi", "-i", "color=c=blue:size=320x240:rate=10:duration=2",
          "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)])
    return out
