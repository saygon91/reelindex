from reelindex.probe import probe, parse_iso6709


def test_probe_reads_stream_properties(tiny_video):
    info = probe(tiny_video)
    assert info.width == 320
    assert info.height == 240
    assert info.codec == "h264"
    assert abs(info.fps - 10.0) < 0.1
    assert 2.5 < info.duration_s < 3.5
    assert info.has_audio is True


def test_probe_tolerates_missing_optional_tags(tiny_video):
    info = probe(tiny_video)
    assert info.created_at is None or isinstance(info.created_at, str)
    assert info.gps_lat is None


def test_parse_iso6709_apple_quicktime_format():
    assert parse_iso6709("+55.7558+037.6173/") == (55.7558, 37.6173)
    assert parse_iso6709("-33.8688+151.2093+010.000/") == (-33.8688, 151.2093)
    assert parse_iso6709("garbage") is None
    assert parse_iso6709("") is None
