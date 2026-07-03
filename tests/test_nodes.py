import json
import sys
import types
from pathlib import Path

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))


class FakeSegment:
    id = 0
    start = 0.0
    end = 1.25
    text = " Hello world."
    words = None


class FakeInfo:
    language = "en"
    duration = 1.25


class FakeWhisperModel:
    init_args = None
    transcribe_args = None

    def __init__(self, *args, **kwargs):
        FakeWhisperModel.init_args = (args, kwargs)

    def transcribe(self, *args, **kwargs):
        FakeWhisperModel.transcribe_args = (args, kwargs)
        return iter([FakeSegment()]), FakeInfo()


@pytest.fixture(autouse=True)
def fake_faster_whisper(monkeypatch):
    module = types.ModuleType("faster_whisper")
    module.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    yield
    FakeWhisperModel.init_args = None
    FakeWhisperModel.transcribe_args = None


def test_transcribe_path_uses_large_v3_and_returns_segments(tmp_path):
    import nodes

    nodes._load_model.cache_clear()
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"fake wav")

    transcript, language, duration, segments_json = nodes._transcribe_path(
        str(audio),
        "large-v3",
        "cpu",
        "int8",
        "",
        "transcribe",
        5,
        True,
        False,
        "",
        0.0,
    )

    assert transcript == "Hello world."
    assert language == "en"
    assert duration == 1.25
    assert json.loads(segments_json)[0]["text"] == " Hello world."
    assert FakeWhisperModel.init_args[0][0] == "large-v3"
    assert FakeWhisperModel.transcribe_args[1]["language"] is None


def test_file_node_returns_comfyui_result(monkeypatch, tmp_path):
    import nodes

    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"fake wav")
    monkeypatch.setattr(nodes.folder_paths, "get_annotated_filepath", lambda _: str(audio))
    monkeypatch.setattr(
        nodes,
        "_transcribe_path",
        lambda *args, **kwargs: ("hello", "en", 1.0, "[]"),
    )

    result = nodes.WhisperLargeV3RepackTranscribeFile().transcribe(
        "sample.wav",
        "large-v3",
        "auto",
        "auto",
        "",
        "transcribe",
        5,
        True,
        False,
        "",
        0.0,
    )

    assert result["ui"]["text"] == ("hello",)
    assert result["result"] == ("hello", "en", 1.0, "[]")
