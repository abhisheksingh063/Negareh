"""Tests for the optional Silero VAD backend.

The Silero model/loader is always stubbed: no model download, no network,
and the ``vad`` extra (silero-vad / onnxruntime) does not need to be
installed to run this suite.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tomllib
import types

from click.testing import CliRunner
import pytest

from negareh.cli import cli
from negareh.core import vad as vad_module
from negareh.core.audio import (
    TARGET_SAMPLE_RATE,
    chunks_from_speech_segments,
    write_wav_pcm16,
)
from negareh.core.engine import NegarehASREngine
from negareh.core.vad import (
    SileroVADUnavailableError,
    ensure_silero_vad_available,
    silero_speech_segments,
)


def _synthetic_silence_speech_silence(sr: int = TARGET_SAMPLE_RATE):
    """1s silence + 2s tone + 1s silence."""
    samples = [0.0] * sr
    samples += [0.35 * math.sin(2.0 * math.pi * 440.0 * (i / sr)) for i in range(2 * sr)]
    samples += [0.0] * sr
    return samples


def _energy_stub_loader(captured: dict):
    """Fake Silero loader: 'model' that finds non-silent runs, like the real
    get_speech_timestamps return shape (list of {'start','end'} in samples)."""

    def fake_get_speech_timestamps(waveform, model, **kwargs):
        captured.update(kwargs)
        captured["model"] = model
        # Frame-based energy (10 ms frames), like a real VAD's windowing,
        # so sine zero-crossings don't fragment the segment.
        frame = max(1, kwargs["sampling_rate"] // 100)
        segments = []
        start = None
        for i in range(0, len(waveform), frame):
            loud = max((abs(x) for x in waveform[i : i + frame]), default=0.0) > 0.01
            if loud and start is None:
                start = i
            elif not loud and start is not None:
                segments.append({"start": start, "end": i})
                start = None
        if start is not None:
            segments.append({"start": start, "end": len(waveform)})
        return segments

    return lambda: ("stub-model", fake_get_speech_timestamps)


def test_silero_excludes_leading_and_trailing_silence():
    sr = TARGET_SAMPLE_RATE
    samples = _synthetic_silence_speech_silence(sr)
    captured: dict = {}

    segments = silero_speech_segments(
        samples, sr, threshold=0.5, min_silence_ms=300, _loader=_energy_stub_loader(captured)
    )

    # Speech is 1.0s..3.0s; allow a few ms of sine zero-crossing slack.
    assert len(segments) == 1
    start, end = segments[0]
    assert sr <= start <= sr + sr // 100
    assert 3 * sr - sr // 100 <= end <= 3 * sr
    # Options are forwarded to Silero with sample (not second) timestamps.
    assert captured["sampling_rate"] == sr
    assert captured["threshold"] == 0.5
    assert captured["min_silence_duration_ms"] == 300
    assert captured["return_seconds"] is False


def test_silero_segment_conversion_clamps_and_merges():
    sr = TARGET_SAMPLE_RATE
    raw = [
        {"start": -100, "end": 1_000},
        {"start": 500, "end": 2_000},  # overlaps previous -> merged
        {"start": 3_000, "end": 2_500},  # invalid (end <= start) -> dropped
        (4_000, 10**9),  # tuple form, clamped to waveform length
    ]
    loader = lambda: ("stub-model", lambda waveform, model, **kwargs: raw)

    segments = silero_speech_segments([0.1] * (5 * sr), sr, _loader=loader)

    assert segments == [(0, 2_000), (4_000, 5 * sr)]


def test_silero_empty_waveform_never_loads_model():
    def exploding_loader():
        raise AssertionError("loader must not be called for empty input")

    assert silero_speech_segments([], TARGET_SAMPLE_RATE, _loader=exploding_loader) == []


def test_silero_rejects_unsupported_sample_rate_and_bad_options():
    loader = _energy_stub_loader({})
    with pytest.raises(ValueError, match="sample rates"):
        silero_speech_segments([0.1] * 100, 44_100, _loader=loader)
    with pytest.raises(ValueError, match="threshold"):
        silero_speech_segments([0.1] * 100, TARGET_SAMPLE_RATE, threshold=1.5, _loader=loader)
    with pytest.raises(ValueError, match="min_silence_ms"):
        silero_speech_segments([0.1] * 100, TARGET_SAMPLE_RATE, min_silence_ms=-1, _loader=loader)


def test_missing_vad_extra_error(monkeypatch):
    # ``None`` in sys.modules makes ``import silero_vad`` raise ImportError,
    # simulating an install without the ``vad`` extra.
    monkeypatch.setitem(sys.modules, "silero_vad", None)
    with pytest.raises(SileroVADUnavailableError, match=r"pip install 'negareh\[vad\]'"):
        silero_speech_segments([0.1] * TARGET_SAMPLE_RATE, TARGET_SAMPLE_RATE)


def test_chunks_from_speech_segments_excludes_silence_and_caps_max_chunk():
    sr = TARGET_SAMPLE_RATE
    samples = _synthetic_silence_speech_silence(sr)

    chunks = chunks_from_speech_segments(samples, [(sr, 3 * sr)], sample_rate=sr, max_chunk_s=20.0)
    assert len(chunks) == 1
    assert chunks[0].start_s == 1.0
    assert chunks[0].end_s == 3.0
    assert len(chunks[0].samples) == 2 * sr

    # A 50s speech segment is capped into 20s + 20s + 10s pieces.
    long_samples = [0.1] * (50 * sr)
    capped = chunks_from_speech_segments(
        long_samples, [(0, 50 * sr)], sample_rate=sr, max_chunk_s=20.0
    )
    assert [(c.start_s, c.end_s) for c in capped] == [(0.0, 20.0), (20.0, 40.0), (40.0, 50.0)]
    assert [c.index for c in capped] == [1, 2, 3]
    assert all(len(c.samples) <= 20 * sr for c in capped)


def test_engine_rejects_unknown_vad_backend():
    engine = NegarehASREngine(model_dir="./Model")
    with pytest.raises(ValueError, match="vad backend"):
        engine.transcribe_file("whatever.wav", vad="webrtc")


def test_cli_vad_option_help_and_missing_extra(tmp_path: Path, monkeypatch):
    runner = CliRunner()
    res_help = runner.invoke(cli, ["transcribe", "--help"])
    assert res_help.exit_code == 0
    assert "--vad" in res_help.output
    assert "rms" in res_help.output and "silero" in res_help.output
    assert "negareh[vad]" in res_help.output

    wav_file = tmp_path / "session.wav"
    write_wav_pcm16(wav_file, _synthetic_silence_speech_silence(), TARGET_SAMPLE_RATE)

    def missing_loader():
        raise SileroVADUnavailableError(
            "Silero VAD backend requires the optional 'vad' extra; "
            "install with pip install 'negareh[vad]'"
        )

    monkeypatch.setattr(vad_module, "_load_silero_vad", missing_loader)
    res = runner.invoke(cli, ["transcribe", str(wav_file), "--vad", "silero"])
    assert res.exit_code != 0
    assert "pip install 'negareh[vad]'" in res.output


def test_vad_extra_declared_and_not_mandatory():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]

    vad_extra = project["optional-dependencies"]["vad"]
    assert any(dep.startswith("silero-vad") for dep in vad_extra)
    assert any(dep.startswith("onnxruntime") for dep in vad_extra)
    assert any(dep.startswith("numpy") for dep in vad_extra)

    mandatory = " ".join(project["dependencies"]).lower()
    assert "silero" not in mandatory
    assert "onnxruntime" not in mandatory


def _stub_silero_module(captured: dict, *, onnx_available: bool = True):
    module = types.ModuleType("silero_vad")

    def load_silero_vad(onnx: bool = False):
        captured["onnx"] = onnx
        if onnx and not onnx_available:
            raise ImportError("onnxruntime is not installed")
        return "stub-model"

    def get_speech_timestamps(waveform, model, **kwargs):
        captured["waveform"] = waveform
        captured["model"] = model
        captured["kwargs"] = kwargs
        return [{"start": 0, "end": 2}]

    module.load_silero_vad = load_silero_vad
    module.get_speech_timestamps = get_speech_timestamps
    return module


def test_onnx_loader_does_not_import_torch(monkeypatch):
    captured: dict = {}
    monkeypatch.setitem(sys.modules, "silero_vad", _stub_silero_module(captured))
    # ``None`` in sys.modules makes ``import torch`` raise ImportError, so
    # the ONNX path succeeding proves Negareh never imports Torch on it.
    monkeypatch.setitem(sys.modules, "torch", None)

    model, get_speech_timestamps = vad_module._load_silero_vad()
    raw = get_speech_timestamps([0.1, -0.2], model, sampling_rate=TARGET_SAMPLE_RATE)

    assert captured["onnx"] is True
    assert raw == [{"start": 0, "end": 2}]
    try:
        import numpy as np
    except ImportError:
        assert captured["waveform"] == [0.1, -0.2]
    else:
        assert isinstance(captured["waveform"], np.ndarray)
        assert captured["waveform"].dtype == np.float32
        assert captured["waveform"].tolist() == pytest.approx([0.1, -0.2])


def test_torch_fallback_only_when_onnx_unavailable(monkeypatch):
    captured: dict = {}
    monkeypatch.setitem(
        sys.modules, "silero_vad", _stub_silero_module(captured, onnx_available=False)
    )
    torch_stub = types.ModuleType("torch")
    torch_stub.float32 = "float32"
    torch_stub.as_tensor = lambda waveform, dtype=None: ("tensor", list(waveform), dtype)
    monkeypatch.setitem(sys.modules, "torch", torch_stub)

    model, get_speech_timestamps = vad_module._load_silero_vad()
    get_speech_timestamps([0.1, -0.2], model, sampling_rate=TARGET_SAMPLE_RATE)

    assert captured["onnx"] is False  # fell back to the default (Torch) loader
    assert captured["waveform"] == ("tensor", [0.1, -0.2], "float32")


def test_ensure_silero_vad_available_presence_check(monkeypatch):
    monkeypatch.setitem(sys.modules, "silero_vad", types.ModuleType("silero_vad"))
    monkeypatch.setitem(sys.modules, "onnxruntime", types.ModuleType("onnxruntime"))
    monkeypatch.setitem(sys.modules, "torch", None)
    ensure_silero_vad_available()  # ONNX runtime present: no Torch needed

    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(SileroVADUnavailableError, match=r"negareh\[vad\]"):
        ensure_silero_vad_available()

    monkeypatch.setitem(sys.modules, "silero_vad", None)
    monkeypatch.setitem(sys.modules, "onnxruntime", types.ModuleType("onnxruntime"))
    with pytest.raises(SileroVADUnavailableError, match=r"negareh\[vad\]"):
        ensure_silero_vad_available()


def test_early_check_raises_before_decoding(tmp_path: Path, monkeypatch):
    monkeypatch.setitem(sys.modules, "silero_vad", None)
    engine = NegarehASREngine(model_dir="./Model")
    # A nonexistent/corrupt file would fail decoding; the missing-extra
    # error must surface first when vad="silero".
    with pytest.raises(SileroVADUnavailableError, match=r"pip install 'negareh\[vad\]'"):
        engine.transcribe_file(tmp_path / "does-not-exist.mp3", vad="silero")

    # The default RMS backend is untouched by the early check.
    with pytest.raises(Exception) as excinfo:
        engine.transcribe_file(tmp_path / "does-not-exist.mp3", vad="rms")
    assert not isinstance(excinfo.value, SileroVADUnavailableError)


def test_silero_onnx_numpy_waveform_end_to_end():
    """Integration: real silero-vad + ONNX, NumPy waveform in.

    Skipped unless the ``vad`` extra is installed. Proves the NumPy path
    end to end: upstream ``get_speech_timestamps`` casts non-tensor audio
    to a tensor before chunks reach ``OnnxWrapper`` (which calls
    ``x.dim()``), so no Torch tensor needs to be built in Negareh's code.
    """
    pytest.importorskip("silero_vad")
    pytest.importorskip("onnxruntime")
    np = pytest.importorskip("numpy")

    model, get_speech_timestamps = vad_module._load_silero_vad()
    waveform = np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32)  # 1s silence
    segments = get_speech_timestamps(
        waveform, model, sampling_rate=TARGET_SAMPLE_RATE
    )
    assert segments == []  # silence: ran end to end, no speech found
