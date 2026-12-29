"""Optional Silero VAD speech segmentation.

This is an opt-in alternative to the default RMS silence-aware chunker in
:mod:`negareh.core.audio`. The ``silero-vad`` / ``onnxruntime`` / ``numpy``
dependencies live in the ``vad`` extra only and are imported lazily inside
the loader, so the default RMS path never needs them::

    pip install 'negareh[vad]'

ONNX first, Torch only as an explicit fallback: the loader asks
``silero-vad`` for its ONNX Runtime model and hands it a NumPy float32
waveform, and Negareh's own code never imports Torch on that path. Torch is
imported only if the ONNX model cannot be loaded (e.g. ``onnxruntime`` is
missing but Torch is installed via the ``asr`` extra).

Packaging caveat: this does not yet make ``negareh[vad]`` a Torch-free
*install*. The upstream ``silero-vad`` package currently declares Torch as
an unconditional dependency and imports it from its package ``__init__`` /
utilities, so pip may still pull Torch in and importing ``silero_vad`` may
still load it transitively. A truly Torch-free install would need the
Silero model vendored or downloaded and driven through ``onnxruntime``
directly, which is out of scope here; what this module guarantees is that
Negareh itself adds no Torch import on the ONNX path.

The model loader is a separate function (:func:`_load_silero_vad`) so tests
can stub it out: the test suite never downloads a model and never needs the
``vad`` extra installed. :func:`ensure_silero_vad_available` is a cheap
pre-flight check (no model load, no audio decoding) so a missing extra
fails fast, before any file is decoded.
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Any, Callable, List, Sequence, Tuple

# Silero VAD only supports 8 kHz and 16 kHz input.
SUPPORTED_SAMPLE_RATES = (8_000, 16_000)

MISSING_EXTRA_MESSAGE = (
    "Silero VAD backend requires the optional 'vad' extra; "
    "install with pip install 'negareh[vad]'"
)


class SileroVADUnavailableError(RuntimeError):
    """Raised when ``--vad silero`` is requested but the ``vad`` extra is missing."""


def _module_available(name: str) -> bool:
    """True if ``name`` looks importable, without importing it."""
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def ensure_silero_vad_available() -> None:
    """Fail fast if the ``vad`` extra is missing, before decoding any audio.

    Cheap presence check only: it imports nothing heavy and loads no model.
    The backend is usable when ``silero_vad`` is installed together with
    either ``onnxruntime`` (preferred ONNX path) or ``torch`` (fallback).
    Raises :class:`SileroVADUnavailableError` otherwise.
    """
    if not _module_available("silero_vad"):
        raise SileroVADUnavailableError(MISSING_EXTRA_MESSAGE)
    if not (_module_available("onnxruntime") or _module_available("torch")):
        raise SileroVADUnavailableError(MISSING_EXTRA_MESSAGE)


def _onnx_timestamps(get_speech_timestamps: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap Silero's timestamps callable for the ONNX path (no Torch).

    The waveform is passed as a NumPy float32 array when NumPy is available
    (it is part of the ``vad`` extra); without NumPy the plain sequence is
    passed through unchanged.
    """

    def _get_speech_timestamps(waveform: Sequence[float], vad_model: Any, **kwargs: Any) -> Any:
        try:
            import numpy as np
        except ImportError:
            return get_speech_timestamps(waveform, vad_model, **kwargs)
        return get_speech_timestamps(
            np.asarray(waveform, dtype=np.float32), vad_model, **kwargs
        )

    return _get_speech_timestamps


def _torch_timestamps(get_speech_timestamps: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap Silero's timestamps callable for the explicit Torch fallback."""
    import torch

    def _get_speech_timestamps(waveform: Sequence[float], vad_model: Any, **kwargs: Any) -> Any:
        tensor = torch.as_tensor(waveform, dtype=torch.float32)
        return get_speech_timestamps(tensor, vad_model, **kwargs)

    return _get_speech_timestamps


def _load_silero_vad() -> Tuple[Any, Callable[..., Any]]:
    """Import ``silero-vad`` and return ``(model, get_speech_timestamps)``.

    Prefers the ONNX Runtime model; Negareh's own code does not import
    Torch on that path and the waveform is handed over as NumPy. Torch is
    imported only as an explicit fallback when the ONNX model cannot be
    loaded (older ``silero-vad`` without the ``onnx`` argument, or
    ``onnxruntime`` unavailable while Torch is installed).
    """
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError as exc:
        raise SileroVADUnavailableError(MISSING_EXTRA_MESSAGE) from exc

    try:
        model = load_silero_vad(onnx=True)
    except (ImportError, TypeError):
        # Explicit Torch fallback: only reached when ONNX is unavailable.
        try:
            model = load_silero_vad()
            return model, _torch_timestamps(get_speech_timestamps)
        except ImportError as exc:
            raise SileroVADUnavailableError(MISSING_EXTRA_MESSAGE) from exc

    return model, _onnx_timestamps(get_speech_timestamps)


def _normalize_segments(raw: Any, num_samples: int) -> List[Tuple[int, int]]:
    """Convert Silero timestamp dicts/tuples to clamped, merged sample ranges."""
    segments: List[Tuple[int, int]] = []
    for item in raw or []:
        if isinstance(item, dict):
            start, end = item.get("start"), item.get("end")
        else:
            start, end = item
        if start is None or end is None:
            continue
        start_i = max(0, min(num_samples, int(start)))
        end_i = max(0, min(num_samples, int(end)))
        if end_i > start_i:
            segments.append((start_i, end_i))

    segments.sort()
    merged: List[Tuple[int, int]] = []
    for start, end in segments:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def silero_speech_segments(
    waveform: Sequence[float],
    sample_rate: int,
    threshold: float = 0.5,
    min_silence_ms: int = 300,
    *,
    _loader: Callable[[], Tuple[Any, Callable[..., Any]]] | None = None,
) -> List[Tuple[int, int]]:
    """Return Silero speech segments as ``(start_sample, end_sample)`` ranges.

    Leading/trailing (and interior) silence is excluded: only ranges the
    model classifies as speech are returned, in ascending order, clamped to
    the waveform length. ``_loader`` is injectable for tests so no model is
    downloaded and the ``vad`` extra need not be installed.
    """
    if sample_rate not in SUPPORTED_SAMPLE_RATES:
        raise ValueError(
            f"Silero VAD supports sample rates {SUPPORTED_SAMPLE_RATES}, got {sample_rate}. "
            "Resample to 16 kHz first (see extract_wav_16k_mono)."
        )
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be within [0.0, 1.0], got {threshold}.")
    if min_silence_ms < 0:
        raise ValueError(f"min_silence_ms must be >= 0, got {min_silence_ms}.")

    num_samples = len(waveform)
    if num_samples == 0:
        return []

    loader = _loader if _loader is not None else _load_silero_vad
    model, get_speech_timestamps = loader()
    raw = get_speech_timestamps(
        waveform,
        model,
        sampling_rate=sample_rate,
        threshold=threshold,
        min_silence_duration_ms=min_silence_ms,
        return_seconds=False,
    )
    return _normalize_segments(raw, num_samples)
