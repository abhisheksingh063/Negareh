"""Optional Silero VAD speech segmentation.

This is an opt-in alternative to the default RMS silence-aware chunker in
:mod:`negareh.core.audio`. The ``silero-vad`` / ``onnxruntime`` dependencies
live in the ``vad`` extra only and are imported lazily inside the loader, so
the default RMS path never needs them::

    pip install 'negareh[vad]'

The model loader is a separate function (:func:`_load_silero_vad`) so tests
can stub it out: the test suite never downloads a model and never needs the
``vad`` extra installed.
"""

from __future__ import annotations

from typing import Any, Callable, List, Sequence, Tuple

# Silero VAD only supports 8 kHz and 16 kHz input.
SUPPORTED_SAMPLE_RATES = (8_000, 16_000)

MISSING_EXTRA_MESSAGE = (
    "Silero VAD backend requires the optional 'vad' extra; "
    "install with pip install 'negareh[vad]'"
)


class SileroVADUnavailableError(RuntimeError):
    """Raised when ``--vad silero`` is requested but the ``vad`` extra is missing."""


def _load_silero_vad() -> Tuple[Any, Callable[..., Any]]:
    """Import ``silero-vad`` and return ``(model, get_speech_timestamps)``.

    The returned timestamps callable accepts a plain sequence of float
    samples; converting to the 1-D float32 torch tensor Silero expects is
    handled here so callers (and test stubs) deal in plain sequences.
    """
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad
        import torch
    except ImportError as exc:
        raise SileroVADUnavailableError(MISSING_EXTRA_MESSAGE) from exc

    try:
        # Prefer the ONNX Runtime backend (the ``vad`` extra ships
        # onnxruntime); fall back to the default loader on older
        # silero-vad versions without the ``onnx`` argument, or when
        # onnxruntime is unavailable but torch is.
        model = load_silero_vad(onnx=True)
    except (ImportError, TypeError):
        try:
            model = load_silero_vad()
        except ImportError as exc:
            raise SileroVADUnavailableError(MISSING_EXTRA_MESSAGE) from exc

    def _get_speech_timestamps(waveform: Sequence[float], vad_model: Any, **kwargs: Any) -> Any:
        tensor = torch.as_tensor(waveform, dtype=torch.float32)
        return get_speech_timestamps(tensor, vad_model, **kwargs)

    return model, _get_speech_timestamps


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
