"""Comprehensive unit & integration test suite for Negareh (نگاره) Persian ASR."""

from __future__ import annotations

import math
from pathlib import Path
from click.testing import CliRunner

from negareh import PROVENANCE_EN, PROVENANCE_FA
from negareh.cli import cli
from negareh.core.audio import (
    TARGET_SAMPLE_RATE,
    TranscriptSegment,
    format_transcript,
    read_wav_pcm16,
    split_silence_aware,
    write_wav_pcm16,
)
from negareh.core.engine import inspect_architecture_config
from negareh.core.normalizer import (
    audit_vocab_coverage,
    compute_wer_cer,
    encode_ctc_text,
    greedy_ctc_decode,
    load_vocab,
    normalize_persian_text,
)
from negareh.data.prepare import split_manifest
from negareh.training.trainer import TrainConfig, build_training_plan


def test_provenance_and_architecture():
    assert "Supreme Council of Education" in PROVENANCE_EN
    assert "1399" in PROVENANCE_EN
    assert "شورای عالی آموزش و پرورش" in PROVENANCE_FA
    assert "۱۳۹۹" in PROVENANCE_FA

    arch = inspect_architecture_config()
    assert arch["num_feat_extract_layers"] == 7
    assert arch["num_hidden_layers"] == 24
    assert arch["hidden_size"] == 1024
    assert arch["downsample_factor"] == 320
    assert arch["frame_rate_hz"] == 50.0
    assert arch["persian_vocab_size"] == 40


def test_persian_normalizer_and_ctc_roundtrip():
    raw = "سلام! كشور ما در سال ۱۳۹۹، می‌خواهد هوشِ مصنوعی بومي بسازد."
    norm = normalize_persian_text(raw)
    assert "ک" in norm and "ك" not in norm
    assert "ی" in norm and "ي" not in norm
    assert "\u200c" in norm  # ZWNJ preserved

    vocab = load_vocab()
    assert len(vocab) == 40
    sample = "سلام نگاره هوش مصنوعی فارسی"
    ids = encode_ctc_text(sample, vocab)
    # Simulate CTC repeated frames + blanks (0)
    ctc_frames = []
    for tid in ids:
        ctc_frames.extend([0, tid, tid, 0])
    decoded = greedy_ctc_decode(ctc_frames, vocab)
    assert decoded == sample

    audit = audit_vocab_coverage([sample])
    assert audit["coverage_pct"] == 100.0
    assert audit["oov_chars"] == {}


def test_wer_cer_metrics():
    wer, cer = compute_wer_cer(["سلام بر ایران عزیز"], ["سلام بر ایران عزیز"])
    assert wer == 0.0 and cer == 0.0

    wer2, cer2 = compute_wer_cer(["جلسه شورای عالی آموزش و پرورش"], ["جلسه شورای عالی آموزش پرورش"])
    assert 0.0 < wer2 < 0.25
    assert 0.0 < cer2 < 0.15


def test_wav_io_and_silence_aware_chunking(tmp_path: Path):
    sr = TARGET_SAMPLE_RATE
    # Build 26s synthetic speech-silence-speech signal:
    # 0-11s tone, 11-12s silence, 12-26s tone
    samples = []
    for i in range(26 * sr):
        t = i / sr
        if 11.0 <= t <= 12.0:
            samples.append(0.0)
        else:
            samples.append(0.35 * math.sin(2.0 * math.pi * 440.0 * t))

    wav_file = tmp_path / "council_session.wav"
    write_wav_pcm16(wav_file, samples, sr)
    loaded, loaded_sr = read_wav_pcm16(wav_file)
    assert loaded_sr == sr
    assert len(loaded) == len(samples)

    chunks = split_silence_aware(loaded, sr, min_chunk_s=8.0, max_chunk_s=18.0, silence_dbfs=-35.0)
    assert len(chunks) == 2
    assert 10.9 <= chunks[0].end_s <= 12.2

    segs = [
        TranscriptSegment(1, 0.0, 5.25, "جلسه شورای عالی آموزش و پرورش", 0.96),
        TranscriptSegment(2, 5.25, 11.0, "مدل بومی نگاره سال هزار و سیصد و نود و نه", 0.94),
    ]
    assert "00:00:00,000 --> 00:00:05,250" in format_transcript(segs, "srt")
    assert "WEBVTT" in format_transcript(segs, "vtt")
    assert '"engine": "Negareh Persian ASR v2.0"' in format_transcript(segs, "json")


def test_manifest_split_and_training_plan(tmp_path: Path):
    manifest = tmp_path / "raw.csv"
    lines = ["wav,transcript"]
    for i in range(10):
        lines.append(f"/tmp/seg_{i}.wav,جلسه شورای عالی آموزش و پرورش شماره {i}")
    manifest.write_text("\n".join(lines), encoding="utf-8")

    res = split_manifest(manifest, tmp_path / "splits", val_ratio=0.2, test_ratio=0.1)
    assert res["total"] == 10
    assert res["train"] == 7 and res["val"] == 2 and res["test"] == 1

    cfg = TrainConfig(
        train_manifest=res["paths"]["train"],
        val_manifest=res["paths"]["val"],
        epochs=10,
        batch_size=2,
        grad_accum_steps=2,
    )
    plan = build_training_plan(cfg)
    assert plan["train_samples"] == 7
    assert plan["effective_batch_size"] == 4
    assert plan["total_optimizer_steps"] == 20


def test_cli_commands(tmp_path: Path):
    runner = CliRunner()
    res_info = runner.invoke(cli, ["info", "--show-vocab"])
    assert res_info.exit_code == 0
    assert "1399" in res_info.output
    assert "Supreme Council of Education" in res_info.output

    res_norm = runner.invoke(cli, ["normalize", "مدل بومي نگاره!"])
    assert res_norm.exit_code == 0
    assert "100.0%" in res_norm.output

    manifest = tmp_path / "train.csv"
    manifest.write_text("wav,transcript\n/tmp/a.wav,سلام نگاره\n/tmp/b.wav,آموزش و پرورش\n", encoding="utf-8")
    res_dry = runner.invoke(cli, ["train", "--train-manifest", str(manifest), "--dry-run"])
    assert res_dry.exit_code == 0
    assert "Dry-run validation complete" in res_dry.output
