"""Negareh Persian Speech Dataset Engineering: Parquet Extraction, Video Silence Splitting & Stratified Splits."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

from ..core.audio import (
    TARGET_SAMPLE_RATE,
    extract_wav_16k_mono,
    read_wav_pcm16,
    split_silence_aware,
    write_wav_pcm16,
)
from ..core.normalizer import audit_vocab_coverage, normalize_persian_text


def read_manifest(manifest_path: str | Path) -> List[Dict[str, str]]:
    """Load an ASR manifest from CSV, JSONL, or Excel (.xlsx) normalizing column names."""
    p = Path(manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"Manifest not found: {p}")

    rows: List[Dict[str, str]] = []
    suffix = p.suffix.lower()
    if suffix == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                rows.append(_coerce_row(obj))
    elif suffix == ".csv":
        with open(p, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(_coerce_row(r))
    elif suffix in (".xlsx", ".xls"):
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("Install pandas + openpyxl (`pip install -e '.[asr]'`) to read Excel manifests.") from exc
        df = pd.read_excel(p)
        for _, r in df.iterrows():
            rows.append(_coerce_row(r.to_dict()))
    else:
        raise ValueError(f"Unsupported manifest format '{suffix}'. Use .csv, .jsonl, or .xlsx.")
    return rows


def _coerce_row(raw: Dict[str, Any]) -> Dict[str, str]:
    wav = str(raw.get("wav") or raw.get("audio_path") or raw.get("path") or raw.get("file") or "").strip()
    transcript = str(raw.get("transcript") or raw.get("text") or raw.get("sentence") or "").strip()
    return {
        "wav": wav,
        "transcript": normalize_persian_text(transcript),
        "raw_transcript": transcript,
    }


def write_manifest_csv(rows: List[Dict[str, Any]], out_path: str | Path) -> Path:
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["wav", "transcript", "duration_s"]
    with open(dst, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "wav": r.get("wav", ""),
                "transcript": r.get("transcript", ""),
                "duration_s": r.get("duration_s", ""),
            })
    return dst


def prepare_from_media_dir(
    input_dir: str | Path,
    output_dir: str | Path,
    min_chunk_s: float = 8.0,
    max_chunk_s: float = 20.0,
    silence_dbfs: float = -38.0,
) -> Dict[str, Any]:
    """Extract 16 kHz mono WAV segments from council/educational videos or audio files using silence boundaries."""
    src = Path(input_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    media_exts = {".mp4", ".mkv", ".avi", ".mov", ".mp3", ".m4a", ".ogg", ".flac", ".wav"}

    manifest_rows: List[Dict[str, Any]] = []
    files_processed = 0

    for item in sorted(src.iterdir()):
        if not item.is_file() or item.suffix.lower() not in media_exts:
            continue
        files_processed += 1
        stem_dir = out / item.stem
        stem_dir.mkdir(parents=True, exist_ok=True)
        tmp_wav = extract_wav_16k_mono(item)
        try:
            samples, sr = read_wav_pcm16(tmp_wav)
            chunks = split_silence_aware(
                samples,
                sample_rate=sr,
                min_chunk_s=min_chunk_s,
                max_chunk_s=max_chunk_s,
                silence_dbfs=silence_dbfs,
            )
            for ch in chunks:
                seg_path = stem_dir / f"{item.stem}_seg_{ch.index:04d}.wav"
                write_wav_pcm16(seg_path, ch.samples, TARGET_SAMPLE_RATE)
                manifest_rows.append({
                    "wav": str(seg_path.resolve()),
                    "transcript": "",
                    "duration_s": round(ch.end_s - ch.start_s, 3),
                })
        finally:
            tmp_wav.unlink(missing_ok=True)

    manifest_path = write_manifest_csv(manifest_rows, out / "manifest.csv")
    return {
        "files_processed": files_processed,
        "segments_created": len(manifest_rows),
        "manifest_path": str(manifest_path),
    }


def split_manifest(
    manifest_path: str | Path,
    output_dir: str | Path,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 1399,
) -> Dict[str, Any]:
    """Normalize Persian transcripts, audit 40-token vocabulary coverage & create reproducible train/val/test CSVs."""
    rows = read_manifest(manifest_path)
    audit = audit_vocab_coverage([r["transcript"] for r in rows])

    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_test = max(1, int(round(n * test_ratio))) if n >= 3 and test_ratio > 0 else 0
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 and val_ratio > 0 else 0
    test_rows = shuffled[:n_test]
    val_rows = shuffled[n_test : n_test + n_val]
    train_rows = shuffled[n_test + n_val :]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    p_train = write_manifest_csv(train_rows, out / "train.csv")
    p_val = write_manifest_csv(val_rows, out / "val.csv")
    p_test = write_manifest_csv(test_rows, out / "test.csv")

    return {
        "total": n,
        "train": len(train_rows),
        "val": len(val_rows),
        "test": len(test_rows),
        "vocab_audit": audit,
        "paths": {"train": str(p_train), "val": str(p_val), "test": str(p_test)},
    }
