"""Persian Acoustic Text Normalizer, 40-Token CTC Vocabulary & WER/CER Metrics."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Dict, List, Sequence, Tuple


DEFAULT_PERSIAN_VOCAB: Dict[str, int] = {
    "<pad>": 0,
    "<s>": 1,
    "</s>": 2,
    "<unk>": 3,
    "|": 4,
    "آ": 5,
    "ئ": 6,
    "ا": 7,
    "ب": 8,
    "ت": 9,
    "ث": 10,
    "ج": 11,
    "ح": 12,
    "خ": 13,
    "د": 14,
    "ذ": 15,
    "ر": 16,
    "ز": 17,
    "س": 18,
    "ش": 19,
    "ص": 20,
    "ض": 21,
    "ط": 22,
    "ظ": 23,
    "ع": 24,
    "غ": 25,
    "ف": 26,
    "ق": 27,
    "ل": 28,
    "م": 29,
    "ن": 30,
    "ه": 31,
    "و": 32,
    "پ": 33,
    "چ": 34,
    "ژ": 35,
    "ک": 36,
    "گ": 37,
    "ی": 38,
    "\u200c": 39,  # Half-space (ZWNJ / نیم‌فاصله)
}

_CHAR_MAP = str.maketrans({
    "ك": "ک",
    "ي": "ی",
    "ى": "ی",
    "ۀ": "ه",
    "ة": "ه",
    "أ": "ا",
    "إ": "ا",
    "ٱ": "ا",
    "ؤ": "و",
    "ء": "",
    "ـ": "",  # Kashida / tatweel
})

_DIACRITICS_RE = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_PUNCT_RE = re.compile(r"[.,!?;:«»\"'()\[\]{}\-_–—/\\@#$%^&*+=~`|؟،؛ـ…]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_MULTI_ZWNJ_RE = re.compile(r"\u200c+")


def load_vocab(vocab_path: str | Path | None = None) -> Dict[str, int]:
    """Load the Negareh 40-token Persian CTC vocabulary from disk or built-in defaults."""
    if vocab_path and Path(vocab_path).exists():
        return json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    default_cfg = Path(__file__).resolve().parents[2] / "config" / "vocab.json"
    if default_cfg.exists():
        return json.loads(default_cfg.read_text(encoding="utf-8"))
    return dict(DEFAULT_PERSIAN_VOCAB)


def normalize_persian_text(text: str, preserve_zwnj: bool = True) -> str:
    """Normalize arbitrary Persian/Arabic transcripts for Negareh CTC acoustic alignment."""
    if not text:
        return ""
    s = text.translate(_CHAR_MAP)
    s = _DIACRITICS_RE.sub("", s)
    s = _PUNCT_RE.sub(" ", s)
    if preserve_zwnj:
        s = _MULTI_ZWNJ_RE.sub("\u200c", s)
        s = re.sub(r"\s*\u200c\s*", "\u200c", s)
    else:
        s = s.replace("\u200c", " ")
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def audit_vocab_coverage(texts: Sequence[str], vocab: Dict[str, int] | None = None) -> Dict[str, object]:
    """Analyze how cleanly a Persian dataset maps onto Negareh's 40-token CTC alphabet."""
    v = vocab or load_vocab()
    allowed = set(v.keys()) | {" "}
    oov_counts: Dict[str, int] = {}
    total_chars = 0
    covered_chars = 0

    for t in texts:
        norm = normalize_persian_text(t)
        for ch in norm:
            total_chars += 1
            if ch in allowed:
                covered_chars += 1
            else:
                oov_counts[ch] = oov_counts.get(ch, 0) + 1

    return {
        "total_samples": len(texts),
        "total_chars": total_chars,
        "coverage_pct": round(100.0 * covered_chars / max(1, total_chars), 3),
        "oov_chars": dict(sorted(oov_counts.items(), key=lambda kv: kv[1], reverse=True)),
    }


def encode_ctc_text(text: str, vocab: Dict[str, int] | None = None) -> List[int]:
    """Encode normalized Persian text into Negareh CTC token IDs (space -> '|')."""
    v = vocab or load_vocab()
    unk_id = v.get("<unk>", 3)
    delim_id = v.get("|", 4)
    norm = normalize_persian_text(text)
    ids: List[int] = []
    for ch in norm:
        if ch == " ":
            ids.append(delim_id)
        else:
            ids.append(v.get(ch, unk_id))
    return ids


def greedy_ctc_decode(token_ids: Sequence[int], vocab: Dict[str, int] | None = None) -> str:
    """Collapse consecutive duplicate CTC tokens and remove blank/special tokens."""
    v = vocab or load_vocab()
    inv = {idx: tok for tok, idx in v.items()}
    pad_id = v.get("<pad>", 0)
    special = {pad_id, v.get("<s>", 1), v.get("</s>", 2), v.get("<unk>", 3)}

    out_chars: List[str] = []
    prev: int | None = None
    for tid in token_ids:
        if tid == prev:
            continue
        prev = tid
        if tid in special:
            continue
        tok = inv.get(tid, "")
        out_chars.append(" " if tok == "|" else tok)
    return _MULTI_SPACE_RE.sub(" ", "".join(out_chars)).strip()


def _levenshtein(ref: Sequence[str], hyp: Sequence[str]) -> int:
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        curr = [i]
        for j, hc in enumerate(hyp, 1):
            cost = 0 if rc == hc else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_wer_cer(references: Sequence[str], hypotheses: Sequence[str]) -> Tuple[float, float]:
    """Compute corpus-level Word Error Rate (WER) and Character Error Rate (CER) on normalized Persian."""
    w_edits, w_total = 0, 0
    c_edits, c_total = 0, 0
    for ref_raw, hyp_raw in zip(references, hypotheses):
        ref = normalize_persian_text(ref_raw)
        hyp = normalize_persian_text(hyp_raw)
        rw, hw = ref.split(), hyp.split()
        w_edits += _levenshtein(rw, hw)
        w_total += max(1, len(rw))
        c_edits += _levenshtein(list(ref), list(hyp))
        c_total += max(1, len(ref))
    return round(w_edits / max(1, w_total), 4), round(c_edits / max(1, c_total), 4)
