"""Negareh (نگاره) FastAPI Backend — Powers the Next.js Persian ASR & Training Studio."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import PROVENANCE_EN, PROVENANCE_FA, __version__
from .core.audio import format_transcript
from .core.engine import NegarehASREngine, inspect_architecture_config
from .core.normalizer import audit_vocab_coverage, compute_wer_cer, load_vocab, normalize_persian_text

load_dotenv()

app = FastAPI(
    title="Negareh (نگاره) Local Persian ASR & Training Studio API",
    version=__version__,
    description=PROVENANCE_EN,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = os.getenv("NEGAREH_MODEL_DIR", "./Model")
CHECKPOINT_PATH = os.getenv("NEGAREH_CHECKPOINT_PATH") or None
_ENGINE: Optional[NegarehASREngine] = None


class NormalizeRequest(BaseModel):
    text: str
    preserve_zwnj: bool = True


class WerRequest(BaseModel):
    references: List[str]
    hypotheses: List[str]


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "Negareh (نگاره) Local Persian ASR",
        "version": __version__,
        "model_dir_present": Path(MODEL_DIR).exists(),
        "offline_guaranteed": True,
    }


@app.get("/api/info")
async def api_info() -> Dict[str, Any]:
    return {
        "name": "Negareh (نگاره)",
        "version": __version__,
        "established_sh": 1399,
        "established_gregorian": "2020–2021",
        "commissioned_by_en": "Supreme Council of Education of Iran",
        "commissioned_by_fa": "شورای عالی آموزش و پرورش ایران",
        "provenance_en": PROVENANCE_EN,
        "provenance_fa": PROVENANCE_FA,
        "architecture": inspect_architecture_config(),
        "vocab": load_vocab(),
    }


@app.post("/api/normalize")
async def api_normalize(req: NormalizeRequest) -> Dict[str, Any]:
    normalized = normalize_persian_text(req.text, preserve_zwnj=req.preserve_zwnj)
    audit = audit_vocab_coverage([normalized])
    return {"original": req.text, "normalized": normalized, "vocab_audit": audit}


@app.post("/api/metrics")
async def api_metrics(req: WerRequest) -> Dict[str, Any]:
    wer, cer = compute_wer_cer(req.references, req.hypotheses)
    return {"wer": wer, "cer": cer, "wer_pct": round(wer * 100, 2), "cer_pct": round(cer * 100, 2)}


@app.post("/api/transcribe")
async def api_transcribe(file: UploadFile = File(...), fmt: str = "json") -> Dict[str, Any]:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = NegarehASREngine(MODEL_DIR, checkpoint_path=CHECKPOINT_PATH)
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(prefix="negareh_up_", suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)
    try:
        res = _ENGINE.transcribe_file(tmp_path)
        return {
            "duration_s": res.duration_s,
            "elapsed_s": res.elapsed_s,
            "rtf": res.rtf,
            "device": res.device,
            "full_text": res.full_text,
            "formatted": format_transcript(res.segments, fmt=fmt),
            "segments": [
                {"index": s.index, "start_s": s.start_s, "end_s": s.end_s, "text": s.text, "confidence": round(s.confidence, 4)}
                for s in res.segments
            ],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)
