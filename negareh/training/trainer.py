"""Negareh Wav2Vec2-CTC Fine-Tuning & Training Pipeline (PyTorch + AMP + Cosine LR + Best-WER Checkpointing)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from ..core.audio import TARGET_SAMPLE_RATE, read_wav_pcm16
from ..core.normalizer import compute_wer_cer, normalize_persian_text
from ..data.prepare import read_manifest


@dataclass
class TrainConfig:
    train_manifest: str
    val_manifest: Optional[str] = None
    base_model: str = "masoudmzb/wav2vec2-xlsr-multilingual-53-fa"
    resume_checkpoint: Optional[str] = None
    output_dir: str = "./checkpoints/negareh-run"
    epochs: int = 20
    batch_size: int = 4
    grad_accum_steps: int = 4
    learning_rate: float = 1e-4
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    freeze_feature_encoder: bool = True
    gradient_checkpointing: bool = True
    fp16: bool = True
    max_audio_sec: float = 20.0
    seed: int = 1399


def build_training_plan(cfg: TrainConfig) -> Dict[str, Any]:
    """Validate manifests and produce a deterministic pre-flight training plan (works on CPU without GPU)."""
    train_rows = read_manifest(cfg.train_manifest)
    val_rows = read_manifest(cfg.val_manifest) if cfg.val_manifest else []
    eff_batch = cfg.batch_size * cfg.grad_accum_steps
    steps_per_epoch = max(1, math.ceil(len(train_rows) / max(1, eff_batch)))
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = int(round(total_steps * cfg.warmup_ratio))

    return {
        "config": asdict(cfg),
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "effective_batch_size": eff_batch,
        "steps_per_epoch": steps_per_epoch,
        "total_optimizer_steps": total_steps,
        "warmup_steps": warmup_steps,
        "loss": "CTCLoss(zero_infinity=True, reduction='mean')",
        "scheduler": "CosineAnnealingWithLinearWarmup",
    }


def run_training(cfg: TrainConfig) -> Dict[str, Any]:
    """Execute full PyTorch Wav2Vec2-CTC fine-tuning with AMP, live WER/CER validation & Best-WER checkpointing."""
    try:
        import numpy as np
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    except ImportError as exc:
        raise RuntimeError("Install full ASR dependencies (`pip install -e '.[asr]'`) to run training.") from exc

    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.fp16 and device.type == "cuda")

    train_rows = [r for r in read_manifest(cfg.train_manifest) if Path(r["wav"]).exists() and r["transcript"]]
    val_rows = [r for r in read_manifest(cfg.val_manifest) if Path(r["wav"]).exists() and r["transcript"]] if cfg.val_manifest else []
    if not train_rows:
        raise ValueError("No valid training rows found (verify WAV file paths and non-empty transcripts).")

    processor = Wav2Vec2Processor.from_pretrained(cfg.base_model)
    model = Wav2Vec2ForCTC.from_pretrained(cfg.base_model, ctc_zero_infinity=True)

    if cfg.resume_checkpoint and Path(cfg.resume_checkpoint).exists():
        state = torch.load(cfg.resume_checkpoint, map_location="cpu")
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state, strict=False)

    if cfg.freeze_feature_encoder:
        model.freeze_feature_encoder()
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    model.to(device)
    max_samples = int(cfg.max_audio_sec * TARGET_SAMPLE_RATE)

    class _PersianSpeechDataset(Dataset):
        def __init__(self, items: List[Dict[str, str]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> Dict[str, Any]:
            row = self.items[idx]
            samples, _ = read_wav_pcm16(row["wav"])
            if len(samples) > max_samples:
                samples = samples[:max_samples]
            return {
                "audio": np.asarray(samples, dtype=np.float32),
                "transcript": normalize_persian_text(row["transcript"]),
            }

    def _collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        audios = [b["audio"] for b in batch]
        texts = [b["transcript"] for b in batch]
        inputs = processor(audios, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt", padding=True)
        labels_batch = processor(text=texts, return_tensors="pt", padding=True)
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        return {
            "input_values": inputs.input_values,
            "attention_mask": inputs.get("attention_mask"),
            "labels": labels,
            "texts": texts,
        }

    train_loader = DataLoader(_PersianSpeechDataset(train_rows), batch_size=cfg.batch_size, shuffle=True, collate_fn=_collate)
    val_loader = DataLoader(_PersianSpeechDataset(val_rows), batch_size=cfg.batch_size, shuffle=False, collate_fn=_collate) if val_rows else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    total_steps = max(1, math.ceil(len(train_loader) / max(1, cfg.grad_accum_steps)) * cfg.epochs)
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history: List[Dict[str, Any]] = []
    best_wer = float("inf")

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0

        for step_idx, batch in enumerate(train_loader, 1):
            iv = batch["input_values"].to(device)
            am = batch["attention_mask"].to(device) if batch["attention_mask"] is not None else None
            lbl = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(input_values=iv, attention_mask=am, labels=lbl)
                loss = out.loss / cfg.grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += float(out.loss.item())

            if step_idx % cfg.grad_accum_steps == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

        avg_loss = running_loss / max(1, len(train_loader))
        val_wer, val_cer = None, None
        if val_loader is not None:
            model.eval()
            refs, hyps = [], []
            with torch.no_grad():
                for batch in val_loader:
                    iv = batch["input_values"].to(device)
                    logits = model(input_values=iv).logits
                    preds = torch.argmax(logits, dim=-1)
                    decoded = processor.batch_decode(preds, skip_special_tokens=True)
                    refs.extend(batch["texts"])
                    hyps.extend(decoded)
            val_wer, val_cer = compute_wer_cer(refs, hyps)

        rec = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "val_wer": val_wer,
            "val_cer": val_cer,
            "lr": round(scheduler.get_last_lr()[0], 8),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        history.append(rec)

        # Save best checkpoint
        if val_wer is not None and val_wer < best_wer:
            best_wer = val_wer
            torch.save(model.state_dict(), out_dir / "best_model.pth")
            model.save_pretrained(out_dir / "hf_best")
            processor.save_pretrained(out_dir / "hf_best")

    torch.save(model.state_dict(), out_dir / f"model_epoch_{cfg.epochs}.pth")
    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"output_dir": str(out_dir), "best_wer": best_wer if best_wer < 1e9 else None, "history": history}
