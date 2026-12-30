"""Tests for the optional KenLM / pyctcdecode beam-search decoder (#1).

Everything runs offline with stub decoders: no pyctcdecode, no KenLM
model, no network.
"""

from __future__ import annotations

import pytest

from negareh.core import lm
from negareh.core.engine import NegarehASREngine
from negareh.core.lm import (
    LMDecoderUnavailableError,
    build_lm_decoder,
    decode_with_lm,
    ensure_lm_available,
    greedy_ctc_decode,
    labels_from_vocab,
)
from negareh.core.normalizer import load_vocab


def _logits_for(token_ids, vocab_size=40):
    """Synthetic one-hot logits peaking at each token id in turn."""
    frames = []
    for token_id in token_ids:
        frame = [-10.0] * vocab_size
        frame[token_id] = 0.0
        frames.append(frame)
    return frames


def test_labels_from_vocab_maps_blank_and_word_delimiter():
    vocab = load_vocab()
    labels = labels_from_vocab(vocab)
    assert len(labels) == len(vocab)
    assert labels[vocab["<pad>"]] == ""
    assert labels[vocab["|"]] == " "
    assert labels[vocab["س"]] == "س"
    assert labels[vocab["\u200c"]] == "\u200c"


def test_greedy_fallback_on_synthetic_logits():
    vocab = load_vocab()
    # سلام | دنیا, with a repeated token and blanks that must collapse/drop.
    ids = [vocab[t] for t in ["س", "س", "ل", "ا", "م", "|", "<pad>", "د", "ن", "ی", "ا"]]
    assert greedy_ctc_decode(_logits_for(ids), vocab) == "سلام دنیا"


def test_beam_search_hook_with_stub_decoder():
    vocab = load_vocab()
    seen = {}

    class StubDecoder:
        def decode(self, logits, beam_width=100):
            seen["logits"] = logits
            seen["beam_width"] = beam_width
            return "سلام<unk> دنیا"

    def factory(labels, kenlm_model_path=None):
        seen["labels"] = labels
        seen["kenlm_model_path"] = kenlm_model_path
        return StubDecoder()

    decoder = build_lm_decoder(vocab, "fa-4gram.binary", decoder_factory=factory)
    logits = _logits_for([vocab["س"], vocab["ل"]])
    text = decode_with_lm(logits, decoder, beam_width=25)

    assert text == "سلام دنیا"  # special token stripped
    assert seen["beam_width"] == 25
    assert seen["logits"] is logits
    assert seen["kenlm_model_path"] == "fa-4gram.binary"
    assert seen["labels"][vocab["<pad>"]] == ""
    assert seen["labels"][vocab["|"]] == " "


def test_missing_lm_extra_fails_fast_with_install_message(monkeypatch):
    monkeypatch.setattr(lm, "_module_available", lambda name: False)
    with pytest.raises(LMDecoderUnavailableError, match=r"negareh\[lm\]"):
        ensure_lm_available()
    with pytest.raises(LMDecoderUnavailableError, match=r"negareh\[lm\]"):
        build_lm_decoder(load_vocab(), "fa-4gram.binary")


def test_engine_defaults_to_greedy_and_validates_beam_width(tmp_path):
    engine = NegarehASREngine(model_dir=tmp_path)
    assert engine.lm_path is None
    assert engine._lm_decoder is None

    with pytest.raises(ValueError, match="beam_width"):
        NegarehASREngine(model_dir=tmp_path, lm_path="x.binary", beam_width=0)


def test_engine_missing_lm_extra_errors_before_decoding(tmp_path, monkeypatch):
    monkeypatch.setattr(lm, "_module_available", lambda name: False)
    engine = NegarehASREngine(model_dir=tmp_path, lm_path="fa-4gram.binary")
    # Nonexistent audio: the lm-extra error must surface first.
    with pytest.raises(LMDecoderUnavailableError, match=r"negareh\[lm\]"):
        engine.transcribe_file(tmp_path / "does-not-exist.wav")


def test_cli_transcribe_exposes_lm_options():
    from click.testing import CliRunner

    from negareh.cli import cli

    result = CliRunner().invoke(cli, ["transcribe", "--help"])
    assert result.exit_code == 0
    assert "--lm-path" in result.output
    assert "--beam-width" in result.output
