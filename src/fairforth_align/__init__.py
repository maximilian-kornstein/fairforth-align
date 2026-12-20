"""Fairforth Align: word timestamps for audio with a known transcript.

    from fairforth_align import align
    for word in align("speech.mp3", "the words that are spoken"):
        print(word.start, word.end, word.text)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import _audio, _core, _snap

__version__ = "0.1.0"
__all__ = ["align", "Aligner", "Word"]

DEFAULT_MODEL = "Fairforth/align-20m"
WINDOW, CONTEXT = 30 * _audio.RATE, 2 * _audio.RATE  # long audio: 30 s windows with 2 s of context


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float

    def __iter__(self):
        return iter((self.text, self.start, self.end))


class Aligner:
    """Loads the model once. `Aligner()(audio, text)` aligns; reuse it for many files.

    model      a Hub id or a local folder holding config.json, vocab.json and onnx/
    precision  "int8" (27 MB, the default) or "float32" (82 MB)
    """

    max_pad = 0.1  # seconds of silence a word may take on each side

    def __init__(self, model: str | None = None, precision: str = "int8", threads: int | None = None):
        import onnxruntime

        model = model or os.environ.get("FAIRFORTH_ALIGN_MODEL", DEFAULT_MODEL)
        weights = {"int8": "onnx/model_int8.onnx", "float32": "onnx/model.onnx"}[precision]
        fetch = _local if os.path.isdir(model) else _from_hub
        config = json.load(open(fetch(model, "config.json"), encoding="utf-8"))
        vocab = json.load(open(fetch(model, "vocab.json"), encoding="utf-8"))
        self.vocab = {token.lower(): index for token, index in vocab.items()}
        self.blank = config["pad_token_id"]
        self.hop = int(np.prod(config["conv_stride"]))  # samples per output frame (320 = 20 ms)
        # A version 2 model marks the end of every word with a separator and has exact edges.
        self.separator = self.vocab.get("|") if config.get("fairforth_align_version", 1) >= 2 else None
        options = onnxruntime.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = onnxruntime.InferenceSession(fetch(model, weights), options, providers=["CPUExecutionProvider"])

    def _log_probs(self, samples: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Log-probabilities of the wanted vocabulary columns for every 20 ms frame."""
        if len(samples) < WINDOW:
            pieces, crop = [samples], None
        else:  # every window sees 2 s on each side; only its middle 30 s are kept
            count = -(-len(samples) // WINDOW)
            padded = np.zeros(count * WINDOW + 2 * CONTEXT, dtype=np.float32)
            padded[CONTEXT:CONTEXT + len(samples)] = samples
            pieces = [padded[i * WINDOW:(i + 1) * WINDOW + 2 * CONTEXT] for i in range(count)]
            crop = slice(CONTEXT // self.hop, (CONTEXT + WINDOW) // self.hop)
        out = []
        for piece in pieces:
            logits = self.session.run(None, {"input_values": piece[None, :]})[0][0]
            if crop:
                logits = logits[crop]
            logits = logits - logits.max(axis=1, keepdims=True)
            log_norm = np.log(np.exp(logits).sum(axis=1, keepdims=True))
            out.append((logits[:, columns] - log_norm).astype(np.float32))
        log_probs = np.concatenate(out)
        if crop:
            log_probs = log_probs[:-(-len(samples) // self.hop)]
        return log_probs

    def __call__(self, audio, text: str, unit: str = "auto", sample_rate: int | None = None) -> list[Word]:
        """Align `text` to `audio` and return one Word per unit, in order.

        audio        a file path, or a numpy array of samples together with `sample_rate`
        text         the transcript; line breaks and punctuation are kept in the output
        unit         "auto", "word" or "char" (see the README)
        """
        if isinstance(audio, (str, os.PathLike)):
            samples = _audio.load(os.fspath(audio))
        elif sample_rate is None:
            raise ValueError("pass sample_rate together with an array of samples")
        else:
            samples = _audio.resample(audio, sample_rate)
        if len(samples) < 400:
            raise ValueError("the audio is shorter than 25 ms")
        units, spaced = [], []  # spaced: the unit follows a space in the text
        for word in text.split():
            parts = _core.split_units(word, unit)
            units.extend(parts)
            spaced.extend([True] + [False] * (len(parts) - 1))
        return self._align_ids(samples, units, [_core.normalize(u, self.vocab) for u in units], spaced)

    def _align_ids(self, samples: np.ndarray, units: list[str], ids: list[list[int]],
                   spaced: list[bool] | None = None) -> list[Word]:
        if not any(ids):
            raise ValueError("the text has no characters this model can align")
        # Compact columns: the characters of this text, the blank, and a free wildcard ("star").
        # The star soaks up whatever comes before the first and after the last word, and stands
        # in for units with nothing to match (numbers, symbols) so they still get a time span.
        used = sorted({i for word in ids for i in word})
        column = {token: k for k, token in enumerate(used)}
        blank, star, sep = len(used), len(used) + 1, len(used) + 2
        extra = [] if self.separator is None else [self.separator]
        log_probs = self._log_probs(samples, np.array(used + [self.blank] + extra))
        emit = np.concatenate([log_probs[:, :blank + 1], np.zeros((len(log_probs), 1), dtype=np.float32),
                               log_probs[:, blank + 1:]], axis=1)
        labels, ranges, groups = [star], [], []  # groups: the units that share one range
        separators = []  # version 2: per range, the label of the separator after it (or None)
        for k, word in enumerate(ids):
            if not word and k and not ids[k - 1]:
                groups[-1].append(k)  # neighbouring unmatched units share one star
                continue
            if ranges and self.separator is not None:
                # the model writes a separator where the text has a space, except around
                # Chinese and Japanese characters
                marked = (spaced is None or spaced[k]) and not (_cjk_unit(units[k]) or _cjk_unit(units[groups[-1][-1]]))
                separators.append(len(labels) if marked else None)
                if marked:
                    labels.append(sep)
            ranges.append((len(labels), len(labels) + max(len(word), 1) - 1))
            groups.append([k])
            labels.extend([column[i] for i in word] or [star])
        labels.append(star)
        position = _core.viterbi(emit, np.array(labels), blank)
        if self.separator is None:
            times = _core.word_times(position, ranges, self.hop / _audio.RATE, self.max_pad)
        else:
            times = _core.separator_times(position, ranges, separators + [None], self.hop / _audio.RATE)
            times = _snap.snap(samples, times)
        duration = len(samples) / _audio.RATE
        words = []
        for (start, end), members in zip(times, groups):
            step = (end - start) / len(members)
            for n, k in enumerate(members):
                words.append(Word(units[k], round(min(start + n * step, duration), 3),
                                  round(min(start + (n + 1) * step, duration), 3)))
        return words


def _cjk_unit(unit: str) -> bool:
    return len(unit) == 1 and _core.is_cjk(unit)


def _local(folder: str, name: str) -> str:
    return os.path.join(folder, name)


def _from_hub(repo: str, name: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, name)


@lru_cache(maxsize=2)
def _shared(model: str | None, precision: str) -> Aligner:
    return Aligner(model, precision)


def align(audio, text: str, unit: str = "auto", sample_rate: int | None = None,
          model: str | None = None, precision: str = "int8") -> list[Word]:
    """Word timestamps for `audio` given its transcript `text`. The model loads on first use."""
    return _shared(model, precision)(audio, text, unit=unit, sample_rate=sample_rate)
