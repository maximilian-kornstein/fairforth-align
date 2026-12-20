"""Text preparation and CTC forced alignment in plain numpy."""
from __future__ import annotations

import math
import unicodedata

import numpy as np

NEG = np.float32(-1e30)
_APOSTROPHES = {"\u2019": "'", "\u2018": "'", "\u02bc": "'", "`": "'"}
_CJK = ("CJK", "HIRAGANA", "KATAKANA")


def is_cjk(char: str) -> bool:
    return unicodedata.name(char, "").startswith(_CJK)


def split_units(text: str, unit: str = "auto") -> list[str]:
    """Split a transcript into the units that get timestamps.

    "word": whitespace-separated words. "char": every non-space character.
    "auto": words, except that Chinese and Japanese text is split into characters.
    """
    if unit == "char":
        return [c for c in text if not c.isspace()]
    words = text.split()
    if unit == "word":
        return words
    units: list[str] = []
    for word in words:
        if any(is_cjk(c) for c in word):
            units.extend(c for c in word)
        else:
            units.append(word)
    return units


def normalize(unit: str, vocab: dict[str, int]) -> list[int]:
    """Token ids of one unit: its lower-cased letters and marks that the model knows.

    Punctuation is dropped. Digits are dropped too: the model hears numbers as words ("42" is
    said "forty-two"), so digits cannot be matched to the audio. A unit left with no tokens
    still gets a time span (see `Aligner`).
    """
    text = unicodedata.normalize("NFKC", unit).lower()
    chars = []
    for char in text:
        char = _APOSTROPHES.get(char, char)
        if char in vocab and (char == "'" or unicodedata.category(char)[0] in "LM"):
            chars.append(char)
    while chars and chars[0] == "'":
        chars.pop(0)
    while chars and chars[-1] == "'":
        chars.pop()
    return [vocab[c] for c in chars]


def viterbi(emit: np.ndarray, tokens: np.ndarray, blank: int) -> np.ndarray:
    """Best CTC path. Returns, per frame, the index into `tokens` being spoken, or -1 for blank.

    emit    (frames, columns) float32 log-probabilities
    tokens  (labels,) column index of each label, in order
    blank   column index of the CTC blank
    Memory stays small on long audio: the forward pass keeps one score vector every ~sqrt(frames)
    frames and the backward pass recomputes one block at a time.
    """
    frames, labels = emit.shape[0], len(tokens)
    repeats = int(np.sum(tokens[1:] == tokens[:-1]))
    if frames < labels + repeats:
        raise ValueError(f"the audio is too short for this text ({frames} frames of 20 ms for {labels} characters)")
    states = 2 * labels + 1
    cols = np.full(states, blank, dtype=np.int64)
    cols[1::2] = tokens
    can_skip = np.zeros(states, dtype=bool)
    can_skip[3::2] = tokens[1:] != tokens[:-1]

    def step(alpha: np.ndarray, t: int):
        from_prev = np.empty_like(alpha)
        from_prev[0] = NEG
        from_prev[1:] = alpha[:-1]
        from_skip = np.full_like(alpha, NEG)
        from_skip[2:] = np.where(can_skip[2:], alpha[:-2], NEG)
        back = np.zeros(states, dtype=np.uint8)
        best = alpha.copy()
        better = from_prev > best
        best[better] = from_prev[better]
        back[better] = 1
        better = from_skip > best
        best[better] = from_skip[better]
        back[better] = 2
        return best + emit[t, cols], back

    block = max(64, int(math.sqrt(frames)))
    alpha = np.full(states, NEG, dtype=np.float32)
    alpha[0] = emit[0, cols[0]]
    alpha[1] = emit[0, cols[1]]
    checkpoints = {0: alpha}
    for t in range(1, frames):
        alpha, _ = step(alpha, t)
        if t % block == 0:
            checkpoints[t] = alpha
    state = states - 1 if alpha[states - 1] >= alpha[states - 2] else states - 2
    if alpha[state] <= NEG / 2:
        raise ValueError("this text cannot be aligned to this audio")

    path = np.empty(frames, dtype=np.int64)
    end = frames  # frames [start, end) are traced in this round
    for start in sorted(checkpoints, reverse=True):
        alpha = checkpoints[start]
        backs = []
        for t in range(start + 1, end):
            alpha, back = step(alpha, t)
            backs.append(back)
        for t in range(end - 1, start, -1):
            path[t] = state
            state -= int(backs[t - start - 1][state])
        path[start] = state
        end = start + 1  # the step into `start` is recomputed from the checkpoint before it
    return np.where(path % 2 == 1, (path - 1) // 2, -1)


def word_times(position: np.ndarray, ranges: list[tuple[int, int]], stride: float,
               max_pad: float | None = None) -> list[tuple[float, float]]:
    """Start and end of each word in seconds.

    position  per frame, the label index being spoken or -1 (from `viterbi`)
    ranges    per word, (first label index, last label index)
    max_pad   the most silence, in seconds, that a word may take on each side (None: no limit)
    A word runs from its first to its last character. Silence between two words is split in the
    middle. A word never starts before the one before it ends.
    """
    spoken = np.flatnonzero(position >= 0)
    labels = position[spoken]
    first = spoken[np.searchsorted(labels, np.arange(labels[-1] + 1), side="left")]
    last = spoken[np.searchsorted(labels, np.arange(labels[-1] + 1), side="right") - 1]
    limit = None if max_pad is None else int(round(max_pad / stride))
    times: list[tuple[float, float]] = []
    previous_end = 0.0
    for a, b in ranges:
        start_frame, end_frame = first[a], last[b]
        gap_start, gap_end = last[a - 1] + 1, start_frame - 1
        if gap_end >= gap_start:
            padded = (gap_start + gap_end) // 2
            start_frame = padded if limit is None else max(padded, start_frame - limit)
        gap_start, gap_end = end_frame + 1, first[b + 1] - 1
        if gap_end >= gap_start:
            padded = (gap_start + gap_end) // 2
            end_frame = padded if limit is None else min(padded, end_frame + limit)
        start = max(float(start_frame) * stride, previous_end)
        end = float(end_frame + 1) * stride
        times.append((start, end))
        previous_end = end
    return times


def separator_times(position: np.ndarray, ranges: list[tuple[int, int]], separators: list[int | None],
                    stride: float, join: float = 0.06) -> list[tuple[float, float]]:
    """Start and end of each word in seconds, for a model that marks word ends with a separator.

    position    per frame, the label index being spoken or -1 (from `viterbi`)
    ranges      per word, (first label index, last label index)
    separators  per word, the label index of the separator after it, or None
    A word starts on the first frame of its first character and ends on the first frame of its
    separator. A separator of one frame that touches the next word is a boundary in the middle
    of that frame. A silence of at most `join` seconds after a separator belongs to the next
    word. A word without a separator ends where the next one starts (the last word: after its
    last character).
    """
    spoken = np.flatnonzero(position >= 0)
    labels = position[spoken]
    index = np.arange(labels[-1] + 1)
    first = spoken[np.searchsorted(labels, index, side="left")]
    last = spoken[np.searchsorted(labels, index, side="right") - 1]
    count = len(ranges)
    starts = [float(first[a]) for a, _ in ranges]
    ends = []
    for i, ((_, b), separator) in enumerate(zip(ranges, separators)):
        if separator is not None:
            ends.append(float(first[separator]))
        else:
            ends.append(starts[i + 1] if i + 1 < count else float(last[b] + 1))
    for i in range(count - 1):
        separator = separators[i]
        if separator is None:
            continue
        gap = starts[i + 1] - ends[i]
        if gap == 1 and last[separator] == first[separator]:
            ends[i] += 0.5
            starts[i + 1] = ends[i]
        elif 0 < gap * stride <= join + 1e-9:
            starts[i + 1] = ends[i]
    return [(a * stride, max(a, b) * stride) for a, b in zip(starts, ends)]
