"""Offline tests: no model download."""
import numpy as np
import pytest

from fairforth_align import _core
from fairforth_align.cli import render
from fairforth_align import Word

VOCAB = {c: i for i, c in enumerate("abcdefghijklmnopqrstuvwxyz'", start=5)}


def brute_force(emit, tokens, blank):
    """Best CTC path by plain dynamic programming with a full back-pointer table."""
    frames, states = emit.shape[0], 2 * len(tokens) + 1
    cols = [blank if s % 2 == 0 else tokens[s // 2] for s in range(states)]
    score = np.full((frames, states), -np.inf)
    back = np.zeros((frames, states), dtype=int)
    score[0, 0], score[0, 1] = emit[0, cols[0]], emit[0, cols[1]]
    for t in range(1, frames):
        for s in range(states):
            options = [(score[t - 1, s], 0)]
            if s >= 1:
                options.append((score[t - 1, s - 1], 1))
            if s >= 2 and s % 2 == 1 and cols[s] != cols[s - 2]:
                options.append((score[t - 1, s - 2], 2))
            best = max(options, key=lambda o: (o[0], -o[1]))
            score[t, s], back[t, s] = best[0] + emit[t, cols[s]], best[1]
    s = states - 1 if score[-1, -1] >= score[-1, -2] else states - 2
    path = []
    for t in range(frames - 1, -1, -1):
        path.append(s)
        s -= back[t, s]
    path = np.array(path[::-1])
    return np.where(path % 2 == 1, (path - 1) // 2, -1)


@pytest.mark.parametrize("frames", [12, 70, 300, 5000])
def test_viterbi_matches_brute_force(frames):
    rng = np.random.default_rng(frames)
    emit = np.log(rng.dirichlet(np.ones(6), size=frames)).astype(np.float32)
    tokens = rng.integers(1, 6, size=max(3, frames // 9))
    assert np.array_equal(_core.viterbi(emit, tokens, 0), brute_force(emit, tokens, 0))


def test_viterbi_rejects_too_little_audio():
    emit = np.zeros((3, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="too short"):
        _core.viterbi(emit, np.array([1, 1, 2]), 0)


def test_normalize():
    ids = lambda text: "".join(next(c for c, i in VOCAB.items() if i == k) for k in _core.normalize(text, VOCAB))
    assert ids("Hello,") == "hello"
    assert ids("It\u2019s") == "it's"
    assert ids("'quoted'") == "quoted"
    assert ids("42") == "" and ids("\u2014") == ""
    assert ids("well-known") == "wellknown"


def test_split_units():
    assert _core.split_units("one  two\nthree") == ["one", "two", "three"]
    assert _core.split_units("\u4f60\u597d ok") == ["\u4f60", "\u597d", "ok"]
    assert _core.split_units("a b", "char") == ["a", "b"]


def test_word_times_split_and_cap():
    #           star  -   a   a   -   -   -   -   -   -   b   -  star
    position = np.array([0, -1, 1, 1, -1, -1, -1, -1, -1, -1, 2, -1, 3])
    ranges = [(1, 1), (2, 2)]
    assert _core.word_times(position, ranges, 0.02) == [(0.02, 0.14), (0.14, 0.24)]
    capped = _core.word_times(position, ranges, 0.02, max_pad=0.04)
    assert capped == [(0.02, 0.12), (0.16, 0.24)]


def test_render_srt_and_vtt():
    words = [Word("Hello", 0.0, 0.5), Word("world.", 0.5, 1.0), Word("Bye", 61.2, 61.9)]
    srt = render(words, "Hello world.\nBye", "srt")
    assert srt == "1\n00:00:00,000 --> 00:00:01,000\nHello world.\n\n2\n00:01:01,200 --> 00:01:01,900\nBye"
    assert render(words, "Hello world.\nBye", "vtt").startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHello world.")
