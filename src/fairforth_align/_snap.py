"""Move word edges that face a pause to where the sound starts or stops.

A model trained on automatic labels starts a word after a pause a little early and ends a word
before a pause a little late, compared with hand-placed labels. Next to a pause the audio itself
says where the word is: the energy rises out of the pause's level and falls back to it. Only
edges with at least `gap` seconds of pause next to them (or the start and end of the audio)
are moved, and never by more than about 0.1 s.
"""
from __future__ import annotations

import numpy as np

RATE = 16000
HOP, WINDOW = 80, 160  # energy every 5 ms over 10 ms


def energy(samples):
    """Energy in dB; value k is centred at (k * HOP + WINDOW / 2) / RATE seconds."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.dtype.kind == "i" or np.abs(samples).max(initial=0) > 2:
        samples = samples / 32768.0
    frames = np.lib.stride_tricks.sliding_window_view(samples, WINDOW)[::HOP]
    return 10 * np.log10((frames ** 2).mean(1) + 1e-10)


def _index(seconds):
    return int(round((seconds * RATE - WINDOW / 2) / HOP))


def _time(index):
    return (index * HOP + WINDOW / 2) / RATE


def snap_start(level, start, pause_from, limit, rise=12.0, hold=4, back=0.12, forward=0.10):
    """First moment the energy stays `rise` dB above the pause before the word."""
    low = max(_index(max(start - back, pause_from)), 0)
    high = min(_index(min(start + forward, limit)), len(level) - hold - 1)
    quiet = level[max(_index(pause_from), 0):max(_index(start - 0.02), 1) + 1]
    floor = np.median(quiet) if len(quiet) >= 4 else np.percentile(level, 5)
    for k in range(low, high + 1):
        if (level[k:k + hold] > floor + rise).all():
            return _time(k) - WINDOW / 2 / RATE
    return start


def snap_end(level, end, pause_to, limit, fall=16.0, hold=4, back=0.10, forward=0.15):
    """Last moment the energy stays `fall` dB above the pause after the word."""
    high = min(_index(min(end + forward, pause_to)), len(level) - 1)
    low = max(_index(max(end - back, limit)), hold)
    quiet = level[min(_index(end + 0.02), len(level) - 2):min(_index(pause_to), len(level) - 1) + 1]
    floor = np.median(quiet) if len(quiet) >= 4 else np.percentile(level, 5)
    for k in range(high, low - 1, -1):
        if (level[k - hold + 1:k + 1] > floor + fall).all():
            return _time(k) + WINDOW / 2 / RATE
    return end


def snap(samples, times, rise=12.0, fall=16.0, gap=0.06, margin=20.0):
    """times: [(start, end), ...] in seconds, in order. Returns the same list with pause-facing edges moved."""
    level = energy(samples)
    duration = len(samples) / RATE
    # A gap that is not quiet is not a pause (a word's first letter can fire late): the next
    # word starts where the one before it ends.
    loud = np.percentile(level, 90)
    times = [tuple(t) for t in times]
    for i in range(len(times) - 1):
        a, b = times[i][1], times[i + 1][0]
        if b - a > gap + 1e-9:
            part = level[max(_index(a), 0):max(_index(b), 1)]
            if len(part) and np.percentile(part, 25) > loud - margin:
                times[i + 1] = (a, times[i + 1][1])
    out = []
    for i, (start, end) in enumerate(times):
        before = times[i - 1][1] if i else 0.0
        after = times[i + 1][0] if i + 1 < len(times) else duration
        middle = (start + end) / 2
        new_start, new_end = start, end
        if rise is not None and (i == 0 or start - before >= gap):
            new_start = snap_start(level, start, before, middle, rise)
        if fall is not None and (i == len(times) - 1 or after - end >= gap):
            new_end = snap_end(level, end, after, middle, fall)
        out.append((new_start, new_end))
    return out
