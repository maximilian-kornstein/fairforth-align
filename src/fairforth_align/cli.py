"""fairforth-align AUDIO TEXT [-f json|srt|vtt|tsv] [-o FILE]"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _stamp(seconds: float, comma: bool) -> str:
    ms = int(round(seconds * 1000))
    text = f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"
    return text.replace(".", ",") if comma else text


def _cues(lines: list[list], limit: int = 42) -> list[list]:
    """One subtitle per transcript line; long lines are cut at about `limit` characters."""
    cues = []
    for words in lines:
        cue: list = []
        for word in words:
            if cue and len(" ".join(w.text for w in cue)) + 1 + len(word.text) > limit:
                cues.append(cue)
                cue = []
            cue.append(word)
        if cue:
            cues.append(cue)
    return cues


def render(words: list, text: str, fmt: str, unit: str = "auto") -> str:
    from . import _core

    if fmt == "json":
        return json.dumps([{"text": w.text, "start": w.start, "end": w.end} for w in words], ensure_ascii=False, indent=1)
    if fmt == "tsv":
        return "\n".join(f"{w.start:.3f}\t{w.end:.3f}\t{w.text}" for w in words)
    lines, used = [], 0
    for line in text.splitlines():
        count = len(_core.split_units(line, unit))
        if count:
            lines.append(words[used:used + count])
            used += count
    blocks = []
    for n, cue in enumerate(_cues(lines), 1):
        joiner = "" if all(len(w.text) == 1 and _core.is_cjk(w.text) for w in cue) else " "
        span = f"{_stamp(cue[0].start, fmt == 'srt')} --> {_stamp(cue[-1].end, fmt == 'srt')}"
        blocks.append((f"{n}\n" if fmt == "srt" else "") + span + "\n" + joiner.join(w.text for w in cue))
    return ("WEBVTT\n\n" if fmt == "vtt" else "") + "\n\n".join(blocks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fairforth-align", description="Word timestamps for audio with a known transcript.")
    parser.add_argument("audio", help="audio file (wav, flac, ogg, mp3; other formats need ffmpeg)")
    parser.add_argument("text", help="a text file with the transcript, or the transcript itself")
    parser.add_argument("-f", "--format", choices=["json", "srt", "vtt", "tsv"], help="default: from the -o extension, else json")
    parser.add_argument("-o", "--output", help="write here instead of printing")
    parser.add_argument("--unit", choices=["auto", "word", "char"], default="auto")
    parser.add_argument("--model", help="Hub id or local folder (default: Fairforth/align-20m-v2)")
    parser.add_argument("--precision", choices=["int8", "float32"], default="int8")
    args = parser.parse_args(argv)

    from . import align

    text = open(args.text, encoding="utf-8").read() if os.path.isfile(args.text) else args.text
    extension = os.path.splitext(args.output or "")[1].lstrip(".")
    fmt = args.format or (extension if extension in ("srt", "vtt", "tsv") else "json")
    try:
        words = align(args.audio, text, unit=args.unit, model=args.model, precision=args.precision)
    except (ValueError, OSError) as error:
        print(f"fairforth-align: {error}", file=sys.stderr)
        return 1
    out = render(words, text, fmt, args.unit) + "\n"
    if args.output:
        open(args.output, "w", encoding="utf-8").write(out)
    else:
        sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
