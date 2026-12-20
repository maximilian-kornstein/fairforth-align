---
name: fairforth-align
description: Get word-level timestamps or subtitles (SRT, VTT) for audio or video when the transcript is known. Use for captions, karaoke-style highlighting, cutting clips at word boundaries, or fixing rough timestamps from a speech-to-text model. Works for 60 languages, including Chinese and Japanese per character. Runs on the CPU in seconds, no GPU or API key.
---

# Fairforth Align

Give it audio and the matching text. It returns when each word is spoken.
It does not transcribe. If there is no transcript, make one first with any speech-to-text
tool, then align it here for accurate word times.

## Run it

No install step is needed with `uvx` (or use `pipx run`, or `pip install fairforth-align`):

```bash
uvx fairforth-align talk.mp3 transcript.txt -o talk.srt    # subtitles: a cue per line of the text file, long lines split
uvx fairforth-align talk.mp3 transcript.txt -o talk.vtt
uvx fairforth-align talk.mp3 "the words that are spoken"    # JSON on stdout
```

JSON output:

```json
[{"text": "The", "start": 0.32, "end": 0.44}, {"text": "words", "start": 0.44, "end": 0.80}]
```

In Python:

```python
from fairforth_align import align
words = align("talk.mp3", "The words that are spoken.")   # each has .text, .start, .end (seconds)
```

## Notes

- Input: wav, flac, ogg or mp3. For video or other formats, extract the audio first:
  `ffmpeg -i clip.mp4 -ac 1 -ar 16000 clip.wav`.
- Chinese and Japanese get one timestamp per character by default. `--unit word` splits on
  spaces; `--unit char` gives one timestamp per character in any language.
- The text should match what is said. Extra or missing sentences shift the timings near them.
- The first run downloads a 27 MB model. A 5-minute file takes about 3 seconds on 4 cores;
  35 minutes takes about 3 minutes and 1 GB of memory. Split longer audio.
- Punctuation and capitals are kept as written.
