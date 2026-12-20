# Fairforth Align

[![PyPI](https://img.shields.io/pypi/v/fairforth-align)](https://pypi.org/project/fairforth-align/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maximilian-kornstein/fairforth-align/blob/main/examples/quickstart.ipynb)

Word timestamps for audio when you already have the text. A 20M-parameter model that puts two
thirds of word edges within 20 ms of a human's mark. [Try it in your browser](https://fairforth.ai) ·
[Model on Hugging Face](https://huggingface.co/Fairforth/align-20m-v2)

```bash
pip install fairforth-align
fairforth-align talk.mp3 talk.txt -o talk.srt
```

```python
from fairforth_align import align

for word in align("talk.mp3", "The words that are spoken."):
    print(word.start, word.end, word.text)
```

That is the whole interface. The first run downloads a 27 MB model.

- Runs on a plain CPU. No PyTorch, no GPU, no ffmpeg needed for WAV, FLAC, OGG and MP3.
- Fast: five minutes of audio in about three seconds on a 4-core machine.
- Many languages in their own script, with one model.
- Apache-2.0, model included.

## Output

`-o` picks the format from the file name: `.srt`, `.vtt`, `.tsv`, anything else is JSON.
Without `-o` it prints JSON:

```json
[{"text": "The", "start": 0.32, "end": 0.44}, ...]
```

Subtitles get one cue per line of your text file. Punctuation and capitals are kept as you
wrote them. Numbers and symbols get a time span too.

## Options

| | |
|---|---|
| `unit="word"` / `--unit word` | Always split on spaces. The default, `auto`, does that too, but gives Chinese and Japanese one timestamp per character. |
| `unit="char"` | One timestamp per character, for any language. |
| `precision="float32"` | The 82 MB model. Scores the same in our tests. |
| `Aligner()` | Load once, call many times: `aligner = Aligner(); aligner(audio, text)`. |
| `model="Fairforth/align-20m"` | The first model, as in version 0.1. |
| arrays | `align(samples, text, sample_rate=44100)` takes a numpy array instead of a file. |

## Accuracy

Share of word edges within 20 ms of the reference, and the median error.

| | Within 20 ms | Median |
|---|---|---|
| English, hand-timed (TIMIT sample, 128 sentences) | 66% | 13 ms |
| English read speech (LibriSpeech dev-clean, 40 clips, Montreal Forced Aligner times) | 79% | 10 ms |
| Conversational English (DoReCo) | 51% | 20 ms |
| Spontaneous speech in 3 languages the model never saw (DoReCo) | 45% | 24 ms |

The model has 20.4M parameters. Version 0.1 scored 39% on the first row. These sets also guided
development. Details and the training
recipe are on the [model page](https://huggingface.co/Fairforth/align-20m-v2).

## Good to know

- It adds timestamps to text you already have. For the words themselves, pair it with Whisper or
  any transcript.
- It works best when the text matches what is said.
- Memory and time grow with length: 35 minutes takes about 3 minutes and 1 GB.

## Run it anywhere

**No install** (with [uv](https://docs.astral.sh/uv/)):

```bash
uvx fairforth-align talk.mp3 talk.txt -o talk.srt
```

**GitHub Action**, to make subtitles in a workflow:

```yaml
- uses: maximilian-kornstein/fairforth-align@main
  with:
    audio: talk.mp3
    text: talk.txt
    output: talk.srt
```

**Docker:**

```bash
docker build -t fairforth-align https://github.com/maximilian-kornstein/fairforth-align.git
docker run --rm -v "$PWD:/work" fairforth-align talk.mp3 talk.txt -o talk.srt
```

**AI agents** (Claude Code, Codex, Cursor and others), as a skill:

```bash
npx skills add maximilian-kornstein/fairforth-align
```

**Notebook:** [open the quickstart in Colab](https://colab.research.google.com/github/maximilian-kornstein/fairforth-align/blob/main/examples/quickstart.ipynb).

**In a web page:** `import { loadAligner, decodeAudio, align } from "https://fairforth.ai/align/align.js"`.

## Also works in

WhisperX (`--align_model Fairforth/align-20m-v2`), with no code changes. For ctc-forced-aligner
use the first model (`--alignment_model Fairforth/align-20m`).
