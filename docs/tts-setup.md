# Piper TTS setup (verified)

This records what was actually run and observed while verifying the Piper
toolchain for zone-narration audio generation. All commands were run from the
repository root, on x86_64 Ubuntu 26.04 (not the target Raspberry Pi), using
`.venv/bin/python` / `.venv/bin/piper`.

## Install

piper-tts is not in `requirements.txt` - it has no wheel for 32-bit
Raspberry Pi OS, and an unconditional dependency there would break
`pip install -r requirements.txt` for the whole application on that
platform, not just narration. It lives in its own optional file instead:

```bash
uv pip install --python .venv/bin/python -r requirements-tts.txt
```

This installs the same `piper-tts>=1.7.0,<2.0` pinned there. The verification
below was run against `piper-tts==1.7.0`, which pulled in
`onnxruntime==1.29.0` and `pathvalidate==3.3.1`. `.venv/bin/piper` is a
console-script entry point (not on `PATH`; must be invoked as
`.venv/bin/piper`).

A fresh clone omits generated narration. Existing recordings and locally
generated WAVs play without Piper. Pre-generate on a build machine and
copy the results to the Pi. A missing voice or executable leaves only
the unavailable clips silent.

```bash
.venv/bin/python -c "import piper; print('piper module OK')"
which piper || ls .venv/bin/piper
```

Both succeeded: the module imports, and `.venv/bin/piper` exists (`which
piper` reports nothing because `.venv/bin` is not on `PATH`, which is
expected).

piper-tts 1.7.0 is GPL-3.0-or-later and publishes a `manylinux_2_17_aarch64`
wheel, so it installs the same way on 64-bit Raspberry Pi OS. **A 32-bit
Raspberry Pi OS is not covered by this wheel** and would need a standalone
piper binary instead (not verified here — no 32-bit target was available).

## Deployment and licensing

Run `python -m src.tts.generate_audio --input1 models/SolarSystem/SolarSystem.json`
from the repository root after installing the voice. Use `--piper-bin` and
`--voices-dir` for separate installations. Keep the model's relative audio
directory structure when copying. Use `--force` after text changes.

At runtime, `TTSConfig.RUNTIME_FALLBACK = False` disables synthesis while
keeping existing clips available. With fallback enabled, one background
thread runs one process per missing clip, with a 60-second timeout per clip.
On Linux it requests lower priority via `nice` when available. Thread
limits for OpenMP and OpenBLAS reduce contention. Measure actual CPU load
on the deployment device. The audio worker loads completed clips between
commands. A pending overview can play on completion. Request zone details
again if the clip was unavailable. Shutdown cancels the active child.
Synthesis checks the WAV header, PCM frame count and declared data bounds
before atomic replacement. Runtime never rewrites model JSON.

Piper TTS is a separate GPL-3.0-or-later executable. Its process boundary
isolates ONNX Runtime from MediaPipe. It does **not** establish license
compatibility. Before distributing software or device images, review the
exact Piper version, its bundled phonemizer, ONNX Runtime and other
dependencies, including applicable notices and corresponding source
obligations. Review voice weights, datasets and generated audio separately.
The [Ukrainian model card](https://huggingface.co/rhasspy/piper-voices/blob/main/uk/uk_UA/ukrainian_tts/medium/MODEL_CARD)
lists CC0 for the dataset. That statement alone does not license the entire
deployment. Keep the applicable license files with redistributed components.

## Download the voice

```bash
mkdir -p models/tts_voices
BASE=https://huggingface.co/rhasspy/piper-voices/resolve/main/uk/uk_UA/ukrainian_tts/medium
curl -L -o models/tts_voices/uk_UA-ukrainian_tts-medium.onnx      "$BASE/uk_UA-ukrainian_tts-medium.onnx"
curl -L -o models/tts_voices/uk_UA-ukrainian_tts-medium.onnx.json "$BASE/uk_UA-ukrainian_tts-medium.onnx.json"
```

Result: `uk_UA-ukrainian_tts-medium.onnx` is 76,735,663 bytes (76.7 MB, as
expected) and `uk_UA-ukrainian_tts-medium.onnx.json` is 2,002 bytes.

**Chosen voice: `uk_UA-ukrainian_tts-medium`, speaker `tetiana`, with stress
marks.** The user chose it by listening on 2026-12-18. The comparison had the
same phrase from:

- this voice with each of its speakers `lada`, `mykyta` and `tetiana`, with
  and without stress marks;
- `uk_UA-tetiana-high`, `uk_UA-mykyta-high`, `uk_UA-oleksa-high` and
  `uk_UA-lada-medium`.

The four separate voices use espeak phonemes. espeak puts its own stress,
sometimes wrongly (`хрещати́к`), and ignores stress marks in the text.

## Stress marks

This voice reads letters, not phonemes. It was trained on text with a stress
mark (U+0301) after each stressed vowel. Without marks it guesses the stress
and often guesses wrongly. The engine marks stress with the dictionary from
[ukrainian-word-stress](https://github.com/lang-uk/ukrainian-word-stress)
(MIT license for the code). The source of the dictionary data is not stated
there, so review it before redistribution.

A plain install of the package also installs Stanza and PyTorch, which are
too large for the Pi. Install it without them:

```bash
uv pip install --python .venv/bin/python --no-deps ukrainian-word-stress==2.1.0
uv pip install --python .venv/bin/python marisa-trie
```

- Stress is marked only for Ukrainian voices whose `.onnx.json` has
  `phoneme_type: text` and U+0301 in `phoneme_id_map`.
- The engine uses only the dictionary. It never loads Stanza.
- Words with two readings (`замок`, `поверх`) stay unmarked, and the voice
  guesses. To fix one, write the mark in the text yourself: `за́мок`. The
  engine keeps marks that the author wrote.
- When a word has two allowed stresses (`по́ми́лка`), the engine keeps the
  first mark.
- Without the package, synthesis works as before, without marks.
- `marisa-trie` has wheels for 64-bit Raspberry Pi OS with Python 3.11–3.13.
  Installation on a Raspberry Pi 4 is not verified.

`TTSConfig.SPEAKER` names the speaker. A voice without that name in its
`speaker_id_map` uses its first speaker.

Usable clips are reused. To hear the new speaker and stress in a native map,
move its generated `tts/*.wav` clips away and run the generator again. Do not
use `--force` for this on a map with recordings: it points the JSON at
synthesized clips instead of the recordings. Cached `.camio` speech is made again once,
because the speaker and the presence of the package are part of the cache key.

`models/tts_voices/` is gitignored (see `.gitignore`), so the `.onnx` file
was **not** committed here — only this document.

## Other languages

A map can name its language in the model field `lang`, or in `metadata.lang` of a
`.camio` package. `TTSConfig.LANGUAGE_VOICES` maps the first part of the tag to a
voice: `en-GB` and `en-US` use `en_US-ljspeech-medium`. Install it with:

```bash
BASE=https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/ljspeech/medium
curl -L -o models/tts_voices/en_US-ljspeech-medium.onnx      "$BASE/en_US-ljspeech-medium.onnx"
curl -L -o models/tts_voices/en_US-ljspeech-medium.onnx.json "$BASE/en_US-ljspeech-medium.onnx.json"
```

The `.onnx` file is about 64 MB. The
[model card](https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_US/ljspeech/medium/MODEL_CARD)
names the LJ Speech dataset, which is in the public domain.

- No tag, `uk`, or a language without an entry uses `TTSConfig.VOICE`.
- A language whose voice is not installed also uses `TTSConfig.VOICE`, and the
  log names the missing voice.
- `--voice` overrides both.
- Text for a voice in `LANGUAGE_VOICES` keeps its capitals, so `WC` is read as
  letters. Text for every other voice is lowercased, as the Ukrainian voice
  needs (see below).
- Usable clips are reused. After you change the language of a native map, move
  its generated `tts/*.wav` clips away and run the generator again, or the old
  clips stay. `--force` also replaces recordings.
- Cached `.camio` speech is made again once after you install a language voice,
  because installed language voices are part of the cache key.
  The old cache directory stays on disk, as after a change of `TTSConfig.VOICE`.
- A `.camio` package with `longDescription` needs the overview clip. Until it is
  synthesized, `python -m src.map_reader` without `--allow-missing-audio`
  reports it as missing, also when every zone has a recording.

## Synthesis sanity check (Step 3)

```bash
echo 'Хрещатик' | .venv/bin/piper \
  --model models/tts_voices/uk_UA-ukrainian_tts-medium.onnx \
  --output_file /tmp/probe.wav
```

This machine cannot listen to audio, so the WAV was checked structurally
instead of by ear:

- channels: 1
- sample rate: 22050 Hz
- frames: 18176
- duration: 0.824 s

That duration is plausible for a three-syllable word and far above silence,
so the file is real speech-shaped audio, not empty output. **A human still
needs to listen to `/tmp/probe.wav` (or a regenerated copy) to judge
intelligibility before `TTSConfig.VOICE` (`src/config.py`) locks in
`uk_UA-ukrainian_tts-medium` for production use.**

Contradiction found during this step: piper printed
`WARNING:piper.phoneme_ids:Missing phoneme from id map: Х` for the
capitalized first letter of `Хрещатик`. Re-running with the all-lowercase
`хрещатик` produced no such warning. So this voice's phoneme map appears to
be missing entries for capital Cyrillic letters — capitalized words (proper
nouns, sentence-initial words) will get a slightly wrong/degraded phoneme for
their first letter unless the input text is lowercased before synthesis.
This is handled in `src/tts/engine.py`'s `_phonemizable()`, which lowercases
every text before it reaches piper.

## Per-clip timing (Step 4)

```bash
.venv/bin/python - <<'EOF'
import subprocess, time, pathlib
MODEL = 'models/tts_voices/uk_UA-ukrainian_tts-medium.onnx'
texts = ['Хрещатик', 'Ліве передсердя', 'Паспортні послуги', 'Софіївська вулиця', 'Сектор А']
for label, batch in (('single', texts[:1]), ('five separate processes', texts)):
    start = time.time()
    for i, t in enumerate(batch):
        subprocess.run(['.venv/bin/piper', '--model', MODEL,
                        '--output_file', f'/tmp/bench_{i}.wav'],
                       input=t, text=True, capture_output=True, check=True)
    elapsed = time.time() - start
    print(f'{label}: {elapsed:.2f}s total, {elapsed/len(batch):.2f}s per clip')
EOF
```

Measured output, verbatim:

```
single: 1.59s total, 1.59s per clip
five separate processes: 9.94s total, 1.99s per clip
```

This machine is faster than a Raspberry Pi 4; the number that decides the
design is the one measured on the actual device, not this one. Note that each of the five
"separate processes" runs pays the full model-load cost again (no process
reuse), which is why the per-clip cost is close to (not far below) the
single-clip cost — one process per clip does not amortize load time across
clips.

## Batching probe (Step 5)

One proposed batching command, from the original design:

```bash
printf '%s\n' \
  '{"text": "Хрещатик", "output_file": "/tmp/batch_a.wav"}' \
  '{"text": "Сектор А", "output_file": "/tmp/batch_b.wav"}' \
| .venv/bin/piper --model models/tts_voices/uk_UA-ukrainian_tts-medium.onnx --json-input
```

**Result: `--json-input` is not a real flag in piper-tts 1.7.0.** `piper
--help` lists no `--json-input` option at all (full flag list: `-m/--model`,
`-c/--config`, `-i/--input-file`, `-f/--output-file`, `-d/--output-dir`,
`--output-dir-naming {timestamp,text}`, `--output-raw`, `-s/--speaker`,
`--length-scale`, `--noise-scale`, `--noise-w-scale`, `--cuda`,
`--sentence-silence`, `--volume`, `--no-normalize`, `--data-dir`, `--debug`).
Running the exact command above produced no `/tmp/batch_a.wav` or
`/tmp/batch_b.wav` — `ls` confirmed both were missing. So: **no, the
JSON-per-line stdin protocol shown above does not exist in this version.**

However, one process taking many clips is possible through a different,
real mechanism — `-i`/`--input-file` plus `-d`/`--output-dir` with
`--output-dir-naming text`:

```bash
printf 'Хрещатик\nСектор А\n' > /tmp/batch_input.txt
.venv/bin/piper --model models/tts_voices/uk_UA-ukrainian_tts-medium.onnx \
  -i /tmp/batch_input.txt -d /tmp/batchdir --output-dir-naming text
```

This produced both `/tmp/batchdir/Хрещатик.wav` (34,348 bytes) and
`/tmp/batchdir/Сектор А.wav` (30,252 bytes) from a single process
invocation. So batching multiple clips into one process **is** possible on
this piper version, just via `-i`/`-d`/`--output-dir-naming`, not
`--json-input`. `src/tts/engine.py` uses one process per clip regardless of
this result (an accepted degradation - see the design doc's "Out of scope");
this is only informative for whether a future change should add batching as
an optimization.

## Summary

- Voice for `TTSConfig.VOICE`: `uk_UA-ukrainian_tts-medium`, speaker
  `tetiana`, with stress marks (chosen by listening on 2026-12-18).
- Per-clip cost on this dev machine (a baseline only, not the Raspberry Pi
  number): ~1.59s cold single clip, ~1.99s/clip amortized over 5 separate
  processes.
- Batching via `--json-input`: not supported in piper-tts 1.7.0. A working
  alternative (`-i` + `-d --output-dir-naming text`) exists if batching is
  later worth adding.
- Uppercase Cyrillic phoneme gap: capitalized words trigger a "missing
  phoneme" warning for their first letter; lowercasing input avoids it.
- The aarch64 wheel covers 64-bit Raspberry Pi OS; a 32-bit OS would need a
  standalone piper binary instead (not tested here).
