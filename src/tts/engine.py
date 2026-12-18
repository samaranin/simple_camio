"""
Piper text-to-speech, wrapped as a subprocess.

The only module in the project that knows Piper exists; everything else asks it
for WAV files. Piper runs as a subprocess rather than through its Python API so
its ONNX runtime runs independently of MediaPipe. See docs/tts-setup.md
for distribution and licensing considerations.
"""

import functools
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from src.config import TTSConfig
from src.tts.model_audio import valid_wav

logger = logging.getLogger(__name__)


class TTSUnavailable(RuntimeError):
    """Piper or its voice model cannot be used on this machine."""


@dataclass(frozen=True)
class SynthesisJob:
    """One piece of text to be written as one WAV file."""

    text: str
    output_path: Path


STRESS = '\u0301'

# Words, with their stress marks. Hyphenated parts are separate words.
_WORD = re.compile(r"[^\W\d_][\w\u0301'’ʼ]*")


@functools.lru_cache(maxsize=1)
def _stressifier():
    """The dictionary from ukrainian-word-stress, or None when it is not installed."""
    try:
        from ukrainian_word_stress import Stressifier, StressSymbol
    except ImportError:
        logger.info('ukrainian-word-stress is not installed; stress is not marked. '
                    'See docs/tts-setup.md.')
        return None
    # 'dictionary' never loads Stanza, which would download about 500 MB.
    return Stressifier(stress_symbol=StressSymbol.CombiningAcuteAccent,
                       disambiguation='dictionary')


def _first_mark(match):
    word = match.group()
    first = word.find(STRESS)
    if first < 0:
        return word
    return word[:first + 1] + word[first + 1:].replace(STRESS, '')


def _stress(text):
    """
    Mark stressed vowels for a voice trained on marked text.

    The dictionary keeps marks that the author wrote and skips words with two
    readings (замок). For a word with two allowed stresses it marks both
    (по́ми́лка). Both are correct, so keep the first.
    """
    try:
        stressify = _stressifier()
        if stressify is None:
            return text
        return _WORD.sub(_first_mark, stressify(text))
    except Exception as error:  # a damaged package must not stop narration
        logger.warning('Cannot mark stress, using plain text: %s', error)
        return text


def _voice_options(config_path):
    """
    Speaker ID and stress for a voice, from its .onnx.json.

    Returns:
        tuple[int | None, bool]: The ID of TTSConfig.SPEAKER when the voice has
            that speaker, and whether to mark stress. Only Ukrainian voices that
            read text directly and know the stress mark get stress marks.
    """
    try:
        data = json.loads(Path(config_path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None, False
    if not isinstance(data, dict):
        return None, False
    speakers = data.get('speaker_id_map') or {}
    speaker = speakers.get(TTSConfig.SPEAKER) if isinstance(speakers, dict) else None
    if not isinstance(speaker, int):
        speaker = None
    language = data.get('language') or {}
    stress = (data.get('phoneme_type') == 'text'
              and isinstance(language, dict) and language.get('family') == 'uk'
              and STRESS in (data.get('phoneme_id_map') or {}))
    return speaker, stress


def _phonemizable(text, voice, stress=False):
    """
    Prepare text for piper by lowercasing it, except for a language voice.

    The uk_UA voices' phoneme id maps have no entries for capital Cyrillic:
    'Хрещатик' logs "Missing phoneme from id map: Х" and is synthesized without
    its initial sound, while 'хрещатик' comes out whole. Every zone name starts
    with a capital, so this is not an edge case.

    It belongs here rather than in the narration text, because textDescription is
    also the zone name shown and logged elsewhere and has to stay capitalised.

    The voices in TTSConfig.LANGUAGE_VOICES keep capitals: English 'WC' is read
    as letters only in capitals. Stress is marked first, so the dictionary sees
    names in their usual form.
    """
    if stress:
        text = _stress(text)
    return text if voice in TTSConfig.LANGUAGE_VOICES.values() else text.lower()


def resolve_piper(piper_bin=None):
    """
    Locate the piper executable.

    Checks, in order: the explicit argument, TTSConfig.PIPER_BIN, a `piper` sitting
    beside the running interpreter, then PATH.

    Args:
        piper_bin (str, optional): Explicit path. Falls back to TTSConfig, then to
            the interpreter's own directory, then PATH.

    Returns:
        str: Path to the executable.

    Raises:
        TTSUnavailable: Nothing usable was found.
    """
    candidate = piper_bin or TTSConfig.PIPER_BIN
    if candidate:
        if Path(candidate).is_file():
            return str(Path(candidate).absolute())
        # Also accept a bare command name (e.g. 'piper'), not just a path:
        # TTSConfig.PIPER_BIN or an explicit argument may name something on
        # PATH rather than a file that exists relative to the cwd.
        found = shutil.which(candidate)
        if found:
            return found
        raise TTSUnavailable(
            f"piper not found at {candidate}. See docs/tts-setup.md."
        )

    # Look beside the running interpreter before consulting PATH. piper installs
    # into .venv/bin/, and this project runs as .venv/bin/python without the venv
    # activated, so .venv/bin is not on PATH and shutil.which() misses it.
    beside_interpreter = Path(sys.executable).parent / 'piper'
    if beside_interpreter.is_file():
        return str(beside_interpreter)

    found = shutil.which('piper')
    if not found:
        raise TTSUnavailable(
            "piper is not on PATH. Install it with "
            "'uv pip install -r requirements-tts.txt' or set "
            "TTSConfig.PIPER_BIN. See docs/tts-setup.md."
        )
    return found


def resolve_voice(voice=None, voices_dir=None):
    """
    Locate a voice's two files.

    Returns:
        tuple[Path, Path]: The .onnx and .onnx.json paths.

    Raises:
        TTSUnavailable: Either file is missing, named in the message.
    """
    voice = voice or TTSConfig.VOICE
    directory = Path(voices_dir or TTSConfig.VOICES_DIR)
    if voices_dir is None and not directory.is_absolute() and not directory.is_dir():
        directory = Path(__file__).resolve().parents[2] / directory
    onnx = directory / f'{voice}.onnx'
    config = directory / f'{voice}.onnx.json'

    missing = [str(p) for p in (onnx, config) if not p.is_file()]
    if missing:
        raise TTSUnavailable(
            f"voice files missing: {', '.join(missing)}. "
            f"See docs/tts-setup.md for the download command."
        )
    return onnx, config


def _installed(voice, voices_dir=None):
    try:
        resolve_voice(voice, voices_dir)
    except TTSUnavailable:
        return False
    return True


def installed_language_voices(voices_dir=None):
    """The voices from TTSConfig.LANGUAGE_VOICES whose two files are present."""
    return sorted(voice for voice in set(TTSConfig.LANGUAGE_VOICES.values())
                  if _installed(voice, voices_dir))


def voice_for(lang, voices_dir=None):
    """
    The voice for a map language tag such as 'en-GB'.

    Returns TTSConfig.VOICE when the tag is missing, not a string, or names a
    language without an entry in TTSConfig.LANGUAGE_VOICES. When the entry
    exists but its files do not, logs a warning and returns TTSConfig.VOICE.
    """
    if not isinstance(lang, str):
        return TTSConfig.VOICE
    code = lang.strip().replace('_', '-').split('-')[0].casefold()
    voice = TTSConfig.LANGUAGE_VOICES.get(code)
    if voice is None:
        return TTSConfig.VOICE
    if _installed(voice, voices_dir):
        return voice
    logger.warning("The %s voice %s is not installed; using %s. See docs/tts-setup.md.",
                   code, voice, TTSConfig.VOICE)
    return TTSConfig.VOICE


def _run(command, text, cancel):
    if cancel is None:
        return subprocess.run(command, input=text, text=True, capture_output=True,
                              timeout=TTSConfig.TIMEOUT_SECONDS)
    # Limit concurrent synthesis to one low priority child on Linux.
    if sys.platform.startswith('linux') and shutil.which('nice'):
        command = ['nice', '-n', '10', *command]
    deadline = time.monotonic() + TTSConfig.TIMEOUT_SECONDS
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, text=True,
                          env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')) as child:
        try:
            while not cancel.is_set() and time.monotonic() < deadline:
                try:
                    _, error = child.communicate(text, timeout=0.1)
                    return subprocess.CompletedProcess(command, child.returncode, stderr=error)
                except subprocess.TimeoutExpired:
                    text = None  # communicate resumes its buffered input
            raise subprocess.TimeoutExpired(command, TTSConfig.TIMEOUT_SECONDS)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()


def synthesize(jobs, *, piper_bin=None, voice=None, voices_dir=None, progress=None, cancel=None):
    """
    Write one WAV file per job, one piper process at a time.

    Args:
        jobs: Iterable of SynthesisJob.
        piper_bin (str, optional): Override the executable.
        voice (str, optional): Override the voice name.
        voices_dir (str, optional): Override the voice directory.
        progress (callable, optional): Called as progress(done, total, job) after
            each clip that succeeds.

    Returns:
        tuple[list, list]: (succeeded, failed) jobs. A clip that fails does not
            affect its neighbours.

    Raises:
        TTSUnavailable: piper or the voice could not be resolved, so nothing was
            attempted. Callers that must not crash should catch this.
    """
    jobs = list(jobs)
    if not jobs:
        return [], []

    piper = resolve_piper(piper_bin)
    voice = voice or TTSConfig.VOICE
    onnx, config = resolve_voice(voice, voices_dir)
    speaker, stress = _voice_options(config)

    succeeded, failed = [], []
    for job in jobs:
        if cancel is not None and cancel.is_set():
            break
        tmp_path = None
        try:
            job.output_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=job.output_path.parent, delete=False,
                                             prefix=job.output_path.name + '.', suffix='.tmp') as tmp:
                tmp_path = Path(tmp.name)
            command = [piper, '--model', str(onnx), '--output_file', str(tmp_path)]
            if speaker is not None:
                command += ['--speaker', str(speaker)]
            result = _run(command, _phonemizable(job.text, voice, stress), cancel)
            if result.returncode or not valid_wav(tmp_path):
                raise ValueError(f'Invalid Piper output (exit {result.returncode}): '
                                 f'{(result.stderr or "").strip()[:200]}')
            if cancel is not None and cancel.is_set():
                break
            os.replace(tmp_path, job.output_path)
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            logger.warning("Cannot synthesize %s: %s", job.output_path, error)
            failed.append(job)
            continue
        finally:
            if tmp_path is not None:
                _discard(tmp_path)
        succeeded.append(job)
        if progress:
            progress(len(succeeded) + len(failed), len(jobs), job)

    return succeeded, failed


def _discard(path):
    """Remove a leftover temporary file from a failed synthesis attempt."""
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as error:
        logger.warning("Cannot remove %s: %s", path, error)
