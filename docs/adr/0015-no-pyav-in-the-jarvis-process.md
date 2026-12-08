# 0015. No PyAV in the Jarvis process

- Status: Accepted
- Date: 2026-12-08
- Ticket: M1-11

## Context

faster-whisper (MIT), our transcription engine, depends on PyAV and imports it when it loads (`faster_whisper/audio.py`). It uses PyAV only in `decode_audio`, called when `transcribe` gets a file or a stream rather than a numpy array.

PyAV declares BSD-3-Clause on PyPI, but its wheels bundle FFmpeg built with `--enable-libx264 --enable-libx265`: `libx264` and `libx265` are GPL-2.0-or-later. Every voice session therefore loaded GPL libraries into Jarvis's process, against AGENTS rule 2 (GPL only as a separate, unmodified service). The license check reads PyPI's license field, so it could not see them; the review of M1-07 found them.

Jarvis never needs PyAV: it always gives faster-whisper numpy arrays (microphone audio, already in memory). Common Voice's MP3 files, for wake-word training, are decoded with miniaudio (MIT).

Three options were considered (2026-12-08):

| Option | License | Cost |
| --- | --- | --- |
| **PyAV not installed; faster-whisper gets an empty `av` module** | Clean: no GPL code installed or loaded | A uv override, a small module, a lock test |
| Transcription in a separate process that keeps PyAV | Clean (separate program) | Audio crosses a process boundary on the voice path: latency, one more service |
| An exception in the allowlist | GPL code in our process | None, but it breaks rule 2 |

## Decision

1. **PyAV is never installed.** `pyproject.toml` sets `[tool.uv] override-dependencies = ["av; sys_platform == 'never'"]`: faster-whisper's requirement keeps a marker that is never true, so no `uv sync` installs PyAV, whatever the platform or extras.
2. **faster-whisper gets an empty `av` module.** `jarvis.backends` (the package every engine adapter lives in) puts `jarvis.backends.no_pyav` in `sys.modules["av"]` when it is imported, so the module is in place before any backend imports faster-whisper. Any attribute of it raises `PyAVUnavailableError`, an `AttributeError` that says why: `decode_audio` fails with a clear message, and libraries that treat PyAV as optional (`hasattr`, `getattr` with a default, `from av import X`) fall back quietly. If a real PyAV is already loaded, it is left in place with a warning asking to run `uv sync`.
3. **A test guards the lock** (`tests/backends/test_no_pyav.py`): it fails if a lock change brings PyAV back.

## Consequences

- faster-whisper must only receive numpy arrays. Transcribing a file would need a decoder of our own (miniaudio, for example), not PyAV.
- The empty module lives in `sys.modules` for the whole process. A future dependency that needs PyAV for real (torchaudio's or torchvision's video I/O, for example) would fail with the M1-11 message and needs its own decision.
- The override applies to uv only. An installer that does not use `uv.lock` (`pip install` of a Jarvis wheel, the packaged installer of M12) must exclude PyAV too; the empty module still keeps it out of the process if it is not already imported.
- `uv.lock` still lists PyAV's source archive, under the never-true marker. The license and audit jobs of CI therefore still see `av`; that is harmless.
- A wheel's declared license does not cover the native libraries it bundles: `docs/license-allowlist.md` now says to check them.
