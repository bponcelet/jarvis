"""`jarvis enrol <name>`: record a family member's voiceprints (ticket M3-03).

Run by a parent at the server's keyboard, with Jarvis stopped: otherwise the wake word
would answer on the same microphone. The person reads the sentences of
`locales/<lang>/enrol.yaml` with the push-to-talk key held, or after the wake word
(`audio.mode: voice`). Audio stays in memory and is dropped once embedded (AGENTS rule
4); only the voiceprints are stored, when the enrolment is finished.
"""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from typing import TextIO

from sqlalchemy.exc import SQLAlchemyError

from jarvis.satellite import streams
from jarvis.satellite.capture import Microphone, Recording, utterances
from jarvis.satellite.devices import (
    AudioDeviceError,
    AudioSupportMissingError,
    DeviceTable,
    select_device,
)
from jarvis.satellite.end_of_speech import make_capture
from jarvis.satellite.keys import KeyListener
from jarvis.services.household.database import MigrationError
from jarvis.services.household.enrolment import EnrolmentStopped, load_sentences, run_enrolment
from jarvis.services.household.store import Household
from jarvis.shared.config import JarvisConfig
from jarvis.shared.engines import (
    AudioChunk,
    SpeakerEncoder,
    VoiceActivityDetector,
    WakeWordDetector,
)
from jarvis.shared.i18n import t

USAGE = "use `jarvis enrol <name>`, or `jarvis enrol <name> --reset` to start over"
# A sentence read aloud has pauses at its commas: in `audio.mode: voice`, the
# utterance ends after this much silence at least, not the turn's shorter one.
END_SILENCE_S = 1.2


async def enrol_command(
    config: JarvisConfig,
    words: Sequence[str],
    *,
    reset: bool,
    table: DeviceTable,
    keys: KeyListener,
    encoder: Callable[[], SpeakerEncoder],
    vad: Callable[[], VoiceActivityDetector],
    wake_word: Callable[[], WakeWordDetector | None],
    open_input: streams.InputOpener = streams.open_input,
    out: TextIO = sys.stdout,
) -> int:
    """Enrol the profile named by `words`; returns the exit code. The engines are
    loaded only once the profile is found."""
    name = " ".join(words).strip()
    if not name:
        print(f"jarvis: {USAGE}", file=sys.stderr)
        return 2
    try:
        home, migrated = Household.open(config.database.url.get_secret_value())
    except MigrationError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 1
    except SQLAlchemyError as exc:
        print(f"jarvis: the database could not be opened ({type(exc).__name__})", file=sys.stderr)
        return 1
    try:
        if migrated.kept is not None:
            print(
                f"jarvis: delete the backup by hand, it holds every profile: {migrated.kept}",
                file=sys.stderr,
            )
        profile = home.find(name)
        if profile is None or profile.status != "active":
            print(
                "jarvis: no such profile: `jarvis profile list`, or "
                "`jarvis profile add <name> --role <role>` first",
                file=sys.stderr,
            )
            return 1
        lang = profile.lang
        sentences = load_sentences(lang)
        speaker, detector = encoder(), vad()
        print(t("enrol.stop_jarvis", lang, name=config.assistant_name), file=out, flush=True)
        if reset:
            print(t("enrol.reset", lang, name=profile.name), file=out, flush=True)
        recordings, how = open_recordings(
            config,
            lang,
            table=table,
            keys=keys,
            vad=vad,
            wake_word=wake_word,
            open_input=open_input,
        )
        try:
            await run_enrolment(
                home,
                profile,
                settings=config.speaker_id,
                encoder=speaker,
                vad=detector,
                vad_threshold=config.audio.vad_threshold,
                recordings=recordings,
                sentences=sentences,
                how=how,
                out=out,
                reset=reset,
            )
        except AudioSupportMissingError:  # no sound or key support: not a busy device
            raise
        except AudioDeviceError:
            print(
                t("enrol.microphone_busy", lang, name=config.assistant_name), file=out, flush=True
            )
            return 1
        except EnrolmentStopped:
            return 1
        except SQLAlchemyError as exc:  # e.g. Jarvis running, holding the write lock
            print(t("enrol.interrupted", lang), file=out, flush=True)
            print(f"jarvis: the database refused the voiceprints ({exc})", file=sys.stderr)
            return 1
        except StopAsyncIteration:  # the microphone stopped
            print(t("enrol.interrupted", lang), file=out, flush=True)
            return 1
        except asyncio.CancelledError:  # Ctrl+C: nothing was stored
            print(t("enrol.interrupted", lang), file=out, flush=True)
            raise
        finally:
            await recordings.aclose()
    finally:
        home.close()
    return 0


def open_recordings(
    config: JarvisConfig,
    lang: str,
    *,
    table: DeviceTable,
    keys: KeyListener,
    vad: Callable[[], VoiceActivityDetector],
    wake_word: Callable[[], WakeWordDetector | None],
    open_input: streams.InputOpener = streams.open_input,
) -> tuple[AsyncGenerator[AudioChunk, None], str]:
    """One utterance's audio per sentence said, with the key held or after the wake word
    (`audio.mode: voice`), and how to say it (from the locales). Also used by the
    family session (`jarvis eval speakers --live`, M3-04)."""
    voice = config.audio.mode == "voice"
    capture_vad, word = (vad(), wake_word()) if voice else (None, None)
    key = config.audio.push_to_talk_key
    if word is not None:
        how = t("enrol.how.voice", lang, word=word.word, key=key)
    elif voice:
        how = t("enrol.how.tap", lang, key=key)
    else:
        how = t("enrol.how.push_to_talk", lang, key=key)
    device = select_device(
        table, config.audio.input_device, "input", host_api=config.audio.host_api
    )
    audio = config.audio.model_copy(
        update={"end_silence_s": max(config.audio.end_silence_s, END_SILENCE_S)}
    )
    capture = make_capture(
        audio,
        capture_vad,
        clock=time.monotonic,
        wake_word=word,
        wake=config.wake_word,
    )
    microphone = Microphone(device, open_input=open_input)
    return _audio(utterances(microphone, keys, capture)), how


async def _audio(recordings: AsyncIterator[Recording]) -> AsyncGenerator[AudioChunk, None]:
    """Each recording's audio, nothing else (dates, timings) is needed. This frame
    keeps no reference while the audio is out: the consumer's `del` drops it."""
    try:
        async for recording in recordings:
            held = [recording.audio]
            del recording
            yield held.pop()
    finally:
        close = getattr(recordings, "aclose", None)  # stops the microphone and the keys
        if close is not None:
            await close()
