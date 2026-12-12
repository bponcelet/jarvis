"""`jarvis eval speakers --live <name> ...`: the family session (ticket M3-04).

Run at the server's keyboard with Jarvis stopped, like `jarvis enrol`: each named
member (or `invité`, a voice that is not enrolled) says the session's requests in turn.
Audio stays in memory and is dropped once embedded (AGENTS rule 4); only scores are
kept (`jarvis.evals.speakers_live`).
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from sqlalchemy.exc import SQLAlchemyError

from jarvis.evals import speakers_live
from jarvis.satellite import streams
from jarvis.satellite.devices import AudioDeviceError, AudioSupportMissingError, DeviceTable
from jarvis.satellite.enrol import open_recordings
from jarvis.satellite.keys import KeyListener
from jarvis.services.household.database import MigrationError
from jarvis.services.household.enrolment import load_sentences
from jarvis.services.household.store import Household
from jarvis.shared.config import JarvisConfig
from jarvis.shared.engines import SpeakerEncoder, VoiceActivityDetector, WakeWordDetector
from jarvis.shared.i18n import t

USAGE = "use `jarvis eval speakers --live <name> [<name> ...]`; `invité` is a guest's voice"


async def live_command(
    config: JarvisConfig,
    names: Sequence[str],
    *,
    turns: int,
    table: DeviceTable,
    keys: KeyListener,
    encoder: Callable[[], SpeakerEncoder],
    vad: Callable[[], VoiceActivityDetector],
    wake_word: Callable[[], WakeWordDetector | None],
    open_input: streams.InputOpener = streams.open_input,
    out: TextIO = sys.stdout,
    results: Path = speakers_live.LIVE_RESULTS,
) -> int:
    """Run the family session for `names`; returns the exit code."""
    if not names or turns < 1:
        print(f"jarvis: {USAGE}", file=sys.stderr)
        return 2
    try:
        home, _ = Household.open(config.database.url.get_secret_value())
    except MigrationError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 1
    except SQLAlchemyError as exc:
        print(f"jarvis: the database could not be opened ({type(exc).__name__})", file=sys.stderr)
        return 1
    try:
        speakers: list[tuple[str | None, str]] = []
        lang = config.languages[0]
        for name in names:
            if name.casefold() in speakers_live.GUEST_NAMES:
                speakers.append((None, t("speaker_session.guest", lang)))
                continue
            profile = home.find(name)
            if profile is None or profile.status != "active":
                print(f"jarvis: no such profile: {name!r} (`jarvis profile list`)", file=sys.stderr)
                return 1
            speakers.append((profile.id, profile.name or profile.id))
        speaker, detector = encoder(), vad()
        found = home.voices(speaker.model_id)()
        if found is None:
            print("jarvis: the voiceprints could not be read", file=sys.stderr)
            return 1
        voices = found.members
        missing = [name for profile, name in speakers if profile and profile not in voices]
        if found.other_model:
            print(
                "jarvis: a member's voiceprints are of another model: `jarvis profile list` "
                "shows who must run `jarvis enrol <name> --reset`",
                file=sys.stderr,
            )
            return 1
        if missing or not voices:
            print(
                "jarvis: enrol every member first (`jarvis profile list`, then "
                "`jarvis enrol <name>`)" + (f": {', '.join(missing)}" if missing else ""),
                file=sys.stderr,
            )
            return 1
        requests = load_sentences(lang, file="speaker_session.yaml")
        print(t("enrol.stop_jarvis", lang, name=config.assistant_name), file=out, flush=True)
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
            run = await speakers_live.run_session(
                voices,
                speakers,
                settings=config.speaker_id,
                encoder=speaker,
                vad=detector,
                vad_threshold=config.audio.vad_threshold,
                recordings=recordings,
                requests=requests,
                turns=turns,
                how=how,
                lang=lang,
                model="fake" if config.speaker_id.backend == "fake" else config.speaker_id.model,
                out=out,
            )
        except AudioSupportMissingError:  # no sound or key support: not a busy device
            raise
        except AudioDeviceError:
            print(
                t("enrol.microphone_busy", lang, name=config.assistant_name), file=out, flush=True
            )
            return 1
        except StopAsyncIteration:  # the microphone stopped
            print(t("speaker_session.interrupted", lang), file=out, flush=True)
            return 1
        except asyncio.CancelledError:  # Ctrl+C: nothing is kept
            print(t("speaker_session.interrupted", lang), file=out, flush=True)
            raise
        finally:
            await recordings.aclose()
        labels = {profile: name for profile, name in speakers if profile is not None}
        print(speakers_live.report(run, labels), file=out, flush=True)
        try:
            print(f"Saved to {speakers_live.save(run, results)}", file=out, flush=True)
        except OSError as exc:
            print(f"jarvis: results not saved: {exc}", file=sys.stderr)
            return 1
    finally:
        home.close()
    return 0
