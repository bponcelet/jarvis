"""Command-line entry point: `uv run jarvis [run|check|devices|echo|listen|ask|talk|eval|profile]`.

`uv run jarvis` talks with Jarvis by voice; `uv run jarvis check` tests every prerequisite
(ticket P-09); `uv run jarvis eval tools` runs the tool-calling suite (ticket M1-01) and
`uv run jarvis eval latency` the latency suite (ticket M1-03); `uv run jarvis profile`
manages the household's profiles (ticket M3-01).

Messages printed here are for the operator (English), not for the family.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import sys
from typing import Any

from jarvis.satellite import devices
from jarvis.shared import i18n
from jarvis.shared.config import ConfigError, JarvisConfig, load_config


def main(argv: list[str] | None = None) -> int:
    # A console or pipe in a legacy code page cannot print every character a model
    # writes (the Unicode minus, emoji): replace them rather than crash a report.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(
        prog="jarvis", description="Local-first family voice assistant"
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=[
            "run",
            "check",
            "devices",
            "echo",
            "listen",
            "ask",
            "talk",
            "eval",
            "profile",
            "permission",
            "log",
            "enrol",
            "resume",
            "telegram",
        ],
        help="talk with Jarvis by voice (run, the default), check every prerequisite, "
        "list audio devices, "
        "test the microphone, push-to-talk key and speaker (echo), "
        "transcribe what you say and time it (listen), "
        "send a question to the LLM and time the answer (ask), "
        "run the tool-calling suite (eval tools), the latency suite (eval latency), "
        "the speaker suite (eval speakers; the family session: eval speakers --live <names>), "
        "the wake word on your voice and microphone (eval wake --live) "
        "or compare two runs (eval compare a b); "
        "manage the household's profiles (profile add, list, rename, role, export, erase); "
        "change the permission table (permission set, reset, list); "
        "show what Jarvis did or was asked (log [--today] [--name <name>]); "
        "record a member's voice (enrol <name>); "
        'lift the pause set by "stop everything" (resume); '
        "link a member's Telegram account to the household's bot (telegram link <name>); "
        "talk is the same as run",
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="ask: the question to send to the LLM; eval: tools, latency, selection, speakers, "
        "or compare and two files; profile: the action and its arguments; enrol: the name; "
        "telegram: link and the name",
    )
    parser.add_argument("--model", help="eval tools: the model to evaluate (default: llm.model)")
    parser.add_argument(
        "--repeat", type=int, default=1, help="eval tools: how many times to run each case"
    )
    parser.add_argument(
        "--only", help="eval: run one category of cases (tools) or kind of requests (latency)"
    )
    parser.add_argument(
        "--cases", help="eval: the cases or requests file (default: the French suite)"
    )
    parser.add_argument(
        "--answers",
        action="store_true",
        help="eval tools: print every answer, to read them (M3-09: --only child)",
    )
    parser.add_argument(
        "--all", action="store_true", help="devices: list every host API, not only audio.host_api"
    )
    parser.add_argument("--role", help="profile add: parent, adult, teen, child or guest")
    parser.add_argument("--today", action="store_true", help="log: today's lines only")
    parser.add_argument("--name", help="log: one member's lines only")
    parser.add_argument("--lang", help="profile add: the person's language (default: the first)")
    parser.add_argument(
        "--reset", action="store_true", help="enrol: drop the person's voiceprints and start over"
    )
    parser.add_argument(
        "--live",
        nargs="*",
        metavar="NAME",
        help="eval speakers: the family session, members in turn (invité: a guest's voice); "
        "eval wake: the wake-word session (no name)",
    )
    parser.add_argument(
        "--speakers",
        type=int,
        default=None,
        help="eval latency: N synthetic voices (1 to 4) enrolled as members say the requests "
        "in turn, identified, through one session (M3-10)",
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=None,
        help="eval speakers --live: requests per person (20); "
        "eval wake --live: phrases (each phrase twice)",
    )
    parser.add_argument(
        "--minutes",
        type=float,
        default=5.0,
        help="eval wake --live: minutes without the word, to count false wakes",
    )
    args = parser.parse_args(argv)
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 2
    i18n.configure(languages=config.languages)

    if args.command == "devices":
        return _devices(config, show_all=args.all)
    if args.command == "echo":
        return _echo(config)
    if args.command == "listen":
        return _listen(config)
    if args.command == "ask":
        return _ask(config, " ".join(args.question).strip())
    if args.command == "check":
        return _check(config)
    if args.command == "eval":
        return _eval(config, args)
    if args.command == "profile":
        from jarvis.services.household.commands import profile_command

        return asyncio.run(profile_command(config, args.question, role=args.role, lang=args.lang))
    if args.command == "permission":
        from jarvis.services.household.commands import permission_command

        return permission_command(config, args.question)
    if args.command == "log":
        from jarvis.services.household.commands import log_command

        if args.question:
            print("jarvis: use `log [--today] [--name <name>]`", file=sys.stderr)
            return 2
        return log_command(config, today=args.today, name=args.name)
    if args.command == "enrol":
        return _enrol(config, args)
    if args.command == "resume":
        from jarvis.services.household.commands import resume_command

        if args.question:
            print("jarvis: use `resume`, without arguments", file=sys.stderr)
            return 2
        return resume_command(config)
    if args.command == "telegram":
        from jarvis.services.household.commands import telegram_command

        return telegram_command(config, args.question)
    return _talk(config)  # run, talk


def _check(config: JarvisConfig) -> int:
    from jarvis.check import run_checks

    # The engines' own lines (model loads, CUDA fallback) explain a failure.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    with contextlib.suppress(KeyboardInterrupt):
        return asyncio.run(run_checks(config))
    return 1


def _eval(config: JarvisConfig, args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from jarvis.evals import tools

    words = args.question
    if words[:1] == ["compare"] and len(words) == 3:
        before, after = (json.loads(Path(name).read_text(encoding="utf-8")) for name in words[1:])
        print(tools.compare(before, after))
        return 0
    if words == ["latency"]:
        return asyncio.run(_eval_latency(config, args))
    if words == ["selection"]:
        return asyncio.run(_eval_selection(config, args))
    if words == ["speakers"] and args.live is not None:
        return _eval_speakers_live(config, args)
    if words == ["wake"] and args.live is not None:
        return _eval_wake_live(config, args)
    if words == ["speakers"]:
        return asyncio.run(_eval_speakers(config))
    if words != ["tools"]:
        print(
            "jarvis: use `eval tools`, `eval latency`, `eval selection`, `eval speakers`, "
            "`eval wake --live` or `eval compare a.json b.json`",
            file=sys.stderr,
        )
        return 2
    return asyncio.run(_eval_tools(config, args))


async def _eval_speakers(config: JarvisConfig) -> int:
    """How well the speaker encoder tells synthetic voices apart (M3-02)."""
    from jarvis.backends import BackendMissingError
    from jarvis.backends.factory import make_speaker_encoder
    from jarvis.backends.kokoro import KokoroSynthesizer
    from jarvis.evals import speakers
    from jarvis.shared.engines import CAPTURE_SAMPLE_RATE, AudioChunk, EngineUnavailableError
    from jarvis.wakeword import synthetic

    try:
        encoder = make_speaker_encoder(config)
        kokoro = KokoroSynthesizer.load(config.tts)
        sentences = speakers.load_sentences()
    except (EngineUnavailableError, BackendMissingError, OSError, ValueError) as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 2
    synthesis = synthetic.Synthesis(kokoro)

    def render(voice: str, sentence: str) -> Any:
        style = synthesis.style(synthetic.Speaker(voice, (voice,)))
        return synthesis.say(synthesis.text(sentence), style, 1.0)

    async def embed(samples: Any) -> Any:
        return await encoder.embed(AudioChunk(samples, CAPTURE_SAMPLE_RATE))

    print(f"Speakers: {len(speakers.VOICES)} Kokoro voices, {len(sentences)} sentences each")
    try:
        run = await speakers.run_speakers(
            render,
            embed,
            sentences,
            threshold=config.speaker_id.threshold,
            margin=config.speaker_id.margin,
            model=config.speaker_id.model if config.speaker_id.backend != "fake" else "fake",
            progress=lambda line: print(f"  {line}", flush=True),
        )
    except (EngineUnavailableError, ValueError) as exc:  # Kokoro or the encoder failed
        print(f"jarvis: {exc}", file=sys.stderr)
        return 1
    print(speakers.report(run))
    try:
        print(f"Saved to {speakers.save(run)}")
    except OSError as exc:
        print(f"jarvis: results not saved: {exc}", file=sys.stderr)
        return 1
    return 0


async def _eval_selection(config: JarvisConfig, args: argparse.Namespace) -> int:
    """Whether the tools chosen per turn keep the expected one (M2-01)."""
    from pathlib import Path

    from jarvis.backends.factory import make_embedder
    from jarvis.evals import selection, tools
    from jarvis.shared.engines import EngineUnavailableError

    embedder = make_embedder(config)
    if embedder is None:
        print("jarvis: tools.embedder is none: nothing chooses the tools", file=sys.stderr)
        return 2
    try:
        cases = tools.load_cases(Path(args.cases) if args.cases else tools.CASES)
        decoys = selection.load_decoys()
    except (OSError, ValueError) as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 2
    # Its own budget, below the real one: with 16, every tool is offered and nothing is
    # chosen (fourth review of M2-05).
    registry = selection.registry(embedder, decoys, max_per_turn=selection.BUDGET)
    try:
        run = await selection.run_selection(registry, cases)
    except EngineUnavailableError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 1
    print(selection.report(run))
    print(f"Results: {selection.save(run, config.tools.embedder_model)}")
    return 0


async def _eval_latency(config: JarvisConfig, args: argparse.Namespace) -> int:
    from pathlib import Path

    from jarvis.backends import power
    from jarvis.backends.factory import (
        make_embedder,
        make_llm,
        make_synthesizer,
        make_transcriber,
    )
    from jarvis.evals import latency
    from jarvis.services.household.enrolment import EnrolmentStopped
    from jarvis.services.memory.personality import load_core
    from jarvis.shared.engines import EngineUnavailableError

    if args.model:
        config = config.model_copy(
            update={"llm": config.llm.model_copy(update={"model": args.model})}
        )
    path = Path(args.cases) if args.cases else latency.REQUESTS
    try:
        requests = latency.load_requests(path)
        core = load_core(config.personality.core_path)
    except (OSError, latency.RequestError) as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 2
    if args.only:
        requests = [r for r in requests if r.kind in ("warm_up", args.only)]
    if args.speakers is not None and not 1 <= args.speakers <= latency.MAX_SPEAKERS:
        print(f"jarvis: --speakers takes 1 to {latency.MAX_SPEAKERS} voices", file=sys.stderr)
        return 2
    # Engine loads and warnings; the per-request lines of the voice loop are not printed.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    scheme = power.power_scheme()
    now = power.gpu_state(config.hardware)
    limit = f", GPU power limit {now.power_limit_w:.0f} W" if now and now.power_limit_w else ""
    print(f"Power scheme: {scheme or 'unknown'}{limit}", flush=True)
    for warning in latency.machine_warnings(scheme, None, now.power_limit_w if now else None):
        print(f"WARNING: {warning}", flush=True)
    print(
        f"Loading speech-to-text ({config.stt.model}) and speech synthesis "
        f"({config.tts.backend}); {len(requests)} requests on {config.llm.model}.",
        flush=True,
    )
    try:
        suite = latency.Suite(
            config,
            make_llm(config),
            make_transcriber(config),
            make_synthesizer(config),
            core,
            embedder=make_embedder(config),
            speakers=_latency_speakers(config, args.speakers) if args.speakers else None,
        )

        def progress(measure: latency.Measure) -> None:
            mark = (
                "x"
                if measure.transcript_ms is None
                else "!"
                if latency.unanswered(measure)
                else "."
            )
            print(mark, end="", flush=True)

        run = await latency.run_suite(
            suite,
            requests,
            requests_text=path.read_text(encoding="utf-8"),
            sample_gpu=lambda: power.gpu_state(config.hardware),
            scheme=scheme,
            progress=progress,
        )
    except EngineUnavailableError as exc:  # BackendMissingError too: a missing extra
        print(f"\njarvis: {exc}", file=sys.stderr)
        return 1
    except EnrolmentStopped:  # two synthetic voices too alike to enrol apart
        print("\njarvis: a voice could not be enrolled: try another --speakers", file=sys.stderr)
        return 1
    print()
    print(latency.report(run))
    if latency.answer_warnings(run.measures):  # not a measure of Jarvis: not kept
        print("jarvis: results not saved: the model did not answer", file=sys.stderr)
        return 1
    print(f"Results: {latency.save(run)}")
    return 0


def _latency_speakers(config: JarvisConfig, count: int) -> Any:
    """The first `count` speakers of `latency.SPEAKER_VOICES` and the identification
    engines (M3-10): each is enrolled as a member and says the requests in turn."""
    from jarvis.backends.factory import make_speaker_encoder, make_voice_activity_detector
    from jarvis.backends.kokoro import KokoroSynthesizer
    from jarvis.evals import latency
    from jarvis.wakeword import synthetic

    synthesis = synthetic.Synthesis(KokoroSynthesizer.load(config.tts))
    voices = list(latency.SPEAKER_VOICES[:count])

    def speaker(name: str) -> synthetic.Speaker:  # "a+b@0.5": half of each voice
        if "+" not in name:
            return synthetic.Speaker(name, (name,))
        pair, weight = name.split("@")
        first, second = pair.split("+")
        return synthetic.Speaker(name, (first, second), float(weight))

    def render(voice: str, text: str) -> Any:
        return synthesis.say(synthesis.text(text), synthesis.style(speaker(voice)), 1.0)

    print(f"Speakers: {', '.join(voices)}, enrolled before the timing", flush=True)
    return latency.Speakers(
        voices, render, make_speaker_encoder(config), make_voice_activity_detector(config)
    )


async def _eval_tools(config: JarvisConfig, args: argparse.Namespace) -> int:
    from pathlib import Path

    from jarvis.backends.factory import make_embedder, make_llm
    from jarvis.evals import tools
    from jarvis.services.memory.personality import load_core
    from jarvis.shared.engines import EngineUnavailableError

    if args.model:
        config = config.model_copy(
            update={"llm": config.llm.model_copy(update={"model": args.model})}
        )
    path = Path(args.cases) if args.cases else tools.CASES
    try:
        cases = tools.load_cases(path)
        core = load_core(config.personality.core_path)
    except (OSError, tools.CaseError) as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 2
    if args.only:
        cases = [case for case in cases if case.category == args.only]
    suite = tools.Suite(config, make_llm(config), core, embedder=make_embedder(config))
    print(f"{len(cases)} cases x {args.repeat} on {config.llm.model}", flush=True)

    def progress(outcome: tools.Outcome) -> None:
        print("s" if outcome.skipped else "." if outcome.passed else "F", end="", flush=True)

    try:
        run = await tools.run_suite(
            suite,
            cases,
            repeat=args.repeat,
            cases_text=path.read_text(encoding="utf-8"),
            progress=progress,
        )
    except EngineUnavailableError as exc:
        print(f"\njarvis: {exc}", file=sys.stderr)
        return 1
    print()
    if config.llm.backend != "fake":
        from jarvis.backends import ollama
        from jarvis.check import http_get_json

        used = await ollama.gpu_memory(str(config.llm.base_url), config.llm.model, http_get_json)
        run.gpu_memory_gb = used / 1e9 if used is not None else None
    print(tools.report(run, answers=args.answers))
    print(f"Results: {tools.save(run)}")
    return 0


def _devices(config: JarvisConfig, *, show_all: bool) -> int:
    audio = config.audio
    try:
        table = devices.query()
        devices.resolve_host_api(table, audio.host_api)
    except devices.AudioDeviceError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 1 if isinstance(exc, devices.AudioSupportMissingError) else 2
    selected: dict[devices.Kind, devices.AudioDevice] = {}
    problems = []
    wanted_devices: tuple[tuple[devices.Kind, int | str | None], ...] = (
        ("input", audio.input_device),
        ("output", audio.output_device),
    )
    for kind, wanted in wanted_devices:
        try:
            selected[kind] = devices.select_device(table, wanted, kind, host_api=audio.host_api)
        except devices.AudioDeviceError as exc:
            problems.append(str(exc))
    print(
        devices.format_table(table, host_api=audio.host_api, selected=selected, show_all=show_all)
    )
    for problem in problems:
        print(f"jarvis: {problem}", file=sys.stderr)
    return 2 if problems else 0


def _echo(config: JarvisConfig) -> int:
    from jarvis.satellite.echo import run_echo
    from jarvis.satellite.keys import PynputKeyListener

    keys = PynputKeyListener(config.audio.push_to_talk_key)
    try:
        table = devices.query()
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(run_echo(config.audio, table, keys=keys))
    except (devices.AudioDeviceError, ValueError) as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 1 if isinstance(exc, devices.AudioSupportMissingError) else 2
    return 0


def _listen(config: JarvisConfig) -> int:
    from jarvis.backends import BackendMissingError
    from jarvis.backends.factory import (
        make_transcriber,
        make_voice_activity_detector,
        make_wake_word_detector,
    )
    from jarvis.satellite.keys import PynputKeyListener
    from jarvis.satellite.listen import run_listen
    from jarvis.shared.engines import EngineUnavailableError

    # Shows the model load, the CPU fallback warning and the logged latency (P-02).
    # Jarvis at INFO; libraries (model download checks, per-call details) at WARNING.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("jarvis").setLevel(logging.INFO)
    try:
        table = devices.query()
        print(
            f"Loading speech-to-text ({config.stt.backend}, {config.stt.model}); "
            "the first run downloads the model.",
            flush=True,
        )
        transcriber = make_transcriber(config)
        voice = config.audio.mode == "voice"
        detector = make_voice_activity_detector(config) if voice else None
        wake_word = make_wake_word_detector(config)
        keys = PynputKeyListener(config.audio.push_to_talk_key)
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(
                run_listen(
                    config.audio,
                    table,
                    keys=keys,
                    transcriber=transcriber,
                    languages=config.languages,
                    detector=detector,
                    wake_word=wake_word,
                    wake_settings=config.wake_word,
                )
            )
    except (EngineUnavailableError, ValueError) as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        missing = (devices.AudioSupportMissingError, BackendMissingError)
        return 1 if isinstance(exc, missing) else 2
    return 0


def _eval_speakers_live(config: JarvisConfig, args: argparse.Namespace) -> int:
    """The family session: real voices against their voiceprints (M3-04)."""
    from jarvis.backends import BackendMissingError
    from jarvis.backends.factory import (
        make_speaker_encoder,
        make_voice_activity_detector,
        make_wake_word_detector,
    )
    from jarvis.satellite.keys import PynputKeyListener
    from jarvis.satellite.speakers_live import live_command
    from jarvis.shared.engines import EngineUnavailableError

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        return asyncio.run(
            live_command(
                config,
                args.live,
                turns=20 if args.turns is None else args.turns,
                table=devices.query(),
                keys=PynputKeyListener(config.audio.push_to_talk_key),
                encoder=lambda: make_speaker_encoder(config),
                vad=lambda: make_voice_activity_detector(config),
                wake_word=lambda: make_wake_word_detector(config),
            )
        )
    except KeyboardInterrupt:  # the session said it kept nothing
        return 1
    except (EngineUnavailableError, ValueError) as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        missing = (devices.AudioSupportMissingError, BackendMissingError)
        return 1 if isinstance(exc, missing) else 2


def _eval_wake_live(config: JarvisConfig, args: argparse.Namespace) -> int:
    """The wake word on the household's voice and microphone (M1-07)."""
    if args.live:
        print("jarvis: `eval wake --live` takes no name", file=sys.stderr)
        return 2
    from jarvis.backends import BackendMissingError
    from jarvis.backends.factory import make_echo_canceller, make_wake_word_detector
    from jarvis.satellite.wake_live import wake_command
    from jarvis.shared.engines import EngineUnavailableError

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        return asyncio.run(
            wake_command(
                config,
                turns=args.turns,
                minutes=args.minutes,
                table=devices.query(),
                wake_word=lambda: make_wake_word_detector(config),
                echo=lambda: make_echo_canceller(config),
            )
        )
    except KeyboardInterrupt:  # the session said it kept nothing
        return 1
    except (EngineUnavailableError, ValueError) as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        missing = (devices.AudioSupportMissingError, BackendMissingError)
        return 1 if isinstance(exc, missing) else 2


def _enrol(config: JarvisConfig, args: argparse.Namespace) -> int:
    from jarvis.backends import BackendMissingError
    from jarvis.backends.factory import (
        make_speaker_encoder,
        make_voice_activity_detector,
        make_wake_word_detector,
    )
    from jarvis.satellite.enrol import enrol_command
    from jarvis.satellite.keys import PynputKeyListener
    from jarvis.shared.engines import EngineUnavailableError

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        return asyncio.run(
            enrol_command(
                config,
                args.question,
                reset=args.reset,
                table=devices.query(),
                keys=PynputKeyListener(config.audio.push_to_talk_key),
                encoder=lambda: make_speaker_encoder(config),
                vad=lambda: make_voice_activity_detector(config),
                wake_word=lambda: make_wake_word_detector(config),
            )
        )
    except KeyboardInterrupt:  # the enrolment said it stored nothing
        return 1
    except (EngineUnavailableError, ValueError) as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        missing = (devices.AudioSupportMissingError, BackendMissingError)
        return 1 if isinstance(exc, missing) else 2


def _ask(config: JarvisConfig, question: str) -> int:
    from jarvis.backends.factory import make_llm
    from jarvis.shared.engines import ChatMessage, EngineUnavailableError

    if not question:
        print(
            'jarvis: ask needs a question, e.g. jarvis ask "Quelle heure est-il ?"', file=sys.stderr
        )
        return 2
    # The log line gives the first-token time (P-03); libraries stay at WARNING.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("jarvis").setLevel(logging.INFO)
    llm = make_llm(config)

    async def stream() -> str | None:
        finish = None
        async for delta in llm.stream_chat([ChatMessage(role="user", content=question)]):
            if delta.text:
                print(delta.text, end="", flush=True)
            finish = delta.finish_reason or finish
        print(flush=True)
        return finish

    print(f"Asking {config.llm.model} at {config.llm.base_url}", flush=True)
    try:
        with contextlib.suppress(KeyboardInterrupt):
            if asyncio.run(stream()) == "length":
                print("(answer cut at the token limit)", flush=True)
    except EngineUnavailableError as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 2
    return 0


def _talk(config: JarvisConfig) -> int:
    from jarvis.backends import BackendMissingError
    from jarvis.backends.factory import (
        make_echo_canceller,
        make_embedder,
        make_llm,
        make_speaker_encoder,
        make_synthesizer,
        make_transcriber,
        make_voice_activity_detector,
        make_wake_word_detector,
    )
    from jarvis.satellite.app import AudioIO, Engines, prepared, run_jarvis
    from jarvis.satellite.keys import PynputKeyListener
    from jarvis.services.household.database import MigrationError
    from jarvis.shared.engines import EngineUnavailableError

    try:
        with prepared(config) as ready:
            # Jarvis at INFO (model loads, per-stage timings); libraries at WARNING.
            logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
            logging.getLogger("jarvis").setLevel(logging.INFO)
            table = devices.query()
            print(
                f"Loading speech-to-text ({config.stt.model}), speech synthesis "
                f"({config.tts.backend}) and speaker identification "
                f"({config.speaker_id.model}); the first run downloads the models.",
                flush=True,
            )
            engines = Engines(
                transcriber=make_transcriber(config),
                synthesizer=make_synthesizer(config),
                llm=make_llm(config),
                detector=(
                    make_voice_activity_detector(config) if config.audio.mode == "voice" else None
                ),
                wake_word=make_wake_word_detector(config),
                echo=make_echo_canceller(config),
                embedder=make_embedder(config),
                # Who speaks (M3-04): loaded even before anyone enrols, so an enrolment
                # made while Jarvis runs counts from the next turn.
                speaker_encoder=make_speaker_encoder(config),
                speech_detector=make_voice_activity_detector(config),
            )
            audio = AudioIO(table, PynputKeyListener(config.audio.push_to_talk_key))
            with contextlib.suppress(KeyboardInterrupt):
                asyncio.run(run_jarvis(config, ready, engines, audio))
    except (EngineUnavailableError, ValueError, MigrationError) as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        missing = (devices.AudioSupportMissingError, BackendMissingError)
        return 1 if isinstance(exc, missing) else 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
