"""Jarvis from end to end with fake engines (ticket P-09): what `uv run jarvis` assembles.

The configuration, the personality core, the memory file, the logs, the tools behind
`policy` and the voice loop are the real ones; only the engines, the sound card and the
push-to-talk key are fakes. No model, GPU, microphone or network.
"""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from sqlalchemy import update

from jarvis.backends.fake import (
    FakeEchoCanceller,
    FakeSynthesizer,
    FakeTranscriber,
    FakeVoiceActivityDetector,
)
from jarvis.satellite.app import AudioIO, Engines, prepared, run_jarvis
from jarvis.services.household import schema
from jarvis.services.household.action_log import ActionLog
from jarvis.services.household.store import Household
from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.audit import ActionLogError
from jarvis.services.tool_hub.manifest import PluginManifest
from jarvis.services.tool_hub.plugin import ToolContext, ToolOutcome
from jarvis.services.tool_hub.registry import ToolRegistry
from jarvis.shared.buffered_session import BufferedSession
from jarvis.shared.config import (
    AudioSettings,
    DatabaseSettings,
    JarvisConfig,
    LLMSettings,
    MemorySettings,
    PersonalitySettings,
    ToolSettings,
    TrialLogSettings,
    TurnLogSettings,
)
from jarvis.shared.engines import (
    AudioChunk,
    ChatMessage,
    LLMDelta,
    ToolCallRequest,
    ToolSpec,
)
from jarvis.shared.i18n import t

from .satellite.fakes import FakeInput, FakeKeys, FakeOutput, device_table

ROOT = Path(__file__).resolve().parents[1]


class Transcriber(FakeTranscriber):
    """Hears the next sentence of `said` at each utterance."""

    def __init__(self, said: Sequence[str]) -> None:
        super().__init__()
        self.said = list(said)

    def open_session(self, languages: Sequence[str]) -> BufferedSession:
        self.text = self.said.pop(0)
        return super().open_session(languages)


class Synthesizer(FakeSynthesizer):
    """Records what it says; its speech is never silence."""

    def __init__(self) -> None:
        super().__init__()
        self.spoken: list[str] = []

    async def synthesize(
        self, text: str, lang: str, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        self.spoken.append(text)
        async for chunk in super().synthesize(text, lang, voice):
            yield AudioChunk(chunk.samples + 0.3, chunk.sample_rate)


class Model:
    """A model that calls the clock, words a fact, and answers from the memory block."""

    def __init__(self) -> None:
        self.requests: list[list[ChatMessage]] = []

    async def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 0.4,
        max_tokens: int = 512,
    ) -> AsyncIterator[LLMDelta]:
        self.requests.append(list(messages))
        last = messages[-1]
        if messages[0].content == t("memory.extract_prompt", "fr"):
            yield LLMDelta(text="votre chat s'appelle Moustache")
        elif last.role == "tool":
            yield LLMDelta(text="Il est l'heure du test.")
        elif "heure" in last.content and any(tool.name == "time_now" for tool in tools):
            yield LLMDelta(tool_call=ToolCallRequest(id="c1", name="time_now", arguments={}))
        elif "chat" in last.content:
            known = any("Moustache" in message.content for message in messages)
            yield LLMDelta(text="Votre chat s'appelle Moustache." if known else "Je l'ignore.")
        else:
            yield LLMDelta(text="Bien.")
        yield LLMDelta(finish_reason="stop")


def configuration(folder: Path, mode: str = "push_to_talk") -> JarvisConfig:
    return JarvisConfig(
        llm=LLMSettings(model="m"),
        audio=AudioSettings(host_api="wasapi", min_utterance_s=0.0, pre_roll_s=0.0, mode=mode),  # type: ignore[arg-type]
        personality=PersonalitySettings(core_path=str(ROOT / "personality" / "core.md")),
        memory=MemorySettings(db_path=str(folder / "memory.sqlite3")),
        turn_log=TurnLogSettings(path=str(folder / "turns.jsonl")),
        trial_log=TrialLogSettings(path=str(folder / "trial-log.md")),
        database=DatabaseSettings(url=f"sqlite:///{(folder / 'household.sqlite3').as_posix()}"),  # type: ignore[arg-type]
        # The plugins' own folders (ADR 0018), never the repository's `data/`.
        tools=ToolSettings(plugin_data_dir=str(folder / "plugins")),
    )


async def session(
    config: JarvisConfig,
    said: Sequence[str],
    model: Model,
    echo: FakeEchoCanceller | None = None,
) -> tuple[list[str], str]:
    """Start Jarvis, say each sentence and wait for its answer, then quit (Ctrl+C).

    With `audio.mode: voice`, each question is a tap, speech, then silence (M1-06).
    """
    voice = config.audio.mode == "voice"
    keys, microphone, speaker = FakeKeys(), FakeInput(), FakeOutput()
    synthesizer, out = Synthesizer(), io.StringIO()
    engines = Engines(
        transcriber=Transcriber(said),
        synthesizer=synthesizer,
        llm=model,
        detector=FakeVoiceActivityDetector() if voice else None,
        echo=echo,
    )
    audio = AudioIO(device_table(), keys, open_input=microphone, open_output=speaker)
    with prepared(config, out=out) as ready:
        task = asyncio.ensure_future(
            run_jarvis(config, ready, engines, audio, out=out, warm_up=False)
        )
        for _ in said:
            heard = len(synthesizer.spoken)
            await asyncio.sleep(0)
            keys.press()
            if voice:
                keys.release()  # a tap
            await asyncio.sleep(0)
            for _ in range(25):  # 0.5 s of speech at 48 kHz, 4 channels
                microphone.feed(np.full((960, 4), 0.2, np.float32))
            for _ in range(40 if voice else 0):  # then 0.8 s of silence
                microphone.feed(np.zeros((960, 4), np.float32))
            await asyncio.sleep(0)
            if not voice:
                keys.release()
            await until(lambda heard=heard: len(synthesizer.spoken) > heard, speaker)
            await until(lambda: "first audio" in out.getvalue().split("you:")[-1], speaker)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    return synthesizer.spoken, out.getvalue()


async def until(condition: Callable[[], bool], speaker: FakeOutput) -> None:
    for _ in range(2000):
        if condition():
            return
        speaker.pull(480)  # the sound card plays 10 ms
        await asyncio.sleep(0.001)
    raise AssertionError("Jarvis did not answer")


async def test_jarvis_answers_uses_a_tool_and_remembers_across_a_restart(tmp_path: Path) -> None:
    config, model = configuration(tmp_path), Model()
    assert not (tmp_path / "household.sqlite3").exists()  # no database, no profile (M3-01)

    spoken, printed = await session(
        config,
        ["Quelle heure est-il à Tokyo ?", "Retenez que mon chat s'appelle Moustache."],
        model,
    )
    assert "Household: 0 profiles" in printed and "5 migrations applied" in printed
    assert "Il est l'heure du test." in " ".join(spoken)  # after the clock, through policy
    assert "C'est noté : votre chat s'appelle Moustache." in spoken
    assert "Memory: 0 facts" in printed

    spoken, printed = await session(config, ["Comment s'appelle mon chat ?"], model)
    assert "Memory: 1 facts" in printed
    assert "Household: 0 profiles" in printed and "migrations applied" not in printed
    assert spoken == ["Votre chat s'appelle Moustache."]
    assert model.requests[-1][0].role == "system"  # with the personality core
    assert "butler" in model.requests[-1][0].content.casefold()

    turns = [
        json.loads(line) for line in Path(config.turn_log.path).read_text("utf-8").splitlines()
    ]
    assert [turn["question"] for turn in turns] == [
        "Quelle heure est-il à Tokyo ?",
        "Retenez que mon chat s'appelle Moustache.",
        "Comment s'appelle mon chat ?",
    ]
    assert [[tool["name"] for tool in turn["tools"]] for turn in turns] == [
        ["time_now"],
        ["memory_remember"],
        [],
    ]
    # Every decision and execution is in the action log; the fact's text is not (M3-05).
    assert "Action log: 4 lines (0 interrupted" in printed
    home, _ = Household.open(config.database.url.get_secret_value())
    lines = home.action_log().lines()
    home.close()
    assert [(line.tool, line.status) for line in lines] == [
        ("time.now", "decided"),
        ("time.now", "done"),
        ("memory.remember", "decided"),
        ("memory.remember", "done"),
    ]
    assert "Moustache" not in repr(lines)


async def test_an_action_running_when_jarvis_stops_is_interrupted_never_replayed(
    tmp_path: Path,
) -> None:
    config, calls = configuration(tmp_path), []
    tool = PluginManifest.model_validate(
        {"id": "kitchen", "version": "0.1.0", "scope": "household", "transport": "in-process",
         "entry": "x:y", "capability": {"fr": "cuisiner", "en": "cook"},
         "tools": [{"name": "kitchen.slow", "description": "x", "category": "timers",
                    "side_effect": "reversible",
                    "parameters": {"type": "object", "properties": {"label": {"type": "string"}},
                                   "required": ["label"]}}]}
    )  # fmt: skip

    async def slow(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        calls.append(arguments)
        await asyncio.Event().wait()  # Jarvis stops before it ends
        raise AssertionError("unreachable")

    class Killed:
        """The process dies while the tool runs: nothing it would write after is written."""

        def __init__(self, log: ActionLog) -> None:
            self.decided, self.started = log.decided, log.started

        def finished(self, *_: object, **__: object) -> None:
            pass

    with prepared(config, out=io.StringIO()) as ready:
        tools = ToolRegistry(
            Policy(),
            [(tool, {"kitchen.slow": slow})],
            action_log=Killed(ready.household.action_log()),
        )
        request = ToolCallRequest(id="c1", name="kitchen_slow", arguments={"label": "x"})
        task = asyncio.ensure_future(
            tools.run(request, conversation_id="c", profile_id=None, lang="fr", role=None)
        )
        while not calls:
            await asyncio.sleep(0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert [line.status for line in ready.household.action_log().lines()][-1] == "running"
    out = io.StringIO()
    with prepared(config, out=out) as ready:
        lines = ready.household.action_log().lines()
    assert "Action log: 2 lines (1 interrupted" in out.getvalue()
    assert [line.status for line in lines] == ["decided", "interrupted"]
    assert lines[-1].summary == "interrupted: Jarvis stopped while it ran"
    assert len(calls) == 1  # never run again


async def test_in_voice_mode_a_tap_and_silence_make_a_question(tmp_path: Path) -> None:
    config = configuration(tmp_path, mode="voice")

    spoken, printed = await session(config, ["Quelle heure est-il à Tokyo ?"], Model())

    assert "Il est l'heure du test." in " ".join(spoken)
    assert "Tap ctrl_r and speak; 0.5 s of silence ends it" in printed
    turns = [
        json.loads(line) for line in Path(config.turn_log.path).read_text("utf-8").splitlines()
    ]
    assert [(turn["question"], turn["audio_mode"]) for turn in turns] == [
        ("Quelle heure est-il à Tokyo ?", "voice")
    ]


async def test_with_echo_cancellation_the_speaker_and_the_microphone_go_through_it(
    tmp_path: Path,
) -> None:
    # M1-13: what the speaker plays is the reference; the question is heard through it.
    echo = FakeEchoCanceller()
    spoken, _ = await session(
        configuration(tmp_path), ["Comment s'appelle mon chat ?"], Model(), echo
    )
    assert spoken == ["Je l'ignore."]
    assert echo.references > 10  # every block the sound card asked for, silence included
    assert echo.heard >= 7_000  # the 0.5 s question, at 16 kHz


def test_an_approval_still_pending_at_start_expires(tmp_path: Path) -> None:
    # M3-08, ADR 0021: its call was held in memory by the Jarvis that stopped.
    config = configuration(tmp_path)
    with prepared(config, out=io.StringIO()) as ready:
        actions = ready.household.action_log()
        line = actions.decided(
            profile_id=None, tool="lists.add", arguments={}, decision="needs_approval", reason="r"
        )
        actions.asked(line, requested_by=None)
    out = io.StringIO()
    with prepared(config, out=out) as ready:
        (approval,) = ready.household.action_log().approvals()
    assert approval.status == "expired"
    assert "1 approval expired: Jarvis restarted while it waited" in out.getvalue()


def test_a_log_that_cannot_be_swept_at_start_is_told_not_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def locked(self: ActionLog) -> int:
        raise ActionLogError("the action log could not interrupt (OperationalError)")

    monkeypatch.setattr(ActionLog, "interrupt", locked)
    out = io.StringIO()
    with prepared(configuration(tmp_path), out=out):
        pass
    assert "Action log: not swept (ActionLogError)" in out.getvalue()


def test_a_pause_is_told_at_start_until_resumed(tmp_path: Path) -> None:
    # M3-07: "stop everything" survives a restart, and the console says so.
    config = configuration(tmp_path)
    out = io.StringIO()
    with prepared(config, out=out) as ready:
        assert "Paused" not in out.getvalue()
        ready.household.pause(now=datetime(2026, 12, 26, 7, 30, tzinfo=UTC))
    out = io.StringIO()
    with prepared(config, out=out) as ready:
        assert ready.household.paused_since() == "2026-12-26T07:30:00+00:00"
    assert (
        "Paused since 2026-12-26 08:30 (Europe/Brussels): Jarvis's own initiatives wait; "
        "a parent lifts it (jarvis resume)" in out.getvalue()
    )


async def test_a_pause_kept_across_a_restart_is_said_aloud_at_start(tmp_path: Path) -> None:
    # M3-07 PR 3c: "stop everything" paused Jarvis; started again, it says so, unasked.
    config = configuration(tmp_path)
    with prepared(config) as ready:
        ready.household.pause(now=datetime.now(UTC) - timedelta(hours=1))
    keys, microphone, speaker = FakeKeys(), FakeInput(), FakeOutput()
    synthesizer, out = Synthesizer(), io.StringIO()
    engines = Engines(transcriber=Transcriber([]), synthesizer=synthesizer, llm=Model())
    audio = AudioIO(device_table(), keys, open_input=microphone, open_output=speaker)
    with prepared(config, out=out) as ready:
        task = asyncio.ensure_future(
            run_jarvis(config, ready, engines, audio, out=out, warm_up=False)
        )
        for _ in range(2000):  # the speaker opens once Jarvis is ready
            if speaker.stream.started:
                break
            await asyncio.sleep(0.001)
        await until(lambda: bool(synthesizer.spoken), speaker)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    opening = t("pause.startup", "fr", when="").split(":")[0].strip()  # "Je suis en pause depuis"
    (said,) = synthesizer.spoken
    assert said.startswith(opening) and "jarvis: " + opening in out.getvalue()


async def test_a_pause_kept_across_a_restart_is_lifted_by_voice(tmp_path: Path) -> None:
    # M3-07 PR 4: nobody enrolled, the voice keeps the default role (a parent's).
    config = configuration(tmp_path)
    with prepared(config) as ready:
        ready.household.pause(now=datetime.now(UTC) - timedelta(hours=1))
    keys, microphone, speaker = FakeKeys(), FakeInput(), FakeOutput()
    synthesizer, out = Synthesizer(), io.StringIO()
    engines = Engines(
        transcriber=Transcriber(["Jarvis, reprends."]), synthesizer=synthesizer, llm=Model()
    )
    audio = AudioIO(device_table(), keys, open_input=microphone, open_output=speaker)
    with prepared(config, out=out) as ready:
        task = asyncio.ensure_future(
            run_jarvis(config, ready, engines, audio, out=out, warm_up=False)
        )
        for _ in range(2000):
            if speaker.stream.started:
                break
            await asyncio.sleep(0.001)
        await until(lambda: bool(synthesizer.spoken), speaker)  # "je suis en pause depuis…"
        keys.press()
        await asyncio.sleep(0)
        for _ in range(25):
            microphone.feed(np.full((960, 4), 0.2, np.float32))
        await asyncio.sleep(0)
        keys.release()
        await until(lambda: t("resume.done", "fr") in synthesizer.spoken, speaker)
        assert ready.household.paused_since() is None
        lines = [line for line in ready.household.action_log().lines()]
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    resumed = [line for line in lines if line.tool == "control.resume"]
    assert resumed and resumed[-1].status == "done"


async def test_a_damaged_pause_time_still_starts_and_is_said_as_unknown(tmp_path: Path) -> None:
    # Review of M3-07 PR 3c: a stored time that cannot be read neither stops Jarvis from
    # starting nor lifts the pause: it is told in the console and said as unknown.
    config = configuration(tmp_path)
    with prepared(config) as ready:
        ready.household.pause()
        with ready.household.engine.begin() as connection:
            connection.execute(update(schema.household).values(paused_since="not a time"))
    keys, microphone, speaker = FakeKeys(), FakeInput(), FakeOutput()
    synthesizer, out = Synthesizer(), io.StringIO()
    engines = Engines(transcriber=Transcriber([]), synthesizer=synthesizer, llm=Model())
    audio = AudioIO(device_table(), keys, open_input=microphone, open_output=speaker)
    with prepared(config, out=out) as ready:
        task = asyncio.ensure_future(
            run_jarvis(config, ready, engines, audio, out=out, warm_up=False)
        )
        for _ in range(2000):
            if speaker.stream.started:
                break
            await asyncio.sleep(0.001)
        await until(lambda: bool(synthesizer.spoken), speaker)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert "Paused since an unknown time" in out.getvalue()
    assert "jarvis: " + t("pause.startup_unknown", "fr") in out.getvalue()


async def test_jarvis_reads_the_household_s_bot_while_it_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # M3-08 PR 4b: with a token, the channel links an account while Jarvis runs, and
    # stops with it; the network is a fake Bot API. PR 5: the registry asks its parents.
    from jarvis.satellite import app as app_module
    from jarvis.services.channel_telegram.bot import BotApi
    from jarvis.services.household import store
    from jarvis.shared.config import TelegramSettings

    monkeypatch.setattr(store.secrets, "randbelow", lambda _: 123456)
    made: list[ToolRegistry] = []
    load = ToolRegistry.load

    def loaded(*args: Any, **kwargs: Any) -> ToolRegistry:
        made.append(load(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(ToolRegistry, "load", loaded)
    served: list[str] = []
    closed: list[bool] = []

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[1]
        served.append(method)
        update = {
            "update_id": 1,
            "message": {"from": {"id": 555}, "chat": {"id": 555, "type": "private"},
                        "text": "/link 123456"},
        }  # fmt: skip
        result: object = [update] if served.count("getUpdates") == 1 else []
        if method != "getUpdates":
            result = {"message_id": 1}
        return httpx.Response(200, json={"ok": True, "result": result})

    class Recorded(BotApi):
        async def aclose(self) -> None:
            closed.append(True)
            await super().aclose()

    monkeypatch.setattr(
        app_module,
        "BotApi",
        lambda token, **kw: Recorded(token, transport=httpx.MockTransport(handler), **kw),
    )
    config = configuration(tmp_path).model_copy(
        update={"telegram": TelegramSettings(token="42:SECRET", poll_timeout_s=1)}  # type: ignore[arg-type]
    )
    home, _ = Household.open(config.database.url.get_secret_value())
    camille = home.add("Camille", "parent", "fr")
    home.link_code(camille.id)
    home.close()

    class Waiting(Model):  # answers once the bot has replied: the order is certain
        async def stream_chat(self, *args: Any, **kwargs: Any) -> AsyncIterator[LLMDelta]:
            for _ in range(500):
                if "sendMessage" in served:
                    break
                await asyncio.sleep(0.01)
            async for delta in super().stream_chat(*args, **kwargs):
                yield delta

    _, printed = await session(config, ["Quelle heure est-il ?"], Waiting())
    home, _ = Household.open(config.database.url.get_secret_value())
    try:
        assert home.linked("telegram", "555") == camille.id
    finally:
        home.close()
    assert "Telegram: reading the household's bot" in printed
    assert "sendMessage" in served and closed == [True]
    assert "SECRET" not in printed
    (registry,) = made
    assert registry.approver is not None
    assert registry.approver.registry is registry  # type: ignore[attr-defined]
