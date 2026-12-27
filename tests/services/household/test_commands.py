"""`jarvis profile` (ticket M3-01). Names are generated; no plugin process starts."""

from __future__ import annotations

import io
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import update
from sqlalchemy.exc import OperationalError

from jarvis.backends.factory import speaker_model_id
from jarvis.services.household import commands, schema
from jarvis.services.household.action_log import ActionLog
from jarvis.services.household.store import Household, NewVoiceprint
from jarvis.services.policy.policy import Policy
from jarvis.services.tool_hub.audit import ActionLogError
from jarvis.shared.config import (
    DatabaseSettings,
    JarvisConfig,
    LLMSettings,
    MemorySettings,
    TelegramSettings,
    TrialLogSettings,
    TurnLogSettings,
)


def configuration(folder: Path) -> JarvisConfig:
    return JarvisConfig(
        llm=LLMSettings(model="m"),
        languages=["fr", "en"],
        memory=MemorySettings(db_path=str(folder / "memory.sqlite3")),
        turn_log=TurnLogSettings(path=str(folder / "turns.jsonl")),
        trial_log=TrialLogSettings(path=str(folder / "trial-log.md")),
        database=DatabaseSettings(
            url=f"sqlite:///{(folder / 'household.sqlite3').as_posix()}",  # type: ignore[arg-type]
            exports_dir=str(folder / "exports"),
        ),
    )


@asynccontextmanager
async def no_plugins(config: JarvisConfig, action_log: object = None) -> AsyncIterator[None]:
    yield None


@asynccontextmanager
async def empty_plugins(config: JarvisConfig, action_log: object = None) -> AsyncIterator[object]:
    class Empty:
        def export_tools(self) -> dict[str, str]:
            return {}

        def erase_tools(self) -> dict[str, str]:
            return {}

    yield Empty()


async def run(
    config: JarvisConfig,
    *words: str,
    answer: str = "y",
    plugins: object = empty_plugins,
    **options: str,
) -> tuple[int, str]:
    out = io.StringIO()
    code = await commands.profile_command(
        config,
        words,
        out=out,
        ask=lambda _: answer,
        plugins=plugins,
        **options,  # type: ignore[arg-type]
    )
    return code, out.getvalue()


async def test_add_list_rename_and_role(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    code, printed = await run(config, "add", "Alpha", "Test", role="teen")
    assert code == 0 and "prf_" in printed and "Alpha" not in printed
    assert (await run(config, "add", "Beta", role="child", lang="en"))[0] == 0
    code, listed = await run(config, "list")
    assert code == 0 and "teen    fr  Alpha Test" in listed and "child   en  Beta" in listed
    assert (await run(config, "rename", "alpha test", "Gamma"))[0] == 0
    assert (await run(config, "role", "Gamma", "adult"))[0] == 0
    assert "adult   fr  Gamma" in (await run(config, "list"))[1]


@pytest.mark.parametrize(
    ("words", "options"),
    [
        (("add", "Delta"), {"role": "boss"}),  # a role outside the five
        (("add", "Delta"), {"role": "adult", "lang": "de"}),  # not a household language
        (("role", "Nobody", "adult"), {}),
        (("rename", "Nobody", "Other"), {}),
        (("export", "Nobody"), {}),
    ],
)
async def test_a_wrong_command_is_refused_and_changes_nothing(
    tmp_path: Path, words: tuple[str, ...], options: dict[str, str]
) -> None:
    config = configuration(tmp_path)
    code, _ = await run(config, *words, **options)
    assert code == 2
    assert "No profile yet" in (await run(config, "list"))[1]


@pytest.mark.parametrize("words", [(), ("add", "Delta"), ("remove", "Delta"), ("list", "x")])
async def test_a_command_without_its_arguments_shows_the_usage(
    tmp_path: Path, words: tuple[str, ...]
) -> None:
    assert (await run(configuration(tmp_path), *words))[0] == 2


async def test_a_role_changed_from_the_command_line_reaches_a_running_jarvis(
    tmp_path: Path,
) -> None:
    config = configuration(tmp_path)
    await run(config, "add", "Epsilon", role="child")
    running, _ = Household.open(config.database.url.get_secret_value())  # Jarvis
    try:
        policy = Policy(roles=running.roles())
        (profile,) = running.profiles()
        assert policy.role(profile.id) == "child"
        assert (await run(config, "role", "Epsilon", "parent"))[0] == 0
        assert policy.role(profile.id) == "parent"  # its next decision, no restart
    finally:
        running.close()


async def test_export_writes_a_file_that_erase_deletes(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    await run(config, "add", "Zeta", role="adult")
    code, printed = await run(config, "export", "zeta")
    assert code == 0 and "household: done, 1" in printed
    (path,) = (tmp_path / "exports").glob("prf_*.json")
    data = json.loads(path.read_text("utf-8"))
    assert data["household"]["profile"][0]["name"] == "Zeta"
    assert set(data) == {"household", "turns", "trials", "memory", "plugins"}
    code, printed = await run(config, "erase", "Zeta")
    assert code == 0 and "exports: done, 1" in printed
    assert list((tmp_path / "exports").iterdir()) == []


async def test_export_without_plugins_says_so(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    await run(config, "add", "Eta", role="adult")
    code, printed = await run(config, "export", "Eta", plugins=no_plugins)
    assert code == 1 and "plugins: failed" in printed


async def test_erase_asks_first(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    await run(config, "add", "Theta", role="teen")
    code, printed = await run(config, "erase", "Theta", answer="n")
    assert code == 1 and "Nothing erased" in printed

    def closed(prompt: str) -> str:
        raise EOFError  # no console

    out = io.StringIO()
    code = await commands.profile_command(config, ["erase", "Theta"], out=out, ask=closed)
    assert code == 1 and "Nothing erased" in out.getvalue()
    assert "Theta" in (await run(config, "list"))[1]
    code, printed = await run(config, "erase", "Theta", answer="\ufeffy\r")  # piped in PowerShell
    assert code == 0 and "everywhere" in printed
    assert "No profile yet" in (await run(config, "list"))[1]


async def test_an_erasure_left_unfinished_can_be_run_again_by_id(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    await run(config, "add", "Iota", role="teen")
    home, _ = Household.open(config.database.url.get_secret_value())
    (profile,) = home.profiles()
    home.close()
    code, printed = await run(config, "erase", "Iota", plugins=no_plugins)
    assert code == 1 and f"erase {profile.id}" in printed
    assert (await run(config, "erase", "Iota"))[0] == 2  # the name is gone
    code, _ = await run(config, "erase", profile.id)
    assert code == 0


async def test_a_database_that_cannot_be_used_is_reported_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = configuration(tmp_path)

    def locked(*args: object, **kwargs: object) -> None:
        raise OperationalError("INSERT", {}, Exception("database is locked"))

    monkeypatch.setattr(Household, "add", locked)
    assert (await run(config, "add", "Sigma", role="adult"))[0] == 1
    monkeypatch.setattr(Household, "open", locked)
    assert (await run(config, "list"))[0] == 1


async def test_the_list_says_whose_voice_is_enrolled_and_who_must_enrol_again(
    tmp_path: Path,
) -> None:
    config = configuration(tmp_path)
    for name in ("Alpha", "Beta", "Gamma"):
        await run(config, "add", name, role="adult")
    home, _ = Household.open(config.database.url.get_secret_value())
    sample = NewVoiceprint(np.ones(192, np.float32), 2.0, 30.0)
    alpha, beta = home.find("Alpha"), home.find("Beta")
    assert alpha is not None and beta is not None
    home.enrol(alpha.id, [sample] * 5, model=speaker_model_id(config), keep=10)
    home.enrol(beta.id, [sample] * 5, model="an-older-model", keep=10)
    home.close()
    listed = (await run(config, "list"))[1]
    assert "Alpha  (voice: 5 samples)" in listed
    assert "Beta  (voice: enrol again (another model))" in listed
    assert "Gamma  (voice: not enrolled)" in listed


# --- jarvis permission (M3-05) -------------------------------------------------------


def test_permission_set_list_and_reset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = configuration(tmp_path)
    out = io.StringIO()
    assert commands.permission_command(config, ["set", "child", "lists", "denied"], out=out) == 0
    assert commands.permission_command(config, ["list"], out=out) == 0
    assert commands.permission_command(config, ["reset", "child", "lists"], out=out) == 0
    assert commands.permission_command(config, ["list"], out=out) == 0
    lines = out.getvalue().splitlines()
    assert lines == [
        "child: lists is now denied",
        "child  lists  denied",
        "child: lists is back to the table's",
        "No change to the permission table.",
    ]
    assert commands.permission_command(config, ["set", "child", "lists"], out=out) == 2
    assert "permission set <role|name>" in capsys.readouterr().err
    assert commands.permission_command(config, ["set", "child", "magic", "denied"], out=out) == 2
    assert "the category is one of" in capsys.readouterr().err


def test_permission_for_a_member_with_a_two_word_name(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    home, _ = Household.open(config.database.url.get_secret_value())
    member = home.add("Camille Alpha", "teen", "fr")
    home.close()
    out = io.StringIO()
    assert (
        commands.permission_command(config, ["set", "Camille", "Alpha", "home", "allowed"], out=out)
        == 0
    )
    assert commands.permission_command(config, ["list"], out=out) == 0
    assert commands.permission_command(config, ["reset", "child", "home"], out=out) == 0
    assert out.getvalue().splitlines() == [
        f"{member.id}: home is now allowed",
        "Camille Alpha  home  allowed",
        "child: home was not changed",
    ]


def test_log_shows_who_did_what_from_the_keyboard_and_by_voice(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    home, _ = Household.open(config.database.url.get_secret_value())
    member = home.add("Camille", "teen", "fr")
    log = home.action_log()
    log.decided(
        profile_id=member.id, tool="timer.start", arguments={"label": "pâtes"},
        decision="allowed", reason="allowed for teen",
    )  # fmt: skip
    log.decided(
        profile_id=None,
        tool="lists.add",
        arguments={},
        decision="denied",
        reason="denied for guest",
    )
    home.close()
    out = io.StringIO()
    assert commands.log_command(config, out=out) == 0
    shown = [line.split("  ", 1)[1].split() for line in out.getvalue().splitlines()]
    assert shown[0][:6] == [
        "keyboard",
        "command.profile.add",
        "allowed",
        "done",
        "-",
        '{"profile_id":',
    ]
    assert shown[1][:4] == ["Camille", "timer.start", "allowed", "decided"]
    assert "pâtes" in out.getvalue() and "allowed for teen" in out.getvalue()
    assert shown[2][:4] == ["guest", "lists.add", "denied", "decided"]

    out = io.StringIO()
    assert commands.log_command(config, name="camille", out=out) == 0
    # Their lines, and the keyboard's about them.
    assert [line.split()[2] for line in out.getvalue().splitlines()] == ["keyboard", "Camille"]
    for who, expected in (("keyboard", ["keyboard"]), ("guest", ["guest"])):
        out = io.StringIO()
        assert commands.log_command(config, name=who, out=out) == 0
        assert [line.split()[2] for line in out.getvalue().splitlines()] == expected


def test_log_today_and_an_unknown_name(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = configuration(tmp_path)
    out = io.StringIO()
    assert commands.log_command(config, today=True, out=out) == 0
    assert out.getvalue() == "No action logged.\n"
    home, _ = Household.open(config.database.url.get_secret_value())
    old = ActionLog(home.engine, clock=lambda: datetime.now(UTC) - timedelta(days=2))
    old.decided(profile_id=None, tool="t.old", arguments={}, decision="allowed", reason="r")
    home.action_log().decided(
        profile_id=None, tool="t.new", arguments={}, decision="allowed", reason="r"
    )
    home.close()
    out = io.StringIO()
    assert commands.log_command(config, today=True, out=out) == 0
    assert "t.new" in out.getvalue() and "t.old" not in out.getvalue()
    assert commands.log_command(config, name="Nobody", out=io.StringIO()) == 2
    assert "no such profile" in capsys.readouterr().err


async def test_an_export_from_the_keyboard_is_logged(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    home, _ = Household.open(config.database.url.get_secret_value())
    member = home.add("Camille", "teen", "fr")
    home.close()
    given: list[object] = []

    @asynccontextmanager
    async def plugins(config: JarvisConfig, action_log: object = None) -> AsyncIterator[None]:
        given.append(action_log)
        yield None

    code, _ = await run(config, "export", "Camille", plugins=plugins)
    assert code == 1  # the plugins did not load: incomplete
    assert given and given[0] is not None  # their calls would be logged as the keyboard
    home, _ = Household.open(config.database.url.get_secret_value())
    (*_, exported) = home.action_log().lines()
    home.close()
    assert (exported.tool, exported.arguments) == (
        "command.profile.export",
        {"profile_id": member.id},
    )
    assert exported.status == "failed"  # incomplete: never `done` (AGENTS rule 8)


async def test_an_export_the_log_cannot_record_is_not_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = configuration(tmp_path)
    home, _ = Household.open(config.database.url.get_secret_value())
    home.add("Camille", "teen", "fr")
    home.close()

    def locked(*_: object, **__: object) -> None:
        raise ActionLogError("the action log could not write (OperationalError)")

    monkeypatch.setattr(ActionLog, "command", locked)
    code, _ = await run(config, "export", "Camille")
    assert code == 1 and "nothing exported" in capsys.readouterr().err
    assert not (tmp_path / "exports").exists() or not list((tmp_path / "exports").iterdir())


def test_log_today_is_the_household_s_day(tmp_path: Path) -> None:
    config = configuration(tmp_path)  # Europe/Brussels: UTC+1 in December
    home, _ = Household.open(config.database.url.get_secret_value())
    for moment, tool in (
        (datetime(2026, 12, 22, 22, 30, tzinfo=UTC), "t.yesterday"),  # 23:30 local
        (datetime(2026, 12, 22, 23, 30, tzinfo=UTC), "t.today"),  # 00:30 local, the 23rd
    ):
        ActionLog(home.engine, clock=lambda moment=moment: moment).decided(
            profile_id=None, tool=tool, arguments={}, decision="allowed", reason="r"
        )
    home.close()
    out = io.StringIO()
    morning = datetime(2026, 12, 23, 8, 0, tzinfo=UTC)
    assert commands.log_command(config, today=True, out=out, now=lambda: morning) == 0
    assert "t.today" in out.getvalue() and "t.yesterday" not in out.getvalue()


def test_log_of_an_erased_member_shows_what_the_keyboard_did(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    home, _ = Household.open(config.database.url.get_secret_value())
    member = home.add("Camille", "teen", "fr")
    home.erase(member.id, tombstone=False)
    home.close()
    out = io.StringIO()
    assert commands.log_command(config, name=member.id, out=out) == 0
    tools = [line.split()[3] for line in out.getvalue().splitlines()]
    assert tools == ["command.profile.add", "command.profile.erase"]


def test_resume_lifts_the_pause_and_is_logged_as_the_keyboard(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    home, _ = Household.open(config.database.url.get_secret_value())
    since = home.pause(now=datetime(2026, 12, 26, 7, 30, tzinfo=UTC))
    home.close()
    out = io.StringIO()
    assert commands.resume_command(config, out=out) == 0
    assert out.getvalue() == "Resumed: paused since 2026-12-26 08:30 (Europe/Brussels).\n"
    home, _ = Household.open(config.database.url.get_secret_value())
    try:
        assert home.paused_since() is None
        (line,) = home.action_log().lines()
        assert (line.profile_id, line.tool, line.arguments, line.status) == (
            "prf_keyboard",
            "command.resume",
            {"paused_since": since},
            "done",
        )
    finally:
        home.close()


@pytest.mark.parametrize("damaged", ["not a time", ""])
def test_resume_lifts_a_pause_whose_time_is_damaged(tmp_path: Path, damaged: str) -> None:
    config = configuration(tmp_path)
    home, _ = Household.open(config.database.url.get_secret_value())
    home.pause()
    with home.engine.begin() as connection:
        connection.execute(update(schema.household).values(paused_since=damaged))
    home.close()
    out = io.StringIO()
    assert commands.resume_command(config, out=out) == 0
    assert out.getvalue() == "Resumed: paused since an unknown time (Europe/Brussels).\n"
    home, _ = Household.open(config.database.url.get_secret_value())
    try:
        assert home.paused_since() is None
    finally:
        home.close()


def test_resume_when_not_paused_changes_nothing_and_logs_nothing(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    out = io.StringIO()
    assert commands.resume_command(config, out=out) == 0
    assert out.getvalue() == commands.held_elsewhere("fr") + "\n"
    assert '("reprends")' in out.getvalue()
    home, _ = Household.open(config.database.url.get_secret_value())
    try:
        assert home.action_log().lines() == []
    finally:
        home.close()


def test_the_hint_names_the_household_s_own_word_for_resume() -> None:
    # PR 96 review: an English household says "resume", not "reprends".
    assert '("resume")' in commands.held_elsewhere("en")
    assert "reprends" not in commands.held_elsewhere("en")


def test_telegram_link_shows_a_code_until_when_and_that_jarvis_must_run(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    home, _ = Household.open(config.database.url.get_secret_value())
    camille = home.add("Camille Test", "teen", "fr")
    home.close()
    out = io.StringIO()
    moment = datetime(2026, 12, 27, 9, 0, tzinfo=UTC)
    assert (
        commands.telegram_command(config, ["link", "camille", "test"], out=out, now=lambda: moment)
        == 0
    )
    shown = out.getvalue()
    home, _ = Household.open(config.database.url.get_secret_value())
    try:
        (row,) = home.export(camille.id)["link_code"]
        line = home.action_log().lines()[-1]
    finally:
        home.close()
    assert f"/link {row['code']}" in shown
    assert "until 10:05 (Europe/Brussels)" in shown
    assert "Jarvis must be running" in shown
    assert line.tool == "command.telegram.link" and row["code"] not in repr(line)


@pytest.mark.parametrize("words", [[], ["link"], ["unlink"], ["forget", "camille"]])
def test_telegram_without_an_action_and_a_name_shows_the_usage(
    tmp_path: Path, words: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert commands.telegram_command(configuration(tmp_path), words) == 2
    assert commands.TELEGRAM_USAGE in capsys.readouterr().err


def test_telegram_link_for_an_unknown_name_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert commands.telegram_command(configuration(tmp_path), ["link", "nobody"]) == 1
    assert "no such profile" in capsys.readouterr().err


async def test_telegram_unlink_and_profile_list_show_the_accounts(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    home, _ = Household.open(config.database.url.get_secret_value())
    camille = home.add("Camille", "parent", "fr")
    home.use_link_code(home.link_code(camille.id).code, "telegram", "111")
    home.close()
    listed = (await run(config, "list"))[1]
    assert "Camille  (voice: not enrolled; Telegram: 1 account)" in listed
    out = io.StringIO()
    assert commands.telegram_command(config, ["unlink", "camille"], out=out) == 0
    assert out.getvalue() == "Camille: 1 Telegram account unlinked.\n"
    listed = (await run(config, "list"))[1]
    assert "Camille  (voice: not enrolled)" in listed


async def test_profile_list_counts_accounts_and_unlink_of_an_unknown_name_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = configuration(tmp_path)
    home, _ = Household.open(config.database.url.get_secret_value())
    camille = home.add("Camille", "parent", "fr")
    for account in ("111", "222"):
        home.use_link_code(home.link_code(camille.id).code, "telegram", account)
    home.close()
    assert "Camille  (voice: not enrolled; Telegram: 2 accounts)" in (await run(config, "list"))[1]
    assert commands.telegram_command(config, ["unlink", "nobody"]) == 1
    assert "no such profile" in capsys.readouterr().err


def test_telegram_link_without_a_token_says_nothing_will_read_the_code(tmp_path: Path) -> None:
    config = configuration(tmp_path)
    home, _ = Household.open(config.database.url.get_secret_value())
    home.add("Camille", "parent", "fr")
    home.close()
    out = io.StringIO()
    assert commands.telegram_command(config, ["link", "camille"], out=out) == 0
    assert "JARVIS__TELEGRAM__TOKEN is not set" in out.getvalue()
    with_token = config.model_copy(update={"telegram": TelegramSettings(token="42:x")})  # type: ignore[arg-type]
    out = io.StringIO()
    assert commands.telegram_command(with_token, ["link", "camille"], out=out) == 0
    assert "JARVIS__TELEGRAM__TOKEN" not in out.getvalue()
