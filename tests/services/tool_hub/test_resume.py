""" "Reprends", Jarvis's own control tool built into the registry (ticket M3-07 PR 4,
ADR 0018 amended): never offered to the model, a parent's whatever the cells, logged
like any call and never run without its line; it lifts the pause "stop everything" set."""

from __future__ import annotations

import asyncio
from typing import Any

from jarvis.services.policy.policy import Overrides, Policy
from jarvis.services.tool_hub.control import PAUSE_WAIT_MS, RESUME
from jarvis.shared.engines import ToolCallRequest
from jarvis.shared.events import Decision, ToolStatus
from jarvis.shared.i18n import t

from .test_control import SINCE, Home, Keeper, Stubborn

ROLES = {"mum": "parent", "uncle": "adult", "kid": "child"}


def home(keeper: Keeper | None = None, **kwargs: Any) -> Home:
    policy = kwargs.pop("policy", None) or Policy(roles=ROLES)  # type: ignore[arg-type]
    return Home(keeper or Keeper(), policy, **kwargs)


async def resume(place: Home, profile_id: str | None, role: Any = None) -> Any:
    return await place.tools.resume(
        conversation_id="c", lang="fr", profile_id=profile_id, role=role
    )


async def test_a_parent_lifts_the_pause_and_it_is_said() -> None:
    keeper = Keeper()
    place = home(keeper)
    await place.stop_everything()
    outcome = await resume(place, "mum")
    assert outcome is not None and outcome.status is ToolStatus.DONE
    assert outcome.speech == t("resume.done", "fr") and outcome.data == {"paused_since": SINCE}
    assert keeper.steps == ["hold", "pause", "resume"] and keeper.wait_ms == PAUSE_WAIT_MS


async def test_nothing_to_lift_is_said_so() -> None:
    outcome = await resume(home(), "mum")
    assert outcome is not None and outcome.status is ToolStatus.DONE
    assert outcome.speech == t("resume.not_paused", "fr")


async def test_it_is_refused_to_an_adult_a_child_and_a_guest() -> None:
    keeper = Keeper()
    place = home(keeper)
    await place.stop_everything()
    for profile_id, role in (("uncle", None), ("kid", None), (None, "guest")):
        outcome = await resume(place, profile_id, role)
        assert outcome is not None and outcome.denied and outcome.status is ToolStatus.FAILED
    assert keeper.steps == ["hold", "pause"]  # still paused


async def test_no_cell_opens_it_to_a_child() -> None:
    cells = Overrides(roles={("child", "resume"): Decision.ALLOWED})
    keeper = Keeper()
    place = home(keeper, policy=Policy(roles=ROLES, overrides=lambda: cells))  # type: ignore[arg-type]
    outcome = await resume(place, "kid")
    assert outcome is not None and outcome.denied and "resume" not in keeper.steps


async def test_it_is_never_offered_and_the_model_cannot_call_it() -> None:
    keeper = Keeper()
    place = home(keeper)
    await place.stop_everything()
    name = RESUME.replace(".", "_")
    assert name not in {spec.name for spec in place.tools.specs("mum")}
    request = ToolCallRequest(id="m1", name=name, arguments={"what": "initiatives"})
    _, outcome = await place.tools.run(
        request, conversation_id="c", profile_id="mum", lang="fr", role=None
    )
    assert outcome.status is ToolStatus.FAILED and "resume" not in keeper.steps


async def test_it_is_logged_like_any_call() -> None:
    place = home()
    await resume(place, "mum")
    decided, started = place.recorder.lines
    assert (decided["tool"], decided["decision"]) == (RESUME, "allowed")
    assert (started["tool"], started["status"]) == (RESUME, "done")


async def test_it_is_not_run_without_its_line() -> None:
    # Unlike "stop everything": lifting the pause is a parent's act, kept in the log.
    keeper = Keeper()
    place = home(keeper, failing=True)
    outcome = await resume(place, "mum")
    assert outcome is not None and outcome.status is ToolStatus.FAILED
    assert "resume" not in keeper.steps


async def test_a_pause_that_cannot_be_lifted_is_said() -> None:
    keeper = Keeper(failing=True)
    outcome = await resume(home(keeper), "mum")
    assert outcome is not None and outcome.status is ToolStatus.FAILED  # rule 8
    assert outcome.speech == t("resume.not_saved", "fr")


async def test_a_resume_during_a_halt_lifts_the_pause_that_halt_writes() -> None:
    # "Reprends" while "arrête tout" waits for a call to stop: lifted once it is written,
    # never written again after the resume.
    keeper = Keeper()
    place = Stubborn(keeper)
    place.tools._policy = Policy(roles=ROLES)  # type: ignore[arg-type]
    running = asyncio.ensure_future(place.run("pantry_fill"))
    await place.started.wait()
    halting = asyncio.ensure_future(place.stop_everything())
    await asyncio.sleep(0.05)  # in the halt, waiting for the call to stop
    outcome = await resume(place, "mum")
    await asyncio.gather(halting, running, return_exceptions=True)
    assert keeper.steps == ["hold", "pause", "resume"]
    assert outcome is not None and outcome.speech == t("resume.done", "fr")
