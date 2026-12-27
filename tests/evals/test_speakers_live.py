"""The family session's scores (ticket M3-04). Scores are made up; ids are opaque."""

from __future__ import annotations

import json
from pathlib import Path

from jarvis.evals import speakers_live
from jarvis.evals.speakers_live import LiveTurn, _closest
from jarvis.shared.config import SpeakerIdSettings

SETTINGS = SpeakerIdSettings(backend="fake", threshold=0.65, margin=0.1)
ROLES = {"prf_p": "parent", "prf_c": "child"}


def turns() -> list[LiveTurn]:
    return [
        LiveTurn("prf_p", 2.0, {"prf_p": 0.80, "prf_c": 0.20}),  # recognised
        LiveTurn("prf_p", 2.0, {"prf_p": 0.55, "prf_c": 0.10}),  # missed
        LiveTurn("prf_c", 2.0, {"prf_p": 0.72, "prf_c": 0.70}),  # close: the child's role
        LiveTurn("prf_c", 2.0, {"prf_p": 0.90, "prf_c": 0.40}),  # wrong: taken for the parent
        LiveTurn("prf_c", 0.6, {"prf_p": 0.95, "prf_c": 0.10}),  # too short: not counted
        LiveTurn(None, 2.0, {"prf_p": 0.30, "prf_c": 0.20}),  # a guest, stays one
        LiveTurn(None, 2.0, {"prf_p": 0.66, "prf_c": 0.10}),  # a guest taken for a member
    ]


def test_a_session_counts_what_the_threshold_does_to_each_turn() -> None:
    run = speakers_live.summarise(turns(), ROLES, model="m", settings=SETTINGS)
    at = run.at_threshold
    assert (at.member_turns, at.recognised, at.missed, at.close, at.wrong) == (4, 1, 1, 1, 1)
    assert (at.guest_turns, at.guests_taken) == (2, 1)
    assert run.short == 1 and run.members == 2
    assert run.highest_other == 0.90  # the child's voice on the parent's profile
    assert [found.threshold for found in run.sweep] == list(speakers_live.SWEEP)
    assert run.per_member["prf_p"].recognised == 1


def test_the_report_names_members_and_the_saved_line_does_not(tmp_path: Path) -> None:
    run = speakers_live.summarise(turns(), ROLES, model="m", settings=SETTINGS)
    text = speakers_live.report(run, {"prf_p": "Camille", "prf_c": "Alpha"})
    assert "Camille: recognised 50% of 2" in text and "0.90" in text
    path = speakers_live.save(run, tmp_path / "speakers-live.md")
    saved = path.read_text("utf-8")
    assert "Camille" not in saved and "prf_" not in saved
    assert saved.splitlines()[-1].startswith("| 20") and "| 2 | 4 | 2 | 1 |" in saved
    (details,) = tmp_path.glob("speakers-live-*.json")
    data = json.loads(details.read_text("utf-8"))
    assert "Camille" not in details.read_text("utf-8") and len(data["turns"]) == 7


def test_a_score_that_is_not_a_number_counts_as_a_guest_s_turn_as_in_production() -> None:
    nan = float("nan")
    damaged = [
        LiveTurn("prf_p", 2.0, {"prf_p": nan, "prf_c": 0.2}),
        LiveTurn(None, 2.0, {"prf_p": 0.3, "prf_c": nan}),
    ]
    run = speakers_live.summarise(damaged, ROLES, model="m", settings=SETTINGS)
    at = run.at_threshold
    assert (at.missed, at.wrong, at.guests_taken) == (1, 0, 0)
    assert run.highest_other == 0.3  # the NaN is left out


def test_a_damaged_score_is_saved_as_null_and_nothing_measured_reads_n_a(tmp_path: Path) -> None:
    alone = [LiveTurn("prf_p", 2.0, {"prf_p": float("nan")})]
    run = speakers_live.summarise(alone, ROLES, model="m", settings=SETTINGS)
    text = speakers_live.report(run, {"prf_p": "Camille"})
    assert "median n/a, lowest n/a" in text and "someone else's profile: n/a" in text
    speakers_live.save(run, tmp_path / "speakers-live.md")
    (details,) = tmp_path.glob("speakers-live-*.json")
    assert json.loads(details.read_text("utf-8"))["turns"][0]["scores"] == {"prf_p": None}


def test_own_scores_leave_out_short_turns_and_nothing_measured_is_n_a() -> None:
    members_only = [
        LiveTurn("prf_p", 2.0, {"prf_p": 0.80, "prf_c": 0.20}),
        LiveTurn("prf_p", 0.5, {"prf_p": 0.10, "prf_c": 0.05}),  # "Oui.": not identified
    ]
    run = speakers_live.summarise(members_only, ROLES, model="m", settings=SETTINGS)
    text = speakers_live.report(run, {"prf_p": "Camille"})
    assert "lowest 0.80" in text and "guests taken for a member n/a" in text


def test_the_closest_profiles_come_best_first_and_a_damaged_score_last() -> None:
    said: list[tuple[str, dict[str, object]]] = []
    scores = {"prf_a": 0.31, "prf_b": float("nan"), "prf_c": 0.59, "prf_d": 0.12}
    _closest(
        scores, {"prf_a": "Camille", "prf_c": "Alpha"}, lambda key, **kw: said.append((key, kw))
    )
    assert said == [("speaker_session.closest", {"scores": "Alpha 0.59, Camille 0.31, prf_d 0.12"})]


def test_a_damaged_score_shown_reads_n_a_last() -> None:
    said: list[tuple[str, dict[str, object]]] = []
    _closest(
        {"prf_a": float("nan"), "prf_c": 0.59},
        {"prf_c": "Alpha"},
        lambda k, **kw: said.append((k, kw)),
    )
    assert said == [("speaker_session.closest", {"scores": "Alpha 0.59, prf_a n/a"})]


def test_the_exit_share_counts_every_member_request_and_reports_short_ones_apart(
    tmp_path: Path,
) -> None:
    # M3-10: a member taken for a guest or someone else is wrong; a request too short to
    # identify ("qui me parle ?" first) is wrong too, reported apart; close is not correct.
    short_guest = LiveTurn(None, 0.5, {"prf_p": 0.10, "prf_c": 0.10})  # a guest's, not counted
    run = speakers_live.summarise([*turns(), short_guest], ROLES, model="m", settings=SETTINGS)
    assert (run.short, run.member_short) == (2, 1) and speakers_live.exit_share(run) == (1, 5)
    text = speakers_live.report(run, {"prf_p": "Camille", "prf_c": "Alpha"})
    assert "correct 20.0% of 5 members' requests" in text
    assert "missed 1, someone else 1, close 1, too short 1" in text
    saved = speakers_live.save(run, tmp_path / "speakers-live.md").read_text("utf-8")
    assert "| 2 | 4 | 2 | 2 | 1 | 0.65 | 0.10 | 20.0% | 25.0% |" in saved


def test_a_results_file_of_the_old_format_gets_a_table_of_its_own(tmp_path: Path) -> None:
    path = tmp_path / "speakers-live.md"
    old = "# The family session (M3-04)\n\n| Date (UTC) | Model | Members |\n| --- | --- | --- |\n"
    path.write_text(old + "| 2026-12-20T20:00 | m | 4 |\n", encoding="utf-8")
    run = speakers_live.summarise(turns(), ROLES, model="m", settings=SETTINGS)
    lines = speakers_live.save(run, path).read_text("utf-8").splitlines()
    assert lines[4] == "| 2026-12-20T20:00 | m | 4 |"  # kept as it was
    assert sum(line.startswith("| Date (UTC) |") for line in lines) == 2
    assert "| Correct |" in lines[-3] and lines[-1].endswith("| 0.90 |")
