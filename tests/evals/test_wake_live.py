"""The wake-word session's sums (ticket M1-07): scores only, generated here."""

from __future__ import annotations

import json
from pathlib import Path

from jarvis.evals.wake_live import WakeRun, peak, report, save, wakes


def test_the_peak_is_the_best_score_held_for_the_frames_in_a_row() -> None:
    scores = [0.1, 0.99, 0.2, 0.97, 0.98, 0.3]
    assert peak(scores) == 0.99
    assert peak(scores, 2) == 0.97  # 0.99 alone, 0.97 then 0.98
    assert peak([0.5], 2) is None


def test_a_wake_then_listening_hides_the_frames_after_it() -> None:
    scores = [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    assert wakes(scores, 0.5, 1, refractory=0) == 4
    assert wakes(scores, 0.5, 1, refractory=3) == 2  # frames 2 to 4 cannot wake
    assert wakes(scores, 0.5, 2, refractory=0) == 1  # the lone last frame is not a run
    assert wakes(scores, 1.5, 1, refractory=0) == 0


def run() -> WakeRun:
    window_heard = [0.1] * 10 + [0.9999] + [0.1] * 39
    window_twice = [0.1] * 10 + [0.9995, 0.9996] + [0.1] * 38
    window_missed = [0.1] * 10 + [0.99] + [0.1] * 39
    background = [0.0] * 3700 + [0.9991] + [0.0] * 49  # 5 min
    return WakeRun(
        model="wakeword-test.npz",
        threshold=0.9998,
        frame_s=0.08,
        windows=[window_heard, window_twice, window_missed],
        background=background,
    )


def test_the_report_gives_each_threshold_with_one_and_two_frames() -> None:
    shown = report(run())
    assert "3 phrases, 5.0 min without the word" in shown
    assert "at 0.99980 (one frame): heard 1 of 3 (33%), 0 false wakes (0.0 per hour)" in shown
    assert "lowest 0.99000, median 0.99960, highest 0.99990" in shown
    assert "the highest score without the word: 0.99910 (one frame), 0.00000" in shown
    # At 0.999, the three: two phrases heard; one false wake in 5 min, 12 per hour.
    assert "  0.99900: 67%, 12.0 | 33%, 0.0" in shown
    assert "  0.99980: 33%, 0.0 | 0%, 0.0  <- jarvis talk" in shown


def test_saved_results_hold_rates_and_scores_only(tmp_path: Path) -> None:
    path = save(run(), tmp_path / "wake-live.md")
    line = path.read_text("utf-8").splitlines()[-1]
    assert "| wakeword-test.npz | 3 | 5.0 | 0.99980 | 33% | 0.0 | 0.99000 | 0.99910 |" in line
    (details,) = tmp_path.glob("wake-live-*.json")
    data = json.loads(details.read_text("utf-8"))
    assert len(data["windows"]) == 3 and len(data["background"]) == 3750
    assert {p["run"] for p in data["sweep"]} == {1, 2}


def test_the_median_of_an_even_count_is_between_the_middle_two() -> None:
    session = run()
    session.windows.append([0.5])
    assert "lowest 0.50000, median 0.99480, highest 0.99990" in report(session)
