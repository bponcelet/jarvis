"""Facts kept in SQLite (ticket P-06): they survive a restart, a deletion is immediate."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from jarvis.services.memory.store import FactStore

START = datetime(2026, 12, 7, 18, 0, tzinfo=UTC)


class Clock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


def texts(store: FactStore) -> list[str]:
    return [fact.text for fact in store.all()]


def test_a_fact_survives_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "data" / "memory.sqlite3"  # the folder is created
    store = FactStore(path)
    fact = store.add("ton frère s'appelle Antoine", "fr")
    store.close()

    reopened = FactStore(path)
    (kept,) = reopened.all()
    assert kept == fact
    assert kept.id.startswith("fact_") and kept.lang == "fr"
    assert kept.scope == "household" and kept.profile_id is None
    reopened.close()


def test_facts_come_newest_first_with_utc_times() -> None:
    store = FactStore(":memory:", clock=Clock())
    store.add("le chat s'appelle Moustache", "fr")
    store.add("the car is blue", "en")
    assert texts(store) == ["the car is blue", "le chat s'appelle Moustache"]
    assert store.all()[0].created_at == START + timedelta(seconds=2)


def test_a_deletion_is_immediate_and_durable(tmp_path: Path) -> None:
    path = tmp_path / "memory.sqlite3"
    store = FactStore(path)
    first = store.add("le chat s'appelle Moustache", "fr")
    store.add("ton frère s'appelle Antoine", "fr")

    assert store.delete(first.id)
    assert texts(store) == ["ton frère s'appelle Antoine"]
    assert not store.delete(first.id)
    store.close()
    assert texts(FactStore(path)) == ["ton frère s'appelle Antoine"]


def test_an_in_memory_store_starts_empty() -> None:
    assert FactStore(":memory:").all() == []
