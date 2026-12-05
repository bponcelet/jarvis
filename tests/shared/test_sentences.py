"""Splitting the streamed LLM answer into sentences to speak (ticket P-04)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable

import pytest

from jarvis.shared.sentences import SentenceSplitter, sentences, speakable


def split(text: str, *, pieces: int = 1, **options: int) -> list[str]:
    """Feed `text` in chunks of `pieces` characters, as a stream would, then flush."""
    splitter = SentenceSplitter(**options)
    out: list[str] = []
    for start in range(0, len(text), pieces):
        out += splitter.feed(text[start : start + pieces])
    return out + splitter.flush()


@pytest.mark.parametrize("pieces", [1, 3, 1000])
def test_sentences_end_at_final_punctuation(pieces: int) -> None:
    text = "Il est dix heures. Tu veux un café ? Bonne journée ! À plus…"
    assert split(text, pieces=pieces) == [
        "Il est dix heures.",
        "Tu veux un café ?",
        "Bonne journée !",
        "À plus…",
    ]


def test_a_sentence_is_complete_only_once_the_next_one_starts() -> None:
    splitter = SentenceSplitter()
    assert splitter.feed("Il est dix heures.") == []  # could be "10 heures.5" or "M."
    assert splitter.feed(" Il") == ["Il est dix heures."]
    assert splitter.flush() == ["Il"]


@pytest.mark.parametrize(
    "text",
    [
        "Demande à M. Dupont de rappeler.",
        "Mme. Martin arrive.",
        "Le Dr. House est fictif.",
        "Il fait 3.5 degrés.",
        "Rendez-vous à 14 h 30, au n° 12 av. Louise.",
        "C'est J. Dupont qui l'a dit.",
        "Prends du pain, du lait, etc. pour demain.",
    ],
)
def test_abbreviations_initials_and_numbers_do_not_end_a_sentence(text: str) -> None:
    assert split(text, first_clause_chars=1000) == [text]  # no cut at a comma here


def test_ellipsis_written_as_three_dots() -> None:
    assert split("Voyons... Il est midi.") == ["Voyons...", "Il est midi."]


def test_closing_quotes_stay_with_their_sentence() -> None:
    assert split("Il a dit « bonjour. » Puis il est parti.") == [
        "Il a dit « bonjour. »",
        "Puis il est parti.",
    ]


def test_a_new_line_ends_a_sentence() -> None:
    assert split("Voici la liste\nDu pain\nDu lait") == ["Voici la liste", "Du pain", "Du lait"]


def test_a_long_first_sentence_is_cut_at_a_comma_to_speak_sooner() -> None:
    text = (
        "Pour aller à la gare depuis la maison en voiture, prends la deuxième à droite, "
        "puis continue tout droit. Ensuite, tu y es."
    )
    assert split(text, first_clause_chars=40) == [
        "Pour aller à la gare depuis la maison en voiture,",
        "prends la deuxième à droite, puis continue tout droit.",  # only the first is cut
        "Ensuite, tu y es.",
    ]


def test_a_short_first_clause_is_not_cut() -> None:
    assert split("Oui, il est dix heures.", first_clause_chars=40) == ["Oui, il est dix heures."]


def test_by_default_the_first_clause_is_cut_after_20_characters() -> None:
    # P-04 measurement: the first audio waits for the whole first piece to be written and
    # synthesized, at about 40 ms per character on the dev laptop.
    assert split("Oui, il est dix heures.") == ["Oui, il est dix heures."]
    assert split("Pour un œuf dur bien cuit, compte dix minutes dans l'eau bouillante.") == [
        "Pour un œuf dur bien cuit,",
        "compte dix minutes dans l'eau bouillante.",
    ]


def test_text_without_any_break_is_cut_at_a_space() -> None:
    text = " ".join(["mot"] * 200)
    parts = split(text, max_chars=120)
    assert all(len(part) <= 120 for part in parts)
    assert " ".join(parts) == text


def test_blank_text_gives_nothing() -> None:
    assert split("   \n  ") == []


@pytest.mark.parametrize(
    ("raw", "spoken"),
    [
        ("**Attention** : il pleut.", "Attention : il pleut."),
        ("## Météo", "Météo"),
        ("- du pain", "du pain"),
        ("1. du lait", "du lait"),
        ("Tape `jarvis check`.", "Tape jarvis check."),
        ("Le site est https://example.org/page.", "Le site est example.org."),
        ("Un  texte\t espacé", "Un texte espacé"),
    ],
)
def test_speakable_removes_what_should_not_be_read_aloud(raw: str, spoken: str) -> None:
    assert speakable(raw) == spoken


async def stream(pieces: Iterable[str]) -> AsyncIterator[str]:
    for piece in pieces:
        yield piece


async def test_sentences_from_a_stream_are_speakable() -> None:
    pieces = ["**Il ", "est** dix", " heures. ", "- Bonne", " journée !"]
    assert [s async for s in sentences(stream(pieces))] == ["Il est dix heures.", "Bonne journée !"]


async def test_sentences_skip_parts_with_nothing_to_say() -> None:
    assert [s async for s in sentences(stream(["Oui. ", "*** ", "Non."]))] == ["Oui.", "Non."]


async def test_closing_the_sentences_closes_the_text_stream() -> None:
    closed = False

    async def model() -> AsyncIterator[str]:
        nonlocal closed
        try:
            for index in range(100):
                yield f"Phrase {index}. "
        finally:
            closed = True

    stream = sentences(model())
    assert await anext(stream) == "Phrase 0."
    await stream.aclose()
    assert closed
