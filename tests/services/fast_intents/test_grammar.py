"""Timers and the time without the model: the grammar (ticket M2-04)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from jarvis.services.fast_intents.grammar import (
    GrammarError,
    load_grammar,
    match,
    parse_duration,
    words,
)


def call(text: str, lang: str = "fr") -> tuple[str, dict[str, Any]] | None:
    found = match(text, lang, "Jarvis")
    return None if found is None else (found.tool, found.arguments)


@pytest.mark.parametrize(
    ("spoken", "seconds"),
    [
        ("dix minutes", 600),
        ("10 minutes", 600),
        ("vingt-cinq minutes", 1500),
        ("vingt et une minutes", 1260),
        ("soixante-dix secondes", 70),
        ("quatre-vingt-dix secondes", 90),
        ("dix-sept minutes", 1020),
        ("une demi-heure", 1800),
        ("un quart d'heure", 900),
        ("trois quarts d'heure", 2700),
        ("une heure et demie", 5400),
        ("1 h 30", 5400),
        ("1h30", 5400),
        ("deux minutes trente", 150),
        ("quatre minutes et demie", 270),
        ("2 heures et 10 minutes", 7800),
        ("1,5 minute", 90),
        ("90 secondes", 90),
    ],
)
def test_french_durations(spoken: str, seconds: float) -> None:
    assert parse_duration(words(spoken), "fr") == seconds


@pytest.mark.parametrize(
    ("spoken", "seconds"),
    [
        ("ten minutes", 600),
        ("twenty-five minutes", 1500),
        ("half an hour", 1800),
        ("an hour and a half", 5400),
        ("a minute and a half", 90),
        ("1 h 30", 5400),
        ("45 seconds", 45),
        ("2.5 minutes", 150),
    ],
)
def test_english_durations(spoken: str, seconds: float) -> None:
    assert parse_duration(words(spoken), "en") == seconds


@pytest.mark.parametrize(
    "spoken",
    [
        "",
        "minutes",
        "dix",
        "dix pommes",
        "trente vingt minutes",
        "deux secondes trois minutes",
        "zéro minute",
        "quand le four sera chaud",
        "deux jours",
    ],
)
def test_what_is_not_a_duration(spoken: str) -> None:
    assert parse_duration(words(spoken), "fr") is None


@pytest.mark.parametrize(
    ("question", "arguments"),
    [
        ("Mets un minuteur de 10 minutes pour les pâtes", {"label": "pâtes", "minutes": 10}),
        ("Jarvis, minuteur de dix minutes pour les pâtes.", {"label": "pâtes", "minutes": 10}),
        (
            "Peux-tu mettre un minuteur de 10 secondes pour les pâtes ?",
            {"label": "pâtes", "minutes": 10 / 60},
        ),
        ("Mets un minuteur d'une heure et demie pour le rôti", {"label": "rôti", "minutes": 90}),
        ("Un minuteur d'un quart d'heure pour la sieste", {"label": "sieste", "minutes": 15}),
        (
            "Un minuteur de deux minutes trente, s'il te plaît",
            {"label": "minuteur", "minutes": 2.5},
        ),
        (
            "Lance un minuteur de 4 minutes et demie pour le thé noir",
            {"label": "thé noir", "minutes": 4.5},
        ),
        (
            "Mets un minuteur de 3 minutes pour les brosses à dents",
            {"label": "brosses à dents", "minutes": 3},
        ),
        ("Minuteur une minute", {"label": "minuteur", "minutes": 1}),
        ("Fais un compte à rebours de 30 minutes", {"label": "minuteur", "minutes": 30}),
        ("Démarre un chrono de deux minutes", {"label": "minuteur", "minutes": 2}),
        ("Préviens-moi dans vingt minutes", {"label": "minuteur", "minutes": 20}),
        ("Dans dix minutes, tu me préviens", {"label": "minuteur", "minutes": 10}),
        ("Peux-tu me prévenir dans une demi-heure ?", {"label": "minuteur", "minutes": 30}),
        ("Compte cinq minutes pour la lessive", {"label": "lessive", "minutes": 5}),
        (
            "J'ai besoin d'un minuteur de 25 minutes pour travailler",
            {"label": "travailler", "minutes": 25},
        ),
        ("Mets un minuteur de 5 minutes pour l'eau", {"label": "eau", "minutes": 5}),
        (
            "Jarvis, un minuteur de 5 minutes pour le riz, s'il te plaît, Jarvis",
            {"label": "riz", "minutes": 5},
        ),
    ],
)
def test_french_timer_start(question: str, arguments: dict[str, Any]) -> None:
    found = call(question)
    assert found is not None and found[0] == "timer.start"
    assert found[1]["label"] == arguments["label"]
    assert found[1]["minutes"] == pytest.approx(arguments["minutes"])


@pytest.mark.parametrize(
    ("question", "label"),
    [
        ("Annule le minuteur des pâtes", "pâtes"),
        ("Arrête le minuteur du thé", "thé"),
        ("Laisse tomber le minuteur des œufs", "œufs"),
        ("Supprime le minuteur de la lessive", "lessive"),
        ("Tu peux annuler le minuteur des pâtes ?", "pâtes"),
        ("Plus besoin du minuteur pour le gâteau", "gâteau"),
        ("Annule mon minuteur", "minuteur"),
        ("Arrête le minuteur", "minuteur"),
    ],
)
def test_french_timer_cancel(question: str, label: str) -> None:
    assert call(question) == ("timer.cancel", {"label": label})


@pytest.mark.parametrize(
    ("question", "label"),
    [
        ("Combien de temps reste-t-il sur le minuteur des pâtes ?", "pâtes"),
        ("Il reste combien de temps ?", "all"),
        ("Où en est mon minuteur ?", "all"),
        ("Quels minuteurs sont en cours ?", "all"),
        ("Quels sont mes minuteurs ?", "all"),
        ("Le minuteur des pâtes en est où ?", "pâtes"),
        ("Il me reste combien sur le minuteur ?", "all"),
        ("J'ai des minuteurs en cours ?", "all"),
    ],
)
def test_french_timer_list(question: str, label: str) -> None:
    assert call(question) == ("timer.list", {"label": label})


@pytest.mark.parametrize(
    "question",
    [
        "Quelle heure est-il ?",
        "Il est quelle heure ?",
        "Il est quelle heure, Jarvis ?",
        "Quelle heure il est ?",
        "Et maintenant, quelle heure est-il ?",
        "Tu as l'heure ?",
        "Dis-moi l'heure, s'il te plaît",
        "Donne-moi l'heure",
        "Peux-tu me dire l'heure ?",
    ],
)
def test_french_time(question: str) -> None:
    assert call(question) == ("time.now", {"detail": "time"})


@pytest.mark.parametrize(
    "question",
    [
        # Near misses: the model answers them, as before M2-04.
        "Mets un minuteur quand le four sera chaud",
        "Rappelle-moi de sortir le gâteau dans 25 minutes",
        "Mets un minuteur de dix minutes pour que je n'oublie pas le four",
        "Mets un minuteur pour les pâtes",
        "Mets un minuteur de deux jours",
        "Combien de temps avant que le gâteau soit prêt ?",
        "Combien de temps pour aller à Paris ?",
        "Il reste combien sur les pâtes ?",
        "Il est déjà huit heures ?",
        "Quelle heure est-il à New York ?",
        "À quelle heure ferme la boulangerie ?",
        "Quel jour sommes-nous ?",
        "Annule mon rendez-vous de demain",
        "Oublie le minuteur des pâtes et parle-moi de la météo",
        "Arrête.",
        # Review of M2-04: an answer naming a timer, negations, odd labels.
        "Le minuteur de dix minutes.",
        "Mon minuteur de cinq minutes pour les pâtes",
        "Ne mets pas de minuteur de dix minutes",
        "N'annule pas le minuteur des pâtes",
        "Mets un minuteur de dix minutes pour les",
        "Mets un minuteur de dix minutes pour moi",
        "Mets un minuteur de dix minutes pour les pâtes de Jarvis",
        "Mets un minuteur de 1 h 90",
        "Mets un minuteur de vingt dix minutes",
        "Mets un minuteur de 1.5 minute",
    ],
)
def test_near_misses_go_to_the_model(question: str) -> None:
    assert call(question) is None


@pytest.mark.parametrize(
    ("question", "found"),
    [
        ("Set a timer for ten minutes for the pasta", ("timer.start", "pasta", 10)),
        ("Set a ten minute timer", ("timer.start", "timer", 10)),
        ("Jarvis, start a timer for half an hour, please", ("timer.start", "timer", 30)),
        ("Let me know in five minutes", ("timer.start", "timer", 5)),
        ("Timer for 90 seconds", ("timer.start", "timer", 1.5)),
    ],
)
def test_english_timer_start(question: str, found: tuple[str, str, float]) -> None:
    got = call(question, "en")
    assert got is not None and got[0] == found[0]
    assert got[1]["label"] == found[1] and got[1]["minutes"] == pytest.approx(found[2])


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Cancel the pasta timer", ("timer.cancel", {"label": "pasta"})),
        ("Stop the timer for the eggs", ("timer.cancel", {"label": "eggs"})),
        ("Cancel my timer", ("timer.cancel", {"label": "timer"})),
        ("How much time is left?", ("timer.list", {"label": "all"})),
        ("How long is left on the pasta timer?", ("timer.list", {"label": "pasta"})),
        ("What timers are running?", ("timer.list", {"label": "all"})),
        ("What time is it?", ("time.now", {"detail": "time"})),
        ("What's the time, Jarvis?", ("time.now", {"detail": "time"})),
        ("Do you have the time?", ("time.now", {"detail": "time"})),
    ],
)
def test_english_cancel_list_and_time(question: str, expected: tuple[str, Any]) -> None:
    assert call(question, "en") == expected


@pytest.mark.parametrize(
    "question",
    [
        "Set a timer when the oven is hot",
        "What time does the bakery open?",
        "Stop.",
        "Set a timer for 1,000 seconds",
        "Don't set a timer for ten minutes",
        "Set a timer for ten minutes for me",
        "Set a timer for ten minutes for i'm late",
    ],
)
def test_english_near_misses(question: str) -> None:
    assert call(question, "en") is None


def test_a_language_without_a_grammar_has_no_fast_path() -> None:
    assert match("Quelle heure est-il ?", "xx", "Jarvis") is None


def test_every_language_with_messages_has_a_grammar() -> None:
    root = Path("locales")
    for messages in root.glob("*/messages.yaml"):
        assert (messages.parent / "fast_intents.yaml").exists(), messages.parent.name


def test_a_pattern_naming_an_unknown_word_list_is_refused(tmp_path: Path) -> None:
    (tmp_path / "xx").mkdir()
    (tmp_path / "xx" / "fast_intents.yaml").write_text(
        "intents:\n  time.now:\n    patterns: ['{nowhere} time']\n", encoding="utf-8"
    )
    with pytest.raises(GrammarError, match="nowhere"):
        load_grammar("xx", tmp_path)


def test_a_word_list_whose_name_yaml_reads_as_a_boolean_is_refused(tmp_path: Path) -> None:
    (tmp_path / "xx").mkdir()
    (tmp_path / "xx" / "fast_intents.yaml").write_text(
        "words:\n  on: 'to|on'\nintents: {}\n", encoding="utf-8"
    )
    with pytest.raises(GrammarError, match="quote"):
        load_grammar("xx", tmp_path)


def test_a_broken_grammar_leaves_the_request_to_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(lang: str) -> None:
        raise GrammarError("broken")

    monkeypatch.setattr("jarvis.services.fast_intents.grammar.load_grammar", broken)
    assert match("Quelle heure est-il ?", "fr", "Jarvis") is None


# --- Shared lists (M2-05) -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "arguments"),
    [
        ("Ajoute du lait à la liste de courses.", {"item": "lait", "list": "courses"}),
        ("Jarvis, ajoute des œufs à la liste des courses", {"item": "œufs", "list": "courses"}),
        ("Rajoute du pain sur la liste de courses", {"item": "pain", "list": "courses"}),
        ("Mets des piles sur la liste des courses", {"item": "piles", "list": "courses"}),
        ("Ajoute lait demi-écrémé à la liste de courses",
         {"item": "lait demi écrémé", "list": "courses"}),
        ("Ajoute 6 œufs à la liste de courses", {"item": "6 œufs", "list": "courses"}),
        ("Ajoute réparer le vélo à la liste des tâches",
         {"item": "réparer le vélo", "list": "tâches"}),
        ("Peux-tu ajouter du beurre à ma liste de courses ?",
         {"item": "beurre", "list": "courses"}),
        ("Note du dentifrice sur la liste de courses", {"item": "dentifrice", "list": "courses"}),
        ("Ajoute de l'huile d'olive à la liste de courses",
         {"item": "huile d'olive", "list": "courses"}),
    ],
)  # fmt: skip
def test_french_list_add(question: str, arguments: dict[str, Any]) -> None:
    assert call(question) == ("list.add", arguments)


@pytest.mark.parametrize(
    ("question", "name"),
    [
        ("Qu'est-ce qu'il y a sur la liste de courses ?", "courses"),
        ("Qu'y a-t-il sur la liste des courses ?", "courses"),
        ("Il y a quoi sur la liste de courses ?", "courses"),
        ("Lis-moi la liste des courses.", "courses"),
        ("Jarvis, relis-moi la liste des tâches", "tâches"),
        ("Qu'est-ce qu'il y a sur ma liste de courses ?", "courses"),
        (
            "Qu'est-ce qu'il y a sur la liste de choses à faire ?",
            "tâches",
        ),  # one list, whatever its name
    ],
)
def test_french_list_read(question: str, name: str) -> None:
    assert call(question) == ("list.read", {"list": name})


@pytest.mark.parametrize(
    "question",
    [
        "J'ai une longue liste de choses à faire.",
        "Ajoute du sel à la sauce.",
        "Ajoute ça à la liste de courses.",
        "Ajoute du lait et des œufs à la liste de courses.",
        "Ajoute du lait à la liste.",
        "Ajoute du lait aux courses.",
        "Ajoute une minute au minuteur.",
        "Donne-moi la liste des capitales européennes.",
        "Fais-moi une liste de courses pour un gâteau.",
        "Lis-moi la liste des ingrédients de la recette de la tarte.",
        "Enlève le lait de la liste de courses.",
        "Ajoute du lait à la liste de courses de",
        "Ajoute à la liste de courses.",
        "Ajoute le pain que j'ai oublié hier soir à la liste de courses.",
        # Review of M2-05: a negation, a demonstrative, someone else's, or a list that is
        # not the household's.
        "Mets pas de pain sur la liste de courses.",
        "Ajoute plus de lait à la liste de courses.",
        "Ajoute ce film à ma liste de films à voir.",
        "Ajoute cette chanson à ma liste de lecture.",
        "Ajoute ce numéro à la liste noire.",
        "Ajoute ton avis à la liste de courses.",
        "Ajoute du lait à la liste de courses aussi.",
        "Ajoute du lait à la liste des courses et pain.",
        "Inscris mon fils sur la liste d'attente.",
        # Second review: placeholders, ordinals and replies stand for something said
        # before; lists the fast path does not know go to the model, which asks.
        "Ajoute les ingrédients à la liste de courses.",
        "Mets les ingrédients de la tarte sur la liste de courses.",
        "Ajoute une tâche à la liste des tâches.",
        "Ajoute un rappel à la liste des tâches.",
        "Ajoute quelque chose à la liste de courses.",
        "Ajoute autre chose à la liste de courses.",
        "Ajoute un truc à la liste de courses.",
        "Ajoute tout le reste à la liste de courses.",
        "Ajoute la même à la liste de courses.",
        "Ajoute les deux à la liste de courses.",
        "Ajoute la première à la liste de courses.",
        "Ajoute quoi à la liste de courses ?",
        "Ajoute oui à la liste de courses.",
        "Ajoute Marc à la liste de diffusion.",
        "Ajoute Marc à la liste d'amis.",
        "Ajoute du lait sur la liste des achats.",
        "Ajoute du lait à la liste Leclerc.",
        "Ajoute du lait à la liste de courses pour samedi.",
        # Third review: inflected placeholders and numbers beyond ten.
        "Ajoute les deux premiers à la liste de courses.",
        "Ajoute les dernières à la liste de courses.",
        "Ajoute les suivants à la liste de courses.",
        "Ajoute les tiens à la liste de courses.",
        "Ajoute le nécessaire à la liste de courses.",
        "Ajoute les quinze à la liste de courses.",
        "Ajoute onze à la liste de courses.",
        "Ajoute 100 à la liste de courses.",
        # Fourth review: pronouns, a comma between two items, a correction, a hesitation.
        "Mets-en sur la liste de courses.",
        "Rajoute-en à la liste de courses.",
        "Mets-y du lait sur la liste de courses.",
        "Ajoute du pain, du beurre à la liste de courses.",
        "Ajoute des pâtes, enfin du riz à la liste de courses.",
        "Ajoute euh du lait à la liste de courses.",
        "Ajoute les vingt-deux à la liste de courses.",
        "Ajoute dix-sept à la liste de courses.",
        "Ajoute les 1.5 à la liste de courses.",
    ],
)
def test_list_near_misses_go_to_the_model(question: str) -> None:
    assert call(question) is None


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Add milk to the shopping list.", ("list.add", {"item": "milk", "list": "shopping"})),
        ("Put some bread on the shopping list",
         ("list.add", {"item": "bread", "list": "shopping"})),
        ("Add batteries to my to-do list", ("list.add", {"item": "batteries", "list": "to do"})),
        ("What's on the shopping list?", ("list.read", {"list": "shopping"})),
        ("Read me the shopping list", ("list.read", {"list": "shopping"})),
    ],
)  # fmt: skip
def test_english_lists(question: str, expected: tuple[str, dict[str, Any]]) -> None:
    assert call(question, "en") == expected


@pytest.mark.parametrize(
    "question",
    ["I have a long list of things to do.", "Add milk and eggs to the shopping list.",
     "Add that to the list.", "Add no milk to the shopping list.",
     "Add these to the shopping list.", "Add those eggs to the shopping list.",
     "Add milk to the shopping list too.", "Add this song to my play list.",
     "Add everything to the shopping list.", "Add something to the shopping list.",
     "Add the rest to the shopping list.", "Add both to the shopping list.",
     "Add the first one to the shopping list.", "Add the ingredients to the shopping list.",
     "Add yes to the shopping list.", "Add Paris to my bucket list.",
     "Add the others to the shopping list.", "Add all three to the shopping list.",
     "Add mine to the shopping list.", "Add the usual to the shopping list.",
     "Add one more to the shopping list.", "Add a few to the shopping list.",
     "Add the red ones to the shopping list.", "Add 15 to the shopping list.",
     "Add fifteen to the shopping list.", "Add milk, eggs to the shopping list.",
     "Add twenty two to the shopping list.", "Add uh milk to the shopping list.",
     "Add 1,000 to the shopping list."],
)  # fmt: skip
def test_english_list_near_misses(question: str) -> None:
    assert call(question, "en") is None


def test_a_word_list_named_like_a_slot_is_refused(tmp_path: Path) -> None:
    (tmp_path / "xx").mkdir()
    (tmp_path / "xx" / "fast_intents.yaml").write_text(
        "words:\n  list: 'a|b'\nintents: {}\n", encoding="utf-8"
    )
    with pytest.raises(GrammarError, match="slot"):
        load_grammar("xx", tmp_path)


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_the_fast_path_and_the_lists_plugin_drop_the_same_determiners(lang: str) -> None:
    """Else "mes lunettes" said to the model and "lunettes" from the fast path would be
    two items (review of M2-05)."""
    from jarvis.shared.i18n import t

    grammar = load_grammar(lang)
    assert grammar is not None
    plugin = {tuple(words(phrase)) for phrase in t("list.determiners", lang).split("|")}
    assert set(grammar.names["item"].determiners) == plugin


@pytest.mark.parametrize(
    ("question", "lang", "name"),
    [("Ajoute du lait à la liste des commissions.", "fr", "courses"),
     ("Ajoute du lait à la liste de course.", "fr", "courses"),
     ("Ajoute du pain à la liste des choses à faire.", "fr", "tâches"),
     ("Add milk to the groceries list.", "en", "shopping")],
)  # fmt: skip
def test_a_list_said_another_way_is_the_same_list(question: str, lang: str, name: str) -> None:
    """Third review of M2-05: "commissions" made a list apart from "courses"."""
    found = call(question, lang)
    assert found is not None and found[1]["list"] == name


@pytest.mark.parametrize(
    ("question", "item"),
    [("Ajoute deux baguettes à la liste de courses.", "deux baguettes"),
     ("Ajoute des pommes de terre à la liste de courses.", "pommes de terre"),
     ("Ajoute de l'huile d'olive à la liste de courses.", "huile d'olive"),
     ("Ajoute 500g de farine à la liste de courses.", "500 g de farine"),
     ("Jarvis, ajoute du lait à la liste de courses, s'il te plaît.", "lait")],
)  # fmt: skip
def test_common_items_still_take_the_fast_path(question: str, item: str) -> None:
    found = call(question)
    assert found is not None and found[1]["item"] == item


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_list_synonyms_are_the_plugins(lang: str) -> None:
    """The grammar's `lists.only` and the plugin's `list.aliases` name the same lists, so
    the fast path and the model land on one list (fourth review of M2-05)."""
    from jarvis.plugins.lists import aliases, list_key

    grammar = load_grammar(lang)
    assert grammar is not None
    only = {" ".join(said): name for said, name in grammar.names["list"].only.items()}
    plugin = aliases(lang)
    for said, name in only.items():
        assert plugin.get(list_key(said), said) == name, said


# Alarms (M2-06): a time of day and, maybe, today or tomorrow. Anything else, the model.


@pytest.mark.parametrize(
    ("question", "arguments"),
    [
        ("Réveille-moi à 7 h.", {"time": "07:00"}),
        ("Jarvis, réveille-moi demain à 6 h 30", {"time": "06:30", "day": "tomorrow"}),
        ("Réveille-moi à sept heures et demie", {"time": "07:30"}),
        ("Réveille-moi à 7 h du soir", {"time": "19:00"}),
        ("Réveille-moi à 6 h 30 du matin", {"time": "06:30"}),
        ("Tu peux me réveiller à 7 h ?", {"time": "07:00"}),
        ("Mets une alarme demain à 6 h 30", {"time": "06:30", "day": "tomorrow"}),
        ("Mets une alarme à 7 h demain", {"time": "07:00", "day": "tomorrow"}),
        ("Mets une alarme pour demain 7 h", {"time": "07:00", "day": "tomorrow"}),
        ("Programme le réveil à midi", {"time": "12:00"}),
        ("Règle une alarme pour 6 heures moins le quart", {"time": "05:45"}),
        ("Mets une alarme à dix-sept heures", {"time": "17:00"}),
        ("Mets une alarme à minuit et demi", {"time": "00:30"}),
        ("Une alarme pour demain à 8 h", {"time": "08:00", "day": "tomorrow"}),
        ("Mets une alarme à midi et demie", {"time": "12:30"}),
        ("Mets une alarme à midi moins le quart", {"time": "11:45"}),
        ("Mets une alarme à minuit et quart", {"time": "00:15"}),
        ("Réveille-moi à 7 h moins le quart du soir", {"time": "18:45"}),
    ],
)
def test_setting_an_alarm(question: str, arguments: dict[str, Any]) -> None:
    assert call(question) == ("alarm.set", arguments)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Quelles alarmes ai-je ?", ("alarm.list", {"day": "all"})),
        ("Quelles sont mes alarmes ?", ("alarm.list", {"day": "all"})),
        ("À quelle heure sonne mon réveil ?", ("alarm.list", {"day": "all"})),
        ("Annule l'alarme", ("alarm.cancel", {"time": "any"})),
        ("Annule l'alarme de demain", ("alarm.cancel", {"time": "any", "day": "tomorrow"})),
        ("Supprime le réveil de 7 h", ("alarm.cancel", {"time": "07:00"})),
    ],
)
def test_listing_and_cancelling_alarms(question: str, expected: tuple[str, Any]) -> None:
    assert call(question) == expected


@pytest.mark.parametrize(
    "question",
    ["Le réveil a sonné à 7 h.", "Arrête l'alarme.", "Réveille-moi dans 10 minutes.",
     "Mets une alarme à 25 h.", "Réveille-moi à 7 h 75.", "Réveille-moi à 18 h du matin.",
     "J'ai mis une alarme à 7 h.", "Mets une alarme à 7 h tous les jours.",
     "Réveille-moi à 7 h pour aller courir.", "Mets une alarme lundi à 7 h.",
     "Réveille-moi demain soir à 7 h.", "Réveille-moi vers 7 h.",
     "Réveille-moi à 7 h ou 8 h.", "Mets une alarme à 7.5 h.",
     "Ne me réveille pas à 7 h.", "Mets une alarme à quelle heure ?",
     "Réveille-moi à 13 h moins le quart du matin.", "Réveille-moi à 0 h du soir.",
     "Mon réveil pour demain à 7 h ?", "Mets une alarme à midi du matin.",
     "Mets une alarme à 12 h du soir."],
)  # fmt: skip
def test_alarm_near_misses_go_to_the_model(question: str) -> None:
    found = call(question)
    assert found is None or not found[0].startswith("alarm."), found


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Wake me up at 7", ("alarm.set", {"time": "07:00"})),
        ("Wake me up at 7 am tomorrow", ("alarm.set", {"time": "07:00", "day": "tomorrow"})),
        ("Wake me up tomorrow at 6:30", ("alarm.set", {"time": "06:30", "day": "tomorrow"})),
        ("Set an alarm for 6:30 tomorrow", ("alarm.set", {"time": "06:30", "day": "tomorrow"})),
        ("Set an alarm for seven thirty pm", ("alarm.set", {"time": "19:30"})),
        ("Set an alarm for noon", ("alarm.set", {"time": "12:00"})),
        ("What alarms do I have?", ("alarm.list", {"day": "all"})),
        ("When is my alarm?", ("alarm.list", {"day": "all"})),
        ("Cancel my alarm", ("alarm.cancel", {"time": "any"})),
        ("Cancel the alarm for tomorrow", ("alarm.cancel", {"time": "any", "day": "tomorrow"})),
        ("Cancel my 7 am alarm", ("alarm.cancel", {"time": "07:00"})),
    ],
)
def test_english_alarms(question: str, expected: tuple[str, Any]) -> None:
    assert call(question, "en") == expected


@pytest.mark.parametrize(
    "question",
    ["The alarm went off at 7.", "Stop the alarm.", "Wake me up in 10 minutes.",
     "Set an alarm for 13 pm.", "Wake me up at 7 every day.", "Don't wake me up at 7.",
     "Wake me up at 0 pm.", "Wake me at 12 at night.", "Set an alarm for 12 in the evening.",
     "Set an alarm for 12 pm."],
)  # fmt: skip
def test_english_alarm_near_misses(question: str) -> None:
    found = call(question, "en")
    assert found is None or not found[0].startswith("alarm."), found
