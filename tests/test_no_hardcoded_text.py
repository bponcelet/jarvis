"""AGENTS rule 6: text spoken or shown to the family never comes from a literal in the code."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src" / "jarvis"
BACKENDS = SRC / "backends"


def _has_literal_text(node: ast.expr) -> bool:
    """True for a string literal, f-string or concatenation that contains words."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and node.value.strip() != ""
    if isinstance(node, ast.JoinedStr):
        return any(_has_literal_text(part) for part in node.values)
    if isinstance(node, ast.BinOp):
        return _has_literal_text(node.left) or _has_literal_text(node.right)
    return False


def _text_argument(call: ast.Call) -> ast.expr | None:
    """The user-facing text of a call to a speech or reply sink, if any."""
    name = ast.unparse(call.func).rsplit(".", 1)[-1]
    keywords = {kw.arg: kw.value for kw in call.keywords}
    if name == "synthesize":
        return call.args[0] if call.args else keywords.get("text")
    if name == "AssistantReply":
        return keywords.get("text")
    return None


def hardcoded_text(source: str) -> list[int]:
    """Lines where a literal text reaches `synthesize(...)` or `AssistantReply(text=...)`."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            text = _text_argument(node)
            if text is not None and _has_literal_text(text):
                lines.append(node.lineno)
    return lines


@pytest.mark.parametrize(
    "source",
    [
        'await tts.synthesize("Bonjour", "fr")',
        'tts.synthesize(text=f"Il est {hour} heures", lang="fr")',
        'tts.synthesize("Il est " + hour, lang)',
        'AssistantReply(text="Désolé", lang="fr", conversation_id=c, in_reply_to=u)',
        'events.AssistantReply(text=f"{name}, à table !", lang=lang)',
    ],
)
def test_scanner_flags_literal_text(source: str) -> None:
    assert hardcoded_text(source) == [1]


@pytest.mark.parametrize(
    "source",
    [
        'tts.synthesize(t("wake.ack", lang), lang)',
        "tts.synthesize(sentence, lang)",
        'tts.synthesize(f"{first} {second}", lang)',
        "AssistantReply(text=reply_text, lang=lang, conversation_id=c, in_reply_to=u)",
        'log.info("synthesize started")',
    ],
)
def test_scanner_accepts_localised_or_generated_text(source: str) -> None:
    assert hardcoded_text(source) == []


def test_business_code_has_no_hardcoded_user_text() -> None:
    files = [p for p in sorted(SRC.rglob("*.py")) if BACKENDS not in p.parents]
    violations = [
        f"{path.relative_to(SRC.parent)}:{line}"
        for path in files
        for line in hardcoded_text(path.read_text(encoding="utf-8-sig"))
    ]
    assert violations == [], "use jarvis.shared.i18n.t() and locales/<lang>/messages.yaml"
