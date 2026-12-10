"""The system prompt: the personality core, then the rules of the language (ticket P-07).

`personality/core.md` is written for people as much as for the model. Only the sections
in `SENT_SECTIONS` are sent, and of the per-language style notes only the line of the
conversation's language (`- fr: ...`) with the indented lines under it. The introduction,
the slider bounds (used by the nightly job from M5) and any line holding "TODO" are left
out. The core comes first: it always prevails over what follows (technical spec, section 8).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from jarvis.shared.i18n import t

CORE_PATH = Path("personality/core.md")
SENT_SECTIONS = ("Identity", "Values and limits", "Tone")
STYLE_SECTION = "Per-language style notes"


def load_core(path: Path | str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ValueError(f"personality core not found: {path}") from None


def system_prompt(core: str, assistant_name: str, lang: str, *, capabilities: Sequence[str]) -> str:
    """What the model is told before each conversation, in this order.

    `capabilities`: what the loaded plugins let Jarvis do (`ToolRegistry.capabilities`,
    M1-15). The rules name nothing else, so a plugin removed is gone from the prompt.
    """
    sections = _sections(core)
    parts = [f"## {title}\n\n{sections[title]}" for title in SENT_SECTIONS if sections.get(title)]
    notes = _style_note(sections.get(STYLE_SECTION, ""), lang)
    if notes:
        parts.append("## Style\n\n" + "\n".join(notes))
    parts.append(t("prompt.rules", lang, name=assistant_name, can=_can(capabilities, lang)))
    return "\n\n".join(parts).replace("{assistant_name}", assistant_name)


def _can(capabilities: Sequence[str], lang: str) -> str:
    """ "Avec tes outils, tu peux a, b et c." """
    if not capabilities:
        return t("prompt.no_tools", lang)
    *first, last = capabilities
    listed = f"{', '.join(first)}{t('prompt.and', lang)}{last}" if first else last
    return t("prompt.capabilities", lang, list=listed)


def _style_note(section: str, lang: str) -> list[str]:
    """The "- <lang>: ..." line, without its prefix, and the indented lines under it."""
    prefix, note, inside = f"- {lang}:", [], False
    for line in section.splitlines():
        if line.startswith("- "):
            inside = line.startswith(prefix)
            if inside:
                note.append(f"- {line[len(prefix) :].strip()}")
        elif inside and line.startswith(" ") and line.strip():
            note.append(line)
    return note


def _sections(core: str) -> dict[str, str]:
    """Body of each "## " section, without "TODO" lines and blank edges."""
    found: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in core.splitlines():
        if line.startswith("## "):
            current = found.setdefault(line[3:].strip(), [])
        elif line.startswith("# "):
            current = None
        elif current is not None and "TODO" not in line:
            current.append(line.rstrip())
    return {title: "\n".join(lines).strip() for title, lines in found.items()}
