"""Dependency license check (ticket M0-07, AGENTS rule 2).

Every package in `uv.lock` (all platforms, extras and groups) is checked against
`docs/license-allowlist.md`, using the PyPI metadata of the locked version: the
SPDX `license_expression` first, then license classifiers, then a recognisable
free-text `license` field. Non-commercial, service-only (GPL, AGPL) and unknown
licenses fail unless the allowlist has an approved exception for the package.

Usage: `uv run python -m jarvis.devtools.licenses` (exit code 1 when a package fails).
"""

from __future__ import annotations

import asyncio
import re
import sys
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[3]
ALLOWLIST = ROOT / "docs" / "license-allowlist.md"
LOCK = ROOT / "uv.lock"
PYPI_JSON = "https://pypi.org/pypi/{name}/{version}/json"

# Trove classifier (last segment) -> SPDX identifier.
CLASSIFIERS = {
    "MIT License": "MIT",
    "MIT No Attribution License (MIT-0)": "MIT-0",
    "BSD License": "BSD-3-Clause",  # variant unspecified; 2- and 3-clause are both accepted
    "Apache Software License": "Apache-2.0",
    "ISC License (ISCL)": "ISC",
    "Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
    "Python Software Foundation License": "PSF-2.0",
    "zlib/libpng License": "Zlib",
    "The Unlicense (Unlicense)": "Unlicense",
    "CC0 1.0 Universal (CC0 1.0) Public Domain Dedication": "CC0-1.0",
    "GNU Lesser General Public License v2 (LGPLv2)": "LGPL-2.0-only",
    "GNU Lesser General Public License v2 or later (LGPLv2+)": "LGPL-2.0-or-later",
    "GNU Lesser General Public License v3 (LGPLv3)": "LGPL-3.0-only",
    "GNU Lesser General Public License v3 or later (LGPLv3+)": "LGPL-3.0-or-later",
    "GNU Library or Lesser General Public License (LGPL)": "LGPL-2.0-or-later",
    "GNU General Public License v2 (GPLv2)": "GPL-2.0-only",
    "GNU General Public License v2 or later (GPLv2+)": "GPL-2.0-or-later",
    "GNU General Public License v3 (GPLv3)": "GPL-3.0-only",
    "GNU General Public License v3 or later (GPLv3+)": "GPL-3.0-or-later",
    "GNU General Public License (GPL)": "GPL-2.0-or-later",
    "GNU Affero General Public License v3": "AGPL-3.0-only",
    "GNU Affero General Public License v3 or later (AGPLv3+)": "AGPL-3.0-or-later",
}

# Normalised free text found in the `license` field -> SPDX identifier.
TEXT_ALIASES = {
    **{key.lower(): value for key, value in CLASSIFIERS.items()},
    "mit": "MIT",
    "the mit license": "MIT",
    "mit-0": "MIT-0",
    "bsd": "BSD-3-Clause",
    "new bsd": "BSD-3-Clause",
    "new bsd license": "BSD-3-Clause",
    "modified bsd license": "BSD-3-Clause",
    "3-clause bsd": "BSD-3-Clause",
    "3-clause bsd license": "BSD-3-Clause",
    "bsd 3-clause": "BSD-3-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "2-clause bsd": "BSD-2-Clause",
    "simplified bsd": "BSD-2-Clause",
    "bsd-2-clause": "BSD-2-Clause",
    "apache": "Apache-2.0",
    "apache 2": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "apache-2.0": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "apache license, version 2.0": "Apache-2.0",
    "apache license version 2.0": "Apache-2.0",
    "isc": "ISC",
    "isc license": "ISC",
    "mpl-2.0": "MPL-2.0",
    "mpl 2.0": "MPL-2.0",
    "mozilla public license 2.0": "MPL-2.0",
    "psf": "PSF-2.0",
    "psf-2.0": "PSF-2.0",
    "psf license": "PSF-2.0",
    "python software foundation license": "PSF-2.0",
    "unlicense": "Unlicense",
    "the unlicense": "Unlicense",
    "lgplv2+": "LGPL-2.0-or-later",
    "lgplv3": "LGPL-3.0-only",
    "lgplv3+": "LGPL-3.0-or-later",
    "gplv2": "GPL-2.0-only",
    "gplv3": "GPL-3.0-only",
    "gplv3+": "GPL-3.0-or-later",
    "gnu general public license": "GPL-3.0-or-later",
}

# SPDX identifiers trusted when they appear in free text (not only in `license_expression`).
KNOWN_SPDX = {value.casefold() for value in TEXT_ALIASES.values()}

NON_COMMERCIAL = re.compile(r"non-?commercial|\bcc[- ]by[- ]nc\b|-nc-|-nc$", re.IGNORECASE)
SERVICE_ONLY = re.compile(r"^a?gpl-", re.IGNORECASE)


# --- Allowlist --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LicenseException:
    license: str
    reason: str
    approved: str


@dataclass(frozen=True, slots=True)
class Allowlist:
    accepted: frozenset[str]
    exceptions: dict[str, LicenseException]

    def accepts(self, spdx_id: str) -> bool:
        return spdx_id.casefold() in {a.casefold() for a in self.accepted}


def normalise_name(name: str) -> str:
    """PEP 503 normalisation: `Silent_Pkg` and `silent-pkg` are the same package."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _tables(markdown: str) -> dict[str, list[list[str]]]:
    """Rows of the table under each `## Heading`, without the header and separator rows."""
    tables: dict[str, list[list[str]]] = {}
    heading = ""
    for line in markdown.splitlines():
        if line.startswith("## "):
            heading = line[3:].strip().lower()
        elif line.startswith("|") and heading:
            cells = [cell.strip().strip("`").strip() for cell in line.strip().strip("|").split("|")]
            if all(set(cell) <= set("-: ") for cell in cells):
                continue  # separator row
            tables.setdefault(heading, []).append(cells)
    return {name: rows[1:] for name, rows in tables.items()}  # drop the header row


def parse_allowlist(markdown: str) -> Allowlist:
    """Read the `Accepted licenses` and `Exceptions` tables of the allowlist document."""
    tables = _tables(markdown)
    accepted = frozenset(
        row[0] for row in tables.get("accepted licenses", []) if row[1].lower() == "product"
    )
    exceptions = {
        normalise_name(row[0]): LicenseException(license=row[1], reason=row[2], approved=row[3])
        for row in tables.get("exceptions", [])
        if len(row) >= 4 and row[0] and row[3]
    }
    return Allowlist(accepted=accepted, exceptions=exceptions)


# --- SPDX expressions -------------------------------------------------------------------


class _Parser:
    """Tiny SPDX expression parser: `A OR B`, `A AND B`, parentheses, `A WITH exception`."""

    def __init__(self, expression: str) -> None:
        self.tokens = re.findall(r"\(|\)|[^\s()]+", expression)
        self.position = 0

    def parse(self) -> Any:
        tree = self._or()
        if self.position != len(self.tokens):
            raise ValueError("unexpected token")
        return tree

    def _peek(self) -> str | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def _take(self) -> str:
        token = self._peek()
        if token is None:
            raise ValueError("unexpected end")
        self.position += 1
        return token

    def _or(self) -> Any:
        terms = [self._and()]
        while (self._peek() or "").upper() == "OR":
            self._take()
            terms.append(self._and())
        return ("OR", terms) if len(terms) > 1 else terms[0]

    def _and(self) -> Any:
        factors = [self._factor()]
        while (self._peek() or "").upper() == "AND":
            self._take()
            factors.append(self._factor())
        return ("AND", factors) if len(factors) > 1 else factors[0]

    def _factor(self) -> Any:
        token = self._take()
        if token == "(":
            tree = self._or()
            if self._take() != ")":
                raise ValueError("missing )")
            return tree
        if token == ")" or token.upper() in {"AND", "OR", "WITH"}:
            raise ValueError(f"unexpected {token}")
        if (self._peek() or "").upper() == "WITH":
            self._take()
            self._take()  # the exception does not change the base license
        return token


def _identifiers(tree: Any) -> list[str]:
    if isinstance(tree, str):
        return [tree]
    return [i for part in tree[1] for i in _identifiers(part)]


def _satisfied(tree: Any, allowlist: Allowlist) -> bool:
    if isinstance(tree, str):
        return allowlist.accepts(tree)
    results = [_satisfied(part, allowlist) for part in tree[1]]
    return any(results) if tree[0] == "OR" else all(results)


def _parse(expression: str) -> Any | None:
    try:
        return _Parser(expression).parse()
    except ValueError:
        return None


# --- Reading metadata -------------------------------------------------------------------


def detected_license(info: dict[str, Any]) -> str | None:
    """SPDX expression of a PyPI `info` block, or None when it cannot be determined."""
    expression = (info.get("license_expression") or "").strip()
    if expression:
        return expression

    from_classifiers = [
        CLASSIFIERS[c.split(" :: ")[-1]]
        for c in info.get("classifiers") or []
        if c.startswith("License ::") and c.split(" :: ")[-1] in CLASSIFIERS
    ]
    if from_classifiers:
        return " OR ".join(dict.fromkeys(from_classifiers))

    lines = [line.strip() for line in (info.get("license") or "").splitlines() if line.strip()]
    if not lines:
        return None
    text = re.sub(r"\s+", " ", lines[0]).rstrip(".").lower()
    if text in TEXT_ALIASES:
        return TEXT_ALIASES[text]
    tree = _parse(lines[0])
    if tree is not None and all(i.casefold() in KNOWN_SPDX for i in _identifiers(tree)):
        return lines[0]
    return None


def _declared_text(info: dict[str, Any] | None) -> str:
    """What the package declares as its license, without full license texts.

    Only the first line of `license` counts: full texts mention other uses, e.g. the
    GPL-3.0 says "occasionally and noncommercially" in section 6.
    """
    if not info:
        return ""
    first_line = next((ln for ln in (info.get("license") or "").splitlines() if ln.strip()), "")
    parts = [info.get("license_expression") or "", first_line]
    parts += [c for c in info.get("classifiers") or [] if c.startswith("License ::")]
    return "\n".join(p for p in parts if p)


# --- Verdicts ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LockedPackage:
    name: str
    version: str
    registry: bool = True


@dataclass(frozen=True, slots=True)
class Verdict:
    package: LockedPackage
    license: str | None
    ok: bool
    reason: str


def check(
    items: Iterable[tuple[LockedPackage, dict[str, Any] | None]], allowlist: Allowlist
) -> list[Verdict]:
    """Decide for each package and its PyPI `info` (None when unavailable)."""
    verdicts = []
    for package, info in items:
        license_ = detected_license(info) if info else None
        exception = allowlist.exceptions.get(normalise_name(package.name))
        if exception:
            reason = f"exception: {exception.reason} (approved: {exception.approved})"
            verdicts.append(Verdict(package, license_ or exception.license, True, reason))
            continue

        declared = _declared_text(info)
        if NON_COMMERCIAL.search(declared):
            reason = f"non-commercial license ({license_ or declared.splitlines()[0]})"
            verdicts.append(Verdict(package, license_, False, reason))
            continue

        tree = _parse(license_) if license_ else None
        if tree is None:
            source = "on PyPI" if package.registry else "(not from PyPI)"
            reason = f"unknown license: no SPDX expression, classifier or known text {source}"
            verdicts.append(Verdict(package, None, False, reason))
            continue

        if _satisfied(tree, allowlist):
            verdicts.append(Verdict(package, license_, True, license_ or ""))
            continue

        refused = [i for i in _identifiers(tree) if not allowlist.accepts(i)]
        hint = (
            "; GPL-family code may only run as a separate, unmodified service"
            if any(SERVICE_ONLY.match(i) for i in refused)
            else ""
        )
        reason = f"{', '.join(refused)} not accepted{hint}"
        verdicts.append(Verdict(package, license_, False, reason))
    return verdicts


# --- uv.lock and PyPI -------------------------------------------------------------------


def locked_packages(lock_text: str) -> list[LockedPackage]:
    """Every third-party package of the lock file, whatever the platform, extra or group."""
    packages = []
    for entry in tomllib.loads(lock_text).get("package", []):
        source = entry.get("source", {})
        if "editable" in source or "virtual" in source:
            continue  # the project itself
        packages.append(LockedPackage(entry["name"], entry["version"], "registry" in source))
    return packages


async def _fetch(
    client: httpx.AsyncClient, package: LockedPackage, limit: asyncio.Semaphore
) -> dict[str, Any] | None:
    if not package.registry:
        return None
    url = PYPI_JSON.format(name=package.name, version=package.version)
    async with limit:
        for attempt in range(3):
            try:
                response = await client.get(url)
                if response.status_code == 404:
                    return None
                response.raise_for_status()
                info: dict[str, Any] = response.json()["info"]
                return info
            except httpx.HTTPError:
                if attempt == 2:
                    raise
                await asyncio.sleep(2**attempt)
    return None


async def fetch_metadata(
    packages: Sequence[LockedPackage],
) -> list[tuple[LockedPackage, dict[str, Any] | None]]:
    limit = asyncio.Semaphore(16)
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        infos = await asyncio.gather(*(_fetch(client, p, limit) for p in packages))
    return list(zip(packages, infos, strict=True))


def main() -> int:
    allowlist = parse_allowlist(ALLOWLIST.read_text(encoding="utf-8"))
    packages = locked_packages(LOCK.read_text(encoding="utf-8"))
    verdicts = check(asyncio.run(fetch_metadata(packages)), allowlist)

    failures = [v for v in verdicts if not v.ok]
    used = [v for v in verdicts if v.reason.startswith("exception:")]
    for verdict in used:
        print(f"EXCEPTION  {verdict.package.name} {verdict.package.version}: {verdict.reason}")
    locked = {normalise_name(p.name) for p in packages}
    for name in sorted(set(allowlist.exceptions) - locked):
        print(f"NOTE       exception for {name} is no longer needed (not in uv.lock)")
    for verdict in failures:
        print(f"FAILED     {verdict.package.name} {verdict.package.version}: {verdict.reason}")

    print(
        f"\nLicense check: {len(verdicts)} packages, {len(used)} exceptions, "
        f"{len(failures)} failures."
    )
    if failures:
        print(
            "Replace the dependency, or add an exception with its reason and Ben's approval "
            "to docs/license-allowlist.md."
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
