"""Dependency license check (ticket M0-07). Offline: metadata is given as PyPI JSON `info`."""

from pathlib import Path
from typing import Any

import pytest

from jarvis.devtools.licenses import (
    ALLOWLIST,
    Allowlist,
    LockedPackage,
    check,
    detected_license,
    locked_packages,
    parse_allowlist,
)

ROOT = Path(__file__).resolve().parent.parent

ALLOWLIST_DOC = """
## Accepted licenses

| SPDX identifier | Use |
| --- | --- |
| MIT | product |
| BSD-3-Clause | product |
| Apache-2.0 | product |
| MPL-2.0 | product |
| LGPL-3.0-only | product |
| GPL-3.0-only | service only |

## Exceptions

| Package | License | Reason | Approved |
| --- | --- | --- | --- |
| silent-pkg | MIT | No metadata on PyPI; MIT in its repository | Ben, 2026-12-03 |
| pending-pkg | GPL-3.0 | Not approved yet | |
"""


@pytest.fixture
def allowlist() -> Allowlist:
    return parse_allowlist(ALLOWLIST_DOC)


def info(
    expression: str | None = None, license: str | None = None, classifiers: tuple[str, ...] = ()
) -> dict[str, Any]:
    return {
        "license_expression": expression,
        "license": license,
        "classifiers": [f"License :: OSI Approved :: {c}" for c in classifiers],
    }


def verdict(allowlist: Allowlist, name: str, metadata: dict[str, Any]) -> tuple[bool, str]:
    [result] = check([(LockedPackage(name, "1.0"), metadata)], allowlist)
    return result.ok, result.reason


# --- Allowlist document -----------------------------------------------------------------


def test_allowlist_parses_accepted_licenses_and_approved_exceptions(allowlist: Allowlist) -> None:
    assert {"MIT", "BSD-3-Clause", "Apache-2.0", "LGPL-3.0-only"} <= allowlist.accepted
    assert "GPL-3.0-only" not in allowlist.accepted  # service only: never imported
    assert set(allowlist.exceptions) == {"silent-pkg"}  # rows without approval are ignored


def test_repository_allowlist_is_valid() -> None:
    allowlist = parse_allowlist(ALLOWLIST.read_text(encoding="utf-8"))
    assert {"MIT", "BSD-3-Clause", "Apache-2.0", "ISC", "MPL-2.0", "PSF-2.0"} <= allowlist.accepted
    assert not any("NC" in spdx.split("-") for spdx in allowlist.accepted)
    # Agreed in the M0-07 plan: kokoro-onnx (MIT, no metadata) and the GPL phonemizer chain
    # (temporary, until P-04 resolves ADR 0005).
    assert {"kokoro-onnx", "espeakng-loader", "phonemizer"} <= allowlist.exceptions.keys()


# --- Detecting the license from metadata ------------------------------------------------


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        (info(expression="MIT"), "MIT"),
        (
            info(
                expression="MIT",
                license="GPL",
                classifiers=("GNU General Public License v3 (GPLv3)",),
            ),
            "MIT",
        ),
        (info(classifiers=("MIT License",)), "MIT"),
        (info(classifiers=("Apache Software License", "MIT License")), "Apache-2.0 OR MIT"),
        (info(license="MIT License"), "MIT"),
        (info(license="3-Clause BSD License"), "BSD-3-Clause"),
        (info(license="Apache 2.0"), "Apache-2.0"),
        (info(license="MPL-2.0 AND MIT"), "MPL-2.0 AND MIT"),
        (info(license="LGPLv3"), "LGPL-3.0-only"),
        (
            info(license="MIT License\n\nCopyright (c) 2024 ...\nPermission is hereby granted"),
            "MIT",
        ),
        (info(), None),
        (info(license="Copyright (c) 2016, Somebody. All rights reserved."), None),
    ],
)
def test_detected_license(metadata: dict[str, Any], expected: str | None) -> None:
    assert detected_license(metadata) == expected


# --- Verdicts ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "metadata",
    [
        info(expression="MIT"),
        info(expression="Apache-2.0 OR BSD-3-Clause"),
        info(expression="MPL-2.0 AND MIT"),
        info(expression="(MIT OR GPL-3.0-only) AND Apache-2.0"),
        info(expression="mit"),  # SPDX identifiers are case-insensitive
        info(classifiers=("GNU Lesser General Public License v3 (LGPLv3)",)),
    ],
)
def test_permissive_licenses_pass(allowlist: Allowlist, metadata: dict[str, Any]) -> None:
    ok, reason = verdict(allowlist, "pkg", metadata)
    assert ok, reason


@pytest.mark.parametrize(
    ("metadata", "words"),
    [
        (info(expression="CC-BY-NC-4.0"), "non-commercial"),
        (info(license="Creative Commons Attribution-NonCommercial 4.0"), "non-commercial"),
        (info(expression="MIT AND GPL-3.0-only"), "GPL-3.0-only"),
        (
            info(classifiers=("GNU General Public License v3 or later (GPLv3+)",)),
            "GPL-3.0-or-later",
        ),
        (info(), "unknown"),
        (info(classifiers=("Other/Proprietary License",)), "unknown"),
    ],
)
def test_forbidden_or_unknown_licenses_fail(
    allowlist: Allowlist, metadata: dict[str, Any], words: str
) -> None:
    ok, reason = verdict(allowlist, "pkg", metadata)
    assert not ok
    assert words in reason


def test_full_gpl_text_is_reported_as_gpl_not_non_commercial(allowlist: Allowlist) -> None:
    # The GPL-3.0 text says "occasionally and noncommercially" (section 6): seen on phonemizer.
    gpl_text = (
        "GNU GENERAL PUBLIC LICENSE\nVersion 3\n...convey copies occasionally and noncommercially"
    )
    ok, reason = verdict(
        allowlist,
        "pkg",
        info(license=gpl_text, classifiers=("GNU General Public License v3 or later (GPLv3+)",)),
    )
    assert not ok
    assert "non-commercial" not in reason
    assert "GPL-3.0-or-later" in reason


def test_approved_exception_passes_with_its_reason(allowlist: Allowlist) -> None:
    ok, reason = verdict(allowlist, "Silent_Pkg", info())  # package names are normalised
    assert ok
    assert "exception" in reason


def test_unapproved_exception_does_not_pass(allowlist: Allowlist) -> None:
    ok, _ = verdict(allowlist, "pending-pkg", info(expression="GPL-3.0-only"))
    assert not ok


# --- Reading uv.lock --------------------------------------------------------------------


def test_locked_packages_cover_every_registry_package() -> None:
    lock = """
version = 1

[[package]]
name = "jarvis"
version = "0.1.0"
source = { editable = "." }

[[package]]
name = "httpx"
version = "0.28.1"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "pywin32"
version = "311"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "from-git"
version = "1.0"
source = { git = "https://example.org/repo.git" }
"""
    packages = locked_packages(lock)

    assert LockedPackage("httpx", "0.28.1") in packages
    assert LockedPackage("pywin32", "311") in packages  # Windows-only packages are checked too
    assert LockedPackage("from-git", "1.0", registry=False) in packages
    assert all(p.name != "jarvis" for p in packages)  # the project itself


def test_non_registry_package_is_unknown(allowlist: Allowlist) -> None:
    [result] = check([(LockedPackage("from-git", "1.0", registry=False), None)], allowlist)
    assert not result.ok
    assert "unknown" in result.reason


def test_repository_lock_is_readable() -> None:
    packages = locked_packages((ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert any(p.name == "pydantic" for p in packages)
    assert any(p.name == "kokoro-onnx" for p in packages)  # extras are included
