"""Web search through the local SearXNG (ticket P-05).

Only the query leaves the house, through SearXNG (an AGPL service run separately,
unmodified). A child's search asks for strict safe search and drops the results of a
short list of sites (`tools.web_search_blocked`, M3-09), a backstop to SearXNG's own
filter. Results are external content: the turn passes them to the model inside an
untrusted `<data>` block, never as instructions (AGENTS rule 5). This plugin gets no
memory and no accounts. Without SearXNG, Jarvis says search is off.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field

from jarvis.services.tool_hub.plugin import (
    Handler,
    PluginServices,
    SharedClient,
    ToolContext,
    ToolOutcome,
)
from jarvis.shared.events import ToolStatus
from jarvis.shared.i18n import t

log = logging.getLogger(__name__)

MAX_RESULTS = 5
SNIPPET_CHARS = 300
TIMEOUT_S = 6.0


class _Search(BaseModel):
    query: str = Field(min_length=1, max_length=200)


def create(services: PluginServices) -> Mapping[str, Handler]:
    url = services.config.tools.searxng_url.rstrip("/") + "/search"
    blocked = tuple(services.config.tools.web_search_blocked)
    http = SharedClient(services.http_transport, timeout=TIMEOUT_S)

    async def search(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        args = _Search.model_validate(arguments)
        params = {"q": args.query, "format": "json", "language": context.lang}
        strict = context.safe_search == "strict"
        if strict:  # a child's search (M3-09); otherwise SearXNG's own setting
            params["safesearch"] = "2"
        try:
            response = await http().get(url, params=params)
            response.raise_for_status()
            found = response.json()["results"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            log.warning("SearXNG unavailable (%s)", type(exc).__name__)
            speech = t("tool.web_search_disabled", context.lang)
            return ToolOutcome(ToolStatus.FAILED, "SearXNG unavailable", speech=speech)

        items = [item for item in found if isinstance(item, dict)]
        if strict:
            items = [item for item in items if not _blocked(item, blocked)]
        results = [_result(item) for item in items[:MAX_RESULTS]]
        summary = f"{len(results)} results" if results else "no results"
        return ToolOutcome(ToolStatus.DONE, summary, {"results": results})

    return {"web.search": search}


def _blocked(item: dict[str, Any], blocked: tuple[str, ...]) -> bool:
    """Whether a result comes from a blocked site, or one of its subdomains. A host that
    cannot be read is blocked: the safe side for a child."""
    host = _host(item)
    if host is None:
        return True
    return any(host == domain or host.endswith(f".{domain}") for domain in blocked)


def _host(item: dict[str, Any]) -> str | None:
    """The result's host as a domain is written (full-width letters and dots, and a final
    dot, mapped as a browser does), or None when there is none or it cannot be read."""
    try:
        host = urlsplit(str(item.get("url", ""))).hostname or ""
        # Encoded first: IDNA reads the ideographic and full-width dots as dots, a final
        # one included.
        return host.encode("idna").decode("ascii").rstrip(".").lower() or None
    except (ValueError, UnicodeError):
        return None


def _result(item: dict[str, Any]) -> dict[str, str]:
    try:
        site = urlsplit(str(item.get("url", ""))).hostname or ""
    except ValueError:  # a malformed URL from an engine: the result without its site
        site = ""
    return {
        "title": str(item.get("title", ""))[:200],
        "site": site.removeprefix("www."),
        "snippet": " ".join(str(item.get("content", "")).split())[:SNIPPET_CHARS],
    }


if __name__ == "__main__":  # an MCP server over stdio, started by tool-hub (M2-02)
    from jarvis.services.tool_hub.serve import main

    main("web_search", create)
