"""Web search through the local SearXNG (ticket P-05).

Only the query leaves the house, through SearXNG (an AGPL service run separately,
unmodified). Results are external content: the turn passes them to the model inside an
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
    http = SharedClient(services.http_transport, timeout=TIMEOUT_S)

    async def search(arguments: dict[str, Any], context: ToolContext) -> ToolOutcome:
        args = _Search.model_validate(arguments)
        params = {"q": args.query, "format": "json", "language": context.lang}
        try:
            response = await http().get(url, params=params)
            response.raise_for_status()
            found = response.json()["results"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            log.warning("SearXNG unavailable (%s)", type(exc).__name__)
            speech = t("tool.web_search_disabled", context.lang)
            return ToolOutcome(ToolStatus.FAILED, "SearXNG unavailable", speech=speech)

        results = [_result(item) for item in found[:MAX_RESULTS] if isinstance(item, dict)]
        summary = f"{len(results)} results" if results else "no results"
        return ToolOutcome(ToolStatus.DONE, summary, {"results": results})

    return {"web.search": search}


def _result(item: dict[str, Any]) -> dict[str, str]:
    site = urlsplit(str(item.get("url", ""))).hostname or ""
    return {
        "title": str(item.get("title", ""))[:200],
        "site": site.removeprefix("www."),
        "snippet": " ".join(str(item.get("content", "")).split())[:SNIPPET_CHARS],
    }


if __name__ == "__main__":  # an MCP server over stdio, started by tool-hub (M2-02)
    from jarvis.services.tool_hub.serve import main

    main("web_search", create)
