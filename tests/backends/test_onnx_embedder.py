"""ONNX text embeddings (ticket M2-01): prefixes, mean pooling, normalisation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from jarvis.backends.onnx_embedder import OnnxEmbedder
from jarvis.shared.config import ToolSettings
from jarvis.shared.engines import Embedder, EngineUnavailableError


@dataclass
class Encoding:
    ids: list[int]
    attention_mask: list[int]


@dataclass
class Tokenizer:
    """One token per character, padded to the longest text."""

    seen: list[str] = field(default_factory=list)

    def encode_batch(self, texts: list[str]) -> list[Encoding]:
        self.seen += texts
        width = max(len(text) for text in texts)
        return [
            Encoding(
                [ord(c) for c in text] + [0] * (width - len(text)),
                [1] * len(text) + [0] * (width - len(text)),
            )
            for text in texts
        ]


@dataclass
class Input:
    name: str


class Session:
    """Each token's vector is (its code, 1, 0): padding must not count in the mean."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.feeds: dict[str, Any] = {}

    def get_inputs(self) -> list[Input]:
        return [Input("input_ids"), Input("attention_mask"), Input("token_type_ids")]

    def run(self, outputs: None, feeds: dict[str, Any]) -> list[Any]:
        if self.fail:
            raise RuntimeError("bad model")
        self.feeds = feeds
        ids = feeds["input_ids"].astype(np.float32)
        padding = np.where(feeds["attention_mask"] == 1, 0.0, 1000.0)
        return [np.stack([ids, np.ones_like(ids), padding], axis=-1)]


def embedder(session: Session | None = None) -> tuple[OnnxEmbedder, Tokenizer]:
    tokenizer = Tokenizer()
    return (
        OnnxEmbedder(session or Session(), tokenizer, query_prefix="q:", passage_prefix="p:"),
        tokenizer,
    )


async def test_rows_are_mean_pooled_normalised_and_prefixed() -> None:
    model, tokenizer = embedder()
    assert isinstance(model, Embedder)
    rows = await model.embed(["ab", "abcd"], "passage")
    assert tokenizer.seen == ["p:ab", "p:abcd"]
    assert rows.dtype == np.float32 and rows.shape == (2, 3)
    assert np.allclose(np.linalg.norm(rows, axis=1), 1.0)
    assert rows[0, 2] == 0.0  # the padding of the shorter text is left out
    await model.embed(["x"], "query")
    assert tokenizer.seen[-1] == "q:x"


async def test_an_empty_text_gives_a_row_of_zeros() -> None:
    model, _ = embedder()
    rows = await model.embed(["", "ab", "  "], "query")
    assert rows.shape == (3, 3) and not rows[0].any() and not rows[2].any() and rows[1].any()
    assert (await model.embed([""], "query")).shape == (1, 3)


async def test_a_failing_model_is_unavailable() -> None:
    model, _ = embedder(Session(fail=True))
    with pytest.raises(EngineUnavailableError):
        await model.embed(["ab"], "query")


def test_a_missing_file_is_unavailable() -> None:
    def fetch(filename: str) -> str:
        raise OSError(f"no {filename}")

    with pytest.raises(EngineUnavailableError, match="embedding model unavailable"):
        OnnxEmbedder.load(ToolSettings(), fetch)


@pytest.mark.model
async def test_e5_puts_a_french_request_nearest_its_tool() -> None:
    # Downloads multilingual-e5-small once (about 480 MB).
    model = OnnxEmbedder.load(ToolSettings())
    tools = await model.embed(
        [
            "Start a countdown timer that rings when it ends.",
            "Weather forecast for the household's location.",
            "Search the web for recent or local facts.",
        ],
        "passage",
    )
    query = (await model.embed(["Quel temps fera-t-il demain ?"], "query"))[0]
    assert int(np.argmax(tools @ query)) == 1
