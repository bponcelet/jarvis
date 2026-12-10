"""The fake embedder of unit tests: texts sharing words are near (M2-01)."""

from __future__ import annotations

import numpy as np

from jarvis.backends.fake import FakeEmbedder


async def test_texts_sharing_words_are_nearer() -> None:
    embedder = FakeEmbedder()
    query = (await embedder.embed(["Light the garage"], "query"))[0]
    passages = await embedder.embed(["Light the garage.", "Start a timer.", ""], "passage")
    assert passages.dtype == np.float32 and passages.shape[0] == 3
    scores = passages @ query
    assert scores[0] > scores[1] and scores[2] == 0.0
    assert np.isclose(np.linalg.norm(passages[0]), 1.0)
    assert embedder.calls == 2
