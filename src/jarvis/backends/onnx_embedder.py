"""Text embeddings with an ONNX model on the CPU (ticket M2-01).

The default is multilingual-e5-small (MIT) from Hugging Face: one space for French,
English and Dutch, 384 dimensions. Its tokenizer comes from the same repository and runs
with `tokenizers` (Apache-2.0). Mean pooling over the tokens, then L2 normalisation, as
the model card says; e5 wants "query: " and "passage: " before the texts.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import numpy.typing as npt

from jarvis.backends import BackendMissingError
from jarvis.shared.config import ToolSettings
from jarvis.shared.engines import EmbeddingRole, EngineUnavailableError

if TYPE_CHECKING:
    from jarvis.shared.engines import Embedder

INSTALL_HINT = "uv sync --extra voice"
MAX_TOKENS = 256  # tool descriptions and requests are short


class Encoding(Protocol):
    @property
    def ids(self) -> list[int]: ...

    @property
    def attention_mask(self) -> list[int]: ...


class Tokenizer(Protocol):
    def encode_batch(self, input: list[str], /) -> Sequence[Encoding]: ...


class Session(Protocol):
    def run(self, outputs: None, feeds: dict[str, Any]) -> list[Any]: ...

    def get_inputs(self) -> list[Any]: ...


class OnnxEmbedder:
    def __init__(
        self, session: Session, tokenizer: Tokenizer, *, query_prefix: str, passage_prefix: str
    ) -> None:
        self._session = session
        self._tokenizer = tokenizer
        self._prefixes = {"query": query_prefix, "passage": passage_prefix}
        self._inputs = {spec.name for spec in session.get_inputs()}
        self._width: int | None = None

    @classmethod
    def load(
        cls, settings: ToolSettings, fetch: Callable[[str], str] | None = None
    ) -> OnnxEmbedder:
        """Load the model and its tokenizer; slow the first time (download)."""
        fetch = fetch or _hugging_face(settings)
        try:
            tokenizer_path = fetch(settings.embedder_tokenizer)
            model_path = fetch(settings.embedder_file)
        except BackendMissingError:
            raise
        except Exception as exc:  # download or cache
            raise EngineUnavailableError(f"embedding model unavailable: {exc}") from exc
        try:
            from tokenizers import Tokenizer as HuggingFaceTokenizer
        except ImportError as exc:
            raise BackendMissingError(f"tokenizers is not installed: run `{INSTALL_HINT}`") from exc
        try:
            import onnxruntime
        except ImportError as exc:
            raise BackendMissingError(
                f"onnxruntime is not installed: run `{INSTALL_HINT}`"
            ) from exc
        try:
            tokenizer = HuggingFaceTokenizer.from_file(tokenizer_path)
            tokenizer.enable_truncation(MAX_TOKENS)
            tokenizer.enable_padding()
            options = onnxruntime.SessionOptions()
            options.log_severity_level = 3  # errors only
            options.intra_op_num_threads = min(settings.embedder_threads, os.cpu_count() or 1)
            options.inter_op_num_threads = 1
            # Idle threads sleep instead of spinning next to the wake word and the VAD.
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            session = onnxruntime.InferenceSession(
                model_path, sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # a broken file
            raise EngineUnavailableError(f"embedding model unavailable: {exc}") from exc
        return cls(
            session,
            tokenizer,
            query_prefix=settings.embedder_query_prefix,
            passage_prefix=settings.embedder_passage_prefix,
        )

    async def embed(self, texts: Sequence[str], role: EmbeddingRole) -> npt.NDArray[np.float32]:
        return await asyncio.to_thread(self._embed, list(texts), role)

    def _embed(self, texts: list[str], role: EmbeddingRole) -> npt.NDArray[np.float32]:
        filled = [i for i, text in enumerate(texts) if text.strip()]
        if not filled:
            return np.zeros((len(texts), self._dimension()), dtype=np.float32)
        encodings = self._tokenizer.encode_batch([self._prefixes[role] + texts[i] for i in filled])
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._inputs:
            feeds["token_type_ids"] = np.zeros_like(ids)
        try:
            hidden = np.asarray(self._session.run(None, feeds)[0], dtype=np.float32)
        except Exception as exc:
            raise EngineUnavailableError(f"embedding failed: {type(exc).__name__}") from exc
        pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
        self._width = pooled.shape[1]
        out = np.zeros((len(texts), self._width), dtype=np.float32)
        out[filled] = pooled
        return out

    def _dimension(self) -> int:
        """The model's width, learnt from one text the first time it is needed."""
        if self._width is None:
            self._embed(["."], "query")
        assert self._width is not None
        return self._width


def _hugging_face(settings: ToolSettings) -> Callable[[str], str]:
    def fetch(filename: str) -> str:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise BackendMissingError(
                f"huggingface_hub is not installed: run `{INSTALL_HINT}`"
            ) from exc
        # The cache first: no request to the Hub at each start once the files are there.
        try:
            path = hf_hub_download(
                settings.embedder_model,
                filename,
                cache_dir=settings.embedder_dir,
                local_files_only=True,
            )
        except Exception:  # LocalEntryNotFoundError: not downloaded yet
            path = hf_hub_download(
                settings.embedder_model, filename, cache_dir=settings.embedder_dir
            )
        return str(path)

    return fetch


if TYPE_CHECKING:

    def _check(embedder: OnnxEmbedder) -> Embedder:
        return embedder
