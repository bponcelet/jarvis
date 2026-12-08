"""Negative examples from Common Voice French, CC0 (ticket M1-07, ADR 0012 note).

The archives come from Mozilla Data Collective: an API key (`MDC_API_KEY`, in `.env`)
and, once per dataset, the terms accepted on its web page. Each archive is read as it
downloads: the MP3 clips are decoded in memory and only their embeddings are kept (no
audio on disk, AGENTS.md rule 4). Its SHA-256 is checked against the published one;
if it differs, nothing is kept.

Speakers are split into 10 folds by a hash of their Common Voice id, which is then
dropped: the false-wake test runs on speakers the model never heard. The platform's
terms forbid re-identifying speakers; nothing here tries to.
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import tarfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any

import httpx
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from jarvis.backends.speech_embedding import STEP_SAMPLES
from jarvis.wakeword import clips

log = logging.getLogger(__name__)

Floats = npt.NDArray[np.float32]

API = "https://mozilladatacollective.com/api"
DATASETS = {
    "scripted": "cmrumhinj0001md07y3huuhs5",  # Scripted Speech 26.0, French of France
    "spontaneous": "cmu5z135s00ginq072mliz1as",  # Spontaneous Speech 5.0, French
}
LICENSE = "CC0-1.0"
FOLDS = 10
LEAD_S = 0.5  # silence before each clip, so that its first words are seen whole
TRAIL_S = 0.3
_SPEAKER_COLUMNS = ("client_id",)
_FILE_COLUMNS = ("path", "audio_file", "file", "filename")


class CommonVoiceError(Exception):
    """The dataset cannot be read; the message says what to do."""


class Dataset(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str
    name: str
    license: str = Field(alias="licenseAbbreviation")
    checksum: str
    size_bytes: int = Field(alias="sizeBytes")
    filename: str
    url: str = Field(default="", alias="datasetUrl")


def dataset(client: httpx.Client, dataset_id: str) -> Dataset:
    """The dataset's description; refuses one whose license is not CC0."""
    response = client.get(f"{API}/datasets/{dataset_id}")
    response.raise_for_status()
    body = response.json()
    info = Dataset.model_validate(body.get("data", body))
    if info.license != LICENSE:
        raise CommonVoiceError(f"{info.name} is under {info.license}, not {LICENSE}")
    return info


def download_url(client: httpx.Client, info: Dataset, key: str) -> str:
    if not key:
        raise CommonVoiceError(
            "MDC_API_KEY is not set: create a key on mozilladatacollective.com "
            "(profile, API keys) and put it in .env"
        )
    response = client.post(
        f"{API}/datasets/{info.id}/download", headers={"Authorization": f"Bearer {key}"}
    )
    if response.status_code == 401:
        raise CommonVoiceError("Mozilla Data Collective refused MDC_API_KEY")
    if response.status_code == 403:
        raise CommonVoiceError(f"accept the terms of {info.name!r} first: {info.url}")
    if response.status_code == 429:
        raise CommonVoiceError("daily download limit reached; try again tomorrow")
    response.raise_for_status()
    body = response.json()
    url = body.get("downloadUrl") or body.get("data", {}).get("downloadUrl")
    if not isinstance(url, str):
        raise CommonVoiceError("Mozilla Data Collective sent no download URL")
    return url


class _Reader(io.RawIOBase):
    """A file over downloaded chunks, hashing them as they pass."""

    def __init__(self, chunks: Iterator[bytes]) -> None:
        self._chunks = chunks
        self._buffer = b""
        self.sha256 = hashlib.sha256()
        self.size = 0

    def readable(self) -> bool:
        return True

    def readinto(self, target: Any) -> int:
        while not self._buffer:
            chunk = next(self._chunks, None)
            if chunk is None:
                return 0
            self.sha256.update(chunk)
            self.size += len(chunk)
            self._buffer = chunk
        count = min(len(target), len(self._buffer))
        target[:count] = self._buffer[:count]
        self._buffer = self._buffer[count:]
        return count

    def drain(self) -> None:
        """Hash what is left after the archive's end (padding)."""
        for chunk in self._chunks:
            self.sha256.update(chunk)
            self.size += len(chunk)


@dataclass
class Negatives:
    """Embeddings of every clip, one after the other, and each clip's start and fold."""

    embeddings: npt.NDArray[np.float16]
    starts: npt.NDArray[np.int64]
    folds: npt.NDArray[np.int8]

    @property
    def hours(self) -> float:
        return len(self.embeddings) * STEP_SAMPLES / clips.RATE / 3600

    def fold(self, folds: set[int]) -> list[npt.NDArray[np.float16]]:
        """The embeddings of each clip in `folds`."""
        ends = [*self.starts[1:], len(self.embeddings)]
        return [
            self.embeddings[start:end]
            for start, end, fold in zip(self.starts, ends, self.folds, strict=True)
            if int(fold) in folds
        ]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, embeddings=self.embeddings, starts=self.starts, folds=self.folds)

    @classmethod
    def load(cls, path: Path) -> Negatives:
        with np.load(path) as data:
            return cls(data["embeddings"], data["starts"], data["folds"])


def fold_of(name: str) -> int:
    return hashlib.sha256(name.encode("utf-8")).digest()[0] % FOLDS


def read_archive(
    archive: IO[bytes],
    embed: Callable[[Floats], Floats],
    decode: Callable[[bytes], Floats],
    *,
    limit: int | None = None,
) -> Negatives:
    """Embeddings of every MP3 clip of a Common Voice archive, read as a stream."""
    per_clip: dict[str, npt.NDArray[np.float16]] = {}
    speakers: dict[str, str] = {}
    lead = np.zeros(int(LEAD_S * clips.RATE), np.float32)
    trail = np.zeros(int(TRAIL_S * clips.RATE), np.float32)
    started = time.perf_counter()
    with tarfile.open(fileobj=archive, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = PurePosixPath(member.name).name
            file = tar.extractfile(member)
            if file is None:
                continue
            if name.endswith(".tsv"):
                speakers.update(_speakers(file.read().decode("utf-8", errors="replace")))
            elif name.endswith(".mp3"):
                if limit is not None and len(per_clip) >= limit:
                    break  # a trial run: the rest is not downloaded
                try:
                    audio = decode(file.read())
                except Exception as exc:  # one damaged clip does not stop the rest
                    log.warning("skipped a clip that does not decode: %s", exc)
                    continue
                padded = np.concatenate([lead, audio, trail])
                per_clip[name] = embed(padded).astype(np.float16)
                if len(per_clip) % 1000 == 0:
                    log.info("%d clips, %.0f s", len(per_clip), time.perf_counter() - started)
    names = sorted(per_clip)
    folds = [fold_of(speakers.get(name, name)) for name in names]
    unmatched = sum(name not in speakers for name in names)
    if unmatched:
        log.warning("%d clips have no speaker in the archive's tables", unmatched)
    lengths = [len(per_clip[name]) for name in names]
    starts = np.cumsum([0, *lengths[:-1]]).astype(np.int64) if names else np.zeros(0, np.int64)
    embeddings = (
        np.concatenate([per_clip[name] for name in names])
        if names
        else np.zeros((0, 96), np.float16)
    )
    return Negatives(embeddings, starts, np.array(folds, np.int8))


def _speakers(table: str) -> dict[str, str]:
    """Clip file name to speaker id, from one of the archive's TSV tables."""
    rows = csv.DictReader(io.StringIO(table), delimiter="\t", quoting=csv.QUOTE_NONE)
    columns = rows.fieldnames or []
    speaker = next((c for c in _SPEAKER_COLUMNS if c in columns), None)
    file = next((c for c in _FILE_COLUMNS if c in columns), None)
    if speaker is None or file is None:
        return {}
    found: dict[str, str] = {}
    for row in rows:
        path, client = row.get(file) or "", row.get(speaker) or ""
        if path and client:
            found[PurePosixPath(path).name] = client
    return found


def download(
    dataset_id: str,
    key: str,
    embed: Callable[[Floats], Floats],
    decode: Callable[[bytes], Floats],
    *,
    client: httpx.Client | None = None,
    limit: int | None = None,
) -> Negatives:
    """Download, check and read one dataset. Raises `CommonVoiceError`."""
    own = client is None
    client = client or httpx.Client(timeout=httpx.Timeout(60.0), follow_redirects=True)
    try:
        info = dataset(client, dataset_id)
        url = download_url(client, info, key)
        log.info("reading %s (%.0f MB)", info.name, info.size_bytes / 1e6)
        with client.stream("GET", url) as response:
            response.raise_for_status()
            reader = _Reader(response.iter_bytes(1 << 20))
            negatives = read_archive(io.BufferedReader(reader, 1 << 20), embed, decode, limit=limit)
            if limit is None:
                reader.drain()
    except httpx.HTTPError as exc:
        raise CommonVoiceError(f"download failed: {exc}") from exc
    finally:
        if own:
            client.close()
    if limit is None and reader.sha256.hexdigest() != info.checksum:
        raise CommonVoiceError(f"{info.name}: the archive's SHA-256 differs; nothing kept")
    return negatives


def decode_mp3(data: bytes) -> Floats:
    """An MP3 clip as 16 kHz mono floats, decoded in memory with PyAV."""
    import av

    parts: list[Floats] = []
    with av.open(io.BytesIO(data), mode="r") as container:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=clips.RATE)
        for frame in container.decode(audio=0):
            parts.extend(_floats(out.to_ndarray()) for out in resampler.resample(frame))
        parts.extend(_floats(out.to_ndarray()) for out in resampler.resample(None))
    if not parts:
        return np.zeros(0, np.float32)
    return np.concatenate(parts).astype(np.float32)


def _floats(array: npt.NDArray[Any]) -> Floats:
    return np.asarray(array, np.float32).reshape(-1)
