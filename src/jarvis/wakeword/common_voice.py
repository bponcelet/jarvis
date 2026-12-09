"""Negative examples from Common Voice French, CC0 (ticket M1-07, ADR 0012 note).

The archives come from Mozilla Data Collective: an API key (`MDC_API_KEY`, in `.env`)
and, once per dataset, the terms accepted on its web page. Each archive is read as it
downloads: the MP3 clips are decoded in memory (miniaudio, `training` extra) and only
their embeddings are kept (no audio on disk, AGENTS.md rule 4). The archive's size and
SHA-256 are checked against the published ones; if they differ, nothing is kept. A
resumed read checks only its own bytes: the parts saved by earlier runs were read from
the same published archive (same checksum), over TLS.

Speakers are split into 10 folds by a hash of their Common Voice id, which is then
dropped: the false-wake test runs on speakers the model never heard. A clip whose
speaker is not in the archive's tables is dropped, so no speaker can end up in two
folds. A clip whose sentence holds the wake word is dropped too: it is not a negative.
Half of the clips (`ROUGHENED_SHARE`, drawn from each clip's name and a fixed seed) go
through the same room, loudness and coloured noise as the positives before they are
embedded: only embeddings are kept, so this cannot be added later.
A long read saves its embeddings in parts as it goes (`parts`): stopped, it starts again
without decoding the clips already saved; the whole archive is still downloaded and
hashed.
The platform's terms forbid re-identifying speakers; nothing here tries to.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import re
import shutil
import tarfile
import time
import zipfile
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, Any

import httpx
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from jarvis.backends.speech_embedding import STEP_SAMPLES
from jarvis.wakeword import clips
from jarvis.wakeword.clips import WINDOW_EMBEDDINGS

log = logging.getLogger(__name__)

Floats = npt.NDArray[np.float32]

API = "https://mozilladatacollective.com/api"
DATASETS = {
    "scripted": "cmrumhinj0001md07y3huuhs5",  # Scripted Speech 26.0, French of France
    "spontaneous": "cmu5z135s00ginq072mliz1as",  # Spontaneous Speech 5.0, French
    # Scripted Speech 27.0, French: the whole corpus (30.7 GB, about 1,400 hours). Read
    # with a `share`: every byte is downloaded and hashed, a share of the clips decoded.
    "full": "cmu5kub4600pkmh078n7n5ogl",
}
LICENSE = "CC0-1.0"
MAX_BYTES = 40_000_000_000  # room for the whole French corpus, streamed, never stored
FOLDS = 10
LEAD_S = 0.5  # quiet before each clip, so that its first words are seen whole
TRAIL_S = 0.3
MAX_UNMATCHED = 0.05  # clips without a speaker: above this share, the tables were not read
MAX_MEMBER_BYTES = 20_000_000  # a clip is a few tens of kilobytes; larger members are skipped
ROUGHENED_SHARE = 0.5  # clips given a room, a loudness and noise, like the positives
WAKE_WORD = re.compile(r"jarvis", re.IGNORECASE)
INSTALL_HINT = "uv sync --extra voice --extra training"
_SPEAKER_COLUMNS = ("client_id",)
_FILE_COLUMNS = ("path", "audio_file", "file", "filename")
_TEXT_COLUMNS = ("sentence", "transcription", "text")


class CommonVoiceError(Exception):
    """The dataset cannot be read; the message says what to do."""


class Dataset(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str
    name: str
    license: str = Field(alias="licenseAbbreviation")
    checksum: str
    size_bytes: int = Field(alias="sizeBytes", gt=0)
    filename: str
    url: str = Field(default="", alias="datasetUrl")

    @field_validator("checksum")
    @classmethod
    def _sha256(cls, value: str) -> str:
        digest = value.strip().lower().removeprefix("sha256:")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("the published checksum is not a SHA-256")
        return digest


def dataset(client: httpx.Client, dataset_id: str) -> Dataset:
    """The dataset's description; refuses one that is not CC0 or is too large."""
    response = client.get(f"{API}/datasets/{dataset_id}")
    if response.status_code != 200:
        raise CommonVoiceError(f"no description of {dataset_id}: HTTP {response.status_code}")
    body = response.json()
    try:
        info = Dataset.model_validate(body.get("data", body))
    except ValidationError as exc:
        raise CommonVoiceError(f"unexpected description of {dataset_id}: {exc}") from exc
    if info.license != LICENSE:
        raise CommonVoiceError(f"{info.name} is under {info.license}, not {LICENSE}")
    if info.size_bytes > MAX_BYTES:
        raise CommonVoiceError(f"{info.name} is {info.size_bytes / 1e9:.1f} GB: too large")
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
            self._take(chunk)
            self._buffer = chunk
        count = min(len(target), len(self._buffer))
        target[:count] = self._buffer[:count]
        self._buffer = self._buffer[count:]
        return count

    def drain(self) -> None:
        """Hash what is left after the archive's end (padding)."""
        for chunk in self._chunks:
            self._take(chunk)

    def _take(self, chunk: bytes) -> None:
        self.sha256.update(chunk)
        self.size += len(chunk)


@dataclass
class Negatives:
    """Embeddings of every clip, one after the other; each clip's start, fold, and
    whether it went through `clips.roughen` (to measure clean and noisy speech apart)."""

    embeddings: npt.NDArray[np.float16]
    starts: npt.NDArray[np.int64]
    folds: npt.NDArray[np.int8]
    roughened: npt.NDArray[np.bool_]

    @property
    def hours(self) -> float:
        """Audio covered by the embeddings, the quiet around each clip included.

        More than the detector scores: a clip of n embeddings gives n - 15 windows.
        The false-wake rate counts the scored windows (`evaluate.hours`).
        """
        return len(self.embeddings) * STEP_SAMPLES / clips.RATE / 3600

    def fold(self, folds: set[int]) -> list[npt.NDArray[np.float16]]:
        """The embeddings of each clip in `folds`."""
        ends = [*self.starts[1:], len(self.embeddings)]
        return [
            self.embeddings[start:end]
            for start, end, fold in zip(self.starts, ends, self.folds, strict=True)
            if int(fold) in folds
        ]

    def sampler(
        self, folds: set[int], rng: np.random.Generator
    ) -> Callable[[int], npt.NDArray[np.float16]]:
        """Draws random 16-embedding windows lying inside one clip of `folds`."""
        ends = np.array([*self.starts[1:], len(self.embeddings)])
        keep = np.isin(self.folds, list(folds)) & (ends - self.starts >= WINDOW_EMBEDDINGS)
        starts = np.concatenate(
            [
                np.arange(s, e - WINDOW_EMBEDDINGS + 1)
                for s, e in zip(self.starts[keep], ends[keep], strict=True)
            ]
            or [np.zeros(0, np.int64)]
        )
        if not len(starts):
            raise ValueError(f"no clip of {WINDOW_EMBEDDINGS} embeddings in folds {sorted(folds)}")
        view = np.lib.stride_tricks.sliding_window_view(self.embeddings, WINDOW_EMBEDDINGS, axis=0)

        def draw(count: int) -> npt.NDArray[np.float16]:
            chosen = starts[rng.integers(len(starts), size=count)]
            return np.ascontiguousarray(view[chosen].transpose(0, 2, 1))

        return draw

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            embeddings=self.embeddings,
            starts=self.starts,
            folds=self.folds,
            roughened=self.roughened,
        )

    @classmethod
    def load(cls, path: Path) -> Negatives:
        with np.load(path) as data:
            return cls(data["embeddings"], data["starts"], data["folds"], data["roughened"])


def fold_of(speaker: str) -> int:
    digest = hashlib.sha256(speaker.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % FOLDS


@dataclass
class _Tables:
    speakers: dict[str, str]
    sentences: dict[str, str]


def read_archive(
    archive: IO[bytes],
    embed: Callable[[Floats], Floats],
    decode: Callable[[bytes], Floats],
    *,
    limit: int | None = None,
    seed: int = 0,
    share: float = 1.0,
    parts: Path | None = None,
    part_clips: int = 10_000,
    parts_key: str = "",
) -> Negatives:
    """Embeddings of the MP3 clips of a Common Voice archive, read as a stream.

    With `limit` (a trial), reading stops after that many clips; the tables that come
    after them may not be seen, so clips without a speaker are kept, all in one fold.
    With `share` below 1, only that share of the clips is decoded, chosen from a hash of
    each clip's name: the same clips on every run. With `parts`, a folder, the
    embeddings are saved there every `part_clips` clips, and the clips already saved are
    not decoded again; the caller removes the folder once the result is kept. Parts saved
    for another `parts_key` (the archive's checksum), `share` or `seed` are dropped.
    """
    if not 0 < share <= 1:
        raise ValueError(f"share must be in (0, 1], not {share}")
    identity = {"archive": parts_key, "share": share, "seed": seed}
    saved = _Parts(parts, part_clips, identity) if parts is not None else None
    per_clip: dict[str, npt.NDArray[np.float16]] = saved.load() if saved else {}
    roughened: set[str] = saved.roughened if saved else set()
    if per_clip:
        log.info("%d clips read before: not decoded again", len(per_clip))
    tables = _Tables({}, {})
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
                _read_table(file.read().decode("utf-8", errors="replace"), tables)
            elif name.endswith(".mp3"):
                if limit is not None and len(per_clip) >= limit:
                    break  # a trial run: the rest is not downloaded
                if share < 1 and _draw(name) >= share:
                    continue
                if name in per_clip:  # saved by an earlier, stopped read
                    continue
                if member.size > MAX_MEMBER_BYTES:
                    log.warning("skipped a %d-byte member: not a clip", member.size)
                    continue
                try:
                    audio = decode(file.read())
                except Exception as exc:  # one damaged clip does not stop the rest
                    log.warning("skipped a clip that does not decode: %s", type(exc).__name__)
                    continue
                rng = _clip_rng(name, seed)  # the same draws, whatever was read before
                padded = _padded(audio, rng)
                if rng.random() < ROUGHENED_SHARE:  # the whole stream, quiet included
                    padded = clips.roughen(padded, rng)
                    roughened.add(name)
                per_clip[name] = embed(padded).astype(np.float16)
                if saved:
                    saved.add(name, per_clip[name], name in roughened)
                if len(per_clip) % 1000 == 0:
                    log.info("%d clips, %.0f s", len(per_clip), time.perf_counter() - started)
    if saved:
        saved.flush()
    return _assemble(per_clip, roughened, tables, trial=limit is not None)


def _clip_rng(name: str, seed: int) -> np.random.Generator:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return np.random.default_rng([seed, int.from_bytes(digest[8:16], "big")])


class _Parts:
    """Embeddings saved as they are made, one file per `size` clips, to resume a read.

    Each file is written under a temporary name, flushed to the disk, then renamed: a file
    cut while written is never taken for a part, and one damaged anyway is skipped. A
    manifest records what the parts were read from; parts of another read are dropped.
    """

    MANIFEST = "manifest.json"

    def __init__(self, folder: Path, size: int, identity: dict[str, object]) -> None:
        self._folder = folder
        self._size = size
        self._identity = identity
        self._names: list[str] = []
        self._embeddings: list[npt.NDArray[np.float16]] = []
        self._roughened: list[bool] = []
        self.roughened: set[str] = set()
        self._count = 0

    def load(self) -> dict[str, npt.NDArray[np.float16]]:
        per_clip: dict[str, npt.NDArray[np.float16]] = {}
        if not self._folder.is_dir():
            return per_clip
        manifest = self._folder / self.MANIFEST
        try:
            same = json.loads(manifest.read_text(encoding="utf-8")) == self._identity
        except (OSError, ValueError):
            same = False
        if not same:
            log.warning("parts of another read (archive, share or seed) dropped")
            try:
                shutil.rmtree(self._folder)
            except OSError as exc:  # a file held open by another program (Windows)
                raise CommonVoiceError(
                    f"cannot remove {self._folder} (parts of another read): {exc}; remove it"
                ) from exc
            return per_clip
        for path in sorted(self._folder.glob("part-*.npz")):
            if path.name.endswith(".tmp.npz"):
                continue
            # Numbered from the highest, so a part skipped below is never overwritten.
            self._count = max(self._count, int(path.name[5:10]) + 1)
            try:
                with np.load(path) as data:  # each data[...] reads the file again
                    names, lengths = data["names"], data["lengths"]
                    embeddings, roughened = data["embeddings"], data["roughened"]
                starts = np.cumsum(lengths) - lengths
                clips_ = list(zip(names, starts, lengths, roughened, strict=True))
                if int(lengths.sum()) != len(embeddings):
                    raise ValueError("lengths do not add up")
            except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile) as exc:
                log.warning(
                    "skipped a damaged part (%s): its clips are read again", type(exc).__name__
                )
                continue
            for name, start, length, rough in clips_:
                per_clip[str(name)] = embeddings[start : start + length]
                if rough:
                    self.roughened.add(str(name))
        return per_clip

    def add(self, name: str, embeddings: npt.NDArray[np.float16], roughened: bool) -> None:
        self._names.append(name)
        self._embeddings.append(embeddings)
        self._roughened.append(roughened)
        if len(self._names) >= self._size:
            self.flush()

    def flush(self) -> None:
        if not self._names:
            return
        self._folder.mkdir(parents=True, exist_ok=True)
        manifest = self._folder / self.MANIFEST
        if not manifest.exists():
            manifest.write_text(json.dumps(self._identity), encoding="utf-8")
        target = self._folder / f"part-{self._count:05d}.npz"
        temporary = self._folder / f"part-{self._count:05d}.tmp.npz"
        with temporary.open("wb") as file:
            np.savez(
                file,
                names=np.array(self._names),
                lengths=np.array([len(e) for e in self._embeddings], np.int64),
                embeddings=np.concatenate(self._embeddings),
                roughened=np.array(self._roughened, np.bool_),
            )
            file.flush()
            os.fsync(file.fileno())  # whole on the disk before it is renamed into place
        os.replace(temporary, target)
        self._count += 1
        self._names, self._embeddings, self._roughened = [], [], []


def _draw(name: str) -> float:
    """A number in [0, 1) fixed by the clip's name."""
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _padded(audio: Floats, rng: np.random.Generator) -> Floats:
    """The clip with quiet before and after, at a microphone's noise floor, as live."""
    lead, trail = int(LEAD_S * clips.RATE), int(TRAIL_S * clips.RATE)
    floor = rng.standard_normal(lead + len(audio) + trail).astype(np.float32) * clips.FLOOR
    floor[lead : lead + len(audio)] += audio
    return floor


def _assemble(
    per_clip: dict[str, npt.NDArray[np.float16]],
    roughened: set[str],
    tables: _Tables,
    *,
    trial: bool,
) -> Negatives:
    """The clips in the order read, moved out of `per_clip` (emptied) one by one.

    The order read is the archive's, except after a damaged part: its clips, read again,
    come after the parts loaded. Folds and sampling do not depend on the order.

    Moved, not copied: for the whole corpus the embeddings take gigabytes, and holding
    them twice made the system run short of memory.
    """
    if not per_clip:
        raise CommonVoiceError("the archive held no clip that could be read")
    said = {name for name in per_clip if WAKE_WORD.search(tables.sentences.get(name, ""))}
    unmatched = {name for name in per_clip if name not in tables.speakers}
    if said:
        log.info("dropped %d clips whose sentence holds the wake word", len(said))
    if trial:
        folds = {name: fold_of(tables.speakers.get(name, "")) for name in per_clip}
    else:
        if len(unmatched) > MAX_UNMATCHED * len(per_clip):
            raise CommonVoiceError(
                f"{len(unmatched)} of {len(per_clip)} clips have no speaker in the "
                "archive's tables: folds by speaker are impossible"
            )
        if unmatched:
            log.warning("dropped %d clips without a speaker", len(unmatched))
        folds = {name: fold_of(tables.speakers[name]) for name in per_clip if name not in unmatched}
    for name in said | (set(per_clip) - set(folds)):
        del per_clip[name]  # dropped first: a resumed read's parts are freed as they empty
    names = list(per_clip)
    lengths = np.array([len(per_clip[name]) for name in names], np.int64)
    embeddings = np.empty((int(lengths.sum()), 96), np.float16)
    position = 0
    for name, length in zip(names, lengths, strict=True):
        embeddings[position : position + length] = per_clip.pop(name)
        position += int(length)
    per_clip.clear()  # the dropped clips
    return Negatives(
        embeddings,
        (np.cumsum(lengths) - lengths).astype(np.int64),
        np.array([folds[name] for name in names], np.int8),
        np.array([name in roughened for name in names], np.bool_),
    )


def _read_table(table: str, tables: _Tables) -> None:
    """Speaker and sentence of each clip, from one of the archive's TSV tables."""
    rows = csv.DictReader(io.StringIO(table), delimiter="\t", quoting=csv.QUOTE_NONE)
    columns = rows.fieldnames or []
    file = next((c for c in _FILE_COLUMNS if c in columns), None)
    if file is None:
        return
    speaker = next((c for c in _SPEAKER_COLUMNS if c in columns), None)
    text = next((c for c in _TEXT_COLUMNS if c in columns), None)
    for row in rows:
        name = PurePosixPath(row.get(file) or "").name
        if not name:
            continue
        if speaker and row.get(speaker):
            tables.speakers[name] = row[speaker]
        if text and row.get(text):
            tables.sentences[name] = tables.sentences.get(name, "") + " " + row[text]


def download(
    dataset_id: str,
    key: str,
    embed: Callable[[Floats], Floats],
    decode: Callable[[bytes], Floats],
    *,
    client: httpx.Client | None = None,
    limit: int | None = None,
    share: float = 1.0,
    parts: Path | None = None,
) -> Negatives:
    """Download, check and read one dataset. Raises `CommonVoiceError`.

    With `parts`, embeddings are saved there as the read goes (`read_archive`).
    """
    own = client is None
    client = client or httpx.Client(timeout=httpx.Timeout(60.0), follow_redirects=True)
    try:
        info = dataset(client, dataset_id)
        url = download_url(client, info, key)
        log.info("reading %s (%.0f MB)", info.name, info.size_bytes / 1e6)
        if limit is not None:
            log.warning("a trial of %d clips: the archive's SHA-256 is not checked", limit)
        with client.stream("GET", url) as response:
            response.raise_for_status()
            # The bytes as published, whatever HTTP encoding: they are what is hashed.
            reader = _Reader(response.iter_raw(1 << 20))
            negatives = read_archive(
                io.BufferedReader(reader, 1 << 20),
                embed,
                decode,
                limit=limit,
                share=share,
                parts=parts,
                parts_key=info.checksum,
            )
            if limit is None:
                reader.drain()
    except httpx.HTTPStatusError as exc:  # the message would hold the signed URL
        raise CommonVoiceError(f"download failed: HTTP {exc.response.status_code}") from exc
    except httpx.HTTPError as exc:
        raise CommonVoiceError(f"download failed: {type(exc).__name__}") from exc
    except (tarfile.TarError, EOFError, zlib.error, OSError) as exc:
        raise CommonVoiceError(f"the archive is damaged or cut: {exc}") from exc
    finally:
        if own:
            client.close()
    if limit is None:
        problem = None
        if reader.size != info.size_bytes:
            problem = f"{reader.size} bytes received, {info.size_bytes} published"
        elif reader.sha256.hexdigest() != info.checksum:
            problem = "the archive's SHA-256 differs"
        if problem is not None:
            if parts is not None:  # read from bytes that failed the check
                shutil.rmtree(parts, ignore_errors=True)
            raise CommonVoiceError(f"{info.name}: {problem}; nothing kept")
    return negatives


def check_decoder() -> None:
    """Raises `CommonVoiceError` if the MP3 decoder is missing (before any download)."""
    try:
        import miniaudio  # noqa: F401
    except ImportError as exc:
        raise CommonVoiceError(f"miniaudio is missing: run `{INSTALL_HINT}`") from exc


def decode_mp3(data: bytes) -> Floats:
    """An MP3 clip as 16 kHz mono floats, decoded in memory with miniaudio."""
    import miniaudio

    sound = miniaudio.decode(
        data,
        output_format=miniaudio.SampleFormat.FLOAT32,
        nchannels=1,
        sample_rate=clips.RATE,
    )
    return np.frombuffer(sound.samples, dtype=np.float32).copy()
