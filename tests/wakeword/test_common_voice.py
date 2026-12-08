"""Common Voice negatives (ticket M1-07): an archive built in memory, no network, no audio.

The "MP3" members hold a few bytes that a stand-in decoder turns into generated tones.
"""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import httpx
import numpy as np
import pytest

from jarvis.wakeword import common_voice
from jarvis.wakeword.common_voice import CommonVoiceError, Negatives

DATASET_ID = "cmrumhinj0001md07y3huuhs5"


def archive(clips: dict[str, bytes], table: str | None, *, table_first: bool = True) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:

        def add(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        if table is not None and table_first:
            add("cv/fr/validated.tsv", table.encode())
        for name, data in clips.items():
            add(f"cv/fr/clips/{name}", data)
        if table is not None and not table_first:
            add("cv/fr/validated.tsv", table.encode())
    return buffer.getvalue()


def fake_decode(data: bytes) -> np.ndarray:
    if data == b"broken":
        raise ValueError("not an MP3")
    seconds = int(data.decode())
    return np.full(seconds * 16_000, 0.1, np.float32)


def fake_embed(audio: np.ndarray) -> np.ndarray:
    count = max(0, (len(audio) - 12_400) // 1_280 + 1)
    return np.full((count, 96), len(audio) / 16_000, np.float32)


CLIPS = {"a.mp3": b"2", "b.mp3": b"3", "c.mp3": b"broken", "d.mp3": b"2"}
TABLE = "client_id\tpath\tsentence\nspeaker-1\ta.mp3\tx\nspeaker-1\tb.mp3\ty\nspeaker-2\td.mp3\tz\n"


@pytest.mark.parametrize("table_first", [True, False])
def test_clips_become_embeddings_grouped_by_speaker(table_first: bool) -> None:
    data = archive(CLIPS, TABLE, table_first=table_first)
    negatives = common_voice.read_archive(io.BytesIO(data), fake_embed, fake_decode)

    assert len(negatives.starts) == 3  # the broken clip is skipped
    assert negatives.embeddings.dtype == np.float16
    a, b, d = negatives.fold(set(range(common_voice.FOLDS)))
    assert a[0, 0] == pytest.approx(2.8)  # 0.5 s before, 2 s, 0.3 s after
    assert len(b) > len(a) == len(d)
    folds = negatives.folds.tolist()
    assert folds[0] == folds[1] == common_voice.fold_of("speaker-1")
    assert folds[2] == common_voice.fold_of("speaker-2")


def test_without_a_table_each_clip_is_its_own_speaker() -> None:
    negatives = common_voice.read_archive(
        io.BytesIO(archive({"a.mp3": b"2"}, None)), fake_embed, fake_decode
    )
    assert negatives.folds.tolist() == [common_voice.fold_of("a.mp3")]


def test_negatives_round_trip_and_count_hours(tmp_path: Path) -> None:
    negatives = Negatives(
        np.zeros((45_000, 96), np.float16), np.array([0, 20_000]), np.array([1, 2], np.int8)
    )
    negatives.save(tmp_path / "n.npz")
    loaded = Negatives.load(tmp_path / "n.npz")
    assert loaded.hours == pytest.approx(1.0)
    assert [len(c) for c in loaded.fold({2})] == [25_000]


def description(license: str = "CC0-1.0", checksum: str = "") -> dict[str, object]:
    return {
        "id": DATASET_ID,
        "name": "Common Voice Scripted Speech 26.0 - French of France",
        "licenseAbbreviation": license,
        "checksum": checksum,
        "sizeBytes": 1000,
        "filename": "cv.tar.gz",
        "datasetUrl": f"https://mozilladatacollective.com/datasets/{DATASET_ID}",
    }


def server(data: bytes, *, status: int = 200, **info: str) -> httpx.Client:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == f"/api/datasets/{DATASET_ID}":
            return httpx.Response(200, json={"data": description(**info)})
        if request.url.path == f"/api/datasets/{DATASET_ID}/download":
            assert request.headers["authorization"] == "Bearer test-key"
            if status != 200:
                return httpx.Response(status)
            return httpx.Response(200, json={"downloadUrl": "https://files.example/cv.tar.gz"})
        if request.url.host == "files.example":
            return httpx.Response(200, content=data)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handle))
    client.seen = seen  # type: ignore[attr-defined]
    return client


def test_a_download_is_read_and_checked() -> None:
    data = archive(CLIPS, TABLE)
    checksum = hashlib.sha256(data).hexdigest()
    negatives = common_voice.download(
        DATASET_ID, "test-key", fake_embed, fake_decode, client=server(data, checksum=checksum)
    )
    assert len(negatives.starts) == 3


def test_a_changed_archive_is_refused() -> None:
    data = archive(CLIPS, TABLE)
    with pytest.raises(CommonVoiceError, match="SHA-256"):
        common_voice.download(
            DATASET_ID, "test-key", fake_embed, fake_decode, client=server(data, checksum="0" * 64)
        )


@pytest.mark.parametrize(
    ("status", "message"),
    [(401, "refused MDC_API_KEY"), (403, "accept the terms"), (429, "daily download limit")],
)
def test_download_refusals_say_what_to_do(status: int, message: str) -> None:
    with pytest.raises(CommonVoiceError, match=message):
        common_voice.download(
            DATASET_ID, "test-key", fake_embed, fake_decode, client=server(b"", status=status)
        )


def test_no_key_and_other_licenses_are_refused_before_downloading() -> None:
    with pytest.raises(CommonVoiceError, match="MDC_API_KEY is not set"):
        common_voice.download(DATASET_ID, "", fake_embed, fake_decode, client=server(b""))
    client = server(b"", license="CC-BY-NC-4.0")
    with pytest.raises(CommonVoiceError, match=r"not CC0-1.0"):
        common_voice.download(DATASET_ID, "test-key", fake_embed, fake_decode, client=client)
    assert all("download" not in r.url.path for r in client.seen)  # type: ignore[attr-defined]


def test_decode_mp3_gives_16_khz_mono_in_memory() -> None:
    av = pytest.importorskip("av", reason="needs the voice extra")
    buffer = io.BytesIO()
    t = np.arange(48_000) / 48_000
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)[None]
    with av.open(buffer, "w", format="mp3") as container:
        stream = container.add_stream("libmp3lame", rate=48_000, layout="mono")
        frame = av.AudioFrame.from_ndarray(tone, format="fltp", layout="mono")
        frame.rate = 48_000
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            container.mux(packet)

    audio = common_voice.decode_mp3(buffer.getvalue())

    assert audio.dtype == np.float32 and len(audio) == pytest.approx(16_000, abs=100)
    assert float(np.sqrt(np.mean(audio**2))) == pytest.approx(0.3 / np.sqrt(2), rel=0.1)
