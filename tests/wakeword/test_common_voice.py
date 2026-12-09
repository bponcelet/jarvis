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


def test_without_speakers_no_fold_can_be_trusted() -> None:
    data = archive({"a.mp3": b"2", "b.mp3": b"2"}, None)
    with pytest.raises(CommonVoiceError, match="no speaker"):
        common_voice.read_archive(io.BytesIO(data), fake_embed, fake_decode)
    trial = common_voice.read_archive(io.BytesIO(data), fake_embed, fake_decode, limit=5)
    assert len(set(trial.folds.tolist())) == 1  # a trial keeps them, all in one fold


def test_a_few_clips_without_a_speaker_are_dropped() -> None:
    many = {f"{i}.mp3": b"2" for i in range(40)}
    table = "client_id\tpath\n" + "".join(f"s{i % 7}\t{i}.mp3\n" for i in range(39))
    negatives = common_voice.read_archive(io.BytesIO(archive(many, table)), fake_embed, fake_decode)
    assert len(negatives.starts) == 39


def test_a_share_of_the_clips_is_read_the_same_way_every_time() -> None:
    many = {f"{i}.mp3": b"2" for i in range(400)}
    table = "client_id\tpath\n" + "".join(f"s{i % 9}\t{i}.mp3\n" for i in range(400))
    data = archive(many, table)
    decoded: list[int] = []

    def decode(clip: bytes) -> np.ndarray:
        decoded.append(1)
        return fake_decode(clip)

    first = common_voice.read_archive(io.BytesIO(data), fake_embed, decode, share=0.25)
    again = common_voice.read_archive(io.BytesIO(data), fake_embed, fake_decode, share=0.25)
    whole = common_voice.read_archive(io.BytesIO(data), fake_embed, fake_decode)

    assert 70 <= len(first.starts) <= 130 and len(decoded) == len(first.starts)
    assert np.array_equal(first.starts, again.starts)
    assert np.array_equal(first.folds, again.folds)
    assert len(whole.starts) == 400


class _Stopped(BaseException):
    """The process being killed: not an error a damaged clip would raise."""


def test_a_stopped_read_resumes_where_it_was_saved(tmp_path: Path) -> None:
    many = {f"{i}.mp3": b"23"[i % 2 : i % 2 + 1] for i in range(400)}  # 2 s and 3 s clips
    table = "client_id\tpath\n" + "".join(f"s{i % 9}\t{i}.mp3\n" for i in range(400))
    data = archive(many, table)
    parts = tmp_path / "common-voice-full.parts"
    decoded: list[int] = []

    def stops_after_120(clip: bytes) -> np.ndarray:
        if len(decoded) == 120:
            raise _Stopped
        decoded.append(1)
        return fake_decode(clip)

    with pytest.raises(_Stopped):
        common_voice.read_archive(
            io.BytesIO(data), fake_embed, stops_after_120, parts=parts, part_clips=50
        )
    decoded.clear()

    def counts(clip: bytes) -> np.ndarray:
        decoded.append(1)
        return fake_decode(clip)

    resumed = common_voice.read_archive(
        io.BytesIO(data), fake_embed, counts, parts=parts, part_clips=50
    )
    whole = common_voice.read_archive(io.BytesIO(data), fake_embed, fake_decode)

    assert len(decoded) == 300  # the 100 saved clips are not decoded again
    assert np.array_equal(resumed.embeddings, whole.embeddings)
    assert np.array_equal(resumed.starts, whole.starts)
    assert np.array_equal(resumed.folds, whole.folds)
    assert np.array_equal(resumed.roughened, whole.roughened)  # each clip's own draws


def _stopped_read(data: bytes, parts: Path, *, key: str = "a", share: float = 1.0) -> None:
    decoded: list[int] = []

    def stops_after_120(clip: bytes) -> np.ndarray:
        if len(decoded) == 120:
            raise _Stopped
        decoded.append(1)
        return fake_decode(clip)

    with pytest.raises(_Stopped):
        common_voice.read_archive(
            io.BytesIO(data),
            fake_embed,
            stops_after_120,
            parts=parts,
            part_clips=50,
            parts_key=key,
            share=share,
        )


def _many() -> bytes:
    many = {f"{i}.mp3": b"23"[i % 2 : i % 2 + 1] for i in range(400)}  # 2 s and 3 s clips
    table = "client_id\tpath\n" + "".join(f"s{i % 9}\t{i}.mp3\n" for i in range(400))
    return archive(many, table)


@pytest.mark.parametrize(("key", "share", "seed"), [("b", 1.0, 0), ("a", 0.5, 0), ("a", 1.0, 1)])
def test_parts_of_another_archive_share_or_seed_are_not_reused(
    tmp_path: Path, key: str, share: float, seed: int
) -> None:
    data, parts = _many(), tmp_path / "x.parts"
    _stopped_read(data, parts)
    decoded: list[int] = []

    def counts(clip: bytes) -> np.ndarray:
        decoded.append(1)
        return fake_decode(clip)

    again = common_voice.read_archive(
        io.BytesIO(data), fake_embed, counts, parts=parts, parts_key=key, share=share, seed=seed
    )

    assert len(decoded) == len(again.starts)  # every clip decoded again


@pytest.mark.parametrize("damage", [bytes(1000), b""])  # zeroed by a power cut, or emptied
def test_a_damaged_part_is_skipped_and_never_overwritten(tmp_path: Path, damage: bytes) -> None:
    data, parts = _many(), tmp_path / "x.parts"
    _stopped_read(data, parts)  # parts 00000 and 00001, 50 clips each
    (parts / "part-00000.npz").write_bytes(damage)
    kept = (parts / "part-00001.npz").read_bytes()
    decoded: list[int] = []

    def counts(clip: bytes) -> np.ndarray:
        decoded.append(1)
        return fake_decode(clip)

    resumed = common_voice.read_archive(
        io.BytesIO(data), fake_embed, counts, parts=parts, part_clips=50, parts_key="a"
    )
    whole = common_voice.read_archive(io.BytesIO(data), fake_embed, fake_decode)

    assert len(decoded) == 350
    # The same clips; those of the damaged part, read again, come after the part loaded.
    lengths = np.diff([*resumed.starts, len(resumed.embeddings)])
    whole_lengths = np.diff([*whole.starts, len(whole.embeddings)])
    assert sorted(lengths) == sorted(whole_lengths)
    assert sorted(resumed.folds) == sorted(whole.folds)
    assert (parts / "part-00001.npz").read_bytes() == kept


def test_assembly_moves_the_clips_in_archive_order() -> None:
    per_clip = {name: np.full((2, 96), i, np.float16) for i, name in enumerate(["b", "a", "c"])}
    tables = common_voice._Tables({"a": "s1", "b": "s2", "c": "s3"}, {"c": "Jarvis, viens"})

    negatives = common_voice._assemble(per_clip, {"a"}, tables, trial=False)

    assert per_clip == {}  # moved, not held twice
    assert negatives.embeddings[:, 0].tolist() == [0, 0, 1, 1]  # b then a; c says the word
    assert negatives.starts.tolist() == [0, 2]
    assert negatives.roughened.tolist() == [False, True]


def test_a_part_cut_while_written_is_ignored(tmp_path: Path) -> None:
    parts = tmp_path / "x.parts"
    parts.mkdir()
    (parts / "part-00000.tmp.npz").write_bytes(b"cut")
    negatives = common_voice.read_archive(
        io.BytesIO(archive(CLIPS, TABLE)), fake_embed, fake_decode, parts=parts
    )
    assert len(negatives.starts) == 3


@pytest.mark.parametrize("share", [0.0, -0.1, 1.5])
def test_a_share_outside_zero_to_one_is_refused(share: float) -> None:
    with pytest.raises(ValueError, match="share"):
        common_voice.read_archive(
            io.BytesIO(archive(CLIPS, TABLE)), fake_embed, fake_decode, share=share
        )


def test_the_full_french_corpus_is_not_too_large() -> None:
    assert common_voice.DATASETS["full"] == "cmu5kub4600pkmh078n7n5ogl"
    assert common_voice.MAX_BYTES > 30.65e9


def test_clips_that_say_the_wake_word_are_not_negatives() -> None:
    table = TABLE.replace("speaker-1\tb.mp3\ty", "speaker-1\tb.mp3\tMerci JARVIS, à demain")
    negatives = common_voice.read_archive(
        io.BytesIO(archive(CLIPS, table)), fake_embed, fake_decode
    )
    assert len(negatives.starts) == 2


def test_an_archive_without_clips_is_an_error() -> None:
    with pytest.raises(CommonVoiceError, match="no clip"):
        common_voice.read_archive(
            io.BytesIO(archive({"c.mp3": b"broken"}, TABLE)), fake_embed, fake_decode
        )


def test_padding_is_a_noise_floor_not_digital_silence() -> None:
    seen: list[np.ndarray] = []

    def embed(audio: np.ndarray) -> np.ndarray:
        seen.append(audio)
        return fake_embed(audio)

    negatives = common_voice.read_archive(io.BytesIO(archive(CLIPS, TABLE)), embed, fake_decode)
    leads = [audio[: int(common_voice.LEAD_S * 16_000)] for audio in seen]
    assert all(lead.any() for lead in leads)
    clean = [lead for lead, rough in zip(leads, negatives.roughened, strict=True) if not rough]
    assert all(np.abs(lead).max() < 1e-3 for lead in clean)


def test_negatives_round_trip_and_count_hours(tmp_path: Path) -> None:
    negatives = Negatives(
        np.zeros((45_000, 96), np.float16),
        np.array([0, 20_000]),
        np.array([1, 2], np.int8),
        np.array([True, False]),
    )
    negatives.save(tmp_path / "n.npz")
    loaded = Negatives.load(tmp_path / "n.npz")
    assert loaded.hours == pytest.approx(1.0)
    assert [len(c) for c in loaded.fold({2})] == [25_000]


def description(
    license: str = "CC0-1.0", checksum: str = "0" * 64, size: int = 1000
) -> dict[str, object]:
    return {
        "id": DATASET_ID,
        "name": "Common Voice Scripted Speech 26.0 - French of France",
        "licenseAbbreviation": license,
        "checksum": checksum,
        "sizeBytes": size,
        "filename": "cv.tar.gz",
        "datasetUrl": f"https://mozilladatacollective.com/datasets/{DATASET_ID}",
    }


def server(data: bytes, *, status: int = 200, **info: object) -> httpx.Client:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == f"/api/datasets/{DATASET_ID}":
            return httpx.Response(200, json={"data": description(**info)})  # type: ignore[arg-type]
        if request.url.path == f"/api/datasets/{DATASET_ID}/download":
            assert request.headers["authorization"] == "Bearer test-key"
            if status != 200:
                return httpx.Response(status)
            return httpx.Response(200, json={"downloadUrl": "https://files.example/cv.tar.gz"})
        if request.url.host == "files.example":
            if data == b"server error":
                return httpx.Response(500)
            return httpx.Response(200, stream=httpx.ByteStream(data))  # read raw, as a CDN
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handle))
    client.seen = seen  # type: ignore[attr-defined]
    return client


def test_a_download_is_read_and_checked() -> None:
    data = archive(CLIPS, TABLE)
    checksum = "SHA256:" + hashlib.sha256(data).hexdigest().upper()  # normalised
    client = server(data, checksum=checksum, size=len(data))
    negatives = common_voice.download(
        DATASET_ID, "test-key", fake_embed, fake_decode, client=client
    )
    assert len(negatives.starts) == 3


def test_a_cut_archive_is_refused_with_a_message() -> None:
    data = archive(CLIPS, TABLE)
    client = server(data[: len(data) // 2], size=len(data))
    with pytest.raises(CommonVoiceError, match="damaged or cut"):
        common_voice.download(DATASET_ID, "test-key", fake_embed, fake_decode, client=client)


def test_a_short_download_is_refused() -> None:
    data = archive(CLIPS, TABLE)
    client = server(data, checksum=hashlib.sha256(data).hexdigest(), size=len(data) + 1)
    with pytest.raises(CommonVoiceError, match="bytes received"):
        common_voice.download(DATASET_ID, "test-key", fake_embed, fake_decode, client=client)


def test_a_trial_stops_early_and_skips_the_checksum() -> None:
    many = {f"{i}.mp3": b"2" for i in range(10)}
    client = server(archive(many, None), size=10)
    negatives = common_voice.download(
        DATASET_ID, "test-key", fake_embed, fake_decode, client=client, limit=3
    )
    assert len(negatives.starts) == 3


def test_the_reader_hashes_what_follows_the_archive() -> None:
    chunks = [b"abc", b"def", b"ghi"]
    reader = common_voice._Reader(iter(chunks))
    assert reader.read(4) == b"abc"  # one chunk at a time
    reader.drain()
    assert reader.size == 9
    assert reader.sha256.hexdigest() == hashlib.sha256(b"abcdefghi").hexdigest()


def test_a_changed_archive_is_refused(tmp_path: Path) -> None:
    data = archive(CLIPS, TABLE)
    client = server(data, checksum="0" * 64, size=len(data))
    parts = tmp_path / "x.parts"
    with pytest.raises(CommonVoiceError, match="SHA-256"):
        common_voice.download(
            DATASET_ID, "test-key", fake_embed, fake_decode, client=client, parts=parts
        )
    assert not parts.exists()  # embeddings of bytes that failed the check are not kept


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


@pytest.mark.parametrize(
    ("info", "message"),
    [({"checksum": "md5:abc"}, "not a SHA-256"), ({"size": 50_000_000_000}, "too large")],
)
def test_odd_descriptions_are_refused_before_downloading(
    info: dict[str, object], message: str
) -> None:
    client = server(b"", **info)
    with pytest.raises(CommonVoiceError, match=message):
        common_voice.download(DATASET_ID, "test-key", fake_embed, fake_decode, client=client)
    assert all("download" not in r.url.path for r in client.seen)  # type: ignore[attr-defined]


# One MPEG-1 Layer III frame, 48 kHz, mono, 32 kbit/s, no CRC, every field zero: a
# valid frame of silence, 1,152 samples, 144 * 32,000 / 48,000 = 96 bytes. Built here
# because no MP3 encoder is part of Jarvis (PyAV is not installed, ADR 0015).
SILENT_MP3_FRAME = bytes([0xFF, 0xFB, 0x14, 0xC0]) + bytes(96 - 4)


def test_decode_mp3_gives_16_khz_mono_in_memory() -> None:
    pytest.importorskip("miniaudio", reason="needs the training extra")
    common_voice.check_decoder()

    audio = common_voice.decode_mp3(SILENT_MP3_FRAME * 42)  # 42 x 1,152 samples at 48 kHz

    assert audio.dtype == np.float32 and audio.ndim == 1
    assert len(audio) == 42 * 1_152 // 3  # resampled to 16 kHz
    assert not np.any(audio)


def test_a_failed_download_never_shows_the_signed_url() -> None:
    client = server(b"server error")
    with pytest.raises(CommonVoiceError) as caught:
        common_voice.download(DATASET_ID, "test-key", fake_embed, fake_decode, client=client)
    assert "files.example" not in str(caught.value) and "test-key" not in str(caught.value)


def test_a_missing_dataset_gives_its_http_status() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(404)))
    with pytest.raises(CommonVoiceError, match="HTTP 404"):
        common_voice.download(DATASET_ID, "test-key", fake_embed, fake_decode, client=client)


def test_half_of_the_clips_get_rooms_and_noise() -> None:
    clean = {f"{i}.mp3": b"2" for i in range(60)}
    table = "client_id\tpath\n" + "".join(f"s{i}\t{i}.mp3\n" for i in range(60))
    seen: list[np.ndarray] = []

    def embed(audio: np.ndarray) -> np.ndarray:
        seen.append(audio)
        return fake_embed(audio)

    negatives = common_voice.read_archive(io.BytesIO(archive(clean, table)), embed, fake_decode)
    lead = int(common_voice.LEAD_S * 16_000)
    changed = [not np.allclose(a[lead : lead + 32_000], 0.1, atol=1e-3) for a in seen]
    assert 0.3 < np.mean(changed) < 0.7
    assert sorted(negatives.roughened.tolist()) == sorted(changed)  # recorded per clip
    noisy = [a for a, c in zip(seen, changed, strict=True) if c]
    assert all(np.abs(a[:lead]).max() > 1e-3 for a in noisy)  # noise before the clip too


def test_oversized_members_are_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(common_voice, "MAX_MEMBER_BYTES", 1)
    data = archive({"a.mp3": b"2", "b.mp3": b"22"}, TABLE)  # b.mp3 is 2 bytes
    negatives = common_voice.read_archive(io.BytesIO(data), fake_embed, fake_decode)
    assert len(negatives.starts) == 1


def test_a_gzip_encoded_response_is_read_as_published() -> None:
    """A CDN may label the .tar.gz as gzip-encoded; the bytes hashed are the published ones."""
    data = archive(CLIPS, TABLE)

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/api/datasets/{DATASET_ID}":
            info = description(checksum=hashlib.sha256(data).hexdigest(), size=len(data))
            return httpx.Response(200, json={"data": info})
        if request.url.path.endswith("/download"):
            return httpx.Response(200, json={"downloadUrl": "https://files.example/cv.tar.gz"})
        headers = {"Content-Encoding": "gzip"}
        return httpx.Response(200, headers=headers, stream=httpx.ByteStream(data))

    client = httpx.Client(transport=httpx.MockTransport(handle))
    negatives = common_voice.download(
        DATASET_ID, "test-key", fake_embed, fake_decode, client=client
    )
    assert len(negatives.starts) == 3


def test_a_refused_download_gives_its_http_status() -> None:
    with pytest.raises(CommonVoiceError, match="HTTP 500"):
        common_voice.download(
            DATASET_ID, "test-key", fake_embed, fake_decode, client=server(b"", status=500)
        )
