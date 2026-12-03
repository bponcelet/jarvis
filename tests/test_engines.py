import numpy as np

from jarvis.backends.fake import FakeLLM, FakeSpeakerEncoder, FakeSynthesizer, FakeTranscriber
from jarvis.shared.engines import (
    AudioChunk,
    ChatMessage,
    LLMClient,
    SpeakerEncoder,
    Synthesizer,
    Transcriber,
)


def test_fakes_satisfy_protocols() -> None:
    assert isinstance(FakeLLM(), LLMClient)
    assert isinstance(FakeTranscriber(), Transcriber)
    assert isinstance(FakeSynthesizer(), Synthesizer)
    assert isinstance(FakeSpeakerEncoder(), SpeakerEncoder)


async def test_fake_pipeline_round_trip() -> None:
    audio = AudioChunk(samples=np.zeros(16000, dtype=np.float32), sample_rate=16000)
    transcript = await FakeTranscriber("quelle heure est-il").transcribe(audio, ["fr"])
    assert transcript.lang == "fr"
    assert transcript.duration_s == 1.0

    text = ""
    async for delta in FakeLLM("Il est midi.").stream_chat([ChatMessage("user", transcript.text)]):
        text += delta.text
    assert text.strip() == "Il est midi."

    chunks = [c async for c in FakeSynthesizer().synthesize(text, "fr")]
    assert chunks and chunks[0].samples.dtype == np.float32

    emb = await FakeSpeakerEncoder().embed(audio)
    assert emb.shape == (192,)
    assert abs(float(np.linalg.norm(emb)) - 1.0) < 1e-5
