"""Hardware-independent engine interfaces (ADR 0002).

Business code only depends on these protocols. Implementations live in
`jarvis.backends` and are the only place allowed to know about CUDA, ROCm,
Metal or any other vendor-specific runtime.

Conventions shared by every engine:

- Audio is mono, float32, samples in [-1.0, 1.0], wrapped in `AudioChunk`.
- Audio going *into* an engine (transcription, speaker embedding) is captured at
  `CAPTURE_SAMPLE_RATE` (16 kHz). Capture resamples once, at the edge; engines
  never resample and raise `ValueError` on any other rate.
- Audio coming *out* of an engine (speech synthesis) keeps the engine's native
  rate, carried by each chunk; playback converts it to the device's rate.
- Sound cards run at their native rate; capture and playback convert in Python
  (`jarvis.shared.resample`), the same way with every host API and platform.
- An engine that cannot be reached (model server down, GPU runtime missing,
  device gone) raises `EngineUnavailableError`; invalid input raises `ValueError`.
- Streams (`LLMClient.stream_chat`, `Synthesizer.synthesize`) may be abandoned
  by the consumer at any point (barge-in): breaking out of the loop, calling
  `aclose()` or cancelling the task must stop the work and release resources.
- Audio only lives in memory (AGENTS rule 4): engines never write it to disk or logs.
- Speech is transcribed while it is spoken (`Transcriber.open_session`, ADR 0009);
  `transcribe` remains for complete audio such as voice notes.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

AudioArray = npt.NDArray[np.float32]

CAPTURE_SAMPLE_RATE = 16_000
"""Sample rate (Hz) of captured speech, as streamed by satellites (technical spec, section 5)."""


class EngineUnavailableError(RuntimeError):
    """An engine (model server, GPU runtime, audio device) cannot be reached."""


class UnsupportedLanguageError(ValueError):
    """The engine has no model or voice for the requested language."""


@dataclass(frozen=True, slots=True, eq=False)
class AudioChunk:
    """A block of mono float32 audio, samples in [-1.0, 1.0].

    Raises `ValueError` if the samples are not a 1-D float32 array or the
    sample rate is not positive. An empty array is valid.
    """

    samples: AudioArray
    sample_rate: int

    def __post_init__(self) -> None:
        if not isinstance(self.samples, np.ndarray) or self.samples.dtype != np.float32:
            raise ValueError("audio samples must be a float32 numpy array")
        if self.samples.ndim != 1:
            raise ValueError(f"audio must be mono (1-D), got shape {self.samples.shape}")
        if self.sample_rate <= 0:
            raise ValueError(f"sample rate must be positive, got {self.sample_rate}")

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate


def require_capture_rate(audio: AudioChunk) -> None:
    """Raise `ValueError` unless `audio` is at `CAPTURE_SAMPLE_RATE`. For engine adapters."""
    if audio.sample_rate != CAPTURE_SAMPLE_RATE:
        raise ValueError(
            f"expected {CAPTURE_SAMPLE_RATE} Hz audio, got {audio.sample_rate} Hz; "
            "resample at capture, not in the engine"
        )


@dataclass(frozen=True, slots=True)
class Transcript:
    """Result of one transcription.

    `lang` is an ISO 639-1 code among the requested languages; `confidence` is in
    [0, 1]; `duration_s` is the length of the transcribed audio. Silence gives
    `text=""` and `confidence=0.0`.
    """

    text: str
    lang: str
    confidence: float
    duration_s: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")


@dataclass(frozen=True, slots=True)
class ToolCallRequest:
    """A complete tool call requested by the model.

    It is only a request: the orchestrator turns it into a `ToolCall` event that
    `policy` decides on (AGENTS rule 3). `arguments` is the parsed JSON object.
    When the model produced arguments that are not a JSON object, `arguments` is
    empty and `invalid_arguments` holds the raw text: the call must not be executed.
    """

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    invalid_arguments: str | None = None


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """One message of the conversation sent to the model (OpenAI chat format).

    - `assistant` messages may carry the `tool_calls` the model requested;
    - `tool` messages carry one tool result and the `tool_call_id` it answers.

    Raises `ValueError` if `tool_calls` is set on a non-assistant message or a
    `tool` message has no `tool_call_id`.
    """

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_call_id: str | None = None
    name: str | None = None
    tool_calls: tuple[ToolCallRequest, ...] = ()

    def __post_init__(self) -> None:
        if self.tool_calls and self.role != "assistant":
            raise ValueError("only assistant messages can carry tool calls")
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("a tool message must reference the call it answers")


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """A tool offered to the model for one turn (JSON Schema parameters)."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)


FinishReason = Literal["stop", "tool_calls", "length"]
"""Why the model stopped: answer complete, tools requested, or `max_tokens` reached."""


@dataclass(frozen=True, slots=True)
class LLMDelta:
    """One streamed item of the model's answer.

    Exactly one field is set: a piece of `text`, one complete `tool_call`, or
    the `finish_reason` of the final item. Raises `ValueError` otherwise.
    """

    text: str = ""
    tool_call: ToolCallRequest | None = None
    finish_reason: FinishReason | None = None

    def __post_init__(self) -> None:
        set_fields = sum((bool(self.text), self.tool_call is not None, bool(self.finish_reason)))
        if set_fields != 1:
            raise ValueError("an LLMDelta carries exactly one of text, tool_call, finish_reason")


@runtime_checkable
class LLMClient(Protocol):
    """Chat model behind an OpenAI-compatible API (Ollama, llama.cpp, vLLM)."""

    def stream_chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 0.4,
        max_tokens: int = 512,
    ) -> AsyncIterator[LLMDelta]:
        """Stream the model's answer to `messages`, offering it `tools` for this turn.

        Inputs: the conversation in order (system, user, assistant with tool calls,
        tool results); `temperature` and `max_tokens` (generation limit, in tokens).

        Output: an async iterator of `LLMDelta`. Text arrives as soon as it is
        generated (a token or a few). Tool calls arrive whole: the adapter
        reassembles streamed fragments and parses their JSON arguments. The last
        item, and only it, has a `finish_reason`: "stop" (answer complete),
        "tool_calls" (run the tools, then call again with their results) or
        "length" (cut at `max_tokens`; never present it as a complete answer).

        Raises `ValueError` if `messages` is empty, and `EngineUnavailableError`
        if the model server is unreachable or the model is missing, before or
        during the stream. Closing the stream early stops generation and
        releases the connection.
        """
        ...


@runtime_checkable
class TranscriptionSession(Protocol):
    """One utterance transcribed while it is spoken (ADR 0009).

    Audio is fed as it is captured; the engine may transcribe in the background so
    that `finish` only has a short final pass left. Use it from the event loop. After
    `finish` or `cancel` the session is closed and its audio is gone.
    """

    def feed(self, audio: AudioChunk) -> None:
        """Append mono float32 audio at `CAPTURE_SAMPLE_RATE` (16 kHz). Non-blocking.

        Raises `ValueError` for another sample rate and `RuntimeError` once closed.
        """
        ...

    def partial(self) -> str:
        """Text recognised so far, for display only: never logged or sent to the LLM.

        May be empty, and may change until `finish` (unlike committed text).
        """
        ...

    async def finish(self) -> Transcript:
        """End the utterance and return its transcript, as `Transcriber.transcribe` would.

        The transcript covers all the float32 16 kHz audio fed; silence gives `text=""`
        with `confidence=0.0`. Raises `EngineUnavailableError` if the model failed
        (including during a background pass) and `RuntimeError` once closed.
        """
        ...

    async def cancel(self) -> None:
        """Abandon the utterance: stop background work and drop the audio. Idempotent.

        Raises nothing: an `EngineUnavailableError` from a background pass is discarded.
        A `finish` already running is not stopped: cancel the task awaiting it instead,
        which drops the audio as well.
        """
        ...


@runtime_checkable
class Transcriber(Protocol):
    """Speech-to-text (faster-whisper, whisper.cpp...)."""

    def open_session(self, languages: Sequence[str]) -> TranscriptionSession:
        """Start an utterance transcribed while it is spoken (ADR 0009).

        `languages` restricts detection as in `transcribe`. Engines without an
        incremental path return a `BufferedSession`, which transcribes at `finish`.

        Raises `ValueError` for an empty `languages` (`UnsupportedLanguageError` for
        one the engine does not know), and `EngineUnavailableError` if it cannot run.
        """
        ...

    async def transcribe(self, audio: AudioChunk, languages: Sequence[str]) -> Transcript:
        """Transcribe one complete utterance.

        Inputs: mono float32 audio at `CAPTURE_SAMPLE_RATE` (16 kHz); `languages`,
        the household's enabled ISO 639-1 codes, which restrict detection.

        Output: a `Transcript` whose `lang` is one of `languages`. Silence or empty
        audio gives `text=""` with `confidence=0.0`, not an error.

        Raises `ValueError` for another sample rate or an empty `languages`, and
        `EngineUnavailableError` if the model cannot be loaded or run.
        """
        ...


@runtime_checkable
class Synthesizer(Protocol):
    """Text-to-speech (Kokoro...)."""

    def synthesize(
        self, text: str, lang: str, voice: str | None = None
    ) -> AsyncIterator[AudioChunk]:
        """Stream speech for one sentence; callers split text into sentences.

        Inputs: `text`, `lang` (ISO 639-1), and `voice` (engine-specific name;
        `None` uses the configured voice for `lang`).

        Output: an async iterator of mono float32 `AudioChunk`s at the engine's
        native rate (24 kHz for Kokoro), the same rate for every chunk of a
        sentence. Empty or blank text yields no chunk.

        Raises, when iteration starts: `UnsupportedLanguageError` if there is no
        voice for `lang`, `ValueError` for an unknown `voice`, and
        `EngineUnavailableError` if the model cannot be loaded or run. Closing
        the stream early (barge-in) stops synthesis.
        """
        ...


@runtime_checkable
class SpeakerEncoder(Protocol):
    """Speaker embedding (ECAPA-TDNN...) used to identify family members."""

    @property
    def dimension(self) -> int:
        """Length of the embeddings (192 for ECAPA-TDNN)."""
        ...

    @property
    def model_id(self) -> str:
        """Which model and front end made the embeddings (ADR 0020). Embeddings of two
        model ids are never compared: each voiceprint records it (M3-03)."""
        ...

    async def embed(self, audio: AudioChunk) -> npt.NDArray[np.float32]:
        """Embed the voice in one utterance.

        Input: mono float32 audio at `CAPTURE_SAMPLE_RATE` (16 kHz), the same
        audio given to the transcriber.

        Output: a 1-D float32 array of length `dimension`, L2-normalised, so the
        dot product of two embeddings is their cosine similarity. The same audio
        always gives the same embedding. Judging whether the audio is long or
        clean enough is the caller's job (voiceprint quality).

        Raises `ValueError` for empty audio, audio shorter than one analysis
        frame (25 ms for the WeSpeaker backend) or another sample rate, and
        `EngineUnavailableError` if the model cannot be loaded or run, or gives
        a vector of another length than `dimension`.
        """
        ...


@runtime_checkable
class VoiceActivityDetector(Protocol):
    """Probability of speech in consecutive frames of captured audio (Silero VAD...).

    Used to find the end of an utterance (technical spec, section 5, step 3; M1-06).
    The detector keeps state from one frame to the next, so frames must be given in
    order; `reset` starts a new stream. Runs on the satellite, on the CPU: about
    0.1 ms per frame. A detector whose model cannot be loaded raises
    `EngineUnavailableError` when it is created.
    """

    @property
    def frame_samples(self) -> int:
        """Length of a frame at `CAPTURE_SAMPLE_RATE` (512, 32 ms, for Silero)."""
        ...

    def probability(self, frame: AudioArray) -> float:
        """Probability in [0, 1] that the frame holds speech.

        Input: exactly `frame_samples` mono float32 samples at 16 kHz, following the
        previous frame. Raises `ValueError` for another length.
        """
        ...

    def reset(self) -> None:
        """Forget the previous frames: the next one starts a new stream."""
        ...


@runtime_checkable
class EchoCanceller(Protocol):
    """Removes Jarvis's own voice from the microphone (ticket M1-13).

    It is given what the speaker plays (`reference`) and what the microphone hears
    (`cancel`), both mono float32 at `CAPTURE_SAMPLE_RATE`, in any block size, in the
    order they happen. The reference must come no later than its echo: it is given when
    the samples are handed to the sound card, and may start before the first `cancel`.
    Both methods are called from one thread (the event loop): implementations need not be
    thread-safe. The speaker and the microphone are assumed to share a clock (ADR 0016).
    Runs on the satellite, on the CPU. One that cannot be loaded raises
    `EngineUnavailableError` when it is created; after that, `cancel` does not raise.
    """

    def reference(self, samples: AudioArray) -> None:
        """What the speaker plays next, silence included."""
        ...

    def cancel(self, samples: AudioArray) -> AudioArray:
        """The microphone's samples without the echo; as many as given, maybe later.

        An implementation working on fixed frames returns what it has completed, so the
        output may lag the input by less than a frame.
        """
        ...


@runtime_checkable
class WakeWordDetector(Protocol):
    """Whether the assistant's name was just said, frame by frame (ticket M1-07).

    Our own model, trained on synthetic voices (ADR 0012). It keeps the last seconds
    of audio between frames, so frames must be given in order; `reset` starts a new
    stream. Runs on the satellite, on the CPU. A detector whose model cannot be loaded
    raises `EngineUnavailableError` when it is created.

    The model reads about 2 s of audio. Right after creation or `reset`, the detector
    counts the missing past as quiet: it can fire from the first frame, but a name said
    in that first instant is heard with less context.
    """

    @property
    def frame_samples(self) -> int:
        """Length of a frame at `CAPTURE_SAMPLE_RATE` (1280, 80 ms)."""
        ...

    @property
    def word(self) -> str:
        """The name the model was trained on ("Jarvis")."""
        ...

    @property
    def threshold(self) -> float:
        """The threshold chosen when the model was trained; the configuration may override it."""
        ...

    def score(self, frame: AudioArray) -> float:
        """Confidence in [0, 1] that the name ends in the audio heard up to this frame.

        Input: exactly `frame_samples` mono float32 samples at 16 kHz, following the
        previous frame. Raises `ValueError` for another length. The caller compares it
        with `threshold`, or the configuration's.
        """
        ...

    def reset(self) -> None:
        """Forget the previous frames: the next one starts a new stream."""
        ...


EmbeddingRole = Literal["query", "passage"]
"""What a text is to an embedder: a request to match, or a text to be found (M2-01)."""


@runtime_checkable
class Embedder(Protocol):
    """Text embeddings for similarity: the tools offered per turn (M2-01), memory (M5)."""

    async def embed(self, texts: Sequence[str], role: EmbeddingRole) -> npt.NDArray[np.float32]:
        """One row per text, L2-normalised, in one space for every language.

        The dot product of a `query` row and a `passage` row is their cosine similarity;
        the backend adds whatever its model expects for each role (e5's "query: "). An
        empty text gives a row of zeros. Raises `EngineUnavailableError` if the model
        cannot be loaded or run.
        """
        ...
