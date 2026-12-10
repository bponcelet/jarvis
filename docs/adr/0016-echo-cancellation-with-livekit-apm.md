# 0016. Echo cancellation with LiveKit's WebRTC audio processing

- Status: Accepted
- Date: 2026-12-10
- Ticket: M1-13

## Context

On the laptop's speakers, Jarvis hears its own voice. M1-08 built a level gate instead of an echo canceller: while Jarvis speaks, a frame counts as the person's only when Silero hears speech and the frame is twice as loud as Jarvis's learnt level. Its limits were written down then, and one showed up in Ben's voice session of 2026-12-09: "Je ne suis pas en mesure…", Jarvis's own sentence, interrupted Jarvis and became the next question. M1-08 named a real echo canceller, LiveKit's first, as the next step.

An echo canceller needs the signal played (the reference) and the microphone's signal, and subtracts the echo it learns between them. Options, checked on 2026-12-10:

| Option | License | Concern |
| --- | --- | --- |
| **LiveKit's Python SDK `livekit` (`rtc.AudioProcessingModule`)** | Apache-2.0; its native library bundles WebRTC (BSD-3) and FFmpeg built with `ffmpeg_branding="Chrome"`, LGPL-2.1 by Chromium's README | A 24 MB library holding the whole WebRTC stack, loaded into Jarvis; statically linked LGPL code inside it |
| `aec-audio-processing` (BSD-3, 0.7 MB, freedesktop's WebRTC APM) | BSD-3 | Anonymous author, placeholder e-mail, no source repository: a native library of unknown origin in the process that holds the family's data |
| LiveKit in a separate process | Clean | Audio both ways across a process boundary every 10 ms |
| Building freedesktop's `webrtc-audio-processing` ourselves | BSD-3 | A meson and MSVC toolchain to maintain on Windows |
| Windows' own echo cancellation (communications mode) | n/a | Not exposed by `sounddevice` (M1-08) |

LiveKit's build script for Windows (`webrtc-sys/libwebrtc/build_windows.cmd`) sets `rtc_use_h264=true ffmpeg_branding="Chrome"`; FFmpeg code is present in `livekit_ffi.dll` (its strings), and no GPL configuration string was found in it. That FFmpeg is LGPL rather than GPL is Chromium's statement, not something we could verify byte by byte.

## Decision

1. **Ben's choice (2026-12-10): LiveKit's APM, inside the Jarvis process.** LGPL code is accepted as a dynamically loaded library (`docs/license-allowlist.md`); here it is statically linked by LiveKit into a library that Jarvis loads, installed from PyPI as published, never vendored or modified, and never redistributed by us.
2. **An optional extra, `aec`**, and a setting, `audio.echo_cancellation: off | livekit | fake`, off by default (a headset needs none). The code is in `jarvis.backends.livekit_aec`, behind the `EchoCanceller` contract of `shared/engines.py`; `livekit` joins the modules that may only be imported in `jarvis.backends`.
3. **Only the echo canceller and the high-pass filter are on.** Noise suppression and gain control would change what Silero, the wake word and Whisper hear, which were all tuned without them.
4. **The reference is what the sound card is given**, taken in the output callback, so it always comes before its echo. AEC3 finds the delay itself: on generated arrays, stating the delay (`set_stream_delay_ms`) made no difference, and a reference later than its echo was the only case that failed.
5. **The level gate of M1-08 stays**, on the cleaned signal: with the echo 30 dB lower, Jarvis's learnt level drops and the person clears it easily; without the extra, nothing changes.

## Consequences

- On generated arrays (a speech-like signal through a generated room, 20 to 300 ms of delay), the echo drops by 30 to 64 dB after 3 s, and a person speaking over Jarvis loses 3 to 5 dB. With Kokoro's voices instead, scored by Silero, the echo is no longer heard as speech at all, but a person speaking over Jarvis loses 9 to 12 dB (AEC3's suppressor during double talk): barge-in by voice then needs them about as loud as the echo at the microphone (1.3 times in simulation), against 3 to 4 times for the level gate alone. Real rooms and speakers are judged in Ben's session.
- The wheel adds 24 MB and a WebRTC stack of which only the APM is used. If freedesktop's library gets trustworthy Windows wheels, it can replace this one behind the same contract.
- The license check reads PyPI's metadata (Apache-2.0) and cannot see the bundled FFmpeg: this ADR and the allowlist note are the record. A LiveKit release that builds FFmpeg with GPL parts would need this decision again; the check of bundled libraries (M1-11) applies on each upgrade.
- AEC adds a few milliseconds of CPU per 10 ms frame on the satellite, and up to 10 ms of delay on the captured audio (whole frames only).
