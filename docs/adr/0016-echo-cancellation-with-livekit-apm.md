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

LiveKit's build script for Windows (`webrtc-sys/libwebrtc/build_windows.cmd`) sets `rtc_use_h264=true ffmpeg_branding="Chrome"`; FFmpeg code is present in `livekit_ffi.dll` (its strings), and no GPL configuration string was found in it. That FFmpeg is LGPL rather than GPL is Chromium's statement, not something we could verify byte by byte. Only the Windows wheel (`livekit` 1.3.0, `win_amd64`) was checked; the Linux and macOS wheels bundle `liblivekit_ffi.so` and `.dylib`, built by other scripts.

The wheel's own notice, `livekit/rtc/resources/LICENSE.md`, holds under `# ffmpeg` the full GPL-2.0 and GPL-3.0 texts before the LGPL ones: that is FFmpeg's usual set of license files as Chromium ships it, not a sign of a GPL build (the DLL has no `--enable-gpl` string). The DLL also holds OpenH264 built from source (BSD-2-Clause), libaom, dav1d, libvpx, BoringSSL and other libraries under permissive licenses, listed in that file.

## Decision

1. **Ben's choice (2026-12-10): LiveKit's APM, inside the Jarvis process.** LGPL code is accepted as a dynamically loaded library (`docs/license-allowlist.md`); here it is statically linked by LiveKit into a library that Jarvis loads, installed from PyPI as published, never vendored or modified. Jarvis does not redistribute it today: users install it with uv from PyPI.
2. **An optional extra, `aec`**, and a setting, `audio.echo_cancellation: off | livekit | fake`, off by default (a headset needs none). The code is in `jarvis.backends.livekit_aec`, behind the `EchoCanceller` contract of `shared/engines.py`; `livekit` joins the modules that may only be imported in `jarvis.backends`.
3. **Only the echo canceller and the high-pass filter are on.** Noise suppression and gain control would change what Silero, the wake word and Whisper hear, which were all tuned without them.
4. **The reference is what the sound card is given**, taken in the output callback, so it comes before its echo as long as the output latency is longer than one output block plus about 2 ms of resampling (true of WASAPI's shared mode). AEC3 finds the delay itself: on generated arrays, stating the delay (`set_stream_delay_ms`) made no difference, and a reference later than its echo was the only case that failed.
5. **The level gate of M1-08 stays**, on the cleaned signal: with the echo 30 dB lower, Jarvis's learnt level drops and the person clears it easily; without the extra, nothing changes.

## Consequences

- On generated arrays (a speech-like signal through a generated room, 20 to 300 ms of delay), the echo drops by 30 to 64 dB after 3 s, and a person speaking over Jarvis loses 3 to 5 dB. With Kokoro's voices instead, scored by Silero, the echo is no longer heard as speech at all, but a person speaking over Jarvis loses 9 to 12 dB (AEC3's suppressor during double talk): barge-in by voice then needs them about as loud as the echo at the microphone (1.3 times in simulation), against 3 to 4 times for the level gate alone. Real rooms and speakers are judged in Ben's session.
- The wheel adds 24 MB and a WebRTC stack of which only the APM is used. If freedesktop's library gets trustworthy Windows wheels, it can replace this one behind the same contract.
- **The first answer of a session** comes before AEC3 has converged (about 3 s of Jarvis's voice): the M1-08 gate learns its level from that answer's first 0.5 s, so barge-in by voice is harder during it.
- **One clock.** AEC3 assumes the speaker and the microphone share a clock, as they do on one sound card. With two devices (a USB microphone and the laptop's speakers, or a Bluetooth speaker), their clocks drift: in the review's simulation, a speaker 100 ppm faster than the microphone kept 28 dB for 5 minutes, then lost the echo for about 90 s (12 to 4 dB) before finding it again. If the echo comes back in the middle of an answer, the M1-08 gate does not help, since it learnt the quiet, cleaned level. The adapter logs the played and heard sample counts once a minute at DEBUG, so drift can be seen; compensating it (resampling the reference by the measured ratio) is a follow-up if it shows.
- The license check reads PyPI's metadata (Apache-2.0) and cannot see the bundled FFmpeg: this ADR and the allowlist note are the record. `livekit` is pinned to `1.3.*` in the `aec` extra, so that a lock upgrade cannot bring a new build without its bundled libraries being checked again; a build with GPL parts would need this decision again.
- **Redistribution.** An installer that ships this wheel (the packaged installer of M12) would redistribute statically linked LGPL-2.1 code, with its obligations (FFmpeg's source, the means to relink, the notices), and OpenH264 built from source without Cisco's patent license for H.264. Revisit this decision then.
- AEC costs 0.14 ms of CPU per 20 ms block on the dev laptop (0.7 % of one core). The APM works on whole 10 ms frames at 16 kHz: with 20 ms device blocks at 48 kHz and the resampler's 2 ms lookahead, the last 8 ms of each block wait for the next one, so captured audio is up to 20 ms late (8 ms on average), and the end of speech is stamped as late.
