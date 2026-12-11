# License allowlist

Source of truth for the dependency license check (`uv run python -m jarvis.devtools.licenses`, CI job `licenses`, AGENTS rule 2). The check reads the two tables below: keep their headings and columns.

Every package in `uv.lock` is checked, on every platform and with every extra and group, using the PyPI metadata of the locked version: SPDX `license_expression` first, then license classifiers, then a recognisable `license` text. `A OR B` passes if either is accepted; `A AND B` needs both.

Forbidden: any non-commercial license (CC BY-NC, CC BY-NC-SA...), "personal use only", source-available without a commercial grant, and unknown licenses.

## Accepted licenses

`product`: may be imported and shipped. `service only`: allowed only as a separate, unmodified service, never imported (e.g. SearXNG, Kiwix, Piper if ever used), so a Python package under it fails the check.

| SPDX identifier | Use |
| --- | --- |
| MIT | product |
| MIT-0 | product |
| BSD-2-Clause | product |
| BSD-3-Clause | product |
| 0BSD | product |
| Apache-2.0 | product |
| ISC | product |
| MPL-2.0 | product |
| PSF-2.0 | product |
| Python-2.0 | product |
| Zlib | product |
| Unlicense | product |
| CC0-1.0 | product |
| LGPL-2.0-only | product |
| LGPL-2.0-or-later | product |
| LGPL-2.1-only | product |
| LGPL-2.1-or-later | product |
| LGPL-3.0-only | product |
| LGPL-3.0-or-later | product |
| GPL-2.0-only | service only |
| GPL-2.0-or-later | service only |
| GPL-3.0-only | service only |
| GPL-3.0-or-later | service only |
| AGPL-3.0-only | service only |
| AGPL-3.0-or-later | service only |

LGPL is accepted for dynamic linking only, which is how Python imports work; never vendor or modify LGPL code.

A wheel's declared license does not cover the native libraries it bundles: check them when a dependency ships binaries. PyAV (BSD-3-Clause on PyPI) bundles FFmpeg built with libx264 and libx265 (GPL-2.0-or-later), so it is never installed; faster-whisper, which imports it, gets an empty module instead ([ADR 0015](adr/0015-no-pyav-in-the-jarvis-process.md), `[tool.uv] override-dependencies` in `pyproject.toml`). The override applies to uv only: an installer that does not use `uv.lock` (`pip install` of a Jarvis wheel, the packaged installer of M12) must exclude PyAV too.

LiveKit's `livekit` (Apache-2.0 on PyPI, optional `aec` extra) bundles WebRTC and FFmpeg built with Chrome branding (LGPL-2.1) inside its native library `livekit_ffi.dll`, statically linked by LiveKit. The DLL also holds OpenH264 (BSD-2-Clause, built from source), libaom, dav1d, libvpx, BoringSSL and other permissively licensed libraries, listed in the wheel's `livekit/rtc/resources/LICENSE.md` (whose FFmpeg section also carries the GPL texts, as FFmpeg's license files always do). Ben accepted it in the Jarvis process on 2026-12-10, installed from PyPI as published, never modified ([ADR 0016](adr/0016-echo-cancellation-with-livekit-apm.md)); only the Windows wheel was checked. It is pinned to `1.3.*`: check its bundled libraries again before any upgrade, as a build with GPL parts would need a new decision. An installer that ships this wheel (M12) redistributes it, with LGPL-2.1 obligations and an H.264 patent question: revisit then.

## Exceptions

Each exception needs a reason and Ben's approval (name and date); rows with an empty `Approved` cell are ignored. Temporary exceptions say what removes them.

| Package | License | Reason | Approved |
| --- | --- | --- | --- |
| nvidia-cublas-cu12 | LicenseRef-NVIDIA-Proprietary | GPU runtime for faster-whisper (P-02), in the optional `cuda` extra only; CTranslate2 bundles cuDNN but not cuBLAS. NVIDIA CUDA Toolkit EULA: commercial use allowed, cuBLAS is in the redistributable runtime list (Attachment A). Not open source: never vendored or modified, installed from PyPI as published by NVIDIA. Alternative without the exception: a system-wide CUDA Toolkit 12 | Ben, 2026-12-04 |
| nvidia-cuda-nvrtc-cu12 | LicenseRef-NVIDIA-Proprietary | Pulled in by nvidia-cublas-cu12 (no license metadata on PyPI). Same NVIDIA CUDA Toolkit EULA, NVRTC is also in the redistributable runtime list. Same terms and extra as nvidia-cublas-cu12 | Ben, 2026-12-04 |

## External services and data

Services Jarvis calls over the network, and the data they return. Same rule as packages: no non-commercial or unknown terms in the product without an approved exception.

| Service | Terms | Use and reason | Approved |
| --- | --- | --- | --- |
| Open-Meteo forecast API (`api.open-meteo.com`) | Free API: non-commercial use only; data CC BY 4.0 (attribution: "Weather data by Open-Meteo.com") | Weather plugin (P-05). Family use of the prototype is non-commercial. Before any commercial use: Open-Meteo's commercial API plan, or another provider. The console will show the attribution (M1). | Ben, 2026-12-06 |
| SearXNG (local, `compose.yaml`) | AGPL-3.0, separate unmodified service | Web search plugin (P-05); Jarvis only calls its HTTP API. | Ben, 2026-12-03 |

## Models and datasets

Models and datasets used to build Jarvis's own models (AGENTS rule 2). Not read by the check.

| Item | License | Use and reason | Approved |
| --- | --- | --- | --- |
| Google speech_embedding (Kaggle `google/speech-embedding`, version 1) | Apache-2.0 | Wake-word feature extractor (M1-07, ADR 0012 note), converted to ONNX by our script. Not openWakeWord's copies, whose license is unconfirmed | Ben, 2026-12-08 |
| Common Voice French, Mozilla Data Collective ("Scripted Speech 26.0 – French of France", "Spontaneous Speech 5.0 – French", "Scripted Speech 27.0 – French", the whole corpus, read in part) | CC0-1.0; platform terms forbid re-identifying speakers and re-hosting the data | Negative examples for the wake word (M1-07). Decoded in memory, only embeddings kept, never re-hosted | Ben, 2026-12-08 (27.0: 2026-12-08, a 25% share) |
| Kokoro-82M and its 54 voices (`onnx-community/Kokoro-82M-v1.0-ONNX`) | Apache-2.0 | Already Jarvis's speech synthesis (ADR 0011); also says the wake word and near-miss phrases for training (M1-07) | Ben, 2026-12-03 (P-04) |
| multilingual-e5-small (`intfloat/multilingual-e5-small`, its fp32 ONNX file and tokenizer) | MIT | Embeds the tools and each request to choose the tools of a turn beyond the budget (M2-01); M5's memory may reuse it | Ben, 2026-12-10 (M2 planning: selection by embeddings, this model named) |
| openWakeWord's notebook `converting_google_speech_embedding_model.ipynb` | Apache-2.0 | The layer-by-layer rebuild of Google's network followed by `scripts/convert_speech_embedding.py`; no openWakeWord file is used | Ben, 2026-12-08 |
| TensorFlow, TensorFlow Hub, tf2onnx | Apache-2.0 | Only in the one-off conversion script's own environment, never a dependency of Jarvis | Ben, 2026-12-08 |
| WeSpeaker ECAPA-TDNN 512 (`Wespeaker/wespeaker-voxceleb-ecapa-tdnn512`, `voxceleb_ECAPA512.onnx` at a pinned revision and sha256) | Apache-2.0 (weights); its training data below | Speaker embeddings (M3-02, ADR 0020); downloaded at first use, never redistributed; attribution in `NOTICE` | Ben, 2026-12-11 (M3 planning: pretrained on VoxCeleb) |
| VoxCeleb2 dev (training data of that model, not used by Jarvis) | CC BY-SA 4.0 for the metadata (Oxford's page); CC BY 4.0 per WeSpeaker; source videos' rights stay with their owners | The model's training data. The risk is recorded in ADR 0020 and asked again before any commercial distribution | Ben, M3 planning, on CC BY 4.0; the CC BY-SA wording found in M3-02 awaits his confirmation |
| MUSAN (OpenSLR 17) and RIRS_NOISES (OpenSLR 28) (training augmentation of that model) | CC BY 4.0; Apache-2.0 for the package, but its RWCP part is research and development use only, its REVERB 2014 part under LDC's challenge licence (unread), its AIR part MIT | The model's training data; attribution in `NOTICE`; see ADR 0020 | MUSAN: Ben, M3 planning. RIRS_NOISES' parts: awaiting his decision |
| PyTorch and torchaudio | BSD-3-Clause; BSD-2-Clause | Only in a throwaway environment that computed the committed fbank reference once (M3-02), never a dependency of Jarvis | Ben, 2026-12-11 (M3-02 ticket) |
