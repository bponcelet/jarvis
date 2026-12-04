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

## Exceptions

Each exception needs a reason and Ben's approval (name and date); rows with an empty `Approved` cell are ignored. Temporary exceptions say what removes them.

| Package | License | Reason | Approved |
| --- | --- | --- | --- |
| kokoro-onnx | MIT | No license metadata on PyPI; MIT in the repository LICENSE (github.com/thewh1teagle/kokoro-onnx), checked for 0.6.1 | Ben, 2026-12-03 |
| espeakng-loader | MIT AND GPL-3.0-only | TEMPORARY, development only. Loader code is MIT (github.com/thewh1teagle/espeakng-loader) but the wheels bundle the espeak-ng library (GPL-3.0), loaded in-process by kokoro-onnx. Must be resolved before shipping: P-04 decides between running TTS as a separate service and a non-GPL phonemizer (ADR 0005) | Ben, 2026-12-03 |
| phonemizer | GPL-3.0-or-later | TEMPORARY, development only. Imported in-process by kokoro-onnx for phonemization. Same resolution as espeakng-loader (P-04, ADR 0005) | Ben, 2026-12-03 |
| nvidia-cublas-cu12 | LicenseRef-NVIDIA-Proprietary | GPU runtime for faster-whisper (P-02), in the optional `cuda` extra only; CTranslate2 bundles cuDNN but not cuBLAS. NVIDIA CUDA Toolkit EULA: commercial use allowed, cuBLAS is in the redistributable runtime list (Attachment A). Not open source: never vendored or modified, installed from PyPI as published by NVIDIA. Alternative without the exception: a system-wide CUDA Toolkit 12 | Ben, 2026-12-04 |
| nvidia-cuda-nvrtc-cu12 | LicenseRef-NVIDIA-Proprietary | Pulled in by nvidia-cublas-cu12 (no license metadata on PyPI). Same NVIDIA CUDA Toolkit EULA, NVRTC is also in the redistributable runtime list. Same terms and extra as nvidia-cublas-cu12 | Ben, 2026-12-04 |
