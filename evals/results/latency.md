# Latency suite: results

One line per run of `uv run jarvis eval latency` (ticket M1-03). Each cell is the median /
90th percentile in milliseconds from the end of speech, over the requests of that kind.
The full results stay in the JSON files next to this one, which are not committed.
Targets for the first audio (technical spec, section 5): question 1,800 ms, fast path
1,000 ms, with a tool 4,000 ms. "GPU" is the busiest sample during the warm-up.

| Started (UTC) | Model | STT | Transcript | Question, first audio | Fast, first audio | Tool, first audio | Question, first sentence | Duration | Scheme | GPU | Requests |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-08T01:21 | gemma4:26b | large-v3-turbo | 237 / 1105 | 737 / 858 | 924 / 1632 | 2786 / 4211 | 453 / 526 | 310 s | Turbo | 123 W P4 | e0b20a08f21e |
| 2026-12-08T01:28 | gemma4:26b | large-v3-turbo | 916 / 1226 | - / - | - / - | 2931 / 4141 | - / - | 155 s | Turbo | 42 W P5 | e0b20a08f21e |
