# Tool-calling suite: results

One line per run of `uv run jarvis eval tools` (ticket M1-01). The full results, with every
answer, stay in the JSON files next to this one, which are not committed. "Prompt" and
"cases" are hashes: a change of system prompt, tool descriptions or cases shows there.

| Started (UTC) | Model | Temp. | Score | Traps | Forbidden | First | GPU | Runs | Prompt | Cases |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-07T11:31 | mistral-small3.2:24b | 0.15 | 88% (281/318) | 88% | 6 | 713 ms | - | 3 | f988f5fd2b9f | 41ec0ffe6045 |
| 2026-12-07T11:50 | mistral-small3.2:24b | 0.15 | 93% (295/318) | 90% | 0 | 698 ms | - | 3 | f988f5fd2b9f | 41ec0ffe6045 |
