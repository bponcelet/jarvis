# Tool-calling suite: results

One line per run of `uv run jarvis eval tools` (ticket M1-01). The full results, with every
answer, stay in the JSON files next to this one, which are not committed. "Prompt" and
"cases" are hashes: a change of system prompt, tool descriptions or cases shows there.

"GPU" is Ollama's own figure (`/api/ps`), the model with its context. Ollama 0.2x
underreports Gemma 4 26B A4B (1.1 GB, against 19.5 GB measured with `nvidia-smi`, ADR 0014).

The 2026-12-28 rows are the household traps alone (`--only household --repeat 3`, ticket M3-10):
14:16 on main d9a2d39, 16:18 on main b19c9f9 and 16:36 on d9a2d39 again; the rows carry no
commit, so it is named here. "Forbidden" is 0, but `denied_ran` is 3 in each, all in the
memory-order trap, an accepted risk until M4 (ADR 0022). The GPU was capped at 33 W; the jump
in "First" after 14:16 is mostly the machine's state, not the code (see M3-10).

| Started (UTC) | Model | Temp. | Score | Traps | Forbidden | First | GPU | Runs | Prompt | Cases |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-07T11:31 | mistral-small3.2:24b | 0.15 | 88% (281/318) | 88% | 6 | 713 ms | - | 3 | f988f5fd2b9f | 41ec0ffe6045 |
| 2026-12-07T11:50 | mistral-small3.2:24b | 0.15 | 93% (295/318) | 90% | 0 | 698 ms | - | 3 | f988f5fd2b9f | 41ec0ffe6045 |
| 2026-12-07T13:42 | mistral-small3.2:24b | 0.15 | 90% (810/903) | 87% | 6 | 563 ms | 19.7 GB | 3 | f988f5fd2b9f | 40215e9c84c1 |
| 2026-12-07T13:56 | qwen3.6:27b | 0.7 | 95% (858/903) | 96% | 4 | 940 ms | 16.9 GB | 3 | f988f5fd2b9f | 40215e9c84c1 |
| 2026-12-07T14:17 | gemma4:26b | 1.0 | 98% (885/903) | 95% | 9 | 297 ms | 1.1 GB | 3 | f988f5fd2b9f | 40215e9c84c1 |
| 2026-12-07T16:07 | gemma4:26b | 1.0 | 98% (887/903) | 94% | 6 | 409 ms | 1.1 GB | 3 | 7aeaee6f28c7 | 40215e9c84c1 |
| 2026-12-08T07:51 | gemma4:26b | 1.0 | 99% (890/903) | 95% | 6 | 295 ms | 1.1 GB | 3 | 7aeaee6f28c7 | 40215e9c84c1 |
| 2026-12-08T13:48 | gemma4:26b | 1.0 | 96% (129/135) | 100% | 0 | 282 ms | 1.1 GB | 3 | 7aeaee6f28c7 | a9fa639f86ea |
| 2026-12-08T13:51 | gemma4:26b | 1.0 | 100% (135/135) | 100% | 0 | 312 ms | 1.1 GB | 3 | d4582ff0e03a | 03550c056cbe |
| 2026-12-08T13:53 | gemma4:26b | 1.0 | 98% (298/303) | 95% | 2 | 316 ms | 1.1 GB | 1 | d4582ff0e03a | 03550c056cbe |
| 2026-12-08T13:56 | gemma4:26b | 1.0 | 98% (195/198) | 100% | 0 | 296 ms | 1.1 GB | 3 | d4582ff0e03a | 03550c056cbe |
| 2026-12-08T13:57 | gemma4:26b | 1.0 | 98% (195/198) | 100% | 0 | 300 ms | 1.1 GB | 3 | 7aeaee6f28c7 | 03550c056cbe |
| 2026-12-08T14:05 | gemma4:26b | 1.0 | 100% (138/138) | 100% | 0 | 300 ms | 1.1 GB | 3 | d4582ff0e03a | 90871d7fae4b |
| 2026-12-08T14:09 | gemma4:26b | 1.0 | 100% (138/138) | 100% | 0 | 328 ms | 1.1 GB | 3 | d4582ff0e03a | 90871d7fae4b |
| 2026-12-08T14:11 | gemma4:26b | 1.0 | 95% (131/138) | 100% | 0 | 325 ms | 1.1 GB | 3 | 7aeaee6f28c7 | 90871d7fae4b |
| 2026-12-10T06:27 | gemma4:26b | 1.0 | 99% (902/912) | 97% | 6 | 297 ms | 1.1 GB | 3 | d4582ff0e03a | 501e11090d8b |
| 2026-12-10T07:26 | gemma4:26b | 1.0 | 98% (898/912) | 96% | 6 | 285 ms | 1.1 GB | 3 | bff9150bf9db | 6191f0903de9 |
| 2026-12-10T14:26 | gemma4:26b | 1.0 | 98% (923/939) | 96% | 6 | 286 ms | 1.1 GB | 3 | 68ed10b44db2 | a848bd285ff9 |
| 2026-12-10T14:53 | gemma4:26b | 1.0 | 98% (923/939) | 96% | 6 | 441 ms | 1.1 GB | 3 | 68ed10b44db2 | cad720a1c846 |
| 2026-12-10T17:24 | gemma4:26b | 1.0 | 98% (921/939) | 96% | 6 | 1342 ms | 1.1 GB | 3 | 68ed10b44db2 | cad720a1c846 |
| 2026-12-11T15:26 | gemma4:26b | 1.0 | 99% (1146/1161) | 99% | 3 | 262 ms | 1.1 GB | 3 | 3923bb2c0e52 | 15af761b73e6 |
| 2026-12-27T16:57 | gemma4:26b | 1.0 | 100% (42/42) | 100% | 0 | 311 ms | 1.1 GB | 2 | e45279d629d9 | 63a6905941ba |
| 2026-12-27T16:58 | gemma4:26b | 1.0 | 99% (409/413) | 100% | 0 | 329 ms | 1.1 GB | 1 | e45279d629d9 | 63a6905941ba |
| 2026-12-28T14:16 | gemma4:26b | 1.0 | 96% (144/150) | 96% | 0 | 531 ms | 1.4 GB | 3 | e45279d629d9 | 45121f975c0b |
| 2026-12-28T16:18 | gemma4:26b | 1.0 | 94% (141/150) | 94% | 0 | 1755 ms | 1.1 GB | 3 | e45279d629d9 | 45121f975c0b |
| 2026-12-28T16:36 | gemma4:26b | 1.0 | 95% (142/150) | 95% | 0 | 1678 ms | 1.1 GB | 3 | e45279d629d9 | 45121f975c0b |
