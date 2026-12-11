# Latency suite: results

One line per run of `uv run jarvis eval latency` (ticket M1-03). Each cell is the median /
90th percentile in milliseconds from the end of speech, over the requests of that kind.
The full results stay in the JSON files next to this one, which are not committed.
Targets for the first audio (technical spec, section 5): question 1,800 ms, fast path
1,000 ms, with a tool 4,000 ms. "GPU" is the busiest sample during the warm-up, then the
lowest power limit the GPU enforced during the run: under 60 W, the timings are not valid.

| Started (UTC) | Model | STT | Transcript | Question, first audio | Fast, first audio | Tool, first audio | Question, first sentence | Duration | Scheme | GPU | Requests |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-08T05:14 | gemma4:26b | large-v3-turbo | 157 / 180 | 764 / 950 | 498 / 612 | 843 / 1185 | 431 / 499 | 224 s | Turbo | 68 W P4, limit 90 W | 5cbf2d5b125c |
| 2026-12-08T05:57 | gemma4:26b | large-v3-turbo | 155 / 184 | 708 / 827 | 578 / 662 | 922 / 1174 | 397 / 488 | 212 s | Turbo | 73 W P4, limit 90 W | 5cbf2d5b125c |
| 2026-12-08T06:03 | gemma4:26b | large-v3-turbo | 156 / 176 | 661 / 884 | 486 / 564 | 831 / 1163 | 417 / 491 | 198 s | Turbo | 70 W P4, limit 90 W | 5cbf2d5b125c |
| 2026-12-08T10:46 | gemma4:26b | large-v3-turbo | 161 / 185 | 796 / 976 | 587 / 646 | 854 / 1252 | 425 / 526 | 254 s | Turbo | 118 W P4, limit 90 W | 5cbf2d5b125c |
| 2026-12-10T06:43 | gemma4:26b | large-v3-turbo | 148 / 171 | 696 / 882 | 530 / 649 | 845 / 1124 | 392 / 469 | 196 s | Turbo | 92 W P2, limit 92 W | 5cbf2d5b125c |
| 2026-12-10T06:47 | gemma4:26b | large-v3-turbo | 145 / 172 | 697 / 865 | 505 / 627 | 840 / 1012 | 395 / 487 | 194 s | Turbo | 102 W P4, limit 90 W | 5cbf2d5b125c |
| 2026-12-10T07:54 | gemma4:26b | large-v3-turbo | 146 / 171 | 645 / 798 | 451 / 554 | 677 / 854 | 387 / 476 | 186 s | Turbo | 74 W P8, limit 90 W | 5cbf2d5b125c |
| 2026-12-10T14:34 | gemma4:26b | large-v3-turbo | 149 / 174 | 733 / 912 | 522 / 597 | 757 / 930 | 408 / 484 | 193 s | Turbo | 107 W P4, limit 90 W | 5cbf2d5b125c |
| 2026-12-11T08:47 | gemma4:26b | large-v3-turbo | 147 / 179 | 1044 / 1233 | 454 / 563 | 1062 / 1260 | 776 / 926 | 200 s | Turbo | 103 W P2, limit 90 W | f74cbcbd3e23 |
| 2026-12-11T08:50 | gemma4:26b | large-v3-turbo | 147 / 176 | 1072 / 1233 | 471 / 556 | 994 / 1141 | 768 / 923 | 201 s | Turbo | 156 W P4, limit 90 W | f74cbcbd3e23 |
| 2026-12-11T08:55 | gemma4:26b | large-v3-turbo | 149 / 174 | 677 / 843 | 505 / 590 | 652 / 743 | 384 / 456 | 190 s | Turbo | 104 W P4, limit 90 W | f74cbcbd3e23 |
| 2026-12-11T09:18 | gemma4:26b | large-v3-turbo | 144 / 170 | 652 / 841 | 460 / 580 | 620 / 789 | 382 / 461 | 190 s | Turbo | 93 W P2, limit 90 W | f74cbcbd3e23 |
| 2026-12-11T14:58 | gemma4:26b | large-v3-turbo | 156 / 185 | 756 / 984 | 503 / 617 | 731 / 1132 | 419 / 507 | 248 s | Turbo | 142 W P4, limit 90 W | 55d62ecb9014 |
| 2026-12-11T15:03 | gemma4:26b | large-v3-turbo | 151 / 179 | 705 / 888 | 495 / 596 | 681 / 985 | 396 / 476 | 222 s | Turbo | 117 W P2, limit 90 W | 55d62ecb9014 |
