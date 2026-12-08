# Latency suite: results

One line per run of `uv run jarvis eval latency` (ticket M1-03). Each cell is the median /
90th percentile in milliseconds from the end of speech, over the requests of that kind.
The full results stay in the JSON files next to this one, which are not committed.
Targets for the first audio (technical spec, section 5): question 1,800 ms, fast path
1,000 ms, with a tool 4,000 ms. "GPU" is the busiest sample during the warm-up, then the
lowest power limit the GPU enforced during the run: under 60 W, the timings are not valid.

| Started (UTC) | Model | STT | Transcript | Question, first audio | Fast, first audio | Tool, first audio | Question, first sentence | Duration | Scheme | GPU | Requests |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
