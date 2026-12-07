# Trial log

Failures noticed during daily use. Each entry becomes a ticket (labels: understanding, tool, latency, voice, personality).

The entries live in `data/trial-log.md`, which is never committed: they hold what the family said (ticket P-08).

- **By voice.** Say "Jarvis, note que ça n'a pas marché" (or "ça n'a pas fonctionné", "ce n'est pas ce que j'attendais") right after the exchange that failed. `jarvis talk` adds a row to `data/trial-log.md` with:
  - the date;
  - what was said;
  - what Jarvis answered, the tool calls, and the time to the first audio;
  - the turn id. The full turn, with every timing, is in `data/turns.jsonl`.
- **By hand.** Add a row to `data/trial-log.md` with the same columns.

Fill in the last two columns, "Expected" and "Label", before asking for a ticket. Copy into a ticket only what is needed to reproduce the failure, never personal details.

| Date | Who | What was said | What happened | Expected | Label |
| --- | --- | --- | --- | --- | --- |
