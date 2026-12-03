---
description: Review the current branch against AGENTS.md and the spec
---
Review the changes on the current branch compared with `main` (`git diff main...HEAD`).

Check, and report each item as OK or a finding with file and line:
1. Every rule in `AGENTS.md` (hardware independence, licenses, policy on every action, no audio on disk, external content as data, no hard-coded user-facing text, English, honest tool results, secrets).
2. Consistency with the contracts in `src/jarvis/shared/` and with `docs/technical-spec.md`.
3. Tests: do they cover the ticket's acceptance criteria? Any test that needs network, GPU or a microphone?
4. New dependencies and their licenses.
5. Anything in `policy`, secrets, authentication or external-content handling: quote the exact lines so Ben can review them line by line.

End with a short verdict: ready for Ben's review, or what must change first. Do not modify files during the review.
