# Roadmap

V1 in service by **mid-February 2027**, starting **December 7, 2026**, with coding agents writing most of the code. Full details: [technical specification, section 15](technical-spec.md#15-v1-development-plan); every feature and decision is mapped to its milestone in [section 17](technical-spec.md#17-scope-traceability).

| Milestone | Dates | Ben's time | Exit criterion |
| --- | --- | --- | --- |
| M0 Foundations | Dec 7 – Dec 9, 2026 | 15 h | `docker compose up` starts all services; end-to-end test with a fake model passes |
| **Usable prototype** | **Dec 13, 2026** | — | Ben talks to Jarvis on the laptop every day (see [prototype tickets](tickets/prototype.md)) |
| M1 Voice pipeline and model choice | Dec 10 – Dec 18 | 30 h | Median under 1.8 s on a simple question; chosen model above 90% on the tool suite |
| M2 Tools and fast path | Dec 21 – Dec 24 | 10 h | Over 90% correct tool calls; fast path under 1 s |
| M3 Family and governance | Dec 21 – Dec 31 | 20 h | Over 95% correct speaker identification; no denied tool executed on 50 trap cases (the memory-order trap reported apart, ADR 0022) |
| M4 Calendar and proactivity | Jan 4 – Jan 15, 2027 | 15 h | One week with no missed departure reminder, fewer than one useless spontaneous message per day; ADR 0022's memory-order risk closed by routines, its trap measured again |
| M5 Memory and personality | Jan 11 – Jan 29 | 15 h | No fact attributed to the wrong person over two weeks; personality rollback works |
| M6 Family go-live | Jan 25 – Feb 5 | 20 h | All targets of technical spec section 12 met during a week of real family use |
| Family trial week | Feb 8 – Feb 14 | — | — |
| **V1 in service** | **Feb 15, 2027** | — | — |

Holidays are not counted; M2 and M3 can run in parallel once M0 contracts are merged.

## After V1

Indicative; durations are Ben's time with coding agents. The face hardware spike (one flexible AMOLED screen, a cardboard Pepper's ghost mock-up) starts during M7 so M9 is not blocked by lead times.

| Milestone | When | Duration | Content | Exit criterion |
| --- | --- | --- | --- | --- |
| M7 V2 family companion | From late Feb 2027 | ~6 weeks | Home Assistant (lights, heating, EV charger, heat pump, pool, energy scheduling), full age adaptation, "make me think", evening recap, quiz, family organisation, event and presence conversations, room context, conversation listening with name mid-sentence, English and Dutch | Suites above 90% in fr, en, nl; under one unwanted intervention per day with listening on |
| M8 Mobile app | Overlaps M7 | ~4 weeks | Tailscale or WireGuard, WebRTC voice calls, push approvals and reminders, configuration | Remote call answers within 2.5 s median; Telegram optional |
| M9 Face add-on and physical box | After M7 | ~8 weeks incl. hardware | `face` add-on on the gateway state stream, 3D face on the box's Pi 5 with lip sync and gaze, variant A (Pepper's ghost) or B (cylinder, head-coupled perspective), enclosure, camera with shutter and hard-wired LED | Face reacts within 150 ms; lip sync drift under 100 ms; family prefers the chosen variant |
| M10 Dedicated server | When prices allow | 1–2 weeks | AMD, Mac or NVIDIA machine, backend profile, migration, 24/7 with backups | All section 12 targets met on the new machine |
| M11 V3 extras | After M9 | ~3 weeks | Ambiances, background tasks, vision on request, camera presence | Background tasks survive a restart; vision only when asked |
| M12 Product | Second half of 2027 | — | Multi-household, installer, family-chosen name with wake-word training, commercial name, packaged hardware, website, license and API-terms audit, security review, signed updates | Another family installs and uses Jarvis unaided for two weeks |

Parked: the charger replacement service (separate project, integrated later through Home Assistant).

## Ticket index

- [M0 — Foundations](tickets/m0-foundations.md): M0-01 to M0-07
- [Usable prototype](tickets/prototype.md): P-01 to P-09
- [M1 — Voice pipeline and model choice](tickets/m1-voice-and-model.md): M1-01 to M1-15
- [M2 — Tools and fast path](tickets/m2-tools-and-fast-path.md): M2-01 to M2-08 (started early, 2026-12-10; done 2026-12-11: 99% correct tool calls; fast path 495–503 ms, so 1,007–1,015 ms with the end-of-speech silence, a 1% deviation Ben accepted, see M2-08)
- [M3 — Family and governance](tickets/m3-family-and-governance.md): M3-01 to M3-10 (started early, 2026-12-11)
- [M4 — Calendar and proactivity](tickets/m4-calendar-and-proactivity.md): M4-01 to M4-08 (draft of 2026-12-29, waiting for Ben's answers)

Tickets for M1–M12 are written at the start of each milestone, from the technical specification, so they reflect what was learned from daily use.

## Improvement loop

1. Use Jarvis daily; say "Jarvis, note que ça n'a pas marché" or add a row to `data/trial-log.md` (never committed; see `trial-log.md`).
2. Each failure becomes a ticket, labelled `understanding`, `tool`, `latency`, `voice` or `personality`.
3. An agent fixes it, or tries an alternative through configuration only (model, voice, threshold).
4. Evaluation suites are replayed; the alternative is kept only if it scores better.
