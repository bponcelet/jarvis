# 0006. English for code and docs; multilingual product through locale files

- Status: Accepted
- Date: 2026-12-02

## Context

The family speaks French, the product targets several languages (French, English, Dutch first), and coding agents work best with a single project language.

## Decision

Code, comments, commit messages, tickets and documentation are in English. User-facing text is never hard-coded: it lives in `locales/<lang>/`. Every event carries a `lang` field. The personality core is written in English with per-language style notes.

## Consequences

Adding a language requires locale files, a voice and an evaluation suite, never code.
