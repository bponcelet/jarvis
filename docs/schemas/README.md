# Event schemas

JSON Schemas of the events exchanged between services, one file per event `type`. They describe the wire format: every field listed as required is present in each message.

**Generated, do not edit.** The source of truth is `src/jarvis/shared/events.py`. After changing an event, regenerate and commit:

```powershell
uv run python -m jarvis.shared.schemas
```

`tests/test_schemas.py` fails in CI when these files are out of date, so every contract change shows up in the pull request diff. A Pydantic upgrade can also change the output without any contract change: regenerate and review the diff.
