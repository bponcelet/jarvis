# Getting started on Windows

Set up the RTX 5090 laptop to develop Jarvis with Claude Code in VS Code. Windows stays the main OS; no Linux install is needed.

## 1. Install the tools

| Tool | Why | Install |
| --- | --- | --- |
| Git | Version control | `winget install Git.Git` |
| VS Code | Editor | `winget install Microsoft.VisualStudioCode` |
| uv | Python and dependency manager | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| Ollama for Windows | Runs the LLM on the RTX 5090 | Download from ollama.com, then `ollama --version` |
| Docker Desktop | Infrastructure services (optional for the prototype) | `winget install Docker.DockerDesktop` |
| Claude Code | Coding agent, terminal and VS Code | See the [Claude Code docs](https://docs.claude.com/en/docs/claude-code), then install the "Claude Code" extension in VS Code |

Keep the Nvidia driver up to date (Game Ready or Studio); nothing else CUDA-related needs installing for Ollama.

## 2. Corporate proxy (if the laptop is on a company network)

Claude Code, uv and Ollama all need to reach the internet. Behind a corporate proxy, set these user environment variables, then restart VS Code:

```powershell
setx HTTPS_PROXY "http://proxy.example:8080"
setx HTTP_PROXY  "http://proxy.example:8080"
setx NO_PROXY    "localhost,127.0.0.1"
# If the proxy inspects TLS, point Node-based tools to the company CA bundle:
setx NODE_EXTRA_CA_CERTS "C:\path\to\company-ca.pem"
# Let uv use the Windows certificate store (older uv versions: UV_NATIVE_TLS):
setx UV_SYSTEM_CERTS "true"
```

Working from the home network avoids all of this.

## 3. Get the code

```powershell
cd $HOME\dev
git clone https://github.com/bponcelet/jarvis.git
cd jarvis
uv sync
uv run pre-commit install
uv run pytest
```

`main` is protected on GitHub: work on a `ticket/<id>-<slug>` branch and open a pull request.

## 4. Pull candidate models

The main model is Gemma 4 26B A4B, chosen at milestone 1 on the French tool-calling suite ([ADR 0014](adr/0014-gemma-4-as-the-main-model.md)). It needs a recent Ollama (`winget upgrade --id Ollama.Ollama` if the pull asks for a newer version):

```powershell
ollama pull gemma4:26b
ollama list
```

To compare another model, pull it and override the model and its sampling for one run, for example `$env:JARVIS__LLM__MODEL="qwen3.6:27b"; $env:JARVIS__LLM__TEMPERATURE="0.7"; $env:JARVIS__LLM__TOP_P="0.8"; uv run jarvis eval tools --repeat 3`, then `Remove-Item Env:JARVIS__LLM__*`.

Check the GPU is used: run `ollama run <model> "Bonjour"` and look for the GPU in `ollama ps`.

Jarvis uses `gemma4:26b` (Apache-2.0, `llm.model` in `config/dev-laptop.yaml`). Check Jarvis reaches it; the answer streams and the log gives the time to the first token:

```powershell
uv run jarvis ask "Quelle est la capitale de la Belgique ?"
```

The first question after a while loads the model into GPU memory (about 25 s for Gemma 4). By default Ollama unloads it after 5 minutes without use; Jarvis asks it to keep the model longer with every request (`llm.keep_alive`: `30m` on the laptop, `-1` for always, the default for the home server). `uv run pytest -m model tests/backends/test_openai_compatible_model.py` measures the first-token time and checks a French tool call.

Ollama ignores `llm.context_tokens` on its OpenAI-compatible API: the context comes from its own `OLLAMA_CONTEXT_LENGTH` (by default sized from the GPU memory: 32768 tokens on the RTX 5090 laptop, which is what `config/dev-laptop.yaml` says). With Gemma 4, 16384 tokens saved neither GPU memory nor time (M1-04). `jarvis check` warns when the two differ and gives the command; to change it:

```powershell
[Environment]::SetEnvironmentVariable('OLLAMA_CONTEXT_LENGTH', '16384', 'User')
# then quit Ollama from the tray icon and start it again
```

## 5. Optional: infrastructure services

PostgreSQL (pgvector), Valkey, SearXNG and Kiwix run in Docker Desktop, bound to `127.0.0.1` only. Start Docker Desktop first.

```powershell
scripts/fetch-kiwix.ps1          # once: a 6 MB French Wikipedia sample for Kiwix
docker compose up -d --wait      # returns when all four services are healthy
uv run pytest -m integration     # checks each service, including a JSON search
```

| Service | Address |
| --- | --- |
| PostgreSQL | `localhost:5432`, user and database `jarvis` |
| Valkey | `localhost:6379` |
| SearXNG | `http://localhost:8888` |
| Kiwix | `http://localhost:8889` |

For the full French Wikipedia, run `scripts/fetch-kiwix.ps1 -Name <file>` with a file from [download.kiwix.org](https://download.kiwix.org/zim/wikipedia/) (for example `wikipedia_fr_all_nopic_2026-05.zim`, 12 GB). Passwords and secrets can be set in `.env` (see `config/example.env`). Stop everything with `docker compose down`; data is kept in Docker volumes.

The prototype works without these services (web search is simply disabled).

## 6. Audio: microphone, push-to-talk and speaker

```powershell
uv sync --extra voice
uv run jarvis devices
uv run jarvis echo
```

`jarvis devices` lists the microphones and speakers of the host API set in `audio.host_api` (`--all` lists every host API). Windows shows each device once per host API; `config/dev-laptop.yaml` uses WASAPI (3 ms latency on the RTX 5090 laptop, against 90 ms with MME). The line marked `>` is the device Jarvis will use, `*` the Windows default.

To use another device, set `audio.input_device` or `audio.output_device` to its index or to part of its name, for example `input_device: USB` for a USB headset. The push-to-talk key is `audio.push_to_talk_key` (default `ctrl_r`, right Ctrl).

`jarvis echo` checks the whole chain: hold right Ctrl, speak, release, and the recording is played back (from memory, never written to disk). It prints the duration and peak level of each recording; a peak below about -40 dBFS means the wrong microphone or a muted one. Stop with Ctrl+C.

The key works whatever window has the focus: Jarvis installs a keyboard hook that only reacts to the push-to-talk key and drops every other key without storing it.

## 7. Speech-to-text on the GPU

```powershell
uv sync --extra voice --extra cuda
uv run jarvis listen
```

The `cuda` extra adds NVIDIA's cuBLAS 12 libraries (about 550 MB, NVIDIA proprietary license, see `docs/license-allowlist.md`): faster-whisper's engine bundles cuDNN but not cuBLAS, so without it the GPU cannot be used. A system-wide CUDA Toolkit 12 works too. Only install it on NVIDIA machines.

The first `jarvis listen` downloads the `large-v3-turbo` model (about 1.6 GB, MIT license) to the Hugging Face cache (`%USERPROFILE%\.cache\huggingface`; `stt.model_dir` changes it). Later starts take about 4 seconds.

Hold right Ctrl and speak: the text appears while you talk, because Jarvis transcribes as you speak and commits each part at your pauses ([ADR 0009](adr/0009-incremental-transcription.md)). Release: the final transcript is printed with the audio duration, the time from the release to the transcript, the language and a confidence score. Ctrl+C prints the median time, overall and for utterances of 4 to 6 seconds; the target is under 300 ms on the RTX 5090. Wait a few seconds between utterances, as in real use: back-to-back measurements look better than they are. The recording stays in memory and the text is never logged. `stt.incremental: false` transcribes only after the release, for comparison.

The startup line says `ready on cuda`. If it says `cannot use CUDA ... falling back to the CPU` instead, transcription takes several seconds: check that the `cuda` extra is installed and the NVIDIA driver is up to date. Timings depend on the laptop's power profile: measure on mains power in the Performance or Turbo profile of Armoury Crate, not Silent.

To run the tests that load the real model (not run in CI): `uv run pytest -m model`.

## 8. Talk with Jarvis

Jarvis speaks with Kokoro (Apache-2.0). Kokoro reads phonemes, which come from the eSpeak NG program (GPL-3.0). eSpeak NG is installed separately and Jarvis only runs it, never loads it ([ADR 0011](adr/0011-espeak-as-a-separate-program.md)):

```powershell
winget install eSpeak-NG.eSpeak-NG   # or the MSI from github.com/espeak-ng/espeak-ng/releases
uv run jarvis check
uv run jarvis
```

Jarvis finds eSpeak NG on the PATH or in `C:\Program Files\eSpeak NG`; `tts.espeak_path` points elsewhere. `jarvis check` tests every prerequisite for real, one line each (`OK`, `WARN` or `FAIL`, with what to do): the personality core, the memory, the household location, Ollama and the model (it answers one word), the share of the model in GPU memory, the context Ollama loaded it with, speech-to-text on CUDA, eSpeak NG, speech synthesis, a sentence synthesized then transcribed back (in memory only), the microphone and speaker, and SearXNG. A missing location or SearXNG is only a warning. It takes about 15 seconds; the first run downloads the models.

`uv run jarvis` (or `uv run jarvis talk`) starts Jarvis. The first run downloads the Kokoro model and the French voice `ff_siwis` (about 100 MB) to the Hugging Face cache.

Hold right Ctrl, ask a question, release: Jarvis answers aloud, sentence by sentence, while the model is still writing. Press the key while it speaks to interrupt it and ask something else. With `audio.mode: voice` (the laptop configuration), a tap on right Ctrl is enough: ask your question and Jarvis answers half a second after you stop speaking (`audio.end_silence_s`); if you say nothing within 5 seconds, listening closes (`audio.listen_timeout_s`). Once Jarvis has finished answering, it keeps listening for 8 seconds (`audio.follow_up_s`; the line `(follow-up: listening for 8 s)` shows it): ask the next question without tapping. Interrupting an answer opens no window. With the TV or a conversation going on nearby, Jarvis may take it for a follow-up: set `audio.follow_up_s: 0` to turn the window off. To interrupt Jarvis, just speak over it: after 0.3 s it stops and listens (`audio.barge_in_s`; 0 leaves only the key). With the laptop speakers, speak clearly louder than Jarvis sounds at the laptop (about 3 to 4 times); with a headset, any voice works. Jarvis cannot be interrupted by voice during the first half-second of an answer, nor during a timer's chime and the half-second after it. Speaking then is taken for Jarvis's own voice: on the speakers it is harder to interrupt it for about 2 s, and with a headset not at all until the next answer; the key always works. Over a Bluetooth speaker, which delays the sound, Jarvis may interrupt itself: set `audio.barge_in_s: 0`. The tap stands in for the wake word until it exists. `audio.mode: push_to_talk` brings back holding the key. Each turn prints the time from the end of speech (the release, or the detected silence) to the transcript, to the first token, to the first sentence and to the first audio; Ctrl+C prints the median time to the first audio (target: under 1.8 s). Measure in the laptop's "Performance" profile. Ollama must be running with the model of `llm.model` (section 4).

Jarvis has its first tools (ticket P-05):

- the time and the date, in `household.timezone` (default `Europe/Brussels`);
- named timers: "Mets un minuteur de 10 minutes pour les pâtes". A finished timer chimes and says so every 10 s until you hold the key and say "stop" (or "arrête", "c'est bon"), and stops by itself after 5 minutes. "Il reste combien de temps sur les pâtes ?" and "Annule le minuteur des pâtes" work too. Timers live in memory: quitting Jarvis drops them.

- the weather, from Open-Meteo: "Quel temps fera-t-il demain ?". Jarvis needs the home's location, which stays out of the repository. Put it in the `.env` file at the root of the project (the folder you run `uv run jarvis` from), rounded to 2 decimals (about 1 km); only these values leave the house:

  ```powershell
  Add-Content .env "JARVIS__HOUSEHOLD__LATITUDE=50.85"
  Add-Content .env "JARVIS__HOUSEHOLD__LONGITUDE=4.35"
  ```

  If Jarvis logs `weather: no household location` at startup, the lines were not read. `Add-Content` glues the first line to the last one when `.env` does not end with a new line; check with `Select-String -Path .env -Pattern HOUSEHOLD` that each line starts with `JARVIS__HOUSEHOLD__`.

- web search, through the local SearXNG of section 5 (`docker compose up -d searxng`). Without it, Jarvis says that search is not available.

- a simple memory (ticket P-06): "Souviens-toi que mon frère s'appelle Antoine" (or "retiens que…", "note que…"). Jarvis says back what it keeps, and uses it in later answers, even after a restart. "Qu'est-ce que tu sais sur moi ?" tells what it knows, and "Oublie que mon frère s'appelle Antoine" deletes the fact at once. Facts stay on the laptop, in `data/memory.sqlite3` (`memory.db_path`), and their text is never logged. Jarvis refuses to keep numbers of six digits or more (codes, account or phone numbers). Until Jarvis recognises voices (milestone M3), every fact belongs to the whole household. To start again from nothing, quit Jarvis and delete the file.

Who Jarvis is comes from `personality/core.md` (ticket P-07): a composed, formal butler with a dry wit, who says "vous" to everyone. Edit the file and restart Jarvis to change its character. `assistant_name` in the configuration changes its name. Only the Identity, Values and limits, and Tone sections and the style note of the language are sent to the model. Describe the character rather than giving example sentences, which the model repeats word for word.

Every turn is written to `data/turns.jsonl` (ticket P-08), with the time of each stage after you release the key. When an answer goes wrong, say "Jarvis, note que ça n'a pas marché" right after it: the exchange is added to `data/trial-log.md`, where you fill in what you expected (see `trial-log.md`). Both files stay on the laptop, are never committed, and turns older than 30 days are removed at startup (`turn_log.retention_days`).

Every tool call goes through `policy` first, and actions are confirmed from the locales, never by the model. Jarvis says "Je regarde." before tools that go online.

### Measure the latency

```powershell
uv run jarvis eval latency
```

Replays 50 typical requests through the voice loop without a microphone and prints the median and 90th percentile of each stage (about 5 minutes; `evals/README.md`). Run it on mains, in the Performance or Turbo profile, with nothing else using the GPU. Read the first line: if it warns that the GPU is limited (for example to 33 W), the timings are not valid, even when the profile says Turbo; Armoury Crate may need the profile set again.

## 9. Start Claude Code

Open the `jarvis` folder in VS Code, open the Claude Code panel, and start with:

```text
/next-ticket
```

Claude Code reads `CLAUDE.md` automatically. It works ticket by ticket, writes tests first and never merges into `main`.
