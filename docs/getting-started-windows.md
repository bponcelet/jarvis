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

The main model is chosen at milestone 1 among three candidates (technical spec, section 3). Check the exact tags on the Ollama library, then pull them, for example:

```powershell
ollama pull mistral-small3.2:24b
ollama pull qwen3.6:27b
# and the Gemma 4 27B tag listed on the Ollama library
ollama list
```

Check the GPU is used: run `ollama run <model> "Bonjour"` and look for the GPU in `ollama ps`.

## 5. Optional: infrastructure services

```powershell
docker compose up -d
docker compose ps
```

SearXNG then answers on `http://localhost:8888`. The prototype works without it (web search is simply disabled).

## 6. Start Claude Code

Open the `jarvis` folder in VS Code, open the Claude Code panel, and start with:

```text
/next-ticket
```

Claude Code reads `CLAUDE.md` automatically. It works ticket by ticket, writes tests first and never merges into `main`.
