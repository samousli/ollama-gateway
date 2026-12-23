<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/banner-dark.svg">
    <img src="docs/banner.svg" alt="A border collie herding three llamas, each marked on the rump with its engine's logo: llama.cpp, Ollama and Strata" width="100%">
  </picture>
</p>

# ollama-gateway

[![Tests](https://github.com/samousli/ollama-gateway/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/samousli/ollama-gateway/actions/workflows/test.yml)
[![Image release](https://github.com/samousli/ollama-gateway/actions/workflows/release.yml/badge.svg?branch=main)](https://github.com/samousli/ollama-gateway/actions/workflows/release.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)
![Linux amd64 and arm64](https://img.shields.io/badge/Linux-amd64%20%7C%20arm64-555)
![No runtime dependencies](https://img.shields.io/badge/runtime%20dependencies-0-28785b)
[![AGPL-3.0-or-later](https://img.shields.io/badge/license-AGPL--3.0--or--later-555)](LICENSE)

Share one GPU across chat, background jobs, and local AI tools. Keep your clients' Ollama or
OpenAI API settings and change the base URL. The gateway queues requests, routes them to
Ollama, llama.cpp, Strata, or another OpenAI-compatible server, and shows where each request spent its time.

One Python file, no third-party runtime dependencies. The dashboard is built in.
**Open http://localhost:11435/ on the gateway host.**

[Quick start](#quick-start) · [Dashboard](#dashboard) · [Backends](#backends) · [Configuration](docs/configuration.md) · [Troubleshooting](docs/troubleshooting.md) · [Security](#security)

[![Dashboard with a running chat, a queued batch job, and recent request timings. All data is synthetic.](docs/images/dashboard.png)](docs/dashboard.md)

## Why it exists

This started on a home NAS with one consumer GPU. A feed reader scored hundreds of articles
in the background. Opening a chat in Open WebUI meant waiting behind the backlog.
Switching models could also mean reloading gigabytes of weights just to answer one question.

Moving a large model to [llama.cpp](https://github.com/ggml-org/llama.cpp) made it possible to
keep some expert weights in system RAM. The apps still spoke [Ollama](https://github.com/ollama/ollama).
The gateway lets them keep doing that.

- Send `X-Priority: batch` on background requests. Chat goes ahead of waiting batch work,
  without interrupting the current job. Older jobs eventually take priority.
- Give clients a stable model name such as `chat`. Change the backend without editing every app.
- Follow a request from the queue to the first output. Distinguish a backend failure from
  a client disconnect or a possible repeat.

```mermaid
flowchart LR
    apps["Ollama and OpenAI clients"] --> gateway["ollama-gateway"]
    gateway --> queue["Priority queue"]
    queue --> ollama["Ollama"]
    queue --> llama["llama.cpp router"]
    queue --> strata["Strata or another OpenAI-compatible server"]
    gateway --> embed["Dedicated embeddings (optional)"]
    gateway --> status["Dashboard and Prometheus"]
    gateway --> db[("SQLite history (optional)")]
```

## Quick start

Choose one setup. For the Python examples, use Python 3.11 or newer and run commands from
the repository root. The gateway listens on all interfaces by default.
[Restrict access](docs/privacy.md) before starting it on a shared network.

```sh
git clone https://github.com/samousli/ollama-gateway.git
cd ollama-gateway
```

### Existing Ollama

Start the gateway alongside Ollama. Keep Ollama on port 11434.

```sh
UPSTREAM=http://localhost:11434 python3 gateway/gateway.py
```

In another terminal, run `curl -fsS http://localhost:11435/api/tags`. You should see your
installed models. [Send a chat request and set priorities](docs/backends/ollama.md).

### Existing Strata or OpenAI-compatible server

For a single-model server, replace the URL and `local-model` with the server's base URL
and model ID. This example assumes a local server that does not require a key.

```sh
LLAMA_BACKENDS='{"strata":{"url":"http://localhost:8080","router":false}}' \
LLAMA_ROUTES='chat=local-model@strata' python3 gateway/gateway.py
```

Run `curl -fsS http://localhost:11435/v1/models` in another terminal. Look for `chat`.
For authenticated servers, use the [Compose example with a read-only secret](docs/backends/strata.md).

### New llama.cpp stack

The [Compose template](docker-compose.template.yml) runs the gateway and an NVIDIA
`llama-server`. First [prepare a GGUF and preset](docs/backends/llama-cpp.md#start-with-one-model)
and check the port binding. Then start the stack:

```sh
docker compose -f docker-compose.template.yml up -d
curl -fsS http://localhost:11435/v1/models
```

Look for the model alias from `LLAMA_ROUTES`. The first chat request loads the weights.

## Dashboard

Open http://localhost:11435/ or `http://<server-ip>:11435/` if you allow remote access.
Use the same address for Ollama clients. For OpenAI clients that expect a base URL ending
in `/v1`, use `http://localhost:11435/v1`.

Check backend status, the queue, and the last 50 jobs every five seconds. The
[Performance panel](docs/dashboard.md#performance) refreshes every 30 seconds and shows
median prompt and generation speeds, time to first token, and sample counts.
Set `RUN_DB` for history across restarts. Choose **By model** for a breakdown or
**Trend** to compare intervals in the selected window.

| Address | What you get |
|---|---|
| `/` | Dashboard |
| `/_status.json` | Dashboard data, including backend addresses |
| `/_queue` | Running and waiting requests, recent jobs, and counters |
| `/_performance.json` | Throughput and latency by time, model, input size, and cache use |
| `/_diagnostics.json` | Sanitized report for sharing |
| `/metrics` | Prometheus metrics |

### Investigate a timeout

Open **Request delivery** and select **Failures and disconnects** or **Retries and repeats**.
A gateway retry adds an attempt to a request. A client resubmission gets a new request ID.

![The retries and repeats filter shows one possible repeat 32 seconds after an earlier request. Synthetic example.](docs/images/request-delivery.png)

A possible repeat is a clue, not proof. The queue lives in memory. The gateway does not
deduplicate requests or replay lost work after a restart.
[Read the timings](docs/dashboard.md) or [troubleshoot a failed request](docs/troubleshooting.md).

## Backends

| Capability | Ollama | llama.cpp router | Strata or single-model server |
|---|---|---|---|
| Priority queue and request tracing | Yes | Yes | Yes |
| Ollama chat and generation | Native | Translated | Translated |
| OpenAI requests | Forwarded | Routed by model | Routed by model |
| Model loading | Managed by Ollama | Gateway waits for the router | Managed by the server |
| Named backend with a bearer key | No | Yes | Yes |
| Token rates | From evaluation durations | When reported or timed | When reported or timed |

Streaming, tool calls, thinking, and JSON schemas depend on the model and backend.
The gateway forwards routed OpenAI paths. It does not implement missing upstream APIs.
A [dedicated embedding server](docs/backends/llama-cpp.md#route-embeddings-separately) can
serve embeddings without waiting for chat.

## Security

The gateway does not store prompts or responses by default. Set `RUN_DB` to persist
metadata. Set `RUN_PROMPTS=1` only if you also want private text in SQLite.

**`API_KEY` does not protect the dashboard or monitoring endpoints.** Keep the gateway on
a trusted network or restrict access through a reverse proxy. For bug reports, use
**Download sanitized JSON** instead of sharing logs, database files, or screenshots.
[Review what the report contains](docs/privacy.md).

## Configuration

- [Environment variables, queue order, translation, and SQLite](docs/configuration.md)
- [Ollama priorities and mixed routing](docs/backends/ollama.md)
- [Strata authentication and thinking defaults](docs/backends/strata.md)
- [llama.cpp presets for an 8 GB GPU](docs/backends/llama-cpp.md#tune-a-preset-for-an-8-gb-card)

## Development

The gateway and dashboard live in [gateway/gateway.py](gateway/gateway.py).

| To change | Start with |
|---|---|
| Queue order | `Ticket.rank()` |
| Routing and retries | `H.handle_any()` and `H._call()` |
| Request and response translation | `to_openai()` and `ollama_reply()` |
| Dashboard | `STATUS_HTML` and `status_json()` |
| Recorded fields | `COLS`, `COL_TYPES`, and `TRACE_TYPES` |

Run the tests against local fake servers. You do not need a GPU or a model.

```sh
python3 -W ignore -m unittest discover -s tests -v
```

Build locally with `docker build -t ollama-gateway .` or pull
`ghcr.io/samousli/ollama-gateway:latest`. The release workflow publishes Linux images
for AMD64 and ARM64 on pushes to `main` and version tags.

## Other projects

If your setup looks different, one of these may suit it better:

| You want | Look at |
|---|---|
| OpenAI-API clients and llama.cpp model swapping | [llama-swap](https://github.com/mostlygeek/llama-swap) |
| Load balancing across several Ollama, LM Studio or llama.cpp hosts | [Olla](https://github.com/thushan/olla) |
| Auth and queueing over several Ollama servers | [ollama_proxy_server](https://github.com/ParisNeo/ollama_proxy_server) |
| Many providers, API keys, budgets | [LiteLLM proxy](https://github.com/BerriAI/litellm) |
| Just a concurrency limit on Ollama | `OLLAMA_NUM_PARALLEL` and `OLLAMA_MAX_QUEUE` |

## License

[AGPL-3.0-or-later](LICENSE).
