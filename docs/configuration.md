# Gateway configuration

The gateway reads environment variables at startup. Restart the process or recreate the
container after changing them. For a working example, see [Ollama](backends/ollama.md),
[llama.cpp](backends/llama-cpp.md), or [Strata](backends/strata.md).

## Environment variables

| variable | default | meaning |
|---|---|---|
| `UPSTREAM` | empty | Ollama HTTP base URL. Leave empty to run without Ollama. |
| `LLAMA_UPSTREAM` | empty | Default llama.cpp server URL. Named routes work without it. |
| `LLAMA_ROUTES` | empty | Comma-separated `alias=model-id` pairs. Use `alias=model-id@backend` for a named backend. |
| `LLAMA_BACKENDS` | empty | JSON object of named OpenAI-compatible servers. See [Strata](backends/strata.md). |
| `EMBED_UPSTREAM` | empty | HTTP URL of a dedicated server running with `--embedding`. |
| `EMBED_ROUTES` | empty | `ollama-name=llama-id` pairs for `/api/embed`, `/api/embeddings`, and `/v1/embeddings` |
| `PORT` | `11435` | listen port |
| `OLLAMA_COMPAT` | `0.12.0` | the version string `/api/version` reports |
| `PRIORITY_RULES` | empty | priority for requests without `X-Priority`, see [Queue order](#queue-order) |
| `API_KEY` | empty | Protects API calls, not the [monitoring endpoints](privacy.md). |
| `RETRIES` | `2` | retries after an upstream 5xx or connection error |
| `RECOVER_WAIT` | `180` | seconds to wait for Ollama to come back before a retry |
| `LOAD_POLL` | `5` | seconds between checks while llama.cpp is loading a model |
| `BATCH_MAX_WAIT` | `600` | seconds before a batch job counts as interactive |
| `AFFINITY_MAX_WAIT` | `120` | seconds before waiting beats same-model grouping |
| `JOB_TIMEOUT` | `900` | Upstream timeout in seconds. Not an end-to-end limit across retries. |
| `QUEUE_TIMEOUT` | `3600` | longest a job may wait in the queue before a 503 |
| `RUN_DB` | empty | SQLite path. Leave empty for in-memory history only. |
| `LOG_STDOUT` | `1` | print each job and gateway event as one JSON line on stdout; `0` turns it off |
| `RUN_PROMPTS` | `0` | Set `1` to store private prompt and response text in SQLite. |
| `RUN_PROMPT_MAX` | `32768` | characters kept per text field |
| `RUN_KEEP_DAYS` | `90` | rows older than this are pruned |

## Model routes

Use `LLAMA_ROUTES` to map the model name a client requests to a backend model ID:

```sh
LLAMA_ROUTES=digest=summary-model,chat=local-model@strata
```

Here, `digest` uses `LLAMA_UPSTREAM` and `chat` uses the `strata` entry in
`LLAMA_BACKENDS`. An unrouted inference request goes to `UPSTREAM` if configured.
Otherwise the gateway returns 404. Use distinct backend model IDs for unambiguous listings.

## Queue order

Chat and generation requests share one queue across backends. This includes
`/api/chat`, `/api/generate`, `/v1/chat/completions`, `/v1/completions`, and
`/v1/responses`. Embedding requests also queue unless both `EMBED_UPSTREAM` and
`EMBED_ROUTES` are set. A running job is not preempted.

The first rule that tells two jobs apart decides:

1. Interactive before batch. Clients send `X-Priority: batch`; the default is `interactive`. A batch
   job that has waited `BATCH_MAX_WAIT` seconds counts as interactive. For apps that can't send the
   header, see `PRIORITY_RULES` below.
2. A job that has waited `AFFINITY_MAX_WAIT` seconds goes ahead of those that haven't, oldest first.
3. A job for the model that ran last goes first.
4. Otherwise, first in, first out.

`PRIORITY_RULES` sets the priority of requests that come without `X-Priority`. It's a comma-separated
list of `<match>=batch` or `<match>=interactive`, and the first match wins:

- `ip:<address or CIDR>` matches the client address.
- `ua:<text>` matches part of the `User-Agent`, ignoring case.
- `model:<name>` matches the model the request asks for.

For example, `ua:feedreader=batch,model:qwen3:4b=batch`. A header always beats a rule, and a rule
the gateway can't parse stops it at startup. Behind a reverse proxy every request comes from the
proxy's address, so use `ua:` there.

## Request translation

| Ollama client | Routed chat backend |
|---|---|
| `options.num_predict` | `max_tokens` |
| `options.temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `repeat_penalty`, `presence_penalty`, `frequency_penalty` | same names |
| `options.num_ctx` | dropped: set `ctx-size` in the preset |
| `format: {…schema…}` | `response_format.type = json_schema` with the schema named `response` |
| `format: "json"` | `response_format: {type: json_object}` |
| `think: false` | `chat_template_kwargs.enable_thinking: false` |
| `think: true`, `"low"`, `"medium"`, `"high"` | `chat_template_kwargs.enable_thinking: true` |
| `tools`, `tool_choice` | same names |
| assistant `tool_calls`, arguments as an object | `tool_calls` with ids and arguments as a JSON string |
| `role: tool` message, optional `tool_name` | `tool_call_id` of the earliest unanswered call, by name when given |
| `keep_alive: 0` | Router only: `POST /models/unload` after the reply |
| `/api/generate` `system` + `prompt` | a chat with those two messages |

Responses use Ollama's fields (`message.content` or `response`, `done_reason`, `eval_count`,
`prompt_eval_count`, the durations), filled from llama.cpp's own timings. llama.cpp's
`reasoning_content` comes back as `message.thinking` (`thinking` for generate), and tool calls as
`message.tool_calls` with object arguments. Ollama chat and generation stream unless the request says
`"stream": false`. A streamed tool call arrives whole, in one chunk just before the last. Tool
arguments that aren't valid JSON reach the client as `{}`; the gateway saves raw arguments only with `RUN_DB` and `RUN_PROMPTS=1`.

An empty `/api/generate` prompt or `/api/chat` without messages gets a load
acknowledgment without generation. With `keep_alive: 0`, the gateway replies with
`done_reason: "unload"`. Only router backends receive an unload request.
Other `keep_alive` values do not control the router. A failed unload does not fail the reply.

Routed OpenAI requests keep their original path and use the backend model ID.
Support for each endpoint depends on the upstream. With routes configured,
`/api/tags` and `/api/ps` combine routed models with Ollama's listings, if available.

## Gateway endpoints

| path | what |
|---|---|
| `GET /`, `GET /_status` | [Dashboard](dashboard.md) |
| `GET /_performance.json` | [Performance trends and sample counts](dashboard.md#performance). Optional `hours=1`, `6`, `24` (default), or `168`. |
| `GET /_diagnostics.json` | [Sanitized report](privacy.md) for recent requests |
| `GET /_status.json` | Dashboard data, including backend addresses and model names |
| `GET /_queue` | queue state and counters |
| `GET /metrics` | Prometheus metrics: jobs, tokens and cold starts per model, wait and run time histograms, queue depth |
| `POST /_unload?model=…` | ask Ollama to unload a model |
| `GET /models`, `GET /v1/models` | routed models under the names clients ask for |
| `GET /api/version` | `OLLAMA_COMPAT` |
| `POST /api/show` | a minimal model entry for a routed model, with the `tools` capability |

Without `UPSTREAM`, the gateway can still serve routed models, `/api/version`, and
model listings. An unknown inference model returns 404. Other Ollama paths that
require forwarding, such as `/api/pull`, return 503.

## SQLite history

When you set `RUN_DB`, the gateway creates three tables and adds missing columns to
existing databases. Earlier rows may lack timing fields. To inspect the current schema,
run `PRAGMA table_info(runs);` in SQLite.

- **runs** records the model, backend, path, priority, queue and run times, outcome,
  retries, token counts, speeds, cache usage, and cold starts where available.
  Delivery fields are `request_id`, `repeat_of`, `repeat_ms`, `stream`, `attempts`,
  `connect_ms`, `headers_ms`, `output_ms`, `ttft_ms`, `total_ms`, `status` (upstream),
  `client_status`, and `failure`. See [timing definitions](dashboard.md).
- **calls** holds [opt-in private text](privacy.md).
- **events** records gateway activity such as loads, swaps, and queue exits.

The gateway reads counters and engine timings from OpenAI JSON and event streams, and
from native Ollama JSON and newline-delimited streams. Compressed or oversized passthrough
responses may lack measurements. The gateway stops inspecting pending JSON over 1 MiB
and continues forwarding the response.
Recording is best effort. A database write failure does not fail inference.

```sql
-- prompt speed and cache share per model and day
SELECT date(ts, 'unixepoch') d, model,
       round(sum(tokens_in - cache_n) * 1000.0 / sum(prompt_ms), 1) AS prompt_tps,
       round(100.0 * sum(cache_n) / sum(tokens_in)) AS cached_pct
FROM runs WHERE prompt_ms > 0 GROUP BY d, model;
```
