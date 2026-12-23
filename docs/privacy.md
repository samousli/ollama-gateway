# Protect access and share diagnostics

## Limit network access

The gateway listens on all interfaces. It has no client authentication by default.
To publish a container port only on the Docker host, use this Compose mapping:

```yaml
ports:
  - "127.0.0.1:11435:11435"
```

For remote access, put authentication and TLS in front of the gateway. Block direct
access to the published port from untrusted networks. Protect upstream ports too.
Use HTTPS for remote named backends. The Ollama and dedicated embedding connections
use HTTP, so keep those connections on a trusted network.

Set `API_KEY` to require `Authorization: Bearer <key>` or `X-API-Key: <key>` on
API requests. Missing or invalid keys return HTTP 401. With this setting, the gateway
strips both client key headers before forwarding requests and hides the dashboard's
unload buttons. Configure any [upstream credentials](backends/strata.md) separately.

**The client key does not protect read-only monitoring.** Anyone who can reach the
gateway can still read `/`, `/_status`, `/_status.json`, `/_queue`, `/_performance.json`, `/_diagnostics.json`,
and `/metrics`. The old `/_ui` address redirects to the dashboard. Operational data
can reveal model names, backend addresses, request IDs, and activity patterns.

## Choose what to keep

| Setting | Default | What it controls |
|---|---|---|
| `RUN_DB` | Unset | Set a writable SQLite path for persistent history. |
| `RUN_PROMPTS` | `0` | Set to `1` with `RUN_DB` to store private text. |
| `RUN_PROMPT_MAX` | `32768` | Character limit per saved text field. |
| `RUN_KEEP_DAYS` | `90` | Retention period for recorded history. |
| `LOG_STDOUT` | `1` | Set to `0` to suppress structured job and event logs. |

With metadata-only recording, the gateway replaces raw run notes with categories.
Private recording can include prompts, translated non-streaming replies, malformed tool
arguments, and upstream error details. Protect the database directory, SQLite side files,
and backups. Turning off text storage does not erase existing data.

## Share a report

Choose **Download sanitized JSON** on the [dashboard](dashboard.md), or run:

```sh
curl -fsS http://localhost:11435/_diagnostics.json -o gateway-diagnostics.json
```

Review the file before posting. The report includes up to 50 recent jobs, even when a
dashboard filter is active. It keeps relative timings, token rates, observed TTFT, status codes, outcome categories,
attempts, and report-local repeat links. The JSON fields `wait_s` and `run_s` are seconds.
Fields ending in `_ms` are milliseconds.

The report excludes prompts, replies, raw errors, model and host names, client addresses,
headers, absolute timestamps, and original request IDs. Do not post the database, raw
logs, screenshots, configuration files, or status JSON in place of this report.
