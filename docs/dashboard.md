# Read the dashboard

Open http://localhost:11435/ on the gateway host. If you mapped a different host port,
use that port instead. Live status refreshes every five seconds.

- **Backend cards** show model listings from OpenAI-compatible servers and loaded
  models from Ollama. A green embedding card shows configured routes, not a live health check.
- **Queue** shows the running job, its current stage, and waiting jobs. Use the
  request ID to follow a job as it moves into **Request delivery**.
- **Request delivery** shows the latest 50 completed jobs, including failures.
  Hover over a shortened request ID for the full value. Match it to the response's
  `X-Request-ID`. The gateway generates this ID instead of trusting an incoming value.
- **Performance** uses [SQLite history](configuration.md#sqlite-history) when available.
  Without `RUN_DB`, recent jobs live in memory and disappear at restart.
- **Models** switches each endpoint's model list between **Active** (loaded now),
  **All** (installed or reported), and **None**. The choice is remembered in the browser.
  Active models offer an unload button when `API_KEY` is unset. `/_status.json` marks
  every model with `active`.
- **Recent jobs** shows per-request token counts, speeds, and cache use when available.

## Performance

The Performance panel refreshes every 30 seconds. Choose 1 hour, 6 hours, 24 hours,
or 7 days. Each bar covers one of 12 equal intervals, oldest first. Choose **Trend**
for the exact values or **By model** for model, backend, input size, and cache breakdowns.
The numbers in parentheses are sample counts. `0/146 measured` means none of the 146
eligible jobs provided that measurement.

- Prompt and generation speeds are median tokens per second (t/s) across measured jobs.
  The gateway prefers engine rates. Otherwise it divides evaluated tokens by the
  corresponding engine duration, not total request time. Ollama durations are nanoseconds.
- Time to first token (TTFT) measures milliseconds from arrival to the first streamed
  content, reasoning, or tool fragment observed by the gateway. It includes queueing and
  retries. P95 uses the nearest rank. Buffered replies have a first output time but
  no observed TTFT. Older records without a TTFT measurement stay blank.
- Coverage counts successful inference jobs. Embeddings, failures, and local load
  acknowledgments are excluded. A usage-only response can supply token counts but not
  throughput. Unknown cache usage is separate from zero hits. Input size uses reported
  input tokens, not the configured context limit.
- Without `RUN_DB`, only the latest 50 jobs are available. With SQLite, a window uses at
  most the newest 50,000 eligible jobs and indicates when it hits this limit.
  The legacy `day` field in `/_status.json` remains available to API clients.

`GET /_performance.json?hours=24` accepts `1`, `6`, `24`, or `168`. This open monitoring
endpoint includes model and backend names. Share only the sanitized diagnostics download,
which includes numeric rates and TTFT but not those names.

## Read the timings

The delivery table uses milliseconds. Each milestone starts at request arrival,
after the gateway has read the request headers. **Do not add the columns together.**
A dash means the gateway did not observe a value.

| Column | Meaning |
|---|---|
| Wait | Time before the job starts running, including time in the queue. |
| Connect | When the gateway connected to the backend on the last attempt. |
| Headers | When the gateway received upstream response headers on that attempt. |
| First output | When usable output appeared in a translated stream, or when a buffered reply became available. |
| Total | When the gateway finished handling the request, including retries. |
| Attempts | Upstream calls for this request. A local load acknowledgment can have zero. |
| Upstream | HTTP status from the backend, if available. |
| Client | HTTP status the gateway wrote to the client. This does not confirm delivery of the body. |

For example, if **Wait** is 1,200 and **Connect** is 1,201, the gateway connected
about 1 ms after the job started. It did not spend 1.2 seconds establishing a connection.
For a buffered response, **First output** is not model time to first token.

## Find a failed or repeated request

Select **Failures and disconnects** to see unsuccessful jobs. Select **Retries and repeats**
to look for backend retries or a second submission from a client.

![A synthetic request links to a possible earlier submission 32 seconds before it.](images/request-delivery.png)

Switch back to **All requests** to find the original ID. The original may no longer be
among the last 50 jobs. [Troubleshoot the result](troubleshooting.md) before resubmitting work.

For a public issue, use **Download sanitized JSON**. The report includes all recent
rows regardless of the filter. [Review the privacy guide](privacy.md) before sharing.
