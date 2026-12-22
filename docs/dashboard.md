# Read the dashboard

Open http://localhost:11435/ on the gateway host. If you mapped a different host port,
use that port instead. The page refreshes every five seconds.

- **Backend cards** show model listings from OpenAI-compatible servers and loaded
  models from Ollama. A green embedding card shows configured routes, not a live health check.
- **Queue** shows the running job, its current stage, and waiting jobs. Use the
  request ID to follow a job as it moves into **Request delivery**.
- **Request delivery** shows the latest 50 completed jobs, including failures.
  Hover over a shortened request ID for the full value. Match it to the response's
  `X-Request-ID`. The gateway generates this ID instead of trusting an incoming value.
- **Last 24 hours** uses [SQLite history](configuration.md#sqlite-history).
  Without `RUN_DB`, recent jobs live in memory and disappear at restart.
- **Recent jobs** shows per-request token counts, speeds, and cache use when available.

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
