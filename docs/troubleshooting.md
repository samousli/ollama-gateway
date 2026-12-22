# Troubleshoot a request

Open http://localhost:11435/ and find the request under **Request delivery**.
If you received headers, match the response's `X-Request-ID` to the **Request** column.
If the request is still running, check **Queue** for its current stage.

## Why did my request take so long?

| Observation | What to check |
|---|---|
| Long **Wait** | Look for a running job or model load. Mark background work with `X-Priority: batch`. |
| **Connect** much later than **Wait** | Check attempts, name resolution, backend availability, and network access from the gateway. |
| **Headers** much later than **Connect** | Check model loading and prompt size. A non-streaming backend may generate the entire reply before sending headers. |
| **First output** much later than **Headers** | Check whether the backend or a proxy buffers the stream. |
| **Client gone** | Compare total time with the client and reverse proxy timeouts. A disconnect alone does not identify the cause. |
| HTTP 200 but **incomplete stream** | The headers went out before the stream failed. Check the final event, not just the HTTP status. |
| HTTP 4xx from a routed chat backend | The gateway forwards the status and response body. Check the model ID, credentials, and request format before retrying. |
| HTTP 401 from the gateway | Check the client API key. A working dashboard does not test authentication. |
| Model list fails or is incomplete | Check each backend's `/v1/models`, credentials, and model IDs. A healthy server can still contribute its list when another fails. |

[Read the timing definitions](dashboard.md#read-the-timings). A successful write means
the gateway wrote to the socket, not that the app consumed the answer.

## Did the gateway retry, or did the client send another request?

**One ID, multiple attempts.** The gateway can retry connection errors and upstream
5xx responses before delivery starts. The default is two retries. Ollama recovery
checks use `/api/version`. A llama.cpp loading response can cause another attempt
without consuming a retry. The gateway also retries empty translated non-streaming
replies before returning 502. It does not restart a stream after sending part of it.

**Two IDs, a possible repeat.** The gateway saw the same path and exact request body
from the same immediate peer and user agent within five minutes. Two users behind the
same proxy can look alike. A different JSON encoding can prevent a match.
The gateway keeps up to 2,048 keyed fingerprints in memory. Restarting clears the
matches and changes the random key.

For example, a disconnect at 31 seconds followed by a matching request at 32 seconds
is consistent with a client timeout. Check the caller's logs before assuming the client
retried. A quick second reply does not prove what happened to the first one.

## What happens during an outage?

The queue is in memory. A job that reaches `QUEUE_TIMEOUT` returns 503.
The gateway drops disconnected queued clients and can close an active upstream connection
when it detects a disconnect. Neither a disconnect nor a timeout proves that the backend
stopped work. A retry limit is not a maintenance window.

Pause scheduled callers before stopping an engine. The gateway does not persist pending
jobs, deduplicate requests, or automatically replay failed work after recovery.
Check the caller's job state before resubmitting anything with side effects.

To report a problem, [download and review the sanitized report](privacy.md#share-a-report).
