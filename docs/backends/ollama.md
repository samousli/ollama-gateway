# Use an existing Ollama server

Start [Ollama](https://github.com/ollama/ollama) and install a chat model first.
In the gateway checkout, run:

```sh
UPSTREAM=http://localhost:11434 python3 gateway/gateway.py
```

The Python server listens on all interfaces. [Restrict access](../privacy.md) if other
machines can reach it. If the gateway runs in a container, use a hostname reachable
from that container. `localhost` inside the container is not the Docker host.

## Test a model

In another terminal, list the models through the gateway. Replace `llama3.2` below
with a name from that list.

```sh
curl -fsS http://localhost:11435/api/tags
curl -i http://localhost:11435/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"model":"llama3.2","messages":[{"role":"user","content":"Hello"}],"stream":false}'
```

Look for `X-Request-ID` in the response headers and `message.content` in the body.
Open http://localhost:11435/ and find the request under **Request delivery**.
Set your app's Ollama URL to `http://localhost:11435`.

## Keep background work behind chat

Have the background app send `X-Priority: batch`. Interactive requests are the default.
If the app cannot set a header, stop the first gateway process, then restart it with a user agent rule:

```sh
PRIORITY_RULES='ua:feedreader=batch' UPSTREAM=http://localhost:11434 python3 gateway/gateway.py
```

See [queue order](../configuration.md#queue-order) for aging and model affinity.

## Route one model elsewhere

Keep `UPSTREAM` for Ollama and add a route to an existing llama.cpp router:

```sh
UPSTREAM=http://localhost:11434 LLAMA_UPSTREAM=http://localhost:8080 \
LLAMA_ROUTES='chat=local-model' python3 gateway/gateway.py
```

Requests for `chat` go to `local-model` on llama.cpp. Other chat models still go to
Ollama. Use a distinct alias to avoid shadowing a model already installed in Ollama.
