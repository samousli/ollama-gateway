# Connect Strata or another single-model server

Use a server that implements `GET /v1/models` and `POST /v1/chat/completions`.
You do not need Ollama or a llama.cpp router. Use the server's origin, without a
`/v1` suffix, for the backend URL.

## Configure Docker Compose

1. Save the upstream bearer token in a local file named `backend_token` outside
   the source checkout. Restrict its permissions to the gateway operator.
   Do not commit the file.
2. Save this as `compose.yaml` beside the token. Replace `https://inference.example.org`
   with the server address reachable from the container. Replace `local-model` with
   the exact ID returned by the server's `/v1/models`.

```yaml
services:
  gateway:
    image: ghcr.io/samousli/ollama-gateway:latest
    ports:
      - "127.0.0.1:11435:11435"
    environment:
      LLAMA_BACKENDS: >-
        {"strata":{"url":"https://inference.example.org","key_file":"/run/secrets/backend_token","router":false,"think":false}}
      LLAMA_ROUTES: "chat=local-model@strata"
      RUN_DB: /data/runs.db
    secrets:
      - backend_token
    volumes:
      - gateway-data:/data
secrets:
  backend_token:
    file: ./backend_token
volumes:
  gateway-data:
```

The gateway reads the key at startup. Restart it after rotating the token. To use
an environment variable instead, replace `key_file` with `"key_env":"BACKEND_TOKEN"`,
pass that variable into the container, and remove both secret declarations.
The upstream token is separate from the [client API key](../privacy.md).

## Verify both client formats

```sh
docker compose up -d
curl -fsS http://localhost:11435/v1/models
curl -i http://localhost:11435/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"Hello"}],"stream":false}'
curl -i http://localhost:11435/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"Hello"}],"stream":false}'
```

The model list should contain `chat`. Look for `message.content` in the Ollama
reply and `choices[0].message.content` in the OpenAI reply. Check both request IDs
on http://localhost:11435/. A successful model list does not guarantee generation.

## Configure model behavior

- `router: false` disables llama.cpp router status checks and unload requests.
  The server controls which model stays loaded.
- `think: false` defaults chat requests to `chat_template_kwargs.enable_thinking: false`.
  Clients can override it. Omit this option if the server does not accept template arguments.
- For an Ollama `format` schema, the gateway sends an OpenAI JSON schema named
  `response`. The upstream must support structured output.

See [model routes](../configuration.md#model-routes) to add another backend.
