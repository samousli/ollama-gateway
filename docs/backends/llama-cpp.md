# Run llama.cpp in router mode

The [Compose template](../../docker-compose.template.yml) starts the gateway and an NVIDIA
`llama-server` container. You need Docker Compose, the NVIDIA Container Toolkit, and a GGUF
that fits your hardware. The gateway image itself does not need GPU access.

## Start with one model

1. From the repository root, create `models/` and put one chat GGUF in it. For the
   example below, name it `qwen3-30b-a3b.gguf`. If you use another filename, change the ID
   after `=` in `LLAMA_ROUTES` to match the filename without `.gguf`.
2. Save this minimal preset as `models/preset.ini`:

   ```ini
   [*]
   parallel = 1
   jinja = 1
   ```

3. The template publishes port 11435 on all host interfaces. For local access only,
   change the port mapping to `127.0.0.1:11435:11435` in your copy of the template.
   See [network access](../privacy.md) before sharing it with other machines.
4. Start both services and list the model aliases:

   ```sh
   docker compose -f docker-compose.template.yml up -d
   curl -fsS http://localhost:11435/v1/models
   ```

5. Look for `qwen3:30b` in the list. Send a request to load the model:

   ```sh
   curl -i http://localhost:11435/api/chat \
     -H 'Content-Type: application/json' \
     -d '{"model":"qwen3:30b","messages":[{"role":"user","content":"Hello"}],"stream":false}'
   ```

Open http://localhost:11435/ to watch the queue while the first request loads the weights.
The model list alone does not test generation.

## Choose a server build

The llama.cpp project publishes images at `ghcr.io/ggml-org/llama.cpp`. The
`server-*` tags contain only `llama-server`. Pick the one for your hardware: `server-cuda`,
`server-rocm`, `server-vulkan`, `server-intel`, or plain `server` for CPU. Then pin a build number,
because flags and endpoints do change between builds. The gateway was tested against b13119.

## Load one model at a time

Started with `--models-dir`, one `llama-server` serves every GGUF in that folder,
loads a model on its first request, and with `--models-max 1` unloads the previous one to make room.
That's the behaviour Ollama users expect. `GET /models` on the router shows each model's state and
the exact flags it was started with, which is handy when a setting doesn't seem to take.

A model doesn't have to be a single file in that folder. A subfolder counts as one model, which is
how a vision model travels with its projector (`glm-ocr/GLM-OCR-Q8_0.gguf` plus
`glm-ocr/mmproj-GLM-OCR-Q8_0.gguf` becomes the model `glm-ocr`). A preset section can also name a
file anywhere with `model =`, which is handy for split GGUFs and for files you'd rather not copy.
Mount those folders into the container too.

## Tune a preset for an 8 GB card

`preset.ini` holds the flags, either for every model (`[*]`) or for one. A section
name is the model id: the GGUF's file name without `.gguf`, or the folder name. That's also the id
you put in `LLAMA_ROUTES`. Any `llama-server` flag works, written without the leading dashes, and a
model's own section overrides `[*]`.

Here is a real one, from a single 8 GB card serving five models one at a time, with the host paths
taken out. It's tuned for that card, so treat the numbers as a shape to copy, not values:

```ini
[*]
ctx-size = 24576
n-gpu-layers = 99
jinja = 1
reasoning-budget = 0

; 35B MoE with ~3B active: most experts in RAM, a GPU cache for the hot ones,
; and the model's own MTP head for speculative decoding
[qwen36-35b]
n-cpu-moe = 33
moe-cache-mib = 1024
moe-cache-cpu-share = 0.95
spec-type = draft-mtp
spec-draft-n-max = 1
spec-draft-p-min = 0.0
parallel = 1
ctx-size = 32768

; vision model: a folder holding the GGUF and its mmproj; jinja off for this one
[glm-ocr]
jinja = 0

[occamy-1.0]
n-cpu-moe = 33
moe-cache-mib = 1024
moe-cache-cpu-share = 0.95

; split GGUF outside the models folder: point at the first shard.
; A 64k context costs VRAM, paid for with more expert layers in RAM.
[qwen4-35b]
model = /extra/qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf
spec-type = draft-mtp
spec-draft-n-max = 1
spec-draft-p-min = 0.0
n-cpu-moe = 38
moe-cache-mib = 1024
moe-cache-cpu-share = 0.95
parallel = 1
ctx-size = 65536
lazy-mode = off
override-tensor = per_layer_token_embd=CPU
cache-ram = 6144

; small enough to let llama.cpp work out the GPU split itself
[minicpm5]
model = /extra/minicpm5/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
n-gpu-layers = auto
parallel = 1
ctx-size = 32768
```

with routes to match:

```
LLAMA_ROUTES=qwen3.6:35b=qwen36-35b,qwen4:35b=qwen4-35b,glm-ocr=glm-ocr,occamy=occamy-1.0,minicpm5=minicpm5
```

and the extra folder mounted read-only into the llama container (`- ./extra:/extra:ro`).

What the flags are for:

| flag | what it's for |
|---|---|
| `ctx-size` | Context per request. It costs VRAM, so set what your apps actually send, not the model's maximum. Ollama's `num_ctx` can't change it per request; the gateway drops that option. |
| `n-gpu-layers` | `99` means everything on the GPU. `auto` lets llama.cpp fit what it can, which is fine for models that nearly fit anyway. |
| `n-cpu-moe` | For mixture-of-experts models: keeps the expert weights of the first N layers in system RAM. This is what lets a large MoE model run on a card far smaller than the model. Raise it until the model loads with some VRAM to spare, then stop. |
| `moe-cache-mib` | A GPU cache, in MiB, for the experts `n-cpu-moe` put in RAM. Only a few experts are busy at any moment, so a modest cache serves most of them from VRAM. Measure decode speed with and without the cache on your card. |
| `moe-cache-cpu-share` | Once that cache is full, the share of misses the CPU computes itself instead of copying the expert to the GPU. |
| `spec-type = draft-mtp` | Speculative decoding with the model's own multi-token-prediction head, for models that ship one. No separate draft model. `spec-draft-n-max = 1` drafts one token at a time; measure before raising it. |
| `parallel` | Server slots. The gateway runs one job at a time, so `1` gives that one job the whole context instead of splitting it between slots. |
| `cache-ram` | MiB of system RAM for llama.cpp's prompt cache. A bigger cache keeps more past prompts around for apps that come back to the same conversation. |
| `override-tensor` | Pins tensors matching a pattern to a device. `per_layer_token_embd=CPU` keeps per-layer embeddings out of VRAM: they are large, and each token reads only one row of them. |
| `lazy-mode` | `off` keeps those per-layer embeddings resident in RAM instead of reading them from disk on demand. |
| `jinja` | Use the chat template embedded in the GGUF. Needed for tool calls and most recent models. |
| `reasoning-budget` | `0` turns off thinking by default, for models that support it. |
| `cache-reuse` | Lets llama.cpp reuse cached prompt chunks even when the start of the prompt changed. Worth trying if your app sends long prompts that share most of their text. |

Flag names move between builds (several speculative-decoding flags were renamed recently), so check
`llama-server --help` in the image you pinned.

**How to tell whether a change helped.** That's what the run data is for. After a day of traffic,
the status page shows prompt and generation speed per model, the share of prompt tokens served from
cache, and how many jobs had to wait for a cold load. With `n-cpu-moe`, expect generation speed to
hold up well and prompt processing to suffer, since the CPU now does part of that work. If your app
sends long prompts and short answers, prompt speed is the number to watch.

**Already have models in Ollama?** Ollama stores them as plain GGUF files under `blobs/`, named by
hash. `ollama show --modelfile <name>` prints which blob a model uses. You can symlink that blob into
the models folder under a readable name instead of downloading it again. Mount the blob store into
the llama container as well, or the link will point at nothing.

## Route embeddings separately

Run a second `llama-server` with `--embedding` and the embedding model. Set
`EMBED_UPSTREAM` and `EMBED_ROUTES` on the gateway. With both settings in place, embedding requests bypass the chat queue.
The embedding server can still compete for VRAM if it runs on the same GPU.

```sh
EMBED_UPSTREAM=http://embeddings:8080
EMBED_ROUTES=embed=text-embedding
```

Use the alias `embed` with `/api/embed`, `/api/embeddings`, or `/v1/embeddings`.
The embedding server must be reachable over HTTP from the gateway.
See [configuration](../configuration.md) for all settings.
