#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Single-GPU queue in front of Ollama, with an optional llama.cpp backend. Stdlib only.

Speaks the Ollama API on the front, so clients only change their base URL.
- Models listed in LLAMA_ROUTES are served by a llama.cpp server over its OpenAI API instead of
  Ollama; the request and response are translated here so clients keep speaking Ollama.
- GPU endpoints (chat/generate/embed/v1) run one at a time.
- Order: interactive before batch; within a priority, same model as the last job first
  (fewer model swaps); a batch job waiting > BATCH_MAX_WAIT is treated as interactive.
- Priority: the X-Priority header (interactive|batch), else the first PRIORITY_RULES match, else interactive.
- If upstream fails (5xx / connection error) before any byte reached the client, wait
  for Ollama to answer /api/version again, then retry (RETRIES times).
- Everything else (tags, ps, show, version, pull...) is passed through unqueued.
- llama.cpp's own timings (prompt evaluated vs cached, generation) land in the run db; a job whose
  model the router has not loaded is a cold start, shown as "loading model" in the queue.
- GET /metrics is Prometheus text. GET / is the status page, GET /_status.json its data, GET /_queue the queue state.
"""
import math, statistics
import collections, datetime, hmac, http.client, secrets, ipaddress, json, os, select, socket, sqlite3, threading, time, itertools
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

UP = urlparse(os.environ.get("UPSTREAM", ""))              # Ollama; empty = no Ollama in the path
LLAMA = urlparse(os.environ.get("LLAMA_UPSTREAM", ""))      # llama.cpp server, OpenAI API; empty = disabled
EMBED = urlparse(os.environ.get("EMBED_UPSTREAM", ""))         # a llama.cpp server in embedding mode
EMBED_ROUTES = dict(x.split("=", 1) for x in os.environ.get("EMBED_ROUTES", "").split(",") if "=" in x)


class Backend:
    """An OpenAI-compatible server behind some routes. router=True is llama.cpp's model router (status, unload);
    router=False is a single-model server (Strata) with no model switching. key adds a bearer token to every call;
    think_default=False sends enable_thinking: false on chat requests that do not say."""
    def __init__(self, url, key=None, router=True, think_default=None):
        self.url, self.key, self.router, self.think_default = urlparse(url), key, router, think_default
        if url and (self.url.scheme not in ("http", "https") or not self.url.hostname or self.url.username is not None):
            raise ValueError("use an HTTP(S) backend URL without credentials")
        self.hostname = self.url.hostname
        self.port = self.url.port or (443 if self.url.scheme == "https" else 80)

    def conn(self, timeout):
        cls = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        c = cls(self.hostname, self.port, timeout=timeout)
        if self.key:
            plain = c.request
            c.request = lambda m, p, b=None, h=None, **kw: plain(m, p, b, {**{k: v for k, v in (h or {}).items() if k.lower() != "authorization"},
                                                               "Authorization": "Bearer " + self.key}, **kw)
        return c

    def request(self, method, path, body, headers, timeout):
        c = self.conn(timeout)
        c.request(method, path, body, headers)
        return c, c.getresponse()


def load_backends():
    """'llama' is LLAMA_UPSTREAM. LLAMA_BACKENDS adds named ones as JSON, e.g.
    {"strata": {"url": "http://strata:8080", "key_file": "/run/secrets/strata_key", "router": false, "think": false}};
    key_env names an environment variable instead of a file. Keys are read once, at start."""
    out = {"llama": Backend(os.environ.get("LLAMA_UPSTREAM", ""))}
    for name, c in json.loads(os.environ.get("LLAMA_BACKENDS") or "{}").items():
        key = c.get("key") or (os.environ[c["key_env"]] if c.get("key_env") else None)
        if c.get("key_file"):
            key = open(c["key_file"]).read()
        key = (key or "").strip()
        if "\n" in key or "\r" in key or any(ord(ch) > 255 for ch in key):   # http.client would refuse it later, with the key in its error
            raise SystemExit(f"LLAMA_BACKENDS: the key of {name!r} must be one line of Latin-1 text")
        out[name] = Backend(c["url"], key or None, c.get("router", True), c.get("think"))
    return out


BACKENDS = load_backends()
LLAMA = BACKENDS["llama"].url
# Ollama model name -> backend model id; "name=id@backend" picks a LLAMA_BACKENDS entry, else "llama".
# The Ollama names stay authoritative for clients.
ROUTES, ROUTE_BACKEND = {}, {}
for _x in os.environ.get("LLAMA_ROUTES", "").split(","):
    if "=" in _x:
        _name, _target = _x.split("=", 1)
        ROUTES[_name], _, _b = _target.partition("@")
        ROUTE_BACKEND[_name] = BACKENDS[_b or "llama"]
PORT = int(os.environ.get("PORT", "11435"))
# What /api/version reports. Clients use it to decide whether the server is "Ollama enough"; the API
# here is the subset they actually call, so a mid-2025 Ollama version is the honest claim.
OLLAMA_COMPAT = os.environ.get("OLLAMA_COMPAT", "0.12.0")
RETRIES = int(os.environ.get("RETRIES", "2"))
RECOVER_WAIT = int(os.environ.get("RECOVER_WAIT", "180"))
BATCH_MAX_WAIT = int(os.environ.get("BATCH_MAX_WAIT", "600"))
JOB_TIMEOUT = int(os.environ.get("JOB_TIMEOUT", "900"))
QUEUE_TIMEOUT = int(os.environ.get("QUEUE_TIMEOUT", "3600"))
AFFINITY_MAX_WAIT = int(os.environ.get("AFFINITY_MAX_WAIT", "120"))   # after this wait a job outranks same-model affinity
LOAD_POLL = float(os.environ.get("LOAD_POLL", "5"))   # seconds between asks while llama.cpp says "Loading model"
RUN_DB = os.environ.get("RUN_DB", "")                     # sqlite file for run data; empty = disabled
RUN_PROMPTS = os.environ.get("RUN_PROMPTS", "0") == "1"    # keep prompt and response text next to each row
RUN_PROMPT_MAX = int(os.environ.get("RUN_PROMPT_MAX", "32768"))   # characters kept per field
RUN_KEEP_DAYS = int(os.environ.get("RUN_KEEP_DAYS", "90"))
LOG_STDOUT = os.environ.get("LOG_STDOUT", "1") != "0"     # one JSON line per job and event, for `docker logs`


def parse_rules(spec):
    """PRIORITY_RULES -> ((kind, matcher, prio), ...). A bad rule stops startup instead of being ignored."""
    rules = []
    for item in (x.strip() for x in spec.split(",") if x.strip()):
        left, _, prio = item.rpartition("=")                   # model names contain ':', so the prio is what follows the last '='
        kind, _, want = left.partition(":")
        try:
            if kind not in ("ip", "ua", "model") or not want or prio not in ("batch", "interactive"):
                raise ValueError("expected ip:<addr|CIDR>, ua:<text> or model:<name>, then =batch or =interactive")
            want = ipaddress.ip_network(want, strict=False) if kind == "ip" else want.lower() if kind == "ua" else want
        except ValueError as e:
            raise SystemExit(f"PRIORITY_RULES: bad rule {item!r}: {e}")
        rules.append((kind, want, prio))
    return tuple(rules)


PRIORITY_RULES = parse_rules(os.environ.get("PRIORITY_RULES", ""))
API_KEY = os.environ.get("API_KEY", "")                   # empty = no auth
# Only these read-only monitoring URLs bypass client authentication.
PERFORMANCE_PATHS = {f"/_performance.json?hours={h}": h for h in (1, 6, 24, 168)}
PERFORMANCE_PATHS["/_performance.json"] = 24
OPEN_PATHS = ("/", "/_status", "/_status.json", "/_diagnostics.json", "/_queue", "/metrics", "/_ui")
# Only inference endpoints take the GPU lane. /v1/models and everything else pass straight through.
EMBED_PATHS = ("/api/embed", "/api/embeddings", "/v1/embeddings")
GPU = ("/api/chat", "/api/generate", "/api/embed", "/api/embeddings",
       "/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/responses")

# ---------- run data ----------
# One row per GPU job that reached an upstream: what ran, for how long, and what came back. sqlite
# because it needs no server and the volume is already mounted; DuckDB would only pay off for
# columnar scans over far more rows than this box produces.
_db = None
DB_LOCK = threading.Lock()
# tokens_in counts the whole prompt; cache_n of it came from llama.cpp's prompt cache, the rest was evaluated
# in prompt_ms. cold = the router did not have the model loaded when the job started.
COLS = ("ts", "model", "backend", "path", "prio", "wait_s", "run_s", "status", "result",
        "retries", "tokens_in", "tokens_out", "gen_tps", "prompt_tps", "note",
        "cache_n", "prompt_ms", "gen_ms", "cold")
COL_TYPES = {"note": "TEXT", "cache_n": "INTEGER", "prompt_ms": "REAL", "gen_ms": "REAL", "cold": "INTEGER"}


TRACE_TYPES = {"request_id": "TEXT", "repeat_of": "TEXT", "repeat_ms": "INTEGER", "stream": "INTEGER",
               "attempts": "INTEGER", "connect_ms": "INTEGER", "headers_ms": "INTEGER", "output_ms": "INTEGER", "ttft_ms": "INTEGER",
               "total_ms": "INTEGER", "client_status": "INTEGER", "failure": "TEXT"}
COL_TYPES.update(TRACE_TYPES)
COLS += tuple(TRACE_TYPES)


def run_db():
    global _db
    if not RUN_DB:
        return None
    with DB_LOCK:
        if _db is None:
            try:
                _db = sqlite3.connect(RUN_DB, check_same_thread=False)
                _db.execute("PRAGMA journal_mode=WAL")
                _db.execute("""CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, ts REAL, model TEXT,
                               backend TEXT, path TEXT, prio TEXT, wait_s REAL, run_s REAL, status INTEGER,
                               result TEXT, retries INTEGER, tokens_in INTEGER, tokens_out INTEGER,
                               gen_tps REAL, prompt_tps REAL, note TEXT)""")
                have = {r[1] for r in _db.execute("PRAGMA table_info(runs)")}
                for col, typ in COL_TYPES.items():         # files written before these columns existed
                    if col not in have:
                        _db.execute(f"ALTER TABLE runs ADD COLUMN {col} {typ}")
                _db.execute("CREATE INDEX IF NOT EXISTS runs_ts ON runs(ts)")
                # Prompt and response text live beside the row, not in it: most queries only want the numbers.
                _db.execute("""CREATE TABLE IF NOT EXISTS calls (run_id INTEGER PRIMARY KEY, prompt TEXT,
                               response TEXT, meta TEXT)""")
                _db.execute("""CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, ts REAL, kind TEXT,
                               detail TEXT)""")
                _db.execute("CREATE INDEX IF NOT EXISTS events_ts ON events(ts)")
                _db.commit()
            except Exception:
                _db = None
        return _db


def log_line(kind, d):
    """The same facts as the run DB, minus prompt text, as one JSON line on stdout."""
    if LOG_STDOUT:
        try:
            print(json.dumps({"kind": kind, **d}, default=str), flush=True)
        except Exception:
            pass


# ---------- metrics ----------
# Prometheus state, fed by record() and rendered by GET /metrics. Counters are keyed (name, label tuple);
# histograms by (name, model) -> [per-bucket counts incl. +Inf, sum].
BUCKETS = (0.1, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600)
METRICS_LOCK = threading.Lock()
counters = collections.defaultdict(float)
histograms = {}
MODEL_LABELS = set()
MAX_MODEL_LABELS = 64          # the model name is client-controlled; unbounded labels would grow memory and the scrape


def observe(row):
    with METRICS_LOCK:
        m = str(row.get("model") or "?")
        if m not in MODEL_LABELS:
            m = m if len(MODEL_LABELS) < MAX_MODEL_LABELS else "other"
            MODEL_LABELS.add(m)
        counters["gateway_jobs_total", (m, row.get("backend") or "?", row.get("result") or "?")] += 1
        for direction, col in (("in", "tokens_in"), ("out", "tokens_out")):
            if row.get(col):
                counters["gateway_tokens_total", (m, direction)] += row[col]
        if row.get("cold"):
            counters["gateway_cold_starts_total", (m,)] += 1
        for name, col in (("gateway_wait_seconds", "wait_s"), ("gateway_run_seconds", "run_s")):
            v = row.get(col)
            if v is not None:
                h = histograms.setdefault((name, m), [[0] * (len(BUCKETS) + 1), 0.0])
                h[0][next((i for i, b in enumerate(BUCKETS) if v <= b), len(BUCKETS))] += 1
                h[1] += v


def _num(v):
    """Exact sample value: ints as ints (":g" would round 1234567 to 1.23457e+06), floats by repr."""
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def _labels(**kv):
    return "{" + ",".join('%s="%s"' % (k, str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n"))
                          for k, v in kv.items()) + "}"


def metrics_text():
    """Prometheus text exposition format 0.0.4."""
    out = []
    with METRICS_LOCK:
        for name, label_names, help_ in (
                ("gateway_jobs_total", ("model", "backend", "result"), "Finished GPU jobs."),
                ("gateway_tokens_total", ("model", "direction"), "Prompt (in) and generated (out) tokens."),
                ("gateway_cold_starts_total", ("model",), "Jobs that began with the model not loaded.")):
            out += [f"# HELP {name} {help_}", f"# TYPE {name} counter"]
            out += [f"{name}{_labels(**dict(zip(label_names, k)))} {_num(v)}"
                    for (n, k), v in sorted(counters.items()) if n == name]
        for name, help_ in (("gateway_wait_seconds", "Time a job waited in the queue."),
                            ("gateway_run_seconds", "Time a job held the GPU lane.")):
            out += [f"# HELP {name} {help_}", f"# TYPE {name} histogram"]
            for (n, m), (counts, total) in sorted(histograms.items()):
                if n != name:
                    continue
                cum = 0
                for le, c in zip([*map(str, BUCKETS), "+Inf"], counts):
                    cum += c
                    out.append(f"{name}_bucket{_labels(model=m, le=le)} {cum}")
                out += [f"{name}_sum{_labels(model=m)} {_num(total)}", f"{name}_count{_labels(model=m)} {cum}"]
    with cv:
        gauges = (("gateway_queue_waiting", "Jobs waiting for the lane.", len(waiting)),
                  ("gateway_running", "1 while a job holds the lane.", int(running is not None)),
                  ("gateway_uptime_seconds", "Seconds since the gateway started.", round(time.time() - STARTED, 1)))
    for name, help_, v in gauges:
        out += [f"# HELP {name} {help_}", f"# TYPE {name} gauge", f"{name} {_num(v)}"]
    return "\n".join(out) + "\n"


def record(row):
    """Never raises: logging must not fail a request."""
    if not RUN_PROMPTS and row.get("note"):
        row["note"] = row.get("failure") or "diagnostic"
    log_line("run", {c: row.get(c) for c in COLS if c != "note"})
    try:
        observe(row)
    except Exception:
        pass
    db = run_db()
    if db is None:
        return
    try:
        with DB_LOCK:
            cur = db.execute(f"INSERT INTO runs ({','.join(COLS)}) VALUES ({','.join(':' + c for c in COLS)})",
                             {c: row.get(c) for c in COLS})
            if db.total_changes % 500 == 0:
                cut = time.time() - RUN_KEEP_DAYS * 86400
                db.execute("DELETE FROM runs WHERE ts < ?", (cut,))
                db.execute("DELETE FROM calls WHERE run_id NOT IN (SELECT id FROM runs)")
                db.execute("DELETE FROM events WHERE ts < ?", (cut,))
            db.commit()
            return cur.lastrowid
    except Exception:
        pass


def keep_text(s):
    """Truncate to the configured size; keep the head, which is what identifies the call."""
    s = s or ""
    return s if len(s) <= RUN_PROMPT_MAX else s[:RUN_PROMPT_MAX] + f"\n[truncated {len(s) - RUN_PROMPT_MAX} chars]"


def extract_prompt(body):
    """The text a human would call 'the prompt': the messages for a chat call, the prompt for a completion."""
    try:
        d = json.loads(body or b"{}")
        if d.get("messages"):
            return "\n".join(f"{m.get('role', '?')}: {m.get('content') or ''}" for m in d["messages"])
        return str(d.get("prompt") or d.get("input") or "")
    except Exception:                                  # whatever the client sent, it is not ours to fail on
        return ""


def save_call(run_id, prompt, response=None, meta=None):
    db = run_db()
    if db is None or run_id is None or not RUN_PROMPTS:
        return
    try:
        with DB_LOCK:
            db.execute("INSERT OR REPLACE INTO calls (run_id, prompt, response, meta) VALUES (?,?,?,?)",
                       (run_id, keep_text(prompt), keep_text(response),
                        json.dumps(meta)[:4096] if meta else None))
            db.commit()
    except Exception:
        pass


def priority(header, peer, ua, model):
    """An explicit X-Priority always wins; otherwise the first matching rule; otherwise interactive."""
    if header:
        return header.lower()
    try:
        addr = ipaddress.ip_address(peer)
    except ValueError:
        addr = None
    ua = (ua or "").lower()
    for kind, want, prio in PRIORITY_RULES:
        if (kind == "ip" and addr is not None and addr in want) or (kind == "ua" and want in ua) \
                or (kind == "model" and want == model):
            return prio
    return "interactive"


def event(kind, **detail):
    """Session log: what the gateway itself did, as opposed to what it served."""
    detail = {k: v for k, v in detail.items() if k in ("model", "was", "now", "seconds", "retries", "affinity_max_wait")}
    log_line(kind, {"ts": time.time(), **detail})
    db = run_db()
    if db is None:
        return
    try:
        with DB_LOCK:
            db.execute("INSERT INTO events (ts, kind, detail) VALUES (?,?,?)",
                       (time.time(), kind, json.dumps(detail, default=str)[:4096]))
            db.commit()
    except Exception:
        pass


STARTED = time.time()
cv = threading.Condition()
waiting = []          # tickets
running = None
last_model = None
seq = itertools.count()
history = collections.deque(maxlen=50)
stats = {"done": 0, "failed": 0, "retried": 0, "swaps": 0, "aborted": 0}


def client_gone(sock):
    """True if the client closed its end (EOF). A pipelined next request leaves data to read, which is not 'gone'."""
    try:
        if select.select([sock], [], [], 0)[0]:
            return sock.recv(1, socket.MSG_PEEK) == b""
    except OSError:
        return True
    return False


# Only keyed digests live in this process. No payload, digest or matching key reaches the report.
_match_key = secrets.token_bytes(32)
_recent_requests = collections.OrderedDict()


def possible_repeat(path, body, request_id, caller):
    scope = json.dumps([caller, path]).encode()
    mac = hmac.new(_match_key, scope, "sha256")
    mac.update(body)
    digest = mac.digest()
    with cv:
        now = time.monotonic()
        while _recent_requests and now - next(iter(_recent_requests.values()))[0] > 300:
            _recent_requests.popitem(last=False)
        prev = _recent_requests.pop(digest, None)
        _recent_requests[digest] = (now, request_id)
        if len(_recent_requests) > 2048:
            _recent_requests.popitem(last=False)
    return (prev[1], round(1000 * (now - prev[0]))) if prev else (None, None)


class Ticket:
    """One GPU job, from queue entry to its run row. state: waiting -> running, or loading while the backend
    reads the model; m is the job's slice of the run row, filled in as the job learns it."""
    def __init__(self, model, prio, path, body, arrival, caller=None):
        self.model, self.prio, self.path = model, prio, path
        self.t, self.started = arrival
        self.n = next(seq)
        self.stage = "queued"
        self.state = "waiting"
        self.llama = ROUTES.get(model) if routed(model) else None
        self.backend = backend_of(model)
        rid = secrets.token_hex(12)
        self.m = {"request_id": rid, "retries": 0, "attempts": 0}
        if body:
            self.m["repeat_of"], self.m["repeat_ms"] = possible_repeat(path, body, rid, caller)
        self.bad_args = []                                   # raw tool arguments: calls table only, never the public note

    def elapsed(self):
        return round((time.monotonic() - self.started) * 1000)

    def connect(self, conn):
        self.stage = "connecting"
        self.m["attempts"] += 1
        for key in ("failure", "connect_ms", "headers_ms", "status"):
            self.m.pop(key, None)
        conn.connect()
        self.m["connect_ms"] = self.elapsed()
        self.stage = "awaiting headers"

    def headers(self, r):
        self.m.update(headers_ms=self.elapsed(), status=r.status)
        self.stage = "awaiting output"

    def output(self, token=False):
        if "output_ms" not in self.m:
            self.m["output_ms"] = self.elapsed()
            if token and self.path not in EMBED_PATHS:
                self.m["ttft_ms"] = self.m["output_ms"]
            self.stage = "delivering"

    def bad_tool_args(self, bad):
        if bad:
            self.bad_args = bad
            self.m["note"] = "unparsable tool arguments for " + ", ".join(str(n) for n, _ in bad)

    def rank(self):
        # lowest wins: interactive before batch; then jobs that waited past AFFINITY_MAX_WAIT (oldest first) before the
        # rest; among the rest, the loaded model first (fewer swaps), then FIFO.
        age = time.time() - self.t
        batch = self.prio == "batch" and age < BATCH_MAX_WAIT
        aged = age >= AFFINITY_MAX_WAIT
        return (batch, 0 if aged else 1, self.n if aged else 0, 0 if self.model == last_model else 1, self.n)


def acquire(tk, sock):
    """'ok' | 'timeout' | 'gone'. A client that disconnects while queued is dropped before it ever reaches the GPU."""
    global running
    with cv:
        waiting.append(tk)
        deadline = time.time() + QUEUE_TIMEOUT
        while True:
            if running is None and min(waiting, key=Ticket.rank) is tk:
                waiting.remove(tk); running = tk; tk.state = "running"
                return "ok"
            if client_gone(sock):
                waiting.remove(tk); cv.notify_all()
                event("queued_client_gone", model=tk.model)
                return "gone"
            if time.time() > deadline:
                waiting.remove(tk); return "timeout"
            cv.wait(0.5)


def release(tk):
    global running, last_model
    with cv:
        if last_model is not None and tk.model != last_model:
            stats["swaps"] += 1
            event("swap", was=last_model, now=tk.model)
        last_model = tk.model
        running = None
        cv.notify_all()


def upstream(method, path, body, headers, timeout):
    c = http.client.HTTPConnection(UP.hostname, UP.port or 80, timeout=timeout)
    c.request(method, path, body, headers)
    return c, c.getresponse()


def ollama_conn(timeout):
    return http.client.HTTPConnection(UP.hostname, UP.port or 80, timeout=timeout)


def backend_of(model):
    return ROUTE_BACKEND.get(model, BACKENDS["llama"])


def llama_upstream(method, path, body, headers, timeout, backend=None):
    return (backend or BACKENDS["llama"]).request(method, path, body, headers, timeout)


def routed(model):
    return bool(backend_of(model).hostname) and model in ROUTES


def iso_now():
    """RFC 3339 with microseconds: time.strftime has no %f, datetime does."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def generate_as_chat(body):
    """Ollama /api/generate body -> the equivalent /api/chat body, so one translation serves both."""
    msgs = [{"role": "system", "content": body["system"]}] if body.get("system") else []
    out = {k: v for k, v in body.items() if k not in ("prompt", "system", "suffix", "raw", "context")}
    out["messages"] = msgs + [{"role": "user", "content": body.get("prompt") or "",
                               **({"images": body["images"]} if body.get("images") else {})}]
    return out


def wants_stream(path, body):
    """Ollama's /api/* endpoints stream unless told not to; the OpenAI /v1/* ones do the opposite."""
    default = path.startswith("/api/")
    return bool(body.get("stream", default)) if isinstance(body, dict) else False


def _images_as_openai_parts(messages):
    """Ollama carries images as bare base64 strings on the message. llama.cpp's
    OpenAI endpoint only reads image_url content parts, so a vision request
    through this gateway needs the conversion; mtmd sniffs the bytes, so one
    fixed mime type is enough."""
    if not isinstance(messages, list):
        return messages                      # malformed body: let the backend reject it
    out = []
    for m in messages:
        blocks = m.get("images") if isinstance(m, dict) else None
        if not isinstance(blocks, list) or not blocks or not all(isinstance(b, str) for b in blocks):
            out.append(m)
            continue
        m = {k: v for k, v in m.items() if k != "images"}
        parts = [{"type": "image_url",
                  "image_url": {"url": "data:image/png;base64," + b}} for b in blocks]
        parts.append({"type": "text", "text": m.get("content") or ""})
        m["content"] = parts
        out.append(m)
    return out


def _tool_turns_as_openai(messages):
    """Ollama tool turns carry no ids: an assistant's tool_calls have object arguments and a tool result
    names its tool at most. OpenAI wants string arguments and every result tied to a call id, so ids are
    made up (call_<message>_<call>) and each result answers the earliest open call, by tool_name if given."""
    if not isinstance(messages, list):
        return messages
    out, open_calls = [], []                             # open_calls: (id, name) not yet answered
    for i, m in enumerate(messages):
        if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            calls = []
            for j, c in enumerate(m["tool_calls"]):
                c = c if isinstance(c, dict) else {}
                fn = c.get("function") or {}
                args = fn.get("arguments", {})
                calls.append({"id": c.get("id") or f"call_{i}_{j}", "type": "function",
                              "function": {"name": fn.get("name"),
                                           "arguments": args if isinstance(args, str) else json.dumps(args)}})
                open_calls.append((calls[-1]["id"], fn.get("name")))
            m = {**m, "tool_calls": calls}
        elif isinstance(m, dict) and m.get("role") == "tool":
            want, name = m.get("tool_call_id"), m.get("tool_name")
            hit = (next((c for c in open_calls if c[0] == want), None) if want else
                   next((c for c in open_calls if c[1] == name), None) if name else None)
            hit = hit or (None if want else open_calls[0] if open_calls else None)
            m = {k: v for k, v in m.items() if k != "tool_name"}
            if hit:
                open_calls.remove(hit)
                m["tool_call_id"] = hit[0]
        out.append(m)
    return out


def ollama_tool_calls(calls):
    """OpenAI tool_calls -> Ollama's, whose arguments are an object. Returns (calls, bad), bad being
    (name, raw text) for each call whose arguments did not parse; those become {} so the client still gets a
    valid Ollama shape. The raw text is model output, so callers keep it out of the public note."""
    out, bad = [], []
    for c in calls or []:
        fn = c.get("function") or {}
        raw = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            args = None
        if not isinstance(args, dict):
            bad.append((fn.get("name"), str(raw)[:200]))
            args = {}
        out.append({"function": {"name": fn.get("name"), "arguments": args}})
    return out, bad


def is_load_call(kind, req):
    """Ollama's load/unload call: no prompt or messages, so nothing is generated."""
    return not (req.get("prompt") if kind == "generate" else req.get("messages"))


def unload_requested(req):
    return req.get("keep_alive") in (0, "0", "0s", "0m", "0h")


def llama_unload(llama_id, backend=None):
    """Ask the router to drop a model, as Ollama does for keep_alive 0. Returns a note on failure, else None.
    A single-model backend has nothing to unload."""
    if backend and not backend.router:
        return None
    try:
        c, r = llama_upstream("POST", "/models/unload", json.dumps({"model": llama_id}).encode(),
                              {"Content-Type": "application/json"}, 30, backend)
        raw = r.read(); c.close()
        return None if r.status == 200 else f"unload failed: {upstream_error(r.status, raw)}"
    except Exception as e:
        return f"unload failed: {e}"


def default_thinking(kw, backend):
    """Backends with think_default False run without thinking unless the request says (llama.cpp --reasoning-budget 0)."""
    if backend and backend.think_default is False:
        kw.setdefault("enable_thinking", False)
    return kw


def to_openai(body, stream):
    """Ollama /api/chat body -> llama.cpp /v1/chat/completions body."""
    o = body.get("options") or {}
    out = {"model": ROUTES[body.get("model")],
           "messages": _tool_turns_as_openai(_images_as_openai_parts(body.get("messages") or [])),
           "stream": stream}
    for k in ("tools", "tool_choice"):
        if body.get(k):
            out[k] = body[k]
    for src, dst in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"),
                     ("min_p", "min_p"), ("seed", "seed"), ("num_predict", "max_tokens"),
                     ("stop", "stop"), ("repeat_penalty", "repeat_penalty"), ("presence_penalty", "presence_penalty"),
                     ("frequency_penalty", "frequency_penalty")):
        if src in o:
            out[dst] = o[src]
    fmt = body.get("format")
    if isinstance(fmt, dict):
        out["response_format"] = {"type": "json_schema", "json_schema": {"name": "response", "schema": fmt}}
    elif fmt == "json":
        out["response_format"] = {"type": "json_object"}
    kw = dict(body.get("chat_template_kwargs") or {})
    think = body.get("think")
    if think is not None:                     # true or a level ("low"/"medium"/"high") turns it on
        kw["enable_thinking"] = think is not False
    default_thinking(kw, backend_of(body.get("model")))
    if kw:
        out["chat_template_kwargs"] = kw
    return out


def read_llama_chat(r):
    """Read one llama.cpp completion. Returns (body, is_empty, note); an empty body with no tokens is
    reported rather than passed on, because a client cannot tell it apart from a valid empty answer."""
    raw = r.read() or b"{}"
    try:
        d = json.loads(raw)
    except Exception:
        return {}, True, f"unparsable body: {raw[:200]!r}"
    ch = (d.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    if not (msg.get("content") or "").strip() and not msg.get("tool_calls"):
        return d, True, f"finish={ch.get('finish_reason')} usage={d.get('usage')} timings={d.get('timings')}"
    return d, False, None


def upstream_error(status, raw):
    """'upstream 400: <message>' from an error body, using the server's own message when it sent JSON."""
    try:
        e = json.loads(raw).get("error")
        msg = e.get("message") if isinstance(e, dict) else e
    except Exception:
        msg = None
    return f"upstream {status}: {msg or raw[:300].decode('utf-8', 'replace')}"


def measured(v):
    return type(v) in (float, int) and 0 < v < 1e18


def timing_fields(d):
    """Keep usage counts separate from the work timed by the engine."""
    def count(v):
        return v if type(v) is int and 0 <= v < 2**63 else None

    def rate(reported, n, ms):
        if measured(reported):
            return round(reported, 2)
        if n and measured(ms):
            speed = n * 1000 / ms
            if measured(speed):
                return round(speed, 2)
        return None

    def mapping(v):
        return v if isinstance(v, dict) else {}

    t, u = mapping(d.get("timings")), mapping(d.get("usage"))
    details = mapping(u.get("prompt_tokens_details") or u.get("input_tokens_details"))
    cn = count(t.get("cache_n", details.get("cached_tokens")))
    pn = count(t.get("prompt_n"))
    inp = count(u.get("prompt_tokens", u.get("input_tokens", d.get("prompt_eval_count"))))
    out = count(u.get("completion_tokens", u.get("output_tokens", d.get("eval_count", t.get("predicted_n")))))
    if inp is None and pn is not None:
        inp = count(pn + (cn or 0))
    if pn is None and inp is not None:
        pn = count(inp - (cn or 0))
    pm, gm = t.get("prompt_ms"), t.get("predicted_ms")
    if measured(d.get("prompt_eval_duration")):
        pm = d["prompt_eval_duration"] / 1e6
    if measured(d.get("eval_duration")):
        gm = d["eval_duration"] / 1e6
    return {"tokens_in": inp, "tokens_out": out, "cache_n": cn,
            "prompt_ms": pm if measured(pm) else None, "gen_ms": gm if measured(gm) else None,
            "prompt_tps": rate(t.get("prompt_per_second"), pn, pm),
            "gen_tps": rate(t.get("predicted_per_second"), count(t.get("predicted_n", out)), gm)}


def collect_timings(meta, packet):
    # A final usage-only SSE event must not erase the preceding engine timings.
    if packet.get("type") == "response.completed" and isinstance(packet.get("response"), dict):
        packet = packet["response"]
    for key in ("usage", "timings"):
        if isinstance(packet.get(key), dict) and packet[key]:
            meta[key] = packet[key]


def observe_json(tk, raw, ndjson):
    """Inspect a copy of a passthrough packet. Never use buffered bytes as a token timestamp."""
    try:
        packet = json.loads(raw)
    except (ValueError, RecursionError):
        return
    if not isinstance(packet, dict):
        return
    if ndjson:
        msg = packet.get("message")
        if packet.get("response") or packet.get("thinking") or (
                isinstance(msg, dict) and any(msg.get(k) for k in ("content", "thinking", "tool_calls"))):
            tk.output(token=True)
        if packet.get("error"):
            tk.m["failure"] = "stream_error"
        if not packet.get("done"):
            return
    tk.m.update(timing_fields(packet))


def ollama_reply(kind, model, text, done, f=None, finish=None, wall=None, thinking=None, tool_calls=None):
    """One Ollama-shaped message: a /api/chat or /api/generate chunk, or the final one with the counters.
    Generate has no tool calls, and its thinking sits at the top level."""
    out = {"model": model, "created_at": iso_now(), "done": done}
    if kind == "chat":
        out["message"] = {"role": "assistant", "content": text}
        if thinking:
            out["message"]["thinking"] = thinking
        if tool_calls:
            out["message"]["tool_calls"] = tool_calls
    else:
        out["response"] = text
        if thinking:
            out["thinking"] = thinking
    if done:
        f = f or {}
        out["done_reason"] = "stop" if finish in (None, "tool_calls") else finish   # Ollama says stop after tool calls
        out["eval_count"] = f.get("tokens_out") or 0
        out["prompt_eval_count"] = f.get("tokens_in") or 0
        if wall is not None:
            out["total_duration"] = int(wall * 1e9)
        if f.get("prompt_ms"):
            out["prompt_eval_duration"] = int(f["prompt_ms"] * 1e6)
        if f.get("gen_ms"):
            out["eval_duration"] = int(f["gen_ms"] * 1e6)
    return out


def router_models():
    """The router's model list, or [] when it cannot be asked. One fetch, shared by everything below."""
    out = []
    for b in BACKENDS.values():
        if b.hostname:
            try:
                out += backend_models(b)
            except Exception:
                pass
    return out


def get_json(c, path, seconds):
    """GET path on a fresh connection and parse the reply. A socket timeout covers one read only, so a timer
    also closes the socket when the whole exchange takes longer than seconds. A reply cut off that way is an
    error, because it can look like a complete empty one."""
    timer, late = None, threading.Event()
    def cut(sock):
        late.set()
        sock.shutdown(socket.SHUT_RDWR)
    try:
        c.connect()
        timer = threading.Timer(seconds, cut, (c.sock,))
        timer.daemon = True
        timer.start()
        c.request("GET", path)
        r = c.getresponse()
        if r.status != 200:
            raise ValueError(f"{path} answered HTTP {r.status}")
        raw = r.read()
        if late.is_set():
            raise TimeoutError(f"{path} took longer than {seconds} s")
        return json.loads(raw or b"{}")
    finally:
        if timer:
            timer.cancel()
        c.close()


def ollama_models(d):
    """The models of an Ollama /api/tags or /api/ps reply. An entry without a text name is dropped."""
    data = d.get("models") if isinstance(d, dict) else None
    models = [m for m in data if isinstance(m, dict) and isinstance(m.get("name"), str)] if isinstance(data, list) else []
    for m in models:
        if not isinstance(m.get("model", ""), str):
            m["model"] = m["name"]
        vram = m.get("size_vram", 0)
        if not (isinstance(vram, (int, float)) and 0 <= vram < 1 << 60):    # also false for NaN
            m["size_vram"] = 0
        if not isinstance(m.get("details", {}), dict):
            m["details"] = {}
    return models


def listed_models(d):
    """The models of a /v1/models reply. llama.cpp's router sends each status as an object; a plain string gets that shape too.
    An entry that is not an object with a text id is dropped, and a status of any other type counts as none."""
    data = d.get("data") if isinstance(d, dict) else None
    models = [m for m in data if isinstance(m, dict) and isinstance(m.get("id"), str)] if isinstance(data, list) else []
    for m in models:
        status = m.get("status")
        if isinstance(status, str):
            m["status"] = {"value": status}
        elif not isinstance(status, dict):
            m.pop("status", None)
    return models


def backend_models(b):
    """One backend's /v1/models list. A single-model server has no status, so a model it lists is loaded."""
    models = listed_models(get_json(b.conn(10), "/v1/models", 10))
    if not b.router:
        for m in models:
            m.setdefault("status", {"value": "loaded"})
    return models


def llama_status(llama_id, backend):
    """The backend's view of one model ('loaded', 'loading', 'unloaded', ...), or None if it does not say.
    Runs while a job holds the GPU lane, so it asks only the backend that serves the job."""
    try:
        m = next((m for m in backend_models(backend) if m.get("id") == llama_id), None)
    except Exception:
        return None
    return ((m or {}).get("status") or {}).get("value")


def wait_alive():
    end = time.time() + RECOVER_WAIT
    while time.time() < end:
        try:
            c, r = upstream("GET", "/api/version", None, {}, 5)
            ok = r.status == 200; r.read(); c.close()
            if ok:
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


# ---------- status page ----------
# The dashboard reads live status and windowed performance independently.
STATUS_HTML = """<!doctype html><html lang="en"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>ollama gateway</title>
<style>
:root{color-scheme:light dark;--bg:#fff;--fg:#1a1a1a;--mut:#696969;--line:#e3e3e3;--ok:#00754e;--bad:#c33;--warn:#94600c}
@media(prefers-color-scheme:dark){:root{--bg:#111;--fg:#e8e8e8;--mut:#999;--line:#2a2a2a;--ok:#4c9;--bad:#f77;--warn:#db4}}
body{font:14px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--fg);margin:0 auto;max-width:1100px;padding:24px;
 font-variant-numeric:tabular-nums}
h1,h2,h3{margin:0}
h1{font-size:17px;line-height:1.25}
h2{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mut);margin-inline-end:auto}
h2 small{font-weight:400;text-transform:none}
h3{font-size:13px}
header{display:grid;grid-template-columns:auto 1fr auto;align-items:baseline;gap:3px 14px;margin-bottom:22px}
.filter{display:flex;align-items:center;gap:10px;justify-self:end;align-self:center}
.filter button[aria-pressed=true]{text-decoration:underline;font-weight:600}
@media(max-width:650px){header{grid-template-columns:1fr auto}.filter{grid-column:1/-1;gap:8px}}
.head,.actions,.service{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
.head{margin:32px 0 10px}
button,select,.download{font:inherit;font-size:13px;color:inherit;cursor:pointer;background:transparent;
 border:0;border-radius:0;padding:4px 0;text-underline-offset:3px}
button:hover,select:hover,button[aria-expanded=true]{text-decoration:underline}
button[aria-expanded]::before{content:"";display:inline-block;margin-right:5px;border:4px solid transparent;
 border-left:6px solid var(--mut);border-right:0}
button[aria-expanded=true]::before{transform:rotate(90deg)}
:focus-visible{outline:2px solid currentColor;outline-offset:2px}
.mut,.note,small,#sub,#coverage{color:var(--mut);font-size:12px}
.err,.bad{color:var(--bad)}
.warn{color:var(--warn)}
.run,.ok{color:var(--ok)}
.run,.err{font-weight:600}
#cards{display:flex;flex-wrap:wrap;gap:16px 28px}
#cards article{flex:1 1 245px}
#cards:empty,#rates:empty,#coverage:empty,#count:empty{display:none}
article{min-width:0;overflow-wrap:anywhere}
.service{gap:6px;margin-bottom:5px}
.dot{width:8px;height:8px;border-radius:50%;background:currentColor}
#cards button{font-size:12px;text-decoration:underline}
#rates{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:22px 32px}
#rates h3{color:var(--mut);font-weight:500;margin-bottom:3px}
#rates strong{font-size:21px}
#rates .unit{color:var(--mut);font-size:14px;font-weight:400}
#rates small{display:block;margin-top:2px}
.bars{display:flex;align-items:end;gap:3px;height:36px;margin-top:12px}
.bars span{flex:1;background:var(--ok)}
.bars span.gap{background:var(--line);height:2px}
#coverage,#performance .wrap{margin-top:12px}
#performance .wrap+.wrap{margin-top:14px}
.wrap{overflow:auto;max-height:28rem}
table{width:100%;border-spacing:0;font-size:13px;white-space:nowrap}
caption{text-align:left;padding-block:12px 6px;font-weight:600}
td,th{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line)}
td:first-child,th:first-child{padding-inline-start:0}
td:last-child,th:last-child{padding-inline-end:0}
th{font-size:12px;color:var(--mut);font-weight:500;position:sticky;top:0;background:var(--bg)}
.n{text-align:right}
code{font:12px ui-monospace,monospace;color:var(--mut)}
#traces caption{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden;padding:0}
@media(max-width:850px){
 #rates{grid-template-columns:repeat(2,minmax(0,1fr));gap:22px 20px}
}
@media(max-width:650px){
 body{padding:16px}
 #cards{gap:18px 24px}
 .head{margin-top:26px;margin-bottom:10px;gap:8px 14px}
 #performance h2{flex-basis:100%}
 #window{margin-inline-start:auto}
 .actions{width:100%;gap:10px}
 .actions select{flex:1;min-width:0}
 .download span{display:none}
 button,select,.download{padding-block:8px}
 td,th{padding:6px 6px}
 caption{padding-block:10px 4px}
 .bars{gap:3px;height:28px;margin-top:10px}
 #coverage,#performance .wrap{margin-top:10px}
}
</style>
<header>
<h1>ollama gateway</h1><span id=sub>Connecting…</span>
<div class=filter id=models-filter role=group aria-label="Models shown per endpoint"><span class=mut>Models</span><button data-mode=active aria-pressed=true>Active</button><button data-mode=all aria-pressed=false>All</button><button data-mode=none aria-pressed=false>None</button></div>
</header>
<main>
<div id=cards></div>
<section id=performance aria-labelledby=perf-title>
<div class=head><h2 id=perf-title>Performance</h2>
<button aria-expanded=false aria-controls=breakdown>By model</button>
<button aria-expanded=false aria-controls=intervals>Trend</button>
<select id=window aria-label="Performance window"><option value=1>1 hour</option><option value=6>6 hours</option><option value=24 selected>24 hours</option><option value=168>7 days</option></select></div>
<div id=rates></div>
<div id=coverage role=status></div>
<div class=wrap id=breakdown hidden tabindex=0 role=region aria-label="Model, input size and prompt cache">
<table id=byModel></table><table id=byContext></table><table id=byCache></table></div>
<div class=wrap id=intervals hidden tabindex=0 role=region aria-label="Performance trend"><table id=trend></table></div>
</section>
<section id=queued hidden>
<div class=head><h2 id=queue-title>Queue</h2></div>
<div class=wrap tabindex=0 role=region aria-labelledby=queue-title><table id=queue></table></div>
</section>
<div class=head><h2 id=trace-title>Request delivery <small>ms</small></h2>
<div class=actions><span id=count class=mut></span>
<select id=filter aria-label="Filter requests"><option value=all>All requests</option><option value=issues>Failures and disconnects</option><option value=retries>Retries and repeats</option></select>
<a class=download href="/_diagnostics.json" download="gateway-diagnostics.json" aria-label="Download sanitized JSON" title="All recent requests, regardless of filter">Download <span>sanitized </span>JSON</a></div></div>
<div class=wrap role=region aria-labelledby=trace-title tabindex=0><table id=traces></table></div>
<div class=head><h2 id=jobs-title>Recent jobs</h2></div>
<div class=wrap id=jobs tabindex=0 role=region aria-labelledby=jobs-title><table id=recent></table></div>
</main>
<script>
const e=s=>String(s==null?"":s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const num=(v,d=1,u="")=>v==null?"<span class=mut>—</span>":(+v).toFixed(d)+u;
const N=new Set(["Jobs","Median generation","Median prompt","Median TTFT","P95 TTFT","Wait","Connect","Headers",
 "First output","Total","Attempts","Upstream","Client","Waited","Ran","In","Out","Prompt t/s","Gen t/s","TTFT","Age"]);
for(const button of document.querySelectorAll("#performance button")){
 button.addEventListener("click",()=>{
   const panel=document.getElementById(button.getAttribute("aria-controls"));
   panel.hidden=!panel.hidden;
   button.setAttribute("aria-expanded",String(!panel.hidden));
 });
}
const windowSelect=document.getElementById("window");
const measures=[
 ["gen_tps","gen_n","Median generation","t/s"],
 ["prompt_tps","prompt_n","Median prompt","t/s"],
 ["ttft_ms","ttft_n","Median TTFT","ms"],
 ["p95_ms","ttft_n","P95 TTFT","ms"]
];
function performanceView(d){
 const when=b=>new Date(b.ts*1000).toLocaleString(undefined,{month:"short",day:"numeric",hour:"2-digit",minute:"2-digit"});
 const fmt=(v,unit)=>v==null?"—":num(v,unit=="ms"?0:1," "+unit);
 const t=d.totals;
 document.getElementById("rates").innerHTML=measures.map(([key,n,label,unit])=>{
   const high=Math.max(1,...d.trend.map(b=>b[key]??0));
   const bars=d.trend.map(b=>{
     const title=e(when(b)+" · "+fmt(b[key],unit)+" · "+b[n]+" samples");
     const style=b[key]==null?"class=gap":"style='height:"+Math.max(3,100*b[key]/high)+"%'";
     return "<span "+style+" title='"+title+"'></span>";
   }).join("");
   const latency=unit=="ms";
   const hint=latency?"Time to first streamed token, including queue time":"Tokens per second, measured by the engine";
   const value=t[key]==null?"—":num(t[key],latency?0:1)+" <span class=unit>"+unit+"</span>";
   return "<article><h3 title='"+hint+"'>"+label+"</h3>"+
     "<strong>"+value+"</strong><small title='Measured out of successful generation jobs'>"+t[n]+"/"+t.jobs+" measured</small>"+
     "<div class=bars aria-hidden=true>"+bars+"</div></article>";
 }).join("");
 document.getElementById("coverage").textContent=!t.jobs?"No successful generation jobs in this window.":
   d.limited?"Showing the latest "+t.jobs+" jobs.":d.persisted?"":"In memory only · up to 50 jobs";
 function breakdown(id,caption,heads,rows,labels){
   table(id,[...heads,"Jobs",...measures.map(m=>m[2])],
     rows.map(r=>[...labels(r).map(e),r.jobs,...measures.map(([key,n,_,unit])=>
       fmt(r[key],unit)+" <span class=mut>("+r[n]+")</span>")]));
   const title=document.getElementById(id).createCaption();
   title.textContent=caption;
   title.title="Sample counts in parentheses";
 }
 breakdown("byModel","Models",["Model","Backend"],d.models,r=>[r.model,r.backend]);
 breakdown("byContext","Input size",["Input tokens"],d.context,r=>[r.label]);
 breakdown("byCache","Prompt cache",["Cache"],d.cache,r=>[r.label]);
 breakdown("trend","Trend",["Starting at"],d.trend,r=>[when(r)]);
}
async function loadPerformance(){
 const hours=windowSelect.value;
 try{
   const r=await fetch("/_performance.json?hours="+hours);
   if(!r.ok)throw Error();
   const data=await r.json();
   if(windowSelect.value===hours)performanceView(data);
 }catch{
   if(windowSelect.value===hours){
     for(const id of ["rates","byModel","byContext","byCache","trend"])document.getElementById(id).replaceChildren();
     document.getElementById("coverage").textContent="Performance history unavailable.";
   }
 }
}
windowSelect.addEventListener("change",loadPerformance);
loadPerformance();setInterval(loadPerformance,30000);
function missing(j){
 if(j.result!="ok")return "";
 if(["/api/embed","/api/embeddings","/v1/embeddings"].includes(j.path))return "Embedding";
 if(j.attempts===0)return "No generation";
 const why=[];
 if(j.ttft_ms==null)why.push(j.stream===0?"Buffered":"No token observed");
 if(j.prompt_tps==null||j.gen_tps==null)why.push("No engine timing");
 return why.join(" · ");
}
function table(id,head,rows){document.getElementById(id).innerHTML=
 (id=="traces"?"<caption>Delivery milestones in milliseconds from arrival</caption>":"")+
 "<tr>"+head.map(h=>"<th scope=col"+(N.has(h)?" class=n":"")+">"+h+"</th>").join("")+"</tr>"+
 (rows.length?rows.map(r=>"<tr>"+r.map((c,i)=>"<td"+(N.has(head[i])?" class=n":"")+">"+c+"</td>").join("")+"</tr>").join("")
  :"<tr><td class=mut colspan="+head.length+">nothing yet</td></tr>")}
const state=s=>s=="running"?"<span class=run>running</span>":s=="loading"?"<span class=warn>loading model</span>":e(s);
function result(j){
 const ok=j.result=="ok", r=ok?"ok":"<span class=err>"+e(j.result)+"</span>";
 return r+(j.failure&&j.failure!="client_disconnect"?"<div class=note>"+e(j.failure.replaceAll("_"," "))+"</div>":"")}
let recent=[];
const traceId=id=>id?"<code title='"+e(id)+"'>"+e(id.slice(0,10))+"</code>":"—";
function traceTable(){
 const mode=document.getElementById("filter").value;
 const rows=recent.filter(j=>mode=="all"||(mode=="issues"?j.result!="ok":j.retries||j.repeat_of));
 document.getElementById("count").textContent=mode=="all"?"":rows.length+"/"+recent.length;
 table("traces",["At","Request","Result","Upstream","Client","Wait","Connect","Headers","First output","Total","Attempts","Possible repeat of"],
  rows.map(j=>[new Date(j.ts*1000).toLocaleTimeString(),traceId(j.request_id),result(j),
   e(j.status??"—"),e(j.client_status??"—"),num(j.wait_s==null?null:j.wait_s*1000,0),num(j.connect_ms,0),
   num(j.headers_ms,0),num(j.output_ms,0),num(j.total_ms,0),num(j.attempts,0),
   j.repeat_of?traceId(j.repeat_of)+" +"+num(j.repeat_ms/1000,1,"s"):"—"]));
}
document.getElementById("filter").addEventListener("change",traceTable);
let modelMode=localStorage.getItem("modelMode")||"active";
function paintMode(){for(const b of document.querySelectorAll("#models-filter button"))
 b.setAttribute("aria-pressed",String(b.dataset.mode==modelMode));}
document.getElementById("models-filter").addEventListener("click",ev=>{
 const m=ev.target.dataset&&ev.target.dataset.mode;
 if(!m)return; modelMode=m; localStorage.setItem("modelMode",m); paintMode(); load();});
paintMode();
function load(){
 fetch("/_status.json").then(r=>r.json()).then(d=>{
  const q=d.queue;
  const idle=!q.running&&!q.waiting.length;
  document.getElementById("sub").textContent=(idle?"Queue idle · ":"")+"Up "+d.uptime;
  document.getElementById("cards").innerHTML=d.backends.map(b=>{
   const shown=modelMode=="none"?[]:b.models.filter(m=>modelMode=="all"||m.active!==false);
   const body=shown.length?shown.map(m=>"<div>"+e(m.name)+" <span class=mut>"+e(m.state)+"</span>"+
     (!d.auth&&b.unload&&m.active?" <button data-m='"+e(m.name)+"'>Unload</button>":"")+"</div>").join(""):
     !b.ok?"<span class=err>Unavailable</span>":
     modelMode=="none"?"":b.models.length?"<span class=mut>Nothing loaded</span>":"<span class=mut>No model loaded</span>";
   return "<article><div class=service><span aria-hidden=true class='dot "+(b.ok?"ok":"bad")+"'></span>"+
    "<h3>"+e(b.name)+"</h3><small>"+e(b.detail)+"</small></div>"+body+"</article>"}).join("");
  document.getElementById("queued").hidden=idle;
  table("queue",["State","Request","Stage","Model","Priority","Age"],
   (q.running?[[state(q.running.state),traceId(q.running.request_id),e(q.running.stage),e(q.running.model),e(q.running.prio),q.running.age+"s"]]:[])
    .concat(q.waiting.map((w,i)=>["waiting #"+(i+1),traceId(w.request_id),e(w.stage),e(w.model),e(w.prio),w.age+"s"])));
  recent=d.recent;
  traceTable();
  table("recent",["At","Model","Priority","Waited","Ran","In","Out","Prompt t/s","Gen t/s","TTFT","Total","Result","Missing data"],
   d.recent.map(j=>[new Date(j.ts*1000).toLocaleTimeString(),e(j.model),e(j.prio),num(j.wait_s,1,"s"),num(j.run_s,1,"s"),
     j.tokens_in==null?"<span class=mut>—</span>":j.tokens_in+(j.cache_n?" <span class=mut>("+j.cache_n+" cached)</span>":""),
     j.tokens_out==null?"<span class=mut>—</span>":j.tokens_out,num(j.prompt_tps),num(j.gen_tps),
     num(j.ttft_ms,0," ms"),num(j.total_ms,0," ms"),result(j),"<span class=mut>"+missing(j)+"</span>"]));
 }).catch(err=>{document.getElementById("sub").textContent="status unavailable: "+err});
}
document.addEventListener("click",ev=>{const m=ev.target.getAttribute&&ev.target.getAttribute("data-m");
 if(m)fetch("/_unload?model="+encodeURIComponent(m),{method:"POST"}).then(load)});
load();setInterval(load,5000);
</script>"""


def _get_json(url, timeout=3, backend=None):
    try:
        c = backend.conn(timeout) if backend else http.client.HTTPConnection(url.hostname, url.port or 80, timeout=timeout)
        return get_json(c, url.path or "/", timeout)
    except Exception:
        return None


def job_view(t, now):
    return {"model": t.model, "prio": t.prio, "path": t.path, "state": t.state, "age": round(now - t.t),
            "stage": t.stage, **{k: t.m.get(k) for k in TRACE_TYPES}}


def backend_cards():
    """One card per endpoint. A model is active when the backend reports it loaded.

    llama.cpp gives every model a status, and a single-model server gives none, which
    means the model it lists is loaded. Ollama only reports what is loaded through
    /api/ps, so /api/tags supplies the installed models for the "all" view.
    """
    cards = []
    for name, b in BACKENDS.items():
        if not b.hostname:
            continue
        d = _get_json(urlparse(f"http://{b.hostname}:{b.port}/v1/models"), backend=b)
        models = []
        for m in listed_models(d):
            state = (m.get("status") or {}).get("value", "")
            models.append({"name": m.get("id"), "state": state, "active": state in ("", "loaded")})
        cards.append({"name": "llama.cpp" if name == "llama" else name, "ok": d is not None, "models": models,
                      "detail": f"{b.hostname}:{b.port}" + ("" if d is not None else " unreachable")})
    if UP.hostname:
        base = f"http://{UP.hostname}:{UP.port or 80}"
        ps_raw = _get_json(urlparse(base + "/api/ps"))
        tags_raw = _get_json(urlparse(base + "/api/tags"))
        ps = {m.get("name"): (m.get("size_vram") or 0) / 1e9 for m in ollama_models(ps_raw)}
        models = []
        for m in ollama_models(tags_raw):
            loaded = m.get("name") in ps
            models.append({"name": m.get("name"), "active": loaded,
                           "state": f"{ps[m.get('name')]:.2f} GB in VRAM" if loaded
                           else ((m.get("details") or {}).get("parameter_size") or "installed")})
        listed = {m["name"] for m in models}
        for n, gb in ps.items():
            if n not in listed:
                models.append({"name": n, "active": True, "state": f"{gb:.2f} GB in VRAM"})
        reachable = ps_raw is not None or tags_raw is not None
        cards.append({"name": "ollama", "ok": reachable, "models": models, "unload": True,
                      "detail": base.removeprefix("http://") + ("" if reachable else " unreachable")})
    if EMBED.hostname:
        models = [{"name": k, "state": f"-> {v}", "active": True} for k, v in EMBED_ROUTES.items()]
        cards.append({"name": "llama.cpp embeddings", "ok": True, "models": models,
                      "detail": f"{EMBED.hostname}:{EMBED.port or 80}"})
    return cards


def day_summary(hours=24):
    """Divide measured tokens by matching engine time. All jobs count toward calls and failures."""
    db = run_db()
    if db is None:
        return None
    try:
        with DB_LOCK:
            rows = db.execute("""
                with jobs as (
                    select *,
                       result = 'ok' and prompt_ms > 0 and tokens_in > coalesce(cache_n, 0) as timed_prompt,
                       result = 'ok' and gen_ms > 0 and tokens_out > 0 as timed_gen
                    from runs where ts > ?
                )
                select model, backend, count(*), sum(result != 'ok'), avg(wait_s),
                       avg(case when result = 'ok' then run_s end),
                       sum(case when timed_prompt then tokens_in - coalesce(cache_n, 0) end) * 1000.0
                           / sum(case when timed_prompt then prompt_ms end),
                       sum(case when timed_gen then tokens_out end) * 1000.0
                           / sum(case when timed_gen then gen_ms end),
                       sum(cache_n), sum(case when cache_n is not null then tokens_in end),
                       sum(coalesce(cold, 0))
                from jobs group by 1, 2 order by 3 desc""", (time.time() - hours * 3600,)).fetchall()
    except Exception:
        return None
    models = [{"model": m, "backend": b, "calls": n, "failed": f, "avg_wait": w, "avg_run": r,
               "prompt_tps": pt, "gen_tps": gt, "cache": (cn / ct) if ct else None, "cold": cold,
               "_cn": cn or 0, "_ct": ct or 0}
              for m, b, n, f, w, r, pt, gt, cn, ct, cold in rows]
    cn, ct = sum(x.pop("_cn") for x in models), sum(x.pop("_ct") for x in models)
    totals = {"calls": sum(x["calls"] for x in models), "failed": sum(x["failed"] for x in models),
              "cold": sum(x["cold"] for x in models), "cache": (cn / ct) if ct else None}
    return {"hours": hours, "totals": totals, "models": models}


def visible_job(row):
    # Legacy notes may contain raw upstream messages, including fragments of user input.
    return {k: v for k, v in row.items() if k != "note"}


def recent_jobs(limit=50):
    """The last jobs, from the db when there is one (it survives restarts), else from memory. Same row shape either way."""
    db = run_db()
    if db is not None:
        try:
            with DB_LOCK:
                rows = db.execute(f"select {','.join(COLS)} from runs order by id desc limit ?", (limit,)).fetchall()
            return [visible_job(dict(zip(COLS, r))) for r in rows]
        except Exception:
            pass
    with cv:
        return [visible_job(row) for row in list(history)[:limit]]


FAILURES = {"queue_timeout", "client_disconnect", "upstream_disconnect", "upstream_timeout", "upstream_http",
            "upstream_connection", "upstream_dns", "incomplete_stream", "stream_error", "empty_reply",
            "invalid_reply", "invalid_request", "unknown_model", "gateway_error", "unauthorized"}


def diagnostics():
    rows = recent_jobs()
    ids = {row["request_id"]: i for i, row in enumerate(rows, 1) if row.get("request_id")}
    out = []
    for i, row in enumerate(rows, 1):
        item = {"id": i, "repeat_of": ids.get(row.get("repeat_of")),
                "result": row["result"] if row.get("result") in ("ok", "failed", "empty", "client gone") else "unknown",
                "failure": row.get("failure") if row.get("failure") in FAILURES else None}
        for key in ("wait_s", "run_s", "status", "retries", "attempts", "connect_ms", "headers_ms",
                    "output_ms", "total_ms", "client_status", "repeat_ms", "stream",
                    "prompt_tps", "gen_tps", "ttft_ms"):
            value = row.get(key)
            item[key] = value if type(value) in (int, float) and math.isfinite(value) else None
        out.append(item)
    return {"version": 1, "requests": out}


# NOTE: Bound the per-window sort on small hosts. Use persisted rollups for larger histories.
PERFORMANCE_LIMIT = 50000
_performance_cache = {}
_performance_locks = {hours: threading.Lock() for hours in PERFORMANCE_PATHS.values()}


def summarize_performance(samples):
    """Rates are medians of jobs, not totals divided by unrelated wall times."""
    gen = [g for g, _, _ in samples if measured(g)]
    prompt = [p for _, p, _ in samples if measured(p)]
    ttft = sorted(t for _, _, t in samples if type(t) in (float, int) and 0 <= t < 1e18)
    return {"jobs": len(samples), "gen_n": len(gen), "prompt_n": len(prompt), "ttft_n": len(ttft),
            "gen_tps": statistics.median(gen) if gen else None,
            "prompt_tps": statistics.median(prompt) if prompt else None,
            "ttft_ms": statistics.median(ttft) if ttft else None,
            "p95_ms": ttft[math.ceil(.95 * len(ttft)) - 1] if ttft else None}


def performance(hours):
    with _performance_locks[hours]:
        stamp, cached = _performance_cache.get(hours, (0, None))
        if cached and time.monotonic() - stamp < 30:
            return cached
        end = time.time()
        start = end - hours * 3600
        step = hours * 300  # 12 equal buckets in every window
        fields = "ts,model,backend,tokens_in,cache_n,gen_tps,prompt_tps,ttft_ms"
        db = run_db()
        sql = ("SELECT " + fields + " FROM runs WHERE ts >= ? AND ts < ? AND result = 'ok'"
               " AND attempts IS NOT 0 AND path NOT IN (?, ?, ?) ORDER BY ts DESC LIMIT ?")
        params = (start, end, *EMBED_PATHS, PERFORMANCE_LIMIT + 1)
        if db is not None and RUN_DB == ":memory:":
            with DB_LOCK:
                rows = db.execute(sql, params).fetchall()
        elif db is not None:
            # A separate WAL reader keeps seven-day scans off the request writer's lock.
            reader = sqlite3.connect(RUN_DB, timeout=1)
            try:
                rows = reader.execute(sql, params).fetchall()
            finally:
                reader.close()
        else:
            keys = fields.split(",")
            with cv:
                rows = [tuple(row.get(k) for k in keys) for row in history
                        if start <= row["ts"] < end and row["result"] == "ok"
                        and row["path"] not in EMBED_PATHS and row.get("attempts") != 0]
        limited = len(rows) > PERFORMANCE_LIMIT
        if limited:
            del rows[PERFORMANCE_LIMIT:]
        groups = collections.defaultdict(list)
        all_jobs = []
        trend = [[] for _ in range(12)]
        context = {k: [] for k in ("<2k", "2–8k", "8–32k", "32k+", "Unknown")}
        cache = {k: [] for k in ("Cache hit", "No hit", "Unknown")}
        for ts, model, backend, n, hits, gen, prompt, ttft in rows:
            sample = gen, prompt, ttft
            all_jobs.append(sample)
            groups[model, backend].append(sample)
            trend[min(11, int((ts - start) / step))].append(sample)
            bucket = ("Unknown" if n is None else "<2k" if n < 2048 else "2–8k" if n < 8192
                      else "8–32k" if n < 32768 else "32k+")
            context[bucket].append(sample)
            cache["Unknown" if hits is None else "Cache hit" if hits else "No hit"].append(sample)
        report = {"hours": hours, "persisted": db is not None, "limited": limited,
                  "totals": summarize_performance(all_jobs),
                  "models": [dict(model=m, backend=b, **summarize_performance(vals))
                             for (m, b), vals in sorted(groups.items(), key=lambda p: -len(p[1]))],
                  "trend": [dict(ts=start+i*step, **summarize_performance(vals)) for i, vals in enumerate(trend)]}
        for key, buckets in (("context", context), ("cache", cache)):
            report[key] = [dict(label=label, **summarize_performance(vals)) for label, vals in buckets.items() if vals]
        _performance_cache[hours] = time.monotonic(), report
        return report


def status_json():
    """Everything the page shows, in one object. Read-only: no upstream call can block it for long."""
    now = time.time()
    with cv:
        q = {"running": running and job_view(running, now), "waiting": [job_view(t, now) for t in waiting]}
        since = dict(stats)
    return {"auth": bool(API_KEY), "uptime": _uptime(), "db": bool(RUN_DB), "queue": q, "backends": backend_cards(),
            "day": day_summary(), "recent": recent_jobs(), "since_start": since}


def _uptime():
    s = int(time.time() - STARTED)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def upstream_failure(exc):
    if isinstance(exc, IncompleteStream):
        return str(exc)
    if isinstance(exc, TimeoutError):
        return "upstream_timeout"
    if isinstance(exc, socket.gaierror):
        return "upstream_dns"
    if isinstance(exc, (ConnectionResetError, BrokenPipeError, http.client.RemoteDisconnected, http.client.IncompleteRead)):
        return "upstream_disconnect"
    return "upstream_connection"


class ClientGone(Exception):
    pass


class IncompleteStream(Exception):
    pass


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, f, *a): pass

    def send_response(self, code, message=None):
        super().send_response(code, message)
        if getattr(self, "ticket", None):
            self.pending_status = code
            self.send_header("X-Request-ID", self.ticket.m["request_id"])

    def flush_headers(self):
        try:
            super().flush_headers()
            if getattr(self, "ticket", None) and self.pending_status >= 200:
                self.ticket.m["client_status"] = self.pending_status
        except OSError as exc:
            if getattr(self, "ticket", None):
                raise ClientGone from exc
            raise

    def _write(self, data):
        try:
            self.wfile.write(data)
        except OSError as exc:
            if getattr(self, "ticket", None):
                raise ClientGone from exc
            raise

    def _fwd_headers(self):
        return {k: v for k, v in self.headers.items()
                if k.lower() not in ("host", "connection", "x-priority", "content-length", "transfer-encoding", "x-request-id")
                and not (API_KEY and k.lower() in ("authorization", "x-api-key"))}

    def _send_json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self._write(b)

    def _pipe(self, r):
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in ("transfer-encoding", "connection", "content-length", "x-request-id"):
                self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
        tk = self.ticket
        sse = tk and r.status == 200 and r.getheader("Content-Type", "").startswith("text/event-stream")
        if sse:
            meta = {}
            complete = False
            for line in r:
                if line.startswith(b"data:"):
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        complete = True
                        if "output_ms" not in tk.m or tk.m.get("failure"):
                            break
                    elif payload:
                        try:
                            obj = json.loads(payload)
                        except ValueError:
                            obj = {}
                            tk.m["failure"] = "stream_error"
                        if not isinstance(obj, dict):
                            obj = {}
                            tk.m["failure"] = "stream_error"
                        collect_timings(meta, obj)
                        if obj.get("error") or obj.get("type") in ("error", "response.failed"):
                            tk.m["failure"] = "stream_error"
                        if obj.get("type") == "response.completed":
                            complete = True
                        for ch in obj.get("choices") or []:
                            if ch.get("finish_reason"):
                                complete = True
                            delta = ch.get("delta") or {}
                            if ch.get("text") or any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls")):
                                tk.output(token=True)
                        if obj.get("delta"):
                            tk.output(token=True)
                self._chunk(line)
            tk.m.update(timing_fields(meta))
            if not complete or "output_ms" not in tk.m:
                tk.m.setdefault("failure", "incomplete_stream")
            if tk.m.get("failure"):
                self._chunk(b'\n\ndata: {"error":{"message":"gateway: upstream stream interrupted","type":"upstream_error"}}\n\n')
        else:
            inspect = (tk and r.status == 200 and tk.path not in EMBED_PATHS
                       and r.getheader("Content-Encoding", "identity").lower() == "identity")
            ndjson = inspect and "ndjson" in r.getheader("Content-Type", "").lower()
            buf = bytearray()
            while True:
                data = r.read1(65536)
                if not data:
                    break
                if tk and r.status < 400 and not ndjson:
                    tk.output()
                # NOTE: Inspect at most 1 MiB per pending JSON frame. Continue forwarding larger replies.
                if inspect and len(buf) + len(data) > 1024 * 1024:
                    inspect = False
                    buf.clear()
                if inspect:
                    buf.extend(data)
                    if ndjson and b"\n" in data:
                        *lines, buf = buf.split(b"\n")
                        for line in lines:
                            observe_json(tk, line, True)
                self._chunk(data)
            if inspect and buf:
                observe_json(tk, buf, ndjson)
        if r.length and not (sse and tk.m.get("failure")):
            raise http.client.IncompleteRead(b"")
        self._write(b"0\r\n\r\n")

    def _chunk(self, b):
        self._write(b"%x\r\n%s\r\n" % (len(b), b))

    def _pipe_llama(self, r, model, kind, t_run):
        """OpenAI SSE stream -> Ollama NDJSON stream. Returns (timing fields from the last chunk, where
        llama.cpp puts its timings; the tool calls whose arguments did not parse). Tool calls arrive as argument
        fragments keyed by index, so they are sent whole in one chunk once the stream ends."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
        last, finish, calls = {}, None, {}
        terminal = False
        for raw in r:
            line = raw.strip()
            if not line.startswith(b"data:"): continue
            if line[5:].strip() == b"[DONE]":
                terminal = True
                break
            try:
                d = json.loads(line[5:].strip())
            except ValueError as exc:
                raise IncompleteStream("stream_error") from exc
            if not isinstance(d, dict) or d.get("error"):
                raise IncompleteStream("stream_error")
            collect_timings(last, d)
            ch = (d.get("choices") or [{}])[0]
            finish = ch.get("finish_reason") or finish
            delta = ch.get("delta") or {}
            piece, think = delta.get("content") or "", delta.get("reasoning_content") or ""
            if piece or think or delta.get("tool_calls"):
                self.ticket.output(token=True)
            if piece or think:
                self._chunk((json.dumps(ollama_reply(kind, model, piece, False, thinking=think)) + "\n").encode())
            for tc in delta.get("tool_calls") or []:
                c = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                c["name"] += fn.get("name") or ""
                c["arguments"] += fn.get("arguments") or ""
        if not (terminal or finish) or "output_ms" not in self.ticket.m:
            raise IncompleteStream("incomplete_stream")
        bad = []
        if calls:
            tcs, bad = ollama_tool_calls([{"function": calls[k]} for k in sorted(calls)])
            self._chunk((json.dumps(ollama_reply(kind, model, "", False, tool_calls=tcs)) + "\n").encode())
        f = timing_fields(last)
        self._chunk((json.dumps(ollama_reply(kind, model, "", True, f, finish, time.time() - t_run)) + "\n").encode())
        self._write(b"0\r\n\r\n")
        return f, bad

    def _embed(self, body):
        """Ollama /api/embed, Ollama /api/embeddings and OpenAI /v1/embeddings all land on the one
        llama.cpp embedding server, each answered in its own shape. Runs outside the GPU lane: the
        embedding server is its own process, so it does not queue behind a long chat job."""
        tk = self.ticket
        try:
            d = json.loads(body or b"{}")
            if not isinstance(d, dict):
                raise ValueError
        except ValueError:
            tk.m["failure"] = "invalid_request"
            return self._send_json(400, {"error": "gateway: unparsable embed body"})
        model = tk.model
        target = EMBED_ROUTES.get(model)
        if target is None:
            tk.m["failure"] = "unknown_model"
            return self._send_json(404, {"error": f"gateway: no embedding route for {model!r}"})
        out = json.dumps({"model": target, "input": d.get("input")}).encode()
        c = http.client.HTTPConnection(EMBED.hostname, EMBED.port or 80, timeout=120)
        try:
            tk.connect(c)
            c.request("POST", "/v1/embeddings", out, {"Content-Type": "application/json", "X-Request-ID": tk.m["request_id"]})
            r = c.getresponse()
            tk.headers(r)
            raw = r.read()
        finally:
            c.close()
        if r.status != 200:
            tk.m["failure"] = "upstream_http"
            return self._send_json(502, {"error": "gateway: embedding backend failed"})
        try:
            j = json.loads(raw or b"{}")
            vecs = [row["embedding"] for row in j.get("data") or []]
            if not vecs:
                raise ValueError
            tokens = (j.get("usage") or {}).get("prompt_tokens")
            tk.m["tokens_in"] = tokens
        except (ValueError, KeyError, TypeError, AttributeError):
            tk.m["failure"] = "invalid_reply"
            return self._send_json(502, {"error": "gateway: bad embed reply"})
        tk.output()
        if self.path == "/v1/embeddings":
            return self._send_json(200, {"object": "list", "model": model,
                                         "data": [{"object": "embedding", "index": i, "embedding": v}
                                                  for i, v in enumerate(vecs)],
                                         "usage": {"prompt_tokens": tokens or 0,
                                                   "total_tokens": tokens or 0}})
        if self.path == "/api/embeddings":
            return self._send_json(200, {"embedding": vecs[0]})
        return self._send_json(200, {"model": model, "embeddings": vecs})

    def _models(self):
        """Model list for OpenAI-style clients, with ids renamed to the names clients ask for: the
        router calls its model qwen36-35b, everything else here knows it as qwen3.6:35b."""
        d, errs = {"object": "list", "data": []}, []
        for b in BACKENDS.values():
            if b.hostname:
                try:
                    d["data"] += backend_models(b)
                except Exception as e:
                    errs.append(e)
        if errs and not d["data"]:                       # one backend being down must not hide the others
            return self._send_json(502, {"error": f"gateway: model list unavailable: {errs[0]}"})
        back = {v: k for k, v in ROUTES.items()}
        for m in d.get("data") or []:
            m["id"] = back.get(m.get("id"), m.get("id"))
        return self._send_json(200, d)

    def _llama_models(self):
        return router_models()

    def _ollama_list(self, path):
        """(models, error) of the Ollama upstream. The caller reports the error only when it has no other model to list."""
        try:
            return (ollama_models(get_json(ollama_conn(30), path, 30)) if UP.hostname else []), None
        except Exception as e:
            return [], e

    def _merged_tags(self):
        """Ollama tags (when there is an upstream) plus the llama.cpp models, under the names clients ask for."""
        found, err = self._ollama_list("/api/tags")
        d = {"models": found}
        names = {m.get("model") or m.get("name") for m in d.get("models") or []}
        for m in self._llama_models():
            name = next((k for k, v in ROUTES.items() if v == m.get("id")), m.get("id"))
            if name not in names:
                d.setdefault("models", []).append({"name": name, "model": name, "size": 0, "digest": "",
                    "details": {"format": "gguf", "family": "", "families": [],
                                "parameter_size": "", "quantization_level": ""}, "modified_at": ""})
        if err and not d["models"]:
            raise err
        return d

    def _merged_ps(self):
        found, err = self._ollama_list("/api/ps")
        d = {"models": found}
        loaded = {m.get("name") for m in d.get("models") or []}
        for m in self._llama_models():
            name = next((k for k, v in ROUTES.items() if v == m.get("id")), m.get("id"))
            if (m.get("status") or {}).get("value") == "loaded" and name not in loaded:
                d.setdefault("models", []).append({"name": name, "model": name, "size": 0,
                                                   "size_vram": 0, "expires_at": ""})
        if err and not d["models"]:
            raise err
        return d
    def _authorized(self):
        if not API_KEY or (self.command == "GET" and (self.path in OPEN_PATHS or self.path in PERFORMANCE_PATHS)):
            return True
        scheme, _, token = (self.headers.get("Authorization") or "").partition(" ")
        bearer = token if scheme.lower() == "bearer" else ""
        return any(hmac.compare_digest(given.encode(), API_KEY.encode())
                   for given in (bearer, self.headers.get("X-API-Key") or ""))

    def handle_any(self):
        self.ticket = None
        arrival = time.time(), time.monotonic()
        if not self._authorized():
            if self.path in GPU:
                tk = self.ticket = Ticket("?", "interactive", self.path, None, arrival)
                tk.m["failure"] = "unauthorized"
            b = b'{"error": "unauthorized"}'
            self.send_response(401); self.send_header("Content-Type", "application/json")
            self.send_header("WWW-Authenticate", "Bearer"); self.send_header("Content-Length", str(len(b)))
            self.send_header("Connection", "close")
            self.close_connection = True
            try:
                self.end_headers()
                self._write(b)
            except ClientGone:
                pass
            finally:
                if self.ticket:
                    self._finish(tk, tk.t, "failed", None, None, False)
            return
        if self.path in ("/", "/_status"):
            b = STATUS_HTML.encode()
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); return self.wfile.write(b)
        if self.path == "/_status.json":
            return self._send_json(200, status_json())
        if self.command == "GET" and self.path in PERFORMANCE_PATHS:
            try:
                report = performance(PERFORMANCE_PATHS[self.path])
            except sqlite3.Error:
                return self._send_json(503, {"error": "performance history unavailable"})
            return self._send_json(200, report)
        if self.path.startswith("/_performance.json"):
            return self._send_json(400, {"error": "use GET with hours=1, 6, 24 or 168"})
        if self.path == "/_diagnostics.json":
            return self._send_json(200, diagnostics())
        if self.path == "/metrics":
            b = metrics_text().encode()
            self.send_response(200); self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); return self.wfile.write(b)
        if self.path == "/_ui":                             # the old second page; everything is on / now
            self.send_response(301); self.send_header("Location", "/"); self.send_header("Content-Length", "0")
            return self.end_headers()
        if self.path.startswith("/_unload") and self.command == "POST":
            if not UP.hostname:
                return self._send_json(404, {"error": "gateway: unload needs an Ollama upstream"})
            m = unquote(self.path.split("model=", 1)[-1])
            try:
                c, r = upstream("POST", "/api/generate", json.dumps({"model": m, "keep_alive": 0}).encode(), {"Content-Type": "application/json"}, 60)
                return self._send_json(r.status, {"unloaded": m})
            except Exception as e:
                return self._send_json(502, {"error": str(e)})
        if self.path == "/api/version":
            return self._send_json(200, {"version": OLLAMA_COMPAT})
        if self.path == "/api/show" and self.command == "POST":
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            try:
                want = json.loads(raw or b"{}").get("model") or json.loads(raw or b"{}").get("name")
            except Exception:
                want = None
            target = ROUTES.get(want, want)
            m = next((m for m in router_models() if m.get("id") == target), None)
            if m is None:
                return self._send_json(404, {"error": f"model {want!r} not found"})
            return self._send_json(200, {"modelfile": "", "parameters": "", "template": "",
                                         "details": {"parent_model": "", "format": "gguf", "family": "",
                                                     "families": [], "parameter_size": "",
                                                     "quantization_level": ""},
                                         "model_info": {}, "capabilities": ["completion", "tools"]})
        if self.path == "/_queue":
            now = time.time()
            with cv:
                return self._send_json(200, {
                    "running": running and job_view(running, now), "waiting": [job_view(t, now) for t in waiting],
                    "last_model": last_model, "recent": [visible_job(row) for row in history], **stats})
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        hdr = self._fwd_headers()
        if body is not None: hdr["Content-Length"] = str(len(body))
        if self.path in ("/api/tags", "/api/ps") and ROUTES:
            try:
                return self._send_json(200, self._merged_tags() if self.path == "/api/tags" else self._merged_ps())
            except Exception as e:
                return self._send_json(502, {"error": f"gateway merge: {e}"})
        if self.path in ("/models", "/v1/models") and any(b.hostname for b in BACKENDS.values()):
            return self._models()
        if not self.path.startswith(GPU):
            if not UP.hostname:
                return self._send_json(503, {"error": "gateway: no Ollama upstream configured"})
            try:
                c, r = upstream(self.command, self.path, body, hdr, 600); return self._pipe(r)
            except Exception as e:
                return self._send_json(502, {"error": f"gateway upstream: {e}"})
        try: req = json.loads(body or b"{}")
        except Exception: req = {}
        if not isinstance(req, dict): req = {}
        model = req.get("model")
        if not isinstance(model, str): model = "?"
        embed = self.path in EMBED_PATHS and EMBED.hostname and EMBED_ROUTES
        prio = "batch" if embed else priority(self.headers.get("X-Priority"), self.client_address[0],
                                               self.headers.get("User-Agent"), model)
        caller = (self.client_address[0], self.headers.get("User-Agent", ""))
        tk = self.ticket = Ticket(model, prio, self.path.split("?", 1)[0], body, arrival, caller)
        stream = False if embed else wants_stream(self.path, req)
        tk.m["stream"] = int(stream)
        if embed:
            tk.m["backend"] = "llama-embed"
        elif tk.llama:
            tk.m["backend"] = next(name for name, backend in BACKENDS.items() if backend is tk.backend)
        kind = {"/api/chat": "chat", "/api/generate": "generate"}.get(self.path)
        result, resp_text, held, t_run = "failed", None, False, None
        try:
            if embed:
                t_run = time.time()
                self._embed(body)
                if not tk.m.get("failure"):
                    result = "ok"
                return
            if not routed(model) and not UP.hostname:
                tk.m["failure"] = "unknown_model"
                return self._send_json(404, {"error": f"model {model!r} not found: no backend serves it"})
            got = acquire(tk, self.connection)
            if got == "gone":
                raise ClientGone
            if got == "timeout":
                tk.m["failure"] = "queue_timeout"
                return self._send_json(503, {"error": "gateway: queue wait timed out"})
            held = True
            t_run = time.time()
            tk.stage = "checking model"
            if tk.llama and tk.backend.router and not (kind and is_load_call(kind, req)):
                st = llama_status(tk.llama, tk.backend)
                tk.m["cold"] = int(st is not None and st != "loaded")
                if tk.m["cold"]: tk.state = "loading"
            if tk.llama and kind:
                result, resp_text = self._llama_ollama(tk, kind, req, stream, t_run)
            else:
                result = self._passthrough(tk, body, hdr)
        except ClientGone:
            result = "client gone"
            self.close_connection = True
        except (OSError, http.client.HTTPException, IncompleteStream) as exc:
            tk.m["failure"] = upstream_failure(exc)
            self.close_connection = True
            try:
                if "client_status" not in tk.m:
                    self._send_json(502, {"error": "gateway: upstream failed"})
                elif stream and tk.llama and kind and tk.m["client_status"] == 200:
                    self._chunk(b'{"error":"gateway: upstream stream interrupted"}\n')
                    self._write(b"0\r\n\r\n")
            except ClientGone:
                pass
        except Exception:
            tk.m["failure"] = "gateway_error"
            self.close_connection = True
            if "client_status" not in tk.m:
                self._send_json(500, {"error": "gateway: request failed"})
        finally:
            try:
                self._finish(tk, t_run, result, body, resp_text, stream)
            finally:
                if held:
                    release(tk)

    def _finish(self, tk, t_run, result, body, resp_text, stream):
        """Close out a job: load event, counters, run row, prompt text, in-memory history."""
        m = tk.m
        m["total_ms"] = tk.elapsed()
        if result == "client gone":
            m["failure"] = "client_disconnect"
        elif result == "empty":
            m["failure"] = "empty_reply"
        elif result != "ok":
            m.setdefault("failure", "upstream_http")
        t_run = t_run if t_run is not None else time.time()
        run_s = max(0, time.time() - t_run)
        if m.get("cold"):
            load_s = run_s - ((m.get("prompt_ms") or 0) + (m.get("gen_ms") or 0)) / 1000
            event("load", model=tk.model, seconds=round(load_s, 1))
            m["note"] = m.get("note") or f"cold start: ~{load_s:.0f}s loading the model"
        stats["done" if result == "ok" else "aborted" if result == "client gone" else "failed"] += 1
        row = {"ts": tk.t, "model": tk.model, "backend": "llama" if tk.llama else "ollama", "path": tk.path,
               "prio": tk.prio, "wait_s": round(t_run - tk.t, 2), "run_s": round(run_s, 2), "result": result, **m}
        run_id = record(row)
        if RUN_PROMPTS and body and tk.m.get("backend") != "llama-embed":
            save_call(run_id, extract_prompt(body), resp_text, {"path": tk.path, "model": tk.model, "stream": stream,
                                                              **({"tool_args": tk.bad_args} if tk.bad_args else {})})
        with cv:
            history.appendleft(row)

    def _llama_ollama(self, tk, kind, req, stream, t_run):
        """An Ollama /api/chat or /api/generate job served by llama.cpp. Returns (result, response text).
        keep_alive 0 unloads the model afterwards, while the lane is still held; other keep_alive values
        are ignored because the router decides what stays loaded."""
        unload = unload_requested(req)
        if is_load_call(kind, req):
            note = unload and llama_unload(tk.llama, tk.backend)
            if note:
                tk.m["note"] = note
            self._send_json(200, ollama_reply(kind, tk.model, "", True, finish="unload" if unload else "load"))
            return "ok", None
        try:
            return self._llama_complete(tk, kind, req, stream, t_run)
        finally:
            note = unload and llama_unload(tk.llama, tk.backend)
            if note:
                tk.m["note"] = "; ".join(filter(None, (tk.m.get("note"), note)))

    def _llama_complete(self, tk, kind, req, stream, t_run):
        m = tk.m
        oai = json.dumps(to_openai(req if kind == "chat" else generate_as_chat(req), stream)).encode()
        for attempt in range(RETRIES + 1):
            resp = self._call(tk, "/v1/chat/completions", oai, {"Content-Type": "application/json"}, tk.backend.conn, None)
            if resp is None:
                return "client gone", None
            c, r, err = resp
            if r is None:
                m["note"] = err
                self._send_json(502, {"error": f"gateway: upstream failed after retries: {err}"})
                return "failed", None
            m["status"] = r.status
            try:
                if r.status != 200:                          # a 4xx from llama.cpp: the request itself is wrong
                    raw = r.read()
                    m["note"] = upstream_error(r.status, raw)
                    self._send_raw(r.status, raw)
                    return "failed", None
                if stream:
                    f, bad = self._pipe_llama(r, tk.model, kind, t_run)
                    m.update(f)
                    tk.bad_tool_args(bad)
                    return "ok", None
                d, empty, note = read_llama_chat(r)
            finally:
                c.close()                                    # closing the upstream socket makes llama.cpp stop generating
            if not empty:
                tk.output()
                f = timing_fields(d)
                m.update(f)
                ch = (d.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                text = msg.get("content") or ""
                tcs, bad = ollama_tool_calls(msg.get("tool_calls"))
                tk.bad_tool_args(bad)
                self._send_json(200, ollama_reply(kind, tk.model, text, True, f, ch.get("finish_reason"),
                                                  time.time() - t_run, msg.get("reasoning_content"), tcs))
                return "ok", text or (json.dumps(tcs) if tcs else "")
            m["note"] = note                                 # a 200 with nothing in it is not an answer
            if attempt < RETRIES:
                m["retries"] += 1; stats["retried"] += 1
                time.sleep(2)
        event("empty_reply", model=tk.model, detail=m["note"])
        self._send_json(502, {"error": f"gateway: empty reply from llama.cpp after {RETRIES + 1} attempts: {m['note']}"})
        return "empty", None

    def _passthrough(self, tk, body, hdr):
        """Any other GPU job: forwarded as is (to llama.cpp with the model id rewritten, or to Ollama). Returns the result."""
        m = tk.m
        if tk.llama and self.path.startswith("/v1/") and body:
            try:
                j = json.loads(body); j["model"] = tk.llama
                if self.path == "/v1/chat/completions":
                    j["chat_template_kwargs"] = default_thinking(dict(j.get("chat_template_kwargs") or {}), tk.backend)
                body = json.dumps(j).encode(); hdr["Content-Length"] = str(len(body))
            except Exception:
                pass
        resp = self._call(tk, self.path, body, hdr, tk.backend.conn if tk.llama else ollama_conn, JOB_TIMEOUT)
        if resp is None:
            return "client gone"
        c, r, err = resp
        if r is None:
            m["note"] = err
            self._send_json(502, {"error": f"gateway: upstream failed after retries: {err}"})
            return "failed"
        m["status"] = r.status
        try:
            self._pipe(r)
        finally:
            c.close()
        return "failed" if r.status >= 400 or tk.m.get("failure") else "ok"

    def _send_raw(self, code, raw):
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw))); self.end_headers(); self._write(raw)

    def _call(self, tk, path, body, hdr, factory, timeout=None):
        """Send the request, retrying 5xx/connection errors while the upstream recovers. Returns (conn, resp, None),
        (None, None, err) once retries are spent, or None if the client disconnected while we waited."""
        timeout = timeout or JOB_TIMEOUT
        deadline = time.time() + timeout
        err = None
        attempt = 0
        while True:
            holder = {}
            cancelled = threading.Event()
            def work():
                try:
                    c = factory(timeout); holder["c"] = c
                    tk.connect(c)
                    if cancelled.is_set():
                        c.close()
                        return
                    c.request(self.command, path, body, {**hdr, "X-Request-ID": tk.m["request_id"]})
                    holder["r"] = c.getresponse()
                    tk.headers(holder["r"])
                except Exception as e:
                    holder["e"] = e
            th = threading.Thread(target=work, daemon=True); th.start()
            probed = time.time()
            while th.is_alive():                              # non-streaming calls only answer when finished: watch the client meanwhile
                th.join(0.5)
                if th.is_alive() and client_gone(self.connection):
                    cancelled.set()
                    conn = holder.get("c")
                    if conn and conn.sock:
                        try:
                            conn.sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                        conn.close()
                    return None
                if tk.state == "loading" and tk.llama and time.time() - probed > 2:
                    probed = time.time()
                    if llama_status(tk.llama, tk.backend) == "loaded":
                        tk.state = "running"
            r = holder.get("r")
            if r is not None and r.status < 500:
                tk.state = "running"
                return holder["c"], r, None
            if r is not None:
                body_txt = r.read()
                holder["c"].close()
                err = upstream_error(r.status, body_txt)
                # A loading model is not a failure: llama.cpp answers 503 while it reads a large GGUF, which can
                # take minutes. Waiting does not spend a retry: the deadline bounds it, and the client can still leave.
                if b"Loading model" in body_txt and time.time() < deadline:
                    tk.state, tk.m["cold"] = "loading", 1
                    time.sleep(LOAD_POLL)
                    if client_gone(self.connection):
                        return None
                    continue
            else:
                if holder.get("c"):
                    holder["c"].close()
                err = repr(holder.get("e"))
            if attempt == RETRIES:
                tk.m["failure"] = "upstream_http" if r is not None else upstream_failure(holder["e"])
                return None, None, err
            attempt += 1
            tk.m["retries"] += 1; stats["retried"] += 1
            tk.stage = "retrying"
            if factory is ollama_conn:
                wait_alive()
            else:
                time.sleep(2)

    do_GET = do_POST = do_DELETE = do_HEAD = do_PUT = handle_any


if __name__ == "__main__":
    ThreadingHTTPServer.daemon_threads = True
    print(f"gateway :{PORT}", flush=True)
    event("start", upstream=UP.geturl(), llama=LLAMA.geturl() or None, routes=ROUTES,
          backends={n: b.url.geturl() for n, b in BACKENDS.items() if n != "llama"} or None,
          retries=RETRIES, affinity_max_wait=AFFINITY_MAX_WAIT, run_db=RUN_DB or None)
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
