# SPDX-License-Identifier: AGPL-3.0-or-later
"""Gateway tests against fake upstreams. Run from the repo root: python3 -W ignore -m unittest discover -s tests -v"""
import http.client, json, os, re, socket, sqlite3, subprocess, sys, tempfile, threading, time, unittest, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCK = threading.Lock()
EXEC = []                      # tags in the order the fake upstream started them
UP_HEADERS = []                # header names of each POST the fake Ollama received
FAIL_ONCE = {"crash": True}


class Fake(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/api/version":
            return self._json(200, {"version": "fake"})
        if self.path == "/api/ps":
            return self._json(200, {"models": [{"name": "fake:1b", "size_vram": 1_500_000_000}]})
        self._json(200, {"models": []})
    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        tag = d.get("tag", d["model"])
        if tag == "crash" and FAIL_ONCE.pop("crash", False):
            return self._json(500, {"error": "boom"})
        with LOCK: EXEC.append(tag); UP_HEADERS.append({k.lower() for k in self.headers.keys()})
        n, gap = d.get("chunks", 2), d.get("gap", 0.05)
        self.send_response(200); self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
        try:
            for i in range(n):
                p = b'{"p":%d}\n' % i
                self.wfile.write(b"%x\r\n%s\r\n" % (len(p), p)); self.wfile.flush(); time.sleep(gap)
            self.wfile.write(b"0\r\n\r\n")
        except OSError:
            pass


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


class GatewayCase(unittest.TestCase):
    ENV = {}
    STDOUT = subprocess.DEVNULL
    @classmethod
    def setUpClass(cls):
        cls.up_port, cls.gw_port = free_port(), free_port()
        cls.up = ThreadingHTTPServer(("127.0.0.1", cls.up_port), Fake); cls.up.daemon_threads = True
        threading.Thread(target=cls.up.serve_forever, daemon=True).start()
        cls.gw = subprocess.Popen([sys.executable, os.path.join(ROOT, "gateway", "gateway.py")],
                                  env={**os.environ, "UPSTREAM": f"http://127.0.0.1:{cls.up_port}", "PORT": str(cls.gw_port), "RECOVER_WAIT": "10", **cls.ENV},
                                  stdout=cls.STDOUT)
        for _ in range(50):
            try: urllib.request.urlopen(f"http://127.0.0.1:{cls.gw_port}/_queue", timeout=1); break
            except Exception: time.sleep(0.1)
    @classmethod
    def tearDownClass(cls):
        cls.gw.terminate(); cls.gw.wait(); cls.up.shutdown()
    def setUp(self):
        with LOCK: EXEC.clear()
        self.wait_idle()
    def url(self, p): return f"http://127.0.0.1:{self.gw_port}{p}"
    def wait_idle(self, t=20):
        end = time.time() + t
        while time.time() < end:
            q = json.load(urllib.request.urlopen(self.url("/_queue")))
            if not q["running"] and not q["waiting"]: return
            time.sleep(0.1)
        self.fail("gateway never went idle")
    def post(self, model, prio="interactive", **extra):
        body = json.dumps({"model": model, **extra}).encode()
        r = urllib.request.Request(self.url("/api/chat"), body, {"X-Priority": prio})
        return urllib.request.urlopen(r, timeout=30).read()
    def bg(self, *a, **k):
        t = threading.Thread(target=self.post, args=a, kwargs=k); t.start(); return t
    def raw_post(self, model, **extra):
        s = socket.create_connection(("127.0.0.1", self.gw_port))
        body = json.dumps({"model": model, **extra}).encode()
        s.sendall(b"POST /api/chat HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        return s


class Ordering(GatewayCase):
    ENV = {"AFFINITY_MAX_WAIT": "1"}
    def test_interactive_first_and_same_model_grouped(self):
        ts = [self.bg("A", "batch", tag="A-first", chunks=8)]; time.sleep(0.15)
        for m, p, tag in [("B", "batch", "B-batch"), ("A", "batch", "A-batch"), ("C", "interactive", "C-chat"), ("A", "batch", "A-batch2")]:
            ts.append(self.bg(m, p, tag=tag, chunks=2)); time.sleep(0.05)
        [t.join() for t in ts]
        self.assertEqual(EXEC[:2], ["A-first", "C-chat"])
        self.assertEqual(EXEC[-2:], ["A-batch", "A-batch2"])      # grouped with the loaded model A

    def test_streaming_passthrough_and_crash_retry(self):
        self.assertEqual(self.post("S", tag="s", chunks=3).decode().count('"p"'), 3)
        self.assertIn(b'"p"', self.post("X", tag="crash"))

    def test_model_affinity_is_bounded(self):
        """A same-priority job for another model must not wait behind an unbounded stream of loaded-model jobs."""
        ts = [self.bg("A", tag="A0", chunks=20, gap=0.1)]; time.sleep(0.2)      # holds the lane ~2 s
        ts.append(self.bg("B", tag="B1", chunks=2)); time.sleep(0.05)
        for i in range(3): ts.append(self.bg("A", tag=f"A{i+1}", chunks=2)); time.sleep(0.05)
        [t.join() for t in ts]
        self.assertLess(EXEC.index("B1"), EXEC.index("A1"), EXEC)    # B waited > AFFINITY_MAX_WAIT, so it outranks affinity


class Disconnect(GatewayCase):
    def test_disconnect_while_streaming_does_not_rerun(self):
        s = self.raw_post("A", tag="dc", chunks=10, gap=0.2)
        s.recv(200); s.close()                      # got the first bytes, then the client goes away
        time.sleep(4)
        self.assertEqual(EXEC.count("dc"), 1, EXEC)

    def test_disconnect_while_queued_drops_the_job(self):
        blocker = self.bg("A", tag="block", chunks=10, gap=0.2); time.sleep(0.3)
        s = self.raw_post("A", tag="ghost", chunks=2); time.sleep(0.3); s.close()
        blocker.join(); time.sleep(1.5)
        self.assertNotIn("ghost", EXEC, EXEC)


class Passthrough(GatewayCase):
    def test_v1_models_and_tags_are_not_queued(self):
        blocker = self.bg("A", tag="block", chunks=12, gap=0.2); time.sleep(0.3)
        for p in ("/v1/models", "/api/tags"):
            t = time.time(); urllib.request.urlopen(self.url(p), timeout=5).read()
            self.assertLess(time.time() - t, 1.0, p)
        blocker.join()


if __name__ == "__main__":
    unittest.main()


# ---------- llama.cpp backend: the gateway must keep the Ollama API in front of it ----------
SEEN = {}


LOADING = {"left": 0}
UNLOADS = []
# last message content -> (non-streamed message, streamed deltas, finish reason)
SCRIPTED = {
    "toolcall": ({"role": "assistant", "content": None, "tool_calls": [
                     {"id": "x1", "type": "function",
                      "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
                 [{"tool_calls": [{"index": 0, "id": "x1", "type": "function",
                                   "function": {"name": "get_weather", "arguments": '{"city": '}}]},
                  {"tool_calls": [{"index": 0, "function": {"arguments": '"Paris"}'}}]}],
                 "tool_calls"),
    "badtool": ({"role": "assistant", "content": None, "tool_calls": [
                    {"id": "x2", "type": "function",
                     "function": {"name": "get_weather", "arguments": '{"city": SECRETARGS'}}]},
                [{"tool_calls": [{"index": 0, "id": "x2", "type": "function",
                                  "function": {"name": "get_weather", "arguments": '{"city": SECRETARGS'}}]}],
                "tool_calls"),
    "reasoning": ({"role": "assistant", "content": "4", "reasoning_content": "2+2 is 4"},
                  [{"reasoning_content": "2+2 "}, {"reasoning_content": "is 4"}, {"content": "4"}],
                  "stop"),
}


class FakeLlama(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_GET(self):
        data = [{"id": "qwen36-35b", "status": {"value": "loaded"}}, {"id": "qwen35-4b", "status": {"value": "unloaded"}}]
        b = json.dumps({"data": data}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/models/unload":
            UNLOADS.append(body)
            return self._json(200, {"success": True})
        SEEN["body"] = body
        SEEN["path"] = self.path
        if self.path.endswith("/embeddings"):
            return self._json(200, {"data": [{"embedding": [0.1, 0.2, 0.3]}], "usage": {"prompt_tokens": 4}})
        if (body.get("messages") or [{}])[0].get("content") == "loading" and LOADING["left"] > 0:
            LOADING["left"] -= 1                    # llama-server's answer while it reads a GGUF from disk
            return self._json(503, {"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}})
        first = (body.get("messages") or [{}])[-1].get("content")
        if first in SCRIPTED:
            msg, deltas, finish = SCRIPTED[first]
            if not body.get("stream"):
                return self._json(200, {"choices": [{"message": msg, "finish_reason": finish}],
                                        "usage": {"prompt_tokens": 3, "completion_tokens": 5}})
            self.send_response(200); self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
            for i, delta in enumerate(deltas + [{}]):
                ev = {"choices": [{"delta": delta, "finish_reason": finish if i == len(deltas) else None}]}
                b = b"data: " + json.dumps(ev).encode() + b"\n\n"
                self.wfile.write(b"%x\r\n%s\r\n" % (len(b), b))
            end = b"data: [DONE]\n\n"
            self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(end), end)); self.wfile.flush()
            return
        if first == "bigtokens":
            return self._json(200, {"choices": [{"message": {"role": "assistant", "content": "x"},
                                                 "finish_reason": "stop"}],
                                    "usage": {"prompt_tokens": 1234567, "completion_tokens": 5}})
        if first == "boom":
            return self._json(500, {"error": {"code": 500, "message": "boom"}})
        if first == "bad":
            return self._json(400, {"error": {"code": 400, "message": "bad request"}})
        if (body.get("messages") or [{}])[0].get("content") == "empty":
            return self._json(200, {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}],
                                    "usage": {"prompt_tokens": 5, "completion_tokens": 0}})
        if not body.get("stream"):
            out = {"choices": [{"message": {"role": "assistant", "content": '{"ok": true}'},
                                "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 11, "completion_tokens": 7},
                   "timings": {"cache_n": 4, "prompt_n": 7, "prompt_ms": 100.0, "prompt_per_second": 70.0,
                               "predicted_n": 7, "predicted_ms": 700.0, "predicted_per_second": 10.0}}
            return self._json(200, out)
        self.send_response(200); self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
        for piece in ("he", "llo"):
            ev = b"data: " + json.dumps({"choices": [{"delta": {"content": piece}}]}).encode() + b"\n\n"
            self.wfile.write(b"%x\r\n%s\r\n" % (len(ev), ev)); self.wfile.flush()
        end = (b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"cache_n":3,"prompt_n":2,'
               b'"prompt_ms":40.0,"prompt_per_second":50.0,"predicted_n":2,"predicted_ms":80.0,"predicted_per_second":25.0}}\n\n'
               b'data: [DONE]\n\n')
        self.wfile.write(b"%x\r\n%s\r\n" % (len(end), end))
        self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

class StdoutLog(GatewayCase):
    """Each served job is one JSON line on stdout, so `docker logs` shows the traffic without RUN_DB."""
    STDOUT = tempfile.TemporaryFile()
    def lines(self):
        time.sleep(0.3); self.STDOUT.seek(0)
        return [json.loads(l) for l in self.STDOUT.read().splitlines() if l.startswith(b"{")]
    def test_job_lands_on_stdout(self):
        self.post("A", tag="logged", chunks=2)
        runs = [l for l in self.lines() if l.get("kind") == "run"]
        self.assertTrue(any(l["model"] == "A" and l["path"] == "/api/chat" and l["status"] == 200 for l in runs), runs)

class StdoutLogOff(StdoutLog):
    ENV = {"LOG_STDOUT": "0"}
    STDOUT = tempfile.TemporaryFile()
    def test_job_lands_on_stdout(self):
        self.post("A", tag="quiet", chunks=2)
        self.assertEqual(self.lines(), [])


class PriorityRules(GatewayCase):
    ENV = {"PRIORITY_RULES": "ua:FeedBot=batch,model:bulk:7b=batch,ip:10.9.0.0/16=batch"}
    def send(self, model, headers, **extra):
        body = json.dumps({"model": model, **extra}).encode()
        return urllib.request.urlopen(urllib.request.Request(self.url("/api/chat"), body, headers), timeout=30).read()
    def run_behind(self, first, second):
        """A blocker holds the lane; `first` queues, then `second`. Returns the order the upstream ran them."""
        ts = [self.bg("A", tag="block", chunks=8)]; time.sleep(0.15)
        for model, headers, tag in (first, second):
            t = threading.Thread(target=self.send, args=(model, headers), kwargs={"tag": tag}); t.start(); ts.append(t)
            time.sleep(0.1)
        [t.join() for t in ts]
        return EXEC[1:]

    def test_user_agent_rule_makes_a_job_yield_to_an_interactive_one(self):
        order = self.run_behind(("B", {"User-Agent": "feedbot/1.0"}, "feed"), ("C", {}, "chat"))
        self.assertEqual(order, ["chat", "feed"])

    def test_model_rule_makes_a_job_yield(self):
        order = self.run_behind(("bulk:7b", {}, "bulk"), ("C", {}, "chat"))
        self.assertEqual(order, ["chat", "bulk"])

    def test_explicit_header_beats_the_rule(self):
        order = self.run_behind(("B", {"User-Agent": "feedbot", "X-Priority": "interactive"}, "feed"), ("C", {}, "chat"))
        self.assertEqual(order, ["feed", "chat"])

    def test_a_malformed_rule_stops_startup(self):
        for bad in ("nonsense", "ua:x=urgent", "ip:not-an-ip=batch", "color:red=batch", "ua:=batch"):
            r = subprocess.run([sys.executable, os.path.join(ROOT, "gateway", "gateway.py")], capture_output=True, text=True,
                               env={**os.environ, "PRIORITY_RULES": bad, "PORT": str(free_port())}, timeout=10)
            self.assertNotEqual(r.returncode, 0, bad)
            self.assertIn("PRIORITY_RULES", r.stderr)


class Metrics(GatewayCase):
    def scrape(self):
        r = urllib.request.urlopen(self.url("/metrics"))
        self.assertTrue(r.headers["Content-Type"].startswith("text/plain; version=0.0.4"))
        return r.read().decode()

    def test_a_finished_job_shows_in_counters_and_histograms(self):
        self.post('we"ird\\model', tag="m", chunks=2)
        self.wait_idle()
        text = self.scrape()
        m = 'we\\"ird\\\\model'
        self.assertIn(f'gateway_jobs_total{{model="{m}",backend="ollama",result="ok"}} 1', text)
        self.assertIn(f'gateway_run_seconds_count{{model="{m}"}} 1', text)
        self.assertIn(f'gateway_wait_seconds_bucket{{model="{m}",le="+Inf"}} 1', text)
        self.assertIn("gateway_running 0", text)
        self.assertRegex(text, r"gateway_uptime_seconds \d")

    def test_a_non_string_model_does_not_break_the_scrape(self):
        self.post(5, tag="nonstr", chunks=1)
        self.wait_idle()
        self.assertRegex(self.scrape(), r"gateway_uptime_seconds \d")

    def test_model_label_cardinality_is_capped(self):
        for i in range(70):
            self.post(f"card-{i}", tag="card", chunks=1, gap=0)
        self.wait_idle()
        text = self.scrape()
        models = set(re.findall(r'gateway_jobs_total\{model="([^"]*)"', text))
        self.assertIn("other", models)
        self.assertLessEqual(len(models), 65)

    def test_metrics_shows_the_running_job(self):
        t = self.bg("A", tag="busy", chunks=8); time.sleep(0.2)
        self.assertIn("gateway_running 1", self.scrape())
        t.join()


class ApiKey(GatewayCase):
    ENV = {"API_KEY": "s3cret"}
    def chat(self, headers):
        body = json.dumps({"model": "A", "tag": "k", "chunks": 1}).encode()
        return urllib.request.urlopen(urllib.request.Request(self.url("/api/chat"), body, headers), timeout=10)

    def test_a_request_without_the_key_is_rejected_before_it_is_queued(self):
        for headers in ({}, {"Authorization": "Bearer nope"}, {"X-API-Key": "nope"}, {"Authorization": "s3cret"}):
            with self.assertRaises(urllib.error.HTTPError) as cm:
                self.chat(headers)
            self.assertEqual(cm.exception.code, 401)
            self.assertEqual(cm.exception.headers["WWW-Authenticate"], "Bearer")
            self.assertEqual(json.load(cm.exception), {"error": "unauthorized"})
        self.assertEqual(EXEC, [])

    def test_the_key_is_not_forwarded_upstream(self):
        UP_HEADERS.clear()
        self.chat({"Authorization": "Bearer s3cret", "X-API-Key": "s3cret", "X-Other": "1"})
        self.assertTrue(UP_HEADERS)
        for names in UP_HEADERS:
            self.assertNotIn("authorization", names)
            self.assertNotIn("x-api-key", names)
            self.assertIn("x-other", names)

    def test_status_json_says_auth_is_on_so_the_page_can_hide_unload(self):
        self.assertIs(json.load(urllib.request.urlopen(self.url("/_status.json")))["auth"], True)
        html = urllib.request.urlopen(self.url("/")).read().decode()
        self.assertIn("!d.auth&&b.unload", html)

    def test_either_header_form_is_accepted(self):
        for headers in ({"Authorization": "Bearer s3cret"}, {"X-API-Key": "s3cret"}):
            self.assertEqual(self.chat(headers).status, 200)

    def test_status_pages_stay_open_but_posts_to_them_do_not(self):
        for p in ("/", "/_status.json", "/_queue", "/metrics"):
            self.assertEqual(urllib.request.urlopen(self.url(p)).status, 200, p)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(urllib.request.Request(self.url("/api/tags")))
        self.assertEqual(cm.exception.code, 401)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(urllib.request.Request(self.url("/_unload?model=A"), b"{}"))
        self.assertEqual(cm.exception.code, 401)


STRATA_SEEN = []
STRATA_KEY = "s3cret-test-key"


class FakeStrata(BaseHTTPRequestHandler):
    """Strata: one model, bearer key required, no router endpoints, no llama.cpp timings, only usage."""
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def _authed(self):
        if self.headers.get("Authorization") == "Bearer " + STRATA_KEY:
            return True
        self._json(401, {"error": {"message": "bad key"}})
    def do_GET(self):
        if self._authed() and self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": "qwen4-35b-a3b-ud-q4_k_m", "object": "model"}]})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if not self._authed():
            return
        STRATA_SEEN.append({"path": self.path, "body": body, "auth_count": len(self.headers.get_all("Authorization"))})
        if self.path == "/models/unload":
            return self._json(404, {"error": "no router"})
        if body.get("model") != "qwen4-35b-a3b-ud-q4_k_m":
            return self._json(404, {"error": {"message": "unknown model"}})
        js = (body.get("response_format") or {}).get("json_schema")
        if js is not None and not js.get("name"):
            return self._json(400, {"error": {"type": "invalid_request_error", "message": "response_format.json_schema needs a name"}})
        msg = {"role": "assistant", "content": "from strata"}
        if not body.get("stream"):
            return self._json(200, {"choices": [{"message": msg, "finish_reason": "stop"}],
                                    "usage": {"prompt_tokens": 9, "completion_tokens": 3}})
        self.send_response(200); self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
        for ev in ({"choices": [{"delta": {"content": "from strata"}}]},
                   {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 3}}):
            b = b"data: " + json.dumps(ev).encode() + b"\n\n"
            self.wfile.write(b"%x\r\n%s\r\n" % (len(b), b))
        end = b"data: [DONE]\n\n"
        self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(end), end)); self.wfile.flush()


class StrataRouteCase(unittest.TestCase):
    """qwen4:35b goes to a Strata-like server (bearer key from a file, model id rewritten, thinking off by
    default) while qwen3.6:35b still goes to llama.cpp untouched."""
    @classmethod
    def setUpClass(cls):
        cls.ll_port, cls.st_port, cls.gw_port = free_port(), free_port(), free_port()
        cls.ll = ThreadingHTTPServer(("127.0.0.1", cls.ll_port), FakeLlama); cls.ll.daemon_threads = True
        cls.st = ThreadingHTTPServer(("127.0.0.1", cls.st_port), FakeStrata); cls.st.daemon_threads = True
        for srv in (cls.ll, cls.st):
            threading.Thread(target=srv.serve_forever, daemon=True).start()
        keyfile = os.path.join(tempfile.mkdtemp(), "key")
        with open(keyfile, "w") as f: f.write(STRATA_KEY + "\n")
        env = {**os.environ, "LLAMA_UPSTREAM": f"http://127.0.0.1:{cls.ll_port}",
               "LLAMA_BACKENDS": json.dumps({"strata": {"url": f"http://127.0.0.1:{cls.st_port}", "key_file": keyfile,
                                                        "router": False, "think": False}}),
               "LLAMA_ROUTES": "qwen3.6:35b=qwen36-35b,qwen4:35b=qwen4-35b-a3b-ud-q4_k_m@strata",
               "PORT": str(cls.gw_port), "RECOVER_WAIT": "5"}
        cls.gw = subprocess.Popen([sys.executable, os.path.join(ROOT, "gateway", "gateway.py")], env=env, stdout=subprocess.DEVNULL)
        for _ in range(50):
            try: urllib.request.urlopen(f"http://127.0.0.1:{cls.gw_port}/_queue", timeout=1); break
            except Exception: time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.gw.terminate(); cls.gw.wait(); cls.ll.shutdown(); cls.st.shutdown()

    def setUp(self):
        STRATA_SEEN.clear(); SEEN.clear()

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.gw_port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode()

    def get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.gw_port}{path}", timeout=10) as r:
            return json.load(r)

    def test_chat_gets_key_model_rewrite_and_thinking_off(self):
        out = json.loads(self.post("/api/chat", {"model": "qwen4:35b", "stream": False,
                                                 "messages": [{"role": "user", "content": "hi"}]}))
        self.assertEqual(out["message"]["content"], "from strata")
        self.assertEqual((out["prompt_eval_count"], out["eval_count"]), (9, 3))     # from usage; Strata sends no timings
        sent = STRATA_SEEN[-1]
        self.assertEqual(sent["body"]["model"], "qwen4-35b-a3b-ud-q4_k_m")
        self.assertIs(sent["body"]["chat_template_kwargs"]["enable_thinking"], False)
        self.assertEqual(sent["auth_count"], 1)
        self.assertEqual(SEEN, {})                                                   # llama.cpp was not asked

    def test_format_schema_is_accepted(self):
        out = json.loads(self.post("/api/chat", {"model": "qwen4:35b", "stream": False,
                                                 "format": {"type": "object", "properties": {"a": {"type": "integer"}}},
                                                 "messages": [{"role": "user", "content": "hi"}]}))
        self.assertEqual(out["message"]["content"], "from strata")
        self.assertEqual(STRATA_SEEN[-1]["body"]["response_format"]["json_schema"]["schema"]["type"], "object")

    def test_unserved_model_is_404_at_once(self):
        t0 = time.time()
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.post("/api/chat", {"model": "occamy", "stream": False, "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(e.exception.code, 404)
        self.assertIn("occamy", json.load(e.exception)["error"])
        self.assertLess(time.time() - t0, 2)

    def test_client_think_true_wins_over_the_default(self):
        self.post("/api/chat", {"model": "qwen4:35b", "stream": False, "think": True,
                                "messages": [{"role": "user", "content": "hi"}]})
        self.assertIs(STRATA_SEEN[-1]["body"]["chat_template_kwargs"]["enable_thinking"], True)

    def test_streaming_works(self):
        lines = [json.loads(x) for x in self.post("/api/chat", {"model": "qwen4:35b", "messages": [{"role": "user", "content": "hi"}]}).splitlines() if x.strip()]
        self.assertEqual("".join(l["message"]["content"] for l in lines), "from strata")
        self.assertTrue(lines[-1]["done"])

    def test_openai_passthrough_gets_the_same_treatment(self):
        out = json.loads(self.post("/v1/chat/completions", {"model": "qwen4:35b", "messages": [{"role": "user", "content": "hi"}]}))
        self.assertEqual(out["choices"][0]["message"]["content"], "from strata")
        self.assertEqual(STRATA_SEEN[-1]["body"]["model"], "qwen4-35b-a3b-ud-q4_k_m")
        self.assertIs(STRATA_SEEN[-1]["body"]["chat_template_kwargs"]["enable_thinking"], False)

    def test_llama_routes_are_unchanged(self):
        self.post("/api/chat", {"model": "qwen3.6:35b", "stream": False, "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(SEEN["body"]["model"], "qwen36-35b")
        self.assertNotIn("chat_template_kwargs", SEEN["body"])                      # no default thinking on llama routes
        self.assertEqual(STRATA_SEEN, [])

    def test_unload_does_not_reach_strata_and_models_list_both(self):
        self.post("/api/chat", {"model": "qwen4:35b", "keep_alive": 0})
        self.assertEqual(STRATA_SEEN, [])
        names = {m["name"] for m in self.get("/api/tags")["models"]}
        self.assertIn("qwen4:35b", names); self.assertIn("qwen3.6:35b", names)
        self.assertIn("qwen4:35b", {m["id"] for m in self.get("/v1/models")["data"]})
        self.assertIn("qwen4:35b", {m["name"] for m in self.get("/api/ps")["models"]})
        self.assertTrue(all(c["ok"] for c in self.get("/_status.json")["backends"]))


class HangingBackend(BaseHTTPRequestHandler):
    """Accepts every request and does not answer for a while."""
    def log_message(self, *a): pass
    def do_GET(self): time.sleep(20)


class StringStatusLlama(FakeLlama):
    """Lists its models with a plain string where llama.cpp's router sends an object."""
    def do_GET(self):
        if self.path != "/v1/models":
            return super().do_GET()
        b = json.dumps({"data": [{"id": "qwen36-35b", "status": "loaded"}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


class BackendFaultCase(unittest.TestCase):
    """One bad backend must not hurt jobs for another, and a bad key must not show anywhere."""
    def serve(self, handler):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler); srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close); self.addCleanup(srv.shutdown)
        return f"http://127.0.0.1:{srv.server_address[1]}"

    def gateway(self, llama, extra, **more):
        port = free_port()
        env = {**os.environ, "LLAMA_UPSTREAM": llama, "LLAMA_BACKENDS": json.dumps({"extra": extra}),
               "LLAMA_ROUTES": "qwen3.6:35b=qwen36-35b,other=other@extra", "PORT": str(port), "RECOVER_WAIT": "1", **more}
        gw = subprocess.Popen([sys.executable, os.path.join(ROOT, "gateway", "gateway.py")], env=env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        def stop():
            gw.kill(); gw.wait(); gw.stdout.close()
        self.addCleanup(stop)
        for _ in range(50):
            if gw.poll() is not None: break
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/_queue", timeout=1).close(); break
            except Exception: time.sleep(0.1)
        return gw, f"http://127.0.0.1:{port}"

    def chat(self, base):
        req = urllib.request.Request(base + "/api/chat", headers={"Content-Type": "application/json"}, data=json.dumps(
            {"model": "qwen3.6:35b", "stream": False, "messages": [{"role": "user", "content": "hi"}]}).encode())
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)

    def test_a_hung_backend_does_not_delay_a_job_for_another(self):
        _, base = self.gateway(self.serve(FakeLlama), {"url": self.serve(HangingBackend)})
        t0 = time.time()
        self.assertTrue(self.chat(base)["done"])
        self.assertLess(time.time() - t0, 5)

    def test_a_model_listed_with_a_string_status_is_served(self):
        _, base = self.gateway(self.serve(StringStatusLlama), {"url": "http://127.0.0.1:1"})
        for _ in range(2):
            self.assertTrue(self.chat(base)["done"])
        with urllib.request.urlopen(base + "/_status.json", timeout=20) as r:
            self.assertEqual([m["state"] for b in json.load(r)["backends"] for m in b.get("models", [])], ["loaded"])

    def test_a_malformed_model_list_breaks_neither_jobs_nor_the_status_page(self):
        class Malformed(FakeLlama):
            def do_GET(self):
                if self.path != "/v1/models": return super().do_GET()
                body = json.dumps({"data": ["text", None, {"id": "qwen36-35b", "status": 1}, {"id": "b", "status": ["loaded"]}]}).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        _, base = self.gateway(self.serve(Malformed), {"url": "http://127.0.0.1:1"})
        for _ in range(2):
            self.assertTrue(self.chat(base)["done"])
        with urllib.request.urlopen(base + "/_status.json", timeout=20) as r:
            self.assertEqual([m["name"] for b in json.load(r)["backends"] for m in b.get("models", [])], ["qwen36-35b", "b"])

    def fake(self, replies, trickle=None):
        """A FakeLlama that answers some GET paths with a fixed value, or one byte at a time."""
        class Odd(FakeLlama):
            def do_GET(self):
                if self.path == trickle:
                    self.send_response(200); self.send_header("Content-Length", "1000"); self.end_headers()
                    try:
                        for _ in range(60): self.wfile.write(b" "); self.wfile.flush(); time.sleep(0.5)
                    except OSError: pass
                    return
                if self.path not in replies: return super().do_GET()
                body = json.dumps(replies[self.path]).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        return self.serve(Odd)

    def get(self, base, path):
        with urllib.request.urlopen(base + path, timeout=25) as r:
            return json.load(r)

    def test_a_model_whose_id_is_not_text_is_left_out_of_every_list(self):
        extra = self.fake({"/v1/models": {"data": [{"id": ["a"]}, {"id": {}}, {"id": 5}, {}, {"id": "good"}]}})
        _, base = self.gateway(self.serve(FakeLlama), {"url": extra, "router": False})
        self.assertIn("good", [m["id"] for m in self.get(base, "/v1/models")["data"]])
        for path in ("/v1/models", "/api/tags", "/api/ps", "/_status.json"):
            with self.subTest(path):
                d = self.get(base, path)
                models = d.get("data") or d.get("models") or [m for b in d["backends"] for m in b["models"]]
                names = [m.get("id") or m.get("name") for m in models]
                self.assertTrue(all(isinstance(n, str) for n in names), names)

    def test_a_malformed_ollama_reply_breaks_no_list_and_no_status_page(self):
        for bad in ([1], "x", {"models": None}, {"models": 5}, {"models": ["a", {"name": ["m"]}]},
                    {"models": [{"name": "m", "size_vram": "big", "details": 3}]},
                    {"models": [{"name": "m", "model": ["m"], "size_vram": 10 ** 400}]}, {"models": [{"name": "m", "size_vram": float("nan")}]}):
            with self.subTest(bad):
                _, base = self.gateway(self.serve(FakeLlama), {"url": "http://127.0.0.1:1"},
                                       UPSTREAM=self.fake({"/api/ps": bad, "/api/tags": bad}))
                for path in ("/_status.json", "/api/tags", "/api/ps"):
                    self.assertNotIn("NaN", json.dumps(self.get(base, path)))

    def test_an_ollama_that_fails_does_not_hide_the_other_models(self):
        class Failing(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self): self.send_error(500)
        for upstream in (self.serve(Failing), "http://127.0.0.1:1"):
            with self.subTest(upstream):
                _, base = self.gateway(self.serve(FakeLlama), {"url": "http://127.0.0.1:1"}, UPSTREAM=upstream)
                for path in ("/api/tags", "/api/ps"):
                    self.assertIn("qwen3.6:35b", [m["name"] for m in self.get(base, path)["models"]])

    def test_a_backend_cut_off_at_the_time_limit_is_unreachable_not_empty(self):
        class NoBody(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self): self.send_response(200); self.end_headers(); time.sleep(20)
        _, base = self.gateway(self.serve(FakeLlama), {"url": self.serve(NoBody)})
        self.assertEqual([b["ok"] for b in self.get(base, "/_status.json")["backends"] if b["name"] == "extra"], [False])

    def test_a_model_list_sent_a_byte_at_a_time_holds_nothing_for_long(self):
        _, base = self.gateway(self.serve(FakeLlama), {"url": self.fake({}, trickle="/v1/models")})
        t0 = time.time()
        self.get(base, "/_status.json")
        self.assertLess(time.time() - t0, 6)
        req = urllib.request.Request(base + "/api/chat", headers={"Content-Type": "application/json"}, data=json.dumps(
            {"model": "other", "stream": False, "messages": [{"role": "user", "content": "hi"}]}).encode())
        def ask():
            try: urllib.request.urlopen(req, timeout=40).close()
            except Exception: pass
        threading.Thread(target=ask, daemon=True).start()
        time.sleep(0.5); t0 = time.time()
        self.assertTrue(self.chat(base)["done"])
        self.assertLess(time.time() - t0, 15)

    def test_a_key_that_is_not_one_line_stops_the_start_without_printing_it(self):
        gw, _ = self.gateway(self.serve(FakeLlama), {"url": "http://127.0.0.1:1", "key": "first-part\nsecond-part"})
        self.assertNotIn(gw.poll(), (None, 0))
        out = gw.stdout.read()
        self.assertIn("extra", out)
        self.assertNotIn("first-part", out); self.assertNotIn("second-part", out)


class LlamaRouteCase(unittest.TestCase):
    """Clients speak Ollama; the routed models are served by a llama.cpp OpenAI server."""
    ROUTES = "qwen3.6:35b=qwen36-35b,qwen3.5:4b=qwen35-4b"

    @classmethod
    def setUpClass(cls):
        cls.ol_port, cls.ll_port, cls.gw_port = free_port(), free_port(), free_port()
        cls.ol = ThreadingHTTPServer(("127.0.0.1", cls.ol_port), Fake); cls.ol.daemon_threads = True
        cls.ll = ThreadingHTTPServer(("127.0.0.1", cls.ll_port), FakeLlama); cls.ll.daemon_threads = True
        for srv in (cls.ol, cls.ll):
            threading.Thread(target=srv.serve_forever, daemon=True).start()
        cls.run_db = os.path.join(tempfile.mkdtemp(), "runs.db")
        env = {**os.environ, "UPSTREAM": f"http://127.0.0.1:{cls.ol_port}", "RUN_DB": cls.run_db, "RUN_PROMPTS": "1",
               "EMBED_UPSTREAM": f"http://127.0.0.1:{cls.ll_port}", "EMBED_ROUTES": "embeddinggemma=embeddinggemma",
               "LLAMA_UPSTREAM": f"http://127.0.0.1:{cls.ll_port}", "LLAMA_ROUTES": cls.ROUTES,
               "PORT": str(cls.gw_port), "RECOVER_WAIT": "5", "LOAD_POLL": "0.2"}
        cls.gw = subprocess.Popen([sys.executable, os.path.join(ROOT, "gateway", "gateway.py")],
                                  env=env, stdout=subprocess.DEVNULL)
        for _ in range(50):
            try: urllib.request.urlopen(f"http://127.0.0.1:{cls.gw_port}/_queue", timeout=1); break
            except Exception: time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.gw.terminate(); cls.gw.wait()
        cls.ol.shutdown(); cls.ll.shutdown()

    def chat(self, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.gw_port}/api/chat",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode()

    def test_a_loading_model_is_waited_out_not_counted_as_a_failure(self):
        """More 'Loading model' answers than RETRIES allows must still end in the real reply."""
        LOADING["left"] = 6
        out = json.loads(self.chat({"model": "qwen3.6:35b", "stream": False,
                                    "messages": [{"role": "user", "content": "loading"}]}))
        self.assertEqual(LOADING["left"], 0)
        self.assertEqual(out["message"]["content"], '{"ok": true}')

    def test_routed_chat_is_translated(self):
        out = self.chat({"model": "qwen3.6:35b", "stream": False, "think": False,
                         "format": {"type": "object", "properties": {"a": {"type": "integer"}}},
                         "messages": [{"role": "user", "content": "hi"}],
                         "options": {"num_predict": 64, "temperature": 0, "num_ctx": 4096}})
        out = json.loads(out)
        sent = SEEN["body"]
        self.assertEqual(SEEN["path"], "/v1/chat/completions")
        self.assertEqual(sent["model"], "qwen36-35b")
        self.assertEqual(sent["max_tokens"], 64)
        self.assertEqual(sent["temperature"], 0)
        self.assertEqual(sent["response_format"]["json_schema"]["schema"]["type"], "object")
        self.assertIs(sent["chat_template_kwargs"]["enable_thinking"], False)
        self.assertNotIn("num_ctx", sent)
        self.assertEqual(out["message"]["content"], '{"ok": true}')
        self.assertEqual(out["eval_count"], 7)
        self.assertEqual(out["prompt_eval_count"], 11)
        self.assertTrue(out["done"])

    def stream_lines(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.gw_port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return [json.loads(x) for x in r.read().decode().splitlines() if x.strip()]

    def test_tools_and_tool_history_reach_llama_in_openai_shape(self):
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
        self.chat({"model": "qwen3.6:35b", "stream": False, "tools": tools, "messages": [
            {"role": "user", "content": "weather in Paris and Rome?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                {"function": {"name": "get_time", "arguments": {}}}]},
            {"role": "tool", "content": "noon", "tool_name": "get_time"},
            {"role": "tool", "content": "20C"}]})
        sent = SEEN["body"]
        self.assertEqual(sent["tools"], tools)
        calls = sent["messages"][1]["tool_calls"]
        self.assertEqual([(c["type"], c["function"]["name"]) for c in calls],
                         [("function", "get_weather"), ("function", "get_time")])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Paris"})
        self.assertEqual(sent["messages"][2]["tool_call_id"], calls[1]["id"])   # matched by tool_name
        self.assertEqual(sent["messages"][3]["tool_call_id"], calls[0]["id"])   # the call left open
        self.assertNotIn("tool_name", sent["messages"][2])

    def test_a_tool_call_reply_is_an_answer_in_ollama_shape(self):
        out = json.loads(self.chat({"model": "qwen3.6:35b", "stream": False,
                                    "messages": [{"role": "user", "content": "toolcall"}]}))
        self.assertEqual(out["message"]["tool_calls"],
                         [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}])
        self.assertEqual(out["done_reason"], "stop")

    def test_streamed_tool_call_fragments_arrive_as_one_call(self):
        lines = self.stream_lines("/api/chat", {"model": "qwen3.6:35b",
                                                "messages": [{"role": "user", "content": "toolcall"}]})
        calls = [c for l in lines for c in l["message"].get("tool_calls", [])]
        self.assertEqual(calls, [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}])
        self.assertFalse(next(l for l in lines if l["message"].get("tool_calls"))["done"])
        self.assertTrue(lines[-1]["done"])

    def test_unparsable_tool_arguments_stay_out_of_the_public_note(self):
        for stream in (False, True):
            self.chat({"model": "qwen3.6:35b", "stream": stream,
                       "messages": [{"role": "user", "content": "badtool"}]})
            with urllib.request.urlopen(f"http://127.0.0.1:{self.gw_port}/_status.json", timeout=10) as r:
                public = r.read().decode()
            with urllib.request.urlopen(f"http://127.0.0.1:{self.gw_port}/_queue", timeout=10) as r:
                public += r.read().decode()
            self.assertNotIn("SECRETARGS", public)
            note, meta = self.row_for("badtool", "note, meta")
            self.assertIn("get_weather", note)
            self.assertNotIn("SECRETARGS", note)
            self.assertIn("SECRETARGS", meta)

    def test_token_counters_render_exactly_above_a_million(self):
        self.chat({"model": "qwen3.6:35b", "stream": False, "messages": [{"role": "user", "content": "bigtokens"}]})
        with urllib.request.urlopen(f"http://127.0.0.1:{self.gw_port}/metrics", timeout=10) as r:
            text = r.read().decode()
        self.assertRegex(text, r'gateway_tokens_total\{model="qwen3.6:35b",direction="in"\} (\d+)\n')
        total = int(re.search(r'gateway_tokens_total\{model="qwen3.6:35b",direction="in"\} (\d+)\n', text).group(1))
        self.assertGreaterEqual(total, 1234567)

    def test_a_load_call_is_not_a_cold_start(self):
        self.post_json("/api/generate", {"model": "qwen3.5:4b", "keep_alive": 0})
        cold, note = self.wait_rows("SELECT cold, note FROM runs WHERE path='/api/generate' AND model='qwen3.5:4b' "
                                    "ORDER BY id DESC LIMIT 1")[0]
        self.assertFalse(cold)
        self.assertNotIn("cold start", note or "")

    def test_reasoning_comes_back_as_thinking(self):
        out = json.loads(self.chat({"model": "qwen3.6:35b", "stream": False, "think": "high",
                                    "messages": [{"role": "user", "content": "reasoning"}]}))
        self.assertIs(SEEN["body"]["chat_template_kwargs"]["enable_thinking"], True)
        self.assertEqual((out["message"]["thinking"], out["message"]["content"]), ("2+2 is 4", "4"))
        lines = self.stream_lines("/api/chat", {"model": "qwen3.6:35b", "think": True,
                                                "messages": [{"role": "user", "content": "reasoning"}]})
        self.assertEqual("".join(l["message"].get("thinking", "") for l in lines), "2+2 is 4")
        self.assertEqual("".join(l["message"]["content"] for l in lines), "4")
        lines = self.stream_lines("/api/generate", {"model": "qwen3.6:35b", "prompt": "reasoning"})
        self.assertEqual("".join(l.get("thinking", "") for l in lines), "2+2 is 4")

    def test_keep_alive_zero_unloads_the_model(self):
        UNLOADS.clear()
        req = urllib.request.Request(f"http://127.0.0.1:{self.gw_port}/api/generate",
                                     data=json.dumps({"model": "qwen3.5:4b", "keep_alive": 0}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            out = json.load(r)
        self.assertEqual((out["done"], out["done_reason"]), (True, "unload"))
        self.assertEqual(UNLOADS, [{"model": "qwen35-4b"}])
        out = json.loads(self.chat({"model": "qwen3.6:35b", "stream": False, "keep_alive": "0s",
                                    "messages": [{"role": "user", "content": "hi"}]}))
        self.assertEqual(out["message"]["content"], '{"ok": true}')
        for _ in range(30):
            if len(UNLOADS) > 1: break
            time.sleep(0.1)
        self.assertEqual(UNLOADS[1:], [{"model": "qwen36-35b"}])
        self.chat({"model": "qwen3.6:35b", "stream": False, "keep_alive": "5m",
                   "messages": [{"role": "user", "content": "hi"}]})
        time.sleep(0.3)
        self.assertEqual(len(UNLOADS), 2, "only keep_alive 0 unloads")

    def test_unrouted_model_still_goes_to_ollama(self):
        out = self.chat({"model": "qwen3:8b", "stream": False, "messages": [{"role": "user", "content": "hi"}]})
        self.assertIn('{"p":0}', out)      # only the fake Ollama streams this shape

    def test_streaming_routed_chat_becomes_ndjson(self):
        req = urllib.request.Request(f"http://127.0.0.1:{self.gw_port}/api/chat",
                                     data=json.dumps({"model": "qwen3.5:4b", "stream": True,
                                                      "messages": [{"role": "user", "content": "hi"}]}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            lines = [json.loads(x) for x in r.read().decode().splitlines() if x.strip()]
        self.assertEqual("".join(l["message"]["content"] for l in lines if not l["done"]), "hello")
        self.assertTrue(lines[-1]["done"])
        self.assertEqual(lines[-1]["eval_count"], 2)
        self.assertEqual(lines[-1]["prompt_eval_count"], 5)
        self.assertEqual(lines[-1]["done_reason"], "stop")
        self.assertEqual(lines[-1]["eval_duration"], 80_000_000)

    def test_every_job_is_recorded_in_sqlite(self):
        # other tests in this class write rows to the same database after their responses are sent,
        # so find this request's row by its prompt
        self.chat({"model": "qwen3.6:35b", "stream": False,
                   "messages": [{"role": "user", "content": "marker-every-job"}]})
        rows = self.wait_rows("SELECT model, backend, path, prio, status, result, tokens_in, tokens_out "
                              "FROM runs JOIN calls ON calls.run_id = runs.id "
                              "WHERE calls.prompt LIKE '%marker-every-job%'")
        self.assertTrue(rows, "no run row written")
        model, backend, path, prio, status, result, tin, tout = rows[-1]
        self.assertEqual((model, backend, path, result), ("qwen3.6:35b", "llama", "/api/chat", "ok"))
        self.assertEqual((status, tin, tout), (200, 11, 7))

    def wait_rows(self, sql, tries=40):
        rows = []
        for _ in range(tries):
            db = sqlite3.connect(self.run_db)
            try:
                rows = db.execute(sql).fetchall()
            except sqlite3.OperationalError:
                rows = []
            db.close()
            if rows:
                return rows
            time.sleep(0.1)
        return rows

    def test_prompt_and_response_text_are_kept(self):
        self.chat({"model": "qwen3.6:35b", "stream": False,
                   "messages": [{"role": "user", "content": "marker-alpha"}]})
        rows = self.wait_rows("SELECT prompt, response FROM calls WHERE prompt LIKE '%marker-alpha%'")
        self.assertTrue(rows, "no prompt stored")
        self.assertIn("user: marker-alpha", rows[0][0])
        self.assertEqual(rows[0][1], '{"ok": true}')

    def test_session_events_are_logged(self):
        self.chat({"model": "qwen3.6:35b", "stream": False, "messages": [{"role": "user", "content": "hi"}]})
        kinds = {r[0] for r in self.wait_rows("SELECT kind FROM events")}
        self.assertIn("start", kinds)

    def test_an_empty_upstream_reply_is_an_error_not_an_answer(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.chat({"model": "qwen3.6:35b", "stream": False,
                       "messages": [{"role": "user", "content": "empty"}]})
        self.assertEqual(ctx.exception.code, 502)
        self.assertIn("empty reply", ctx.exception.read().decode())
        rows = []
        for _ in range(30):
            db = sqlite3.connect(self.run_db)
            rows = db.execute("SELECT result, note FROM runs WHERE result='empty'").fetchall()
            db.close()
            if rows: break
            time.sleep(0.1)
        self.assertTrue(rows and rows[-1][1], "no empty run row with a note")

    def test_ollama_compat_endpoints(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.gw_port}/api/version", timeout=10) as r:
            self.assertEqual(r.status, 200)
            self.assertIn("version", json.load(r))
        req = urllib.request.Request(f"http://127.0.0.1:{self.gw_port}/api/show",
                                     data=json.dumps({"model": "qwen3.6:35b"}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            d = json.load(r)
        self.assertEqual(d["details"]["format"], "gguf")
        self.assertIn("tools", d["capabilities"])        # clients that check before sending tools

    def test_model_list_uses_client_names(self):
        for path in ("/models", "/v1/models"):
            with urllib.request.urlopen(f"http://127.0.0.1:{self.gw_port}{path}", timeout=10) as r:
                d = json.load(r)
            ids = [m["id"] for m in d["data"]]
            self.assertIn("qwen3.6:35b", ids, path)     # qwen36-35b renamed back
            self.assertNotIn("qwen36-35b", ids, path)

    def test_embed_is_translated_to_openai_shape(self):
        req = urllib.request.Request(f"http://127.0.0.1:{self.gw_port}/api/embed",
                                     data=json.dumps({"model": "embeddinggemma", "input": "hello"}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.load(r)
        self.assertEqual(d["model"], "embeddinggemma")
        self.assertEqual(d["embeddings"], [[0.1, 0.2, 0.3]])

    def _embed_path(self, path, payload=(b'{"model": "embeddinggemma", "input": "hello"}')):
        t0 = time.time()
        req = urllib.request.Request(f"http://127.0.0.1:{self.gw_port}{path}", data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r), time.time() - t0

    def test_openai_embedding_path_answers_in_openai_shape(self):
        d, secs = self._embed_path("/v1/embeddings")
        self.assertEqual(d["object"], "list")
        self.assertEqual(d["data"][0]["embedding"], [0.1, 0.2, 0.3])
        self.assertLess(secs, 5, "an embedding request must not wait on the chat model")

    def test_legacy_ollama_embedding_path_returns_one_vector(self):
        d, secs = self._embed_path("/api/embeddings")
        self.assertEqual(d["embedding"], [0.1, 0.2, 0.3])
        self.assertLess(secs, 5, "an embedding request must not wait on the chat model")

    def test_status_page_and_json(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.gw_port}/", timeout=10) as r:
            html = r.read().decode()
        self.assertIn("ollama gateway", html)
        self.assertIn("/_status.json", html)
        with urllib.request.urlopen(f"http://127.0.0.1:{self.gw_port}/_status.json", timeout=10) as r:
            d = json.load(r)
        self.assertEqual(set(d) >= {"uptime", "queue", "backends", "day", "recent", "db", "since_start"}, True)
        names = [b["name"] for b in d["backends"]]
        self.assertEqual(names[:2], ["llama.cpp", "ollama"])
        self.assertIn("llama.cpp embeddings", names)
        self.assertTrue(all("ok" in b for b in d["backends"]))

    def row_for(self, marker, cols):
        rows = self.wait_rows(f"SELECT {cols} FROM runs r JOIN calls c ON c.run_id = r.id WHERE c.prompt LIKE '%{marker}%'")
        self.assertTrue(rows, f"no run row for {marker}")
        return rows[-1]

    def stream_lines(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.gw_port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return [json.loads(x) for x in r.read().decode().splitlines() if x.strip()]

    def test_llama_timings_split_cached_and_evaluated_prompt_tokens(self):
        self.chat({"model": "qwen3.6:35b", "stream": False, "messages": [{"role": "user", "content": "mk-timings"}]})
        row = self.row_for("mk-timings", "tokens_in, cache_n, prompt_ms, gen_ms, prompt_tps, gen_tps, retries, cold")
        self.assertEqual(row, (11, 4, 100.0, 700.0, 70.0, 10.0, 0, 0))

    def test_streamed_chat_records_llama_timings(self):
        self.stream_lines("/api/chat", {"model": "qwen3.6:35b", "messages": [{"role": "user", "content": "mk-stream"}]})
        row = self.row_for("mk-stream", "tokens_in, tokens_out, cache_n, gen_ms, result")
        self.assertEqual(row, (5, 2, 3, 80.0, "ok"))

    def test_generate_is_served_by_llama_in_ollama_shape(self):
        out = json.loads(self.post_json("/api/generate", {"model": "qwen3.6:35b", "stream": False,
                                                         "system": "be brief", "prompt": "mk-generate"}))
        self.assertEqual(out["response"], '{"ok": true}')
        self.assertNotIn("message", out)
        self.assertEqual(SEEN["body"]["messages"], [{"role": "system", "content": "be brief"},
                                                    {"role": "user", "content": "mk-generate"}])
        lines = self.stream_lines("/api/generate", {"model": "qwen3.6:35b", "prompt": "hi"})   # Ollama streams by default
        self.assertEqual("".join(l["response"] for l in lines), "hello")
        self.assertTrue(lines[-1]["done"])

    def post_json(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.gw_port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode()

    def test_a_failed_job_records_why(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.chat({"model": "qwen3.6:35b", "stream": False, "messages": [{"role": "user", "content": "boom"}]})
        self.assertEqual(ctx.exception.code, 502)
        result, note, retries = self.row_for("boom", "result, note, retries")
        self.assertEqual((result, retries), ("failed", 2))
        self.assertIn("upstream 500", note)

    def test_a_llama_4xx_reaches_the_client_and_is_recorded(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.chat({"model": "qwen3.6:35b", "stream": False, "messages": [{"role": "user", "content": "bad"}]})
        self.assertEqual(ctx.exception.code, 400)
        self.assertIn("bad request", ctx.exception.read().decode())
        result, note = self.row_for("bad", "result, note")
        self.assertEqual(result, "failed")
        self.assertIn("upstream 400", note)

    def test_a_job_for_an_unloaded_model_is_a_cold_load(self):
        self.chat({"model": "qwen3.5:4b", "stream": False, "messages": [{"role": "user", "content": "mk-cold"}]})
        cold, note = self.row_for("mk-cold", "cold, note")
        self.assertEqual(cold, 1)
        self.assertIn("cold start", note)
        self.assertIn("load", {r[0] for r in self.wait_rows("SELECT kind FROM events")})
        with urllib.request.urlopen(f"http://127.0.0.1:{self.gw_port}/_status.json", timeout=10) as r:
            day = json.load(r)["day"]
        self.assertGreaterEqual(day["totals"]["cold"], 1)

    def test_queue_shows_a_loading_model(self):
        LOADING["left"] = 15                                 # ~3 s of "Loading model" at LOAD_POLL=0.2
        t = threading.Thread(target=self.chat, args=({"model": "qwen3.6:35b", "stream": False,
                                                      "messages": [{"role": "user", "content": "loading"}]},))
        t.start()
        seen = set()
        for _ in range(40):
            with urllib.request.urlopen(f"http://127.0.0.1:{self.gw_port}/_status.json", timeout=10) as r:
                run = json.load(r)["queue"]["running"]
            if run: seen.add(run["state"])
            if "loading" in seen: break
            time.sleep(0.1)
        t.join()
        self.assertIn("loading", seen)

    def test_a_malformed_request_does_not_lock_the_gpu_lane(self):
        with self.assertRaises(urllib.error.HTTPError):
            self.chat({"model": "qwen3.6:35b", "stream": False, "messages": "bad"})
        out = json.loads(self.chat({"model": "qwen3.6:35b", "stream": False,
                                    "messages": [{"role": "user", "content": "after"}]}))
        self.assertEqual(out["message"]["content"], '{"ok": true}')

    def test_old_ui_path_redirects_to_the_status_page(self):
        c = http.client.HTTPConnection("127.0.0.1", self.gw_port, timeout=10)
        c.request("GET", "/_ui")
        r = c.getresponse()
        self.assertEqual((r.status, r.getheader("Location")), (301, "/"))

    def test_tags_list_routed_models_under_ollama_names(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.gw_port}/api/tags", timeout=10) as r:
            names = {m["name"] for m in json.load(r)["models"]}
        self.assertIn("qwen3.6:35b", names)
        self.assertIn("qwen3.5:4b", names)
