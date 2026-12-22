# SPDX-License-Identifier: AGPL-3.0-or-later
import http.client
import importlib.util
import json
import os
from pathlib import Path
import socket
import sqlite3
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch


class Backend(BaseHTTPRequestHandler):
    def log_message(self, *args): pass

    def reply(self, body, status=200, mime='application/json'):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass

    def do_GET(self):
        self.reply(b'{"data":[{"id":"local"}]}', self.server.health)

    def do_POST(self):
        self.server.ids.append(self.headers.get_all('X-Request-ID'))
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        mode = body.get('messages', [{}])[0].get('content')
        if mode == 'blocked':
            self.server.entered.set()
            self.server.release.wait(5)
        if mode == 'bad':
            return self.reply(b'{"error":{"message":"private@example.org"}}', 400)
        if mode == 'down':
            return self.reply(b'{"error":"private@example.org"}', 503)
        if body.get('stream'):
            data = b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
            if mode == 'error':
                data += b'data: {"error":{"message":"private@example.org"}}\n\n'
            elif mode == 'empty':
                data = b'data: [DONE]\n\n'
            elif mode != 'cut':
                data += b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
            return self.reply(data, mime='text/event-stream')
        self.reply(b'{"choices":[{"message":{"content":"private answer"}}]}')


class Delivery(unittest.TestCase):
    def serve(self, handler):
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        threading.Thread(target=lambda: server.serve_forever(0.02), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def setUp(self):
        self.stub = self.serve(Backend)
        self.stub.entered, self.stub.release = threading.Event(), threading.Event()
        self.stub.ids, self.stub.health = [], 200
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = str(Path(tmp.name) / 'runs.db')
        spec = importlib.util.spec_from_file_location('gateway', Path(__file__).parents[1] / 'gateway/gateway.py')
        self.g = importlib.util.module_from_spec(spec)
        params = {'LLAMA_ROUTES': 'private-model=local@private-host', 'RUN_DB': self.db,
                  'LLAMA_BACKENDS': json.dumps({'private-host': {'url': f'http://127.0.0.1:{self.stub.server_port}', 'router': False}}),
                  'RETRIES':'0', 'LOG_STDOUT':'0'}
        with patch.dict(os.environ, params, clear=True):
            spec.loader.exec_module(self.g)
        self.addCleanup(self.g.run_db().close)
        self.gw = self.serve(self.g.H)
        self.addCleanup(self.stub.release.set)

    def request(self, mode, stream=False, path='/api/chat'):
        c = http.client.HTTPConnection('127.0.0.1', self.gw.server_port, timeout=4)
        self.addCleanup(c.close)
        c.request('POST', path, json.dumps({'model':'private-model','messages':[{'role':'user','content':mode}], 'stream':stream}),
                  {'X-Request-ID':'untrusted-id','User-Agent':'private-agent'})
        return c

    def post(self, *args, **kwargs):
        r = self.request(*args, **kwargs).getresponse()
        data = r.read()
        with self.g.cv:
            self.assertTrue(self.g.cv.wait_for(lambda: self.g.running is None, 2))
        return r, data, self.g.recent_jobs()[0]

    def test_delivery_and_private_export(self):
        a, _, first = self.post('private prompt')
        b, _, again = self.post('private prompt')
        self.assertNotEqual(a.getheader('X-Request-ID'), b.getheader('X-Request-ID'))
        self.assertEqual(self.stub.ids, [[first['request_id']], [again['request_id']]])
        self.assertEqual(again['repeat_of'], first['request_id'])
        times = [again[k] for k in ('connect_ms','headers_ms','output_ms','total_ms')]
        self.assertEqual(times, sorted(times))
        self.assertIsNone(self.post('different')[2]['repeat_of'])
        self.assertEqual(self.g.run_db().execute('select count(*) from calls').fetchone()[0], 0)
        self.g.run_db().execute("update runs set note='private@example.org'")
        self.assertNotIn('private@example.org', json.dumps(self.g.status_json()))
        c = http.client.HTTPConnection('127.0.0.1', self.gw.server_port, timeout=3)
        self.addCleanup(c.close)
        c.request('GET', '/_diagnostics.json')
        r = c.getresponse()
        self.assertEqual(r.status, 200)
        raw = r.read().decode()
        for forbidden in ('private','untrusted','127.0.0.1',first['request_id'],again['request_id'],'"ts"'):
            self.assertNotIn(forbidden, raw)
        rows = json.loads(raw)['requests']
        self.assertEqual(rows[1]['repeat_of'], rows[2]['id'])

    def test_incomplete_streams_do_not_claim_success(self):
        for mode in ('cut','empty','error'):
            with self.subTest(mode=mode):
                _, data, row = self.post(mode, True)
                self.assertEqual(row['result'], 'failed')
                self.assertIn('error', json.loads(data.splitlines()[-1]))
                self.assertNotIn(b'private@example.org', data)
        _, data, row = self.post('good',True)
        self.assertTrue(json.loads(data.splitlines()[-1])['done'])
        self.assertEqual(row['result'], 'ok')

    def test_passthrough_and_health(self):
        self.stub.health = 401
        self.assertFalse(self.g.backend_cards()[0]['ok'])
        self.stub.health = 200
        for mode, status, client in [('bad',400,400),('down',503,502)]:
            r, _, row = self.post(mode, False, '/v1/chat/completions')
            self.assertEqual((row['result'],row['status'],row['client_status'],r.status), ('failed',status,client,client))
        _, raw, row = self.post('cut',True,'/v1/chat/completions')
        self.assertEqual(row['result'],'failed')
        self.assertIn(b'data: {"error":', raw)
        self.assertNotIn(b'[DONE]', raw)
        self.assertIsInstance(self.g.Backend('https://localhost').conn(1),http.client.HTTPSConnection)

    def test_repeats_are_scoped_to_the_caller(self):
        _, _, first = self.post('same')
        c = http.client.HTTPConnection('127.0.0.1',self.gw.server_port,timeout=4)
        self.addCleanup(c.close)
        body = json.dumps({'model':'private-model','messages':[{'role':'user','content':'same'}], 'stream':False})
        c.request('POST','/api/chat',body,{'User-Agent':'other-client'})
        c.getresponse().read()
        with self.g.cv:
            self.assertTrue(self.g.cv.wait_for(lambda:self.g.running is None, 2))
        self.assertIsNone(self.g.recent_jobs()[0]['repeat_of'])
        self.assertEqual(self.post('same')[2]['repeat_of'], first['request_id'])

    def test_unsent_headers_are_not_delivery(self):
        h = object.__new__(self.g.H)
        h.ticket = type('Stub', (), {'m': {'request_id': 'dummy'}})()
        h.request_version = 'HTTP/1.1'
        h.requestline = 'POST /api/chat HTTP/1.1'
        h.wfile = self
        h.send_response(200)
        with self.assertRaises(self.g.ClientGone):
            h.end_headers()
        self.assertNotIn('client_status',h.ticket.m)

    def write(self, data):
        raise BrokenPipeError

    def test_queued_repeat_and_client_disconnect(self):
        c = self.request('blocked')
        self.assertTrue(self.stub.entered.wait(2))
        self.g.QUEUE_TIMEOUT = 0
        r = self.request('blocked').getresponse()
        self.assertEqual(r.status, 503)
        r.read()
        c.sock.shutdown(socket.SHUT_RDWR)
        c.close()
        with self.g.cv:
            self.assertTrue(self.g.cv.wait_for(lambda: self.g.running is None, 3))
        rows = self.g.recent_jobs()
        self.assertEqual(len(rows),2)
        by_result = {r['result']:r for r in rows}
        self.assertEqual(by_result['failed']['failure'],'queue_timeout')
        self.assertEqual(by_result['failed']['repeat_of'],by_result['client gone']['request_id'])
        self.assertEqual(by_result['client gone']['failure'],'client_disconnect')
