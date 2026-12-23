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
        if mode in ('metered','usage-only'):
            usage={'usage':{'prompt_tokens':30,'completion_tokens':4}}
            timings={'timings':{'cache_n':10,'prompt_n':20,'prompt_ms':200,'predicted_ms':200}}
            if body.get('stream'):
                frames=[{'choices':[{'delta':{'role':'assistant'}}]},
                        {'choices':[{'delta':{'content':'hello'}}]},
                        {'choices':[{'finish_reason':'stop'}],**timings},usage]
                self.server.sent=b''.join(b'data: '+json.dumps(x).encode()+b'\n\n' for x in frames)+b'data: [DONE]\n\n'
                return self.reply(self.server.sent,mime='text/event-stream')
            data={'choices':[{'message':{'content':'hello'}}],**usage}
            if mode=='metered':
                data.update(timings)
            self.server.sent=json.dumps(data).encode()
            return self.reply(self.server.sent)
        if mode == 'large':
            self.server.sent=json.dumps({'text':'x'*(1024*1024),'usage':{'completion_tokens':20}}).encode()
            return self.reply(self.server.sent)
        if mode == 'fragmented':
            parts=[b'{"message":{"content":"hi',b'"}}\n{"done":true,"eval_c',
                   b'ount":3,"eval_duration":100000000}\n']
            self.server.sent=b''.join(parts)
            self.send_response(200)
            self.send_header('Content-Type','application/x-ndjson')
            self.send_header('Transfer-Encoding','chunked')
            self.end_headers()
            for part in parts:
                self.wfile.write(b'%x\r\n'%len(part)+part+b'\r\n')
            self.wfile.write(b'0\r\n\r\n')
            return
        if mode in ('native','native-empty'):
            final={'done':True,'eval_count':3,'eval_duration':100000000,
                   'prompt_eval_count':10,'prompt_eval_duration':200000000}
            msg={'message':{'content':'hello' if mode=='native' else ''}}
            if body.get('stream'):
                self.server.sent=b''.join(json.dumps(x).encode()+b'\n' for x in [{},msg,final])
                return self.reply(self.server.sent,mime='application/x-ndjson')
            self.server.sent=json.dumps({**msg,**final}).encode()
            return self.reply(self.server.sent)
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

    def test_openai_timings_and_stream_ttft(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                _, data, row = self.post('metered', stream, '/v1/chat/completions')
                self.assertEqual(data, self.stub.sent)
                self.assertEqual((row['tokens_in'],row['tokens_out'],row['cache_n']), (30,4,10))
                self.assertEqual((row['prompt_tps'],row['gen_tps']), (100,20))
                self.assertEqual(row['ttft_ms'], row['output_ms'] if stream else None)
                self.assertEqual(row['result'], 'ok')
        _, _, translated = self.post('metered',True)
        self.assertEqual(translated['gen_tps'],20)
        self.assertEqual(translated['ttft_ms'],translated['output_ms'])
        safe = self.g.diagnostics()['requests'][0]
        self.assertEqual(safe['ttft_ms'],translated['ttft_ms'])
        self.assertEqual(safe['gen_tps'],20)
        self.assertNotIn('private', json.dumps(safe))

    def test_ollama_durations_and_stream_content(self):
        self.g.UP = self.g.urlparse(f'http://127.0.0.1:{self.stub.server_port}')
        self.g.ROUTES.clear()
        for stream in (True,False):
            _, raw, row = self.post('native',stream)
            self.assertEqual(raw,self.stub.sent)
            self.assertEqual((row['gen_tps'],row['prompt_tps']),(30,50))
            self.assertEqual((row['tokens_in'],row['tokens_out']),(10,3))
            self.assertEqual(row['ttft_ms'], row['output_ms'] if stream else None)
        _, raw, row = self.post('native-empty',True)
        self.assertIsNone(row['ttft_ms'])
        self.assertEqual(raw,self.stub.sent)

    def test_fragmented_and_oversize_passthrough(self):
        _, raw, row = self.post('large',False,'/v1/chat/completions')
        self.assertEqual(raw,self.stub.sent)
        self.assertIsNone(row['tokens_out'])
        self.assertIsNone(row['ttft_ms'])
        self.g.UP = self.g.urlparse(f'http://127.0.0.1:{self.stub.server_port}')
        self.g.ROUTES.clear()
        _, raw, row = self.post('fragmented',True)
        self.assertEqual(raw,self.stub.sent)
        self.assertEqual((row['tokens_out'],row['gen_tps']),(3,30))
        self.assertIsNotNone(row['ttft_ms'])

    def test_history_limit_is_visible_and_uses_newest_successes(self):
        db = self.g.run_db()
        db.executemany("insert into runs(ts,model,backend,path,result,gen_tps) "
                       "values(?, 'local','server','/api/chat',?,?)",
                       [(time.time()-i,'ok' if i else 'failed',i) for i in range(5)])
        db.commit()
        self.g.PERFORMANCE_LIMIT = 2
        report = self.g.performance(6)
        self.assertTrue(report['limited'])
        self.assertEqual(report['totals']['jobs'],2)
        self.assertEqual(report['totals']['gen_tps'],1.5)

    def test_rates_require_valid_engine_measurements(self):
        for invalid in (None, 0, -1, True, '12', float('nan'), float('inf')):
            f=self.g.timing_fields({'usage':{'completion_tokens':20},
                                    'timings':{'predicted_ms':invalid,'predicted_per_second':invalid}})
            self.assertIsNone(f['gen_tps'])
        f=self.g.timing_fields({'usage':{'completion_tokens':10},'timings':{'predicted_ms':500,'predicted_per_second':17}})
        self.assertEqual(f['gen_tps'],17)
        f=self.g.timing_fields({'usage':{'input_tokens':12,'output_tokens':5,'input_tokens_details':{'cached_tokens':2}},
                                'timings':{'prompt_ms':100,'predicted_ms':100}})
        self.assertEqual((f['prompt_tps'],f['gen_tps']),(100,50))
        _, raw, row = self.post('usage-only',False,'/v1/chat/completions')
        self.assertEqual(row['tokens_out'],4)
        self.assertIsNone(row['gen_tps'])
        self.assertIsNone(row['ttft_ms'])
        self.assertIsNotNone(row['output_ms'])

    def test_legacy_and_memory_history(self):
        self.g.RUN_DB = ''
        self.post('metered', False)
        _, _, stream = self.post('metered', True)
        report = self.g.performance(1)
        self.assertFalse(report['persisted'])
        self.assertEqual(report['totals']['jobs'], 2)
        self.assertEqual(report['totals']['ttft_n'], 1)
        self.assertEqual(report['totals']['ttft_ms'], stream['output_ms'])
        self.assertEqual(report['totals']['gen_n'], 2)

    def test_partial_timings_do_not_dilute_daily_rates(self):
        db = self.g.run_db()
        db.executemany("insert into runs(ts,model,backend,path,result,tokens_in,tokens_out,prompt_ms,gen_ms) "
                       "values(?, 'local','server','/api/chat',?,?,?,?,?)",
                       [(time.time(),'ok',10,20,500,500),(time.time(),'ok',None,None,1000,1000),
                        (time.time(),'failed',1000,1000,20,20)])
        db.commit()
        avg = self.g.day_summary()['models'][0]
        self.assertEqual((avg['prompt_tps'],avg['gen_tps']), (20,40))
        self.assertEqual(avg['failed'],1)
        self.assertEqual(self.g.performance(1)['totals']['ttft_n'],0)

    def test_performance_windows_and_coverage(self):
        now=time.time()
        rows=[(now-i,'ok','/api/chat',100,0,20,50,i) for i in range(1,21)]
        rows.extend([(now-7200,'ok','/api/chat',9000,10,555,400,40),
                     (now,'failed','/api/chat',200,0,999,999,9000),
                     (now,'ok','/api/embed',10,0,None,None,None),
                     (now,'ok','/api/chat',None,None,None,None,None)])
        db=self.g.run_db()
        db.executemany("insert into runs(ts,result,path,tokens_in,cache_n,gen_tps,prompt_tps,ttft_ms,model,backend) "
                       "values(?,?,?,?,?,?,?,?,'private-model','private-host')",rows)
        db.commit()
        c=http.client.HTTPConnection('127.0.0.1',self.gw.server_port,timeout=4)
        self.addCleanup(c.close)
        self.g.API_KEY='example'
        for hours,count in [(1,21),(6,22),(24,22),(168,22)]:
            c.request('GET',f'/_performance.json?hours={hours}')
            r=c.getresponse()
            self.assertEqual(r.status,200)
            report=json.load(r)
            self.assertEqual(report['totals']['jobs'],count)
            self.assertEqual(report['totals']['gen_n'],count-1)
            self.assertEqual(report['totals']['ttft_n'],count-1)
            self.assertEqual(sum(b['jobs'] for b in report['trend']),count)
            self.assertEqual(report['models'][0]['gen_tps'],20)
            self.assertEqual(sum(b['jobs'] for b in report['context']),count)
            self.assertEqual(sum(b['jobs'] for b in report['cache']),count)
            if hours==1:
                self.assertEqual(report['totals']['ttft_ms'],10.5)
                self.assertEqual(report['totals']['p95_ms'],19)
        c.request('GET','/_performance.json?hours=99999')
        self.assertNotEqual(c.getresponse().status,200)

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
