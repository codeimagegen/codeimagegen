"""grpo/t2i/trainer.py post(): it waits longer than the reward server's relay timeout, does not resend a request that
timed out waiting for its reply, and still retries one the server dropped."""
import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from grpo.t2i import trainer as t

ROOT = Path(__file__).resolve().parents[3]


def serve(handle):
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.append(self.path)
            handle(self, len(seen))

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen, f"http://127.0.0.1:{srv.server_address[1]}"


def ok(h):
    body = json.dumps({"ok": True}).encode()
    h.send_response(200); h.send_header("Content-Length", str(len(body))); h.end_headers(); h.wfile.write(body)


class Post(unittest.TestCase):
    def test_a_read_timeout_is_not_resent(self):
        srv, seen, url = serve(lambda h, n: time.sleep(1.0))
        try:
            with self.assertRaises(TimeoutError):
                t.post(url, "/score", {"x": 1}, timeout=0.3)
            time.sleep(1.2)
            self.assertEqual(seen, ["/score"])
        finally:
            srv.shutdown()

    def test_a_dropped_connection_is_retried(self):
        def handle(h, n):
            if n == 1:
                h.connection.shutdown(socket.SHUT_RDWR)  # no reply: the client sees the connection closed
            else:
                ok(h)
        srv, seen, url = serve(handle)
        try:
            self.assertEqual(t.post(url, "/score", {"x": 1}, timeout=5), {"ok": True})
            self.assertEqual(seen, ["/score", "/score"])
        finally:
            srv.shutdown()

    def test_a_prompt_reply_is_returned_once(self):
        srv, seen, url = serve(lambda h, n: ok(h))
        try:
            self.assertEqual(t.post(url, "/score", {"x": 1}), {"ok": True})
            self.assertEqual(seen, ["/score"])
        finally:
            srv.shutdown()

    def test_timeout_is_longer_than_the_relay_timeout(self):
        code = "from grpo.t2i import trainer as t; print(t.POST_TIMEOUT_S)"
        for relay, want in (("3600", 4200.0), ("7200", 7800.0)):
            env = dict(os.environ, GRPO_RELAY_TIMEOUT_S=relay, PYTHONPATH=f"{ROOT}:{ROOT / 'train'}")
            out = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True, check=True)
            self.assertEqual(float(out.stdout), want)
        env = {k: v for k, v in os.environ.items() if k != "GRPO_RELAY_TIMEOUT_S"}
        env["PYTHONPATH"] = f"{ROOT}:{ROOT / 'train'}"
        out = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertGreater(float(out.stdout), 3600)  # the server's default


if __name__ == "__main__":
    unittest.main()
