"""Local review app: a small web server on this computer, nothing online.

Serves the review page, the review data, the original match video (with
byte ranges, so the browser can seek anywhere in a full match) and stores
the answers in ``review/answers.json`` next to the extracted data.
"""

import json
import os
import re
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("index.html")
CHUNK = 1 << 20


def _empty():
    return {"doubts": {}, "players": {}, "flags": {}}


class ReviewStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.Lock()

    def read(self) -> dict:
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for k, v in _empty().items():
                data.setdefault(k, v)
            return data
        return _empty()

    def put(self, kind: str, key: str, value) -> dict:
        if kind not in ("doubts", "players", "flags"):
            raise ValueError(kind)
        with self.lock:
            data = self.read()
            if value is None:
                data[kind].pop(key, None)
            else:
                data[kind][key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".json")
            os.close(fd)
            Path(tmp).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)
            return data


def make_handler(data_path: Path, video: Path, store: ReviewStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if path == "/data.json":
                return self._send(200, data_path.read_bytes(), "application/json")
            if path == "/api/answers":
                return self._send(200, json.dumps(store.read()).encode(), "application/json")
            if path == "/video":
                return self._video()
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/answers":
                return self._send(404, b"not found", "text/plain")
            n = int(self.headers.get("Content-Length", 0))
            try:
                msg = json.loads(self.rfile.read(n))
                store.put(msg["kind"], str(msg["id"]), msg.get("value"))
            except (ValueError, KeyError) as e:
                return self._send(400, str(e).encode(), "text/plain")
            self._send(200, b"{}", "application/json")

        def _video(self):
            size = video.stat().st_size
            start, end = 0, size - 1
            m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if m:
                if m.group(1):
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else size - 1
                else:  # suffix range: last N bytes
                    start = max(0, size - int(m.group(2)))
                end = min(end, size - 1)
                if start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            try:
                with open(video, "rb") as fh:
                    fh.seek(start)
                    left = end - start + 1
                    while left > 0:
                        chunk = fh.read(min(CHUNK, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                pass  # the browser stops a range it no longer needs

    return Handler


def serve(data_path: Path, video: Path, answers_path: Path, port: int = 8765, open_browser: bool = True):
    store = ReviewStore(answers_path)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(Path(data_path), Path(video), store))
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Revisió oberta a {url}  (Ctrl+C per tancar)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return server
