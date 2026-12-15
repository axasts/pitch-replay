import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from pitch_replay.review.server import ReviewStore, make_handler


def _server(tmp_path):
    data = tmp_path / "data.json"
    data.write_text('{"ok": 1}')
    video = tmp_path / "v.mp4"
    video.write_bytes(bytes(range(256)) * 4)
    store = ReviewStore(tmp_path / "answers.json")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(data, video, store))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_page_data_answers_and_video_ranges(tmp_path):
    srv, url = _server(tmp_path)
    try:
        assert b"Validar jugadors" in urllib.request.urlopen(url + "/").read()
        assert json.loads(urllib.request.urlopen(url + "/data.json").read()) == {"ok": 1}
        body = json.dumps({"kind": "doubts", "id": "3_1_2", "value": "other"}).encode()
        req = urllib.request.Request(url + "/api/answers", body, {"Content-Type": "application/json"})
        urllib.request.urlopen(req).read()
        req = urllib.request.Request(
            url + "/api/answers", json.dumps({"kind": "players", "id": "7", "value": "Pau"}).encode()
        )
        urllib.request.urlopen(req).read()
        saved = json.loads(urllib.request.urlopen(url + "/api/answers").read())
        assert saved["doubts"] == {"3_1_2": "other"} and saved["players"] == {"7": "Pau"}
        assert json.loads((tmp_path / "answers.json").read_text())["players"]["7"] == "Pau"
        r = urllib.request.urlopen(urllib.request.Request(url + "/video", headers={"Range": "bytes=10-19"}))
        assert r.status == 206 and r.read() == bytes(range(10, 20))
        assert r.headers["Content-Range"] == "bytes 10-19/1024"
    finally:
        srv.shutdown()
