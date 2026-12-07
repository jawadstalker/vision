import hashlib
import io
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src.datasets.downloader import download_resumable, fetch_scene, resolve_url


def make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for k, v in entries.items():
            z.writestr(k, v)
    return buf.getvalue()


class Server:
    """Tiny HTTP server: serves {path: bytes}, supports Range, can cut the first N responses short,
    can ignore Range, and records every request."""

    def __init__(self, files, cut_first=0, ignore_range=False):
        self.files, self.cut_first, self.ignore_range = files, cut_first, ignore_range
        self.requests: list[tuple[str, str | None]] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                rng = self.headers.get("Range")
                outer.requests.append((self.path, rng))
                data = outer.files.get(self.path.split("?")[0])
                if data is None:
                    self.send_response(404); self.end_headers(); return
                start = 0
                if rng and not outer.ignore_range:
                    start = int(rng.split("=")[1].rstrip("-"))
                    if start >= len(data):
                        self.send_response(416); self.send_header("Content-Range", f"bytes */{len(data)}")
                        self.end_headers(); return
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                else:
                    self.send_response(200)
                body = data[start:]
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if outer.cut_first > 0:
                    outer.cut_first -= 1
                    self.wfile.write(body[: len(body) // 2])        # connection drops half way
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self.wfile.write(body)

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


DATA = bytes(range(256)) * 4000          # about 1 MB


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_interrupted_connection_is_resumed(tmp_path):
    srv = Server({"/f.bin": DATA}, cut_first=2)
    try:
        out = download_resumable(srv.url + "/f.bin", tmp_path / "f.bin", chunk=64_000, backoff=0,
                                 log=lambda m: None)
    finally:
        srv.close()
    assert sha(out.read_bytes()) == sha(DATA) and not (tmp_path / "f.bin.part").exists()
    ranges = [r for _, r in srv.requests]
    assert ranges[0] is None and all(r and r.startswith("bytes=") for r in ranges[1:]) and len(ranges) >= 3


def test_existing_partial_file_is_continued_after_a_crash(tmp_path):
    (tmp_path / "f.bin.part").write_bytes(DATA[:400_000])           # left over by a power loss
    srv = Server({"/f.bin": DATA})
    try:
        out = download_resumable(srv.url + "/f.bin", tmp_path / "f.bin", backoff=0, log=lambda m: None)
    finally:
        srv.close()
    assert sha(out.read_bytes()) == sha(DATA)
    assert srv.requests == [("/f.bin", "bytes=400000-")]            # only the missing part was requested


def test_server_without_range_support_restarts_cleanly(tmp_path):
    (tmp_path / "f.bin.part").write_bytes(b"garbage" * 1000)
    msgs = []
    srv = Server({"/f.bin": DATA}, ignore_range=True)
    try:
        out = download_resumable(srv.url + "/f.bin", tmp_path / "f.bin", backoff=0, log=msgs.append)
    finally:
        srv.close()
    assert sha(out.read_bytes()) == sha(DATA)
    assert any("ignored the Range header" in m for m in msgs)


def test_already_complete_part_and_permanent_failure(tmp_path):
    (tmp_path / "f.bin.part").write_bytes(DATA)                      # finished but not renamed
    srv = Server({"/f.bin": DATA})
    try:
        out = download_resumable(srv.url + "/f.bin", tmp_path / "f.bin", backoff=0, log=lambda m: None)
        assert out.read_bytes() == DATA
        with pytest.raises(Exception):                                # 404 never succeeds
            download_resumable(srv.url + "/missing.bin", tmp_path / "m.bin", retries=2, backoff=0,
                               log=lambda m: None)
    finally:
        srv.close()


def test_fetch_scene_downloads_extracts_and_skips(tmp_path):
    cam = make_zip({"leopard/forward_left_narrow/images/0063_1.jpg": b"jpg"})
    ann = make_zip({"bounding_boxes/0063_1.json": b"[]", "lane_lines/0063_1.json": b"[]"})
    files = {resolve_url("", "Torc-Robotics/TruckDrive", "TruckDrive/scene_x/camera.zip"): cam,
             resolve_url("", "Torc-Robotics/TruckDrive", "TruckDrive/scene_x/annotations.zip"): ann}
    files = {k.replace("%2F", "/"): v for k, v in files.items()}
    srv = Server(files, cut_first=1)
    msgs = []
    try:
        done = fetch_scene("scene_x", tmp_path, archives=("camera", "annotations"), token="tok",
                           endpoint=srv.url, backoff=0, log=msgs.append)
        assert done == ["camera", "annotations"]
        sd = tmp_path / "TruckDrive" / "scene_x"
        assert (sd / "camera" / "leopard" / "forward_left_narrow" / "images" / "0063_1.jpg").read_bytes() == b"jpg"
        assert (sd / "annotations" / "bounding_boxes" / "0063_1.json").exists()
        assert not list(sd.glob("*.zip")) and not list(sd.glob("*.part"))     # zips removed
        n_requests = len(srv.requests)
        again = fetch_scene("scene_x", tmp_path, archives=("camera", "annotations"), endpoint=srv.url,
                            backoff=0, log=msgs.append)
        assert again == [] and len(srv.requests) == n_requests               # nothing downloaded again
    finally:
        srv.close()
