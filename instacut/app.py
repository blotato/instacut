"""Desktop shell: a native window (pywebview) showing the web UI in instacut/ui/.

Python does the heavy work (analysis, transcription, export) and the page does
the editing. The page calls methods of `Api`:
  * in the app window through `window.pywebview.api.<method>()`
  * in dev mode (`instacut --dev`) through `POST /api/<method>`, so the same UI
    can be opened and tested in a normal browser.
The video itself is streamed to the page by a tiny local HTTP server, so the
browser engine can play and seek it without copying anything.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import secrets
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote

import webview

from . import core, export

UI_DIR = os.path.join(os.path.dirname(__file__), "ui")
VIDEO_TYPES = ("mov", "mp4", "m4v", "mkv", "webm")


# ---------------------------------------------------------------- local file server
class Server:
    """Serves the UI files and the one video that is open, on 127.0.0.1 only."""

    def __init__(self) -> None:
        self.video_path: str | None = None
        self.api: Api | None = None                 # set in dev mode only
        self.token = secrets.token_urlsafe(16)     # other local apps can't guess the video URL
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args) -> None:  # noqa: A002 - base class name
                pass

            def do_POST(self) -> None:
                name = self.path.removeprefix("/api/")
                fn = getattr(server.api, name, None) if server.api and not name.startswith("_") else None
                if fn is None:
                    return self.send_error(404)
                args = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"[]")
                try:
                    body = {"result": fn(*args)}
                except Exception as e:  # noqa: BLE001 - returned to the page
                    body = {"error": str(e)}
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                path = self.path.split("?")[0]
                if path.startswith(f"/media/{server.token}/") and server.video_path:
                    return self.send_file(server.video_path, ranged=True)
                name = "index.html" if path == "/" else path.lstrip("/")
                full = os.path.realpath(os.path.join(UI_DIR, name))
                if not full.startswith(os.path.realpath(UI_DIR) + os.sep) or not os.path.isfile(full):
                    return self.send_error(404)
                self.send_file(full)

            def send_file(self, file: str, ranged: bool = False) -> None:
                size = os.path.getsize(file)
                start, end = 0, size - 1
                rng = self.headers.get("Range") if ranged else None
                if rng and rng.startswith("bytes="):
                    a, _, b = rng[6:].split(",")[0].partition("-")
                    start = int(a) if a else max(0, size - int(b))
                    end = min(int(b), size - 1) if a and b else size - 1
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                else:
                    self.send_response(200)
                ctype = mimetypes.guess_type(file)[0] or "application/octet-stream"
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(end - start + 1))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with open(file, "rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    try:
                        while left > 0:
                            chunk = f.read(min(1 << 20, left))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            left -= len(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        pass   # the player cancelled this request, e.g. after a seek

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def video_url(self, path: str) -> str:
        self.video_path = path
        # a fresh name per open, so the player never reuses a cached earlier video
        return f"/media/{self.token}/{secrets.token_hex(4)}{os.path.splitext(path)[1]}"


# ---------------------------------------------------------------- API used by the page
class Api:
    def __init__(self, server: Server) -> None:
        self._server = server
        self._window: webview.Window | None = None
        # One thread for all ML work. The speech model loads on it at startup,
        # so it is warm by the time a video is opened.
        self._ml = ThreadPoolExecutor(max_workers=1)
        self._recognizer = self._ml.submit(core.Recognizer)
        self._ml.submit(core.vad_session)
        self._analysis: core.Analysis | None = None
        self._export: dict = {}

    def choose_file(self) -> str | None:
        if not self._window:
            return None                              # dev mode: open with ?open=/path/to/video
        types = ("Videos (" + ";".join(f"*.{t}" for t in VIDEO_TYPES) + ")",)
        res = self._window.create_file_dialog(webview.FileDialog.OPEN, file_types=types)
        return res[0] if res else None

    def analyze(self, path: str) -> dict:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Can't find {path}")
        self._analysis = self._ml.submit(lambda: core.analyze(path, self._recognizer.result())).result()
        data = self._analysis.to_json()
        data["url"] = self._server.video_url(path)
        data["pace_pad"] = core.PACE_PAD
        data["default_pace"] = core.DEFAULT_PACE
        return data

    def transcribe(self) -> list[dict]:
        a = self._analysis
        if a is None or a.audio is None:
            return []
        audio = a.audio
        words = self._ml.submit(lambda: core.transcribe(audio, a.speech, self._recognizer.result())).result()
        return [{"text": w.text, "start": round(w.start, 3), "end": round(w.end, 3)} for w in words]

    def choose_export_path(self) -> str | None:
        assert self._analysis
        src = self._analysis.path
        name = os.path.splitext(os.path.basename(src))[0] + " (instacut).mp4"
        if not self._window:
            return os.path.join(os.path.dirname(src), name)   # dev mode: no dialog
        res = self._window.create_file_dialog(webview.FileDialog.SAVE, directory=os.path.dirname(src),
                                              save_filename=name)
        if not res:
            return None
        return res if isinstance(res, str) else res[0]

    def export(self, dst: str, keep: list[list[float]], normalize: bool = True) -> None:
        """Starts the export in the background. The page polls export_status()."""
        assert self._analysis
        src = self._analysis.path
        state = self._export = {"path": dst, "progress": 0.0, "done": False, "error": None}

        def progress(p: float) -> None:
            state["progress"] = round(p, 4)

        def run() -> None:
            try:
                gain = self._analysis.gain_db if normalize and self._analysis else 0.0
                export.export(src, dst, [(float(s), float(e)) for s, e in keep], gain, progress)
                state["done"] = True
            except Exception as e:  # noqa: BLE001 - shown to the user
                state["error"] = str(e)
        threading.Thread(target=run, daemon=True).start()

    def export_status(self) -> dict:
        return self._export

    def reveal(self, path: str) -> None:
        subprocess.run(["open", "-R", path], check=False)


# ---------------------------------------------------------------- startup
def main() -> None:
    parser = argparse.ArgumentParser(prog="instacut", description="Cut silences and retakes from a video.")
    parser.add_argument("video", nargs="?", help="video to open right away")
    parser.add_argument("--dev", action="store_true",
                        help="no window: serve the UI at a local URL to open in a browser")
    args = parser.parse_args()
    start_file = os.path.abspath(args.video) if args.video else None

    server = Server()
    api = Api(server)
    url = f"http://127.0.0.1:{server.port}/"

    if args.dev:
        server.api = api
        query = "?dev" + (f"&open={quote(start_file)}" if start_file else "")
        print(f"instacut dev server: {url}{query}", flush=True)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        return

    window = webview.create_window("instacut", url, js_api=api, width=1320, height=860,
                                   min_size=(980, 640), background_color="#0d0e11")
    api._window = window

    def on_drop(e: dict) -> None:
        files = (e.get("dataTransfer") or {}).get("files") or []
        path = files[0].get("pywebviewFullPath") if files else None
        if path:
            window.evaluate_js(f"app.open({json.dumps(path)})")

    def on_loaded() -> None:
        from webview.dom import DOMEventHandler
        window.dom.document.events.drop += DOMEventHandler(on_drop, True, True)
        if start_file:
            window.evaluate_js(f"app.open({json.dumps(start_file)})")

    window.events.loaded += on_loaded
    webview.start()


if __name__ == "__main__":
    main()
