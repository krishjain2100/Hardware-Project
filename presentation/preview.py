#!/usr/bin/env python3
"""Watch the Beamer sources and serve a live slide preview on localhost (macOS)."""
import argparse
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".preview"
PUBLIC = CACHE / "public"
STATE = {"phase": "building", "revision": "", "pages": 0, "frames": []}
LOCK = threading.Lock()


def update(**values):
    with LOCK:
        STATE.update(values)


def snapshot():
    sources = [p for p in ROOT.iterdir()
               if p.suffix in {".tex", ".md", ".py", ".sh", ".swift"}
               and p.name not in {"notes.tex", "speaker_notes.md", "local_fonts.tex"}]
    sources += [p for p in (ROOT / "assets").rglob("*") if p.is_file()]
    return tuple(sorted((str(p), p.stat().st_mtime_ns, p.stat().st_size)
                        for p in sources if p.exists()))


def build():
    update(phase="building")
    log = PUBLIC / "build.log"
    try:
        with log.open("w") as stream:
            renderer = CACHE / "render_preview"
            source = ROOT / "render_preview.swift"
            if not renderer.exists() or source.stat().st_mtime > renderer.stat().st_mtime:
                subprocess.run(["swiftc", "-module-cache-path", str(CACHE / "swift-cache"),
                                str(source), "-o", str(renderer)],
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
            # Isolate compilation so a failed edit cannot replace the last good PDF.
            with tempfile.TemporaryDirectory(dir=CACHE) as temporary:
                stage = Path(temporary)
                for path in ROOT.iterdir():
                    if path.is_file() and path.suffix in {".tex", ".py", ".sh", ".md"}:
                        shutil.copy2(path, stage / path.name)
                shutil.copytree(ROOT / "assets", stage / "assets")
                subprocess.run(["bash", str(stage / "build.sh")], cwd=stage,
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
                revision = str(time.time_ns())
                destination = PUBLIC / revision
                result = subprocess.run([str(renderer), str(stage / "slides.pdf"),
                                         str(destination)], stdout=subprocess.PIPE,
                                        stderr=stream, text=True, check=True)
                pages = int(result.stdout.strip())
                frames = [[int(start), int(end)] for start, end in re.findall(
                    r"\\beamer@framepages\s*\{(\d+)\}\{(\d+)\}",
                    (stage / "slides.nav").read_text())]
                if not frames or [p for start, end in frames for p in range(start, end + 1)] != list(range(1, pages + 1)):
                    raise ValueError("Slide/reveal mapping does not match the rendered PDF")
                (destination / "frames.json").write_text(json.dumps(frames))
                for name in ("slides.pdf", "slides_with_notes.pdf"):
                    shutil.copy2(stage / name, destination / name)
                    pending = ROOT / (".preview-" + name)
                    shutil.copy2(stage / name, pending)
                    os.replace(pending, ROOT / name)
                for name in ("notes.tex", "speaker_notes.md"):
                    shutil.copy2(stage / name, ROOT / name)
                update(phase="ready", revision=revision, pages=pages, frames=frames)
                print(f"Preview updated: {len(frames)} slides / {pages} reveal pages", flush=True)
    except Exception as error:
        with log.open("a") as stream:
            stream.write(f"\n{error}\n")
        update(phase="error")
        print(f"Build failed; see {log}", flush=True)


def watch():
    previous = snapshot()
    build()
    while True:
        time.sleep(0.5)
        current = snapshot()
        if current != previous:
            time.sleep(0.5)  # Debounce multi-file saves.
            previous = snapshot()
            build()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(PUBLIC), **kwargs)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in {"/", "/status"}:
            if path == "/":
                data = (ROOT / "preview.html").read_bytes()
                content_type = "text/html; charset=utf-8"
            else:
                with LOCK:
                    data = json.dumps(STATE).encode()
                content_type = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        else:
            super().do_GET()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=watch, daemon=True).start()
    print(f"Live presentation: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()
