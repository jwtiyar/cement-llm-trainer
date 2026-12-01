#!/usr/bin/env python3
"""Zero-dependency stdlib HTTP server for interactive Error Discovery."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "error_discovery_data"

API_FILES = {
    "/api/samples": "samples.json",
    "/api/annotations": "annotations.json",
    "/api/graph": "graph.json",
    "/api/patterns": "patterns.json",
    "/api/suggestions": "suggestions.json",
}


class ErrorDiscoveryHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, data: Any, status: int = 200) -> None:
        self._send_bytes(json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            html_path = DATA_DIR / "index.html"
            if not html_path.exists():
                self._send_bytes(b"Missing index.html", "text/plain", 404)
                return
            self._send_bytes(html_path.read_bytes(), "text/html; charset=utf-8")
            return

        if path in API_FILES:
            fpath = DATA_DIR / API_FILES[path]
            if not fpath.exists():
                default = {"nodes": []} if path == "/api/graph" else []
                self._send_json(default)
                return
            self._send_bytes(fpath.read_bytes(), "application/json; charset=utf-8")
            return

        self._send_json({"error": "not_found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in API_FILES or path == "/api/graph":
            self._send_json({"error": "not_found"}, status=404)
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            self._send_json({"error": f"invalid_json: {exc}"}, status=400)
            return

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        fpath = DATA_DIR / API_FILES[path]
        fpath.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self._send_json({"ok": True, "count": len(payload) if isinstance(payload, list) else 1})


def main() -> None:
    parser = argparse.ArgumentParser(description="Error Discovery Review Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), ErrorDiscoveryHandler)
    print(f"Error Discovery UI running at http://{args.host}:{args.port} (data: {DATA_DIR})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
