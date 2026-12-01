#!/usr/bin/env python3
"""Lightweight local HTTP server for the cement LLM trace review interface."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


def load_eval_traces(
    benchmark_path: Path,
    eval_path: Path,
    labels_path: Path,
) -> list[dict[str, Any]]:
    """Combine eval_benchmark.jsonl, eval_cement-expert.json, and saved human labels."""
    bench_rows = [
        json.loads(line)
        for line in benchmark_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_by_id: dict[str, dict[str, Any]] = {}
    if eval_path.exists():
        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
        for item in eval_data.get("details", []):
            eval_by_id[str(item.get("id", ""))] = item

    labels: dict[str, dict[str, Any]] = {}
    if labels_path.exists():
        labels = json.loads(labels_path.read_text(encoding="utf-8"))

    traces: list[dict[str, Any]] = []
    for row in bench_rows:
        rid = str(row["id"])
        ev = eval_by_id.get(rid, {})
        lbl = labels.get(rid, {})
        msgs = row.get("messages", [])
        traces.append({
            "id": rid,
            "category": row.get("category", "unknown"),
            "system_prompt": msgs[0]["content"] if len(msgs) > 0 else "",
            "user_prompt": msgs[1]["content"] if len(msgs) > 1 else "",
            "expected_answer": msgs[2]["content"] if len(msgs) > 2 else "",
            "ground_truth": row.get("ground_truth", {}),
            "model_response": ev.get("response_preview", "(Not evaluated yet)"),
            "eval_result": {
                k: v
                for k, v in ev.items()
                if k not in ("id", "category", "response_preview")
            },
            "label": lbl.get("label"),
            "note": lbl.get("note", ""),
            "updated_at": lbl.get("updated_at"),
        })
    return traces


def _save_labels(labels_path: Path, labels: dict[str, Any]) -> None:
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = labels_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(labels_path)


def make_handler(
    ui_html_path: Path,
    benchmark_path: Path,
    eval_path: Path,
    labels_path: Path,
):
    class ReviewHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                html = ui_html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if parsed.path == "/api/traces":
                qs = parse_qs(parsed.query)
                category = qs.get("category", ["all"])[0]
                traces = load_eval_traces(benchmark_path, eval_path, labels_path)
                if category != "all":
                    traces = [t for t in traces if t["category"] == category]
                self._send_json(HTTPStatus.OK, {"traces": traces})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON"})
                return

            if self.path == "/api/label":
                trace_id = str(body.get("id", "")).strip()
                if not trace_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing trace id"})
                    return
                labels = (
                    json.loads(labels_path.read_text(encoding="utf-8"))
                    if labels_path.exists()
                    else {}
                )
                label_val = body.get("label")
                note_val = str(body.get("note", ""))
                if label_val is None and not note_val.strip():
                    labels.pop(trace_id, None)
                else:
                    labels[trace_id] = {
                        "label": label_val,
                        "note": note_val,
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                _save_labels(labels_path, labels)
                self._send_json(HTTPStatus.OK, {"ok": True, "id": trace_id, "saved": labels.get(trace_id)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ReviewHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the Cement LLM Trace Review UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--benchmark", type=Path, default=Path("data/eval_benchmark.jsonl"))
    parser.add_argument("--eval-json", type=Path, default=Path("outputs/eval_cement-expert.json"))
    parser.add_argument("--labels", type=Path, default=Path("outputs/review_labels.json"))
    args = parser.parse_args()

    ui_html = Path(__file__).with_name("index.html")
    handler = make_handler(ui_html, args.benchmark, args.eval_json, args.labels)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Cement LLM Review UI running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
