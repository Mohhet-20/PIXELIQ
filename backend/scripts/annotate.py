"""Local annotation tool for the real-world evaluation (protocol: docs/real-world-evaluation.md).

A small web page, served from this computer only (127.0.0.1), that shows one image at a time and records one
person's labels in a CSV sheet the evaluation script reads (``evaluate_real_world.py``). It never imports or
runs the model and shows no prediction or score, so labels stay blind to PIXELIQ's output.

    .venv/Scripts/python backend/scripts/annotate.py --images evaluation/real-world/images \\
        --annotator C --sheet evaluation/real-world/annotations_C.csv
    # then open http://127.0.0.1:8765 in a browser; Ctrl+C stops the server

* One sheet per annotator. Each annotator labels independently, in their own sheet and their own session.
* A new sheet lists every image with empty labels. An existing sheet is resumed only if this tool wrote it for
  the same annotator; a sheet in the original 13-column layout (such as annotations_A.csv or
  annotations_B.csv) or another annotator's sheet is refused and never modified.
* Every save rewrites the sheet atomically (temporary file, then rename), so an interrupted save cannot leave
  a half-written file.
* An image is saved only when all six defects and the overall quality have been chosen; nothing is filled in
  by default. Annotator codes starting with "AI" are refused: this tool is for human labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import os
import re
import sys
import threading
from collections.abc import Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_real_world as ev  # shares the sheet layout and validation; imports no model

PAGE = Path(__file__).resolve().parent / "annotator" / "index.html"
CODE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,19}$")
HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_BODY_BYTES = 64 * 1024


class SheetError(ValueError):
    pass


class Sheet:
    """One annotator's sheet: rows in image order, saved atomically after every change."""

    def __init__(self, images: Path, path: Path, annotator: str) -> None:
        if not CODE_PATTERN.match(annotator):
            raise SheetError("the annotator code must be 1-20 letters, digits, '-' or '_', starting with a letter "
                             "or digit")
        if annotator.upper().startswith("AI"):
            raise SheetError("annotator codes starting with 'AI' mark AI-generated labels; this tool records "
                             "human labels only")
        self.images = images
        self.path = path
        self.annotator = annotator
        self.lock = threading.Lock()
        self.files = ev.image_files(images)
        if not self.files:
            raise SheetError(f"{images} contains no image files")
        self.rows: dict[str, dict[str, str]] = {}
        if path.exists():
            self._load()
        else:
            self.rows = {name: self._blank(name) for name in self.files}
            self._save()

    def _blank(self, name: str) -> dict[str, str]:
        return {column: "" for column in ev.COLUMNS_V2} | {"image_file": name, "annotator": self.annotator}

    def _load(self) -> None:
        with self.path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            header = tuple(reader.fieldnames or ())
            rows = list(reader)
        if header != ev.COLUMNS_V2:
            raise SheetError(f"{self.path.name} is not a sheet written by this tool (its columns differ); it is "
                             "left unchanged. Choose a new file name.")
        others = sorted({row["annotator"] for row in rows} - {self.annotator})
        if others:
            raise SheetError(f"{self.path.name} belongs to annotator {', '.join(others)}; it is left unchanged. "
                             "Each annotator uses their own sheet.")
        self.rows = {row["image_file"]: {c: row.get(c) or "" for c in ev.COLUMNS_V2} for row in rows}
        added = [name for name in self.files if name not in self.rows]
        for name in added:
            self.rows[name] = self._blank(name)
        if added:
            self._save()

    def _save(self) -> None:
        temporary = self.path.with_name(self.path.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=ev.COLUMNS_V2)
            writer.writeheader()
            for name in self.files + sorted(set(self.rows) - set(self.files)):
                writer.writerow(self.rows[name])
        os.replace(temporary, self.path)

    def complete(self, name: str) -> bool:
        row = self.rows[name]
        return all(row[d] in ev.SEVERITIES for d in ev.DEFECTS) and row["overall_quality"] in ev.QUALITIES

    def session(self) -> dict[str, Any]:
        return {"annotator": self.annotator, "sheet": self.path.name,
                "schema": {"defects": list(ev.DEFECTS), "severities": list(ev.SEVERITIES),
                           "qualities": list(ev.QUALITIES), "groups": list(ev.GROUPS), "grid": 4},
                "images": [{"name": n, "row": self.rows[n], "complete": self.complete(n)} for n in self.files]}

    def update(self, name: str, fields: Mapping[str, Any]) -> dict[str, str]:
        """Validate one image's labels with the evaluation script's own rules, then save the sheet."""
        if name not in self.rows or name not in self.files:
            raise SheetError("unknown image")
        allowed = set(ev.COLUMNS_V2) - {"image_file", "annotator"}
        unknown = sorted(set(fields) - allowed)
        if unknown:
            raise SheetError(f"unknown fields: {', '.join(unknown)}")
        if not all(isinstance(v, str) and len(v) <= 2000 for v in fields.values()):
            raise SheetError("every field must be text of at most 2000 characters")
        row = self.rows[name] | {k: str(v).strip() for k, v in fields.items()}
        row["notes"] = " ".join(row["notes"].split())  # one line in the CSV
        problems = _validate(row)
        if problems:
            raise SheetError("; ".join(problems))
        with self.lock:
            self.rows[name] = row
            self._save()
        return row


def _validate(row: Mapping[str, str]) -> list[str]:
    """The checks of ``evaluate_real_world.read_annotations`` applied to a single row."""
    problems = []
    severity = {}
    for defect in ev.DEFECTS:
        value = row[defect].lower()
        if value not in ev.SEVERITIES:
            problems.append(f"choose a level for {defect}")
        else:
            severity[defect] = ev.SEVERITIES.index(value)
    if row["overall_quality"].upper() not in ev.QUALITIES:
        problems.append("choose the overall quality")
    if row["exclude"] not in ("yes", "no"):
        problems.append("exclude must be yes or no")
    ev._read_extras(row, severity, "this image", problems)
    return problems


def make_handler(sheet: Sheet) -> type[BaseHTTPRequestHandler]:
    page = PAGE.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        server_version = "PIXELIQ-annotator"
        sys_version = ""

        def log_message(self, format: str, *args: Any) -> None:
            return  # image names can be personal; keep them out of the terminal

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; img-src 'self'; style-src 'self' 'unsafe-inline'; "
                             "script-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: Any) -> None:
            self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
            elif self.path == "/api/session":
                with sheet.lock:
                    self._json(HTTPStatus.OK, sheet.session())
            elif self.path.startswith("/images/"):
                name = unquote(self.path[len("/images/"):])
                if name not in sheet.files:  # only listed files: no paths, no traversal
                    self._json(HTTPStatus.NOT_FOUND, {"error": "unknown image"})
                    return
                kind = mimetypes.guess_type(name)[0] or "application/octet-stream"
                self._send(HTTPStatus.OK, (sheet.images / name).read_bytes(), kind)
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def _refuse(self, status: int, message: str) -> None:
            """Reply with an error after reading the declared body (up to the size limit). Closing a socket that
            still holds unread request data makes the OS reset the connection, which can destroy the reply
            before the client reads it (seen on Windows); a larger body closes the connection instead."""
            length = int(self.headers.get("Content-Length") or 0)
            if 0 < length <= MAX_BODY_BYTES:
                self.rfile.read(length)
            elif length > MAX_BODY_BYTES:
                self.close_connection = True
            self._json(status, {"error": message})

        def do_POST(self) -> None:
            if not self.path.startswith("/api/rows/"):
                self._refuse(HTTPStatus.NOT_FOUND, "not found")
                return
            # A JSON content type cannot be sent cross-site without a CORS preflight, which this server never
            # answers, so another web page cannot write to the sheet.
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                self._refuse(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send application/json")
                return
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY_BYTES:
                self._refuse(HTTPStatus.BAD_REQUEST, "empty or oversized body")
                return
            try:
                fields = json.loads(self.rfile.read(length))
                if not isinstance(fields, dict):
                    raise SheetError("send a JSON object")
                row = sheet.update(unquote(self.path[len("/api/rows/"):]), fields)
            except (SheetError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            with sheet.lock:
                done = sum(sheet.complete(n) for n in sheet.files)
            self._json(HTTPStatus.OK, {"row": row, "complete": done, "total": len(sheet.files)})

    return Handler


def serve(sheet: Sheet, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((HOST, port), make_handler(sheet))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, required=True, help="folder of images to label")
    parser.add_argument("--annotator", required=True, help="your annotator code, e.g. C")
    parser.add_argument("--sheet", type=Path, required=True,
                        help="your CSV sheet: created if missing, resumed if this tool wrote it for you")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    try:
        sheet = Sheet(args.images, args.sheet, args.annotator.strip())
    except (SheetError, ev.AnnotationError) as exc:
        print(f"[annotate] refused: {exc}", file=sys.stderr)
        return 2
    server = serve(sheet, args.port)
    done = sum(sheet.complete(n) for n in sheet.files)
    print(f"[annotate] {done} of {len(sheet.files)} images labelled in {args.sheet}")
    print(f"[annotate] open http://{HOST}:{server.server_address[1]} ; Ctrl+C stops (every save is already written)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
