"""The local annotation tool: sheet safety, validation, the HTTP endpoints, and that it never loads the model.

Labels here are made up to exercise the mechanics; they are not annotations of anything.
"""

from __future__ import annotations

import csv
import http.client
import importlib.util
import json
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from .images import encode, scene

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "backend/scripts/annotate.py"


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("annotate", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _images(folder: Path) -> Path:
    folder.mkdir()
    for i in range(3):
        (folder / f"img{i}.png").write_bytes(encode(scene(128, 128, seed=i)))
    return folder


def _labels(tool: ModuleType, **overrides: str) -> dict[str, str]:
    return {**{d: "none" for d in tool.ev.DEFECTS}, "overall_quality": "ACCEPTABLE", "exclude": "no",
            "group": "phone", "source": "own phone", "licence": "own photo", "notes": "", "uncertain": "",
            "localized_defect": "", "localized_tiles": "", **overrides}


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_a_new_sheet_lists_every_image_with_no_labels(tool: ModuleType, tmp_path: Path) -> None:
    images = _images(tmp_path / "images")
    sheet = tool.Sheet(images, tmp_path / "annotations_C.csv", "C")
    rows = _rows(sheet.path)
    assert tuple(rows[0]) == tool.ev.COLUMNS_V2
    assert [r["image_file"] for r in rows] == ["img0.png", "img1.png", "img2.png"]
    assert all(r["annotator"] == "C" and all(r[d] == "" for d in tool.ev.DEFECTS) for r in rows)
    assert not any(sheet.complete(n) for n in sheet.files)


def test_existing_original_and_foreign_sheets_are_refused_unchanged(tool: ModuleType, tmp_path: Path) -> None:
    images = _images(tmp_path / "images")
    original = tmp_path / "annotations_A.csv"  # the 13-column layout, as the blank sheets A and B
    original.write_text(",".join(tool.ev.COLUMNS) + "\nimg0.png,A,,,,,,,,,,,\n", encoding="utf-8")
    before = original.read_bytes()
    with pytest.raises(tool.SheetError, match="not a sheet written by this tool"):
        tool.Sheet(images, original, "A")
    assert original.read_bytes() == before
    tool.Sheet(images, tmp_path / "mine.csv", "C")
    with pytest.raises(tool.SheetError, match="belongs to annotator C"):
        tool.Sheet(images, tmp_path / "mine.csv", "D")
    for code in ("AI-model", "ai2", "", "has space", "x" * 21):
        with pytest.raises(tool.SheetError):
            tool.Sheet(images, tmp_path / f"s{len(code)}.csv", code)


def test_resuming_keeps_labels_and_adds_new_images(tool: ModuleType, tmp_path: Path) -> None:
    images = _images(tmp_path / "images")
    sheet = tool.Sheet(images, tmp_path / "s.csv", "C")
    sheet.update("img1.png", _labels(tool, blur="mild"))
    (images / "img9.png").write_bytes(encode(scene(128, 128, seed=9)))
    resumed = tool.Sheet(images, tmp_path / "s.csv", "C")
    assert resumed.rows["img1.png"]["blur"] == "mild" and resumed.complete("img1.png")
    assert [r["image_file"] for r in _rows(resumed.path)][-1] == "img9.png"


def test_only_complete_valid_labels_are_saved(tool: ModuleType, tmp_path: Path) -> None:
    images = _images(tmp_path / "images")
    sheet = tool.Sheet(images, tmp_path / "s.csv", "C")
    before = sheet.path.read_bytes()
    with pytest.raises(tool.SheetError, match="choose a level for blur"):
        sheet.update("img0.png", _labels(tool, blur=""))
    with pytest.raises(tool.SheetError, match="choose the overall quality"):
        sheet.update("img0.png", _labels(tool, overall_quality=""))
    with pytest.raises(tool.SheetError, match="is labelled none"):
        sheet.update("img0.png", _labels(tool, localized_defect="noise", localized_tiles="3"))
    with pytest.raises(tool.SheetError, match="unknown fields"):
        sheet.update("img0.png", {**_labels(tool), "probability": "0.9"})
    with pytest.raises(tool.SheetError, match="unknown image"):
        sheet.update("../secret.png", _labels(tool))
    assert sheet.path.read_bytes() == before  # nothing was written

    sheet.update("img0.png", _labels(tool, blur="moderate", uncertain="blur", localized_defect="blur",
                                     localized_tiles="4;5", notes="two\nlines"))
    row = _rows(sheet.path)[0]
    assert (row["blur"], row["uncertain"], row["localized_tiles"], row["notes"]) == ("moderate", "blur", "4;5",
                                                                                    "two lines")
    for name in ("img1.png", "img2.png"):
        sheet.update(name, _labels(tool))
    # The finished sheet passes the evaluation script's own check.
    sets, files, _ = tool.ev.check_annotations(images, [sheet.path])
    assert len(files) == 3 and sets[0]["img0.png"].localized_tiles == (4, 5)
    assert not list(tmp_path.glob("*.tmp"))


@pytest.fixture()
def server(tool: ModuleType, tmp_path: Path) -> Iterator[tuple[Any, Any]]:
    sheet = tool.Sheet(_images(tmp_path / "images"), tmp_path / "s.csv", "C")
    httpd = tool.serve(sheet, 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd, sheet
    finally:
        httpd.shutdown()
        httpd.server_close()


def _request(httpd: Any, method: str, path: str, body: bytes | None = None,
             headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
    connection.request(method, path, body=body, headers=headers or {})
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response.status, dict(response.getheaders()), data


def test_server_listens_on_localhost_and_shows_no_model_output(server: tuple[Any, Any]) -> None:
    httpd, sheet = server
    assert httpd.server_address[0] == "127.0.0.1"
    status, headers, page = _request(httpd, "GET", "/")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    status, _, body = _request(httpd, "GET", "/api/session")
    session = json.loads(body)
    assert status == 200 and session["annotator"] == "C" and len(session["images"]) == 3
    text = (body + page).decode("utf-8").lower()
    for word in ("probability", "threshold", "predicted", "score"):
        assert word not in text
    status, headers, image = _request(httpd, "GET", "/images/img1.png")
    assert status == 200 and headers["Content-Type"] == "image/png"
    assert image == (sheet.images / "img1.png").read_bytes()
    for path in ("/images/..%2Fs.csv", "/images/s.csv", "/images/", "/nothing"):
        assert _request(httpd, "GET", path)[0] == 404


def test_server_saves_valid_labels_and_refuses_the_rest(tool: ModuleType, server: tuple[Any, Any]) -> None:
    httpd, sheet = server
    json_header = {"Content-Type": "application/json"}
    status, _, body = _request(httpd, "POST", "/api/rows/img0.png", json.dumps(_labels(tool)).encode(), json_header)
    assert status == 200 and json.loads(body)["complete"] == 1
    assert _rows(sheet.path)[0]["overall_quality"] == "ACCEPTABLE"
    before = sheet.path.read_bytes()
    form = {"Content-Type": "application/x-www-form-urlencoded"}  # what another site could send without CORS
    assert _request(httpd, "POST", "/api/rows/img1.png", json.dumps(_labels(tool)).encode(), form)[0] == 415
    bad = json.dumps(_labels(tool, noise="loud")).encode()
    status, _, body = _request(httpd, "POST", "/api/rows/img1.png", bad, json_header)
    assert status == 400 and "noise" in json.loads(body)["error"]
    assert _request(httpd, "POST", "/api/rows/img1.png", b"[1]", json_header)[0] == 400
    assert _request(httpd, "POST", "/api/rows/img1.png", b"{", json_header)[0] == 400
    assert _request(httpd, "POST", "/api/rows/nope.png", json.dumps(_labels(tool)).encode(), json_header)[0] == 400
    assert sheet.path.read_bytes() == before


def test_the_tool_never_imports_the_model() -> None:
    # Run the script's own start-up (imports and argument parsing) in a fresh interpreter, then list what it loaded.
    probe = (f"import runpy, sys\nsys.argv = ['annotate.py', '--help']\n"
             f"try:\n    runpy.run_path({str(SCRIPT)!r}, run_name='__main__')\nexcept SystemExit:\n    pass\n"
             "print(sorted(m for m in sys.modules if m.split('.')[0] in ('pixeliq', 'sklearn', 'joblib', 'ml')))")
    output = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True,
                            cwd=ROOT).stdout
    assert output.strip().splitlines()[-1] == "[]"
