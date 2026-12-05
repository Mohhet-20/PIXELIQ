"""Acquisition of openly licensed source photographs from Wikimedia Commons "Quality images".

Why this source: every file carries machine-readable licence and author metadata, and "Quality
images" are community-reviewed for technical quality (sharpness, exposure, noise). Only files under an
allow-listed open licence are kept. Images are downloaded as Wikimedia-rendered thumbnails (fixed
width) rather than originals to bound bandwidth; this is a documented limitation.

Sampling: the search API's random order restricted to the category (``gsrsort=random``). That order is
a fixed pseudo-random permutation for a given query (repeating a request returns the same files), so
the selection pages through it with ``gsroffset``. An earlier design (date-ordered listing from seeded start
points) was abandoned because consecutive members are usually one prolific photographer's series, so
the per-author cap rejected almost everything. Server-side randomness cannot be seeded; reproducibility
of the *source set* is instead provided by ``metadata.jsonl``, which freezes the selected files and
their SHA-256, and by :func:`download_from_metadata`, which re-downloads exactly those files.

Leakage control: at most ``max_per_author`` files per author, and the author becomes the ``group`` so
the splitter keeps each author's images in one partition.

Uses only the Python standard library; no API key, no paid or AI services.
"""

from __future__ import annotations

import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .fileio import read_jsonl, sha256_bytes, write_json, write_jsonl

API_URL = "https://commons.wikimedia.org/w/api.php"
CATEGORY = "Category:Quality images"
USER_AGENT = "PIXELIQ-dataset-builder/1.0 (educational image-quality research; non-commercial)"
# Open licences only; ported CC variants (e.g. "CC BY-SA 2.0 de") are the same licence adapted to a jurisdiction.
LICENSE_PATTERN = re.compile(
    r"^(CC0(?: 1\.0)?|Public domain|CC BY(?:-SA)? (?:1\.0|2\.0|2\.5|3\.0|4\.0)(?: [a-z]{2})?)$"
)
ALLOWED_MIME = {"image/jpeg": "jpg", "image/png": "png"}
_TAG = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class AcquisitionConfig:
    target_count: int = 650
    batch_size: int = 50
    max_requests: int = 80
    max_per_author: int = 2
    thumb_width: int = 1920
    min_original_long_side: int = 1600
    max_aspect_ratio: float = 2.4
    api_delay_s: float = 1.0
    request_delay_s: float = 0.25
    # Two concurrent downloads: uncached thumbnails take seconds to render server-side.
    download_workers: int = 2


def plain_text(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(html.unescape(_TAG.sub(" ", value)).split())


def normalise_author(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "unknown"


def _http_get(url: str, *, retries: int = 5, timeout: float = 60.0) -> bytes:
    if not url.startswith("https://"):
        raise ValueError(f"refusing non-HTTPS URL: {url[:80]}")
    delay = 2.0
    for attempt in range(retries):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
        try:
            # Scheme is restricted to https above.
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                return bytes(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                retry_after = exc.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else delay
                print(f"[http] {exc.code} for {url[:90]}... retrying in {wait:.0f}s", flush=True)
                time.sleep(wait)
                delay *= 2
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < retries - 1:
                print(f"[http] {type(exc).__name__}: {exc} ... retrying in {delay:.0f}s", flush=True)
                time.sleep(delay)
                delay *= 2
                continue
            raise
    raise RuntimeError("unreachable")


def _query_random(cfg: AcquisitionConfig, offset: int) -> list[dict[str, Any]]:
    params = {
        "action": "query", "format": "json", "formatversion": "2", "maxlag": "5",
        "generator": "search", "gsrsearch": f"incategory:{CATEGORY.split(':', 1)[1].replace(' ', '_')}",
        "gsrnamespace": "6", "gsrsort": "random", "gsrlimit": str(cfg.batch_size), "gsroffset": str(offset),
        "prop": "imageinfo", "iiprop": "url|size|mime|sha1|extmetadata",
        "iiurlwidth": str(cfg.thumb_width),
        "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|AttributionRequired",
    }
    payload = json.loads(_http_get(f"{API_URL}?{urllib.parse.urlencode(params)}"))
    pages = payload.get("query", {}).get("pages", [])
    return sorted((p for p in pages if isinstance(p, dict)), key=lambda p: int(p.get("pageid", 0)))


def _candidate_from_page(page: dict[str, Any], cfg: AcquisitionConfig) -> tuple[dict[str, Any] | None, str]:
    infos = page.get("imageinfo") or []
    if not infos:
        return None, "no_imageinfo"
    info = infos[0]
    mime = info.get("mime")
    if mime not in ALLOWED_MIME:
        return None, "mime_not_allowed"
    width, height = int(info.get("width", 0)), int(info.get("height", 0))
    if min(width, height) == 0 or max(width, height) < cfg.min_original_long_side:
        return None, "original_too_small"
    if max(width, height) / min(width, height) > cfg.max_aspect_ratio:
        return None, "aspect_ratio_too_extreme"
    meta = info.get("extmetadata", {})
    license_name = plain_text(meta.get("LicenseShortName", {}).get("value"))
    if not LICENSE_PATTERN.match(license_name):
        return None, "license_not_allowed"
    author = plain_text(meta.get("Artist", {}).get("value")) or "unknown"
    thumb_url = info.get("thumburl") or info.get("url")
    if not thumb_url:
        return None, "no_url"
    return {
        "pageid": int(page["pageid"]),
        "title": str(page.get("title", "")),
        "description_url": info.get("descriptionurl"),
        "license": license_name,
        "license_url": plain_text(meta.get("LicenseUrl", {}).get("value")) or None,
        "author": author,
        "attribution_required": plain_text(meta.get("AttributionRequired", {}).get("value")) == "true",
        "original_width": width,
        "original_height": height,
        "original_sha1": info.get("sha1"),
        "mime": mime,
        "download_url": thumb_url,
    }, "ok"


def select_candidates(cfg: AcquisitionConfig, log: Any = print) -> tuple[list[dict[str, Any]], dict[str, int]]:
    selected: list[dict[str, Any]] = []
    seen_pages: set[int] = set()
    per_author: dict[str, int] = {}
    reasons: dict[str, int] = {}
    for request_index in range(cfg.max_requests):
        if len(selected) >= cfg.target_count:
            break
        for page in _query_random(cfg, offset=request_index * cfg.batch_size):
            if len(selected) >= cfg.target_count:
                break
            if int(page.get("pageid", -1)) in seen_pages:
                reasons["already_selected"] = reasons.get("already_selected", 0) + 1
                continue
            candidate, reason = _candidate_from_page(page, cfg)
            if candidate is None:
                reasons[reason] = reasons.get(reason, 0) + 1
                continue
            author_key = normalise_author(candidate["author"])
            if per_author.get(author_key, 0) >= cfg.max_per_author:
                reasons["author_cap"] = reasons.get("author_cap", 0) + 1
                continue
            per_author[author_key] = per_author.get(author_key, 0) + 1
            seen_pages.add(candidate["pageid"])
            selected.append(candidate)
        log(f"[select] requests={request_index + 1} selected={len(selected)}")
        time.sleep(cfg.api_delay_s)
    return selected, reasons


def _download_one(candidate: dict[str, Any], out_dir: Path, cfg: AcquisitionConfig,
                  log: Any) -> dict[str, Any] | None:
    ext = ALLOWED_MIME[candidate["mime"]]
    relative = f"images/commons_{candidate['pageid']}.{ext}"
    path = out_dir / relative
    if not path.is_file():
        try:
            data = _http_get(candidate["download_url"])
        except (urllib.error.URLError, TimeoutError) as exc:
            log(f"[download] failed pageid={candidate['pageid']}: {exc}")
            return None
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        time.sleep(cfg.request_delay_s)
    data = path.read_bytes()
    return {
        "file": relative,
        "original_id": f"commons:{candidate['pageid']}",
        "title": candidate["title"],
        "description_url": candidate["description_url"],
        "license": candidate["license"],
        "license_url": candidate["license_url"],
        "attribution": f"{candidate['author']} / Wikimedia Commons ({candidate['license']})",
        "author": candidate["author"],
        "attribution_required": candidate["attribution_required"],
        "group": f"commons-author:{normalise_author(candidate['author'])}",
        "original_width": candidate["original_width"],
        "original_height": candidate["original_height"],
        "original_sha1": candidate["original_sha1"],
        "download_url": candidate["download_url"],
        "downloaded_sha256": sha256_bytes(data),
        "downloaded_bytes": len(data),
    }


def download_candidates(candidates: list[dict[str, Any]], out_dir: Path, cfg: AcquisitionConfig,
                        log: Any = print) -> list[dict[str, Any]]:
    """Download each candidate's thumbnail and write the ``metadata.jsonl`` sidecar for the loader."""
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    sidecar: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, cfg.download_workers)) as pool:
        futures = [pool.submit(_download_one, c, out_dir, cfg, log) for c in candidates]
        for position, future in enumerate(as_completed(futures), start=1):
            entry = future.result()
            if entry is not None:
                sidecar.append(entry)
            if position % 50 == 0:
                log(f"[download] {position}/{len(candidates)}")
    sidecar.sort(key=lambda entry: entry["file"])
    write_jsonl(out_dir / "metadata.jsonl", sidecar)
    return sidecar


def download_from_metadata(metadata_path: Path, out_dir: Path, cfg: AcquisitionConfig,
                           log: Any = print) -> dict[str, Any]:
    """Re-create a frozen source set: download exactly the files listed in an existing ``metadata.jsonl``
    and verify each file's SHA-256. Mismatches (file changed on Commons) are reported, not accepted."""
    entries = read_jsonl(metadata_path)
    mismatched: list[str] = []
    for entry in entries:
        path = out_dir / entry["file"]
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            data = _http_get(entry["download_url"])
            tmp = path.with_name(f".{path.name}.tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
            time.sleep(cfg.request_delay_s)
        if sha256_bytes(path.read_bytes()) != entry["downloaded_sha256"]:
            mismatched.append(entry["file"])
            path.unlink()
    kept = [e for e in entries if e["file"] not in mismatched]
    write_jsonl(out_dir / "metadata.jsonl", kept)
    log(f"[reproduce] {len(kept)} of {len(entries)} files verified; {len(mismatched)} changed upstream")
    return {"listed": len(entries), "verified": len(kept), "mismatched": mismatched}


def acquire(out_dir: Path, cfg: AcquisitionConfig, log: Any = print) -> dict[str, Any]:
    started = datetime.now(tz=UTC).isoformat()
    candidates, reasons = select_candidates(cfg, log)
    sidecar = download_candidates(candidates, out_dir, cfg, log)
    record = {
        "source": "Wikimedia Commons",
        "category": CATEGORY,
        "api": API_URL,
        "config": cfg.__dict__,
        "started_at": started,
        "finished_at": datetime.now(tz=UTC).isoformat(),
        "selected": len(candidates),
        "downloaded": len(sidecar),
        "rejected_at_selection": dict(sorted(reasons.items())),
        "sampling": "search API, gsrsort=random within the category, paged with gsroffset (server-defined order)",
        "note": "metadata.jsonl freezes the exact files used; reproduce with --from-metadata.",
    }
    write_json(out_dir / "acquisition.json", record)
    return record
