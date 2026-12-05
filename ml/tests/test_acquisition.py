"""Offline tests of the Wikimedia Commons acquisition logic (no network access)."""

from __future__ import annotations

from typing import Any

import pytest

from ml.data_engineering.acquisition import (
    LICENSE_PATTERN,
    AcquisitionConfig,
    _candidate_from_page,
    _http_get,
    normalise_author,
    plain_text,
)


@pytest.mark.parametrize("name,allowed", [
    ("CC0", True), ("CC0 1.0", True), ("Public domain", True), ("CC BY 4.0", True), ("CC BY-SA 3.0", True),
    ("CC BY-SA 2.0 de", True), ("CC BY 2.5", True),
    ("GFDL 1.2", False), ("CC BY-NC 4.0", False), ("CC BY-ND 4.0", False), ("All rights reserved", False),
    ("CC BY-SA 4.0 or GFDL", False), ("", False),
])
def test_licence_allow_list(name: str, allowed: bool) -> None:
    assert bool(LICENSE_PATTERN.match(name)) is allowed


def test_html_is_stripped_and_authors_normalised() -> None:
    raw = '<a href="//commons.wikimedia.org/wiki/User:X" title="User:X">Jöhann &amp; Co</a>'
    assert plain_text(raw) == "Jöhann & Co"
    assert normalise_author("Johann  Jaritz") == normalise_author("johann-jaritz") == "johann-jaritz"
    assert normalise_author("") == "unknown"


def _page(**overrides: Any) -> dict[str, Any]:
    info: dict[str, Any] = {
        "mime": "image/jpeg", "width": 4000, "height": 3000, "sha1": "abc",
        "thumburl": "https://upload.wikimedia.org/x/1920px-a.jpg", "descriptionurl": "https://commons.wikimedia.org/wiki/File:A.jpg",
        "extmetadata": {"LicenseShortName": {"value": "CC BY-SA 4.0"}, "Artist": {"value": "<b>Ann</b>"},
                        "LicenseUrl": {"value": "https://creativecommons.org/licenses/by-sa/4.0"},
                        "AttributionRequired": {"value": "true"}},
    }
    info.update(overrides)
    return {"pageid": 7, "title": "File:A.jpg", "imageinfo": [info]}


def test_valid_page_becomes_candidate() -> None:
    candidate, reason = _candidate_from_page(_page(), AcquisitionConfig())
    assert reason == "ok" and candidate is not None
    assert candidate["author"] == "Ann" and candidate["license"] == "CC BY-SA 4.0"
    assert candidate["attribution_required"] is True


@pytest.mark.parametrize("overrides,reason", [
    ({"mime": "image/tiff"}, "mime_not_allowed"),
    ({"width": 1200, "height": 900}, "original_too_small"),
    ({"width": 9000, "height": 2000}, "aspect_ratio_too_extreme"),
    ({"extmetadata": {"LicenseShortName": {"value": "GFDL 1.2"}}}, "license_not_allowed"),
])
def test_ineligible_pages_are_rejected_with_reason(overrides: dict[str, Any], reason: str) -> None:
    candidate, got = _candidate_from_page(_page(**overrides), AcquisitionConfig())
    assert candidate is None and got == reason


def test_non_https_urls_are_refused() -> None:
    with pytest.raises(ValueError, match="non-HTTPS"):
        _http_get("file:///etc/passwd")
