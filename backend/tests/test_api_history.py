"""Persistence and history: round trip, ordering, pagination, filters, transactions, schema version, model card."""

from __future__ import annotations

import datetime as dt
import json
import logging
import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import LargeBinary, inspect, select, text
from sqlalchemy.exc import IntegrityError, OperationalError

from pixeliq.core.errors import DatabaseUnavailableError
from pixeliq.core.logging import request_id_var
from pixeliq.core.settings import Settings
from pixeliq.db.models import Analysis, AnalysisDefect, Base, SchemaInfo
from pixeliq.db.repository import AnalysisRepository
from pixeliq.db.session import Database, DatabaseSchemaError
from pixeliq.main import create_app
from pixeliq.schemas.analysis import LEGACY_SCORE_DEFINITION, AnalysisResult

from .conftest import make_settings
from .images import encode, scene


def _analyse(client: TestClient, data: bytes, name: str = "a.png") -> dict[str, Any]:
    response = client.post("/api/v1/analyze", files={"file": (name, data, "image/png")})
    assert response.status_code == 201, response.text
    body: dict[str, Any] = response.json()
    return body


def test_round_trip_returns_the_stored_result_unchanged(client: TestClient) -> None:
    posted = _analyse(client, encode(scene(seed=4)))
    fetched = client.get(f"/api/v1/analyses/{posted['id']}")
    assert fetched.status_code == 200 and fetched.json() == posted


def test_history_persists_across_restarts(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        posted = _analyse(client, encode(scene(320, 400, seed=5)))
    with TestClient(create_app(settings)) as client:
        page = client.get("/api/v1/analyses").json()
        assert page["total"] == 1 and page["items"][0]["id"] == posted["id"]
        assert client.get(f"/api/v1/analyses/{posted['id']}").json() == posted


def test_history_list_order_pagination_and_filters(client: TestClient) -> None:
    posted = [_analyse(client, encode(scene(300, 400, seed=s)), f"img{s}.png") for s in range(3)]
    page = client.get("/api/v1/analyses").json()
    assert page["total"] == 3 and page["limit"] == 20 and page["offset"] == 0
    assert [item["id"] for item in page["items"]] == [p["id"] for p in reversed(posted)]
    item = page["items"][0]
    assert item["filename"] == "img2.png" and item["quality_class"] == posted[2]["quality"]["predicted_class"]
    assert item["detected_defects"] == posted[2]["summary"]["detected_defects"]
    assert item["reliability_status"] == posted[2]["reliability"]["status"]
    assert item["quality_score"] == posted[2]["quality"]["score"]

    first = client.get("/api/v1/analyses", params={"limit": 2}).json()["items"]
    second = client.get("/api/v1/analyses", params={"limit": 2, "offset": 2}).json()["items"]
    assert len(first) == 2 and len(second) == 1 and not {i["id"] for i in first} & {i["id"] for i in second}
    oldest_first = client.get("/api/v1/analyses", params={"sort": "created_at"}).json()["items"]
    assert [i["id"] for i in oldest_first] == [p["id"] for p in posted]

    cls = posted[0]["quality"]["predicted_class"]
    by_class = client.get("/api/v1/analyses", params={"quality_class": cls}).json()
    assert by_class["total"] == sum(p["quality"]["predicted_class"] == cls for p in posted)
    for defect in ("blur", "noise"):
        by_defect = client.get("/api/v1/analyses", params={"defect": defect}).json()
        assert by_defect["total"] == sum(defect in p["summary"]["detected_defects"] for p in posted)


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 101}, {"offset": -1}, {"sort": "name"},
                                    {"defect": "scratches"}, {"quality_class": "GOOD"}])
def test_history_parameters_are_validated(client: TestClient, params: dict[str, Any]) -> None:
    response = client.get("/api/v1/analyses", params=params)
    assert response.status_code == 422 and response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_detail_errors(client: TestClient) -> None:
    assert client.get("/api/v1/analyses/not-a-uuid").json()["error"]["code"] == "VALIDATION_ERROR"
    missing = client.get(f"/api/v1/analyses/{uuid.uuid4()}")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "NOT_FOUND"


def _stored(client: TestClient) -> AnalysisResult:
    return AnalysisResult.model_validate(_analyse(client, encode(scene(256, 256, seed=9))))


def test_equal_timestamps_paginate_without_overlap(tmp_path: Path, client: TestClient) -> None:
    template = _stored(client)
    database = Database(f"sqlite:///{(tmp_path / 'ties.db').as_posix()}")
    database.initialise()
    repository = AnalysisRepository(database)
    moment = dt.datetime(2026, 12, 6, 12, 0, tzinfo=dt.UTC)
    ids = sorted(str(uuid.uuid4()) for _ in range(7))
    for analysis_id in ids:
        repository.save(template.model_copy(update={"id": analysis_id, "created_at": moment}))
    seen: list[str] = []
    for offset in range(0, 7, 3):
        rows, total = repository.list(limit=3, offset=offset)
        assert total == 7
        seen.extend(row.id for row in rows)
    assert seen == sorted(ids, reverse=True)


def test_failed_write_leaves_no_partial_record(tmp_path: Path, client: TestClient) -> None:
    template = _stored(client)
    database = Database(f"sqlite:///{(tmp_path / 'atomic.db').as_posix()}")
    database.initialise()
    repository = AnalysisRepository(database)
    broken = template.model_copy(update={"id": str(uuid.uuid4()),
                                         "defects": [template.defects[0], template.defects[0]]})
    with pytest.raises(DatabaseUnavailableError):  # duplicate defect row violates the unique constraint
        repository.save(broken)
    assert repository.get(broken.id) is None and repository.list(limit=10, offset=0)[1] == 0
    with database.session() as session:
        assert session.scalars(select(Analysis)).all() == []


def test_database_failure_during_analysis_returns_503(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    repository = client.app.state.services.repository  # type: ignore[attr-defined]

    def fail(_result: AnalysisResult) -> None:
        raise DatabaseUnavailableError("The analysis history database is unavailable.")
    monkeypatch.setattr(repository, "save", fail)
    response = client.post("/api/v1/analyze", files={"file": ("a.png", encode(scene(256, 256)), "image/png")})
    assert response.status_code == 503 and response.json()["error"]["code"] == "DATABASE_UNAVAILABLE"
    monkeypatch.undo()
    assert client.get("/api/v1/analyses").json()["total"] == 0


def test_schema_version_mismatch_refuses_startup(tmp_path: Path) -> None:
    url = f"sqlite:///{(tmp_path / 'old.db').as_posix()}"
    database = Database(url)
    database.initialise()
    with database.sessions.begin() as session:
        session.get_one(SchemaInfo, 1).version = 99
    database.dispose()
    with pytest.raises(DatabaseSchemaError):
        Database(url).initialise()
    with pytest.raises(DatabaseSchemaError), TestClient(create_app(make_settings(tmp_path, database_url=url))):
        pass


def test_results_stored_with_the_legacy_score_are_rescored_on_read(client: TestClient) -> None:
    posted = _analyse(client, encode(scene(256, 256, seed=5)))
    database = client.app.state.services.database  # type: ignore[attr-defined]
    with database.sessions.begin() as session:  # rewrite the row as it was stored before decision #37
        row = session.get_one(Analysis, posted["id"])
        payload = json.loads(row.result_json)
        payload["quality"]["score"] = 100.0 * payload["quality"]["probabilities"]["ACCEPTABLE"]
        payload["quality"]["score_definition"] = LEGACY_SCORE_DEFINITION
        row.result_json = json.dumps(payload)
    stored = client.get(f"/api/v1/analyses/{posted['id']}").json()
    assert stored["quality"]["score"] == posted["quality"]["score"]
    assert stored["quality"]["score_definition"] == posted["quality"]["score_definition"]
    assert client.get("/api/v1/analyses").json()["items"][0]["quality_score"] == posted["quality"]["score"]


def test_results_stored_without_a_score_still_load(client: TestClient) -> None:
    posted = _analyse(client, encode(scene(256, 256, seed=4)))
    database = client.app.state.services.database  # type: ignore[attr-defined]
    with database.sessions.begin() as session:  # rewrite the row as an earlier version stored it
        row = session.get_one(Analysis, posted["id"])
        payload = json.loads(row.result_json)
        del payload["quality"]["score"], payload["quality"]["score_definition"]
        row.result_json = json.dumps(payload)
    stored = client.get(f"/api/v1/analyses/{posted['id']}").json()
    assert stored["quality"]["score"] == posted["quality"]["score"]
    assert client.get("/api/v1/analyses").json()["items"][0]["quality_score"] == posted["quality"]["score"]


def test_refused_database_is_left_unchanged(tmp_path: Path) -> None:
    # A different schema version is refused before any table is created in it.
    url = f"sqlite:///{(tmp_path / 'other_version.db').as_posix()}"
    database = Database(url)
    database.initialise()
    with database.engine.begin() as connection:
        connection.execute(text("DROP TABLE analysis_defects"))
        connection.execute(text("UPDATE pixeliq_schema SET version = 99"))
    database.dispose()
    refused = Database(url)
    with pytest.raises(DatabaseSchemaError, match="version"):
        refused.initialise()
    assert "analysis_defects" not in inspect(refused.engine).get_table_names()
    refused.dispose()


def test_tables_without_a_schema_version_are_refused(tmp_path: Path) -> None:
    # Another application's database that happens to use the same table name is not adopted.
    url = f"sqlite:///{(tmp_path / 'foreign.db').as_posix()}"
    database = Database(url)
    with database.engine.begin() as connection:
        connection.execute(text("CREATE TABLE analyses (id TEXT PRIMARY KEY, note TEXT)"))
    with pytest.raises(DatabaseSchemaError, match="analyses"):
        database.initialise()
    assert inspect(database.engine).get_table_names() == ["analyses"]
    database.dispose()


def test_empty_schema_table_with_data_tables_is_refused(tmp_path: Path) -> None:
    url = f"sqlite:///{(tmp_path / 'no_version_row.db').as_posix()}"
    database = Database(url)
    database.initialise()
    with database.engine.begin() as connection:
        connection.execute(text("DELETE FROM pixeliq_schema"))
    database.dispose()
    refused = Database(url)
    with pytest.raises(DatabaseSchemaError, match="no schema version"):
        refused.initialise()
    with refused.session() as session:  # nothing was written: the version row was not recreated
        assert session.scalars(select(SchemaInfo)).all() == []
    refused.dispose()


def test_table_with_different_columns_is_refused(tmp_path: Path) -> None:
    url = f"sqlite:///{(tmp_path / 'columns.db').as_posix()}"
    database = Database(url)
    database.initialise()
    with database.engine.begin() as connection:
        connection.execute(text("ALTER TABLE analyses ADD COLUMN extra TEXT"))
    database.dispose()
    with pytest.raises(DatabaseSchemaError, match="analyses"):
        Database(url).initialise()


def test_unreadable_schema_table_is_refused(tmp_path: Path) -> None:
    url = f"sqlite:///{(tmp_path / 'unreadable.db').as_posix()}"
    database = Database(url)
    with database.engine.begin() as connection:
        connection.execute(text("CREATE TABLE pixeliq_schema (id INTEGER PRIMARY KEY)"))
    with pytest.raises(DatabaseSchemaError):
        database.initialise()
    database.dispose()


def test_initialise_is_idempotent_and_keeps_data(tmp_path: Path, client: TestClient) -> None:
    template = _stored(client)
    url = f"sqlite:///{(tmp_path / 'again.db').as_posix()}"
    database = Database(url)
    database.initialise()
    AnalysisRepository(database).save(template)
    database.initialise()
    database.dispose()
    reopened = Database(url)
    reopened.initialise()
    with reopened.session() as session:
        assert [row.version for row in session.scalars(select(SchemaInfo))] == [1]
    assert AnalysisRepository(reopened).get(template.id) == template
    reopened.dispose()


def test_foreign_keys_are_enforced_and_cascade(tmp_path: Path, client: TestClient) -> None:
    template = _stored(client)
    database = Database(f"sqlite:///{(tmp_path / 'fk.db').as_posix()}")
    database.initialise()
    with database.engine.connect() as connection:
        assert connection.execute(text("PRAGMA foreign_keys")).scalar_one() == 1
    with pytest.raises(IntegrityError), database.sessions.begin() as session:  # a defect row without its analysis
        session.add(AnalysisDefect(analysis_id=str(uuid.uuid4()), position=0, defect="blur",
                                   presence_probability=0.5, detected=True, severity_level=1,
                                   agreement_status="agree"))
    AnalysisRepository(database).save(template)
    with database.engine.begin() as connection:  # deleting an analysis removes its defect rows in the database
        assert connection.execute(text("SELECT COUNT(*) FROM analysis_defects")).scalar_one() == 6
        connection.execute(text("DELETE FROM analyses WHERE id = :id"), {"id": template.id})
        assert connection.execute(text("SELECT COUNT(*) FROM analysis_defects")).scalar_one() == 0
    database.dispose()


def test_no_image_bytes_are_stored() -> None:
    for table in Base.metadata.sorted_tables:
        assert not any(isinstance(column.type, LargeBinary) for column in table.columns)


def test_indexes_exist(settings: Settings, client: TestClient) -> None:
    inspector = inspect(client.app.state.services.database.engine)  # type: ignore[attr-defined]
    analysis_indexes = {index["name"] for index in inspector.get_indexes("analyses")}
    assert {"ix_analyses_created_at_id", "ix_analyses_quality_class", "ix_analyses_model_version"} <= analysis_indexes
    defect_indexes = {index["name"] for index in inspector.get_indexes("analysis_defects")}
    assert "ix_analysis_defects_defect_detected" in defect_indexes


def test_readiness_reports_the_database(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    assert client.get("/ready").json()["checks"] == {"model": "ok", "database": "ok"}
    monkeypatch.setattr(client.app.state.services.database, "ping", lambda: False)  # type: ignore[attr-defined]
    response = client.get("/ready")
    assert response.status_code == 503 and response.json()["checks"]["database"] == "unavailable"


def _broken_database(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every new connection and session fail the way a missing or locked SQLite file does."""
    database = client.app.state.services.database  # type: ignore[attr-defined]

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise OperationalError("SELECT 1", {}, Exception("unable to open database file /secret/path.db"))
    monkeypatch.setattr(database.engine, "connect", refuse)
    monkeypatch.setattr(database, "session", refuse)


def test_a_failing_database_read_returns_503_for_history_and_detail(client: TestClient,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    posted = _analyse(client, encode(scene(seed=9)))
    _broken_database(client, monkeypatch)
    for path in ("/api/v1/analyses", f"/api/v1/analyses/{posted['id']}"):
        response = client.get(path)
        assert response.status_code == 503, path
        assert response.headers["retry-after"] == "5"
        error = response.json()["error"]
        assert error["code"] == "DATABASE_UNAVAILABLE" and error["request_id"] == response.headers["x-request-id"]
        assert "secret" not in response.text and "SELECT" not in response.text  # no driver detail leaks
    monkeypatch.undo()
    assert client.get(f"/api/v1/analyses/{posted['id']}").json() == posted  # nothing was lost


def test_a_raising_database_ping_makes_readiness_fail_not_crash(client: TestClient,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    _broken_database(client, monkeypatch)
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["status"] == "not_ready" and response.json()["checks"]["database"] == "unavailable"
    assert client.get("/health").status_code == 200  # liveness does not depend on the database


def test_an_unexpected_error_returns_a_generic_500(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    analyzer = client.app.state.services.analyzer  # type: ignore[attr-defined]

    def explode(_self: Any, _data: bytes, _filename: str) -> Any:
        raise RuntimeError("internal detail at C:/private/module.py line 42")
    monkeypatch.setattr(type(analyzer), "analyze", explode)
    logged: list[tuple[str, str, bool]] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            logged.append((record.getMessage(), request_id_var.get(), record.exc_info is not None))
    handler = Capture(level=logging.ERROR)
    logging.getLogger("pixeliq.api.errors").addHandler(handler)
    try:
        response = client.post("/api/v1/analyze", files={"file": ("a.png", encode(scene(256, 256)), "image/png")},
                               headers={"X-Request-ID": "trace-500"})
    finally:
        logging.getLogger("pixeliq.api.errors").removeHandler(handler)
    assert response.status_code == 500 and response.headers["x-request-id"] == "trace-500"
    error = response.json()["error"]
    assert error["code"] == "INTERNAL_ERROR" and error["request_id"] == "trace-500"
    assert "private" not in response.text and "RuntimeError" not in response.text
    # The traceback is logged once, under the same request id the client was given.
    assert logged == [("unhandled error: RuntimeError", "trace-500", True)]
    monkeypatch.undo()
    assert client.get("/api/v1/analyses").json()["total"] == 0  # nothing half-saved


def test_model_card(client: TestClient) -> None:
    card = client.get("/api/v1/model").json()
    ready = client.get("/ready").json()
    assert card["model_version"] == ready["model_version"]
    assert card["feature_fingerprint"] == ready["feature_fingerprint"]
    assert card["severity"]["calibrated"] is False and card["presence"]["calibration"] == "isotonic"
    assert set(card["presence"]["thresholds"]) == {"blur", "underexposure", "overexposure", "noise", "compression",
                                                   "corruption"}
    assert card["reliability_rule"]["k"] >= 1 and card["notes"]
