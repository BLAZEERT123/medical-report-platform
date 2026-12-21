"""Storage tests on a throwaway SQLite file: patients, duplicates, isolation, trends input."""
from types import SimpleNamespace

import pytest

from backend.models.report import ReportData, ReportType, TestResult
from backend.services import store_service
from backend.services.flagging_service import flag_report


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(store_service, "_engine", None)
    monkeypatch.setattr(store_service, "get_settings",
                        lambda: SimpleNamespace(db_path=tmp_path / "test.db"))
    yield
    store_service._engine.dispose()


def _report(date, hb, name="Asha Rao"):
    return flag_report(ReportData(
        patient=name, report_date=date, report_type=ReportType.CBC, lab_name="Lab",
        tests=[TestResult(name="Hb", value=hb, unit="g/dL", reference_range="12-15", verified=True)]))


def test_create_patient_is_idempotent_and_case_insensitive():
    a = store_service.create_patient("Asha  Rao")
    b = store_service.create_patient("asha rao")
    assert a["id"] == b["id"] and a["name"] == "Asha Rao"
    assert len(store_service.list_patients()) == 1


def test_duplicate_file_is_detected_per_patient():
    p1 = store_service.create_patient("Asha Rao")["id"]
    p2 = store_service.create_patient("Ravi Kumar")["id"]
    sha = store_service.file_fingerprint(b"same pdf bytes")
    rid = store_service.save_report(p1, sha, _report("2026-01-01", 11.0), "summary")
    assert store_service.find_duplicate(p1, sha) == rid
    assert store_service.find_duplicate(p2, sha) is None     # other patient: not a duplicate


def test_reports_and_history_are_isolated_per_patient():
    p1 = store_service.create_patient("Asha Rao")["id"]
    p2 = store_service.create_patient("Ravi Kumar")["id"]
    store_service.save_report(p1, "a" * 64, _report("2026-01-01", 11.0), "")
    store_service.save_report(p1, "b" * 64, _report("2026-03-01", 10.0), "")
    store_service.save_report(p2, "c" * 64, _report("2026-02-01", 14.0, "Ravi Kumar"), "")

    assert len(store_service.list_reports(p1)) == 2
    assert len(store_service.list_reports(p2)) == 1
    history = store_service.get_test_history(p1)
    assert [r["value"] for r in history] == [11.0, 10.0]          # oldest first, only p1
    assert history[0]["canonical_name"] == "Hemoglobin" and history[0]["verified"] is True


def test_saved_report_round_trips():
    pid = store_service.create_patient("Asha Rao")["id"]
    rid = store_service.save_report(pid, "d" * 64, _report("2026-01-01", 9.0), "s")
    loaded = store_service.get_report_by_id(rid)
    assert loaded.tests[0].canonical_name == "Hemoglobin" and loaded.tests[0].status.value == "ABNORMAL"
