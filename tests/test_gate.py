import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.gate import run_gate
from src.normalize import UnknownUnitError, convert_lab, normalize_icd10, to_utc
from src.resolve import classify
from src.schema_infer import ACCEPT_SCORE, RUNNER_UP_MARGIN, TARGETS, assign_roles, calibrate
from src.schemas import Provenance

ROOT = Path(__file__).resolve().parent.parent
HELDOUT = ROOT / "data" / "heldout"


def write(path: Path, *lines: str) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def small_case(tmp_path: Path, unit: str = "mg/dL") -> tuple[Path, Path]:
    header = "patient_name,patient_dob,service_date,diagnosis_code,procedure_code,auth_number,lab_value,lab_unit"
    a = write(
        tmp_path / "a.csv", header,
        "Ada Stone,1960-02-03,2025-01-05,I10,,,,",
        "Ada Stone,1960-02-03,2025-01-06,,,,,",
        "Ada Stone,1960-02-03,2025-01-07,E11.9,,,,",
        f"Ada Stone,1960-02-03,2025-01-08,,93306,AUTH-12345,95,{unit}",
    )
    rows = [f"Zed Quill,1971-05-0{1 + i % 9},2025-02-01,99213" for i in range(13)]
    b = write(
        tmp_path / "b.csv", "patient_name,patient_dob,service_date,cpt_code",
        *rows, "Ada Stone,1960-02-03,2025-02-01,93306",
    )
    return a, b


def test_calibrated_constants_match_dev() -> None:
    assert calibrate(ROOT / "data" / "dev") == (ACCEPT_SCORE, RUNNER_UP_MARGIN)
    with pytest.raises(ValueError):
        calibrate(HELDOUT)


def test_unseen_headers_map_to_target_roles() -> None:
    headers = ["SubscriberName", "PatientDOB", "ServiceDate", "DiagnosisCd", "ProcedureCd", "AuthNbr"]
    rows = [
        ["Ada Stone", "1960-02-03", "2025-01-05", "I10", "93306", "AUTH-12345"],
        ["Bo Reed", "1975-11-23", "2025-03-09", "E11.9", "70553", "AUTH-55555"],
    ]
    assigned, _ = assign_roles("X", headers, rows)
    assert {a.header: a.role for a in assigned} == dict(
        zip(headers, ["patient_name", "dob", "service_date", "icd10", "cpt", "prior_auth"]))
    assert all(2 <= len(names) <= 3 for names in TARGETS.values())


def test_noise_column_is_unresolved() -> None:
    assigned, unresolved = assign_roles("X", ["zzz"], [["hello"], ["world"]])
    assert not assigned
    assert unresolved[0].status == "unresolved_schema"


def test_unit_conversion_and_rejection() -> None:
    assert convert_lab(5.0, "mmol/L")[0] == pytest.approx(90.091)
    assert convert_lab(88.4, "\u00b5mol/L")[0] == pytest.approx(1.0)
    with pytest.raises(UnknownUnitError):
        convert_lab(1.0, "g/L")


def test_unknown_unit_is_reported(tmp_path: Path) -> None:
    report = run_gate(*small_case(tmp_path, unit="g/L"))
    assert "unknown_unit_error" in {i.status for i in report.issues}


def test_normalization_fails_closed() -> None:
    assert normalize_icd10("i509") == "I50.9"
    with pytest.raises(ValueError):
        normalize_icd10("MS")
    with pytest.raises(ValueError):
        to_utc("03/04/2025", None)
    with pytest.raises(ValueError):
        to_utc("2025-03-04 10:00", None)
    assert to_utc("2025-03-04T01:00:00+05:30", None).day == 3


def test_link_thresholds() -> None:
    assert [classify(s) for s in (0.92, 0.9199, 0.82, 0.8199)] == [
        "auto_linked", "needs_review", "needs_review", "unlinked"]


def test_provenance_complete_and_strict(tmp_path: Path) -> None:
    report = run_gate(*small_case(tmp_path))
    assert report.facts
    assert all(f.provenance for f in report.facts)
    assert all(p.row_number >= 1 and p.raw_value for f in report.facts for p in f.provenance)
    data = report.facts[0].provenance[0].model_dump()
    with pytest.raises(ValidationError):
        Provenance.model_validate({**data, "extra_field": 1})


def test_exact_edge_expr(tmp_path: Path) -> None:
    report = run_gate(*small_case(tmp_path))
    edges = {t.relation: t.edge_expr for t in report.traces if t.claim_row == 14}
    assert edges["requires_indication"] == (
        'Claim[EHR_B:row_14].cpt("93306") -> requires_indication -> '
        'Missing in Condition[EHR_A:row_01].icd10("I10")')
    assert edges["requires_prior_auth"] == (
        'Claim[EHR_B:row_14].cpt("93306") -> requires_prior_auth -> '
        'Satisfied by Authorization[EHR_A:row_04].auth("AUTH-12345")')


def cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "main.py"), *args], capture_output=True, text=True, check=True)


def test_stdout_is_clean_indented_json() -> None:
    done = cli("--ehr-a", str(HELDOUT / "ehr_a.csv"), "--ehr-b", str(HELDOUT / "ehr_b.csv"))
    assert done.stdout.startswith('{\n  "')
    assert json.loads(done.stdout)["traces"]


def test_pipeline_runs_under_one_second() -> None:
    """Times the gate only, not interpreter startup or imports."""
    start = time.perf_counter()
    run_gate(HELDOUT / "ehr_a.csv", HELDOUT / "ehr_b.csv")
    assert time.perf_counter() - start < 1.0


def test_json_out(tmp_path: Path) -> None:
    target = tmp_path / "report.json"
    done = cli("--ehr-a", str(HELDOUT / "ehr_a.csv"), "--ehr-b", str(HELDOUT / "ehr_b.csv"),
               "--json-out", str(target))
    assert done.stdout == ""
    assert json.loads(target.read_text())["gate_status"]
