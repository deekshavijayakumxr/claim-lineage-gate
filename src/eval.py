"""Held-out evaluation. A claim counts as flagged if any of its traces is not `satisfied`,
or if the gate could not evaluate the files at all (fail closed)."""

import csv
from pathlib import Path

from src.gate import run_gate
from src.schema_infer import ACCEPT_SCORE, RUNNER_UP_MARGIN
from src.schemas import Frozen


class Failure(Frozen):
    claim_row: int
    kind: str
    traces: tuple[str, ...]


class EvalResult(Frozen):
    claims: int
    tp: int
    fp: int
    fn: int
    tn: int
    linked: int
    precision: float
    recall: float
    f1: float
    accept_score: float
    runner_up_margin: float
    gate_status: str
    unresolved_columns: tuple[str, ...]
    failures: tuple[Failure, ...]


def evaluate(data_dir: Path = Path(__file__).resolve().parent.parent / "data" / "heldout") -> EvalResult:
    report = run_gate(data_dir / "ehr_a.csv", data_dir / "ehr_b.csv")
    with (data_dir / "labels.csv").open(newline="", encoding="utf-8") as handle:
        labels = {int(r["claim_row"]): r["denial"] == "1" for r in csv.DictReader(handle)}
    counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    failures: list[Failure] = []
    for row, denial in sorted(labels.items()):
        traces = [t for t in report.traces if t.claim_row == row]
        flagged = report.gate_status != "evaluated" or any(t.status != "satisfied" for t in traces)
        kind = ("T" if flagged == denial else "F") + ("P" if flagged else "N")
        counts[kind] += 1
        if flagged != denial:
            failures.append(Failure(claim_row=row, kind=kind, traces=tuple(
                f"[{t.status}] {t.edge_expr}" for t in traces)))
    tp, fp, fn, tn = (counts[k] for k in ("TP", "FP", "FN", "TN"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    linked = len({x.claim_row for x in report.identity_links
                  if x.source_ehr == "EHR_A" and x.status == "auto_linked"} & set(labels))
    return EvalResult(
        claims=len(labels), tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall,
        linked=linked,
        f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        accept_score=ACCEPT_SCORE, runner_up_margin=RUNNER_UP_MARGIN,
        gate_status=report.gate_status,
        unresolved_columns=tuple(f"{u.source_ehr}.{u.header} ({u.reason})" for u in report.unresolved_schema),
        failures=tuple(failures),
    )


def format_result(r: EvalResult) -> str:
    lines = [
        f"Held-out evaluation: {r.claims} claims",
        f"Frozen thresholds: accept={r.accept_score} margin={r.runner_up_margin}",
        f"Gate status: {r.gate_status}",
        f"Unresolved columns: {', '.join(r.unresolved_columns) or 'none'}",
        "",
        "                 pred_flag  pred_clear",
        f"actual_denial    TP={r.tp:<8}FN={r.fn}",
        f"actual_clean     FP={r.fp:<8}TN={r.tn}",
        "",
        f"precision={r.precision:.3f} recall={r.recall:.3f} f1={r.f1:.3f}",
        f"Patient linking: {r.linked}/{r.claims} claims linked to EHR_A",
        "",
        f"Failures ({len(r.failures)}):",
    ]
    for f in r.failures:
        lines.append(f"  {f.kind} claim row_{f.claim_row:02d}")
        lines.extend(f"    {t}" for t in f.traces or ("no rule applied",))
    return "\n".join(lines)
