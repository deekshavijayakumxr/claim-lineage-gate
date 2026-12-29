"""Statistical schema inference: header similarity (0.45) plus value shape (0.55).

No header alias tables. Each role is described only by target property names taken
from FHIR / X12 837P vocabulary.
"""

import csv
import json
import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from statistics import fmean, quantiles

from dateutil import parser as date_parser
from rapidfuzz.distance import JaroWinkler
from collections import Counter
from math import log, sqrt

from src.schemas import ColumnAssignment, Frozen, UnresolvedColumn

TARGETS: Mapping[str, tuple[str, ...]] = {
    "patient_name": ("patient_name", "subscriber_name"),
    "dob": ("patient_dob", "birth_date"),
    "service_date": ("service_date", "date_of_service"),
    "icd10": ("diagnosis_code", "icd10_code"),
    "cpt": ("procedure_code", "cpt_code"),
    "prior_auth": ("prior_authorization", "auth_number"),
    "lab_value": ("observation_value", "lab_value"),
    "lab_unit": ("observation_unit", "lab_unit"),
}

HEADER_WEIGHT = 0.45
VALUE_WEIGHT = 0.55

# Calibrated by `calibrate(Path("data/dev"))` (seed 101) and then frozen.
ACCEPT_SCORE = 0.67
RUNNER_UP_MARGIN = 0.238

ICD10_RE = re.compile(r"^[A-TV-Z][0-9]{2}(\.[0-9A-TV-Z]{1,4})?$")
CPT_RE = re.compile(r"^[0-9]{5}$")
AUTH_RE = re.compile(r"^AUTH-[0-9]{4,}$")
NAME_RE = re.compile(r"^[^\W\d_][^\d_/]*$")
UNIT_RE = re.compile(r"^[^\W\d_]+/[^\W\d_]+$")
_OLD_YEARS = 10


class Profile(Frozen):
    date_rate: float
    old_date_rate: float
    numeric_rate: float
    numeric_q10: float
    numeric_q90: float
    icd10_rate: float
    cpt_rate: float
    auth_rate: float
    alpha_name_rate: float
    mean_tokens: float
    unit_rate: float


@lru_cache(maxsize=4096)
def _year(value: str) -> int | None:
    # Require a date-like separator so bare numbers are not read as dates.
    if not re.search(r"\d[-/ ](\d|[A-Za-z]{3})", value):
        return None
    try:
        return date_parser.parse(value).year
    except (ValueError, OverflowError):
        return None


def _number(value: str) -> float | None:
    return float(value) if re.fullmatch(r"-?\d+(\.\d+)?", value) else None


def profile(values: Sequence[str], reference_year: int) -> Profile:
    """Describe the non-empty values of one column."""
    present = [v.strip() for v in values if v.strip()]
    n = len(present) or 1
    years = [y for v in present if (y := _year(v)) is not None]
    numbers = sorted(x for v in present if (x := _number(v)) is not None)
    deciles = quantiles(numbers, n=10, method="inclusive") if len(numbers) > 1 else numbers or [0.0]

    def rate(pattern: re.Pattern[str]) -> float:
        return sum(bool(pattern.match(v.upper())) for v in present) / n

    return Profile(
        date_rate=len(years) / n,
        old_date_rate=sum(reference_year - y >= _OLD_YEARS for y in years) / (len(years) or 1),
        numeric_rate=len(numbers) / n,
        numeric_q10=deciles[0],
        numeric_q90=deciles[-1],
        icd10_rate=rate(ICD10_RE),
        cpt_rate=rate(CPT_RE),
        auth_rate=rate(AUTH_RE),
        alpha_name_rate=sum(bool(NAME_RE.match(v)) and not UNIT_RE.match(v) for v in present) / n,
        mean_tokens=fmean(len(v.split()) for v in present) if present else 0.0,
        unit_rate=rate(UNIT_RE),
    )


def value_scores(p: Profile) -> dict[str, float]:
    plausible_lab = 1.0 if 0.0 <= p.numeric_q10 and p.numeric_q90 <= 2000.0 else 0.0
    return {
        "patient_name": p.alpha_name_rate * min(1.0, max(0.0, p.mean_tokens - 1.0)),
        "dob": p.date_rate * p.old_date_rate,
        "service_date": p.date_rate * (1.0 - p.old_date_rate),
        "icd10": p.icd10_rate,
        "cpt": p.cpt_rate,
        "prior_auth": p.auth_rate,
        "lab_value": p.numeric_rate * (1.0 - p.cpt_rate) * plausible_lab,
        "lab_unit": p.unit_rate,
    }


def _clean(header: str) -> str:
    split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", header.strip())
    return re.sub(r"[^a-z0-9]+", "_", split.lower()).strip("_")

def _ngrams(text: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for word in text.lower().split():
        padded = f" {word} "
        for n in range(2, 5):
            counts.update(padded[i : i + n] for i in range(max(1, len(padded) - n + 1)))
            if len(padded) <= n:
                break
    return counts


def _tfidf_cosines(corpus: Sequence[str]) -> list[float]:
    """Cosine of corpus[0] against each later entry (smoothed IDF, L2 norm)."""
    docs = [_ngrams(text) for text in corpus]
    df = Counter(gram for doc in docs for gram in doc)
    vectors: list[dict[str, float]] = []
    for doc in docs:
        weights = {g: c * (log((1 + len(docs)) / (1 + df[g])) + 1) for g, c in doc.items()}
        norm = sqrt(sum(w * w for w in weights.values())) or 1.0
        vectors.append({g: w / norm for g, w in weights.items()})
    first = vectors[0]
    return [sum(w * other.get(g, 0.0) for g, w in first.items()) for other in vectors[1:]]

def header_scores(header: str) -> dict[str, float]:
    """Best similarity of a header against each role's target property names."""
    targets = [t for names in TARGETS.values() for t in names]
    cleaned = _clean(header)
    corpus = [s.replace("_", " ") for s in [cleaned, *targets]]
    cosine = _tfidf_cosines(corpus)
    by_target = {
        t: 0.5 * float(c) + 0.5 * JaroWinkler.normalized_similarity(cleaned, t)
        for t, c in zip(targets, cosine)
    }
    return {role: max(by_target[t] for t in names) for role, names in TARGETS.items()}


def score_columns(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> dict[str, dict[str, float]]:
    columns = {h: [r[i] if i < len(r) else "" for r in rows] for i, h in enumerate(headers)}
    reference = max((y for c in columns.values() for v in c if (y := _year(v.strip()))), default=0)
    result: dict[str, dict[str, float]] = {}
    for header, values in columns.items():
        by_value = value_scores(profile(values, reference))
        by_header = header_scores(header)
        result[header] = {
            role: min(1.0, HEADER_WEIGHT * by_header[role] + VALUE_WEIGHT * by_value[role])
            for role in TARGETS
        }
    return result


def _best(scores: Mapping[str, float]) -> tuple[str, float, float]:
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked[0][0], ranked[0][1], ranked[0][1] - ranked[1][1]


def assign_roles(
    source_ehr: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    accept: float = ACCEPT_SCORE,
    min_margin: float = RUNNER_UP_MARGIN,
) -> tuple[tuple[ColumnAssignment, ...], tuple[UnresolvedColumn, ...]]:
    """Greedy one-to-one assignment. Anything doubtful is left unresolved."""
    best = {h: _best(s) for h, s in score_columns(headers, rows).items()}
    assigned: dict[str, ColumnAssignment] = {}
    unresolved: list[UnresolvedColumn] = []
    for header, (role, score, margin) in sorted(best.items(), key=lambda kv: (-kv[1][1], kv[0])):
        rivals = [s for h, (r, s, _) in best.items() if h != header and r == role and s >= accept]
        reason = None
        if score < accept:
            reason = "below_threshold"
        elif margin < min_margin or any(abs(score - s) < min_margin for s in rivals):
            reason = "ambiguous_margin"
        elif role in assigned:
            reason = "role_taken"
        if reason is None:
            assigned[role] = ColumnAssignment(
                source_ehr=source_ehr, header=header, role=role,
                score=round(score, 4), margin=round(margin, 4),
            )
        else:
            unresolved.append(UnresolvedColumn.model_validate({
                "source_ehr": source_ehr, "header": header, "best_role": role,
                "score": round(score, 4), "margin": round(margin, 4), "reason": reason,
            }))
    return tuple(assigned.values()), tuple(unresolved)


def read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        table = list(csv.reader(handle))
    if not table:
        raise ValueError(f"empty CSV: {path}")
    if len(set(table[0])) != len(table[0]):
        raise ValueError(f"duplicate headers: {path}")
    return table[0], table[1:]


def calibrate(dev_dir: Path) -> tuple[float, float]:
    """Pick (accept score, runner-up margin) from labelled dev columns only.

    Refuses any directory not named `dev`, so held-out data cannot be used by mistake.
    """
    if dev_dir.name != "dev":
        raise ValueError("calibration is restricted to data/dev")
    truth: dict[str, dict[str, str]] = json.loads((dev_dir / "schema_truth.json").read_text())
    true_scores: list[float] = []
    true_margins: list[float] = []
    noise_scores: list[float] = []
    for filename, labels in truth.items():
        headers, rows = read_csv(dev_dir / filename)
        for header, scores in score_columns(headers, rows).items():
            role, score, margin = _best(scores)
            if header not in labels:
                noise_scores.append(score)
                continue
            if role != labels[header]:
                raise ValueError(f"dev column {header!r} ranks {role!r}, expected {labels[header]!r}")
            true_scores.append(score)
            true_margins.append(margin)
    if not noise_scores or max(noise_scores) >= min(true_scores):
        raise ValueError("dev scores do not separate valid columns from ambiguous ones")
    return round((max(noise_scores) + min(true_scores)) / 2, 3), round(min(true_margins) / 2, 3)


if __name__ == "__main__":
    print(calibrate(Path("data/dev")))
