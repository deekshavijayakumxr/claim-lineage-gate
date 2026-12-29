"""Deterministic normalization. Anything that would need a guess raises."""

import math
import re
from collections.abc import Sequence
from datetime import datetime, timezone

from dateutil import parser as date_parser

from src.schema_infer import ICD10_RE

GLUCOSE_MGDL_PER_MMOLL = 18.0182
CREATININE_UMOLL_PER_MGDL = 88.4

_NUMERIC_DMY = re.compile(r"^(\d{1,2})[/.-](\d{1,2})[/.-]\d{4}")


class UnknownUnitError(ValueError):
    pass


def infer_dayfirst(values: Sequence[str]) -> bool | None:
    """Decide day/month order for a whole column; None if the evidence is absent or conflicts."""
    matches = [m for v in values if (m := _NUMERIC_DMY.match(v.strip()))]
    day_first = any(int(m[1]) > 12 for m in matches)
    month_first = any(int(m[2]) > 12 for m in matches)
    return None if day_first == month_first else day_first


def to_utc(raw: str, dayfirst: bool | None) -> datetime:
    """Parse to aware UTC. A date without a clock time is midnight UTC of that calendar date."""
    text = raw.strip()
    match = _NUMERIC_DMY.match(text)
    if match and dayfirst is None and match[1] != match[2]:
        raise ValueError(f"ambiguous day/month order: {raw!r}")
    # Two different defaults expose any year, month or day missing from the input.
    first, second = (
        date_parser.parse(text, dayfirst=bool(match and dayfirst), default=d)
        for d in (datetime(2000, 1, 1), datetime(2004, 3, 3))
    )
    if first.date() != second.date():
        raise ValueError(f"incomplete date: {raw!r}")
    if first.tzinfo is None:
        if re.search(r"\d:\d\d", text):
            raise ValueError(f"clock time without timezone: {raw!r}")
        return first.replace(tzinfo=timezone.utc)
    return first.astimezone(timezone.utc)


def convert_lab(value: float, unit: str) -> tuple[float, str]:
    """Convert to mg/dL.

    The target schema has no analyte role, so mmol/L is read as glucose and
    umol/L as creatinine. Every other unit is rejected.
    """
    if not math.isfinite(value):
        raise ValueError(f"non-finite lab value: {value}")
    key = unit.strip().casefold().replace("\u00b5", "u").replace("\u03bc", "u")
    if key == "mg/dl":
        return value, "mg/dL"
    if key == "mmol/l":
        return value * GLUCOSE_MGDL_PER_MMOLL, "mg/dL"
    if key == "umol/l":
        return value / CREATININE_UMOLL_PER_MGDL, "mg/dL"
    raise UnknownUnitError(f"unknown lab unit: {unit!r}")


def normalize_icd10(raw: str) -> str:
    code = raw.strip().upper()
    if re.fullmatch(r"[A-TV-Z]\d{2}[0-9A-TV-Z]{1,4}", code):
        code = f"{code[:3]}.{code[3:]}"
    if not ICD10_RE.match(code):
        raise ValueError(f"not an ICD-10 code (abbreviations are not expanded): {raw!r}")
    return code


def normalize_cpt(raw: str) -> str:
    code = raw.strip()
    if not re.fullmatch(r"\d{5}", code):
        raise ValueError(f"not a CPT code: {raw!r}")
    return code


def normalize_auth(raw: str) -> str:
    token = raw.strip().upper()
    if not re.fullmatch(r"AUTH-\d{4,}", token):
        raise ValueError(f"not an authorization token: {raw!r}")
    return token


def normalize_name(raw: str) -> str:
    """Lowercased 'first last'; 'Last, First' is reordered on the comma."""
    last, comma, first = raw.partition(",")
    ordered = f"{first} {last}" if comma else raw
    return " ".join(ordered.casefold().split())
