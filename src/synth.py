"""Synthetic data in two stages.

Stage 1 (`generate_truth`) makes canonical timelines and denial labels and knows
nothing about file layouts. Stage 2 (`corrupt_dev`, `corrupt_heldout`) renders
them into CSVs with separately written headers, formats and noise. Labels are
never recomputed from the corrupted files.
"""

import csv
import json
import random
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from src.schemas import Frozen

FIRST = ("Alice", "Brandon", "Carmen", "Deepak", "Elena", "Farid", "Grace", "Hector", "Imani",
         "Jonas", "Keiko", "Liam", "Meera", "Nikolai", "Olivia", "Pedro", "Quinn", "Rosa")
LAST = ("Abbott", "Banerjee", "Castillo", "Dubois", "Eriksen", "Fontaine", "Gupta", "Hoffman",
        "Ibrahim", "Jensen", "Kowalski", "Larsen", "Moreau", "Nakamura", "Okafor", "Petrov")
# CPT -> (supporting diagnoses, unrelated diagnoses, needs prior auth)
CATALOG: dict[str, tuple[tuple[str, ...], tuple[str, ...], bool]] = {
    "93306": (("I50.9", "I05.0"), ("E11.9", "G35"), True),
    "70553": (("G35", "G43.909"), ("E11.9", "J45.909"), True),
    "72148": (("M54.50", "M51.36"), ("E11.9", "I10"), True),
    "99213": (("E11.9", "I10", "J45.909"), (), False),
}


class Truth(Frozen):
    name_first: str
    name_last: str
    dob: date
    service_at: datetime
    cpt: str
    diagnosis: str
    diagnosed_at: datetime
    auth_token: str | None
    auth_at: datetime | None
    glucose_or_creatinine: str
    lab_mgdl: float
    denial: bool


def generate_truth(seed: int, count: int) -> tuple[Truth, ...]:
    rng = random.Random(seed)
    names = rng.sample([(f, l) for f in FIRST for l in LAST], count)
    records = []
    for first, last in names:
        cpt = rng.choices(list(CATALOG), weights=(4, 2, 2, 2))[0]
        supporting, unrelated, needs_auth = CATALOG[cpt]
        supported = not unrelated or rng.random() < 0.72
        service = datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(
            days=rng.randrange(30, 330), hours=rng.randrange(14, 23), minutes=rng.randrange(60))
        has_auth = needs_auth and rng.random() < 0.75
        analyte = rng.choice(("glucose", "creatinine"))
        records.append(Truth(
            name_first=first, name_last=last,
            dob=date(rng.randrange(1940, 1996), rng.randrange(1, 13), rng.randrange(1, 29)),
            service_at=service, cpt=cpt,
            diagnosis=rng.choice(supporting if supported else unrelated),
            diagnosed_at=service - timedelta(days=rng.randrange(10, 200)),
            auth_token=f"AUTH-{rng.randrange(10000, 99999)}" if has_auth else None,
            auth_at=service - timedelta(days=rng.randrange(3, 20)) if has_auth else None,
            glucose_or_creatinine=analyte,
            lab_mgdl=rng.uniform(70, 220) if analyte == "glucose" else rng.uniform(0.6, 2.4),
            denial=not supported or (needs_auth and not has_auth),
        ))
    return tuple(records)


def _write(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _labels(path: Path, truth: tuple[Truth, ...]) -> None:
    """One label per EHR_B data row, in file order."""
    _write(path, ["claim_row", "denial"], [[str(i), str(int(t.denial))] for i, t in enumerate(truth, 1)])


def corrupt_dev(truth: tuple[Truth, ...], out: Path, seed: int) -> None:
    """Dev profile: ISO layouts, mixed SI units, undotted codes, a name typo."""
    rng = random.Random(seed * 7 + 1)
    header_a = ["patient_full_name", "patient_birthdate", "svc_date", "dx_code", "proc_code",
                "authorization_no", "obs_value", "obs_unit", "chart_note", "bed_no"]
    header_b = ["member_name", "member_birth_date", "date_svc", "billed_cpt", "batch_ref"]
    rows_a: list[list[str]] = []
    rows_b: list[list[str]] = []
    typo = rng.randrange(len(truth))
    for i, t in enumerate(truth):
        who = [f"{t.name_first} {t.name_last}", t.dob.isoformat()]

        def row(when: datetime, dx: str = "", cpt: str = "", auth: str = "",
                value: str = "", unit: str = "") -> list[str]:
            note = rng.choice(("stable", "follow up", "seen", "ok"))
            return [*who, when.isoformat(), dx, cpt, auth, value, unit, note, f"B{rng.randrange(1, 40)}"]

        rows_a.append(row(t.diagnosed_at, dx=t.diagnosis.replace(".", "") if i % 5 == 0 else t.diagnosis))
        if rng.random() < 0.5:
            value, unit = f"{t.lab_mgdl:.2f}", "mg/dL"
        elif t.glucose_or_creatinine == "glucose":
            value, unit = f"{t.lab_mgdl / 18.0182:.2f}", "mmol/L"
        else:
            value, unit = f"{t.lab_mgdl * 88.4:.1f}", "umol/L"
        rows_a.append(row(t.diagnosed_at, value=value, unit=unit))
        if t.auth_token and t.auth_at:
            rows_a.append(row(t.auth_at, cpt=t.cpt, auth=t.auth_token))
        name = f"{t.name_first} {t.name_last}".upper()
        if i == typo:
            name = name[:-1]
        rows_b.append([name, t.dob.isoformat(), t.service_at.isoformat(), t.cpt, f"X{seed}-{i:03d}"])
    _write(out / "ehr_a.csv", header_a, rows_a)
    _write(out / "ehr_b.csv", header_b, rows_b)
    _labels(out / "labels.csv", truth)
    roles = ["patient_name", "dob", "service_date", "icd10", "cpt", "prior_auth", "lab_value", "lab_unit"]
    schema = {
        "ehr_a.csv": dict(zip(header_a[:8], roles)),
        "ehr_b.csv": dict(zip(header_b[:4], ["patient_name", "dob", "service_date", "cpt"])),
    }
    (out / "schema_truth.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")


def corrupt_heldout(truth: tuple[Truth, ...], out: Path, seed: int) -> None:
    """Held-out profile: new headers and layouts, transposed DOB years, bare "MS",
    and one prior auth that settles overnight."""
    rng = random.Random(seed * 13 + 5)
    ms_pool = [i for i, t in enumerate(truth) if t.diagnosis in ("I05.0", "G35")]
    ms = set(rng.sample(ms_pool, 2))
    late = rng.choice([i for i, t in enumerate(truth) if t.auth_token and not t.denial and i not in ms])
    swappable = [i for i, t in enumerate(truth)
                 if i not in ms | {late} and str(t.dob.year)[2] != str(t.dob.year)[3]]
    transposed = set(rng.sample(swappable, 2))
    india = timezone(timedelta(hours=5, minutes=30))
    pacific = timezone(timedelta(hours=-7))
    rows_a: list[list[str]] = []
    rows_b: list[list[str]] = []
    for i, t in enumerate(truth):
        who = [f"{t.name_last}, {t.name_first}", t.dob.strftime("%d-%b-%Y")]

        def row(when: datetime, dx: str = "", cpt: str = "", auth: str = "",
                value: str = "", unit: str = "") -> list[str]:
            stamp = when.astimezone(india).strftime("%d/%m/%Y %H:%M %z")
            return [*who, stamp, dx, cpt, auth, value, unit, rng.choice(("North", "South", "East"))]

        rows_a.append(row(t.diagnosed_at, dx="MS" if i in ms else t.diagnosis))
        if t.glucose_or_creatinine == "glucose":
            value, unit = f"{t.lab_mgdl / 18.0182:.1f}", "MMOL/L"
        else:
            value, unit = f"{t.lab_mgdl * 88.4:.0f}", "\u00b5mol/L"
        rows_a.append(row(t.diagnosed_at, value=value, unit=unit))
        if t.auth_token and t.auth_at:
            posted = t.auth_at
            if i == late:
                posted = (t.service_at + timedelta(days=1)).replace(hour=2, minute=15)
            rows_a.append(row(posted, cpt=t.cpt, auth=t.auth_token))
        born = t.dob
        if i in transposed:
            year = str(born.year)
            born = born.replace(year=int(year[:2] + year[3] + year[2]))
        rows_b.append([
            f"{t.name_first}  {t.name_last} ", born.strftime("%Y/%m/%d"),
            t.service_at.astimezone(pacific).strftime("%Y/%m/%d %H:%M %z"), t.cpt,
            f"CH{rng.randrange(100000, 999999)}",
        ])
    _write(out / "ehr_a.csv", ["PtName", "DateOfBirth", "EncounterDateTime", "DxICD", "ProcCd",
                               "PreCertRef", "ResultNumeric", "ResultUOM", "FacilityWing"], rows_a)
    _write(out / "ehr_b.csv", ["InsuredPerson", "BirthDay", "DOS_Timestamp", "HCPCS_CPT",
                               "ClearinghouseTag"], rows_b)
    _labels(out / "labels.csv", truth)


def main(root: Path = Path("data")) -> None:
    for name, seed, count, corrupt in (
        ("dev", 101, 18, corrupt_dev), ("heldout", 202, 42, corrupt_heldout),
    ):
        out = root / name
        out.mkdir(parents=True, exist_ok=True)
        corrupt(generate_truth(seed, count), out, seed)


if __name__ == "__main__":
    main()
