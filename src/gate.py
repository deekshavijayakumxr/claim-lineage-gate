"""Pre-submission claim conflict graph and JSON traces."""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from src.normalize import (
    UnknownUnitError, convert_lab, infer_dayfirst, normalize_auth, normalize_cpt,
    normalize_icd10, normalize_name, to_utc,
)
from src.resolve import resolve
from src.schema_infer import assign_roles, read_csv
from src.schemas import (
    ColumnAssignment, ConflictTrace, FactKind, GateReport, IdentityLink, Issue, IssueStatus,
    NormalizedFact, PatientRecord, Provenance, Relation, TraceStatus, UnresolvedColumn,
)

CARDIAC = ("I05", "I25", "I48", "I50")
# CPT -> ICD-10 categories accepted as a supporting indication.
INDICATIONS: dict[str, tuple[str, ...]] = {
    "93306": CARDIAC,
    "70553": ("G35", "G43", "R51"),
    "72148": ("M51", "M54"),
}
PRIOR_AUTH_CPTS = frozenset({"93306", "70553", "72148"})
REQUIRED_A = ("patient_name", "dob", "service_date")
REQUIRED_B = ("patient_name", "dob", "service_date", "cpt")

_CODED: tuple[tuple[str, FactKind, Callable[[str], str]], ...] = (
    ("icd10", "condition", normalize_icd10),
    ("cpt", "procedure", normalize_cpt),
    ("prior_auth", "authorization", normalize_auth),
)


class Source:
    """One EHR export after schema inference and row normalization."""

    def __init__(self, ehr: str, path: Path) -> None:
        self.ehr = ehr
        headers, rows = read_csv(path)
        self.assignments: tuple[ColumnAssignment, ...]
        self.unresolved: tuple[UnresolvedColumn, ...]
        self.assignments, self.unresolved = assign_roles(ehr, headers, rows)
        self.columns = {a.role: a for a in self.assignments}
        self.patients: dict[int, PatientRecord] = {}
        self.facts: list[NormalizedFact] = []
        self.issues: list[Issue] = []
        self.name_provenance: dict[int, Provenance] = {}
        # (row, role) -> provenance of a value that could not be normalized
        self.rejected: dict[tuple[int, str], Provenance] = {}
        cells = [
            {a.role: r[headers.index(a.header)].strip() if headers.index(a.header) < len(r) else ""
             for a in self.assignments}
            for r in rows
        ]
        order = {
            role: infer_dayfirst([c.get(role, "") for c in cells])
            for role in ("dob", "service_date")
        }
        for number, row in enumerate(cells, start=1):
            prov = {
                role: Provenance(
                    source_ehr=ehr, source_file=path.name, row_number=number,
                    raw_field=self.columns[role].header, raw_value=value,
                    method="stat_schema_infer", confidence_score=self.columns[role].score,
                )
                for role, value in row.items() if value
            }
            self._load(number, row, prov, order)

    def _issue(self, row: int, detail: str, status: IssueStatus = "needs_review") -> None:
        self.issues.append(Issue(source_ehr=self.ehr, row_number=row, status=status, detail=detail))

    def _load(
        self, number: int, row: dict[str, str], prov: dict[str, Provenance],
        order: dict[str, bool | None],
    ) -> None:
        when: datetime | None = None
        if "service_date" in prov:
            try:
                when = to_utc(row["service_date"], order["service_date"])
            except (ValueError, OverflowError) as exc:
                self._issue(number, str(exc))
        if "patient_name" in prov and "dob" in prov:
            try:
                name = normalize_name(row["patient_name"])
                if not name:
                    raise ValueError("blank patient name")
                born = to_utc(row["dob"], order["dob"]).date()
                self.patients[number] = PatientRecord(source_ehr=self.ehr, row_number=number, name=name, dob=born)
                self.name_provenance[number] = prov["patient_name"]
            except (ValueError, OverflowError) as exc:
                self._issue(number, str(exc))
        lineage = tuple(prov[r] for r in ("patient_name", "dob", "service_date") if r in prov)

        def add(kind: FactKind, value: str, unit: str | None, own: tuple[Provenance, ...]) -> None:
            self.facts.append(NormalizedFact(
                kind=kind, source_ehr=self.ehr, row_number=number, value=value, unit=unit,
                occurred_at=when, provenance=own + lineage,
            ))

        for role, kind, normalizer in _CODED:
            if role in prov:
                try:
                    add(kind, normalizer(row[role]), None, (prov[role],))
                except ValueError as exc:
                    self.rejected[number, role] = prov[role]
                    self._issue(number, str(exc))
        if "lab_value" in prov or "lab_unit" in prov:
            try:
                value, unit = convert_lab(float(row.get("lab_value", "")), row.get("lab_unit", ""))
                add("lab", f"{value:.4f}", unit, (prov["lab_value"], prov["lab_unit"]))
            except UnknownUnitError as exc:
                self._issue(number, str(exc), "unknown_unit_error")
            except ValueError as exc:
                self._issue(number, f"unreadable lab value: {exc}")


def _node(kind: str, prov: Provenance, field: str) -> str:
    return f'{kind}[{prov.source_ehr}:row_{prov.row_number:02d}].{field}("{prov.raw_value}")'


_VERB: dict[TraceStatus, str] = {
    "satisfied": "Satisfied by", "missing": "Missing in",
    "needs_review": "Needs review in", "unresolved_schema": "Unresolved schema in",
}


def _trace(
    claim: NormalizedFact, relation: Relation, status: TraceStatus,
    target: str, evidence: tuple[Provenance, ...],
) -> ConflictTrace:
    source = f'Claim[{claim.source_ehr}:row_{claim.row_number:02d}].cpt("{claim.value}")'
    return ConflictTrace(
        source_node=source, relation=relation, target_node=target, status=status,
        claim_row=claim.row_number, source_provenance=claim.provenance,
        target_provenance=evidence, edge_expr=f"{source} -> {relation} -> {_VERB[status]} {target}",
    )


def _check(
    claim: NormalizedFact, relation: Relation, sources: tuple[Source, Source],
    linked: dict[tuple[str, int], IdentityLink], review: dict[tuple[str, int], IdentityLink],
) -> ConflictTrace:
    indication = relation == "requires_indication"
    role, field, label = (
        ("icd10", "icd10", "Condition") if indication else ("prior_auth", "auth", "Authorization")
    )
    kind: FactKind = "condition" if indication else "authorization"
    facts = [f for s in sources for f in s.facts if f.kind == kind]
    cpt_by_row = {(f.source_ehr, f.row_number): f.value for s in sources for f in s.facts if f.kind == "procedure"}
    names = {(s.ehr, n): p for s in sources for n, p in s.name_provenance.items()}

    def evidence(fact: NormalizedFact, link: IdentityLink) -> tuple[Provenance, ...]:
        identity = names[fact.source_ehr, fact.row_number].model_copy(
            update={"method": link.method, "confidence_score": link.score})
        return (*fact.provenance, identity)

    def qualifies(fact: NormalizedFact) -> bool:
        if claim.occurred_at is None or fact.occurred_at is None:
            return False
        if fact.occurred_at.date() > claim.occurred_at.date():
            return False
        if indication:
            return fact.value.startswith(INDICATIONS[claim.value])
        return cpt_by_row.get((fact.source_ehr, fact.row_number)) == claim.value

    def done(status: TraceStatus, fact: NormalizedFact, link: IdentityLink) -> ConflictTrace:
        proof = evidence(fact, link)
        return _trace(claim, relation, status, _node(label, fact.provenance[0], field), proof)

    mine = [(f, linked[k]) for f in facts if (k := (f.source_ehr, f.row_number)) in linked]
    for fact, link in mine:
        if qualifies(fact):
            return done("satisfied", fact, link)
    none = f"{label}[none]"
    if claim.occurred_at is None:
        return _trace(claim, relation, "needs_review", none, ())
    if role not in sources[0].columns and sources[0].unresolved:
        return _trace(claim, relation, "unresolved_schema", none, ())
    # Linked evidence that exists but could not be read is not the same as absent.
    for source in sources:
        for (row, rejected_role), prov in source.rejected.items():
            if rejected_role == role and (source.ehr, row) in linked:
                return _trace(claim, relation, "needs_review", _node(label, prov, field), (prov,))
    for fact in facts:
        if (key := (fact.source_ehr, fact.row_number)) in review:
            return done("needs_review", fact, review[key])
    if review:
        return _trace(claim, relation, "needs_review", none, ())
    if mine:
        return done("missing", *mine[0])
    return _trace(claim, relation, "missing", none, ())


def run_gate(ehr_a: Path, ehr_b: Path) -> GateReport:
    a, b = Source("EHR_A", ehr_a), Source("EHR_B", ehr_b)
    missing = tuple(
        f"{s.ehr}.{role}" for s, needed in ((a, REQUIRED_A), (b, REQUIRED_B))
        for role in needed if role not in s.columns
    )
    traces: list[ConflictTrace] = []
    links: list[IdentityLink] = []
    claims = [] if missing else [f for f in b.facts if f.kind == "procedure"]
    everyone = [*a.patients.values(), *b.patients.values()]
    for claim in claims:
        patient = b.patients.get(claim.row_number)
        found = resolve([patient], everyone) if patient else ()
        links.extend(found)
        linked = {(x.source_ehr, x.row_number): x for x in found if x.status == "auto_linked"}
        review = {(x.source_ehr, x.row_number): x for x in found if x.status == "needs_review"}
        relations: list[Relation] = []
        if claim.value in INDICATIONS:
            relations.append("requires_indication")
        if claim.value in PRIOR_AUTH_CPTS:
            relations.append("requires_prior_auth")
        for relation in relations:
            if patient is None:
                traces.append(_trace(claim, relation, "needs_review", "Patient[unreadable]", ()))
            else:
                traces.append(_check(claim, relation, (a, b), linked, review))
    if not missing:
        # A claim row whose CPT cannot be read must not pass silently.
        for (row, role), prov in b.rejected.items():
            if role == "cpt":
                node = _node("Claim", prov, "cpt")
                traces.append(ConflictTrace(
                    source_node=node, relation="requires_evaluation", target_node="Rule[unknown]",
                    status="needs_review", claim_row=row, source_provenance=(prov,),
                    target_provenance=(),
                    edge_expr=f"{node} -> requires_evaluation -> Needs review in Rule[unknown]",
                ))
    return GateReport(
        gate_status="unresolved_schema" if missing else "evaluated",
        missing_roles=missing,
        schema_assignments=a.assignments + b.assignments,
        unresolved_schema=a.unresolved + b.unresolved,
        traces=tuple(traces),
        issues=tuple(a.issues + b.issues),
        identity_links=tuple(links),
        facts=tuple(a.facts + b.facts),
    )
