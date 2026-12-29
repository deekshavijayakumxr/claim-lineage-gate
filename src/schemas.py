"""Immutable, strict data models. Sequences are tuples so reports cannot be mutated."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Method = Literal["deterministic", "fuzzy_jaro_winkler", "stat_schema_infer"]
LinkStatus = Literal["auto_linked", "needs_review", "unlinked"]
TraceStatus = Literal["satisfied", "missing", "needs_review", "unresolved_schema"]
IssueStatus = Literal["needs_review", "unknown_unit_error"]
Relation = Literal["requires_indication", "requires_prior_auth", "requires_evaluation"]
FactKind = Literal["condition", "procedure", "authorization", "lab"]


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Provenance(Frozen):
    source_ehr: str
    source_file: str
    row_number: int = Field(ge=1)
    raw_field: str
    raw_value: str
    method: Method
    confidence_score: float = Field(ge=0.0, le=1.0)


class NormalizedFact(Frozen):
    kind: FactKind
    source_ehr: str
    row_number: int = Field(ge=1)
    value: str
    unit: str | None
    occurred_at: datetime | None
    provenance: tuple[Provenance, ...]


class ColumnAssignment(Frozen):
    source_ehr: str
    header: str
    role: str
    score: float
    margin: float


class UnresolvedColumn(Frozen):
    source_ehr: str
    header: str
    best_role: str
    score: float
    margin: float
    reason: Literal["below_threshold", "ambiguous_margin", "role_taken"]
    status: Literal["unresolved_schema"] = "unresolved_schema"


class PatientRecord(Frozen):
    source_ehr: str
    row_number: int = Field(ge=1)
    name: str
    dob: date


class IdentityLink(Frozen):
    claim_row: int = Field(ge=1)
    source_ehr: str
    row_number: int = Field(ge=1)
    score: float
    method: Literal["deterministic", "fuzzy_jaro_winkler"]
    status: LinkStatus


class Issue(Frozen):
    source_ehr: str
    row_number: int = Field(ge=1)
    status: IssueStatus
    detail: str


class ConflictEdge(Frozen):
    source_node: str
    relation: Relation
    target_node: str
    status: TraceStatus


class ConflictTrace(ConflictEdge):
    claim_row: int = Field(ge=1)
    source_provenance: tuple[Provenance, ...]
    target_provenance: tuple[Provenance, ...]
    edge_expr: str


class GateReport(Frozen):
    gate_status: Literal["evaluated", "unresolved_schema"]
    missing_roles: tuple[str, ...]
    schema_assignments: tuple[ColumnAssignment, ...]
    unresolved_schema: tuple[UnresolvedColumn, ...]
    traces: tuple[ConflictTrace, ...]
    issues: tuple[Issue, ...]
    identity_links: tuple[IdentityLink, ...]
    facts: tuple[NormalizedFact, ...]
