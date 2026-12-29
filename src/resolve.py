"""Cross-system patient identity resolution with blocking and Jaro-Winkler."""

from collections import defaultdict
from collections.abc import Sequence

from rapidfuzz.distance import JaroWinkler

from src.schemas import IdentityLink, LinkStatus, PatientRecord

AUTO_LINK = 0.92
REVIEW = 0.82


def classify(score: float) -> LinkStatus:
    if score >= AUTO_LINK:
        return "auto_linked"
    return "needs_review" if score >= REVIEW else "unlinked"


def block_key(record: PatientRecord) -> tuple[int, str]:
    return record.dob.year, record.name.split()[-1][0]


def resolve(claims: Sequence[PatientRecord], records: Sequence[PatientRecord]) -> tuple[IdentityLink, ...]:
    """Return auto-linked and review-band pairs. Unlinked pairs are omitted.

    If one claim auto-links to records with different birth dates, those links are
    downgraded to needs_review because they may be different people.
    """
    blocks: defaultdict[tuple[int, str], list[PatientRecord]] = defaultdict(list)
    for record in records:
        blocks[block_key(record)].append(record)
    links: list[IdentityLink] = []
    for claim in claims:
        scored = [
            (r, JaroWinkler.normalized_similarity(claim.name, r.name))
            for r in blocks.get(block_key(claim), [])
        ]
        conflicting = len({r.dob for r, s in scored if s >= AUTO_LINK}) > 1
        for record, score in scored:
            status = classify(score)
            if status == "unlinked":
                continue
            exact = claim.name == record.name and claim.dob == record.dob
            links.append(IdentityLink(
                claim_row=claim.row_number, source_ehr=record.source_ehr,
                row_number=record.row_number, score=score,
                method="deterministic" if exact else "fuzzy_jaro_winkler",
                status="needs_review" if conflicting else status,
            ))
    return tuple(links)
