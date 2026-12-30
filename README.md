# claim-lineage-gate

![CI](https://github.com/deekshavijayakumxr/claim-lineage-gate/actions/workflows/ci.yml/badge.svg)

Checks medical claims for two common denial reasons before submission, and shows which CSV row each decision came from. It runs offline on two EHR exports whose column names and formats disagree.

This is a small project on synthetic data. The CPT and ICD-10 rules are illustrative, not payer policy.

## Run it

```bash
uv sync --dev
uv run main.py --eval
uv run main.py --ehr-a data/heldout/ehr_a.csv --ehr-b data/heldout/ehr_b.csv --json-out report.json
```

Other checks:

```bash
uv run python -m src.synth
uv run mypy --strict src tests main.py
uv run pytest -q
```

## How it works

- **Columns** are matched to roles (name, date of birth, CPT and so on) from header similarity and the shape of the values. There are no alias tables, and doubtful columns are left unresolved.
- **Patients** are linked across files by birth year, surname initial and name similarity. Borderline matches go to review.
- **Claims** are checked for a supporting diagnosis and, for high-cost codes, a prior authorization.

A decision looks like this:

```text
Claim[EHR_B:row_19].cpt("93306") -> requires_indication -> Needs review in Condition[EHR_A:row_47].icd10("MS")
```

Every value traces back to a source cell. One provenance entry:

```json
{
  "source_ehr": "EHR_A",
  "source_file": "ehr_a.csv",
  "row_number": 19,
  "raw_field": "PreCertRef",
  "raw_value": "AUTH-92260",
  "method": "stat_schema_infer",
  "confidence_score": 0.6842
}
```

## Results

Thresholds were set on `data/dev/`, then frozen. On 42 claims in `data/heldout/`:

| | Flagged | Cleared |
|---|---|---|
| **Actual denial** | 10 (TP) | 0 (FN) |
| **Actual clean** | 3 (FP) | 29 (TN) |

Precision 0.769, recall 1.000, F1 0.870. Patient linking: 40 of 42 claims.
The data generator and matcher were written together, so this is not a blind test.

## Failure modes and next fixes

- **Bare `MS`** is held for review. Next fix: request a coded ICD-10 from the source system.
- **Late-posted prior auth** reads as missing. Next fix: compare the approval time, not the posting time.
- **Transposed birth year** breaks linking. Next fix: a second pass on name, birth month and day, sent to review.

## Limits

- `mmol/L` is assumed to be glucose and `umol/L` creatinine.
- Same name and birth year with different birthdays can be linked as one patient.
- New export layouts may come back unresolved.

## Tests

`mypy --strict` and 12 tests run in CI. The 1-second test times the pipeline only, not Python startup or imports. The full command took 1.6 to 2.0 s on a Windows laptop.

TF-IDF similarity is implemented in `src/schema_infer.py`, which avoids the load time of `scikit-learn`.