# claim-lineage-gate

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

## Results

Match thresholds were set on `data/dev/` and then frozen. On the 42 claims in `data/heldout/`:

```text
                 pred_flag  pred_clear
actual_denial    TP=10      FN=0
actual_clean     FP=3       TN=29

precision=0.769 recall=1.000 f1=0.870
```

The data generator and the matcher were written together, so this is not a blind test.

## Where it goes wrong

- `MS` could mean mitral stenosis or multiple sclerosis, so those claims are held for review (2 false positives).
- A prior authorization stamped the day after service is treated as missing (1 false positive).
- A transposed birth year breaks patient linking. The score above does not show this.
- Two people with the same name and birth year but different birthdays can be linked as one.
- `mmol/L` is assumed to be glucose and `umol/L` creatinine.
- Some columns clear the match threshold only narrowly, so a new export layout may come back unresolved.

## Status

Tested on Windows with Python 3.12: `mypy --strict` is clean and 10 of 11 tests pass. The failing test is the 1-second runtime target; the command took 1.6 to 2.0 s through `uv run`.

TF-IDF similarity is implemented in `src/schema_infer.py`, which avoids the load time of `scikit-learn`.