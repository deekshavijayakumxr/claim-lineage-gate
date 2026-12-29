run:
	uv run main.py --ehr-a data/heldout/ehr_a.csv --ehr-b data/heldout/ehr_b.csv

eval:
	uv run main.py --eval

test:
	uv run pytest -q

typecheck:
	uv run mypy --strict src tests main.py

check: typecheck test eval

.PHONY: run eval test typecheck check
