"""claim-lineage-gate command line entry point."""

import gc

gc.disable()  # one-shot CLI: skip collections during the heavy scikit-learn import

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from src.eval import evaluate, format_result
from src.gate import run_gate

gc.enable()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic pre-submission claim denial gate")
    parser.add_argument("--ehr-a", type=Path, help="clinical export CSV")
    parser.add_argument("--ehr-b", type=Path, help="claims export CSV")
    parser.add_argument("--eval", action="store_true", help="score data/heldout/")
    parser.add_argument("--json-out", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args(argv)
    if not args.eval and not (args.ehr_a and args.ehr_b):
        parser.error("--ehr-a and --ehr-b are required unless --eval is given")
    try:
        if args.eval:
            result = evaluate()
            print(format_result(result))
            payload = result.model_dump_json(indent=2)
        else:
            payload = run_gate(args.ehr_a, args.ehr_b).model_dump_json(indent=2)
        if args.json_out:
            args.json_out.write_text(payload + "\n", encoding="utf-8")
        elif not args.eval:
            print(payload)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
