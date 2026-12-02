"""Write the exact non-pair infinite-deck reference-policy audit."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

from blackjack_rl.validation.oracle import audit_basic_strategy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reference_policy_audit.csv"))
    parser.add_argument("--max-gap", type=float, default=1e-12)
    args = parser.parse_args()
    rows = audit_basic_strategy(tolerance=args.max_gap)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=asdict(rows[0]).keys())
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    disagreements = [row for row in rows if not row.agrees_with_oracle]
    print(
        f"wrote {len(rows)} audited non-pair decisions to {args.out}; "
        f"strict disagreements={len(disagreements)}"
    )


if __name__ == "__main__":
    main()
