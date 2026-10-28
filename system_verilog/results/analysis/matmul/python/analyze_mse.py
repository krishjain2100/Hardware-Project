#!/usr/bin/env python3
"""Compute numerical error metrics between reference and candidate outputs.

The two input files may contain whitespace-separated or comma-separated
numeric values. They must contain the same number of values.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_values(path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8")
    tokens = [token for row in csv.reader(text.splitlines()) for token in row]
    try:
        return np.asarray([float(token) for token in tokens if token.strip()], dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"{path} contains a non-numeric value") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference = read_values(args.reference)
    candidate = read_values(args.candidate)
    if reference.size == 0:
        parser.error("input files must contain at least one numeric value")
    if reference.shape != candidate.shape:
        parser.error(
            f"shape mismatch: reference has {reference.size} values, "
            f"candidate has {candidate.size}"
        )

    error = candidate - reference
    metrics = {
        "values": int(reference.size),
        "mse": float(np.mean(error**2)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "max_absolute_error": float(np.max(np.abs(error))),
        "exact_match_count": int(np.count_nonzero(error == 0)),
        "nonzero_error_count": int(np.count_nonzero(error)),
        "reference": str(args.reference),
        "candidate": str(args.candidate),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
