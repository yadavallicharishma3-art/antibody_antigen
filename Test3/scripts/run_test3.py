"""Prepare the Test 3 structures and train its separate CNN."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.test3_dataset import build_test3_dataset
from backend.test3_model import train_test3

DEFAULT_OUTPUT = ROOT / "data" / "processed" / "test3"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-zip", type=Path, required=True,
                        help="Read-only path to splits_final.zip")
    parser.add_argument("--metadata", type=Path, default=None,
                        help="SAbDab metadata CSV (defaults to the sibling abag project)")
    parser.add_argument("--pair-csv", type=Path, default=None,
                        help="Curated source pair CSV (defaults to the sibling abag project)")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--skip-training", action="store_true",
                        help="Only build matrices and reports")
    args = parser.parse_args()

    dataset_options = {"source_zip": args.source_zip, "output_dir": DEFAULT_OUTPUT}
    if args.metadata:
        dataset_options["metadata_path"] = args.metadata
    if args.pair_csv:
        dataset_options["source_pair_csv"] = args.pair_csv
    build_test3_dataset(**dataset_options)
    if not args.skip_training:
        train_test3(
            folds=args.folds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
        )


if __name__ == "__main__":
    main()
