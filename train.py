"""Train the Fake News Detector from the two Kaggle CSVs and save the model + metrics.

Usage:
    python train.py --data-dir data --out models
Needs data/Fake.csv and data/True.csv (Kaggle: "Fake and Real News Dataset").
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

import core


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="models")
    ap.add_argument("--cv", type=int, default=5, help="cross-validation folds (0 to skip)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    d = Path(a.data_dir)
    if not (d / "Fake.csv").exists() or not (d / "True.csv").exists():
        sys.exit(f"Put Fake.csv and True.csv in {d.resolve()} (see README for the download link).")
    data = core.build_dataset(pd.read_csv(d / "Fake.csv"), pd.read_csv(d / "True.csv"))
    print(f"Loaded {len(data):,} articles")
    pipe, m = core.train_and_evaluate(data, seed=a.seed, cv=a.cv, progress=print)
    core.save_artifacts(pipe, m, a.out)

    t, lk = m["test"], m["leakage_experiment"]
    print("\n=== Paste into README ===")
    print(f"| Best model | {m['best_model']} |\n|---|---|")
    print(f"| Test accuracy | {t['accuracy']:.4f} |\n| Test F1 (fake) | {t['f1']:.4f} |")
    if m["cross_validation"]:
        cv = m["cross_validation"]
        print(f"| {cv['folds']}-fold CV F1 | {cv['f1_mean']:.4f} +/- {cv['f1_std']:.4f} |")
    print(f"| Accuracy with source tags kept | {lk['naive_accuracy']:.4f} |")
    print(f"\nSaved to {Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
