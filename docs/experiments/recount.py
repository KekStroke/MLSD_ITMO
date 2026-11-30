"""Recount the two 320k-window Orca scores from the published per-class counts."""

import csv
from pathlib import Path
from statistics import mean


def main():
    directory = Path(__file__).resolve().parent
    with (directory / "orca_oof.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (directory / "results.csv").open(encoding="utf-8", newline="") as stream:
        reported = {
            row["model"]: float(row["orca_macro_f1"])
            for row in csv.DictReader(stream)
            if row["budget"] == "320k_windows"
        }

    for prefix, model in (("coverage", "acoustic_coverage"), ("source_control", "source_control")):
        scores = []
        for row in rows:
            tp, fp, fn = (int(row[f"{prefix}_{key}"]) for key in ("tp", "fp", "fn"))
            if tp + fn != int(row["support"]):
                raise ValueError(f"Inconsistent support for {row['call_type']} in {model}")
            scores.append(2 * tp / (2 * tp + fp + fn))
        macro_f1 = mean(scores)
        if abs(macro_f1 - reported[model]) > 1e-10:
            raise ValueError(f"Recount differs from results.csv for {model}")
        print(f"{model}: macro-F1 = {macro_f1:.4%}")


if __name__ == "__main__":
    main()
