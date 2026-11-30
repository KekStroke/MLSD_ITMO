"""Select a frozen EAT layer and linear head on the registered Olga TRAIN folds."""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CALL_TYPES = ("K1", "K10", "K12", "K13", "K14", "K17", "K21", "K27", "K4", "K5", "K7")
LAYERS = (6, 9, 12)
C_GRID = (0.1, 1.0, 10.0)


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def load_training_cache(directory, cohort, audit):
    """Load the archived pooled.npy and verify its identity and row order."""
    meta = read_json(directory / "features.json")
    rows = [row for row in cohort["rows"] if row["split"] == "train"]
    if not cohort.get("fingerprint") or audit["source_cohort_fingerprint"] != cohort["fingerprint"]:
        raise ValueError("The Olga audit and the cohort belong to different registrations")
    ids = [row["row_id"] for row in rows]
    if len(set(ids)) != len(ids) or ids != meta["row_ids"]:
        raise ValueError("Expected a cache containing every TRAIN row in registered order")
    if tuple(meta["layers"]) != LAYERS or {row["label"] for row in rows} != set(CALL_TYPES):
        raise ValueError("Expected Olga's 11 call types and EAT layers 6, 9, 12")
    data_path = directory / "pooled.npy"
    with data_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != meta["pooled_sha256"]:
            raise ValueError("The pooled array differs from its manifest")
    values = np.load(data_path, allow_pickle=False, mmap_mode="r")
    if (
        values.ndim != 3
        or values.shape[:2] != (len(rows), len(LAYERS))
        or not values.shape[2]
        or values.dtype != np.float32
    ):
        raise ValueError("Expected a float32 TRAIN-row × layer × pooled-feature array")
    return rows, values


def registered_folds(rows, audit):
    """Use the original assignment and fit order, preserving recording and duplicate groups."""
    indices = {row["row_id"]: i for i, row in enumerate(rows)}
    all_indices = set(indices.values())
    folds = audit["selection"]["folds"]
    if len(folds) != 3:
        raise ValueError("The Olga protocol requires three frozen validation folds")
    group_fold = {}
    validated = set()
    partitions = []
    for fold, plan in enumerate(folds):
        fit = [indices[key] for key in plan["train_row_ids"]]
        valid = [indices[key] for key in plan["validation_row_ids"]]
        fit_set, valid_set = set(fit), set(valid)
        if (
            not valid
            or len(fit_set) != len(fit)
            or len(valid_set) != len(valid)
            or fit_set != all_indices - valid_set
            or validated & valid_set
            or {rows[i]["label"] for i in fit} != set(CALL_TYPES)
        ):
            raise ValueError("Each fold must hold out distinct TRAIN rows and fit all 11 classes")
        for i in valid:
            row = rows[i]
            for kind, value in (
                ("group", row["group"]),
                ("recording", row.get("recording_id")),
                ("audio", row.get("pcm_sha256") or row.get("sha256")),
            ):
                if value and group_fold.setdefault((kind, value), fold) != fold:
                    raise ValueError(f"A {kind} spans validation folds")
            if not row["group"]:
                raise ValueError("Each row must have a frozen source group")
        validated.update(valid_set)
        partitions.append((fit, valid))
    if validated != all_indices:
        raise ValueError("The three held-out folds must cover all TRAIN rows")
    return partitions


def fit_head(values, labels, c, max_iter):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=c, solver="lbfgs", class_weight="balanced", max_iter=max_iter, random_state=42
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(values, labels)
    return model


def evaluate(values, rows, folds, max_iter):
    labels = np.array([row["label"] for row in rows])
    candidates = []
    best_score = -1.0
    for layer_index, layer in enumerate(LAYERS):
        for c in C_GRID:
            predicted = np.empty_like(labels)
            for fit, valid in folds:
                head = fit_head(values[fit, layer_index], labels[fit], c, max_iter)
                predicted[valid] = head.predict(values[valid, layer_index])
            candidates.append(
                {
                    "layer": layer,
                    "C": c,
                    "macro_f1": float(
                        f1_score(labels, predicted, labels=CALL_TYPES, average="macro")
                    ),
                    "accuracy": float(accuracy_score(labels, predicted)),
                }
            )
            # Iteration order breaks score ties by lower layer, then smaller C.
            if candidates[-1]["macro_f1"] > best_score:
                winner = candidates[-1]
                best_score = winner["macro_f1"]
                selected_predictions = predicted
    counts = confusion_matrix(labels, selected_predictions, labels=CALL_TYPES)
    per_class = []
    for index, label in enumerate(CALL_TYPES):
        tp = int(counts[index, index])
        per_class.append(
            {
                "label": label,
                "tp": tp,
                "fp": int(counts[:, index].sum()) - tp,
                "fn": int(counts[index].sum()) - tp,
            }
        )
    head = fit_head(values[:, LAYERS.index(winner["layer"])], labels, winner["C"], max_iter)
    summary = {
        "scope": "train_cv",
        "train_rows": len(rows),
        "train_groups": len({row["group"] for row in rows}),
        "validation_rows_per_fold": [len(valid) for _, valid in folds],
        "max_iter": max_iter,
        "sklearn_version": sklearn.__version__,
        "candidates": candidates,
        "selected": winner,
        "selected_oof_per_class": per_class,
    }
    return summary, head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, required=True, help="Directory with features.json and pooled.npy"
    )
    parser.add_argument("--cohort", type=Path, required=True, help="Registered avacha_calls JSON")
    parser.add_argument("--audit", type=Path, required=True, help="Olga registration JSON")
    parser.add_argument("--max-iter", type=int, default=8000)
    parser.add_argument("--save-head", type=Path, help="Save the TRAIN-refitted sklearn pipeline")
    args = parser.parse_args()
    audit = read_json(args.audit)
    rows, values = load_training_cache(args.cache, read_json(args.cohort), audit)
    summary, head = evaluate(values, rows, registered_folds(rows, audit), args.max_iter)
    if args.save_head:
        joblib.dump({"layer": summary["selected"]["layer"], "head": head}, args.save_head)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
